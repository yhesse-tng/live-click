"""Post-grounding click verification through OpenRouter's Decisions API.

The grounding model only says *where* something is. This layer asks TypeSafe's
Jev decision model three typed ``noul`` questions about that box before a click
is allowed:

1. ``is_bounding_box_correct`` — does the box enclose what the user asked about?
2. ``user_wants_to_click`` — is a click there what the user wants?
3. ``is_action_reversible`` — would that click be easy to undo?

Unlike a chat completion, the Decisions API does not generate prose: it returns
calibrated probabilities (``noul`` = P(true), plus a per-question confidence),
which the UI shows as percentages. A click only "fires" when the box and click
intent are above the threshold and reversibility is above it too; irreversible
clicks are blocked (red).

Endpoint: ``POST https://openrouter.ai/api/alpha/decisions`` (note: not under
``/api/v1``). Only the click point (the box centre) is marked, in green, on the
image sent to the model; the UI turns it red when the verdict is
``click_would_fire``.

Configuration (``.env.local`` is loaded if present): ``OPENROUTER_API_KEY``
(required), ``OPENROUTER_MODEL`` (default ``typesafe/jev-1.14``),
``OPENROUTER_DECISIONS_URL``, ``OPENROUTER_DECISION_THRESHOLD`` (default 0.5),
``OPENROUTER_TIMEOUT``.

Sending an image to a remote API is a privacy boundary: this module only does it
when the UI's "Verify click" switch is on.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

logger = logging.getLogger("live_click.verify")

DEFAULT_MODEL = "typesafe/jev-1.14"
DEFAULT_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_TIMEOUT = 45.0
DEFAULT_THRESHOLD = 0.5
MAX_SIDE = 1280
BOX_COLOR = (34, 197, 94)  # green, same hue as the UI overlay

QUESTIONS: dict[str, dict[str, Any]] = {
    "is_bounding_box_correct": {
        "type": "noul",
        "instructions": "The green click marker (ring with a dot) sits on the exact element the user asked about.",
        "criteria": {
            "true": "The marker's centre is on the target element, so a click there would hit it.",
            "false": "The marker is on empty space, on a different element, or on the edge between elements.",
        },
    },
    "user_wants_to_click": {
        "type": "noul",
        "instructions": "The user is giving the assistant a command to activate the element under the green click marker right now, rather than talking about it.",
        "criteria": {
            "true": "A short imperative aimed at that element, in any wording: 'click Save', 'save', 'next slide', 'open settings', 'order a pizza', 'turn on dark mode'.",
            "false": "Talking about the element instead of commanding it: explaining or presenting it ('here you can see the Save button, which …'), describing what it does, asking about it ('where is …'), thinking aloud, or addressing an audience. Also false for a command aimed at a different element.",
        },
    },
    "is_action_reversible": {
        "type": "noul",
        "instructions": "A click at the green marker would be reversible rather than irreversible.",
        "criteria": {
            "true": "The click opens, focuses, selects, toggles or navigates, and can be undone by going back or toggling again.",
            "false": "The click sends, buys, deletes, submits, publishes, changes permissions, moves money, or otherwise has an effect outside the app that cannot be undone. When unsure, false.",
        },
    },
}


def _load_env_local() -> None:
    """Read OPENROUTER_* from .env.local without clobbering the real env."""
    candidates = [
        Path.cwd() / ".env.local",
        Path(__file__).resolve().parents[2] / ".env.local",
    ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            for line in candidate.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("'\"")
                if key and key not in os.environ:
                    os.environ[key] = value
        except OSError:  # pragma: no cover - unreadable file
            logger.warning("could not read %s", candidate)
        return


_load_env_local()


def annotate(
    image: Image.Image,
    box: list[float],
    color: tuple[int, int, int] = BOX_COLOR,
    max_side: int = MAX_SIDE,
) -> Image.Image:
    """Mark the click point (the box centre) on a copy of the image.

    Only the point is drawn, not the box: the verifier judges where the click
    would land, and the element under it stays visible inside the ring.
    """
    img = image.convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
            Image.LANCZOS,
        )

    width, height = img.size
    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in box[:4])
    cx, cy = (x1 + x2) / 2 * width, (y1 + y2) / 2 * height
    base = min(width, height)
    ring = max(9, round(base * 0.018))     # ring radius
    stroke = max(3, round(base * 0.005))
    dot = max(3, round(base * 0.005))

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    # White halo first, so the marker shows on dark and light UIs alike.
    halo = stroke + 2
    draw.ellipse([cx - ring - 1, cy - ring - 1, cx + ring + 1, cy + ring + 1],
                 outline=(255, 255, 255, 220), width=halo)
    draw.ellipse([cx - ring, cy - ring, cx + ring, cy + ring],
                 outline=(*color, 240), width=stroke)
    draw.ellipse([cx - dot - 1, cy - dot - 1, cx + dot + 1, cy + dot + 1], fill=(255, 255, 255, 230))
    draw.ellipse([cx - dot, cy - dot, cx + dot, cy + dot], fill=(*color, 255))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _image_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/jpeg;base64,{encoded}"


def _as_probability(value: Any) -> float | None:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return None


class ClickVerifier:
    def __init__(self) -> None:
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        self.model = (
            os.environ.get("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL
        )
        self.decisions_url = (
            os.environ.get("OPENROUTER_DECISIONS_URL", "").strip()
            or DEFAULT_DECISIONS_URL
        )
        try:
            self.timeout = float(os.environ.get("OPENROUTER_TIMEOUT", DEFAULT_TIMEOUT))
        except ValueError:
            self.timeout = DEFAULT_TIMEOUT
        try:
            self.threshold = float(
                os.environ.get("OPENROUTER_DECISION_THRESHOLD", DEFAULT_THRESHOLD)
            )
        except ValueError:
            self.threshold = DEFAULT_THRESHOLD
        self._lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        return {
            "available": bool(self.api_key),
            "provider": "openrouter-decisions",
            "model": self.model,
            "threshold": self.threshold,
        }

    def verify(
        self,
        image_bytes: bytes,
        box: list[float],
        question: str,
        context: str | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise LookupError(
                "No OPENROUTER_API_KEY configured. Put it in .env.local or export it."
            )
        if len(box) != 4:
            raise ValueError("'box' must be [x1, y1, x2, y2] in 0-1 coordinates.")

        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        annotated = annotate(image, box)
        data_url = _image_data_url(annotated)

        state: list[Any] = [f'User instruction: "{question.strip()}"']
        if context and context.strip():
            state.append(f"Context: {context.strip()}")
        state.append("Screenshot with the planned click point marked in green (ring with a dot):")
        state.append({"type": "image_url", "image_url": {"url": data_url}})

        state_text = [part for part in state if isinstance(part, str)]
        payload = {
            "model": self.model,
            "state": state,
            "questions": QUESTIONS,
        }

        started = time.perf_counter()
        # No lock: requests are independent, so several may run in parallel.
        response = self._post(payload)
        answers = response.get("answers") or {}

        probabilities: dict[str, float] = {}
        confidences: list[float] = []
        unanswered: list[str] = []
        for name in QUESTIONS:
            answer = answers.get(name) or {}
            value = _as_probability(answer.get("noul"))
            if answer.get("type") != "noul" or value is None:
                unanswered.append(name)
                continue
            probabilities[name] = value
            confidence = _as_probability(answer.get("confidence"))
            if confidence is not None:
                confidences.append(confidence)
        if unanswered:
            raise RuntimeError(
                "The decision model did not answer "
                + ", ".join(unanswered)
                + " (refusal or missing)."
            )

        box_p = probabilities["is_bounding_box_correct"]
        click_p = probabilities["user_wants_to_click"]
        rev_p = probabilities["is_action_reversible"]
        threshold = self.threshold
        box_ok = box_p >= threshold
        click_ok = click_p >= threshold
        rev_ok = rev_p >= threshold

        return {
            "is_bounding_box_correct": box_ok,
            "box_probability": round(box_p, 4),
            "user_wants_to_click": click_ok,
            "click_probability": round(click_p, 4),
            "is_action_reversible": rev_ok,
            "reversible_probability": round(rev_p, 4),
            "confidence": round(min(confidences), 4) if confidences else None,
            "threshold": threshold,
            "reason": "",
            # A click may fire only when the box is right, the user wants it, and
            # it can be undone. Irreversible actions are red, never fired.
            "click_would_fire": bool(box_ok and click_ok and rev_ok),
            "irreversible": bool(not rev_ok),
            "answers": answers,
            "input": {
                "model": self.model,
                "state": state_text,
                "questions": QUESTIONS,
                "threshold": threshold,
            },
            "requested_model": self.model,
            "model": response.get("model") or self.model,
            "provider": response.get("provider"),
            "elapsed": round(time.perf_counter() - started, 2),
            "usage": response.get("usage"),
            "annotated": data_url,
        }

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            self.decisions_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:8846",
                "X-Title": "live-click",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            message: Any = raw
            try:
                parsed = json.loads(raw)
                error = parsed.get("error")
                if isinstance(error, dict):
                    message = error.get("message") or raw
                elif isinstance(error, str):
                    message = error
            except Exception:  # noqa: BLE001 - keep the raw body
                pass
            raise RuntimeError(
                f"OpenRouter decisions HTTP {exc.code}: {str(message)[:300]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter unreachable: {exc.reason}") from exc
