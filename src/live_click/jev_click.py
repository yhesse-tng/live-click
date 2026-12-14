"""Two-pass click pipeline on TypeSafe's Jev, through OpenRouter's Decisions API.

No local model: both passes are remote calls to ``typesafe/jev-1.14``.

Pass 1 - locate. One request with two questions about the raw screenshot:
  * ``present`` (``noul``): is the element the user means visible at all?
  * ``target`` (``box``, experimental): where is it?
  Box *always* returns a rectangle, even for absent targets, so the box is only
  trusted when ``present`` clears the threshold.

Pass 2 - verify. The box is drawn onto the screenshot and the existing
:class:`~live_click.verify.ClickVerifier` asks its three questions:
  * ``is_bounding_box_correct`` - is the box on the right element?
  * ``user_wants_to_click``     - did the user explicitly ask for a click?
  * ``is_action_reversible``    - can the click be undone?

The combined result is one ``action``:
  ``click``      box right, click wanted, reversible -> safe to click
  ``ask_user``   box right, click wanted, irreversible -> confirm first
  ``no_click``   Jev doubts the user asked for this (or, with the optional
                 click-word gate, no click / tap / press was said)
  ``wrong_box``  pass 2 rejects the box from pass 1
  ``not_found``  pass 1 says the element is not on screen (pass 2 skipped)

Configuration is shared with ``verify.py`` (``OPENROUTER_API_KEY``,
``OPENROUTER_MODEL``, ``OPENROUTER_DECISIONS_URL``,
``OPENROUTER_DECISION_THRESHOLD``, ``OPENROUTER_TIMEOUT``; ``.env.local`` is
read). One addition: ``JEV_DANGER_ZONE_IMAGES=1`` always sends the
``TypeSafe-Danger-Zone-Images: true`` header. Without it, the header is added
and the request retried once if Jev's error mentions the danger zone, since
sources disagree on whether OpenRouter needs it.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from PIL import Image

from .verify import ClickVerifier, _as_probability

# Jev rejects images with a side outside this range ("Invalid image dimensions.").
MIN_SIDE = 280
MAX_SIDE = 1568
DANGER_ZONE_HEADER = "TypeSafe-Danger-Zone-Images"


def prepare_image(image_bytes: bytes) -> Image.Image:
    """Scale the screenshot into Jev's accepted size range.

    Uniform scaling keeps normalized box coordinates valid for the original.
    """
    image = Image.open(io.BytesIO(image_bytes))
    image.load()
    image = image.convert("RGB")
    width, height = image.size
    scale = 1.0
    if max(width, height) > MAX_SIDE:
        scale = MAX_SIDE / max(width, height)
    elif min(width, height) < MIN_SIDE:
        scale = MIN_SIDE / min(width, height)
    if scale != 1.0:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if min(size) < MIN_SIDE or max(size) > MAX_SIDE:
            raise ValueError(
                f"Image {width}x{height} cannot be scaled into Jev's "
                f"{MIN_SIDE}-{MAX_SIDE}px range (aspect ratio too extreme)."
            )
        image = image.resize(size, Image.LANCZOS)
    return image


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _data_url(image: Image.Image) -> str:
    import base64

    return "data:image/png;base64," + base64.b64encode(_png_bytes(image)).decode()


def locate_questions(instruction: str) -> dict[str, dict[str, Any]]:
    target = instruction.strip()
    return {
        "present": {
            "type": "noul",
            "instructions": (
                "The screenshot shows the UI element this user instruction refers to: "
                f'"{target}"'
            ),
            "criteria": {
                "true": "The element the instruction refers to is visible in the screenshot.",
                "false": "No visible element matches the instruction.",
            },
        },
        "target": {
            "type": "box",
            "instructions": (
                "The single UI element this user instruction refers to "
                f'(the one a click would land on): "{target}"'
            ),
        },
    }


def _parse_box(answer: dict[str, Any]) -> list[float] | None:
    """Jev box {top, bottom, left, right} in 0-1 -> [x1, y1, x2, y2] in 0-1."""
    if answer.get("type") != "box":
        return None
    box = answer.get("box") or {}
    try:
        left, top = float(box["left"]), float(box["top"])
        right, bottom = float(box["right"]), float(box["bottom"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
        return None
    return [left, top, right, bottom]


# Words that count as an explicit order to click (English and German).
CLICK_WORDS = re.compile(
    r"\b(click|clicks|clicked|clicking|tap|press|klick\w*|anklick\w*|drück\w*|drueck\w*)\b",
    re.IGNORECASE,
)


def explicit_click(instruction: str) -> bool:
    """True if the user literally said click / tap / press (or klick / drück).

    Optional extra gate (``--click-word`` in live_click); by default Jev's
    ``user_wants_to_click`` alone decides.
    """
    return bool(CLICK_WORDS.search(instruction or ""))


def decide(
    found: bool,
    verdict: dict[str, Any] | None,
    instruction: str | None = None,
    require_click_word: bool = False,
) -> str:
    if require_click_word and instruction is not None and not explicit_click(instruction):
        return "no_click"
    if not found or verdict is None:
        return "not_found"
    if not verdict["is_bounding_box_correct"]:
        return "wrong_box"
    if not verdict["user_wants_to_click"]:
        return "no_click"
    if not verdict["is_action_reversible"]:
        return "ask_user"
    return "click"


class JevClickPipeline(ClickVerifier):
    """Pass 1 (Jev Box) + pass 2 (ClickVerifier) over one screenshot."""

    def __init__(self) -> None:
        super().__init__()
        self.danger_zone = os.environ.get("JEV_DANGER_ZONE_IMAGES", "").strip() in {
            "1",
            "true",
            "yes",
        }

    def status(self) -> dict[str, Any]:
        return {**super().status(), "pipeline": "jev-box+verify"}

    def locate(self, image: Image.Image, instruction: str) -> dict[str, Any]:
        if not self.api_key:
            raise LookupError(
                "No OPENROUTER_API_KEY configured. Put it in .env.local or export it."
            )
        payload = {
            "model": self.model,
            "state": [
                f'User instruction: "{instruction.strip()}"',
                "Screenshot:",
                {"type": "image_url", "image_url": {"url": _data_url(image)}},
            ],
            "questions": locate_questions(instruction),
        }
        started = time.perf_counter()
        response = self._post(payload)
        answers = response.get("answers") or {}

        present = answers.get("present") or {}
        present_p = _as_probability(present.get("noul"))
        if present.get("type") != "noul" or present_p is None:
            raise RuntimeError("Jev did not answer 'present' (refusal or missing).")
        target = answers.get("target") or {}
        box = _parse_box(target)
        if box is None:
            raise RuntimeError(
                f"Jev returned no usable box: {json.dumps(target)[:200]}"
            )

        return {
            "found": present_p >= self.threshold,
            "present_probability": round(present_p, 4),
            # Always reported, but only meaningful when found is true.
            "box": [round(v, 4) for v in box],
            "box_confidence": _as_probability(target.get("confidence")),
            "model": response.get("model") or self.model,
            "elapsed": round(time.perf_counter() - started, 2),
            "usage": response.get("usage"),
        }

    def verify(
        self,
        image_bytes: bytes,
        box: list[float],
        question: str,
        context: str | None = None,
    ) -> dict[str, Any]:
        """Pass 2, with the screenshot scaled into Jev's accepted size first."""
        prepared = _png_bytes(prepare_image(image_bytes))
        return super().verify(prepared, box, question, context)

    def run(
        self, image_bytes: bytes, instruction: str, context: str | None = None
    ) -> dict[str, Any]:
        image = prepare_image(image_bytes)
        located = self.locate(image, instruction)
        verdict = None
        if located["found"]:
            verdict = super().verify(_png_bytes(image), located["box"], instruction, context)
        return {
            "instruction": instruction,
            "action": decide(located["found"], verdict, instruction),
            "locate": located,
            "verify": verdict,
        }

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._post_once(payload, self.danger_zone)
        except RuntimeError as exc:
            if self.danger_zone or "danger" not in str(exc).lower():
                raise
            # Jev asked for the experimental-features opt-in: send it from now on.
            self.danger_zone = True
            return self._post_once(payload, True)

    def _post_once(self, payload: dict[str, Any], danger_zone: bool) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Title": "jev-click",
        }
        if danger_zone:
            headers[DANGER_ZONE_HEADER] = "true"
        request = urllib.request.Request(
            self.decisions_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            message: Any = raw
            try:
                error = json.loads(raw).get("error")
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
