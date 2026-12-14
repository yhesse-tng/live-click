"""Local speech-to-text for live_click.

Two backends, chosen with ``LIVE_CLICK_ASR_BACKEND``:

- ``mlx``: ``mlx-whisper`` on Apple silicon (fast; default model
  ``mlx-community/whisper-large-v3-turbo``).
- ``transformers``: ``WhisperForConditionalGeneration`` from the transformers
  already installed (no new dependency; default model ``openai/whisper-small``).

``auto`` (the default) prefers MLX when it imports, otherwise transformers.
Only 16 kHz mono WAV is accepted; the browser encodes that, so neither backend
needs ffmpeg.
"""

from __future__ import annotations

import io
import logging
import os
import threading
import time
import wave
from typing import Any

logger = logging.getLogger("live_click.asr")

SAMPLE_RATE = 16000
MAX_SECONDS = 60
MAX_AUDIO_BYTES = 8 * 1024 * 1024

DEFAULT_TRANSFORMERS_MODEL = "openai/whisper-small"
DEFAULT_MLX_MODEL = "mlx-community/whisper-large-v3-turbo"


def decode_wav(data: bytes) -> tuple[Any, int]:
    """Decode a PCM WAV file into float32 mono samples."""
    import numpy as np

    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Expected a PCM WAV file (the browser sends 16 kHz mono WAV).")
    with wave.open(io.BytesIO(data), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.getnframes()
        raw = handle.readframes(frames)

    if width == 1:
        samples = (np.frombuffer(raw, dtype="u1").astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes.")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def resample(samples: Any, rate: int, target: int = SAMPLE_RATE) -> Any:
    import numpy as np

    if rate == target or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    count = int(round(samples.size * target / rate))
    if count <= 0:
        return samples[:0].astype(np.float32)
    positions = np.linspace(0, samples.size - 1, count, dtype=np.float64)
    return np.interp(positions, np.arange(samples.size), samples).astype(np.float32)


class Transcriber:
    """Lazily-loaded speech-to-text model."""

    def __init__(self, device: str = "cpu") -> None:
        self.preference = os.environ.get("LIVE_CLICK_ASR_BACKEND", "auto").strip().lower()
        self.device = os.environ.get("LIVE_CLICK_ASR_DEVICE", "").strip() or device
        if self.device == "mock":
            self.device = "cpu"
        self.backend: str | None = None
        self.model_id: str | None = None
        self.state = "idle"  # idle | loading | ready | error
        self.error: str | None = None
        self._model: Any = None
        self._processor: Any = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model_id,
            "state": self.state,
            "device": self.device,
            "error": self.error,
        }

    @staticmethod
    def _metal_available() -> bool:
        """MLX aborts the process without a Metal device, so probe via torch first."""
        try:
            import torch

            return bool(torch.backends.mps.is_available())
        except Exception:  # noqa: BLE001 - torch missing or broken
            return False

    # -- loading ---------------------------------------------------------
    def load(self) -> None:
        with self._load_lock:
            if self.state in {"loading", "ready"}:
                return
            self.state = "loading"
            self.error = None
            started = time.perf_counter()
            try:
                if self.preference in {"off", "none", "disabled", "0"}:
                    raise RuntimeError(
                        "Speech-to-text is disabled (LIVE_CLICK_ASR_BACKEND=off)."
                    )
                if self.preference in {"auto", "mlx"}:
                    if not self._metal_available():
                        if self.preference == "mlx":
                            raise RuntimeError(
                                "MLX needs a Metal GPU, which this session does not expose. "
                                "Set LIVE_CLICK_ASR_BACKEND=transformers."
                            )
                        logger.warning(
                            "no Metal GPU available; using transformers for speech-to-text"
                        )
                    else:
                        try:
                            import mlx_whisper  # noqa: F401

                            self.backend = "mlx"
                            self.model_id = os.environ.get(
                                "LIVE_CLICK_ASR_MLX_MODEL", DEFAULT_MLX_MODEL
                            )
                            self.state = "ready"
                            logger.info(
                                "speech-to-text ready with mlx-whisper (%s)", self.model_id
                            )
                            return
                        except ImportError as exc:
                            if self.preference == "mlx":
                                raise RuntimeError(
                                    "mlx-whisper is not installed. Install it with "
                                    "'uv sync' "
                                    "(Apple silicon), or set LIVE_CLICK_ASR_BACKEND=transformers. "
                                    f"({exc})"
                                ) from exc
                            logger.warning(
                                "mlx-whisper unavailable (%s); falling back to transformers", exc
                            )
                        except Exception as exc:  # noqa: BLE001 - e.g. Metal init failure
                            if self.preference == "mlx":
                                raise RuntimeError(
                                    f"mlx-whisper is installed but MLX failed to start: {exc}"
                                ) from exc
                            logger.warning(
                                "mlx-whisper failed to start (%s); falling back to transformers", exc
                            )

                import torch
                from transformers import (
                    WhisperForConditionalGeneration,
                    WhisperProcessor,
                )

                self.backend = "transformers"
                self.model_id = os.environ.get(
                    "LIVE_CLICK_ASR_MODEL", DEFAULT_TRANSFORMERS_MODEL
                )
                logger.info(
                    "loading speech-to-text %s on %s", self.model_id, self.device
                )
                self._processor = WhisperProcessor.from_pretrained(self.model_id)
                model = WhisperForConditionalGeneration.from_pretrained(
                    self.model_id, dtype=torch.float32
                )
                self._model = model.to(self.device).eval()
                # .en checkpoints reject task/language tokens; the flag lives on
                # the generation config (there is no config.is_multilingual).
                self._multilingual = bool(
                    getattr(self._model.generation_config, "is_multilingual", True)
                )
                self.state = "ready"
                logger.info(
                    "speech-to-text ready in %.1fs", time.perf_counter() - started
                )
            except Exception as exc:  # noqa: BLE001 - surfaced to the UI
                self.state = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                logger.exception("failed to load the speech-to-text model")

    def preload_later(self, predicate: Any, delay: float = 1.0) -> None:
        """Load the ASR model once ``predicate()`` is true (e.g. VL model ready)."""

        def worker() -> None:
            try:
                deadline = time.time() + 180
                while time.time() < deadline and not predicate():
                    time.sleep(delay)
                self.load()
            except Exception:  # pragma: no cover - background thread
                logger.exception("speech-to-text preload failed")

        threading.Thread(target=worker, name="live-click-asr-preload", daemon=True).start()

    # -- inference -------------------------------------------------------
    def transcribe(self, wav: bytes, language: str | None = None) -> dict[str, Any]:
        if len(wav) > MAX_AUDIO_BYTES:
            raise ValueError(
                f"Audio is {len(wav) / 1e6:.1f} MB; the limit is "
                f"{MAX_AUDIO_BYTES / 1e6:.0f} MB."
            )
        if self.state == "idle":
            self.load()
        if self.state == "error":
            raise RuntimeError(self.error or "Speech-to-text failed to load.")
        if self.state != "ready":
            raise RuntimeError("Speech-to-text is still loading. Try again in a moment.")

        samples, rate = decode_wav(wav)
        samples = resample(samples, rate)
        if samples.size == 0:
            raise ValueError("The recording is empty.")
        duration = samples.size / SAMPLE_RATE
        if duration > MAX_SECONDS:
            raise ValueError(f"Recording is {duration:.0f}s; the limit is {MAX_SECONDS}s.")

        started = time.perf_counter()
        with self._run_lock:
            if self.backend == "mlx":
                import mlx_whisper

                kwargs: dict[str, Any] = {
                    "path_or_hf_repo": self.model_id,
                    "task": "transcribe",
                    "temperature": 0.0,
                    "condition_on_previous_text": False,
                    "word_timestamps": False,
                }
                if language:
                    kwargs["language"] = language
                try:
                    result = mlx_whisper.transcribe(samples, **kwargs)
                except Exception:  # noqa: BLE001 - .en checkpoints reject language
                    if not language:
                        raise
                    kwargs.pop("language", None)
                    result = mlx_whisper.transcribe(samples, **kwargs)
                text = (result.get("text") or "").strip()
                detected = result.get("language") or language
            else:
                inputs = self._processor(
                    samples, sampling_rate=SAMPLE_RATE, return_tensors="pt"
                )
                features = inputs.input_features.to(self.device)
                kwargs = {"max_new_tokens": 256}
                if getattr(self, "_multilingual", True):
                    kwargs["task"] = "transcribe"
                    if language:
                        kwargs["language"] = language
                ids = self._model.generate(features, **kwargs)
                text = self._processor.batch_decode(ids, skip_special_tokens=True)[0]
                text = text.strip()
                detected = language

        return {
            "text": text,
            "language": detected,
            "duration": round(duration, 2),
            "elapsed": round(time.perf_counter() - started, 2),
            "backend": self.backend,
            "model": self.model_id,
        }
