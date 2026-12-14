"""Voice -> screenshot -> Jev -> real click, on this Mac. No web UI.

    uv run live-click            # clicks
    uv run live-click --dry-run  # only reports

Loop:
  1. Push-to-talk (default): hold SPACE while you speak. On release, that
     audio is transcribed once with local whisper (``asr.Transcriber``).
     While the script runs, plain space is swallowed system-wide (Cmd/Ctrl/
     Option+space still pass through); taps shorter than ``--min-hold`` do
     nothing.
  2. ``--auto-listen`` instead listens all the time and sends a sentence after
     a ``--pause`` of silence (or ``--max-sentence`` seconds of talk).
  3. (Only with ``--click-word``: unless the sentence contains click / tap /
     press / klick / drück, it stops here, without a screenshot or Jev call.)
  4. The main display is captured (``screencapture``) and sent to Jev on
     OpenRouter: pass 1 finds the element (presence + Box), pass 2 checks box
     correctness, click intent and reversibility (``jev_click``).
  5. ``click``    -> the centre of the box is clicked.
     ``ask_user`` -> irreversible: shown with a ? in the overlay, never clicked.
     anything else -> reported, nothing clicked.

Safety: after each click (or answered prompt) the audio is cleared, so one
spoken command cannot fire twice. To stop at once: press q (anywhere, while
the overlay is open), Ctrl-C, or move the mouse into the top-left corner.

Every check sends a screenshot of your main display to OpenRouter / TypeSafe.

macOS permissions for the terminal app running this: Microphone, Screen
Recording (otherwise screenshots show only the desktop) and Accessibility
(otherwise clicks are silently dropped).
"""

from __future__ import annotations

import argparse
import collections
import io
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
import Quartz

from live_click.asr import Transcriber
from live_click.jev_click import (
    JevClickPipeline,
    _png_bytes,
    decide,
    explicit_click,
    prepare_image,
)
from live_click.overlay import Overlay

RATE = 16000
FRAME_S = 0.03   # voice detection frame
CORNER_PX = 5    # failsafe: mouse within this many points of (0, 0) stops us


# --------------------------------------------------------------------------- #
#  Transcript trigger                                                         #
# --------------------------------------------------------------------------- #


def words(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", (text or "").lower()).split()


# --------------------------------------------------------------------------- #
#  Microphone                                                                 #
# --------------------------------------------------------------------------- #


class Mic:
    """Keeps the most recent ``keep_s`` seconds of 16 kHz mono audio."""

    def __init__(self, keep_s: float) -> None:
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._frames = 0
        self._cap = int(keep_s * RATE)
        self._lock = threading.Lock()
        self._stream = sd.InputStream(
            samplerate=RATE, channels=1, dtype="float32", callback=self._callback
        )

    def _callback(self, data, _frames, _time, status) -> None:  # noqa: ANN001
        if status:
            print(f"  [mic] {status}", file=sys.stderr)
        with self._lock:
            self._chunks.append(data[:, 0].copy())
            self._frames += len(data)
            while self._frames > self._cap and len(self._chunks) > 1:
                self._frames -= len(self._chunks.popleft())

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._frames = 0

    def last(self, seconds: float) -> np.ndarray:
        with self._lock:
            audio = np.concatenate(list(self._chunks)) if self._chunks else np.zeros(0, np.float32)
        return audio[-int(seconds * RATE):]


def frame_rms(samples: np.ndarray) -> np.ndarray:
    frame = int(FRAME_S * RATE)
    n = len(samples) // frame
    if n == 0:
        return np.zeros(0, np.float32)
    tail = samples[len(samples) - n * frame:]
    return np.sqrt(np.mean(tail.reshape(n, frame) ** 2, axis=1))


def voice_threshold(rms: np.ndarray, fixed: float | None) -> float:
    """Loudness that counts as voice. Adapts to the room unless ``--voice-rms``.

    Background noise = the quiet end of the last seconds (20th percentile of
    30 ms frames); voice is anything clearly above it. Errs towards "voice",
    because a missed command is worse than an extra (cheap) check.
    """
    if fixed is not None:
        return fixed
    if len(rms) == 0:
        return 0.004
    noise = float(np.percentile(rms, 20))
    return max(0.003, noise * 2.5)


def seconds_since_voice(rms: np.ndarray, threshold: float) -> float:
    """Seconds since the last 30 ms frame at or above ``threshold``; inf if none."""
    voiced = np.flatnonzero(rms >= threshold)
    if len(voiced) == 0:
        return float("inf")
    return (len(rms) - 1 - int(voiced[-1])) * FRAME_S


def to_wav(samples: np.ndarray) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.tobytes())
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
#  Screen                                                                     #
# --------------------------------------------------------------------------- #


def screenshot() -> bytes:
    """PNG of the main display (Retina pixels)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "screen.png"
        subprocess.run(
            ["screencapture", "-x", "-m", "-t", "png", str(path)], check=True
        )
        return path.read_bytes()


def screen_points() -> tuple[float, float]:
    """Main display size in points: the coordinate space mouse events use."""
    bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
    return bounds.size.width, bounds.size.height


def accessibility_trusted() -> bool:
    """Without Accessibility, macOS drops posted clicks silently."""
    import ctypes

    lib = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    )
    lib.AXIsProcessTrusted.restype = ctypes.c_bool
    return bool(lib.AXIsProcessTrusted())


def mouse_position() -> tuple[float, float]:
    location = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    return location.x, location.y


SPACE_KEYCODE = 49


class SpaceKey:
    """Push-to-talk on the spacebar, swallowed system-wide while we run.

    A keyboard event tap (needs Accessibility, like clicking does) sees every
    key press first. Space down/up only flips ``held``; the event is dropped,
    so the frontmost app never scrolls or flips a slide. Space with Cmd, Ctrl
    or Option passes through (Spotlight etc. keep working).
    """

    def __init__(self) -> None:
        self._held = threading.Event()
        self._tap = None

    def held(self) -> bool:
        return self._held.is_set()

    def install(self) -> bool:
        """Create the tap on the main run loop. False if macOS refused."""
        mask = Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown) | Quartz.CGEventMaskBit(Quartz.kCGEventKeyUp)
        self._tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap, Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionDefault, mask, self._callback, None,
        )
        if self._tap is None:
            return False
        source = Quartz.CFMachPortCreateRunLoopSource(None, self._tap, 0)
        Quartz.CFRunLoopAddSource(Quartz.CFRunLoopGetMain(), source, Quartz.kCFRunLoopCommonModes)
        Quartz.CGEventTapEnable(self._tap, True)
        return True

    def _callback(self, _proxy, kind, event, _refcon):
        if kind in (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput):
            Quartz.CGEventTapEnable(self._tap, True)  # macOS switched us off: back on
            return event
        if Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode) != SPACE_KEYCODE:
            return event
        modifiers = (Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskControl
                     | Quartz.kCGEventFlagMaskAlternate)
        if Quartz.CGEventGetFlags(event) & modifiers:
            return event
        if kind == Quartz.kCGEventKeyDown:
            self._held.set()
        elif kind == Quartz.kCGEventKeyUp:
            self._held.clear()
        return None  # swallowed


def in_failsafe_corner() -> bool:
    x, y = mouse_position()
    return x <= CORNER_PX and y <= CORNER_PX


def click(x: float, y: float) -> None:
    point = Quartz.CGPointMake(x, y)
    for kind in (
        Quartz.kCGEventMouseMoved,
        Quartz.kCGEventLeftMouseDown,
        Quartz.kCGEventLeftMouseUp,
    ):
        event = Quartz.CGEventCreateMouseEvent(None, kind, point, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(0.05)


# --------------------------------------------------------------------------- #
#  Stopping                                                                   #
# --------------------------------------------------------------------------- #


def quit_now(reason: str) -> None:
    """Exit immediately, from any thread.

    The worker may be stuck in whisper, an OpenRouter request or ``input()``;
    waiting for it is what made stopping slow. The OS releases the mic.
    """
    print(f"\nStopped: {reason}.", flush=True)
    os._exit(0)


def watch_corner() -> None:
    while True:
        if in_failsafe_corner():
            quit_now("mouse in the top-left corner")
        time.sleep(0.05)


# --------------------------------------------------------------------------- #
#  Main loop                                                                  #
# --------------------------------------------------------------------------- #


def describe(result: dict) -> str:
    locate, verdict = result["locate"], result["verify"] or {}
    parts = [f"present {locate['present_probability']:.2f}"]
    if verdict:
        parts += [
            f"box {verdict['box_probability']:.2f}",
            f"click {verdict['click_probability']:.2f}",
            f"reversible {verdict['reversible_probability']:.2f}",
        ]
    elapsed = locate["elapsed"] + (verdict.get("elapsed") or 0)
    return " · ".join(parts) + f" · {elapsed:.1f}s"


def handle(pipeline: JevClickPipeline, overlay, instruction: str,
           args: argparse.Namespace, stats: dict) -> bool:
    """Both passes on a fresh screenshot. Returns True if the audio should reset."""
    if args.click_word and not explicit_click(instruction):
        # No "click" said: no screenshot, no Jev call, nothing clicked.
        print("  -> no_click  no click word (click / tap / press)")
        overlay.update(state="no_click", asked=instruction, action="no_click",
                       action_detail="no click word said (click / tap / press)")
        return False
    width, height = screen_points()
    stats["checks"] += 1
    overlay.update(
        state="locating", asked=instruction, checks=stats["checks"], error=None,
        found=None, present_p=None, box_conf=None, box_1000=None, box_norm=None,
        target=None, image_px=None, t_locate=None, box_p=None, click_p=None,
        rev_p=None, verify_conf=None, t_verify=None, action=None, action_detail=None,
    )
    with overlay.hidden():
        time.sleep(0.08)  # let the window server drop the overlay
        shot = screenshot()
    image = prepare_image(shot)
    located = pipeline.locate(image, instruction)
    x1, y1, x2, y2 = located["box"]
    cx, cy = (x1 + x2) / 2 * width, (y1 + y2) / 2 * height
    target = f"({cx:.0f}, {cy:.0f})"
    overlay.update(
        found=located["found"], present_p=located["present_probability"],
        box_conf=located["box_confidence"], box_1000=[v * 1000 for v in located["box"]],
        box_norm=located["box"], target=target, image_px=f"{image.width}x{image.height}",
        t_locate=located["elapsed"], jev_model=located["model"],
    )

    verdict = None
    if located["found"]:
        overlay.update(state="verifying")
        verdict = pipeline.verify(_png_bytes(image), located["box"], instruction)
        overlay.update(
            box_p=verdict["box_probability"], click_p=verdict["click_probability"],
            rev_p=verdict["reversible_probability"], verify_conf=verdict["confidence"],
            t_verify=verdict["elapsed"],
        )
    action = decide(located["found"], verdict, instruction, args.click_word)
    result = {"locate": located, "verify": verdict}
    print(f"  -> {action:9s} {describe(result)}")
    detail = {
        "click": f"at {target}",
        "ask_user": f"irreversible, not clicked ({target})",
        "no_click": "Jev: no explicit click request",
        "wrong_box": "verifier rejected the box",
        "not_found": "not on screen",
    }[action]
    overlay.update(state=action, action=action, action_detail=detail)

    if action == "ask_user":
        # Irreversible (send, delete, buy …): never clicked, no prompt. The
        # audio is still cleared so the same sentence doesn't fire again.
        print(f"     irreversible: not clicking {target}")
        return True
    if action != "click":
        return False
    if args.dry_run:
        print(f"     dry run: would click {target}")
        overlay.update(state="would click", action_detail=f"dry run, {target}")
        return True
    if args.confirm_all:
        overlay.update(state="waiting for y/n", action_detail="answer in the terminal")
        answer = input(f"     confirm: click {target} for \"{instruction}\"? [y/N] ")
        if answer.strip().lower() not in {"y", "yes"}:
            print("     skipped")
            overlay.update(state="skipped", action_detail=f"declined, {target}")
            return True
    if in_failsafe_corner():
        quit_now("mouse in the failsafe corner")
    if hasattr(overlay, "current") and not overlay.current():
        print(f"     superseded by a newer sentence: not clicking {target}")
        return False
    click(cx, cy)
    stats["clicks"] += 1
    print(f"     clicked {target}")
    overlay.update(state="clicked", clicks=stats["clicks"], action_detail=f"clicked {target}")
    return True


class Whisper:
    """Transcription without blocking the loop that watches for the pause.

    While you talk, a background preview keeps the overlay's transcript fresh.
    When the pause comes, a preview that already covers the end of the
    sentence is reused, so Jev starts without another whisper run.
    """

    MARGIN_S = 0.15  # a preview must have started this long after the last voice

    def __init__(self, transcriber, language, overlay) -> None:
        self._transcriber = transcriber
        self._language = language
        self._overlay = overlay
        self._lock = threading.Lock()  # one whisper run at a time
        self._job: threading.Thread | None = None
        self._last: tuple[str, float] | None = None  # (text, snapshot time)

    def _run(self, samples: np.ndarray) -> tuple[str, float]:
        with self._lock:
            result = self._transcriber.transcribe(to_wav(samples), self._language)
        self._overlay.update(t_asr=f"{result['elapsed']:.2f}s")
        return re.sub(r"\s+", " ", result["text"]).strip(), result["elapsed"]

    def preview(self, samples: np.ndarray, taken: float) -> None:
        if self._job is not None and self._job.is_alive():
            return

        def work() -> None:
            text, _ = self._run(samples)
            self._last = (text, taken)
            self._overlay.update(heard=text)

        self._job = threading.Thread(target=work, daemon=True)
        self._job.start()

    def final(self, samples: np.ndarray, speech_end: float) -> tuple[str, bool]:
        """Text of the finished sentence, and whether a preview was reused."""
        if self._job is not None:
            self._job.join()
        if self._last and self._last[1] >= speech_end + self.MARGIN_S:
            return self._last[0], True
        text, _ = self._run(samples)
        return text, False

    def once(self, samples: np.ndarray) -> str:
        return self._run(samples)[0]

    def reset(self) -> None:
        self._last = None


class Rounds:
    """Jev rounds run in parallel, one thread per finished sentence.

    The newest sentence wins: once a newer round starts, older ones may still
    finish their requests, but they no longer touch the overlay and never
    click. Listening and whisper never wait for Jev.
    """

    def __init__(self, overlay) -> None:
        self._overlay = overlay
        self._latest = 0
        self._lock = threading.Lock()
        self.reset = threading.Event()  # set by a round that acted: clear audio

    def start(self, work) -> None:
        with self._lock:
            self._latest += 1
            number = self._latest
        view = _RoundOverlay(self._overlay, lambda: number == self._latest)
        threading.Thread(target=work, args=(view,), daemon=True).start()


class _RoundOverlay:
    """The overlay as one round sees it: silent once a newer round exists."""

    def __init__(self, overlay, current) -> None:
        self._overlay = overlay
        self.current = current

    def update(self, **values) -> None:
        if self.current():
            self._overlay.update(**values)

    def hidden(self):
        return self._overlay.hidden()


def listen(pipeline, transcriber, overlay, args, space: "SpaceKey | None" = None) -> None:
    mic = Mic(keep_s=max(args.window, args.max_hold) + 2)
    mic.start()
    handled_at = time.monotonic()  # audio before this belongs to old sentences
    speaking_since: float | None = None
    whisper = Whisper(transcriber, args.language, overlay)
    rounds = Rounds(overlay)
    stats = {"checks": 0, "clicks": 0}
    started = time.time()
    warned_mute = False
    press_at: float | None = None  # push-to-talk: when the button went down

    def launch(text: str) -> None:
        print(f"heard: \"{text}\"")

        def work(view) -> None:
            try:
                acted = handle(pipeline, view, text, args, stats)
            except (RuntimeError, ValueError, LookupError, subprocess.CalledProcessError) as exc:
                print(f"  !! {exc}")
                view.update(state="error", error=str(exc)[:300])
                return
            if acted and view.current():
                rounds.reset.set()

        rounds.start(work)

    try:
        while True:
            time.sleep(args.tick)
            if rounds.reset.is_set():
                # A round clicked (or decided): one spoken command, one action.
                rounds.reset.clear()
                mic.clear()
                whisper.reset()
                handled_at = time.monotonic()
                speaking_since = None
                overlay.update(heard="", trigger="audio cleared after action")
            samples = mic.last(args.window)
            taken = time.monotonic()
            # Denied microphone access is silent on macOS: exact zeros, no error.
            if not warned_mute and time.time() - started > 3 and len(samples) and not samples.any():
                warned_mute = True
                app = os.environ.get("TERM_PROGRAM", "your terminal app")
                message = (
                    f"Microphone delivers only zeros: macOS is blocking it. Allow "
                    f"'{app}' in System Settings > Privacy & Security > Microphone, "
                    "then quit and reopen it."
                )
                print(f"  !! {message}")
                overlay.update(state="error", error=message)
            level = float(np.sqrt(np.mean(samples**2))) if len(samples) else 0.0
            overlay.update(mic_level=min(1.0, level * 12))

            if not args.auto_listen:
                # Push-to-talk: record while the button is held, transcribe once
                # on release. Whisper never runs while you talk.
                if space.held():
                    if press_at is None:
                        press_at = taken
                        overlay.update(state="recording", heard="",
                                       trigger="recording… release space to send")
                    if taken - press_at < args.max_hold:
                        continue
                if press_at is None:
                    continue
                held, start_at, press_at = taken - press_at, press_at, None
                if held < args.min_hold:
                    overlay.update(state="listening", trigger=f"held {held:.2f}s: too short, ignored")
                    continue
                time.sleep(0.2)  # the tail of the last word
                segment = mic.last(time.monotonic() - start_at + 0.25)
                overlay.update(state="transcribing", trigger=f"held {held:.1f}s → transcribing…")
                text = whisper.once(segment)
                overlay.update(heard=text, trigger=f"held {held:.1f}s → run" if text else "heard nothing")
                if text:
                    launch(text)
                else:
                    overlay.update(state="listening")
                continue

            # Only audio since the last handled sentence (plus a little lead-in):
            # every sentence is judged on its own, nothing is compared.
            fresh = min(args.window, taken - handled_at + 0.3)
            segment = samples[-int(fresh * RATE):] if fresh > 0 else samples[:0]
            if len(segment) < RATE * 0.3:
                continue
            rms = frame_rms(samples)
            threshold = voice_threshold(rms, args.voice_rms)
            silence = seconds_since_voice(frame_rms(segment), threshold)
            if silence == float("inf"):
                speaking_since = None
                overlay.update(trigger=f"quiet (voice ≥ {threshold:.3f}) → idle")
                continue
            if speaking_since is None:
                speaking_since = taken
            long_talk = taken - speaking_since > args.max_sentence
            if silence < args.pause and not long_talk:
                # Still talking: refresh the overlay's transcript in the
                # background, send nothing yet.
                whisper.preview(segment, taken)
                overlay.update(trigger="speaking… waiting for a pause")
                continue
            # A pause (or a long stretch of talk): the sentence is finished.
            speaking_since = None
            handled_at = taken
            text, reused = whisper.final(segment, taken - silence)
            overlay.update(
                heard=text,
                trigger=("talked > {:.0f}s → run".format(args.max_sentence) if long_talk
                         else f"pause {silence:.1f}s → run")
                + (" (preview reused)" if reused else ""),
            )
            if not text:
                continue
            launch(text)
    except KeyboardInterrupt as exc:
        print(f"\nStopped{f': {exc}' if str(exc) else ''}.")
    except Exception as exc:  # noqa: BLE001 - keep the overlay honest
        print(f"\nCrashed: {exc!r}", file=sys.stderr)
        raise
    finally:
        mic.stop()
        overlay.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="report, never click")
    parser.add_argument("--click-word", action="store_true",
                        help="only act on sentences that say click / tap / press (klick / drück)")
    parser.add_argument("--confirm-all", action="store_true", help="ask y/N before every click")
    parser.add_argument("--min-hold", type=float, default=0.25,
                        help="push-to-talk: shorter space taps are ignored")
    parser.add_argument("--max-hold", type=float, default=20.0,
                        help="push-to-talk: send after this many seconds even if still held")
    parser.add_argument("--auto-listen", action="store_true",
                        help="always listen and send on pauses (no push-to-talk)")
    parser.add_argument("--window", type=float, default=12.0, help="seconds of audio transcribed")
    parser.add_argument("--tick", type=float, default=0.1, help="seconds between audio checks")
    parser.add_argument("--pause", type=float, default=0.5,
                        help="seconds of silence that end a sentence and send it to Jev")
    parser.add_argument("--voice-rms", type=float, default=None,
                        help="fixed loudness that counts as voice (default: adapts to the room)")
    parser.add_argument("--max-sentence", type=float, default=6.0,
                        help="run after this many seconds of talk even without a pause")
    parser.add_argument("--language", default=None, help="whisper language, e.g. en or de")
    args = parser.parse_args()

    pipeline = JevClickPipeline()
    if not pipeline.api_key:
        print("No OPENROUTER_API_KEY (set it in .env.local).", file=sys.stderr)
        return 2

    print("Loading whisper…")
    transcriber = Transcriber(device="mps")
    transcriber.load()
    if transcriber.state != "ready":
        print(f"whisper failed: {transcriber.error}", file=sys.stderr)
        return 2
    # mlx-whisper fetches its weights on the first transcription. Do that now,
    # with the download progress bar in this terminal, not on the first command.
    print(
        f"Preparing {transcriber.model_id} (first run downloads ~1.6 GB; "
        "progress shows below)…",
        flush=True,
    )
    warm = time.perf_counter()
    transcriber.transcribe(to_wav(np.zeros(RATE, dtype=np.float32)))
    print(f"Whisper ready in {time.perf_counter() - warm:.1f}s.", flush=True)

    if not args.dry_run and not accessibility_trusted():
        app = os.environ.get("TERM_PROGRAM", "your terminal app")
        print(
            f"!! Accessibility is off for '{app}': macOS will drop every click "
            "silently. Allow it in System Settings > Privacy & Security > "
            "Accessibility, then quit and reopen it.\n",
            flush=True,
        )
    width, height = screen_points()
    mode = "DRY RUN" if args.dry_run else "LIVE · clicks"
    print(
        f"{mode} · whisper {transcriber.model_id} · {pipeline.model} · "
        f"screen {width:.0f}x{height:.0f} pt\n"
        "Screenshots of the main display go to OpenRouter on every check.\n"
        + ("Speak a command." if args.auto_listen else
           "Hold SPACE while you speak, release to send (space is blocked for other apps).")
        + " Stop: q, Ctrl-C, or mouse to the top-left corner.\n"
    )

    overlay = Overlay()
    overlay.on_quit(quit_now)
    overlay.update(
        state="listening", mode=mode, threshold=pipeline.threshold,
        whisper_model=(transcriber.model_id or "").split("/")[-1],
        jev_model=pipeline.model, screen=f"{width:.0f}x{height:.0f} pt",
        checks=0, clicks=0,
    )
    space = None
    if not args.auto_listen:
        space = SpaceKey()
        if not space.install():
            print(
                "!! Could not watch the spacebar: macOS refused the keyboard tap. Allow "
                f"'{os.environ.get('TERM_PROGRAM', 'your terminal app')}' in System Settings > "
                "Privacy & Security > Accessibility (and Input Monitoring), then quit and "
                "reopen it. Or run with --auto-listen.",
                file=sys.stderr,
            )
            return 2
    worker = threading.Thread(
        target=listen, args=(pipeline, transcriber, overlay, args, space), daemon=True
    )
    worker.start()
    threading.Thread(target=watch_corner, daemon=True).start()
    try:
        overlay.run()  # main thread: AppKit event loop until stop()
    except KeyboardInterrupt:
        pass
    quit_now("event loop ended")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
