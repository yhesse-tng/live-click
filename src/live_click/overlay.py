"""Glass debug overlay for ``scripts/live_click.py`` (macOS, PyObjC).

Two click-through, non-activating windows:
  * a panel on the right edge (Liquid Glass ``NSGlassEffectView`` when AppKit
    has it, else a HUD ``NSVisualEffectView``) with every number the web UI
    shows: transcript, question, pass 1 (presence, box, confidence), pass 2
    (box / click / reversible probabilities vs. threshold), action, timings,
    models;
  * a full-screen layer that outlines the current box, like the web UI does.

AppKit lives on the main thread: call :meth:`Overlay.run` there and drive it
from a worker thread with :meth:`update` and :meth:`hidden` (both thread-safe).
"""

from __future__ import annotations

import math
import os
import threading
from contextlib import contextmanager
from typing import Any, Callable

import AppKit
import Quartz
from Foundation import NSMakeRect, NSObject
from PyObjCTools import AppHelper

PANEL_WIDTH = 380
MARGIN = 16
PAD = 20

STATE_COLORS = {
    "listening": AppKit.NSColor.systemBlueColor,
    "transcribing": AppKit.NSColor.systemBlueColor,
    "recording": AppKit.NSColor.systemRedColor,
    "locating": AppKit.NSColor.systemPurpleColor,
    "verifying": AppKit.NSColor.systemPurpleColor,
    "click": AppKit.NSColor.systemGreenColor,
    "clicked": AppKit.NSColor.systemGreenColor,
    "would click": AppKit.NSColor.systemGreenColor,
    "ask_user": AppKit.NSColor.systemOrangeColor,
    "waiting for y/n": AppKit.NSColor.systemOrangeColor,
    "wrong_box": AppKit.NSColor.systemRedColor,
    "no_click": AppKit.NSColor.systemGrayColor,
    "not_found": AppKit.NSColor.systemGrayColor,
    "skipped": AppKit.NSColor.systemGrayColor,
    "error": AppKit.NSColor.systemRedColor,
}


def _font(size: float, weight: float = AppKit.NSFontWeightRegular, mono: bool = False):
    if mono:
        return AppKit.NSFont.monospacedSystemFontOfSize_weight_(size, weight)
    return AppKit.NSFont.systemFontOfSize_weight_(size, weight)


def _bar(p: float | None, width: int = 14) -> str:
    if p is None:
        return "·" * width
    filled = round(max(0.0, min(1.0, p)) * width)
    return "█" * filled + "░" * (width - filled)


class _Text:
    """Small builder for the panel's attributed string."""

    def __init__(self) -> None:
        self.value = AppKit.NSMutableAttributedString.alloc().init()

    def add(self, text: str, size: float = 12, weight=AppKit.NSFontWeightRegular,
            color=None, mono: bool = False) -> "_Text":
        attrs = {
            AppKit.NSFontAttributeName: _font(size, weight, mono),
            AppKit.NSForegroundColorAttributeName: color or AppKit.NSColor.labelColor(),
        }
        self.value.appendAttributedString_(
            AppKit.NSAttributedString.alloc().initWithString_attributes_(text, attrs)
        )
        return self

    def section(self, title: str) -> "_Text":
        return self.add(f"\n{title.upper()}\n", 10, AppKit.NSFontWeightSemibold,
                        AppKit.NSColor.secondaryLabelColor())

    def row(self, label: str, value: str, color=None) -> "_Text":
        self.add(f"{label:<11}", 11, color=AppKit.NSColor.secondaryLabelColor(), mono=True)
        return self.add(f"{value}\n", 11, color=color, mono=True)

    def prob(self, label: str, p: float | None, threshold: float) -> "_Text":
        if p is None:
            return self.row(label, "–")
        ok = p >= threshold
        color = AppKit.NSColor.systemGreenColor() if ok else AppKit.NSColor.systemRedColor()
        return self.row(label, f"{_bar(p)} {p:5.2f} {'✓' if ok else '✗'}", color)


# ----------------------------------------------------------------------------
#  Animated target box (Core Animation: GPU-driven, no per-frame Python)
# ----------------------------------------------------------------------------

PROCESSING_STATES = {"locating", "verifying"}
OK_STATES = {"click", "clicked", "would click"}
ASK_STATES = {"ask_user", "waiting for y/n"}
BAD_STATES = {"wrong_box", "no_click", "not_found", "skipped", "error"}
BADGE = 36.0


def _cg(color, alpha: float = 1.0):
    return color.colorWithAlphaComponent_(alpha).CGColor()


def _spring(layer, key: str, value, from_value=None, damping: float = 17.0,
            stiffness: float = 190.0) -> None:
    """Move ``layer.key`` to ``value`` with a spring, starting from where it is
    *on screen* right now, so a box retargeted mid-flight never jumps."""
    if from_value is None:
        shown = layer.presentationLayer() or layer
        from_value = shown.valueForKeyPath_(key)
    Quartz.CATransaction.begin()
    Quartz.CATransaction.setDisableActions_(True)
    layer.setValue_forKeyPath_(value, key)
    Quartz.CATransaction.commit()
    anim = Quartz.CASpringAnimation.animationWithKeyPath_(key)
    anim.setFromValue_(from_value)
    anim.setToValue_(value)
    anim.setDamping_(damping)
    anim.setStiffness_(stiffness)
    anim.setMass_(1.0)
    anim.setDuration_(anim.settlingDuration())
    layer.addAnimation_forKey_(anim, key)


def _fade(layer, opacity: float, duration: float = 0.25) -> None:
    Quartz.CATransaction.begin()
    Quartz.CATransaction.setAnimationDuration_(duration)
    layer.setOpacity_(opacity)
    Quartz.CATransaction.commit()


def _point(x: float, y: float):
    return AppKit.NSValue.valueWithPoint_((x, y))


def _rect(w: float, h: float):
    return AppKit.NSValue.valueWithRect_(((0, 0), (w, h)))


class _BoxLayers:
    """Target box + status badge on a full-screen, click-through view.

    * a new box springs from where the old one is (or from the badge) to its
      new place;
    * while Jev works the box breathes and the badge spins;
    * the result pops in: a drawn checkmark, a question mark (asks first) or
      a cross, then the box fades away.
    """

    def __init__(self, view, scale: float) -> None:
        view.setWantsLayer_(True)
        self.root = view.layer()
        self.size = view.bounds().size
        self.scale = scale
        self.box_norm = None
        self.state = None
        self.badge_kind = None
        self.active = False   # a check (locating ...) is in progress or shown
        self.generation = 0

        self.box = Quartz.CALayer.layer()
        self.box.setCornerRadius_(10)
        self.box.setBorderWidth_(3)
        self.box.setOpacity_(0)
        self.box.setShadowOpacity_(0.35)
        self.box.setShadowRadius_(8)
        self.box.setShadowOffset_((0, 0))
        self.root.addSublayer_(self.box)

        self.label = Quartz.CATextLayer.layer()
        self.label.setFontSize_(13)
        self.label.setFont_(_font(13, AppKit.NSFontWeightSemibold))
        self.label.setForegroundColor_(AppKit.NSColor.whiteColor().CGColor())
        self.label.setCornerRadius_(7)
        self.label.setContentsScale_(scale)
        self.label.setAlignmentMode_(Quartz.kCAAlignmentCenter)
        self.label.setOpacity_(0)
        self.root.addSublayer_(self.label)

        self.badge = Quartz.CALayer.layer()
        self.badge.setBounds_(((0, 0), (BADGE, BADGE)))
        self.badge.setCornerRadius_(BADGE / 2)
        self.badge.setOpacity_(0)
        self.badge.setShadowOpacity_(0.4)
        self.badge.setShadowRadius_(6)
        self.badge.setShadowOffset_((0, -1))
        self.badge.setBorderWidth_(2)
        self.badge.setBorderColor_(AppKit.NSColor.whiteColor().CGColor())
        self.root.addSublayer_(self.badge)

        c = BADGE / 2
        self.spinner = self._shape(lambda p: Quartz.CGPathAddArc(
            p, None, c, c, c - 8, 0, 4.4, False))
        self.check = self._shape(lambda p: (
            Quartz.CGPathMoveToPoint(p, None, c - 8, c + 0.5),
            Quartz.CGPathAddLineToPoint(p, None, c - 2.5, c - 5.5),
            Quartz.CGPathAddLineToPoint(p, None, c + 8.5, c + 6.5)))
        self.cross = self._shape(lambda p: (
            Quartz.CGPathMoveToPoint(p, None, c - 6, c - 6),
            Quartz.CGPathAddLineToPoint(p, None, c + 6, c + 6),
            Quartz.CGPathMoveToPoint(p, None, c - 6, c + 6),
            Quartz.CGPathAddLineToPoint(p, None, c + 6, c - 6)))
        self.ask = Quartz.CATextLayer.layer()
        self.ask.setString_("?")
        self.ask.setFont_(_font(22, AppKit.NSFontWeightHeavy))
        self.ask.setFontSize_(22)
        self.ask.setAlignmentMode_(Quartz.kCAAlignmentCenter)
        self.ask.setForegroundColor_(AppKit.NSColor.whiteColor().CGColor())
        self.ask.setContentsScale_(scale)
        self.ask.setFrame_(((0, 3), (BADGE, BADGE - 4)))
        self.ask.setOpacity_(0)
        self.badge.addSublayer_(self.ask)

    def _shape(self, build):
        path = Quartz.CGPathCreateMutable()
        build(path)
        layer = Quartz.CAShapeLayer.layer()
        layer.setFrame_(((0, 0), (BADGE, BADGE)))
        layer.setPath_(path)
        layer.setFillColor_(None)
        layer.setStrokeColor_(AppKit.NSColor.whiteColor().CGColor())
        layer.setLineWidth_(3.5)
        layer.setLineCap_(Quartz.kCALineCapRound)
        layer.setLineJoin_(Quartz.kCALineJoinRound)
        layer.setContentsScale_(self.scale)
        layer.setOpacity_(0)
        self.badge.addSublayer_(layer)
        return layer

    # -- geometry (layer space has its origin bottom-left) ------------------
    def _box_geometry(self, norm):
        x1, y1, x2, y2 = norm
        w, h = self.size.width, self.size.height
        return ((x1 + x2) / 2 * w, h - (y1 + y2) / 2 * h), ((x2 - x1) * w, (y2 - y1) * h)

    def _mouse(self):
        p = AppKit.NSEvent.mouseLocation()
        return p.x, p.y

    def _on_screen(self, layer) -> bool:
        return (layer.presentationLayer() or layer).opacity() > 0.05

    # -- badge --------------------------------------------------------------
    def _badge(self, kind: str, color) -> None:
        if kind == self.badge_kind:
            return
        self.badge_kind = kind
        Quartz.CATransaction.begin()
        Quartz.CATransaction.setAnimationDuration_(0.2)
        self.badge.setBackgroundColor_(
            _cg(AppKit.NSColor.blackColor(), 0.55) if kind == "spin" else _cg(color, 0.95))
        for layer, name in ((self.spinner, "spin"), (self.check, "check"),
                            (self.cross, "cross"), (self.ask, "ask")):
            layer.setOpacity_(1.0 if kind == name else 0.0)
        Quartz.CATransaction.commit()
        _fade(self.badge, 1.0, 0.2)

        if kind == "spin":
            spin = Quartz.CABasicAnimation.animationWithKeyPath_("transform.rotation.z")
            spin.setFromValue_(0.0)
            spin.setToValue_(-2 * math.pi)
            spin.setDuration_(0.8)
            spin.setRepeatCount_(float("inf"))
            self.spinner.addAnimation_forKey_(spin, "spin")
            return
        self.spinner.removeAnimationForKey_("spin")
        # Result: pop the badge, and draw the check / cross stroke by stroke.
        _spring(self.badge, "transform.scale", 1.0, from_value=0.45,
                damping=11, stiffness=260)
        for layer in (self.check, self.cross):
            draw = Quartz.CABasicAnimation.animationWithKeyPath_("strokeEnd")
            draw.setFromValue_(0.0)
            draw.setToValue_(1.0)
            draw.setDuration_(0.35)
            draw.setBeginTime_(Quartz.CACurrentMediaTime() + 0.08)
            draw.setFillMode_(Quartz.kCAFillModeBackwards)
            draw.setTimingFunction_(Quartz.CAMediaTimingFunction.functionWithName_(
                Quartz.kCAMediaTimingFunctionEaseOut))
            layer.addAnimation_forKey_(draw, "draw")

    # -- box ----------------------------------------------------------------
    def _move_box(self, norm, color, label: str) -> None:
        center, (bw, bh) = self._box_geometry(norm)
        if self._on_screen(self.box):
            _spring(self.box, "position", _point(*center))
            _spring(self.box, "bounds", _rect(bw, bh))
        else:
            # Fly out of the badge (or the mouse) and grow into place.
            start = (self.badge.presentationLayer() or self.badge).position() \
                if self._on_screen(self.badge) else self._mouse()
            _spring(self.box, "position", _point(*center), from_value=_point(*start))
            _spring(self.box, "bounds", _rect(bw, bh), from_value=_rect(BADGE, BADGE))
        _spring(self.badge, "position", _point(*center))
        self._color(color)
        _fade(self.box, 1.0, 0.2)

        text = (label or "")[:60]
        if text:
            attrs = {AppKit.NSFontAttributeName: _font(13, AppKit.NSFontWeightSemibold)}
            tw = AppKit.NSAttributedString.alloc().initWithString_attributes_(
                text, attrs).size().width + 18
            self.label.setString_(text)
            top = center[1] + bh / 2
            y = top + 18 if top + 36 < self.size.height else center[1] - bh / 2 - 18
            x = min(max(center[0] - bw / 2 + tw / 2, tw / 2 + 4), self.size.width - tw / 2 - 4)
            Quartz.CATransaction.begin()
            Quartz.CATransaction.setDisableActions_(True)
            self.label.setBounds_(((0, 0), (tw, 24)))
            Quartz.CATransaction.commit()
            _spring(self.label, "position", _point(x, y))
            _fade(self.label, 1.0, 0.2)

    def _color(self, color) -> None:
        Quartz.CATransaction.begin()
        Quartz.CATransaction.setAnimationDuration_(0.3)
        self.box.setBorderColor_(_cg(color, 0.95))
        self.box.setBackgroundColor_(_cg(color, 0.13))
        self.box.setShadowColor_(_cg(color))
        self.label.setBackgroundColor_(_cg(color, 0.9))
        Quartz.CATransaction.commit()

    def _breathe(self, on: bool) -> None:
        if not on:
            self.box.removeAnimationForKey_("breathe")
            return
        if self.box.animationForKey_("breathe") is not None:
            return
        pulse = Quartz.CABasicAnimation.animationWithKeyPath_("borderWidth")
        pulse.setFromValue_(2.0)
        pulse.setToValue_(5.0)
        pulse.setDuration_(0.6)
        pulse.setAutoreverses_(True)
        pulse.setRepeatCount_(float("inf"))
        pulse.setTimingFunction_(Quartz.CAMediaTimingFunction.functionWithName_(
            Quartz.kCAMediaTimingFunctionEaseInEaseOut))
        self.box.addAnimation_forKey_(pulse, "breathe")

    def _fade_out_later(self, delay: float) -> None:
        generation = self.generation

        def fade() -> None:
            if generation != self.generation:
                return
            self.active = False
            self._breathe(False)
            for layer in (self.box, self.label, self.badge):
                _fade(layer, 0.0, 0.5)
            self.badge_kind = None

        AppHelper.callLater(delay, fade)

    # -- entry point (main thread) --------------------------------------------
    def update(self, state: str, norm, label: str, color) -> None:
        state_changed = state != self.state
        self.state = state
        if state in PROCESSING_STATES:
            color = AppKit.NSColor.systemPurpleColor()

        if state == "locating" and state_changed:
            self.generation += 1
            self.active = True
            self.box_norm = None
            if not self._on_screen(self.badge):
                Quartz.CATransaction.begin()
                Quartz.CATransaction.setDisableActions_(True)
                self.badge.setPosition_(
                    (self.box.presentationLayer() or self.box).position()
                    if self._on_screen(self.box) else self._mouse())
                Quartz.CATransaction.commit()
            self._badge("spin", color)
            if self._on_screen(self.box):
                self._color(AppKit.NSColor.systemPurpleColor())
                self._breathe(True)
                _fade(self.label, 0.0, 0.2)
            return
        if not self.active:
            return

        if norm and tuple(norm) != self.box_norm:
            self.box_norm = tuple(norm)
            self._move_box(norm, color, label)
        if state in PROCESSING_STATES:
            self._badge("spin", color)
            self._breathe(True)
            return
        if not state_changed:
            return
        self._breathe(False)
        if state in OK_STATES:
            self._color(AppKit.NSColor.systemGreenColor())
            self._badge("check", AppKit.NSColor.systemGreenColor())
            self._fade_out_later(2.5)
        elif state in ASK_STATES:
            self._color(AppKit.NSColor.systemOrangeColor())
            self._badge("ask", AppKit.NSColor.systemOrangeColor())
            if state == "ask_user":
                self._fade_out_later(2.5)
        elif state in BAD_STATES:
            if self.box_norm is None:
                _fade(self.box, 0.0, 0.3)
                _fade(self.label, 0.0, 0.3)
            else:
                self._color(color)
            self._badge("cross", color)
            self._fade_out_later(1.8)


def _clickthrough_window(frame, level) -> AppKit.NSPanel:
    window = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        frame,
        AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    window.setLevel_(level)
    window.setOpaque_(False)
    window.setBackgroundColor_(AppKit.NSColor.clearColor())
    window.setIgnoresMouseEvents_(True)
    window.setHidesOnDeactivate_(False)
    window.setCollectionBehavior_(
        AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
        | AppKit.NSWindowCollectionBehaviorStationary
        | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
    )
    # Keep the overlay out of screen captures where macOS honours this; we
    # also hide it around every screenshot, see Overlay.hidden().
    # OVERLAY_CAPTURABLE=1 lets screenshots see it (demos, recording slides).
    if os.environ.get("OVERLAY_CAPTURABLE") != "1":
        window.setSharingType_(AppKit.NSWindowSharingNone)
    return window


class Overlay:
    def __init__(self) -> None:
        self.info: dict[str, Any] = {"state": "starting"}
        self._app = AppKit.NSApplication.sharedApplication()
        self._app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

        screen = AppKit.NSScreen.mainScreen()
        full, visible = screen.frame(), screen.visibleFrame()
        self._visible = visible

        # Box layer over the whole screen.
        self._box_window = _clickthrough_window(full, AppKit.NSStatusWindowLevel)
        box_view = AppKit.NSView.alloc().initWithFrame_(
            NSMakeRect(0, 0, full.size.width, full.size.height)
        )
        self._box_window.setContentView_(box_view)
        self._boxes = _BoxLayers(box_view, screen.backingScaleFactor())
        self._box_window.orderFrontRegardless()

        # Glass panel on the right.
        height = visible.size.height - 2 * MARGIN
        frame = NSMakeRect(
            visible.origin.x + visible.size.width - PANEL_WIDTH - MARGIN,
            visible.origin.y + MARGIN,
            PANEL_WIDTH,
            height,
        )
        self._panel = _clickthrough_window(frame, AppKit.NSStatusWindowLevel + 1)
        self._panel.setHasShadow_(True)
        bounds = NSMakeRect(0, 0, PANEL_WIDTH, height)

        content = AppKit.NSView.alloc().initWithFrame_(bounds)
        self._content = content
        self._label = AppKit.NSTextField.labelWithString_("")
        self._label.setFrame_(NSMakeRect(PAD, PAD, PANEL_WIDTH - 2 * PAD, height - 2 * PAD))
        self._label.setMaximumNumberOfLines_(0)
        self._label.setPreferredMaxLayoutWidth_(PANEL_WIDTH - 2 * PAD)
        self._label.cell().setWraps_(True)
        self._label.setAlignment_(AppKit.NSTextAlignmentLeft)
        content.addSubview_(self._label)

        glass_cls = getattr(AppKit, "NSGlassEffectView", None)
        if glass_cls is not None:
            glass = glass_cls.alloc().initWithFrame_(bounds)
            glass.setCornerRadius_(26)
            glass.setContentView_(content)
            self.material = "liquid glass"
        else:
            glass = AppKit.NSVisualEffectView.alloc().initWithFrame_(bounds)
            glass.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
            glass.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
            glass.setState_(AppKit.NSVisualEffectStateActive)
            glass.setWantsLayer_(True)
            glass.layer().setCornerRadius_(26)
            glass.layer().setMasksToBounds_(True)
            glass.addSubview_(content)
            self.material = "vibrancy (no NSGlassEffectView)"
        self._panel.setContentView_(glass)
        self._panel.orderFrontRegardless()
        self._render()

    # -- thread-safe API --------------------------------------------------
    def update(self, **values: Any) -> None:
        AppHelper.callAfter(self._apply, dict(values))

    def call(self, fn: Callable[[], None]) -> None:
        AppHelper.callAfter(fn)

    @contextmanager
    def hidden(self):
        """Hide both windows (synchronously) for a screenshot."""
        self._on_main(lambda: self._set_alpha(0.0))
        try:
            yield
        finally:
            self._on_main(lambda: self._set_alpha(1.0))

    def on_quit(self, callback: Callable[[str], None], key: str = "q") -> None:
        """Call ``callback(reason)`` on the main thread when ``key`` is pressed
        anywhere (no Cmd/Ctrl/Option held), or on Ctrl-C in the terminal.

        The global key monitor needs Accessibility permission, which clicking
        needs anyway; the local one covers our own (rarely focused) windows.
        """
        blocked = (
            AppKit.NSEventModifierFlagCommand
            | AppKit.NSEventModifierFlagControl
            | AppKit.NSEventModifierFlagOption
        )

        def check(event) -> bool:
            if event.modifierFlags() & blocked:
                return False
            if (event.charactersIgnoringModifiers() or "").lower() != key:
                return False
            callback(f"'{key}' pressed")
            return True

        def local(event):
            return None if check(event) else event

        mask = AppKit.NSEventMaskKeyDown
        self._monitors = [
            AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(mask, check),
            AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(mask, local),
        ]
        # Python's own SIGINT handler never runs inside the Cocoa run loop;
        # a mach-port handler does.
        import signal

        from PyObjCTools import MachSignals

        MachSignals.signal(signal.SIGINT, lambda _sig: callback("Ctrl-C"))

    def run(self) -> None:
        AppHelper.runEventLoop()

    def stop(self) -> None:
        AppHelper.callAfter(AppHelper.stopEventLoop)

    # -- main thread ------------------------------------------------------
    def _on_main(self, fn: Callable[[], None]) -> None:
        done = threading.Event()

        def wrapped() -> None:
            try:
                fn()
            finally:
                done.set()

        AppHelper.callAfter(wrapped)
        done.wait(2.0)

    def _set_alpha(self, alpha: float) -> None:
        self._panel.setAlphaValue_(alpha)
        self._box_window.setAlphaValue_(alpha)
        self._panel.display()
        self._box_window.display()

    def _fit_panel(self, text) -> None:
        """Shrink the panel to its text, pinned to the top-right corner."""
        inner = PANEL_WIDTH - 2 * PAD
        needed = text.boundingRectWithSize_options_(
            (inner, 10000), AppKit.NSStringDrawingUsesLineFragmentOrigin
        ).size.height
        vis = self._visible
        height = min(vis.size.height - 2 * MARGIN, needed + 2 * PAD + 6)
        top = vis.origin.y + vis.size.height - MARGIN
        self._panel.setFrame_display_(
            NSMakeRect(self._panel.frame().origin.x, top - height, PANEL_WIDTH, height), True
        )
        self._content.setFrame_(NSMakeRect(0, 0, PANEL_WIDTH, height))
        self._label.setFrame_(NSMakeRect(PAD, PAD, inner, height - 2 * PAD))

    def _apply(self, values: dict[str, Any]) -> None:
        self.info.update(values)
        self._render()

    def _render(self) -> None:
        i = self.info
        state = str(i.get("state", ""))
        color = STATE_COLORS.get(state, AppKit.NSColor.labelColor)()
        thr = float(i.get("threshold") or 0.5)
        t = _Text()

        t.add("● ", 18, color=color).add(state.upper() + "\n", 18, AppKit.NSFontWeightBold)
        t.add(f"{i.get('mode', '')} · mic {_bar(i.get('mic_level'), 10)}\n", 11,
              color=AppKit.NSColor.secondaryLabelColor(), mono=True)

        t.section("Heard (last 12 s)")
        t.add(f"{i.get('heard') or '…'}\n", 13, color=AppKit.NSColor.secondaryLabelColor())
        if i.get("trigger"):
            t.add(f"{i['trigger']}\n", 10, color=AppKit.NSColor.tertiaryLabelColor())

        t.section("Asked")
        t.add(f"“{i.get('asked') or '–'}”\n", 14, AppKit.NSFontWeightSemibold)

        t.section("Pass 1 · locate (Jev Box)")
        found = i.get("found")
        t.row("found", "–" if found is None else ("yes" if found else "no"),
              None if found is None else
              (AppKit.NSColor.systemGreenColor() if found else AppKit.NSColor.systemRedColor()))
        t.prob("present", i.get("present_p"), thr)
        conf = i.get("box_conf")
        t.row("box conf", "–" if conf is None else f"{conf:.2f}")
        box = i.get("box_1000")
        t.row("box 0-1000", "–" if not box else "[" + ", ".join(f"{v:.0f}" for v in box) + "]")
        t.row("target pt", i.get("target") or "–")
        t.row("image px", i.get("image_px") or "–")
        t.row("time", f"{i['t_locate']:.2f}s" if i.get("t_locate") is not None else "–")

        t.section("Pass 2 · verify")
        t.prob("box right", i.get("box_p"), thr)
        t.prob("click want", i.get("click_p"), thr)
        t.prob("reversible", i.get("rev_p"), thr)
        vconf = i.get("verify_conf")
        t.row("confidence", "–" if vconf is None else f"{vconf:.2f}")
        t.row("threshold", f"{thr:.2f}")
        t.row("time", f"{i['t_verify']:.2f}s" if i.get("t_verify") is not None else "–")

        t.section("Action")
        action = i.get("action")
        t.add(f"{(action or '–').upper()}", 15, AppKit.NSFontWeightBold,
              color=STATE_COLORS.get(action or "", AppKit.NSColor.labelColor)())
        t.add(f"  {i.get('action_detail') or ''}\n", 11, color=AppKit.NSColor.secondaryLabelColor())

        if i.get("error"):
            t.section("Last error")
            t.add(f"{i['error']}\n", 11, color=AppKit.NSColor.systemRedColor())

        t.section("Session")
        t.row("checks", str(i.get("checks", 0)))
        t.row("clicks", str(i.get("clicks", 0)))
        t.row("whisper", f"{i.get('whisper_model') or '–'}  {i.get('t_asr', '')}")
        t.row("jev", str(i.get("jev_model") or "–"))
        t.row("screen", str(i.get("screen") or "–"))
        t.row("overlay", self.material if hasattr(self, "material") else "–")

        self._label.setAttributedStringValue_(t.value)
        self._fit_panel(t.value)

        # Box layer.
        norm = i.get("box_norm") if i.get("found") else None
        self._boxes.update(
            state, norm, i.get("asked") or "",
            STATE_COLORS.get(action or state, AppKit.NSColor.systemBlueColor)(),
        )
