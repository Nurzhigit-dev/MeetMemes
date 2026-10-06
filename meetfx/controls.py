"""Clickable buttons under the preview window, and system-wide hotkeys (Windows)."""
from __future__ import annotations

import ctypes
import queue
import sys
import threading
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _mix(color, other, k):
    return tuple(int(c + (o - c) * k) for c, o in zip(color, other))


def _rounded_rect(img, x0, y0, x1, y1, r, color):
    r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


@dataclass(eq=False)
class Button:
    action: str
    label: str | Callable[[], str]
    hint: str
    color: tuple[int, int, int]                       # BGR
    enabled: Callable[[], bool] = lambda: True
    active: Callable[[], bool] = lambda: False        # drawn "switched on" (white outline)
    weight: float = 1.0                               # relative width
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)    # where it was last drawn (window-image pixels)


class Toolbar:
    """Buttons drawn in a strip under the preview. OpenCV has no real buttons, so clicks arrive
    through its mouse callback (in image coordinates, even when the window is resized)."""

    def __init__(self, buttons: list[Button], footer: str = ""):
        self.buttons = buttons
        self.footer = footer
        self.hover: Button | None = None
        self.pressed: Button | None = None
        self._clicks: list[str] = []

    def height(self, width: int) -> int:
        return round((100 if self.footer else 78) * width / 960)

    def draw(self, strip: np.ndarray, y_offset: int) -> None:
        """Draw into `strip`, the toolbar area that starts `y_offset` pixels down the window image."""
        h, w = strip.shape[:2]
        s = w / 960
        strip[:] = (30, 30, 30)
        pad, gap = round(10 * s), round(8 * s)
        footer_h = round(22 * s) if self.footer else 0
        bh = h - 2 * pad - footer_h
        avail = w - 2 * pad - gap * (len(self.buttons) - 1)
        total = sum(b.weight for b in self.buttons)
        x = pad
        for b in self.buttons:
            bw = round(avail * b.weight / total)
            b.rect = (x, y_offset + pad, x + bw, y_offset + pad + bh)
            self._draw_button(strip, b, x, pad, x + bw, pad + bh, s)
            x += bw + gap
        if self.footer:
            cv2.putText(strip, self.footer, (pad, h - round(9 * s)), FONT, 0.42 * s, (150, 150, 150), 1, cv2.LINE_AA)

    def _draw_button(self, img, b: Button, x0, y0, x1, y1, s) -> None:
        enabled, active = b.enabled(), b.active()
        color = b.color if (enabled or active) else (70, 70, 70)
        if enabled and b is self.pressed:
            color = _mix(color, (0, 0, 0), 0.3)
        elif enabled and b is self.hover:
            color = _mix(color, (255, 255, 255), 0.2)
        r = round(9 * s)
        if active:
            _rounded_rect(img, x0, y0, x1, y1, r, (255, 255, 255))
            edge = max(2, round(3 * s))
            _rounded_rect(img, x0 + edge, y0 + edge, x1 - edge, y1 - edge, max(0, r - edge), color)
        else:
            _rounded_rect(img, x0, y0, x1, y1, r, color)

        label = b.label() if callable(b.label) else b.label
        text_color = (255, 255, 255) if (enabled or active) else (150, 150, 150)
        ls, hs = 0.62 * s, 0.44 * s
        lthick = 2 if ls >= 0.5 else 1
        (lw, lh), _ = cv2.getTextSize(label, FONT, ls, lthick)
        (hw, hh), _ = cv2.getTextSize(b.hint, FONT, hs, 1) if b.hint else ((0, 0), 0)
        spacing = round(7 * s) if b.hint else 0
        top = y0 + ((y1 - y0) - (lh + spacing + hh)) // 2
        cx = (x0 + x1) // 2
        cv2.putText(img, label, (cx - lw // 2, top + lh), FONT, ls, text_color, lthick, cv2.LINE_AA)
        if b.hint:
            cv2.putText(img, b.hint, (cx - hw // 2, top + lh + spacing + hh), FONT, hs,
                        _mix(text_color, (0, 0, 0), 0.15), 1, cv2.LINE_AA)

    def _hit(self, x: int, y: int) -> Button | None:
        for b in self.buttons:
            x0, y0, x1, y1 = b.rect
            if x0 <= x < x1 and y0 <= y < y1:
                return b
        return None

    def on_mouse(self, event, x, y, _flags, _param) -> None:
        hit = self._hit(x, y)
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover = hit
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.pressed = hit
        elif event == cv2.EVENT_LBUTTONUP:
            if hit is not None and hit is self.pressed and hit.enabled():
                self._clicks.append(hit.action)
            self.pressed = None

    def clicks(self) -> list[str]:
        out, self._clicks = self._clicks, []
        return out


# ----- system-wide hotkeys ---------------------------------------------------------------------

_MODIFIERS = {"ctrl": 0x2, "control": 0x2, "alt": 0x1, "shift": 0x4, "win": 0x8}
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY, _WM_QUIT = 0x0312, 0x0012


def parse_hotkey(text: str) -> tuple[int, int] | None:
    """'ctrl+alt+b' -> (modifier flags, virtual-key code). Keys: a-z, 0-9, f1-f24."""
    parts = [p.strip().lower() for p in text.split("+") if p.strip()]
    if len(parts) < 2 or any(p not in _MODIFIERS for p in parts[:-1]):
        return None
    mods = 0
    for p in parts[:-1]:
        mods |= _MODIFIERS[p]
    key = parts[-1]
    if len(key) == 1 and key.isascii() and key.isalnum():
        return mods, ord(key.upper())
    if key[0] == "f" and key[1:].isdigit() and 1 <= int(key[1:]) <= 24:
        return mods, 0x70 + int(key[1:]) - 1
    return None


def pretty_hotkey(text: str) -> str:
    return "+".join(p.strip().capitalize() for p in text.split("+"))


class GlobalHotkeys:
    """Shortcuts that work in any app (so you can stay in Meet), via Win32 RegisterHotKey.

    The hotkeys belong to a small background thread with its own message loop; presses are
    queued and picked up with poll().
    """

    def __init__(self, bindings: dict[str, str]):  # action -> "ctrl+alt+b"
        self.registered: dict[str, str] = {}
        self.failed: list[str] = []
        self._events: queue.Queue[str] = queue.Queue()
        self._thread_id = None
        if sys.platform != "win32" or not bindings:
            return
        ready = threading.Event()
        threading.Thread(target=self._run, args=(bindings, ready), daemon=True).start()
        ready.wait(2.0)

    def _run(self, bindings: dict[str, str], ready: threading.Event) -> None:
        import ctypes.wintypes

        user32 = ctypes.windll.user32
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        ids = {}
        for i, (action, text) in enumerate(bindings.items(), start=1):
            parsed = parse_hotkey(text)
            if parsed and user32.RegisterHotKey(None, i, parsed[0] | _MOD_NOREPEAT, parsed[1]):
                ids[i] = action
                self.registered[action] = text
            else:
                self.failed.append(text)  # bad spelling, or another app already owns it
        ready.set()
        msg = ctypes.wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == _WM_HOTKEY and msg.wParam in ids:
                self._events.put(ids[msg.wParam])
        for i in ids:
            user32.UnregisterHotKey(None, i)

    def poll(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                return out

    def close(self) -> None:
        if self._thread_id:
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
