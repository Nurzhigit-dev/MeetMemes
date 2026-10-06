"""Preview-window overlay (status, tracked hands, banners). None of this is sent to the call."""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, DARK = (255, 255, 255), (190, 190, 190), (60, 60, 60)
GREEN, ORANGE = (110, 230, 120), (60, 180, 255)
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))


def _text(img, s, x, y, scale, color=WHITE, thick=1):
    # Drop shadow at the same weight (a thicker copy would change glyph widths and misalign).
    off = max(1, round(scale * 2))
    cv2.putText(img, s, (int(x) + off, int(y) + off), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, thick, cv2.LINE_AA)


def _shade(img, x0, y0, x1, y1, strength=0.55):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = cv2.convertScaleAbs(img[y0:y1, x0:x1], alpha=1.0 - strength)


def draw_panel(img: np.ndarray, lines: list[str], bottom: bool = True) -> None:
    """A small block of monospace-ish text in the bottom-left (or top-right) corner, used for the face numbers."""
    H, W = img.shape[:2]
    s = max(W / 1280, 0.75)
    scale, line_h, pad = 0.5 * s, round(22 * s), round(10 * s)
    width = max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t in lines) + 2 * pad
    height = line_h * len(lines) + pad
    x0 = pad
    y0 = H - height - pad if bottom else pad
    _shade(img, x0, y0, x0 + width, y0 + height, 0.6)
    for i, t in enumerate(lines):
        _text(img, t, x0 + pad, y0 + line_h * (i + 1) - round(4 * s), scale, GREEN if t.endswith("ON") else WHITE)


def draw_hud(img: np.ndarray, status: list[tuple[str, tuple]], hands, hold_progress: Callable[[str], float],
             mirror: bool = False, banner: str | None = None, ignored_hands=(), faces=()) -> None:
    """`hands` are the ones being listened to; `ignored_hands` (other people's) are drawn faintly.
    `faces` is a list of (box, label, colour) to mark who's who."""
    H, W = img.shape[:2]
    s = max(W / 1280, 0.75)  # don't let text get too small in a small preview
    thin, bold = max(1, round(1.5 * s)), max(1, round(2 * s))

    for (x0, y0, x1, y1), label, color in faces:
        if mirror:
            x0, x1 = 1.0 - x1, 1.0 - x0
        p0, p1 = (round(x0 * W), round(y0 * H)), (round(x1 * W), round(y1 * H))
        cv2.rectangle(img, p0, p1, color, thin, cv2.LINE_AA)
        _text(img, label, p0[0], p0[1] - round(6 * s), 0.55 * s, color)

    for hand in ignored_hands:  # other people's hands: faint, no labels
        pts = hand.points.copy()
        if mirror:
            pts[:, 0] = 1.0 - pts[:, 0]
        px = np.round(pts * (W, H)).astype(np.int32)
        for a, b in BONES:
            cv2.line(img, tuple(map(int, px[a])), tuple(map(int, px[b])), DARK, thin, cv2.LINE_AA)

    for hand in hands:
        pts = hand.points.copy()
        if mirror:
            pts[:, 0] = 1.0 - pts[:, 0]
        px = np.round(pts * (W, H)).astype(np.int32)
        for a, b in BONES:
            cv2.line(img, tuple(map(int, px[a])), tuple(map(int, px[b])), GREY, thin, cv2.LINE_AA)
        for p in px:
            cv2.circle(img, tuple(map(int, p)), max(2, round(3 * s)), ORANGE, -1, cv2.LINE_AA)
        if hand.gesture:
            x, y = int(px[:, 0].min()), int(px[:, 1].min()) - round(22 * s)
            label = hand.gesture.replace("_", " ") + (f"  {hand.score:.0%}" if hand.score else "")
            _text(img, label, x, y, 0.7 * s, WHITE, bold)
            progress = hold_progress(hand.gesture)
            bw, by, bh = round(150 * s), y + round(8 * s), max(3, round(6 * s))
            cv2.rectangle(img, (x, by), (x + bw, by + bh), DARK, -1)
            cv2.rectangle(img, (x, by), (x + round(bw * progress), by + bh),
                          GREEN if progress >= 1.0 else ORANGE, -1)

    pad, line_h, scale = round(12 * s), round(27 * s), 0.6 * s
    width = max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t, _ in status) + 2 * pad
    _shade(img, pad, pad, pad + width, pad + line_h * len(status) + pad)
    for i, (t, color) in enumerate(status):
        _text(img, t, 2 * pad, pad + line_h * (i + 1), scale, color)

    if banner:
        lines = banner.split("\n")
        bs = 1.1 * s
        sizes = [cv2.getTextSize(line, FONT, bs, bold)[0] for line in lines]
        tw, th = max(w for w, _ in sizes), sizes[0][1]
        gap = round(th * 0.8)
        total = len(lines) * th + (len(lines) - 1) * gap
        top = (H - total) // 2
        _shade(img, (W - tw) // 2 - 2 * pad, top - 2 * pad, (W + tw) // 2 + 2 * pad, top + total + 2 * pad, 0.6)
        for i, (line, (lw, _)) in enumerate(zip(lines, sizes)):
            _text(img, line, (W - lw) // 2, top + th + i * (th + gap), bs, WHITE, bold)
