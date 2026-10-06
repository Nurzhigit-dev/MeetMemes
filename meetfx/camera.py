"""Webcam (or test file) reader on its own thread, so the main loop always gets the newest frame."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2

STILL_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class FrameSource:
    def __init__(self, source: int | str, width: int = 1280, height: int = 720, fps: int = 30):
        self._cap = None
        self._still = None
        self._pace = 0.0  # seconds between frames for files (webcams pace themselves)
        if isinstance(source, int):
            self._cap = self._open_camera(source, width, height, fps)
            self.name = f"camera {source}"
        else:
            path = Path(source)
            if not path.is_file():
                raise RuntimeError(f"File not found: {path}")
            if path.suffix.lower() in STILL_EXTS:
                self._still = cv2.imread(str(path))
                if self._still is None:
                    raise RuntimeError(f"Couldn't read image {path}")
                self._pace = 1.0 / fps
            else:
                self._cap = cv2.VideoCapture(str(path))
                if not self._cap.isOpened():
                    raise RuntimeError(f"Couldn't open video {path}")
                self._pace = 1.0 / (self._cap.get(cv2.CAP_PROP_FPS) or fps)
            self.name = path.name

        self.fps = 0.0  # frames per second actually arriving
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._taken = 0
        self._last_arrival: float | None = None
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @staticmethod
    def _open_camera(index: int, width: int, height: int, fps: int):
        # Media Foundation first: it gets most laptop webcams to 720p at 30 fps. DirectShow often
        # falls back to raw YUY2, which USB 2.0 can only push at ~8 fps at that size.
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            if backend == cv2.CAP_DSHOW:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            if cap.read()[0]:  # some backends "open" a camera they can't actually read
                return cap
            cap.release()
        raise RuntimeError(
            f"Couldn't open camera {index}. Is another app (Meet, Zoom, the Camera app) using it? "
            "You can also try another camera with --camera 1"
        )

    def _run(self) -> None:
        next_time = time.monotonic()
        while self._running:
            if self._still is not None:
                frame = self._still.copy()
            else:
                ok, frame = self._cap.read()
                if not ok:
                    if self._pace:  # video file finished: loop it
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    else:
                        time.sleep(0.01)
                    continue
            now = time.monotonic()
            if self._last_arrival is not None and now > self._last_arrival:
                rate = 1.0 / (now - self._last_arrival)
                self.fps = rate if not self.fps else 0.95 * self.fps + 0.05 * rate
            self._last_arrival = now
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()
            if self._pace:
                next_time += self._pace
                delay = next_time - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_time = time.monotonic()

    def read(self, timeout: float = 2.0):
        """Wait for a frame we haven't handed out yet. Returns None on timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != self._taken or not self._running, timeout):
                return None
            self._taken = self._seq
            return self._frame

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
