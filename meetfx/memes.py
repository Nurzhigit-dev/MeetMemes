"""Loading meme files (pictures, GIFs, videos) and drawing them over the video."""
from __future__ import annotations

import random
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence

from .gestures import ALL_GESTURES
from .sound import AUDIO_EXTS, SoundPlayer

PICTURE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".apng"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
MAX_SIDE = 720                # pictures are scaled down to this when loaded
MAX_BYTES = 200 * 1024 ** 2   # stop decoding very long GIFs past this much memory
POP_TIME, EXIT_TIME = 0.35, 0.3


def green_key(bgr: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    """Make green-screen pixels transparent. Returns BGRA."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 70, 50), (90, 255, 255))
    keep = cv2.GaussianBlur(255 - green, (3, 3), 0)
    if alpha is not None:
        keep = np.minimum(keep, alpha)
    b, g, r = cv2.split(bgr)
    spill = cv2.dilate(green, np.ones((5, 5), np.uint8)) > 0  # kill the green fringe around edges
    g = np.where(spill, np.minimum(g, np.maximum(b, r)), g).astype(np.uint8)
    return cv2.merge([b, g, r, keep])


class Picture:
    """A still image or an animated GIF/WebP, decoded up front into BGRA frames."""

    def __init__(self, path: Path, green: bool):
        frames, durations, used = [], [], 0
        with Image.open(path) as im:
            for frame in ImageSequence.Iterator(im):
                rgba = frame.convert("RGBA")
                rgba.thumbnail((MAX_SIDE, MAX_SIDE))
                arr = cv2.cvtColor(np.asarray(rgba), cv2.COLOR_RGBA2BGRA)
                if green:
                    arr = green_key(np.ascontiguousarray(arr[..., :3]), arr[..., 3])
                frames.append(arr)
                ms = frame.info.get("duration") or 100
                durations.append((ms if ms > 10 else 100) / 1000)  # browsers treat tiny delays as 100ms
                used += arr.nbytes
                if used > MAX_BYTES:
                    break
        if not frames:
            raise ValueError("no frames")
        self.frames = frames
        self.ends = np.cumsum(durations)
        self.length = float(self.ends[-1])

    def player(self) -> Picture:
        return self  # pictures have no playback state

    def frame_at(self, t: float) -> np.ndarray:
        if len(self.frames) == 1:
            return self.frames[0]
        i = int(np.searchsorted(self.ends, t % self.length, side="right"))
        return self.frames[min(i, len(self.frames) - 1)]

    def close(self) -> None:
        pass


class Video:
    """A video meme. Frames are decoded while it plays (videos are too big to preload)."""

    def __init__(self, path: Path, green: bool):
        cap = cv2.VideoCapture(str(path))
        ok = cap.isOpened() and cap.read()[0]
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        if not ok:
            raise ValueError("can't decode this video")
        self.path = path

    def player(self) -> VideoPlayer:
        return VideoPlayer(self)


class VideoPlayer:
    def __init__(self, video: Video):
        self.fps = video.fps
        self.cap = cv2.VideoCapture(str(video.path))
        self.index = -1
        self.base = 0.0
        self.frame = None

    def frame_at(self, t: float) -> np.ndarray | None:
        want = int((t - self.base) * self.fps)
        while self.index < want:
            ok, frame = self.cap.read()
            if not ok:
                if self.index < 0:
                    break
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop
                self.base, self.index, want = t, -1, 0
                continue
            self.index += 1
            self.frame = frame
        return self.frame

    def close(self) -> None:
        self.cap.release()


def _ease_out_back(k: float) -> float:
    c = 1.70158
    k -= 1.0
    return 1.0 + (c + 1.0) * k ** 3 + c * k ** 2


class Sprite:
    """A resized meme frame, split into colour + 0..1 alpha ready for blending."""

    def __init__(self, img: np.ndarray):
        self.bgr = np.ascontiguousarray(img[..., :3])
        self.alpha = img[..., 3].astype(np.float32) * (1 / 255) if img.shape[2] == 4 else None


def blit(dst: np.ndarray, sprite: Sprite, x: int, y: int, opacity: float = 1.0) -> None:
    """Draw a sprite onto dst with its top-left at (x, y), clipped to the frame."""
    H, W = dst.shape[:2]
    h, w = sprite.bgr.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1 or opacity <= 0.0:
        return
    region = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    roi = dst[y0:y1, x0:x1]
    if sprite.alpha is None and opacity >= 1.0:
        roi[:] = sprite.bgr[region]
        return
    a = sprite.alpha[region] if sprite.alpha is not None else np.ones((y1 - y0, x1 - x0), np.float32)
    if opacity < 1.0:
        a = a * opacity
    a = np.ascontiguousarray(a)
    roi[:] = cv2.blendLinear(np.ascontiguousarray(sprite.bgr[region]), np.ascontiguousarray(roi), a, 1.0 - a)


class ActiveMeme:
    """One meme on screen: pops in where it's placed, stays put, and fades out when it's done."""

    def __init__(self, gesture: str, player, settings: dict, t: float):
        self.gesture = gesture
        self.player = player
        self.s = settings
        self.start = t
        self.min_end = t + float(settings["duration"])
        self.held_until = t
        self.dismissed_at: float | None = None
        self.pos: tuple[float, float] | None = None  # centre in pixels, chosen on the first frame
        self.dead = False
        self._sprite: Sprite | None = None
        self._sprite_key = None

    @property
    def end(self) -> float:
        if self.dismissed_at is not None:
            return self.dismissed_at
        return max(self.min_end, self.held_until)

    def keep_alive(self, t: float) -> None:
        if self.dismissed_at is None:
            self.held_until = t

    def dismiss(self, t: float) -> None:
        if self.dismissed_at is None:
            self.dismissed_at = min(t, self.end)

    def render(self, frame: np.ndarray, t: float, hand) -> None:
        if t >= self.end + EXIT_TIME:
            self.dead = True
            return
        age = t - self.start
        scale, opacity = 1.0, 1.0
        animation = self.s["animation"]
        if age < POP_TIME and animation in ("pop", "fade"):
            k = age / POP_TIME
            if animation == "pop":
                scale, opacity = 0.3 + 0.7 * _ease_out_back(k), min(1.0, 3.0 * k)
            else:
                opacity = k
        if t > self.end:
            k = (t - self.end) / EXIT_TIME
            opacity *= 1.0 - k
            scale *= 1.0 - 0.25 * k

        img = self.player.frame_at(age)
        if img is None:
            return
        H, W = frame.shape[:2]
        ih, iw = img.shape[:2]
        if self.s["position"] == "fullscreen":
            fit = max(W / iw, H / ih)  # cover the whole frame
        else:
            fit = min(float(self.s["size"]) * H / ih, 0.9 * W / iw)
        w, h = iw * fit, ih * fit
        if self.pos is None:
            self.pos = self._place(W, H, w, h, hand)

        dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
        key = (id(img), dw, dh)
        if key != self._sprite_key:  # only resize when the frame or size actually changed
            img = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA if dw < iw else cv2.INTER_LINEAR)
            if img.shape[2] == 3 and self.s["green_screen"]:
                img = green_key(img)
            self._sprite, self._sprite_key = Sprite(img), key
        blit(frame, self._sprite, round(self.pos[0] - dw / 2), round(self.pos[1] - dh / 2), opacity)

    def _place(self, W, H, w, h, hand) -> tuple[float, float]:
        m = 0.04 * H
        position = self.s["position"]
        if position == "fullscreen":
            return W / 2, H / 2
        if position == "hand":
            if hand is None:  # fired without a hand in view (e.g. the 1-9 test keys)
                return W / 2, H / 2
            x0, y0, x1, y1 = hand.box
            cx, top, bottom = (x0 + x1) / 2 * W, y0 * H, y1 * H
            if top - h - m >= 0:  # room above the hand
                cy = top - m / 2 - h / 2
            else:                 # otherwise beside it, on the side with more space
                side = -1 if cx > W / 2 else 1
                cx += side * ((x1 - x0) * W / 2 + m / 2 + w / 2)
                cy = (top + bottom) / 2
        else:
            cx = {"left": m + w / 2, "right": W - m - w / 2}.get(position.split("-")[-1], W / 2)
            cy = {"top": m + h / 2, "bottom": H - m - h / 2}.get(position.split("-")[0], H / 2)
        # keep it fully on screen
        cx = min(max(cx, w / 2), W - w / 2) if w < W else W / 2
        cy = min(max(cy, h / 2), H - h / 2) if h < H else H / 2
        return cx, cy

    def close(self) -> None:
        self.player.close()


class MemeLibrary:
    """Finds memes and sounds in memes/<trigger>/, keeps them decoded, and runs the ones on screen."""

    def __init__(self, root: Path, cfg, sounds: SoundPlayer | None = None):
        self.root = root
        self.cfg = cfg
        self.sounds = sounds
        self.active: list[ActiveMeme] = []
        self._cache: dict[tuple, Picture | Video] = {}
        self._bad: set[tuple] = set()
        self._bags: dict[str, list[Path]] = {}
        self._last: dict[str, Path] = {}
        self._cycle: dict[str, int] = {}
        self._fired: dict[str, float] = {}
        self._stop = threading.Event()
        for gesture in ALL_GESTURES:  # make sure every trigger has a folder to drop memes into
            try:
                (root / gesture).mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        self.counts = {g: len(self.files(g)) for g in ALL_GESTURES}
        self.sound_counts = {g: len(self.audio_files(g)) for g in ALL_GESTURES}
        threading.Thread(target=self._preload_loop, daemon=True).start()

    def _list(self, gesture: str, exts: set[str]) -> list[Path]:
        folder = self.root / gesture
        if not folder.is_dir():
            return []
        return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)

    def files(self, gesture: str) -> list[Path]:
        return self._list(gesture, PICTURE_EXTS | VIDEO_EXTS)

    def audio_files(self, gesture: str) -> list[Path]:
        return self._list(gesture, AUDIO_EXTS)

    def has_content(self, gesture: str) -> bool:
        return bool(self.counts.get(gesture) or self.sound_counts.get(gesture))

    def _load(self, path: Path, green: bool) -> Picture | Video:
        key = (path, path.stat().st_mtime_ns, green)
        media = self._cache.get(key)
        if media is None:
            if key in self._bad:
                raise ValueError("unreadable")
            try:
                media = (Video if path.suffix.lower() in VIDEO_EXTS else Picture)(path, green)
            except Exception as e:
                self._bad.add(key)
                print(f"Can't use meme {path.parent.name}/{path.name}: {e}")
                raise
            self._cache[key] = media
        return media

    def _preload_loop(self) -> None:
        """Decode memes ahead of time (and pick up files you add while it's running)."""
        while not self._stop.is_set():
            for gesture in ALL_GESTURES:
                files, audio = self.files(gesture), self.audio_files(gesture)
                self.counts[gesture], self.sound_counts[gesture] = len(files), len(audio)
                green = bool(self.cfg.meme(gesture)["green_screen"])
                for path in files:
                    try:
                        self._load(path, green)
                    except Exception:
                        pass
                if self.sounds is not None and self.sounds.enabled:
                    for path in audio:
                        self.sounds.load(path)
            self._stop.wait(3.0)

    def _pick(self, gesture: str, files: list[Path], order: str) -> Path:
        if order == "cycle":
            i = self._cycle.get(gesture, -1) + 1
            self._cycle[gesture] = i
            return files[i % len(files)]
        if order == "random":
            return random.choice(files)
        bag = [p for p in self._bags.get(gesture, []) if p in files]
        if not bag:  # shuffle: every meme once before any repeats
            bag = files[:]
            random.shuffle(bag)
            if len(bag) > 1 and bag[-1] == self._last.get(gesture):
                bag.insert(0, bag.pop())
        path = bag.pop()
        self._bags[gesture], self._last[gesture] = bag, path
        return path

    def _sound_for(self, meme: Path | None, files: list[Path], audio: list[Path]) -> Path | None:
        """A sound with the same name as the meme goes with that meme. Sounds that match no meme
        go with any of them (one picked at random), or play alone if the folder has no memes."""
        if meme is not None:
            for sound in audio:
                if sound.stem.lower() == meme.stem.lower():
                    return sound
        taken = {f.stem.lower() for f in files}
        loose = [s for s in audio if s.stem.lower() not in taken]
        return random.choice(loose) if loose else None

    def trigger(self, gesture: str, t: float, force: bool = False) -> bool:
        """Show a meme (and play a sound) for this trigger. `force` skips the cooldown (test keys)."""
        for meme in self.active:
            if meme.gesture == gesture and meme.dismissed_at is None and t < meme.end:
                meme.keep_alive(t)
                return True
        files, audio = self.files(gesture), self.audio_files(gesture)
        if not files and not audio:
            return False
        settings = self.cfg.meme(gesture)
        if not force and t - self._fired.get(gesture, -1e9) < float(settings["cooldown"]):
            return False
        self._fired[gesture] = t
        shown = None
        for _ in range(len(files)):
            path = self._pick(gesture, files, settings["order"])
            try:
                media = self._load(path, bool(settings["green_screen"]))
            except Exception:
                continue
            self.active.append(ActiveMeme(gesture, media.player(), settings, t))
            shown = path
            break
        sound = self._sound_for(shown, files, audio)
        if sound is not None and self.sounds is not None:
            self.sounds.play(sound)
        return shown is not None or sound is not None

    def keep_alive(self, gestures: set[str], t: float) -> None:
        for meme in self.active:
            if meme.gesture in gestures:
                meme.keep_alive(t)

    def clear(self, t: float) -> None:
        for meme in self.active:
            meme.dismiss(t)
        if self.sounds is not None:
            self.sounds.stop()

    def render(self, frame: np.ndarray, t: float, anchors: dict) -> np.ndarray:
        """`anchors` maps a trigger name to what it should appear next to (a hand or a face)."""
        for meme in self.active:
            meme.render(frame, t, anchors.get(meme.gesture))
        for meme in [m for m in self.active if m.dead]:
            meme.close()
            self.active.remove(meme)
        return frame

    def close(self) -> None:
        self._stop.set()
        for meme in self.active:
            meme.close()
