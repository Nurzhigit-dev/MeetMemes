"""The disappearing act: remember what the room looks like without you, then paint it over you."""
from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .face import person_distance

rng = np.random.default_rng()


def _odd(x: float) -> int:
    return max(1, int(round(x)) | 1)


_GRIDS: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def your_region(face, size: tuple[int, int], mask: np.ndarray | None = None, reach: float = 7.0) -> np.ndarray:
    """0/1 map (at `size`) of the part of the picture that belongs to the person we follow, so
    other people in the shot don't vanish with you:

    - nearer to you than to anyone else whose face we can see (see face.person_distance), within
      `reach` face widths;
    - and, given the people `mask`, only the person-shape that contains your face, plus small bits
      of you near your face that the mask split off (a raised hand). That catches people whose face
      the tracker can't see (too far away, turned away) as long as they're not touching you.
    """
    w, h = size
    if size not in _GRIDS:
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        _GRIDS[size] = (xs, ys)
    xs, ys = _GRIDS[size]

    def geometry(points):  # (the work size has the frame's shape, so pixels are square)
        p = points * (w, h)
        return p, p.mean(axis=0), max(float(np.linalg.norm(p[454] - p[234])), 1.0)

    p, centre, width = geometry(face.points)
    mine = person_distance(xs, ys, centre, width)
    region = mine <= reach
    for points in face.others:
        _, c, fw = geometry(points)
        region &= mine <= person_distance(xs, ys, c, fw)
    region = region.astype(np.float32)
    if mask is None:
        return region

    n, labels, stats, centroids = cv2.connectedComponentsWithStats((mask > 0.3).astype(np.uint8), connectivity=8)
    (x0, y0), (x1, y1) = p.min(axis=0).astype(int), p.max(axis=0).astype(int)
    in_face = np.bincount(labels[max(0, y0):y1 + 1, max(0, x0):x1 + 1].ravel(), minlength=n)
    in_face[0] = 0
    you = int(in_face.argmax())
    if in_face[you] == 0:
        return region  # the mask doesn't cover your face right now: go by distance alone
    keep = np.zeros(n, bool)
    keep[you] = True
    for i in range(1, n):
        if i != you and stats[i, cv2.CC_STAT_AREA] < 0.5 * stats[you, cv2.CC_STAT_AREA] \
                and float(person_distance(*centroids[i], centre, width)) < 2.5:
            keep[i] = True
    # A little margin, so the map can be reused for a couple of frames while you move.
    return cv2.dilate(region * keep[labels].astype(np.float32), np.ones((7, 7), np.uint8))


def _guess_holes(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill the unknown parts of `img` from the known room around them.

    Every unknown pixel takes the colour of the nearest known pixel (OpenCV's distance transform
    finds those in one pass), then the filled part is softened so the seams between colours blend.
    Each wall keeps its own colour, like OpenCV's inpainting does, at a fraction of the cost
    (~1 ms instead of ~50-80 ms for a person-sized hole)."""
    holes = (known == 0).astype(np.uint8)
    if not holes.any():
        return img
    if holes.all():
        return np.full_like(img, 128)
    # Known pixels are the zeros here; each one gets a label in scan order, and every unknown
    # pixel gets the label of the known pixel nearest to it.
    _, labels = cv2.distanceTransformWithLabels(holes, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    known_at = np.flatnonzero(holes.ravel() == 0)
    nearest = img.reshape(-1, 3)[known_at[labels.ravel() - 1]].reshape(img.shape)
    soft = cv2.GaussianBlur(nearest, (0, 0), max(2.0, img.shape[1] / 60))
    edge = cv2.GaussianBlur(holes.astype(np.float32), (0, 0), 2.0)[..., None]  # only touch the holes
    return (img * (1 - edge) + soft * edge).astype(np.uint8)


def _apply_gain(img: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """float32 BGR image * per-channel gain -> uint8."""
    if np.abs(gain - 1.0).max() < 0.005:
        return cv2.convertScaleAbs(img)
    return cv2.convertScaleAbs(cv2.multiply(img, (float(gain[0]), float(gain[1]), float(gain[2]), 0.0)))


class PersonSegmenter:
    """MediaPipe selfie segmentation: a 0..1 'how likely is this pixel a person' map."""

    def __init__(self, model_path):
        options = vision.ImageSegmenterOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)

    def __call__(self, bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self._segmenter.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                   timestamp_ms)
        return np.array(np.squeeze(result.confidence_masks[0].numpy_view()), np.float32)

    def close(self) -> None:
        self._segmenter.close()


class Particles:
    """Dust specks for the Thanos-snap style."""

    def __init__(self, limit: int = 8000):
        self.limit = limit
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.col = np.zeros((0, 3), np.float32)
        self.age = np.zeros(0, np.float32)
        self.life = np.ones(0, np.float32)
        self.size = np.zeros(0, np.int32)

    @property
    def alive(self) -> bool:
        return len(self.age) > 0

    def spawn(self, pos, vel, col, life, size) -> None:
        n = self.limit
        self.pos = np.concatenate([self.pos, pos.astype(np.float32)])[-n:]
        self.vel = np.concatenate([self.vel, vel.astype(np.float32)])[-n:]
        self.col = np.concatenate([self.col, col.astype(np.float32)])[-n:]
        self.age = np.concatenate([self.age, np.zeros(len(pos), np.float32)])[-n:]
        self.life = np.concatenate([self.life, life.astype(np.float32)])[-n:]
        self.size = np.concatenate([self.size, size.astype(np.int32)])[-n:]

    def update(self, dt: float, scale: float) -> None:
        if not self.alive or dt <= 0:
            return
        wind = np.array([50.0, -45.0], np.float32)  # drift right and up (pixels/s^2 at 720p)
        swirl = rng.normal(0.0, 110.0, self.vel.shape).astype(np.float32)
        self.vel += (wind + swirl) * (dt * scale)
        self.pos += self.vel * dt
        self.age += dt
        keep = self.age < self.life
        if not keep.all():
            self.pos, self.vel, self.col = self.pos[keep], self.vel[keep], self.col[keep]
            self.age, self.life, self.size = self.age[keep], self.life[keep], self.size[keep]

    def draw(self, img: np.ndarray) -> None:
        if not self.alive:
            return
        H, W = img.shape[:2]
        fade = (np.clip(1.0 - self.age / self.life, 0.0, 1.0) ** 1.3)[:, None]
        px = self.pos[:, 0].astype(np.int32)
        py = self.pos[:, 1].astype(np.int32)
        for s in np.unique(self.size):
            sel = self.size == s
            bx, by, col, a = px[sel], py[sel], self.col[sel], fade[sel]
            for dy in range(s):
                for dx in range(s):
                    x, y = bx + dx, by + dy
                    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                    x, y, ao = x[ok], y[ok], a[ok]
                    img[y, x] = (img[y, x] * (1.0 - ao) + col[ok] * ao).astype(np.uint8)


class Vanisher:
    """Keeps a picture of the empty room and blends it over you while you're 'invisible'."""

    EDGE = 0.1   # width of the crumbling front in the dust style
    BANDS = 4    # the slow background refresh does one horizontal band per pass

    def __init__(self, frame_size: tuple[int, int], work_size: tuple[int, int],
                 style: str = "dust", duration: float = 1.2):
        self.W, self.H = frame_size
        self.ww, self.wh = work_size  # masks are processed at this (small) size
        self.style = style
        self.duration = max(0.1, float(duration))
        self.invisible = False   # where we're heading
        self.progress = 0.0      # 0 = fully visible ... 1 = fully gone
        self.person_present = False
        self.capture_at: float | None = None  # when a manual background grab starts

        self.bg: np.ndarray | None = None        # float32 empty room, full size...
        self.bg_small: np.ndarray | None = None  # ...and at work size
        self.known = np.zeros((self.wh, self.ww), np.uint8)    # 1 where we've seen the room
        self.gain = np.ones(3, np.float32)       # camera exposure now vs. when bg was captured
        self.cover = np.zeros((self.wh, self.ww), np.float32)  # soft, slightly padded person mask
        self.particles = Particles()

        k = self.ww / 320
        self._pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(9 * k),) * 2)
        self._margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(15 * k),) * 2)
        self._blur = 1.5 * k
        self._held: np.ndarray | None = None
        self._empty_since: float | None = None
        self._tick = 0
        self._version = 0  # bumps whenever bg changes
        self._bg_u8 = None
        self._bg_gain = None
        self._bg_version = -1
        self._bg_time = -1e9
        self._fill = None
        self._fill_w = None
        self._fill_version = -1
        self._fill_time = -1e9
        self._thresholds = None
        self._thresholds_small = None
        self._capture = None

    # ----- controls -------------------------------------------------------------------------

    @property
    def coverage(self) -> float:
        """Fraction of the room we've seen (1.0 = perfect vanishing)."""
        return float(self.known.mean())

    def toggle(self) -> None:
        self.set_invisible(not self.invisible)

    def set_invisible(self, invisible: bool) -> None:
        if invisible == self.invisible:
            return
        self.invisible = invisible
        if self.style == "dust" and (self._thresholds is None or self.progress in (0.0, 1.0)):
            self._make_thresholds()

    def request_capture(self, at: float) -> None:
        """Grab the background at time `at` (you should be out of the shot by then)."""
        self.capture_at, self._capture = at, None

    # ----- per frame ------------------------------------------------------------------------

    def update(self, frame, small, mask, t: float, dt: float, hand_boxes=(), region=None) -> None:
        """`mask` is None on frames where segmentation was skipped: only the animation moves on.
        `region` (optional, see your_region) limits who vanishes; everyone is still kept out of
        the background picture."""
        if mask is not None:
            m = mask
            if self._held is not None:
                m = np.maximum(m, self._held * 0.6)  # linger a moment on fast-moving parts
            self._held = m
            self.person_present = np.count_nonzero(m > 0.5) > 0.004 * m.size
            mine = m if region is None else m * region
            self.cover = cv2.GaussianBlur(cv2.dilate(mine, self._pad), (0, 0), self._blur)
            self._learn(frame, small, m, t, hand_boxes)

        target = 1.0 if self.invisible else 0.0
        step = dt / self.duration
        if target > self.progress:
            self.progress = min(target, self.progress + step)
        else:
            self.progress = max(target, self.progress - step)
        if self.style == "dust" and self.invisible and 0.0 < self.progress < 1.0:
            self._emit_dust(frame, dt)
        self.particles.update(dt, self.W / 1280)

    def render(self, frame: np.ndarray, t: float) -> np.ndarray:
        p = self.progress
        out = frame
        if p > 0.0 and self.bg is not None and self.cover.max() > 0.02:
            cover = cv2.resize(self.cover, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            if p >= 1.0:
                alpha = cover
            elif self.style == "dust":
                alpha = cover * self._dissolve(self._thresholds, p)
            else:
                alpha = cover * (p * p * (3.0 - 2.0 * p))
            out = cv2.blendLinear(frame, self._background(t), 1.0 - alpha, alpha)
        self.particles.draw(out)
        return out

    # ----- background model -----------------------------------------------------------------

    def _learn(self, frame, small, m, t, hand_boxes) -> None:
        if self.capture_at is not None and t >= self.capture_at:
            self._manual_capture(frame)
            return

        # "Definitely room" = well away from anything that looks like a person...
        visible = cv2.dilate((m > 0.25).astype(np.uint8), self._margin) == 0
        for x0, y0, x1, y1 in hand_boxes:  # ...and from hands, which move too fast to trust the mask
            px, py = (x1 - x0) * 0.3, (y1 - y0) * 0.3
            visible[max(0, int((y0 - py) * self.wh)):max(0, int((y1 + py) * self.wh) + 1),
                    max(0, int((x0 - px) * self.ww)):max(0, int((x1 + px) * self.ww) + 1)] = False
        fs = small.astype(np.float32)

        if self.bg is None:
            self.bg, self.bg_small = frame.astype(np.float32), fs
            self.known = visible.astype(np.uint8)
            self._version += 1
            return

        if not self.person_present:
            # Nobody in the shot for a moment: the whole frame *is* the background.
            if self._empty_since is None:
                self._empty_since = t
            if t - self._empty_since >= 0.5:
                cv2.accumulateWeighted(frame, self.bg, 0.35)
                cv2.accumulateWeighted(fs, self.bg_small, 0.35)
                self.known[:] = 1
                self.gain[:] = 1.0
                self._version += 1
            return
        self._empty_since = None

        # Webcams re-adjust exposure constantly; track it so the painted-in room matches.
        # (Median, so a bit of the room that really changed - someone walking past - doesn't skew it.)
        idx = np.flatnonzero(visible & (self.known > 0))[::3]
        if len(idx) > 200:
            ratio = np.median(fs.reshape(-1, 3)[idx] / np.maximum(self.bg_small.reshape(-1, 3)[idx], 8.0), axis=0)
            self.gain += 0.15 * (np.clip(ratio, 0.5, 2.0).astype(np.float32) - self.gain)

        # Keep learning the room we can see: never-seen bits right away, the rest slowly (~10s),
        # one horizontal band per pass so no single frame pays for the whole image.
        self._tick += 1
        new = visible & (self.known == 0)
        if self._tick % 3 == 0 and new.any():
            self._absorb(frame, fs, new, 1.0, 0, self.wh)
            self.known[new] = 1
        if self._tick % 4 == 0:
            band = (self._tick // 4) % self.BANDS
            y0, y1 = band * self.wh // self.BANDS, (band + 1) * self.wh // self.BANDS
            old = visible[y0:y1] & (self.known[y0:y1] > 0)
            if old.any():
                region = np.zeros_like(visible)
                region[y0:y1] = old
                self._absorb(frame, fs, region, 0.06, y0, y1)

    def _absorb(self, frame, fs, region, rate: float, y0: int, y1: int) -> None:
        """Blend what the camera sees in `region` (work-size mask, rows y0:y1) into the background."""
        Y0, Y1 = y0 * self.H // self.wh, y1 * self.H // self.wh
        mask = region[y0:y1].astype(np.uint8)
        src, src_small = frame[Y0:Y1], fs[y0:y1]
        if np.abs(self.gain - 1.0).max() > 0.01:  # store it at the background's own exposure
            inv = (float(1 / self.gain[0]), float(1 / self.gain[1]), float(1 / self.gain[2]), 0.0)
            src, src_small = cv2.multiply(src, inv, dtype=cv2.CV_32F), cv2.multiply(src_small, inv)
        cv2.accumulateWeighted(src_small, self.bg_small[y0:y1], rate, mask=mask)
        cv2.accumulateWeighted(src, self.bg[Y0:Y1], rate,
                               mask=cv2.resize(mask, (self.W, Y1 - Y0), interpolation=cv2.INTER_NEAREST))
        self._version += 1

    def _manual_capture(self, frame) -> None:
        if self._capture is None:
            self._capture = [np.zeros(frame.shape, np.float32), 0]
        self._capture[0] += frame
        self._capture[1] += 1
        if self._capture[1] >= 8:  # average a few frames to smooth out sensor noise
            self.bg = self._capture[0] / self._capture[1]
            self.bg_small = cv2.resize(self.bg, (self.ww, self.wh), interpolation=cv2.INTER_AREA)
            self.known[:] = 1
            self.gain[:] = 1.0
            self.capture_at = self._capture = None
            self._version += 1
            self._bg_time = -1e9  # show the new background straight away

    def _background(self, t: float) -> np.ndarray:
        # Rebuilding the full-size image costs a few ms, so only do it for a real change.
        if (self._bg_u8 is None or np.abs(self.gain - self._bg_gain).max() > 0.01
                or (self._bg_version != self._version and t - self._bg_time > 0.5)):
            self._bg_u8 = _apply_gain(self.bg, self.gain)
            self._bg_gain, self._bg_version, self._bg_time = self.gain.copy(), self._version, t
        if self.known.all():
            return self._bg_u8
        # Bits of room we've never seen: guess them from the room around them.
        if self._fill is None or (self._fill_version != self._version and t - self._fill_time > 0.5):
            guess = _guess_holes(_apply_gain(self.bg_small, self.gain), self.known)
            self._fill = cv2.resize(guess, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            w = cv2.resize(self.known.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            self._fill_w = (w, 1.0 - w)
            self._fill_version, self._fill_time = self._version, t
        return cv2.blendLinear(self._bg_u8, self._fill, *self._fill_w)

    # ----- dust style -----------------------------------------------------------------------

    def _make_thresholds(self) -> None:
        """Per-pixel 'when do I crumble' map: chunky noise plus a left-to-right sweep across you."""
        W, H = self.W, self.H
        coarse = cv2.resize(rng.random((H // 10 + 1, W // 10 + 1), dtype=np.float32), (W, H),
                            interpolation=cv2.INTER_LINEAR)
        fine = cv2.resize(rng.random((H // 3 + 1, W // 3 + 1), dtype=np.float32), (W, H),
                          interpolation=cv2.INTER_NEAREST)
        noise = 0.6 * coarse + 0.4 * fine
        noise = (noise - noise.min()) / max(float(noise.max() - noise.min()), 1e-6)
        xs = np.nonzero((self.cover > 0.3).any(axis=0))[0]
        x0, x1 = (xs[0] * W / self.ww, (xs[-1] + 1) * W / self.ww) if len(xs) else (0.0, float(W))
        sweep = np.clip((np.arange(W, dtype=np.float32) - x0) / max(x1 - x0, 1.0), 0.0, 1.0)
        self._thresholds = (0.55 * noise + 0.45 * sweep[None, :]).astype(np.float32)
        self._thresholds_small = cv2.resize(self._thresholds, (self.ww, self.wh), interpolation=cv2.INTER_AREA)

    def _dissolve(self, thresholds: np.ndarray, p: float) -> np.ndarray:
        """0 = still here, 1 = crumbled away."""
        return np.clip((p * (1.0 + self.EDGE) - thresholds) * (1.0 / self.EDGE), 0.0, 1.0)

    def _emit_dust(self, frame, dt: float) -> None:
        amount = self._dissolve(self._thresholds_small, self.progress)
        ys, xs = np.nonzero((amount > 0.05) & (amount < 0.95) & (self.cover > 0.5))
        if not len(xs):
            return
        n = min(len(xs), int(12000 * dt) + 1)
        pick = rng.choice(len(xs), n, replace=False)
        sx, sy = self.W / self.ww, self.H / self.wh
        px = (xs[pick] + rng.random(n)) * sx
        py = (ys[pick] + rng.random(n)) * sy
        col = frame[np.clip(py.astype(int), 0, self.H - 1), np.clip(px.astype(int), 0, self.W - 1)]
        col = col * 0.6 + np.array([55, 65, 80], np.float32) * 0.4  # a touch of grey-brown ash
        k = self.W / 1280
        vel = np.stack([rng.uniform(60, 260, n), rng.uniform(-140, 20, n)], axis=1) * k
        size = rng.choice(np.array([1, 2, 2, 3]), n) * max(1, round(k))
        self.particles.spawn(np.stack([px, py], axis=1), vel, col, rng.uniform(0.6, 1.5, n), size)
