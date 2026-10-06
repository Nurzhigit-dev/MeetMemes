"""Face tracking: expressions and head tilt from MediaPipe's face landmarker.

MediaPipe gives 52 "blendshape" numbers (0..1) that describe the face, e.g. how far the jaw is open
or how raised the eyebrows are. Everyone's resting face scores differently on them (to MediaPipe some
people's eyes always look half closed, some people's eyebrows always look raised), so we first learn
YOUR normal face: the median of the last minute, which is mostly you looking normal. Each trigger
then looks at how far you are from your normal face and turns that into a score from 0 to 1, which
is compared to the number in config.toml.
"""
from __future__ import annotations

import time
import traceback
from collections import deque
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .gestures import Hand

SMOOTHING = 0.5       # 0..1: how much of each new reading is used (lower = steadier, slower)
FRESH = 0.4           # seconds a face reading counts as "current"
NORMAL_SECONDS = 60   # how much of the recent past makes up "your normal face"
SAMPLE_EVERY = 0.5    # seconds between samples of it
WARMUP = 8            # samples needed before it's trusted (about 4 seconds)
RELEARN_AFTER = 15    # seconds without a calm moment before we assume your normal posture changed
LIDS_SHUT = 0.7       # eyelid reading that means really shut (looking down or laughing gives ~0.4-0.6)
# Starting guesses for a normal face, used for the first few seconds.
DEFAULT_NORMAL = {"frown": 0.0, "brow_in": 0.05, "pout": 0.1, "smile": 0.0, "jaw": 0.02, "brows_up": 0.05,
                  "wide": 0.0, "closed": 0.15, "eyes_down": 0.15, "side": 0.0}
# hand landmarks (MediaPipe numbering) that count as "the finger": thumb tip, index tip, middle tip
FINGERTIPS = (4, 8, 12)
# hand shapes that mean something else even when they're near your mouth
NOT_THINKING = {"open_palm", "peace", "peace_sideways", "thumbs_up", "thumbs_down", "ok", "rock",
                "call_me", "i_love_you"}


@dataclass
class FaceState:
    points: np.ndarray                 # (478, 2) landmarks, 0..1 image coordinates
    raw: dict[str, float]              # the cues (see cues()) right now, plus the head's "pitch" and "yaw"
    change: dict[str, float]           # ...and how far each is from your normal face
    pitch: float                       # degrees the head is tilted DOWN compared to normal (negative = up)
    yaw: float                         # degrees the head is turned compared to normal
    scores: dict[str, float]           # one score per face trigger, 0..1
    names: set[str] = field(default_factory=set)   # face triggers that are on right now
    looking_down: bool = False
    time: float = 0.0                  # when this reading arrived (time.monotonic)
    others: list[np.ndarray] = field(default_factory=list)  # landmarks of other people's faces (ignored)

    @property
    def box(self) -> tuple[float, float, float, float]:
        (x0, y0), (x1, y1) = self.points.min(axis=0), self.points.max(axis=0)
        return float(x0), float(y0), float(x1), float(y1)


def face_geometry(points: np.ndarray, aspect: float) -> tuple[np.ndarray, float]:
    """A face's centre and width (cheek to cheek), with x stretched by the frame's aspect ratio so
    distances mean the same horizontally and vertically."""
    p = points * (aspect, 1.0)
    return p.mean(axis=0), max(float(np.linalg.norm(p[454] - p[234])), 1e-6)


BODY_BELOW = 0.35  # a body hangs below its face, so distance straight down counts this much


def person_distance(x, y, centre, width):
    """How far a point (or arrays of points) is from a person, in units of their face width: sideways
    and upwards count fully, downwards only partly (that's where their body and hands are)."""
    dx = (x - centre[0]) / width
    dy = (y - centre[1]) / width
    return np.hypot(dx, np.where(dy > 0, dy * BODY_BELOW, dy))


def _clip(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def cues(bs: dict[str, float]) -> dict[str, float]:
    """The handful of blendshape combinations the triggers look at."""
    def avg(a, b):
        return (bs[a] + bs[b]) / 2

    return {
        "frown": avg("mouthFrownLeft", "mouthFrownRight"),               # mouth corners pulled down
        "brow_in": bs["browInnerUp"],                                     # inner eyebrows up (sad)
        "pout": max(bs["mouthShrugLower"], avg("mouthPressLeft", "mouthPressRight")),  # lip up / pressed
        "smile": avg("mouthSmileLeft", "mouthSmileRight"),
        "jaw": bs["jawOpen"],
        "brows_up": max(bs["browInnerUp"], avg("browOuterUpLeft", "browOuterUpRight")),
        "wide": avg("eyeWideLeft", "eyeWideRight"),
        "closed": min(bs["eyeBlinkLeft"], bs["eyeBlinkRight"]),          # min: a wink doesn't count
        "eyes_down": avg("eyeLookDownLeft", "eyeLookDownRight"),
        # eyes turned towards one side (+) or the other (-). Averaged over both eyes: MediaPipe
        # usually reads the eye turning towards the nose more weakly than the other one.
        "side": avg("eyeLookOutLeft", "eyeLookInRight") - avg("eyeLookInLeft", "eyeLookOutRight"),
    }


def face_scores(d: dict[str, float]) -> dict[str, float]:
    """One 0..1 score per face trigger, from how far each cue is from your normal face (`d`)."""
    def up(k):
        return max(0.0, d[k])

    return {
        # Sad: any ONE clear sign is enough; MediaPipe barely registers some of them on some faces.
        "sad": max(_clip(up("frown") / 0.2), _clip(up("brow_in") / 0.4), _clip(up("pout") / 0.4)),
        "surprised": 0.5 * _clip(up("brows_up") / 0.5) + 0.3 * _clip(up("jaw") / 0.3) + 0.2 * _clip(up("wide") / 0.3),
        "side_eye": _clip(abs(d["side"]) / 0.6),
        "eyes_closed": _clip(up("closed") / 0.45),
    }


class NormalFace:
    """Your usual face: the median of each cue (and of your head angle) over the last minute.

    It only learns from calm moments, so practising an expression over and over doesn't slowly
    teach it that the expression is your normal face (which would make it ever harder to trigger).
    """

    def __init__(self):
        self._history: dict[str, deque] = {}
        self._last = -1e9
        self._last_calm = -1e9
        self.values: dict[str, float] = {}

    @property
    def ready(self) -> bool:
        return bool(self.values)

    def update(self, sample: dict[str, float], now: float, calm: bool = True) -> None:
        if now - self._last < SAMPLE_EVERY:
            return
        if self.ready and not calm and now - self._last_calm < RELEARN_AFTER:
            return
        self._last = self._last_calm = now
        self._add(sample)

    def seed(self, sample: dict[str, float]) -> None:
        """Start from a known normal face (the calibration's), so there's no warm-up."""
        for _ in range(WARMUP):
            self._add(sample)

    def _add(self, sample: dict[str, float]) -> None:
        for k, v in sample.items():
            self._history.setdefault(k, deque(maxlen=int(NORMAL_SECONDS / SAMPLE_EVERY))).append(v)
        if len(self._history["pitch"]) >= WARMUP:
            self.values = {k: float(np.median(h)) for k, h in self._history.items()}

    def get(self, key: str, current: float) -> float:
        if key in self.values:
            return self.values[key]
        return current if key in ("pitch", "yaw") else DEFAULT_NORMAL[key]


class FaceDetector:
    """Runs MediaPipe's face landmarker in the background; `state` always holds the latest reading.

    With `people` > 1 it looks for several faces and follows ONE of them: the face closest to the
    camera when it starts, and then the same person for as long as they're in view (see _choose).
    """

    def __init__(self, model_path, settings: dict, input_width: int = 640, people: int = 1):
        self.s = settings
        self.input_width = input_width
        self.state: FaceState | None = None
        self.normal = NormalFace()
        self.aspect = 16 / 9
        self._smooth: dict[str, float] = {}
        self._followed: np.ndarray | None = None  # centre of the face we're following...
        self._followed_width = 0.0                 # ...its width...
        self._followed_seen = -1e9                 # ...and when we last saw it
        self._rival_since: float | None = None
        self._reported_error = False
        options = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_faces=max(1, int(people)),
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            result_callback=self._on_result,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def submit(self, frame_bgr: np.ndarray, timestamp_ms: int) -> None:
        h, w = frame_bgr.shape[:2]
        self.aspect = w / h
        if w > self.input_width:
            frame_bgr = cv2.resize(frame_bgr, (self.input_width, round(h * self.input_width / w)),
                                   interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._landmarker.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)

    def current(self, now: float | None = None, max_age: float = FRESH) -> FaceState | None:
        """The latest face reading, or None if it's older than `max_age` seconds."""
        state = self.state
        now = time.monotonic() if now is None else now
        return state if state is not None and now - state.time <= max_age else None

    def _choose(self, faces: list[np.ndarray], now: float) -> int:
        """Which face to follow: the same person as before if they're still there, else the biggest
        (closest to the camera). Someone else only takes over by being much closer to the camera
        for a couple of seconds (say you sit down in front of whoever we were following)."""
        geometry = [face_geometry(f, self.aspect) for f in faces]
        biggest = max(range(len(faces)), key=lambda i: geometry[i][1])
        chosen = biggest
        if self._followed is not None and now - self._followed_seen < 1.5:
            gaps = [float(np.linalg.norm(c - self._followed)) / self._followed_width for c, _ in geometry]
            same = int(np.argmin(gaps))
            if gaps[same] < 0.8:
                chosen = same
                if biggest != same and geometry[biggest][1] > 1.6 * geometry[same][1]:
                    self._rival_since = self._rival_since if self._rival_since is not None else now
                    if now - self._rival_since >= 2.0:
                        chosen = biggest
                else:
                    self._rival_since = None
        centre, width = geometry[chosen]
        if self._followed is not None and float(np.linalg.norm(centre - self._followed)) > max(self._followed_width, width):
            self._smooth, self.normal = {}, NormalFace()  # a different person: learn their normal face afresh
            self._rival_since = None
        self._followed, self._followed_width, self._followed_seen = centre, width, now
        return chosen

    def _on_result(self, result, _image, _timestamp_ms) -> None:
        try:
            if not result.face_landmarks:
                return  # keep the old reading; current() stops returning it once it's stale
            now = time.monotonic()
            faces = [np.array([(p.x, p.y) for p in lms], np.float32) for lms in result.face_landmarks]
            i = self._choose(faces, now)
            points, others = faces[i], [f for j, f in enumerate(faces) if j != i]
            for c in result.face_blendshapes[i]:  # smooth out frame-to-frame flicker
                old = self._smooth.get(c.category_name, c.score)
                self._smooth[c.category_name] = old + SMOOTHING * (c.score - old)
            raw = cues(self._smooth)

            # Head angle from the 3D pose matrix MediaPipe gives us.
            m = np.array(result.facial_transformation_matrixes[i])[:3, :3]
            r = m / np.linalg.norm(m, axis=0)
            raw["pitch"] = float(np.degrees(np.arctan2(r[2, 1], r[2, 2])))   # positive = chin down
            raw["yaw"] = float(np.degrees(np.arctan2(-r[2, 0], np.hypot(r[2, 1], r[2, 2]))))

            # Compare with your normal face (webcams sit at all sorts of angles, faces all differ).
            d = {k: v - self.normal.get(k, v) for k, v in raw.items()}
            down, turn = d["pitch"], d["yaw"]
            scores = face_scores(d)
            looking_down = down >= self.s["look_down"] or d["eyes_down"] >= self.s["eyes_down"]
            # Nothing fires until we know what your normal face looks like (the first ~4 seconds).
            names = self._decide(scores, raw, d, down, turn, looking_down) if self.normal.ready else set()
            calm = max(scores.values()) < 0.35 and abs(down) < 8 and abs(turn) < 12
            self.normal.update(raw, now, calm)
            self.state = FaceState(points, raw, d, down, turn, scores, names, looking_down, now, others)
        except Exception:
            if not self._reported_error:
                self._reported_error = True
                traceback.print_exc()

    def _decide(self, scores, raw, d, down, turn, looking_down) -> set[str]:
        """Which face triggers are on, from the scores plus a few 'this is something else' checks."""
        s = self.s
        names = set()
        if looking_down and scores["sad"] >= s["sad"] and d["smile"] < 0.25 and d["jaw"] < 0.35:
            names.add("sad")
        if scores["surprised"] >= s["surprised"]:
            names.add("surprised")
        # A side-eye is the eyes moving while the head (mostly) stays put. Narrowed eyes are fine,
        # shut ones and looking down aren't.
        if (scores["side_eye"] >= s["side_eye"] and abs(turn) < s["side_turn"] and raw["closed"] < s["side_lids"]
                and d["eyes_down"] < s["side_down"]):
            names.add("side_eye")
        # Eyelids also drop when you look down or laugh, so neither counts as "eyes closed".
        if (scores["eyes_closed"] >= s["eyes_closed"] and raw["closed"] >= LIDS_SHUT
                and down < s["look_down"] and d["smile"] < 0.4):
            names.add("eyes_closed")
        return names

    def debug_lines(self) -> list[str]:
        """The numbers behind the face triggers, for the preview's face panel (key F)."""
        state = self.current()
        if state is None:
            return ["Face: not found (face the camera, in decent light)"]
        sc, d, s = state.scores, state.change, self.s

        def row(name, extra=""):
            return f"{name:<12}{sc[name]:4.2f} / {s[name]:<5}{extra}{'   ON' if name in state.names else ''}"

        return [
            "Face   score / needed" + ("" if self.normal.ready else "     (learning your normal face...)"),
            row("sad", f"  looking down: {'YES' if state.looking_down else 'no'}  (head {round(state.pitch):+d} of "
                       f"{s['look_down']} deg, eyes {d['eyes_down']:+.2f} of {s['eyes_down']})"),
            f"{'':<24}sad face = biggest of: frown {_clip(d['frown'] / 0.2):.2f}  "
            f"eyebrows {_clip(d['brow_in'] / 0.4):.2f}  pout {_clip(d['pout'] / 0.4):.2f}",
            row("surprised"),
            row("side_eye", f"  head turn {round(state.yaw):+d} (max {s['side_turn']}), eyelids "
                            f"{state.raw['closed']:.2f} (max {s['side_lids']})"),
            row("eyes_closed", f"  eyelids {state.raw['closed']:.2f} (need {LIDS_SHUT}), not while looking down"),
        ]

    def close(self) -> None:
        self._landmarker.close()


def hand_at_mouth(hand: Hand, face: FaceState, aspect: float) -> bool:
    """A finger at the mouth or chin (the 'thinking' pose)?"""
    if hand.gesture in NOT_THINKING:
        return False
    pts = face.points * (aspect, 1.0)
    width = float(np.linalg.norm(pts[454] - pts[234]))          # cheek to cheek
    mouth, chin = (pts[13] + pts[14]) / 2, pts[152]
    seg = chin - mouth
    seg_len2 = max(float(seg @ seg), 1e-9)
    for tip in FINGERTIPS:
        p = hand.points[tip] * (aspect, 1.0)
        along = min(1.0, max(0.0, float((p - mouth) @ seg) / seg_len2))   # nearest point on mouth->chin
        if float(np.linalg.norm(p - (mouth + along * seg))) < 0.28 * width:
            return True
    return False
