"""Hand gestures: MediaPipe's recognizer, a few extra hand shapes, and the 'hold to fire' logic."""
from __future__ import annotations

import traceback
from dataclasses import dataclass
from typing import Callable

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# MediaPipe's built-in gestures, renamed to match the folders under memes/.
BUILTIN = {
    "Thumb_Up": "thumbs_up",
    "Thumb_Down": "thumbs_down",
    "Open_Palm": "open_palm",
    "Closed_Fist": "fist",
    "Pointing_Up": "pointing_up",
    "Victory": "peace",
    "ILoveYou": "i_love_you",
}
# Shapes MediaPipe doesn't know; we work them out from the hand landmarks (see classify_extra).
EXTRA = ("ok", "rock", "call_me", "peace_sideways", "pointing_at_me")
# Everything below is a "trigger" too: it gets a memes/<name>/ folder and settings like a gesture does.
PAIRS = ("begging", "time_out")   # two hands together (see classify_pair)
HAND_AT_FACE = ("thinking",)      # a finger at your mouth/chin (see face.hand_at_mouth)
FACE = ("sad", "surprised", "side_eye", "eyes_closed")  # from your face (see face.py)
ALL_GESTURES = (*BUILTIN.values(), *EXTRA, *PAIRS, *HAND_AT_FACE, *FACE)


@dataclass
class Hand:
    gesture: str | None
    score: float | None  # model confidence (None for the extra shapes)
    points: np.ndarray   # (21, 2) landmark positions in 0..1 image coordinates
    world: np.ndarray | None = None  # (21, 3) the same in meters (x right, y down, z away from camera)

    @property
    def box(self) -> tuple[float, float, float, float]:
        (x0, y0), (x1, y1) = self.points.min(axis=0), self.points.max(axis=0)
        return float(x0), float(y0), float(x1), float(y1)


# What counts as pointing at yourself. The calibration (C key) replaces these with your own numbers.
POINTING = {
    "min_reach": 1.10,  # how straight the index finger must be (about 1.3 = straight, 1.0-1.05 = curled)
    "margin": 0.10,     # ...and how much straighter than the other fingers
    "min_away": 0.30,   # how much it points away from the camera (0 = sideways, 1 = straight away)
}
POINTING_DEFAULTS = dict(POINTING)


def reach(p: np.ndarray, tip: int, pip: int) -> float:
    """How far a fingertip is from the wrist compared to its middle joint:
    about 1.3 for a straight finger, under 1.0 when it's curled into the palm."""
    return float(np.linalg.norm(p[tip] - p[0]) / max(float(np.linalg.norm(p[pip] - p[0])), 1e-6))


def pointing_features(p: np.ndarray) -> dict[str, float]:
    """The numbers the pointing-at-yourself check looks at, from world landmarks."""
    d = p[8] - p[5]  # index knuckle -> fingertip
    d = d / max(float(np.linalg.norm(d)), 1e-6)
    return {"index": reach(p, 8, 6), "others": max(reach(p, 12, 10), reach(p, 16, 14), reach(p, 20, 18)),
            "away": float(d[2]), "up": float(-d[1])}


def is_pointing_at_me(f: dict[str, float]) -> bool:
    return (f["index"] > POINTING["min_reach"] and f["others"] < f["index"] - POINTING["margin"]
            and f["away"] > POINTING["min_away"] and f["up"] < 0.8)


def v_direction(p: np.ndarray) -> str | None:
    """Which way a V (peace sign) points: 'sideways', 'up', or None if it's unclear.

    `p` are world landmarks, whose x/y axes line up with the picture (x right, y down)."""
    v = (p[8] + p[12]) / 2 - p[0]  # wrist -> between the index and middle fingertips
    if float(np.hypot(v[0], v[1])) < 0.5 * float(np.linalg.norm(v)):
        return None                # pointing mostly at (or away from) the camera
    if abs(v[0]) > 1.4 * abs(v[1]):
        return "sideways"          # within ~35 degrees of horizontal
    if -v[1] > 1.4 * abs(v[0]):
        return "up"
    return None


def classify_extra(p: np.ndarray) -> str | None:
    """Spot the shapes MediaPipe doesn't know, from its 3D 'world' landmarks (21 x 3, in meters,
    x right / y down / z away from the camera)."""
    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(p[a] - p[b]))

    palm = dist(0, 9)  # wrist to middle knuckle
    if palm < 1e-4:
        return None

    index, middle, ring, pinky = reach(p, 8, 6), reach(p, 12, 10), reach(p, 16, 14), reach(p, 20, 18)
    thumb_out = dist(4, 17) > 1.15 * dist(3, 17)  # thumb tip points away from the palm

    if dist(4, 8) < 0.3 * palm and min(middle, ring, pinky) > 1.1:
        return "ok"
    if index > 1.15 and pinky > 1.15 and middle < 1.0 and ring < 1.0 and not thumb_out:
        return "rock"
    if thumb_out and pinky > 1.15 and max(index, middle, ring) < 1.0:
        return "call_me"
    if index > 1.15 and middle > 1.15 and ring < 1.0 and pinky < 1.0 and v_direction(p) == "sideways":
        return "peace_sideways"    # (MediaPipe itself only knows the upright one)
    # Index finger out, the others folded (loosely is fine), pointing away from the camera: at yourself.
    if is_pointing_at_me(pointing_features(p)):
        return "pointing_at_me"
    return None


def classify_pair(hands: list[Hand], aspect: float) -> str | None:
    """Spot two-handed shapes from the hands' 2D landmarks: 'begging' (palms together, fingers up)
    or 'time_out' (one flat hand horizontal, the other vertical, touching, like a T).

    `aspect` is frame width / height: landmarks are 0..1 in each direction, so x has to be
    stretched by it before distances mean the same thing horizontally and vertically.
    """
    if len(hands) != 2:
        return None
    a, b = (h.points * (aspect, 1.0) for h in hands)
    palm = (np.linalg.norm(a[9] - a[0]) + np.linalg.norm(b[9] - b[0])) / 2  # average hand size
    if palm < 1e-3:
        return None

    def direction(p):  # unit vector along the hand, wrist -> middle knuckle (image y points down)
        v = p[9] - p[0]
        return v / max(float(np.linalg.norm(v)), 1e-6)

    da, db = direction(a), direction(b)
    gap = float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))  # closest points
    centres = float(np.linalg.norm(a[[0, 5, 9, 13, 17]].mean(axis=0) - b[[0, 5, 9, 13, 17]].mean(axis=0)))

    if da[1] < -0.5 and db[1] < -0.5 and gap < 0.35 * palm and centres < 1.4 * palm:
        return "begging"      # both pointing up (within ~60 degrees), pressed together
    flat_a, flat_b = abs(da[0]) > 0.8, abs(db[0]) > 0.8
    tall_a, tall_b = abs(da[1]) > 0.8, abs(db[1]) > 0.8
    if ((flat_a and tall_b) or (tall_a and flat_b)) and gap < 0.5 * palm:
        return "time_out"     # one roughly horizontal, one roughly vertical, touching
    return None


class GestureDetector:
    """Runs MediaPipe's gesture recognizer in the background; `hands` always holds the latest result."""

    def __init__(self, model_path, min_confidence: float = 0.55, extra_gestures: bool = True,
                 input_width: int = 640, num_hands: int = 2):
        self.min_confidence = min_confidence
        self.extra_gestures = extra_gestures
        self.input_width = input_width
        self.hands: list[Hand] = []
        self._reported_error = False
        options = vision.GestureRecognizerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=self._on_result,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)

    def submit(self, frame_bgr: np.ndarray, timestamp_ms: int) -> None:
        h, w = frame_bgr.shape[:2]
        if w > self.input_width:  # the models work at ~224px anyway; smaller input is faster
            frame_bgr = cv2.resize(frame_bgr, (self.input_width, round(h * self.input_width / w)),
                                   interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._recognizer.recognize_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)

    def _on_result(self, result, _image, _timestamp_ms) -> None:
        try:
            hands = []
            for i, landmarks in enumerate(result.hand_landmarks):
                points = np.array([(lm.x, lm.y) for lm in landmarks], np.float32)
                name, score = None, None
                if i < len(result.gestures) and result.gestures[i]:
                    top = result.gestures[i][0]
                    if top.category_name in BUILTIN and top.score >= self.min_confidence:
                        name, score = BUILTIN[top.category_name], float(top.score)
                world = None
                if i < len(result.hand_world_landmarks):
                    world = np.array([(lm.x, lm.y, lm.z) for lm in result.hand_world_landmarks[i]], np.float32)
                if self.extra_gestures and world is not None:
                    extra = classify_extra(world)
                    # A confident built-in answer beats a look-alike: "I love you" vs rock (they differ
                    # only by the thumb), and thumbs up/down or a fist vs pointing at yourself (a curled
                    # index finger points away from the camera too).
                    overruled = ((extra == "rock" and name == "i_love_you" and score > 0.75)
                                 or (extra == "pointing_at_me" and name in ("thumbs_up", "thumbs_down", "fist")
                                     and score > 0.6))
                    if extra and not overruled:
                        name, score = extra, None
                    elif name == "peace" and v_direction(world) == "sideways":
                        name, score = "peace_sideways", None
                hands.append(Hand(name, score, points, world))
            self.hands = hands
        except Exception:
            if not self._reported_error:
                self._reported_error = True
                traceback.print_exc()

    def close(self) -> None:
        self._recognizer.close()


class GestureTracker:
    """Turns flickery per-frame detections into clean events.

    A gesture fires once it's been held for its hold time, stays "active" while it's held,
    and has to be released (gone for `release_time`) before it can fire again.
    """

    def __init__(self, hold_time_for: Callable[[str], float], release_time: float = 0.3):
        self.hold_time_for = hold_time_for
        self.release_time = release_time
        self._first_seen: dict[str, float] = {}
        self._last_seen: dict[str, float] = {}
        self._fired: set[str] = set()

    def update(self, seen: set[str], t: float) -> list[str]:
        """Feed the gestures visible right now; returns the ones that just fired."""
        for name in seen:
            if name not in self._last_seen:
                self._first_seen[name] = t
            self._last_seen[name] = t
        for name in list(self._last_seen):
            if t - self._last_seen[name] > self.release_time:
                del self._last_seen[name], self._first_seen[name]
                self._fired.discard(name)
        fired = [name for name in self._last_seen
                 if name not in self._fired and t - self._first_seen[name] >= self.hold_time_for(name)]
        self._fired.update(fired)
        return fired

    @property
    def active(self) -> set[str]:
        """Gestures that have fired and are still being held."""
        return set(self._fired)

    def progress(self, name: str, t: float) -> float:
        """0..1 how far through the hold time a gesture is (for the preview HUD)."""
        if name in self._fired:
            return 1.0
        start = self._first_seen.get(name)
        if start is None:
            return 0.0
        return min(1.0, (t - start) / max(self.hold_time_for(name), 1e-3))

    def reset(self) -> None:
        self._first_seen.clear()
        self._last_seen.clear()
        self._fired.clear()
