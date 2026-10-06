"""Calibration: record a few of your poses and set the face and pointing thresholds from them.

Everyone's face, hands and webcam are different, so fixed numbers are always a guess. The
calibration asks you to hold each pose for a few seconds, looks at what the trackers actually
measured, and puts each threshold about halfway between your normal face and the pose. The result
is saved in calibration.json (delete that file to go back to the numbers in config.toml).
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from .config import DEFAULTS
from .face import FaceState, face_scores
from .gestures import POINTING, POINTING_DEFAULTS, Hand, pointing_features

# Calibration only ever makes a trigger EASIER than these defaults, never harder: people pull
# bigger faces while calibrating than in a real call.
FACE_DEFAULTS = DEFAULTS["face"]

GET_READY, HOLD = 3.0, 3.0  # seconds per step
STEPS = [  # (name, two short lines of instructions)
    ("neutral", "Look at the screen\nwith your normal face"),
    ("sad", "Hang your head down\nand make a sad face"),
    ("side_left", "Side-eye: eyes far LEFT\nkeep your head still"),
    ("side_right", "Side-eye: eyes far RIGHT\nkeep your head still"),
    ("pointing", "Point at your chest\nwith your index finger"),
]
MIN_SAMPLES = 10  # readings needed from a step (the trackers deliver 15-30 a second)


def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, x)))


def _median(rows: list[dict]) -> dict[str, float]:
    return {k: float(np.median([r[k] for r in rows])) for k in rows[0]}


class Calibration:
    """Walks through STEPS, collecting what the face and hand trackers report during each one."""

    def __init__(self, t: float):
        self.step = 0
        self.recording = False
        self.phase_start = t
        self.face: dict[str, list[dict]] = {name: [] for name, _ in STEPS}
        self.hand: list[dict] = []
        self.done = False

    def update(self, t: float, face: FaceState | None, hands: list[Hand]) -> None:
        if self.done:
            return
        if not self.recording:
            if t - self.phase_start >= GET_READY:
                self.recording, self.phase_start = True, t
            return
        name = STEPS[self.step][0]
        if face is not None:
            self.face[name].append(dict(face.raw))
        if name == "pointing":
            features = [pointing_features(h.world) for h in hands if h.world is not None]
            if features:  # the hand that looks most like it's pointing
                self.hand.append(max(features, key=lambda f: f["index"] - f["others"]))
        if t - self.phase_start >= HOLD:
            self.step += 1
            self.recording, self.phase_start = False, t
            self.done = self.step >= len(STEPS)

    def banner(self, t: float) -> str:
        if self.done:
            return ""
        head = f"Calibration {self.step + 1}/{len(STEPS)}"
        if self.recording:
            return f"{head}\n{STEPS[self.step][1]}\nHold it... {max(1, math.ceil(HOLD - (t - self.phase_start)))}"
        return f"{head}\n{STEPS[self.step][1]}\nStarting in {max(1, math.ceil(GET_READY - (t - self.phase_start)))}"

    def analyze(self) -> tuple[dict, dict, dict | None, list[str], dict[str, str]]:
        """-> (face settings, pointing settings, your normal face, report lines, short status per part)"""
        face_set: dict = {}
        point_set: dict = {}
        report: list[str] = []
        status: dict[str, str] = {}
        med = {name: _median(rows) for name, rows in self.face.items() if len(rows) >= MIN_SAMPLES}
        normal = med.get("neutral")

        if normal is None:
            report.append("Face: I couldn't see your face during step 1, so the face settings were not changed. "
                          "Face the camera in decent light and calibrate again.")
            status["sad"] = status["side-eye"] = "no face"
        else:
            self._sad(med.get("sad"), normal, face_set, report, status)
            self._side_eye(med.get("side_left"), med.get("side_right"), normal, face_set, report, status)
        self._pointing(point_set, report, status)
        return face_set, point_set, normal, report, status

    @staticmethod
    def _sad(pose, normal, face_set, report, status) -> None:
        if pose is None:
            report.append("Sad: I lost your face while you looked down. Don't tilt quite so far, and calibrate "
                          "again. The sad settings were not changed.")
            status["sad"] = "lost face"
            return
        d = {k: pose[k] - normal[k] for k in normal}
        head, eyes = d["pitch"], d["eyes_down"]
        sad_face = face_scores(d)["sad"]
        if head < 5 and eyes < 0.1:
            report.append(f"Sad: you didn't really look down (head {round(head):+d} deg). Hang your head lower and "
                          "calibrate again. The sad settings were not changed.")
            status["sad"] = "look lower"
            return
        fd = FACE_DEFAULTS
        if sad_face >= 0.2:  # halfway between your normal face and your sad pose (but never stricter)
            face_set["sad"] = round(min(fd["sad"], _clip(0.5 * sad_face, 0.08, 0.8)), 2)
            if head >= 5:
                face_set["look_down"] = round(min(fd["look_down"], _clip(0.5 * head, 4, 25)), 1)
            if eyes >= 0.1:
                face_set["eyes_down"] = round(min(fd["eyes_down"], _clip(0.5 * eyes, 0.08, 0.4)), 2)
            how = f"sad face {sad_face:.2f} (it now needs {face_set['sad']})"
        else:
            # MediaPipe hardly sees the expression, so looking down alone has to do. Then ask for a
            # clear look down, the way you did it, so glancing at the keyboard doesn't count.
            face_set["sad"] = 0.0
            if head >= 5:
                face_set["look_down"] = round(min(0.8 * head, max(fd["look_down"], 0.65 * head)), 1)
                face_set["eyes_down"] = 1.0  # eyes alone don't count (the keyboard again)
            else:
                face_set["eyes_down"] = round(min(0.8 * eyes, max(fd["eyes_down"], 0.65 * eyes)), 2)
            how = f"your sad face barely registers ({sad_face:.2f}), so looking down alone now counts"
        eyes_rule = ("eyes alone don't count" if face_set.get("eyes_down") == 1.0
                     else f"or eyes looking down {face_set.get('eyes_down', '(unchanged)')}")
        report.append(f"Sad: you looked down {round(head):+d} deg (eyes {eyes:+.2f}); {how}. It now needs a head tilt of "
                      f"{face_set.get('look_down', '(unchanged)')} deg, {eyes_rule}.")
        status["sad"] = "OK"

    @staticmethod
    def _side_eye(left, right, normal, face_set, report, status) -> None:
        if left is None or right is None:
            report.append("Side-eye: I lost your face during the side-eye steps; the settings were not changed.")
            status["side-eye"] = "lost face"
            return
        dl, dr = left["side"] - normal["side"], right["side"] - normal["side"]
        moved = min(abs(dl), abs(dr)) if dl * dr < 0 else max(abs(dl), abs(dr))
        if moved < 0.08:
            report.append(f"Side-eye: your eyes barely register moving ({abs(dl):.2f} / {abs(dr):.2f}); glasses, "
                          "glare or dim light can do this. Look further to the side and calibrate again. "
                          "The settings were not changed.")
            status["side-eye"] = "eyes not seen"
            return
        turn = max(abs(left["yaw"] - normal["yaw"]), abs(right["yaw"] - normal["yaw"]))
        lids = max(left["closed"], right["closed"])
        down = max(left["eyes_down"], right["eyes_down"]) - normal["eyes_down"]
        fd = FACE_DEFAULTS  # thresholds only go down, allowances only go up
        face_set["side_eye"] = round(min(fd["side_eye"], _clip(0.55 * moved / 0.6, 0.1, 0.9)), 2)  # score = movement / 0.6
        face_set["side_turn"] = round(max(fd["side_turn"], _clip(1.5 * turn + 8, 15, 40)))
        face_set["side_lids"] = round(max(fd["side_lids"], _clip(lids + 0.15, 0.6, 0.95)), 2)
        face_set["side_down"] = round(max(fd["side_down"], _clip(down + 0.15, 0.3, 0.9)), 2)
        report.append(f"Side-eye: your eyes moved {abs(dl):.2f} left / {abs(dr):.2f} right (head turned {turn:.0f} deg). "
                      f"It now fires at {face_set['side_eye']}, allowing a head turn up to {face_set['side_turn']} deg.")
        status["side-eye"] = "OK"

    def _pointing(self, point_set, report, status) -> None:
        if len(self.hand) < MIN_SAMPLES:
            report.append("Pointing: I couldn't see your hand. Keep it in the picture (raise it a little if it was "
                          "below the bottom edge) and calibrate again. The settings were not changed.")
            status["pointing"] = "hand not seen"
            return
        f = _median(self.hand)
        margin = f["index"] - f["others"]
        if margin < 0.04 or f["index"] < 1.1:  # can't be told apart from a curled finger (a thumbs up, a fist)
            report.append("Pointing: the camera can't see your pointing finger (it's hidden behind your hand). Point "
                          "a little from the side, like in the meme, and calibrate again. The settings were not changed.")
            status["pointing"] = "finger hidden"
            return
        if f["away"] < 0.1:
            report.append(f"Pointing: your finger pointed sideways or at the camera ({f['away']:+.2f}) rather than back "
                          "at you. The settings were not changed.")
            status["pointing"] = "not at you"
            return
        pd = POINTING_DEFAULTS
        point_set.update(min_reach=round(min(pd["min_reach"], _clip(f["index"] - 0.12, 1.08, 1.15)), 2),
                         margin=round(min(pd["margin"], _clip(0.5 * margin, 0.04, 0.15)), 2),
                         min_away=round(min(pd["min_away"], _clip(0.5 * f["away"], 0.08, 0.45)), 2))
        report.append(f"Pointing: finger straightness {f['index']:.2f} vs the others {f['others']:.2f}, pointing back "
                      f"at you {f['away']:+.2f}. It now needs {point_set['min_reach']} / {point_set['margin']} / "
                      f"{point_set['min_away']}.")
        status["pointing"] = "OK"

    def write_log(self, folder: Path) -> Path:
        """Everything that was measured, as a spreadsheet (handy for fine-tuning by hand)."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"calibration-{time.strftime('%Y%m%d-%H%M%S')}.csv"
        rows = [{"step": name, **r} for name, rs in self.face.items() for r in rs]
        rows += [{"step": "pointing_hand", **r} for r in self.hand]
        keys = ["step"] + sorted({k for r in rows for k in r if k != "step"})
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        return path


def save(path: Path, face_set: dict, point_set: dict, normal: dict | None) -> None:
    path.write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M"), "face": face_set,
                                "pointing": point_set, "normal_face": normal}, indent=2), encoding="utf-8")


def load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"Ignoring {path.name}: {e}")
        return None


def apply(data: dict, face_detector, seed_normal_face: bool = False) -> None:
    """Use calibrated numbers: they replace the [face] numbers and the pointing thresholds.

    Right after calibrating, the recorded normal face is also used straight away. (On a later day
    you may sit differently, so then it's learned afresh during the first few seconds.)"""
    POINTING.update(data.get("pointing") or {})
    if face_detector is not None:
        face_detector.s.update(data.get("face") or {})
        if seed_normal_face and data.get("normal_face"):
            face_detector.normal.seed(data["normal_face"])
