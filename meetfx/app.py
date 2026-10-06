"""MeetFX: hand-gesture memes and a vanishing act for video calls.

Reads your webcam, watches your hands, draws memes / makes you vanish, and sends the result to a
virtual camera ("OBS Virtual Camera") that you pick as your camera in Google Meet, Zoom, etc.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import calibrate
from .camera import FrameSource
from .config import load_config
from .controls import Button, GlobalHotkeys, Toolbar, pretty_hotkey
from .face import FaceDetector
from .gestures import ALL_GESTURES, POINTING, GestureDetector, GestureTracker, pointing_features
from .hud import GREEN, GREY, ORANGE, WHITE, draw_hud, draw_panel
from .memes import MemeLibrary
from .models import ensure_model
from .sound import SoundPlayer, list_outputs
from .triggers import find_triggers
from .vanish import PersonSegmenter, Vanisher, your_region

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_FILE = ROOT / "calibration.json"
WINDOW = "MeetFX preview"
PREVIEW_WIDTH = 800
FOOTER = ("Keys:  G pause gestures   T test next meme   F face numbers   Space clear   "
          "M mirror   H hide overlay   Q quit")
KEYS = {"b": "capture", "d": "disappear", "a": "come_back", "p": "pin", "c": "calibrate", "g": "gestures",
        "f": "face_debug", "t": "test_next", "h": "hud", "m": "mirror", " ": "clear", "q": "quit"}
# The same physical keys on a Russian (ЙЦУКЕН) layout, so the keys work whichever layout is on.
RU_KEYS = {"и": "b", "в": "d", "ф": "a", "з": "p", "с": "c", "п": "g", "а": "f", "е": "t", "р": "h", "ь": "m",
           "й": "q"}


class MeetFX:
    """Everything between the webcam and the virtual camera."""

    def __init__(self, cfg, frame_size: tuple[int, int], root: Path = ROOT):
        W, H = frame_size
        models = root / "models"
        g, d = cfg["gestures"], cfg["disappear"]
        self.cfg = cfg
        self.aspect = W / H
        # Focus on one person: track a few people's faces and hands so we can tell yours apart.
        self.focus = bool(cfg["focus"]["enabled"])
        self.detector = GestureDetector(ensure_model(models, "gesture_recognizer.task"),
                                        g["min_confidence"], g["extra_gestures"], num_hands=4 if self.focus else 2)
        self.face = FaceDetector(ensure_model(models, "face_landmarker.task"), cfg["face"],
                                 people=int(cfg["focus"]["people"]) if self.focus else 1) \
            if cfg["face"]["enabled"] else None
        segmenter_model = "selfie_segmenter_landscape.tflite" if W / H > 1.5 else "selfie_segmenter.tflite"
        self.segmenter = PersonSegmenter(ensure_model(models, segmenter_model))
        self.work_size = (320, max(2, round(320 * H / W)))
        self.vanisher = Vanisher((W, H), self.work_size, d["style"], d["duration"])
        self.sounds = SoundPlayer(cfg["sound"])
        self.memes = MemeLibrary(root / "memes", cfg, self.sounds)
        self.tracker = GestureTracker(lambda name: float(cfg.meme(name)["hold_time"]), g["release_time"])
        self.disappear_gesture = d["gesture"]
        self.disappear_mode = d["mode"]
        self.gestures_on = True
        self.seen: set[str] = set()   # triggers detected this frame (for the preview)
        self.your_hands = []          # hands that belong to you (all hands without focus)
        self._region = None           # where you are in the picture (see your_region)...
        self._region_time = -1e9      # ...and when that was last updated
        self._holding = False
        self._frame_no = 0
        self._timestamp = 0
        self._last_t: float | None = None

    def process(self, frame, t: float):
        """Take one webcam frame, return the frame the call should see."""
        timestamp = max(int(t * 1000), self._timestamp + 1)  # MediaPipe wants strictly increasing ms
        self._timestamp = timestamp
        dt = 0.0 if self._last_t is None else min(t - self._last_t, 0.1)
        self._last_t = t
        self._frame_no += 1

        self.detector.submit(frame, timestamp)  # async: results show up in detector.hands
        if self.face is not None and self._frame_no % 2 == 0:  # expressions don't need 30 readings a second
            self.face.submit(frame, timestamp)
        v = self.vanisher
        # Finding you in the picture is only needed every frame while you're (dis)appearing;
        # otherwise every 3rd frame is plenty, which leaves more CPU for the call itself.
        small = mask = None
        if v.invisible or v.progress > 0 or v.capture_at is not None or v.coverage < 0.999 \
                or self._frame_no % 3 == 0:
            small = cv2.resize(frame, self.work_size, interpolation=cv2.INTER_AREA)
            mask = self.segmenter(small, timestamp)
        hands = self.detector.hands
        face_now = self.face.current(t) if self.face else None
        face_recent = self.face.current(t, max_age=1.0) if self.face else None
        region = None
        if self.focus and mask is not None:  # only you vanish, not other people in the shot
            if face_recent is not None and (self._region is None or self._frame_no % 3 == 0):
                self._region, self._region_time = your_region(face_recent, self.work_size, mask), t
            if t - self._region_time < 5.0:  # keep using it if you look away for a moment
                region = self._region
        v.update(frame, small, mask, t, dt, [h.box for h in hands], region)

        found = find_triggers(hands, face_now, face_recent, self.aspect, self.focus)
        self.your_hands = found.hands
        seen = found.names if self.gestures_on else set()
        self.seen = seen
        for name in self.tracker.update(seen, t):
            if name == self.disappear_gesture and self.disappear_mode == "toggle":
                v.toggle()
            self.memes.trigger(name, t)  # does nothing if memes/<name>/ is empty
        active = self.tracker.active
        if self.disappear_mode == "hold":
            holding = self.disappear_gesture in active
            if holding != self._holding:  # only on changes, so the buttons still work in between
                self._holding = holding
                v.set_invisible(holding)
        self.memes.keep_alive(active, t)

        out = v.render(frame, t)
        return self.memes.render(out, t, found.anchors)

    def testable_gestures(self) -> list[str]:
        return [g for g in ALL_GESTURES if self.memes.has_content(g)]

    def close(self) -> None:
        self.detector.close()
        if self.face is not None:
            self.face.close()
        self.segmenter.close()
        self.memes.close()
        self.sounds.close()


class Preview:
    """The preview window: what the call sees, a status overlay (only for you), and buttons."""

    def __init__(self, fx: MeetFX, frame_size: tuple[int, int], cfg, hotkeys: dict[str, str],
                 mirror_output: bool):
        W, H = frame_size
        self.fx = fx
        self.width = min(PREVIEW_WIDTH, W)
        self.height = round(self.width * H / W)
        self.hud_on = bool(cfg["preview"]["hud"])
        self.mirror = bool(cfg["preview"]["mirror"])
        self.mirror_output = mirror_output
        self.on_top = False
        self.face_debug = False
        self.calibration: calibrate.Calibration | None = None
        self.flash, self.flash_until = "", 0.0
        v = fx.vanisher

        def hint(action: str, key: str) -> str:
            return f"{key}  or  {pretty_hotkey(hotkeys[action])}" if action in hotkeys else f"key {key}"

        def capture_label() -> str:
            if v.capture_at is None:
                return "Capture background"
            left = v.capture_at - time.monotonic()
            return f"Leave the shot... {math.ceil(left)}" if left > 0 else "Capturing..."

        self.toolbar = Toolbar([
            Button("capture", capture_label, hint("capture", "B"), (175, 115, 45),
                   enabled=lambda: v.capture_at is None),
            Button("disappear", lambda: "Invisible" if v.invisible else "Disappear", hint("disappear", "D"),
                   (150, 60, 135), enabled=lambda: not v.invisible, active=lambda: v.invisible),
            Button("come_back", "Come back", hint("come_back", "A"), (70, 150, 55),
                   enabled=lambda: v.invisible, weight=0.8),
            Button("calibrate", lambda: "Cancel" if self.calibration else "Calibrate",
                   "key C  (20 sec)", (40, 130, 175), active=lambda: self.calibration is not None, weight=0.8),
            Button("pin", lambda: "Pinned" if self.on_top else "Pin on top", "key P", (95, 95, 95),
                   active=lambda: self.on_top, weight=0.62),
        ], footer=FOOTER)
        self.bar_height = self.toolbar.height(self.width)
        self.canvas = np.zeros((self.height + self.bar_height, self.width, 3), np.uint8)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.width, self.height + self.bar_height)
        cv2.setMouseCallback(WINDOW, self.toolbar.on_mouse)
        self.set_on_top(bool(cfg["preview"]["on_top"]))

    def set_on_top(self, on: bool) -> None:
        self.on_top = on
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1 if on else 0)

    def say(self, text: str, t: float, seconds: float = 1.5) -> None:
        self.flash, self.flash_until = text, t + seconds

    def show(self, out: np.ndarray, t: float, status: list) -> None:
        view = out if out.shape[1] == self.width else cv2.resize(out, (self.width, self.height),
                                                                 interpolation=cv2.INTER_AREA)
        video = self.canvas[:self.height]
        video[:] = cv2.flip(view, 1) if self.mirror else view
        if self.hud_on or self.calibration is not None:
            v = self.fx.vanisher
            banner = None
            if self.calibration is not None:
                banner = self.calibration.banner(t)
            elif v.capture_at is not None:
                left = v.capture_at - t
                banner = f"Step out of the shot!\n{math.ceil(left)}" if left > 0 else "Capturing..."
            elif t < self.flash_until:
                banner = self.flash
            fx = self.fx
            yours = fx.your_hands
            ignored = [h for h in fx.detector.hands if not any(h is y for y in yours)]
            faces = []
            face = fx.face.current(t, max_age=1.0) if fx.face is not None else None
            if fx.focus and face is not None and face.others:  # show who's who once there's a crowd
                faces = [(face.box, "you", GREEN)] + [(_box(p), "ignored", GREY) for p in face.others]
            draw_hud(video, status, yours, lambda g: fx.tracker.progress(g, t),
                     mirror=self.mirror != self.mirror_output, banner=banner, ignored_hands=ignored, faces=faces)
            if self.face_debug:
                lines = fx.face.debug_lines() if fx.face is not None else ["Face tracking is off"]
                draw_panel(video, lines + [pointing_line(yours)])
        self.toolbar.draw(self.canvas[self.height:], self.height)
        cv2.imshow(WINDOW, self.canvas)

    def poll(self) -> list[str]:
        """Handle window events; returns the actions asked for (keys and button clicks)."""
        code = cv2.waitKeyEx(1)
        actions = self.toolbar.clicks()
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return actions + ["quit"]
        if code == 27:
            actions.append("quit")
        elif 0 < code < 0x110000:
            ch = chr(code).lower()
            ch = RU_KEYS.get(ch, ch)
            if ch in KEYS:
                actions.append(KEYS[ch])
            elif "1" <= ch <= "9":
                actions.append("test:" + ch)
        return actions


def pointing_line(hands) -> str:
    """The numbers behind 'pointing at me' for the most pointing-like hand (for the F panel)."""
    found = [(h, pointing_features(h.world)) for h in hands if h.world is not None]
    if not found:
        return "pointing    no hand in view"
    hand, f = max(found, key=lambda hf: hf[1]["index"] - hf[1]["others"])
    p = POINTING
    return (f"pointing    finger {f['index']:.2f} (need {p['min_reach']}), others {f['others']:.2f} "
            f"(margin {p['margin']}), back at you {f['away']:+.2f} (need {p['min_away']})"
            + ("   ON" if hand.gesture == "pointing_at_me" else ""))


def open_virtual_camera(width: int, height: int, fps: int):
    try:
        import pyvirtualcam
    except ImportError:
        print("pyvirtualcam isn't installed, so this is preview-only.")
        return None
    try:
        cam = pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.BGR)
    except Exception as e:
        print(f"\nVirtual camera not available ({e}).")
        print("  -> Install OBS Studio from https://obsproject.com (it provides 'OBS Virtual Camera'),")
        print("     then restart MeetFX. Running preview-only for now.\n")
        return None
    print(f"Virtual camera ON. In Google Meet pick '{cam.device}' as your camera.")
    return cam


def parse_args(argv):
    p = argparse.ArgumentParser(prog="meetfx", description="Hand-gesture memes + vanishing act for video calls.")
    p.add_argument("--camera", type=int, help="webcam number (overrides config.toml)")
    p.add_argument("--source", help="use a video/image file instead of the webcam (for testing)")
    p.add_argument("--config", default=str(ROOT / "config.toml"), help="path to config.toml")
    p.add_argument("--no-vcam", action="store_true", help="don't send to the virtual camera")
    p.add_argument("--no-preview", action="store_true", help="no preview window (Ctrl+C to quit)")
    p.add_argument("--list-audio", action="store_true", help="list the sound outputs you can use, then exit")
    return p.parse_args(argv)


def print_setup(fx: MeetFX, hotkeys: GlobalHotkeys) -> None:
    print("\nTriggers (each has a folder under memes/):")
    for g in ALL_GESTURES:
        n, s = fx.memes.counts.get(g, 0), fx.memes.sound_counts.get(g, 0)
        parts = []
        if g == fx.disappear_gesture:
            parts.append(f"vanish ({fx.disappear_mode})")
        if n:
            parts.append(f"{n} meme{'s' if n != 1 else ''}")
        if s:
            parts.append(f"{s} sound{'s' if s != 1 else ''}")
        print(f"  {g:<15} {' + '.join(parts) if parts else '-  (empty)'}")
    if fx.face is None:
        print("Face tracking is off ([face] enabled = false), so sad / surprised / side_eye / eyes_closed / thinking are inactive.")
    if fx.sounds.enabled:
        print(f"\nSound effects play on: {fx.sounds.describe()}")
    for problem in fx.sounds.problems:
        print(f"Note: {problem}")
    names = {"capture": "capture background", "disappear": "disappear", "come_back": "come back"}
    if hotkeys.registered:
        print("\nShortcuts that work even while Meet is in front:")
        for action, keys in hotkeys.registered.items():
            print(f"  {pretty_hotkey(keys):<12} {names[action]}")
    for keys in hotkeys.failed:
        print(f"Couldn't set up the shortcut {pretty_hotkey(keys)} (another app may be using it). "
              "Change it under [controls] in config.toml.")
    print()


def status_lines(fx: MeetFX, vcam, fps: float, camera_fps: float, t: float | None = None) -> list:
    v = fx.vanisher
    ready = v.coverage > 0.995
    lines = [
        (f"MeetFX {fps:.0f} fps    camera {camera_fps:.0f} fps", WHITE if camera_fps >= 20 else ORANGE),
        ("Virtual cam: ON" if vcam else "Virtual cam: OFF (preview only)", GREEN if vcam else ORANGE),
        ("Background: ready" if ready else f"Background: {v.coverage:.0%} - step out of the shot for 2s",
         GREEN if ready else ORANGE),
        ("Gestures: ON" if fx.gestures_on else "Gestures: PAUSED (press G)", GREEN if fx.gestures_on else ORANGE),
        (f"You: INVISIBLE  ({fx.disappear_gesture.replace('_', ' ')} again, or Come back)" if v.invisible
         else "You: visible",
         ORANGE if v.invisible else WHITE),
    ]
    if t is not None:  # triggers that are being held but haven't fired yet
        holding = [(n, fx.tracker.progress(n, t)) for n in sorted(fx.seen)]
        holding = [f"{n.replace('_', ' ')} {p:.0%}" for n, p in holding if 0 < p < 1]
        if holding:
            lines.append(("Holding: " + ",  ".join(holding), ORANGE))
        face = fx.face.current(t, max_age=1.0) if fx.face is not None else None
        if fx.focus and face is not None and face.others:
            n = len(face.others)
            lines.append((f"Focus: only you ({n} other {'person' if n == 1 else 'people'} ignored)", GREEN))
    return lines


def _box(points) -> tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    if args.list_audio:
        print("Sound outputs (use the name, or part of it, or its number, under [sound] in config.toml):")
        print("\n".join("  " + line for line in list_outputs()))
        return 0
    cfg = load_config(Path(args.config))
    cam_cfg, ctl = cfg["camera"], cfg["controls"]
    source = args.source or (args.camera if args.camera is not None else int(cam_cfg["index"]))

    print("Opening camera...")
    try:
        cam = FrameSource(source, cam_cfg["width"], cam_cfg["height"], cam_cfg["fps"])
    except RuntimeError as e:
        print(e)
        return 1
    frame = cam.read(timeout=6.0)
    if frame is None:
        print("The camera opened but isn't sending a picture. Close other apps using it "
              "(Meet, Zoom, Camera app), or try --camera 1.")
        cam.close()
        return 1
    H, W = frame.shape[:2]
    print(f"Using {cam.name} at {W}x{H}.")

    fx = MeetFX(cfg, (W, H))
    calibration = calibrate.load(CALIBRATION_FILE)
    if calibration:
        calibrate.apply(calibration, fx.face)
    vcam = None
    if cfg["output"]["virtual_camera"] and not args.no_vcam:
        vcam = open_virtual_camera(W, H, int(cam_cfg["fps"]))
    hotkeys = GlobalHotkeys({"capture": ctl["capture_background"], "disappear": ctl["disappear"],
                             "come_back": ctl["come_back"]} if ctl["hotkeys"] else {})
    countdown = float(ctl["countdown"])
    mirror_output = bool(cfg["output"]["mirror"])
    show = bool(cfg["preview"]["window"]) and not args.no_preview
    print_setup(fx, hotkeys)
    if calibration:
        print(f"Using your calibration from {calibration.get('created', '?')} ({CALIBRATION_FILE.name}; "
              "delete it to go back to the numbers in config.toml).")
    else:
        print("Tip: click Calibrate in the preview (20 seconds) so the face and pointing memes fit YOUR face.")
    print("Tip: step out of the shot for ~2 seconds so MeetFX learns your background.")
    print("Quit: press Q in the preview window." if show else "No preview window. Quit with Ctrl+C.")
    preview = Preview(fx, (W, H), cfg, hotkeys.registered, mirror_output) if show else None
    test_next = [0]         # which trigger the T key fires next
    gestures_before = [True]  # whether triggers were on before a calibration paused them

    def finish_calibration(t: float) -> None:
        cal, preview.calibration = preview.calibration, None
        fx.gestures_on = gestures_before[0]
        face_set, point_set, normal, report, status = cal.analyze()
        print("\nCalibration results:")
        for line in report:
            print("  - " + line)
        try:
            print(f"  (everything measured is in {cal.write_log(ROOT / 'logs')})")
        except OSError:
            pass
        if face_set or point_set:
            old = calibrate.load(CALIBRATION_FILE) or {}  # keep earlier results for parts that failed now
            calibrate.save(CALIBRATION_FILE, {**(old.get("face") or {}), **face_set},
                           {**(old.get("pointing") or {}), **point_set}, normal)
            calibrate.apply({"face": face_set, "pointing": point_set, "normal_face": normal}, fx.face,
                            seed_normal_face=True)
            print(f"  Saved to {CALIBRATION_FILE.name}.")
        preview.say("Calibration done\n" + "\n".join(f"{k}: {v}" for k, v in status.items()), t, 7.0)

    def test(name: str, t: float) -> None:
        fx.memes.trigger(name, t, force=True)  # test keys ignore the cooldown
        if preview:
            preview.say(name.replace("_", " "), t, 1.0)

    def act(action: str, t: float) -> None:
        v = fx.vanisher
        if action == "capture":
            if v.capture_at is None:
                v.request_capture(t + countdown)
        elif action == "disappear":
            v.set_invisible(True)
        elif action == "come_back":
            v.set_invisible(False)
        elif action == "gestures":
            fx.gestures_on = not fx.gestures_on
            fx.tracker.reset()
            if preview:
                preview.say("Gestures ON" if fx.gestures_on else "Gestures paused", t)
        elif action == "clear":
            fx.memes.clear(t)
        elif action == "test_next":
            testable = fx.testable_gestures()
            if testable:
                test(testable[test_next[0] % len(testable)], t)
                test_next[0] += 1
        elif action.startswith("test:"):
            testable, i = fx.testable_gestures(), int(action[5:]) - 1
            if i < len(testable):
                test(testable[i], t)
        elif preview is None:
            return
        elif action == "pin":
            preview.set_on_top(not preview.on_top)
        elif action == "hud":
            preview.hud_on = not preview.hud_on
        elif action == "mirror":
            preview.mirror = not preview.mirror
        elif action == "face_debug":
            preview.face_debug = not preview.face_debug
            preview.hud_on = preview.hud_on or preview.face_debug
        elif action == "calibrate":
            if preview.calibration is None:  # start: pause the memes while you pull faces
                gestures_before[0], fx.gestures_on = fx.gestures_on, False
                fx.tracker.reset()
                fx.memes.clear(t)
                preview.calibration = calibrate.Calibration(t)
            else:
                preview.calibration = None
                fx.gestures_on = gestures_before[0]
                preview.say("Calibration cancelled", t)

    fast_timer = sys.platform == "win32"
    if fast_timer:
        ctypes.windll.winmm.timeBeginPeriod(1)  # lets waitKey(1) wait ~1 ms instead of ~15 ms
    fps, last, start = 0.0, time.monotonic(), time.monotonic()
    warned_slow = False
    was_capturing, was_ready = False, fx.vanisher.coverage > 0.995
    try:
        while True:
            if frame is None:
                frame = cam.read(timeout=3.0)
                if frame is None:
                    print("Lost the camera feed.")
                    break
            t = time.monotonic()
            if t > last:
                fps = 1.0 / (t - last) if not fps else 0.9 * fps + 0.1 / (t - last)
            last = t

            out = fx.process(frame, t)
            frame = None
            if mirror_output:
                out = cv2.flip(out, 1)
            if vcam is not None:
                vcam.send(out)

            if not warned_slow and t - start > 4 and args.source is None and 0 < cam.fps < 20:
                warned_slow = True
                print(f"Heads up: the camera only delivers {cam.fps:.0f} fps. If it looks laggy, "
                      "try width = 960 and height = 540 (or 640 x 480) in config.toml.")
            v = fx.vanisher
            capturing, ready = v.capture_at is not None, v.coverage > 0.995
            if preview and ((was_capturing and not capturing) or (ready and not was_ready)):
                preview.say("Background captured!", t)
            was_capturing, was_ready = capturing, ready

            if preview is not None and preview.calibration is not None:
                preview.calibration.update(t, fx.face.current(t) if fx.face else None, fx.your_hands)
                if preview.calibration.done:
                    finish_calibration(t)

            actions = hotkeys.poll()
            if preview is not None:
                preview.show(out, t, status_lines(fx, vcam, fps, cam.fps, t))
                actions += preview.poll()
            if "quit" in actions:
                break
            for action in actions:
                act(action, t)
    except KeyboardInterrupt:
        pass
    finally:
        if fast_timer:
            ctypes.windll.winmm.timeEndPeriod(1)
        hotkeys.close()
        cam.close()
        fx.close()
        if vcam is not None:
            vcam.close()
        cv2.destroyAllWindows()
    return 0
