"""Reads config.toml, filling in defaults for anything that's missing."""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path

DEFAULTS = {
    "camera": {"index": 0, "width": 1280, "height": 720, "fps": 30},
    "output": {"virtual_camera": True, "mirror": False},
    "preview": {"window": True, "mirror": False, "hud": True, "on_top": False},
    "controls": {"hotkeys": True, "capture_background": "ctrl+alt+b", "disappear": "ctrl+alt+d",
                 "come_back": "ctrl+alt+a", "countdown": 3},
    "gestures": {"hold_time": 0.4, "release_time": 0.3, "min_confidence": 0.55, "extra_gestures": True},
    "disappear": {"gesture": "peace_sideways", "mode": "toggle", "style": "dust", "duration": 1.2},
    "focus": {"enabled": True, "people": 3},
    "face": {"enabled": True, "sad": 0.35, "look_down": 8, "eyes_down": 0.25, "surprised": 0.6,
             "side_eye": 0.65, "side_turn": 20, "side_lids": 0.75, "side_down": 0.4, "eyes_closed": 0.8},
    "sound": {"enabled": True, "volume": 0.8, "speakers": "", "call_device": ""},
    "memes": {
        "position": "hand",
        "size": 0.7,
        "duration": 3.0,
        "animation": "pop",
        "green_screen": False,
        "order": "shuffle",
        # Expressions can flicker or happen by accident, so they need longer holds and a cooldown.
        "sad": {"hold_time": 0.8, "cooldown": 6.0},
        "side_eye": {"hold_time": 0.8, "cooldown": 8.0},
        "surprised": {"hold_time": 0.5, "cooldown": 5.0},
        "eyes_closed": {"hold_time": 1.5, "cooldown": 8.0},
        "thinking": {"hold_time": 0.7},
        "pointing_at_me": {"hold_time": 0.4},
        "begging": {"hold_time": 0.6},
        "time_out": {"hold_time": 0.6},
    },
}

POSITIONS = {"hand", "center", "top", "bottom", "left", "right",
             "top-left", "top-right", "bottom-left", "bottom-right", "fullscreen"}


class Config:
    def __init__(self, data: dict):
        self.data = data

    def __getitem__(self, section: str) -> dict:
        return self.data[section]

    def meme(self, gesture: str) -> dict:
        """Settings for one gesture: the [memes] defaults plus its [memes.<gesture>] overrides."""
        memes = self.data["memes"]
        settings = {k: v for k, v in memes.items() if not isinstance(v, dict)}
        settings.setdefault("hold_time", self.data["gestures"]["hold_time"])
        settings.setdefault("cooldown", 0.0)  # seconds before the same trigger can fire again
        settings.update(memes.get(gesture, {}))
        return settings


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path) -> Config:
    data = {}
    if path.is_file():
        with open(path, "rb") as f:
            try:
                data = tomllib.load(f)
            except tomllib.TOMLDecodeError as e:
                raise SystemExit(f"There's a mistake in {path.name}: {e}")
    else:
        print(f"No config file at {path}, using defaults.")
    cfg = Config(_merge(DEFAULTS, data))
    _warn_about_typos(cfg)
    return cfg


def _warn_about_typos(cfg: Config) -> None:
    from .gestures import ALL_GESTURES

    names = ", ".join(ALL_GESTURES)
    if cfg["disappear"]["gesture"] not in ALL_GESTURES:
        print(f"config: [disappear] gesture should be one of: {names}")
    if cfg["disappear"]["mode"] not in ("toggle", "hold"):
        print('config: [disappear] mode should be "toggle" or "hold"')
    if cfg["disappear"]["style"] not in ("dust", "fade"):
        print('config: [disappear] style should be "dust" or "fade"')
    for key, value in cfg["memes"].items():
        if isinstance(value, dict) and key not in ALL_GESTURES:
            print(f"config: [memes.{key}] isn't a gesture I know. Use one of: {names}")
    for gesture in ALL_GESTURES:
        settings = cfg.meme(gesture)
        if settings["position"] not in POSITIONS:
            print(f"config: position \"{settings['position']}\" for {gesture} should be one of: "
                  + ", ".join(sorted(POSITIONS)))
