"""Sound effects: decode audio files ahead of time and play them (several at once) on one or two outputs."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac"}
RATE = 48000          # everything is converted to this once, so playing is instant
MAX_SECONDS = 60      # longer files would use a lot of memory; use a short clip instead
MAX_VOICES = 8        # sounds playing at the same moment


class Sound:
    """A decoded sound: stereo float32. Resampled copies are cached per output rate."""

    def __init__(self, data: np.ndarray, rate: int):
        self._by_rate = {rate: data}
        self._source_rate = rate

    def at(self, rate: int) -> np.ndarray:
        if rate not in self._by_rate:
            src = self._by_rate[self._source_rate]
            n = max(1, round(len(src) * rate / self._source_rate))
            x = np.linspace(0, len(src) - 1, n)
            self._by_rate[rate] = np.stack([np.interp(x, np.arange(len(src)), src[:, c]) for c in (0, 1)],
                                           axis=1).astype(np.float32)
        return self._by_rate[rate]


class _Output:
    """One audio device with its own mixer: every playing sound is a [data, position] pair."""

    def __init__(self, sd, device, volume: float):
        self.volume = volume
        self.voices: list[list] = []
        self.lock = threading.Lock()
        self.name = ""
        last_error = None
        for rate in (RATE, None):  # try 48 kHz first, then whatever the device prefers
            try:
                r = rate or int(sd.query_devices(device, "output")["default_samplerate"])
                self.stream = sd.OutputStream(samplerate=r, channels=2, dtype="float32", device=device,
                                              callback=self._callback, latency="low")
                self.stream.start()
                self.rate = r
                self.name = sd.query_devices(self.stream.device)["name"]
                return
            except Exception as e:
                last_error = e
        raise RuntimeError(str(last_error))

    def _callback(self, outdata, frames, _time, _status) -> None:
        outdata.fill(0)
        with self.lock:
            for voice in self.voices:
                data, pos = voice
                n = min(frames, len(data) - pos)
                outdata[:n] += data[pos:pos + n]
                voice[1] = pos + n
            self.voices = [v for v in self.voices if v[1] < len(v[0])]
        outdata *= self.volume
        np.clip(outdata, -1.0, 1.0, out=outdata)

    def add(self, sound: Sound) -> None:
        with self.lock:
            if len(self.voices) >= MAX_VOICES:
                self.voices.pop(0)
            self.voices.append([sound.at(self.rate), 0])

    def stop(self) -> None:
        with self.lock:
            self.voices.clear()

    def close(self) -> None:
        self.stream.close()


def find_output(sd, wanted) -> int | None:
    """Turn a device name (part of it is enough) or number from config.toml into a device number."""
    if wanted in ("", None):
        return None
    if isinstance(wanted, int):
        return wanted
    text = str(wanted).lower()
    devices = [(i, d) for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] > 0]
    matches = [(i, d) for i, d in devices if text in d["name"].lower()]
    if not matches:
        raise ValueError(f'no audio output matching "{wanted}" (run  meetfx --list-audio  to see them)')
    same_api = [i for i, d in matches if d["hostapi"] == sd.default.hostapi]
    return (same_api or [matches[0][0]])[0]


def list_outputs() -> list[str]:
    import sounddevice as sd
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] > 0 and d["hostapi"] == sd.default.hostapi:
            out.append(f"[{i}] {d['name']}")
    return out


class SoundPlayer:
    """Plays sound effects. `speakers` is what you hear; `call_device` (optional) is a second output,
    normally a virtual audio cable, that carries the sound into the call."""

    def __init__(self, settings: dict):
        self.enabled = False
        self.outputs: list[_Output] = []
        self._cache: dict[tuple, Sound | None] = {}
        self._lock = threading.Lock()
        self.problems: list[str] = []
        if not settings["enabled"]:
            return
        try:
            import sounddevice as sd
            import soundfile as sf
        except Exception as e:
            self.problems.append(f"sound is off: {e}")
            return
        self._sf = sf
        volume = float(settings["volume"])
        for label, wanted in (("speakers", settings["speakers"]), ("call_device", settings["call_device"])):
            if isinstance(wanted, str) and wanted.lower() == "off":
                continue
            if label == "call_device" and wanted in ("", None):
                continue
            try:
                self.outputs.append(_Output(sd, find_output(sd, wanted), volume))
            except Exception as e:
                self.problems.append(f"sound {label}: {e}")
        self.enabled = bool(self.outputs)

    def describe(self) -> str:
        return " + ".join(o.name for o in self.outputs)

    def load(self, path: Path) -> Sound | None:
        """Decode a file (cached; returns None if it can't be used)."""
        key = (path, path.stat().st_mtime_ns)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        sound = None
        try:
            info = self._sf.info(str(path))
            if info.duration > MAX_SECONDS:
                print(f"Sound {path.parent.name}/{path.name} is {info.duration:.0f}s long; "
                      f"please use a clip under {MAX_SECONDS}s.")
            else:
                data, rate = self._sf.read(str(path), dtype="float32", always_2d=True)
                if data.shape[1] == 1:
                    data = np.repeat(data, 2, axis=1)
                sound = Sound(np.ascontiguousarray(data[:, :2]), rate)
                sound.at(RATE)
        except Exception as e:
            print(f"Can't use sound {path.parent.name}/{path.name}: {e}")
        with self._lock:
            self._cache[key] = sound
        return sound

    def play(self, path: Path) -> None:
        if not self.enabled:
            return
        sound = self.load(path)
        if sound is not None:
            for output in self.outputs:
                output.add(sound)

    def stop(self) -> None:
        for output in self.outputs:
            output.stop()

    def close(self) -> None:
        for output in self.outputs:
            try:
                output.close()
            except Exception:
                pass
