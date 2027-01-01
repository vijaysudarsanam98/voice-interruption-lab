import subprocess
import tempfile
import time
from pathlib import Path

import sounddevice as sd

from .audio import decode, device

TEXT = (
    "Welcome to the voice interruption experiment. While I speak, the detector checks each short segment of incoming audio for speech. "
    "Try saying wait or stop, or play a recording of a different person. "
    "In this first experiment, every voice can interrupt me. The trial ends when this response finishes."
)


def prepare():
    path = Path("runs/response.wav")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "response.aiff"
            subprocess.run(["say", "-o", str(src), TEXT], check=True)
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16", str(src), str(path)],
                check=True,
            )
    return path


class Playback:
    def __init__(self, path, output, silent):
        self.position = 0
        self.start = self.stopped = self.finished = None
        self.stop = False
        self.stream = None
        if silent:
            self.rate = 16000
            self.audio = decode(path)
        else:
            info = device(output, "output")
            self.rate = int(info["default_samplerate"])
            self.audio = decode(path, self.rate)
            self.stream = sd.OutputStream(
                device=info["index"],
                samplerate=self.rate,
                channels=min(2, info["max_output_channels"]),
                dtype="float32",
                latency="low",
                callback=self.fill,
            )
        self.duration = len(self.audio) / self.rate
        self.underflows = 0

    def fill(self, out, frames, timing, status):
        now = time.monotonic()
        if self.start is None:
            self.start = now
        self.underflows += int(status.output_underflow)
        out.fill(0)
        if self.stop:
            if self.stopped is None:
                self.stopped = now
            return
        n = min(frames, len(self.audio) - self.position)
        if n:
            out[:n] = self.audio[self.position : self.position + n, None]
            self.position += n
        elif self.finished is None:
            self.finished = now
