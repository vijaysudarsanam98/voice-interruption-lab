"""File decoding and bounded Core Audio input."""

import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import soxr

from .vad import FRAME, RATE


def decode(path, rate=RATE):
    with tempfile.TemporaryDirectory() as tmp:
        if Path(path).suffix.lower() == ".m4a":
            converted = Path(tmp) / "memo.wav"
            subprocess.run(
                [
                    "afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16",
                    str(Path(path).resolve()),
                    str(converted),
                ],
                check=True,
                timeout=30,
            )
            path = converted
        with sf.SoundFile(path) as f:
            if (
                not 0 < f.frames <= 120 * f.samplerate
                or f.channels > 2
                or f.samplerate > 96000
            ):
                raise ValueError(
                    "Use a nonempty mono/stereo clip up to 120 seconds, 96 kHz"
                )
            audio = f.read(dtype="float32", always_2d=True).mean(axis=1)
            return (
                soxr.resample(audio, f.samplerate, rate)
                if f.samplerate != rate
                else audio
            )


def device(value, kind):
    if value is None:
        return sd.query_devices(kind=kind)
    if str(value).isdigit():
        return sd.query_devices(int(value), kind)
    matches = [
        d
        for d in sd.query_devices()
        if d["max_" + kind + "_channels"] and value.lower() in d["name"].lower()
    ]
    if len(matches) != 1:
        raise ValueError(f"Select exactly one {kind} using voice-lab devices")
    return matches[0]


class BufferedInput:
    def chunks(self, active):
        converter = (
            soxr.ResampleStream(self.rate, RATE, 1, quality="LQ")
            if self.rate != RATE
            else None
        )
        pending = np.empty(0, np.float32)
        previous = 0
        gap = False
        while active():
            if not self.blocks:
                if not self.active:
                    raise RuntimeError("Input disconnected")
                time.sleep(0.001)
                continue
            seq, timestamp, data, overflow = self.blocks.popleft()
            if seq != previous + 1 or overflow or not previous:
                self.drops += seq - previous - 1
                gap = bool(previous or overflow or seq > 1)
                if converter:
                    converter.clear()
                pending = pending[:0]
                origin = timestamp
                offset = 0
            previous = seq
            mono = data.mean(axis=1)
            samples = converter.resample_chunk(mono) if converter else mono
            pending = np.concatenate((pending, samples))
            while len(pending) >= FRAME:
                yield pending[:FRAME], origin + offset / RATE, gap
                offset += FRAME
                pending = pending[FRAME:]
                gap = False


class Capture(BufferedInput):
    @property
    def active(self):
        return self.stream.active

    def __init__(self, source):
        info = device(source, "input")
        self.rate = int(info["default_samplerate"])
        self.blocks = deque(maxlen=8)
        self.sequence = self.drops = self.overflows = 0
        self.stream = sd.InputStream(
            device=info["index"],
            channels=min(2, info["max_input_channels"]),
            samplerate=self.rate,
            blocksize=round(self.rate * 0.01),
            dtype="float32",
            latency="low",
            callback=self.receive,
        )

    def receive(self, data, frames, timing, status):
        self.sequence += 1
        self.overflows += int(status.input_overflow)
        start = time.monotonic() - (timing.currentTime - timing.inputBufferAdcTime)
        self.blocks.append((self.sequence, start, data.copy(), status.input_overflow))


class PhoneInput(BufferedInput):
    def __init__(self, rate):
        if rate not in (16000, 24000, 32000, 44100, 48000, 96000):
            raise ValueError("Unsupported phone sample rate")
        self.rate = rate
        # Absorb short Wi-Fi bursts without adding a fixed playback delay.
        self.blocks = deque(maxlen=20)
        self.drops = self.overflows = 0
        self.first = None
        self.last = time.monotonic()

    @property
    def active(self):
        return time.monotonic() - self.last < 2

    def receive(self, packet):
        # One little-endian sequence number followed by 10 ms of mono float32.
        if len(packet) != 4 + 4 * (self.rate // 100):
            raise ValueError("Invalid PCM packet size")
        seq = int.from_bytes(packet[:4], "little")
        if self.first is None:
            self.first = seq
        self.last = time.monotonic()
        data = np.frombuffer(packet, dtype="<f4", offset=4)
        if not np.isfinite(data).all():
            raise ValueError("Invalid PCM")
        self.blocks.append(
            (seq - self.first + 1, self.last - 0.010, data[:, None], False)
        )
