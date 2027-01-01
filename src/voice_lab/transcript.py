"""Optional, in-memory English captions. No ASR input to the VAD policy."""

from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread

import numpy as np

from .vad import RATE

MODEL = "sherpa-onnx-streaming-zipformer-en-2023-06-26"
DIRECTORY = Path("models") / MODEL


def recognizer():
    if not (DIRECTORY / "tokens.txt").is_file():
        return None
    import sherpa_onnx

    paths = {
        part: str(next(DIRECTORY.glob(part + "-*.int8.onnx")))
        for part in ("encoder", "decoder", "joiner")
    }
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(DIRECTORY / "tokens.txt"), num_threads=1, **paths
    )


class Captions:
    def __init__(self, model):
        self.model = model
        self.queue = Queue(maxsize=32)
        self.text = ""
        self.notice = "" if model else "English model unavailable"
        self.thread = Thread(target=self.decode, daemon=True)

    def __enter__(self):
        if self.model:
            self.thread.start()
        return self

    def feed(self, chunk, gap):
        if not self.model:
            return
        if gap:
            self.notice = "Audio gap · some words may be missing"
        try:
            self.queue.put_nowait(chunk.copy())
        except Full:
            self.notice = "Transcript delayed · some words may be missing"

    def __exit__(self, *args):
        if self.thread.is_alive():
            while self.thread.is_alive():
                try:
                    self.queue.put_nowait(None)
                    break
                except Full:
                    self.notice = "Transcript incomplete"
                    try:
                        self.queue.get_nowait()
                    except Empty:
                        pass
            self.thread.join(timeout=1)
            if self.thread.is_alive():
                self.notice = "Transcript incomplete"

    def decode(self):
        try:
            stream = self.model.create_stream()
            # Give the encoder context for speech that starts on the first frame.
            stream.accept_waveform(RATE, np.zeros(RATE // 10, np.float32))
            while True:
                samples = self.queue.get()
                if samples is None:
                    stream.accept_waveform(RATE, np.zeros(RATE // 2, np.float32))
                    stream.input_finished()
                else:
                    stream.accept_waveform(RATE, samples)
                while self.model.is_ready(stream):
                    self.model.decode_stream(stream)
                self.text = self.model.get_result(stream).strip()
                if samples is None:
                    break
        except Exception:
            self.notice = "Transcription failed"


MOONSHINE = Path("models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27")


def compact_recognizer():
    if not (MOONSHINE / "tokens.txt").exists():
        return None
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
        encoder=str(MOONSHINE / "encoder_model.ort"),
        decoder=str(MOONSHINE / "decoder_model_merged.ort"),
        tokens=str(MOONSHINE / "tokens.txt"),
        num_threads=2,
    )


class PhraseCaptions(Captions):
    """Decode a growing phrase off the audio thread, then finalize on a pause."""

    def decode(self):
        from collections import deque

        blocks = deque(maxlen=625)
        since_update = 0
        try:
            while True:
                chunk = self.queue.get()
                if chunk is not None:
                    blocks.append(chunk)
                    since_update += 1
                    if since_update < 12 or not self.queue.empty():
                        continue
                if blocks and (since_update or not self.text):
                    stream = self.model.create_stream()
                    audio = np.concatenate(blocks)
                    stream.accept_waveform(RATE, audio)
                    self.model.decode_stream(stream)
                    self.text = stream.result.text.strip()
                    since_update = 0
                if chunk is None:
                    return
        except Exception:
            self.notice = "Transcription failed"
            self.text = ""
