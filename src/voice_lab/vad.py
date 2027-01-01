"""Silero streaming reference for 16 kHz mono PCM."""

from importlib.metadata import distribution

import numpy as np
import onnxruntime as ort

RATE = 16000
FRAME = 512
MODEL = distribution("silero-vad").locate_file("silero_vad/data/silero_vad.onnx")


class Silero:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(MODEL), options, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros(64, np.float32)

    def score(self, samples):
        if samples.shape != (FRAME,):
            raise ValueError("Expected 512 mono samples")
        audio = np.concatenate((self.context, samples))[None, :]
        probability, self.state = self.session.run(
            None, {"input": audio, "state": self.state, "sr": np.array(RATE, np.int64)}
        )
        self.context = samples[-64:].copy()
        return probability.item()
