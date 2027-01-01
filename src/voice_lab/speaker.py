"""Session-only speaker verification. Never persist enrollment audio or embeddings."""

from pathlib import Path

import numpy as np

from .vad import RATE


class Speaker:
    def __init__(self, minimum=0.50):
        import sherpa_onnx

        path = Path("models/voice.onnx")
        if not path.is_file():
            raise RuntimeError(
                "Missing models/voice.onnx. See Conversation setup in README."
            )
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(path), num_threads=1
        )
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self.minimum = minimum
        self.reference = None

    def embedding(self, samples):
        stream = self.extractor.create_stream()
        stream.accept_waveform(RATE, samples)
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            raise ValueError("More speech needed")
        vector = np.asarray(self.extractor.compute(stream))
        return vector / max(np.linalg.norm(vector), 1e-9)

    def enroll(self, samples):
        self.reference = self.embedding(samples)

    def score(self, samples):
        return float(self.embedding(samples) @ self.reference)
