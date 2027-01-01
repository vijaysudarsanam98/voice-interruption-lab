import io
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from voice_lab import speech


def test_local_voice_returns_playable_reply(monkeypatch, tmp_path):
    (tmp_path / "model.int8.onnx").touch()
    monkeypatch.setattr(speech, "MODEL", tmp_path)

    def generate(text, sid, speed):
        assert (text, sid, speed) == ("Hello", 16, 1.0)
        return SimpleNamespace(samples=np.ones(2400) * 0.2, sample_rate=24000)

    monkeypatch.setattr(speech, "speaker", lambda: SimpleNamespace(generate=generate))
    samples, rate = sf.read(io.BytesIO(speech.synthesize("Hello")))
    assert (
        rate == 24000 and len(samples) == 2400 and np.allclose(samples, 0.2, atol=0.001)
    )


def test_missing_model_uses_mac_voice(monkeypatch, tmp_path):
    monkeypatch.setattr(speech, "MODEL", tmp_path)

    def say(args, **kwargs):
        assert args[:3] == ["say", "-v", "Daniel"]
        speech.Path(args[-1]).write_bytes(b"speech")

    monkeypatch.setattr(speech.subprocess, "run", say)
    assert speech.synthesize("Hello") == b"speech"
