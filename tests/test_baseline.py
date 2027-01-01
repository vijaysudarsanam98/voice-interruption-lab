from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from voice_lab.audio import Capture, decode
from voice_lab.experiment import run
from voice_lab.interruption import Policy
from voice_lab.metrics import label, report, trials
from voice_lab.playback import Playback
from voice_lab.vad import Silero


def test_consecutive_and_rounding():
    policy = Policy(0.5, 65)
    assert [policy.update(x) for x in [0.6, 0.7, 0.49, 0.5, 0.8, 0.7]] == [
        False
    ] * 5 + [True]
    with pytest.raises(ValueError):
        Policy(0, 96)


def test_silero_zero():
    model = Silero()
    assert model.score(np.zeros(512, np.float32)) < 0.5
    with pytest.raises(ValueError):
        model.score(np.zeros(480, np.float32))


def test_audio(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros((4800, 2)), 48000)
    assert decode(path).shape == (1600,)


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_capture_gap(rate):
    c = Capture.__new__(Capture)
    c.rate = rate
    c.blocks = deque(maxlen=8)
    c.sequence = c.drops = c.overflows = 0
    timing = SimpleNamespace(currentTime=1, inputBufferAdcTime=0.99)
    status = SimpleNamespace(input_overflow=False)
    samples = np.zeros((rate // 100, 1), np.float32)
    for _ in range(10):
        c.receive(samples, len(samples), timing, status)
    block, _, gap = next(c.chunks(lambda: bool(c.blocks)))
    assert gap and c.drops == 2 and block.shape == (512,)


def test_stop_callback(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.ones(512), 16000)
    p = Playback(path, None, True)
    out = np.empty((128, 2))
    status = SimpleNamespace(output_underflow=False)
    p.fill(out, 128, None, status)
    assert out.min() > 0.9
    p.stop = True
    p.fill(out, 128, None, status)
    assert not out.any() and p.position == 128 and p.stopped >= p.start


def test_silent_replay_and_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sf.write("test.wav", np.zeros(2048), 16000)
    r = run(clip="test.wav", silent=True, response="test.wav")
    assert not r["interrupted"] and r["frames"] == 4
    label(r["id"], "no", None)
    assert report(trials().values())["false_rate"] == 0
    label(r["id"], "yes", 50)
    assert report(trials().values())["miss_rate"] == 1
    with pytest.raises(ValueError):
        label(r["id"], "yes", 999)


def test_metrics():
    assert report([])["false_rate"] is None

    def row(expected, decision):
        return dict(
            cancelled=False,
            frames=1,
            expected=expected,
            decision_ms=decision,
            interrupted=decision is not None,
            onset_ms=100,
            observed_ms=500,
            vad_ms=1,
            drops=0,
            overflows=0,
            underflows=0,
            cpu_pct=1,
            rss_mib=1,
        )

    m = report(
        [
            row("yes", 200),
            row("yes", 300),
            row("yes", 50),
            row("yes", None),
            row("no", 150),
            row("no", None),
        ]
    )
    assert m["false_rate"] == m["miss_rate"] == 0.5
    assert m["early"] == 1 and m["p50_ms"] == 150 and m["p95_ms"] == 195
