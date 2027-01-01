from types import SimpleNamespace

import numpy as np
import pytest

from voice_lab import conversation as chat


class Voice:
    def __init__(self, minimum):
        self.minimum = minimum
        self.reference = None
        self.value = 0.8

    def enroll(self, audio):
        self.reference = True

    def score(self, audio):
        return self.value


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(chat, "Speaker", Voice)
    monkeypatch.setattr(chat, "generate", lambda messages: ("Fine", b""))
    c = chat.Conversation(
        object(), None, True, dict(threshold=0.5, minimum=96), lambda data: None
    )
    c.phrase = [np.ones(512, np.float32)] * 40
    c.words = "What time is it"
    yield c
    c.pool.shutdown()


def test_enrollment_waits_for_voice_and_pause(session):
    c = session
    for p in [0] * 180 + [0.95] * 125:
        c.frame(np.zeros(512), p, False)
    assert c.speaker.reference and not c.armed and not c.pending
    for _ in range(chat.PAUSE_FRAMES):
        c.frame(np.zeros(512), 0, False)
    assert c.armed and not c.pending


def test_unmatched_voice_cannot_stop_or_get_reply(session):
    c = session
    c.player = SimpleNamespace(stream=None, stop=False)
    c.speaker.value = 0.1
    assert not c.gate(False)
    assert not c.gate(True)
    assert not c.pending and not c.history and not c.player.stop and not c.count


def test_enrolled_question_needs_no_wake_word(session):
    c = session
    c.player = SimpleNamespace(stream=None, stop=False)
    assert c.gate(False)
    assert not c.player and c.count == 1
    assert c.gate(True)
    assert c.pending.result()[0] == "Fine" and c.count == 1


def test_ack_and_stop(session):
    c = session
    c.player = SimpleNamespace(stream=None, stop=False)
    c.words = "Okay."
    assert not c.gate(True) and c.player
    c.words = "Stop!"
    assert c.gate(True) and not c.player and not c.pending


def test_phone_duplex(session, tmp_path):
    from collections import deque
    from concurrent.futures import Future

    import soundfile as sf

    c = session
    c.silent = False
    c.outbox = deque()
    path = tmp_path / "speech.aiff"
    sf.write(path, np.ones(16000) * 0.25, 16000)
    for reply in (1, 2):
        c.pending = Future()
        c.pending.set_result(("Hello", path.read_bytes()))
        c.check_reply()
        packet = c.outbox.popleft()
        assert int.from_bytes(packet[:4], "little") == reply
        assert np.allclose(np.frombuffer(packet[4:], "<f4"), 0.25)
        assert c.player.stream is None
        if reply == 1:
            c.speaker.value = 0.1
            assert not c.gate(False) and not c.outbox
            c.speaker.value = 0.8
            assert c.gate(False) and c.outbox.popleft() == "stop:1"
        else:
            c.ended = 1
            c.check_reply()
            assert c.player
            c.ended = 2
            c.check_reply()
            assert not c.player and not c.outbox
