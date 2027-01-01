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
