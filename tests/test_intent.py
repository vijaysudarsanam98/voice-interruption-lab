import io
import json

import pytest

from voice_lab import intent
from voice_lab.intent import Intent, decide


@pytest.mark.parametrize(
    "text",
    [
        "Wait, can you pass me my notebook?",
        "Can you bring me a glass of water?",
        "Please close the door.",
        "Hey, could you hand me that wrench?",
        "Hold on, can you come here?",
    ],
)
def test_side_speech_never_cuts_off_playback(text):
    parts = text.split()
    for i in range(1, len(parts) + 1):
        assert decide(" ".join(parts[:i]), False) == Intent.WAIT
    assert decide(text, True) == Intent.SIDE


@pytest.mark.parametrize(
    "text",
    [
        "Wait, explain that again",
        "Can you repeat the last part?",
        "Tell me about the ocean instead.",
        "Assistant, can you pass me my notebook?",
    ],
)
def test_clear_barge_in(text):
    assert decide(text, False) == decide(text, True) == Intent.REQUEST


def test_context_and_pause():
    assert decide("Wait", False) == Intent.WAIT
    assert decide("Wait", True) == Intent.STOP
    assert decide("Okay", True) == Intent.ACK
    assert decide("Sure", True, "Here is the summary.") == Intent.ACK
    assert decide("Sure", True, "Should I explain more?") == Intent.REQUEST
    assert decide("John, are we meeting later?", True) == Intent.CHECK
    assert decide("Assistant", True) == Intent.EMPTY


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("YES", Intent.REQUEST),
        ("No.", Intent.SIDE),
        ("maybe", Intent.UNSURE),
    ],
)
def test_local_classifier(monkeypatch, label, expected):
    def mock(req, timeout):
        assert req.full_url.startswith("http://127.0.0.1:")
        content = json.loads(req.data)["messages"][-1]["content"]
        assert "lighthouse" in content and "Why there?" in content
        return io.BytesIO(json.dumps({"message": {"content": label}}).encode())

    monkeypatch.setattr(intent, "urlopen", mock)
    assert intent.classify("model", "Why there?", "A lighthouse.") == expected


def test_unavailable_classifier(monkeypatch):
    def offline(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(intent, "urlopen", offline)
    assert intent.classify("model", "Why there?", "") == Intent.UNSURE
