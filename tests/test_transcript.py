import numpy as np

from voice_lab.transcript import Captions


class Stream:
    def __init__(self):
        self.available = False
        self.words = ""

    def accept_waveform(self, rate, samples):
        assert rate == 16000
        self.available = True

    def input_finished(self):
        self.done = True


class Model:
    def create_stream(self):
        self.stream = Stream()
        return self.stream

    def is_ready(self, stream):
        return stream.available

    def decode_stream(self, stream):
        stream.words = "stop"
        stream.available = False

    def get_result(self, stream):
        return stream.words


def test_transcript_flush_and_reset():
    model = Model()
    with Captions(model) as captions:
        captions.feed(np.zeros(512, np.float32), True)
    assert captions.text == "stop"
    assert model.stream.done and "gap" in captions.notice
    assert Captions(model).text == ""
    assert not captions.thread.is_alive()


def test_optional_model():
    with Captions(None) as captions:
        captions.feed(np.zeros(512), False)
    assert captions.text == ""
    assert "unavailable" in captions.notice


def test_phrase_captions_finalize_short_command():
    from types import SimpleNamespace

    from voice_lab.transcript import PhraseCaptions

    class Offline:
        def create_stream(self):
            return Stream()

        def decode_stream(self, stream):
            stream.result = SimpleNamespace(text="  Wait!  ")

    with PhraseCaptions(Offline()) as captions:
        for _ in range(8):
            captions.feed(np.zeros(512, np.float32), False)
    assert captions.text == "Wait!"
    assert not captions.thread.is_alive()


def test_finished_phrase_rechecks_live_draft_and_keeps_short_commands():
    from threading import Event
    from types import SimpleNamespace

    from voice_lab.transcript import Moonshine, PhraseCaptions

    decoded = Event()

    class Offline:
        def __init__(self, text):
            self.text = text

        def create_stream(self):
            return Stream()

        def decode_stream(self, stream):
            stream.result = SimpleNamespace(text=self.text)
            decoded.set()

    models = Moonshine(Offline("wait"), Offline("wait for the second pump"), "test")
    with PhraseCaptions(models) as captions:
        for _ in range(60):
            captions.feed(np.zeros(512, np.float32), False)
        assert decoded.wait(1)
    assert captions.text == "wait for the second pump"
    with PhraseCaptions(models) as captions:
        for _ in range(40):
            captions.feed(np.zeros(512, np.float32), False)
    assert captions.text == "wait"


def test_slow_draft_does_not_discard_words():
    from types import SimpleNamespace

    from voice_lab.transcript import PhraseCaptions

    class Offline:
        def create_stream(self):
            return SimpleNamespace(
                accept_waveform=lambda rate, samples: setattr(
                    self, "length", len(samples)
                )
            )

        def decode_stream(self, stream):
            stream.result = SimpleNamespace(text=str(self.length))

    captions = PhraseCaptions(Offline())
    for _ in range(100):
        captions.feed(np.zeros(512, np.float32), False)
    with captions:
        pass
    assert captions.text == str(100 * 512)
    assert not captions.notice
