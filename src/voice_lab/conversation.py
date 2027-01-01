"""Wake-word-free phone conversation, separate from scored playback trials."""

import json
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np

from .experiment import log
from .intent import Intent, classify, decide
from .interruption import Policy
from .playback import Playback
from .speaker import Speaker
from .speech import synthesize
from .transcript import MAX_PHRASE_FRAMES, Captions, PhraseCaptions
from .vad import Silero

MODEL = "qwen2.5:1.5b"


def answer(history):
    system = {
        "role": "system",
        "content": (
            "You are a conversational voice assistant. Answer naturally in English in one or two short spoken sentences. "
            "Use plain words without markdown. Ask for clarification when the speech transcript is unclear."
        ),
    }
    body = json.dumps(
        {
            "model": MODEL,
            "stream": False,
            "keep_alive": "30m",
            "messages": [system, *history[-7:]],
            "options": {"num_predict": 72, "temperature": 0.3, "num_ctx": 2048},
        }
    ).encode()
    request = Request(
        "http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=25) as response:
        return json.load(response)["message"]["content"].strip()


ENROLL_FRAMES = 125
PAUSE_FRAMES = 18


def generate(history):
    text = answer(history)
    if not text:
        raise ValueError("No reply from the local model")
    return text, synthesize(text)


class Conversation:
    def __init__(
        self,
        model,
        output,
        silent,
        settings,
        publish,
        *,
        generate_reply=None,
        log_event=log,
    ):
        if model is None:
            raise RuntimeError("Install the English transcript model first")
        self.model = model
        self.caption_type = Captions if hasattr(model, "is_ready") else PhraseCaptions
        self.recent = deque(maxlen=4)
        self.output = output
        self.silent = silent
        self.publish = publish
        self.policy = Policy(settings["threshold"], settings["minimum"])
        self.speaker = Speaker(settings.get("match", 0.5))
        self.vad = Silero()
        self.id = uuid4().hex[:12]
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.generate_reply = generate_reply or generate
        self.log_event = log_event
        self.history = []
        self.checking = None
        self.intent = None
        self.pending = self.player = self.caption = None
        self.enrollment = []
        self.before = deque(maxlen=10)
        self.phrase = []
        self.words = self.reply = self.notice = ""
        self.similarity = None
        self.count = 0
        self.armed = False
        self.quiet = 0
        self.start = time.monotonic()
        self.next_update = 0
        self.outbox = None
        self.reply_id = self.ended = 0

    def cancel_reply(self):
        if self.pending:
            self.pending.cancel()
            self.pending = None
        if self.player:
            if self.outbox is not None and self.ended != self.reply_id:
                self.outbox.append(f"stop:{self.reply_id}")
            self.player.stop = True
            if self.player.stream:
                self.player.stream.abort()
                self.player.stream.close()
            self.player = None

    def check_reply(self):
        if self.player and (
            self.player.finished
            or (self.silent and time.monotonic() >= self.end)
            or (
                self.outbox is not None
                and (self.ended == self.reply_id or time.monotonic() >= self.end + 3)
            )
        ):
            self.cancel_reply()
        if self.pending and self.pending.done():
            future, self.pending = self.pending, None
            text, audio = future.result()
            self.reply = text
            self.history.append({"role": "assistant", "content": text})
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "reply.aiff"
                path.write_bytes(audio)
                self.player = Playback(
                    path, self.output, self.silent or self.outbox is not None
                )
            if self.outbox is not None:
                # Reply ID followed by mono float32 PCM at 16 kHz, little endian.
                self.reply_id += 1
                self.outbox.append(
                    self.reply_id.to_bytes(4, "little")
                    + self.player.audio.astype("<f4").tobytes()
                )
            self.end = time.monotonic() + self.player.duration
            if self.player.stream:
                self.player.stream.start()

    def gate(self, final):
        self.intent = None
        audio = np.concatenate(self.phrase[: len(self.phrase) - self.quiet])
        if len(audio) < 6400:
            self.notice = "Too short to verify"
            return False
        self.similarity = self.speaker.score(audio)
        if self.similarity < self.speaker.minimum:
            self.notice = "Voice mismatch · ignored"
            return False
        decision = decide(self.words, final, self.reply)
        if decision == Intent.CHECK:
            self.checking = self.pool.submit(classify, MODEL, self.words, self.reply)
            self.deadline = time.monotonic() + 4
        return self.apply_intent(decision, final)

    def discard_check(self):
        if self.checking:
            if self.recent and self.recent[0]["decision"] == Intent.CHECK.value:
                self.recent[0] = {
                    **self.recent[0],
                    "decision": "Intent check superseded",
                }
            self.checking.cancel()
            self.checking = None

    def check_intent(self):
        if not self.checking:
            return
        if time.monotonic() >= self.deadline:
            self.discard_check()
            decision = Intent.UNSURE
        elif self.checking.done():
            decision = self.checking.result()
            self.checking = None
        else:
            return
        self.apply_intent(decision, True)
        if self.recent:
            self.recent[0] = {"text": self.words, "decision": self.notice}

    def apply_intent(self, decision, final):
        self.intent = decision
        self.notice = decision.value
        if decision not in {Intent.REQUEST, Intent.STOP}:
            return False
        if self.player:
            now = time.monotonic()
            self.cancel_reply()
            self.count += 1
            self.log_event(
                dict(
                    event="conversation_interrupt",
                    id=self.id,
                    monotonic_s=now,
                    reason=decision.name.lower(),
                    similarity=self.similarity,
                    threshold=self.speaker.minimum,
                    decision_ms=(now - self.start) * 1000,
                )
            )
        if final:
            self.cancel_reply()
            if decision == Intent.STOP:
                return True
            self.history = self.history[-6:] + [{"role": "user", "content": self.words}]
            self.reply = ""
            self.pending = self.pool.submit(self.generate_reply, self.history.copy())
        return True

    def finish_caption(self):
        if self.caption:
            self.caption.__exit__(None, None, None)
            self.words = self.caption.text
            if self.caption.notice:
                self.notice = self.caption.notice
            self.caption = None

    def frame(self, chunk, probability, gap):
        if gap:
            self.discard_check()
            self.intent = None
            self.before.clear()
            self.policy.count = 0
            self.finish_caption()
            self.phrase = []
            self.quiet = 0
            self.notice = "Audio gap · repeat your question"
        speech = probability >= self.policy.threshold
        self.quiet = 0 if speech else self.quiet + 1
        if self.speaker.reference is None:
            if speech and self.caption is None:
                self.caption = self.caption_type(self.model).__enter__()
            if self.caption:
                self.caption.feed(chunk, False)
                self.words = self.caption.text
            if speech:
                self.enrollment.append(chunk.copy())
            if len(self.enrollment) >= ENROLL_FRAMES:
                self.speaker.enroll(np.concatenate(self.enrollment))
                self.enrollment.clear()
                self.notice = "Voice enrolled · pause before your question"
            return
        if not self.armed:
            if self.caption:
                self.caption.feed(chunk, False)
                self.words = self.caption.text
            if self.quiet >= PAUSE_FRAMES:
                self.finish_caption()
                self.armed = True
                self.notice = "Ready · ask a question"
            return
        if not self.caption:
            self.before.append(chunk.copy())
            if not self.policy.update(probability):
                return
            # A late classification must never act on a newer phrase.
            self.discard_check()
            self.intent = None
            self.caption = self.caption_type(self.model).__enter__()
            self.phrase = list(self.before)
            self.before.clear()
            self.similarity = None
            self.notice = "Checking voice"
            for block in self.phrase:
                self.caption.feed(block, False)
        else:
            self.phrase.append(chunk.copy())
            self.caption.feed(chunk, False)
        self.words = self.caption.text
        if self.quiet >= PAUSE_FRAMES or len(self.phrase) >= MAX_PHRASE_FRAMES:
            self.finish_caption()
            self.gate(True)
            if self.words:
                self.recent.appendleft({"text": self.words, "decision": self.notice})
            self.phrase = []
            self.policy.count = 0
        elif self.player and len(self.phrase) in (34, 55, 85):
            self.gate(False)

    def run(self, source, cancelled):
        try:
            for chunk, _, gap in source.chunks(lambda: not cancelled()):
                if gap:
                    self.vad.reset()
                p = self.vad.score(chunk)
                self.check_reply()
                self.frame(chunk, p, gap)
                self.check_intent()
                now = time.monotonic()
                if now < self.next_update:
                    continue
                self.next_update = now + 0.09
                status = "Listening"
                if not self.armed:
                    status = (
                        "Enrolling"
                        if self.speaker.reference is None
                        else "Pause briefly"
                    )
                elif self.player:
                    status = "Speaking"
                elif self.caption:
                    status = "Hearing speech"
                elif self.checking or self.pending:
                    status = "Thinking"
                self.publish(
                    dict(
                        status=status,
                        chat=True,
                        transcript=self.words,
                        recent=list(self.recent),
                        partial=self.caption is not None,
                        answer=self.reply,
                        caption_notice=self.notice,
                        intent=self.intent.name.lower() if self.intent else None,
                        similarity=self.similarity,
                        interruptions=self.count,
                        enrollment=1
                        if self.speaker.reference is not None
                        else len(self.enrollment) / ENROLL_FRAMES,
                        elapsed=round(now - self.start, 1),
                        probability=p,
                        drops=source.drops,
                        db=round(
                            20
                            * np.log10(
                                max(
                                    float(np.linalg.norm(chunk)) / np.sqrt(len(chunk)),
                                    1e-6,
                                )
                            ),
                            1,
                        ),
                    )
                )
        finally:
            self.discard_check()
            self.cancel_reply()
            self.finish_caption()
            self.pool.shutdown(wait=False, cancel_futures=True)
