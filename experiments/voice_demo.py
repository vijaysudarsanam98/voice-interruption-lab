"""Run a reproducible, speaker-aware interruption demonstration on macOS."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_lab.audio import decode
from voice_lab.conversation import Conversation
from voice_lab.transcript import compact_recognizer
from voice_lab.vad import FRAME, RATE

OUT = Path("runs/demo")
MATCH = 0.50
MALE_REPLIES = [
    "Inside, there’s a coil of wire. Run electricity through it, and it becomes a magnet. Now, the clever bit is getting that push at just the right moment, over and over, so the shaft keeps spinning.",
    "Sure. Think of a kid on a swing. You give them a little push each time they come back. A motor does that with magnets.",
]
REDIRECT = "Please explain that more simply."
INPUTS = [
    (
        "Samantha",
        "I am setting up my voice today. I like to ask questions about the world and learn how things work.",
    ),
    ("Samantha", "Explain how an electric motor works."),
    ("Daniel", REDIRECT),
    ("Samantha", "Wait, can you pass me my notebook?"),
    ("Samantha", REDIRECT),
]
REPLIES = [
    "An electric motor turns electrical energy into motion. Inside the motor, electric current flows through coils of wire. The coils create a magnetic field. That field interacts with a second magnetic field, producing a turning force on the rotor. The rotor spins a shaft that can drive a fan, a pump, or even a conveyor belt.",
    "Think of magnets pushing and pulling a wheel. Electricity keeps changing the push so the wheel keeps turning.",
]


def machinery(seconds, seed=27):
    """A repeatable mix of motor harmonics, filtered air and rhythmic impacts."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    phase = 2 * np.pi * 59 * t + 0.8 * np.sin(2 * np.pi * 0.6 * t)
    shaft = sum(np.sin(h * phase) / h**0.6 for h in (1, 2, 3, 5, 9, 13))
    air = np.convolve(rng.normal(size=len(t)), np.ones(7) / 3, "same")
    press = np.exp(-26 * (t % 0.83)) * np.sin(2 * np.pi * 341 * t)
    noise = (shaft + 0.8 * air) * (1 + 0.12 * np.sin(t * 10)) + 2.8 * press
    return (noise * (0.012 / np.std(noise))).astype("float32")


def synth(folder, voice, text, key):
    path = folder / f"{key}.aiff"
    subprocess.run(
        ["say", "-v", voice, "-r", "162", "-o", str(path), text], check=True, timeout=20
    )
    return path


class Replay:
    drops = 0

    def __init__(self, clips, offsets=(2.4, 8.0, 13.6)):
        self.offsets = offsets
        self.clips = clips
        self.noise = machinery(80)
        self.mic = np.zeros_like(self.noise)
        self.output = np.zeros_like(self.mic)
        self.events = []
        self.states = []
        self.offset = 0
        self.player = None

    def publish(self, state):
        self.states.append(
            dict(
                t=self.offset / RATE,
                **{
                    k: state[k]
                    for k in (
                        "status",
                        "transcript",
                        "similarity",
                        "intent",
                        "interruptions",
                        "caption_notice",
                        "partial",
                        "enrollment",
                        "probability",
                    )
                },
            )
        )

    def event(self, kind, **values):
        entry = dict(t=self.offset / RATE, kind=kind, **values)
        self.events.append(entry)
        print(json.dumps(entry), flush=True)

    def chunks(self, active):
        # Schedule the three probes relative to actual playback, never to a
        # predicted decision. All microphone samples go through Conversation.run.
        schedule = [(0.4, 0)]
        question = False
        replies = 0
        deadline = 18.0
        start = time.monotonic()
        while active() and self.offset / RATE < deadline:
            t = self.offset / RATE
            if self.chat.armed and not question:
                question = True
                schedule.append((t + 0.8, 1))
                deadline = t + 13
                self.event("enrolled")
                # Fade in the machinery after the clean enrollment.
                self.mic[self.offset :] += self.noise[self.offset :]
                self.mic[self.offset : self.offset + RATE] *= np.linspace(0, 1, RATE)
            if schedule and t >= schedule[0][0]:
                _, i = schedule.pop(0)
                clip = self.clips[i]
                self.event(
                    "cue",
                    index=i,
                    voice=INPUTS[i][0],
                    text=INPUTS[i][1],
                    duration=len(clip) / RATE,
                )
                self.mic[self.offset : self.offset + len(clip)] += clip
            time.sleep(max(0, start + t - time.monotonic()))
            yield self.mic[self.offset : self.offset + FRAME], start + t, False
            if self.chat.player is not self.player:
                if self.player:
                    self.event("end", reply=replies, stops=self.chat.count)
                    if replies >= 2:
                        deadline = t + 0.8
                self.player = self.chat.player
                if self.player:
                    replies += 1
                    self.cursor = 0
                    self.event("play", reply=replies, text=self.chat.reply)
                    if replies == 1:
                        schedule.extend(
                            (t + delay, i) for i, delay in enumerate(self.offsets, 2)
                        )
                        deadline = t + 30
                    else:
                        deadline = t + self.player.duration + 2
            if self.player:
                part = self.player.audio[self.cursor : self.cursor + FRAME]
                self.output[self.offset : self.offset + len(part)] = part
                self.cursor += len(part)
            self.offset += FRAME
        self.event("complete", stops=self.chat.count)


def capture(male=False, miles=False):
    model = compact_recognizer()
    if model is None:
        raise RuntimeError("Install the Moonshine English models from the README.")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        clips = [
            decode(synth(folder, voice, text, i))
            for i, (voice, text) in enumerate(INPUTS)
        ]
        for clip in clips:
            clip *= min(
                0.095 / max(1e-6, np.std(clip)), 0.88 / max(1e-6, np.max(abs(clip)))
            )
        if male or miles:
            # The guest performance includes two separate answers.
            voice = decode(OUT / "voice" / "assistant.wav")
            responses = []
            spans = (
                [(0, 11.9), (13.0, 21.65)] if miles else [(8.12, 19.15), (20.2, 28.1)]
            )
            for i, (begin, end) in enumerate(spans):
                part = voice[int(begin * RATE) : int(end * RATE)]
                path = folder / f"reply-{i}.aiff"
                sf.write(path, np.tanh(part * 6.0), RATE)
                responses.append((MALE_REPLIES[i], path.read_bytes()))
            replay = Replay(clips, (0.65, 4.25, 8.2))
        else:
            responses = [
                (text, synth(folder, "Karen", text, f"reply-{i}").read_bytes())
                for i, text in enumerate(REPLIES)
            ]
            replay = Replay(clips)

        def scripted_reply(history):
            return responses[0 if len(history) == 1 else 1]

        replay.chat = Conversation(
            model,
            None,
            True,
            dict(threshold=0.5, minimum=96, match=MATCH),
            replay.publish,
            generate_reply=scripted_reply,
            log_event=lambda event: replay.event(
                "interrupt", reason=event["reason"], similarity=event["similarity"]
            ),
        )
        replay.chat.run(replay, lambda: False)
        sf.write(
            OUT / "channels.wav",
            np.column_stack((replay.mic, replay.output))[: replay.offset],
            RATE,
            subtype="FLOAT",
        )
        data = dict(
            model=model.name,
            threshold=MATCH,
            events=replay.events,
            states=replay.states,
        )
        (OUT / "session.json").write_text(json.dumps(data, indent=2))
        last_notice = None
        for s in replay.states:
            if s["caption_notice"] != last_notice:
                print(
                    s["t"], s["caption_notice"], s["similarity"], s["transcript"][:75]
                )
                last_notice = s["caption_notice"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render-only", action="store_true")
    mode.add_argument("--capture-only", action="store_true")
    voice = parser.add_mutually_exclusive_group()
    voice.add_argument(
        "--miles", action="store_true", help="Use the alternate male demo voice"
    )
    voice.add_argument(
        "--male", action="store_true", help="Use local guest voice recording"
    )
    args = parser.parse_args()
    if args.male:
        OUT = Path("runs/demo-male")
    elif args.miles:
        OUT = Path("runs/demo-miles")
    if not args.render_only:
        capture(args.male, args.miles)
    if not args.capture_only:
        from render_demo import render

        render(OUT)
