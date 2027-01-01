"""Render a captured session. No mock scores, model calls or microphone access."""

import json
import subprocess
from bisect import bisect_right
from functools import lru_cache

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

SIZE = (1080, 1350)
FPS = 25
INTRO, OUTRO = 2.4, 5
INK = "#112735"
PAPER = "#F5F3EA"
GRAY = "#536571"
TEAL = "#006B61"
MINT = "#62F0CB"
ORANGE = "#FF9759"
RUST = "#AE401A"
GRID = "#2D414E"
WHITE = "#FFFFFF"
FONT = "/System/Library/Fonts/"


@lru_cache(None)
def font(size, style):
    if style == "mono":
        return ImageFont.truetype(FONT + "Menlo.ttc", size, index=1)
    return ImageFont.truetype(FONT + "Avenir Next.ttc", size, index=style)


class Canvas:
    def __init__(self, bg=PAPER):
        self.im = Image.new("RGB", SIZE, bg)
        self.d = ImageDraw.Draw(self.im)

    def label(self, x, y, text, size, color=INK, style=2, align="l", limit=None):
        f = font(size, style)
        while limit and f.getlength(text) > limit and size > 18:
            size -= 1
            f = font(size, style)
        self.d.text((x, y), text, fill=color, font=f, anchor=align + "m")

    def lines(self, x, y, text, size, width, leading, color=INK, style=0):
        line = ""
        for word in text.split():
            attempt = (line + " " + word).strip()
            if line and font(size, style).getlength(attempt) > width:
                self.label(x, y, line, size, color, style)
                y += leading
                line = word
            else:
                line = attempt
        self.label(x, y, line, size, color, style)

    def head(self, dark=False):
        for i, h in enumerate([12, 26, 46, 30, 17]):
            self.d.rounded_rectangle(
                (65 + 11 * i, 77 - h / 2, 71 + 11 * i, 77 + h / 2),
                3,
                MINT if dark else TEAL,
            )
        self.label(142, 78, "VOICE LAB", 33, PAPER if dark else INK, 8)
        self.label(
            1016, 78, "FULL DUPLEX   /   01", 25, MINT if dark else GRAY, "mono", "r"
        )
        self.d.line((64, 132, 1016, 132), GRID if dark else "#C7CFC9", 2)


def cover(t):
    c = Canvas(INK)
    c.head(True)
    c.label(64, 244, "A TWO-VOICE EXPERIMENT", 29, MINT, "mono")
    c.label(61, 394, "Who gets to", 116, PAPER, 0)
    c.label(61, 528, "interrupt?", 128, PAPER, 8)
    for i in range(95):
        x = 66 + i * 10
        for k, color in enumerate((MINT, ORANGE)):
            a = i * 0.15 - 2 * t + 3.1 * k
            amp = (0.5 + 0.5 * np.sin(a)) ** 2
            h = 6 + 100 * amp * (0.45 + 0.55 * abs(np.sin(i * 1.9 + t * 4)))
            y = 788 + 87 * k
            c.d.rounded_rectangle((x, y - h, x + 6, y + h), 3, color)
    c.label(64, 1105, "Two voices. The same request.", 52, PAPER, 0)
    c.label(64, 1190, "Synthetic speech  /  Simulated machinery", 36, "#ADC1CD", 5)
    c.label(64, 1260, "Real decisions from a local Mac backend", 36, "#ADC1CD", 5)
    return c.im


def last(items, t):
    i = bisect_right([s["t"] for s in items], t)
    return items[i - 1] if i else None


class Session:
    def __init__(self, folder):
        data = json.loads((folder / "session.json").read_text())
        self.states = data["states"]
        self.events = data["events"]
        self.cues = [e for e in self.events if e["kind"] == "cue"]
        self.playback = [e for e in self.events if e["kind"] in {"play", "end"}]
        self.threshold = data["threshold"]
        self.x, self.rate = sf.read(folder / "channels.wav", dtype="float32")
        self.duration = len(self.x) / self.rate
        self.noise = next(
            (e["t"] for e in self.events if e["kind"] == "enrolled"), np.inf
        )
        self.step = self.rate // 40
        blocks = self.x[: len(self.x) // self.step * self.step].reshape(
            -1, self.step, 2
        )
        self.levels = np.sqrt(np.mean(blocks**2, axis=1))
        if len(self.cues) != 5:
            raise ValueError(
                "Incomplete capture. Check enrollment, first request and model availability."
            )
        self.summary = []
        for i, cue in enumerate(self.cues[2:], start=2):
            end = self.cues[i + 1]["t"] if i + 1 < len(self.cues) else self.duration
            final = last(self.states, end - 0.001)
            play = last(self.playback, cue["t"])
            stopped = any(
                e["kind"] == "end"
                and cue["t"] <= e["t"] < end
                and e["stops"] > last(self.states, cue["t"])["interruptions"]
                for e in self.playback
            )
            if not play or play["kind"] != "play":
                action = "No playback"
            elif stopped:
                action = "Stopped"
            elif any(
                e["kind"] == "end" and cue["t"] <= e["t"] < end for e in self.playback
            ):
                action = "Ended"
            else:
                action = "Kept talking"
            detected = any(
                s["partial"] and cue["t"] <= s["t"] < end for s in self.states
            )
            score = final["similarity"] if detected and final else None
            self.summary.append((cue["voice"], score, action))

    def waveform(self, c, t, y, channel, color):
        end = min(len(self.levels), int(t * self.rate / self.step))
        row = self.levels[max(0, end - 152) : end, channel]
        c.d.line((92, y, 992, y), GRID, 2)
        for i, a in enumerate(row[::-1]):
            x = 986 - 5.86 * i
            h = min(44, 1.2 + float(a) ** 0.8 * 126)
            c.d.rounded_rectangle(
                (x - 2, y - h, x + 2, y + h), 2, color if a > 0.001 else "#65818E"
            )

    def screen(self, t):
        c = Canvas()
        c.head()
        cue = last(self.cues, t) or self.cues[0]
        state = last(self.states, t)
        play = last(self.playback, t)
        playing = play and play["kind"] == "play"
        i = cue["index"]
        after = play and play["reply"] > 1 and play["t"] >= cue["t"]
        title = [
            "Voice enrollment",
            "Start a conversation",
            "A different voice",
            "A request to a colleague",
            "The same request again",
        ][i]
        section = [
            "SETUP   /   01",
            "SETUP   /   02",
            "TEST   /   01",
            "TEST   /   02",
            "TEST   /   03",
        ][i]
        if after:
            title = "The assistant replies"
            section = "RESPONSE"
        c.label(64, 193, section, 27, TEAL, "mono")
        c.label(
            1016,
            193,
            f"{int(t) // 60:02d}:{int(t) % 60:02d}  /  {int(self.duration) // 60:02d}:{int(self.duration) % 60:02d}",
            26,
            GRAY,
            "mono",
            "r",
        )
        c.label(61, 281, title, 74, INK, 0, limit=955)
        speaker = cue["voice"]
        who = "ENROLLING" if i == 0 else ("BYSTANDER" if i == 2 else "ENROLLED")
        label = f"{speaker.upper()}  /  {who}"
        line = cue["text"]
        if after:
            label = "ASSISTANT  /  SCRIPTED REPLY"
            line = last([e for e in self.playback if e["kind"] == "play"], t)["text"]
            if len(line) > 110:
                opening, _, rest = line.partition("swing.")
                if rest:
                    line = (
                        opening + "swing."
                        if t - play["t"] < 2.65 and playing
                        else rest.strip()
                    )
        if i == 0 and t < self.noise:
            line = (
                "I am setting up my voice today."
                if t < 2.65
                else "I like to ask questions about the world and learn how things work."
            )
        if i == 0 and t >= self.noise:
            label = "SAMANTHA  /  ENROLLED"
            line = "Voice profile ready."
        c.label(65, 374, label, 26, RUST if i == 2 else TEAL, "mono")
        c.lines(
            64,
            446,
            "“" + line + "”" if line != "Voice profile ready." else line,
            42 if after else 47,
            950,
            55,
            INK,
            2,
        )
        c.d.rounded_rectangle((60, 595, 1020, 933), 32, INK)
        for x in range(92, 997, 75):
            c.d.line((x, 659, x, 741), GRID, 1)
            c.d.line((x, 824, x, 906), GRID, 1)
        c.label(94, 641, "MIC INPUT", 26, MINT, "mono")
        c.label(
            986,
            641,
            "+ SIMULATED MACHINERY" if t >= self.noise else "CLEAN ENROLLMENT",
            24,
            PAPER,
            "mono",
            "r",
        )
        c.label(94, 805, "ASSISTANT", 26, ORANGE, "mono")
        c.label(986, 805, "SPEAKING" if playing else "SILENT", 24, PAPER, "mono", "r")
        c.d.line((94, 767, 986, 767), GRID, 2)
        self.waveform(c, t, 707, 0, MINT)
        self.waveform(c, t, 872, 1, ORANGE)
        # Ignore stale score/status from the last turn until the new voice is detected.
        segment = [s for s in self.states if cue["t"] <= s["t"] <= t]
        checked = any(s["partial"] for s in segment)
        score = state["similarity"] if checked else None
        notice = state["caption_notice"] if checked else "Listening"
        color = TEAL
        if i == 0:
            c.label(64, 1000, "ENROLLMENT", 26, GRAY, "mono")
            val = state["enrollment"]
            c.label(1012, 1000, f"{val:.0%}", 34, TEAL, "mono", "r")
            amt = val
            notice = (
                "Ready to listen" if t >= self.noise else "Learning Samantha’s voice"
            )
        else:
            c.label(64, 1000, "VOICE MATCH", 26, GRAY, "mono")
            c.label(338, 1000, f"Threshold {self.threshold:.2f}", 27, GRAY, 5)
            amt = 0 if score is None else float(np.clip(score, 0, 1))
            if score is not None and score < self.threshold:
                color = RUST
            c.label(
                1012,
                999,
                "—" if score is None else f"{score:.2f}",
                44,
                color,
                "mono",
                "r",
            )
        c.d.rounded_rectangle((65, 1043, 1015, 1061), 9, "#D9DEDA")
        if amt > 0.01:
            c.d.rounded_rectangle((65, 1043, 65 + 950 * amt, 1061), 9, color)
        if i:
            x = 65 + 950 * self.threshold
            c.d.line((x, 1031, x, 1073), INK, 4)
        c.label(
            64,
            1132,
            "MODEL DECISION" if not state["partial"] else "LIVE CHECK",
            25,
            GRAY,
            "mono",
        )
        stopped = any(
            e["kind"] == "end" and cue["t"] <= e["t"] <= t and e["stops"] > 0
            for e in self.playback
        )
        if stopped and state["intent"] == "request":
            notice = (
                "Interrupted · new reply" if after else "Interrupted · request accepted"
            )
        elif state["partial"] and i:
            notice = (
                "Checking the speaker" if score is None else "Checking voice and intent"
            )
        elif notice == "Assistant request":
            notice = "Request accepted"
        c.label(62, 1201, notice, 46, color, 0, limit=730)
        c.label(1014, 1132, "STOPS", 25, GRAY, "mono", "r")
        c.label(1013, 1200, str(state["interruptions"]), 50, INK, "mono", "r")
        c.label(
            64, 1294, "SYNTHETIC VOICES    /    LOCAL MODEL REPLAY", 23, GRAY, "mono"
        )
        c.d.rectangle((0, 1336, 1080 * t / self.duration, 1350), TEAL)
        return c.im

    def results(self):
        c = Canvas(INK)
        c.head(True)
        c.label(64, 225, "RESULTS   /   ONE SIMULATED RUN", 28, MINT, "mono")
        count = self.states[-1]["interruptions"]
        c.label(
            60,
            348,
            f"{count} interruption" + ("" if count == 1 else "s"),
            95,
            PAPER,
            0,
            limit=960,
        )
        c.label(64, 463, "Speaker and cue", 30, "#A1BAC6", 2)
        c.label(640, 463, "Match", 30, "#A1BAC6", 2, "r")
        c.label(1016, 463, "Assistant", 30, "#A1BAC6", 2, "r")
        for i, (who, score, action) in enumerate(self.summary):
            y = 562 + 150 * i
            c.d.line((64, y - 61, 1016, y - 61), GRID, 2)
            c.label(64, y - 8, who, 42, PAPER, 0)
            c.label(
                64,
                y + 43,
                ["Simplify", "Pass the notebook", "Simplify"][i],
                29,
                "#A1BAC6",
                5,
            )
            c.label(
                640,
                y + 6,
                "—" if score is None else f"{score:.2f}",
                37,
                PAPER,
                "mono",
                "r",
            )
            c.label(
                1016, y + 6, action, 40, ORANGE if action == "Stopped" else MINT, 0, "r"
            )
        c.d.line((64, 962, 1016, 962), GRID, 2)
        c.label(
            64,
            1031,
            f"Final speaker scores   /   Match threshold {self.threshold:.2f}",
            32,
            PAPER,
            5,
        )
        c.label(
            64,
            1100,
            "Scripted speech  •  Simulated noise  •  Real decisions",
            31,
            PAPER,
            5,
        )
        c.label(
            64,
            1242,
            "github.com/vijaysudarsanam98/voice-interruption-lab",
            29,
            MINT,
            "mono",
            limit=950,
        )
        return c.im


def render(folder):
    run = Session(folder)
    mic, assistant = run.x.T
    # Balance the monitor mix only. The model always receives the original mic.
    # Give the two simultaneous voices a little spatial separation.
    track = np.column_stack((mic + assistant * 0.36, 0.78 * mic + assistant * 0.57))
    track /= max(1.0, float(np.max(abs(track))) * 1.05)
    tail = int(0.25 * run.rate)
    track[-tail:] *= np.linspace(1, 0, tail)[:, None]
    sf.write(
        folder / "mix.wav",
        np.pad(track, ((int(INTRO * run.rate), OUTRO * run.rate), (0, 0))),
        run.rate,
    )
    result = run.results()
    result.save(folder / "results.png")
    cover(1).save(folder / "cover.png")
    print(run.summary, flush=True)
    total = round((INTRO + run.duration + OUTRO) * FPS)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1080x1350",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(folder / "mix.wav"),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        str(folder / "voice-lab.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(total):
            t = i / FPS - INTRO
            frame = (
                cover(t + INTRO)
                if t < 0
                else run.screen(t)
                if t < run.duration
                else result
            )
            proc.stdin.write(frame.tobytes())
    if proc.returncode:
        raise RuntimeError("ffmpeg render failed")
    # Captioned visuals without system voice audio for sharing.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(folder / "voice-lab.mp4"),
            "-an",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            str(folder / "voice-lab-silent.mp4"),
        ],
        check=True,
    )
