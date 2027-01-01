import json
import math
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import psutil

from .audio import Capture, PhoneInput, decode
from .interruption import Policy
from .playback import Playback, prepare
from .vad import FRAME, RATE, Silero

LOG = Path("runs/events.jsonl")


def log(event):
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(event, allow_nan=False) + "\n")


def replay(audio, start, active):
    for i in range(0, len(audio), FRAME):
        if not active():
            return
        block = audio[i : i + FRAME]
        stamp = start + i / RATE
        time.sleep(max(0, stamp + len(block) / RATE - time.monotonic()))
        if len(block) < FRAME:
            block = np.pad(block, (0, FRAME - len(block)))
        yield block, stamp, False


def run(
    *,
    clip=None,
    source=None,
    output=None,
    response=None,
    silent=False,
    lead_ms=0,
    threshold=0.5,
    minimum=96,
    scenario="S01",
    expected="unknown",
    onset=None,
    mode="headphones",
    publish=lambda event: None,
    caption=None,
    cancelled=lambda: False,
):
    if (clip is None) == (source is None):
        raise ValueError("Choose one recording or one explicit input")
    if expected not in ("yes", "no", "unknown") or (
        onset is not None and not 0 <= onset <= 120000
    ):
        raise ValueError("Invalid label or onset")
    policy = Policy(threshold, minimum)
    audio = decode(clip) if clip else None
    if lead_ms:
        audio = np.pad(audio, (lead_ms * RATE // 1000, 0))
    vad = Silero()
    vad.score(np.zeros(FRAME, np.float32))
    vad.reset()
    proc = psutil.Process()
    times = []
    hit = None
    ident = uuid4().hex[:12]
    with ExitStack() as stack:
        player = Playback(response or prepare(), output, silent)
        if player.stream:
            stack.callback(player.stream.close)
        mic = source
        if source is not None and not isinstance(source, PhoneInput):
            mic = Capture(source)
            stack.callback(mic.stream.close)
            mic.stream.start()
        proc.cpu_percent()
        if player.stream:
            player.stream.start()
            deadline = time.monotonic() + 3
            while player.start is None:
                if time.monotonic() > deadline:
                    raise RuntimeError("No playback callback")
                time.sleep(0.001)
        else:
            player.start = time.monotonic()
        start = player.start

        def active():
            return (
                not cancelled()
                and time.monotonic() - start < player.duration
                and player.finished is None
            )

        frames = mic.chunks(active) if mic else replay(audio, start, active)
        next_update = start
        observed = 0
        for chunk, stamp, gap in frames:
            if mic and stamp < start:
                continue
            if gap:
                vad.reset()
                policy.count = 0
            before = time.monotonic_ns()
            p = vad.score(chunk)
            times.append((time.monotonic_ns() - before) / 1e6)
            observed = (stamp - start) * 1000 + 32
            decision = policy.update(p)
            now = time.monotonic()
            if decision and not hit and active():
                player.stop = True
                hit = dict(
                    event="interrupt",
                    id=ident,
                    reason="sustained_speech",
                    probability=p,
                    sustained_ms=policy.count * 32,
                    threshold=threshold,
                    minimum_ms=minimum,
                    monotonic_s=now,
                    decision_ms=(now - start) * 1000,
                    frame_end_ms=observed,
                    position_ms=1000 * player.position / player.rate
                    if player.stream
                    else None,
                )
                log(hit)
            if caption:
                caption(chunk, gap)
            if now >= next_update:
                publish(
                    dict(
                        status="Interrupted" if hit else "Listening",
                        probability=p,
                        db=round(
                            20
                            * math.log10(
                                max(
                                    1e-6,
                                    float(np.linalg.norm(chunk)) / math.sqrt(FRAME),
                                )
                            ),
                            1,
                        ),
                        elapsed=round(now - start, 2),
                        drops=mic.drops if mic else 0,
                    )
                )
                next_update = now + 0.08
        if hit and player.stream:
            deadline = time.monotonic() + 0.25
            while player.stopped is None and time.monotonic() < deadline:
                time.sleep(0.002)
        if player.stream and not hit and not cancelled():
            player.stream.stop()
        cpu = proc.cpu_percent()
    result = dict(
        event="trial",
        id=ident,
        utc=datetime.now(timezone.utc).isoformat(),
        start_monotonic_s=start,
        scenario=scenario,
        expected=expected,
        onset_ms=onset,
        mode="silent" if silent else mode,
        source="phone"
        if isinstance(source, PhoneInput)
        else str(source)
        if mic
        else "file",
        output=output,
        threshold=threshold,
        minimum_ms=minimum,
        interrupted=bool(hit),
        decision_ms=hit["decision_ms"] if hit else None,
        stop_callback_ms=(player.stopped - hit["monotonic_s"]) * 1000
        if player.stopped and hit
        else None,
        latency_ms=(
            hit["decision_ms"] - onset
            if hit
            and expected == "yes"
            and onset is not None
            and hit["decision_ms"] >= onset
            else None
        ),
        observed_ms=min(observed, len(audio) / 16) if not mic else observed,
        frames=len(times),
        vad_ms=float(np.mean(times)) if times else None,
        drops=mic.drops if mic else 0,
        overflows=mic.overflows if mic else 0,
        underflows=player.underflows,
        cpu_pct=cpu,
        rss_mib=proc.memory_info().rss / 2**20,
        cancelled=cancelled(),
    )
    log(result)
    return result
