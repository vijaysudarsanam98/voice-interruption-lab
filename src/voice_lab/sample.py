"""A clearly labelled, silent two-voice test for the Mac monitor."""

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .audio import decode
from .experiment import replay


class Sample:
    drops = 0

    def chunks(self, active):
        with tempfile.TemporaryDirectory() as temp:
            segments = []
            for i, (voice, text) in enumerate(
                [
                    (
                        "Samantha",
                        "I am setting up my voice today. I like to ask questions about the world and learn how things work.",
                    ),
                    ("Daniel", "What is the capital city of France?"),
                    ("Samantha", "Wait, can you pass me my notebook?"),
                    ("Samantha", "What is the capital city of France?"),
                ]
            ):
                if not active():
                    return
                path = Path(temp) / f"{i}.aiff"
                subprocess.run(
                    ["say", "-v", voice, "-o", str(path), text], check=True, timeout=10
                )
                segments.append(np.pad(decode(path), (3200, 24000)))
            segments.append(np.zeros(16000 * 6, np.float32))
            yield from replay(np.concatenate(segments), time.monotonic(), active)
