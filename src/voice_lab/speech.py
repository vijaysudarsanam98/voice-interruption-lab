"""Local English speech for live replies. Keep the model warm between turns."""

import io
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock

import soundfile as sf

MODEL = Path("models/kokoro-int8-multi-lang-v1_0")
VOICE = 16  # am_michael in the v1.0 voice table
_lock = Lock()


@lru_cache(maxsize=1)
def speaker():
    import sherpa_onnx as onnx

    engine = onnx.OfflineTtsKokoroModelConfig(
        model=str(MODEL / "model.int8.onnx"),
        tokens=str(MODEL / "tokens.txt"),
        voices=str(MODEL / "voices.bin"),
        lexicon=str(MODEL / "lexicon-us-en.txt"),
    )
    config = onnx.OfflineTtsConfig(
        model=onnx.OfflineTtsModelConfig(kokoro=engine, num_threads=3)
    )
    if not config.validate():
        raise ValueError("Incomplete Kokoro model")
    return onnx.OfflineTts(config)


def synthesize(text):
    if (MODEL / "model.int8.onnx").is_file():
        try:
            with _lock:
                clip = speaker().generate(text, sid=VOICE, speed=1.0)
            if len(clip.samples):
                out = io.BytesIO()
                sf.write(
                    out, clip.samples, clip.sample_rate, format="AIFF", subtype="PCM_16"
                )
                return out.getvalue()
        except (ValueError, RuntimeError, OSError) as error:
            print(f"Kokoro unavailable ({type(error).__name__}), using macOS speech")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "reply.aiff"
        subprocess.run(
            ["say", "-v", "Daniel", "-o", str(path)],
            input=text.replace("[[", ""),
            text=True,
            check=True,
            timeout=15,
        )
        return path.read_bytes()
