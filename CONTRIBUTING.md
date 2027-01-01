# Contributing to Voice Interruption Lab

A useful first pull request can start with a failing test. You can work on the Python pipeline without an iPhone, a live microphone, Ollama or downloaded speech models.

## Run the tests

On macOS, install [uv](https://docs.astral.sh/uv/), fork the repository and clone your fork. From the project root, run

```sh
uv sync --locked
uv run pytest -q
uv run ruff check src tests
```

The phone tests use a local HTTPS server. For a quick test of interruption timing, run `uv run pytest tests/test_baseline.py -k consecutive`.

## Pick a small change

- **Audio gaps** — Extend `tests/test_phone.py` with missing packets at different input sample rates. Check that a frame never combines audio from before and after a gap.
- **Speaker matching** — In `tests/test_conversation.py`, test the same interruption just above and below the voice match threshold.
- **Transcription** — In `tests/test_transcript.py`, simulate a recognizer failure and check what the user sees.

Check [open pull requests](https://github.com/vijaysudarsanam98/voice-interruption-lab/pulls) for overlapping work. For a new model or a change to the phone protocol, describe the proposal in an issue first.

## Submit a pull request

Create a branch on your fork. Describe the problem, what changed, and how you tested it. Include a regression test for a bug fix when possible. For performance claims, include the hardware, audio conditions, number of trials and baseline. Report missed interruptions alongside false stops.

Use generated samples or synthetic arrays for tests. Keep recordings, transcripts, session URLs, QR codes, credentials, signing settings, model weights and run logs out of commits and public issues. Review `git diff --cached` before committing.
