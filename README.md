# Speaker-Aware Interruption Detection for Real-Time Voice Agents

The iPhone interface offers a wake-word-free conversation with a session-enrolled voice and a separate scripted baseline in which any sustained speech can interrupt playback. No benchmark results are available yet.

**Want to contribute?** [Run the tests and pick a first pull request](CONTRIBUTING.md). The Python tests work without an iPhone or downloaded speech models.

## Render the two-voice demo

On macOS, install FFmpeg, the CAM++ speaker model and English Moonshine models below. Make sure the Samantha, Daniel and Karen voices are available to `say`. Start local Ollama with the chat model installed for any ambiguous turns. From the repository root run

```sh
uv run --locked --with pillow python experiments/voice_demo.py
```

The demo sends synthetic speech through the conversation backend in 32 ms frames. Samantha enrolls in quiet conditions. Simulated motor noise starts before the first question. Daniel and Samantha make the same request during playback, with a side conversation in between. The assistant has two scripted replies so the interruption window stays consistent. The backend chooses whether to stop and whether to start a reply.

Open `runs/demo/voice-lab.mp4` for the stereo replay or `voice-lab-silent.mp4` in the same folder for the visuals alone. The captions show scripted lines. The waveforms, live match scores and decisions come from the run. The last slide uses final scores, which can differ from the partial scores at interruption. The mic and assistant are mixed only for export. This test excludes phone latency, acoustic echo and actual industrial recordings.

Use `--capture-only` to record the two-channel PCM file and JSON trace, or `--render-only` to rebuild the video from them. A new run replaces the previous files under `runs/demo`. Keep the generated voices private unless you have rights to distribute them.

## Male voice playback

The prerecorded demo and live conversations use different voices. To reproduce the live setup, install the local Kokoro English speech model on the Mac, then start the backend as usual. No speech service or API key is needed.

```sh
mkdir -p models
model=kokoro-int8-multi-lang-v1_0
curl -fL --retry 3 "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/$model.tar.bz2" -o models/kokoro.tar.bz2
tar -xjf models/kokoro.tar.bz2 -C models
```

The native app lists bundled clips under **Watch demo**. Use `ios/VoiceLab/InterruptionDemo.mp4` for Original and `ios/VoiceLab/InterruptionDemoMiles.mp4` for Miles. The alternate render uses `--miles` and its own private take in `runs/demo-miles/voice/assistant.wav`. Rebuild after changing bundled clips. This local movie plays without the microphone or backend. To bundle your own render, copy the MP4 to that path before building. The optional `--male` render uses a private timed recording at `runs/demo-male/voice/assistant.wav` which is excluded from Git.

## Run the native iPhone app from Xcode

Use the Mac setup and model downloads under **Conversation setup**. Connect the iPhone to Xcode and keep both devices on the same private Wi-Fi. USB is for installation and debugging. The app uses a secure WebSocket over Wi-Fi for audio.

1. With Ollama running, run `uv run voice-lab phone --ios` from the repository root. Leave it running.
2. Open `ios/VoiceLab.xcodeproj`, choose your development team in Signing & Capabilities and select your iPhone (iOS 17 or newer). Use a unique bundle ID if needed. Press Run.
3. Tap **Talk · Enroll voice**, allow Local Network and Microphone access, and read the passage alone in quiet surroundings. Pause and wait for Listening. Keep the app in the foreground.
4. Ask for a two-sentence story. During the reply, have another person say “Wait, tell me about the ocean.” Repeat with your own voice. Compare the match score, decision and stop count. Add loud background sound after enrollment and repeat at the same phone volume and distance. Get consent from anyone whose voice may be captured.
5. Tap **End conversation** before changing the similarity threshold or enrolling again. Backgrounding also ends the session.

The Mac handles voice detection, speaker matching, English transcription, chat, synthesis and stop decisions. The app captures mic audio throughout playback and plays the returned 16 kHz mono audio. It uses the default iOS audio mode without explicit voice processing. Loudspeaker echo, background speech and overlapping voices can affect decisions. Use headphones as a control. A visible transcript may include rejected speech.

Each server start writes the private session key, address and public CA to the ignored `ios/VoiceLab/Connection.json`. Rebuild after restarting the server. Keep the built app and configuration private. No certificate profile is needed for the native app. Safari instructions below use Mac playback.

## Watch the live transcript on your Mac

When you run `uv run voice-lab phone --talk`, open the **Mac monitor** link printed by Python in your Mac browser. The monitor listens on loopback only, one port above the phone server (8766 by default). Use the full link including its private session key. Scan the QR code on the monitor with the iPhone to load the current conversation page.

**Run two-voice test** uses local synthetic English audio. It enrolls Samantha. Daniel asks about France, Samantha asks someone to pass a notebook, and Samantha repeats the France question. Look for a speaker mismatch, an ignored side conversation and an accepted request, in that order. It runs the real local models with playback muted. Wait for Sample complete before starting the phone mic. Sample results remain visible until another session starts. The model indicator polls Ollama. Loaded means the model is resident in memory. Thinking means the conversation worker is waiting for a response or speech synthesis.

For the real microphone, choose Conversation, tap Talk and speak. Watch the input meter, recognized English words, speaker score and reply on the Mac. The display clears when the conversation stops. The scripted interruption trial uses a predefined response and does not call the chat model.

## Conversation setup

Use Python 3.11, uv, Ollama and macOS. Follow the English model download instructions under **Live English transcripts** below. Also install the [CAM++ English speaker embedding model](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) and local chat model once.

```sh
mkdir -p models
curl -fL --retry 3 https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx -o models/voice.onnx
# Start in another terminal if Ollama isn't running yet
OLLAMA_NO_CLOUD=1 ollama serve
```

```sh
ollama pull qwen2.5:1.5b
uv run voice-lab phone --talk
```

Choose **Conversation**, tap **Talk · Enroll voice**, and read the displayed passage alone. Keep speaking until the progress bar fills (four seconds of voiced frames), then pause. Ask a question when the page says Ready. No wake word is required. Tap Mute to stop and discard the voice profile. Keep Safari visible. A fresh connection requires new enrollment. Anyone who holds the session link can start a new session and enroll, so treat the link as private.

The Python loop checks 16 kHz speech against the current voice embedding. It uses a configurable cosine similarity threshold (initially 0.50, uncalibrated). During playback it checks candidate interruptions after roughly one second of buffered audio and again on longer speech. It checks the complete utterance after about 576 ms of silence before submitting recognized text to local Ollama. Exact short acknowledgements such as “okay” and “hmm” are skipped. A matched standalone “stop” or “wait” stops speech without requesting an answer. The Mac uses Kokoro Michael for live replies when installed and falls back to macOS Daniel. Up to six recent conversation messages provide context.

Test with headphones first. Have another person ask a question during an answer, then interrupt with your own voice. Compare the displayed match scores. Raise the threshold for false matches, lower it for frequent rejections, then start a fresh session. The transcript can display speech that was ignored. Anyone nearby may appear in the transcript, so get their consent. Only accepted turns enter chat history. The project logs interruption timing and similarity without saving voiceprints or chat text. Conversation events are excluded from scripted trial metrics.

This is a research heuristic, unsuitable for identity authentication. Short words, simultaneous talk, replayed voices and acoustic leakage can defeat the match. It estimates who you are talking to from English transcripts and context. It cannot see where you are facing or separate overlapping voices. Mac playback and iPhone capture have separate clocks and no shared echo reference.

## Test who the assistant listens to

Conversation mode on both clients checks the enrolled voice first. The Mac then uses English wording and the last assistant reply to estimate whether the speaker wants the assistant to respond. During playback a clear request such as “Explain that again” can stop the reply before the sentence ends. A draft like “Wait” stays undecided until the pause because it could become “Wait, can you pass me my notebook?” A standalone “wait” stops playback without requesting a new answer.

For ambiguous completed phrases, a background task asks local Ollama for a yes/no decision. The microphone keeps streaming. Only accepted requests enter chat history. Unrecognized labels, unavailable classification, a four-second deadline, an audio gap or a newer phrase cause the pending decision to be discarded. Rejected speech may still appear on screen. To explicitly address the assistant, start a request with “Assistant”. Voice verification still applies.

Try a long story with a consenting partner. Have your partner interrupt, ask your partner for a notebook, then redirect the story yourself. Watch the decision beside the transcript and the stop count. Open [the manual scorecard](experiments/interruption-test.html) locally for shuffled trials and a CSV download. Conversation trials are separate from the scripted report.

This is experimental. A side question that sounds like a direct request can stop playback. Early stops based on drafts cannot be undone, and waiting for a pause adds latency. Clear the session and enroll again to reset context.

## Talk from an iPhone

Use macOS, Python 3.11 and [uv](https://docs.astral.sh/uv/). Run from the repository root.

```sh
uv sync --locked
uv run voice-lab phone --talk
```

The Mac runs Python, Silero and playback. Use headphones on the Mac first. Connect the iPhone and Mac to the same private Wi-Fi. Safari requires [a secure context for microphone access](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia).

### First connection

1. The command prints a path ending in `Voice-Lab.cer`. In Finder press Shift–Command–G and paste the path to locate the certificate. AirDrop **only that public .cer file** from your Mac to your iPhone. Never share `server.pem`.
2. On iPhone, open Settings → Profile Downloaded (or General → VPN & Device Management) and install the Voice Lab profile you just generated. Under Settings → General → About → Certificate Trust Settings, enable full trust for that Voice Lab certificate. See [Apple's instructions](https://support.apple.com/en-us/102390). Trust only the certificate from your own Mac. Remove the profile after testing if you no longer need it.
3. Scan the QR code printed by the running server. Open Safari with no certificate warning. Choose Conversation and enroll as above, or select Scripted interruption trial and tap **Talk** once. Allow microphone access. Speak while the Mac is talking. The Mac microphone stays closed.
4. In scripted mode **Stop** ends the trial. **Start next trial** plays the response again using the same open mic. **Mute microphone** releases the mic and cancels an active trial. The page releases the mic on leaving the foreground. Keep Safari visible and the phone unlocked. iOS may interrupt capture during calls or screen lock. Tap Talk again to resume.

Run the same command next time and scan the new QR code. The certificate is reused for the same IP for up to 90 days. Repeat setup when the IP or certificate changes. The signing key is discarded after certificate creation. Only the public certificate and the server identity for this address remain in the ignored `.voice-tls/` directory. If en0 is not Wi-Fi use `--talk --host YOUR_MAC_WIFI_IPV4`.

The worklet packs 10 ms of mono PCM per packet. During trials the browser sends packets over a secure WebSocket. Between trials the microphone stays local. Python keeps a bounded 20-packet phone buffer, resamples to 16 kHz and feeds the same Silero pipeline as local input. Sequence gaps reset detection. Trial timing uses the Mac clock. Network delay, browser buffering and any device audio processing affect live results. Phone frame timestamps are estimated from arrival and sample count. Use labelled files for repeatable timing. The browser requests disabled noise suppression, echo cancellation and automatic gain control, but devices may apply their own processing.

## Live English transcripts

The phone page displays the input transcript during each trial. The separate agent script shows the entire planned response, including words that may never play. Speech recognition can pick up nearby people, TV or the Mac speakers. It cannot identify a speaker. Try headphones and say “Please stop for a moment.” Compare the displayed words and the interruption result. Short acknowledgements may be missed or misrecognized.

For a fresh checkout, download the [sherpa-onnx streaming English model](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) once from the repository root, then restart the phone server.

```sh
mkdir -p models
# Conversation captions
model=sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27
curl -fL --retry 3 "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$model.tar.bz2" -o models/moonshine.tar.bz2
tar -xjf models/moonshine.tar.bz2 -C models
# Higher accuracy final transcripts
model=sherpa-onnx-moonshine-base-en-quantized-2026-02-27
curl -fL --retry 3 "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$model.tar.bz2" -o models/moonshine-base.tar.bz2
tar -xjf models/moonshine-base.tar.bz2 -C models
# Scripted trials and fallback
model=sherpa-onnx-streaming-zipformer-en-2023-06-26
curl -fL --retry 3 "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$model.tar.bz2" -o models/english.tar.bz2
tar -xjf models/english.tar.bz2 -C models '*/tokens.txt' '*/*.int8.onnx'
```

Conversation mode uses Moonshine Tiny for live drafts and short commands. Moonshine Base transcribes completed phrases with at least 1.6 seconds of buffered audio including the pause. If only one model is installed, it handles both tasks. A background thread revisits the current phrase every 12 frames (about 384 ms), then finishes it after a pause. Live drafts can change. The Mac monitor shows up to four finished phrases and their decisions. Clear the session with Mute. Zipformer provides streaming captions in scripted trials and is the fallback if Moonshine is missing. Scripted playback decisions use VAD alone. Conversation decisions also use voice similarity and the recognized words. Captions add CPU and memory usage, so keep the model configuration consistent when comparing runs. If the model is missing, VAD runs alone. Current text is available to anyone with the session link until the next trial or server shutdown. Transcripts are excluded from JSONL logs.

## Demo or file replay without microphone access

```sh
uv run voice-lab phone --wifi
```

Connect your iPhone to the same trusted Wi-Fi as the Mac. Scan the terminal QR code with Camera and open Safari. Allow incoming connections for Python if macOS prompts. Use **Run demo** without choosing a file. The Mac speaks a response while Python feeds two seconds of silence followed by synthesized speech into Silero. Only the response is audible. Watch for the interruption and try Replay. Stop the server with Ctrl+C.

- For real clips, save a Voice Memo to Files, select it on the page, pick a scenario and label whether playback should stop. Supply onset in milliseconds if known. Tap Run trial. To correct a result, change the label and tap Update last trial label. This also displays aggregate metrics.
- The demo is logged as `demo` regardless of scenario. Select a file for scored scenarios. Use one event per clip, with some initial silence. Keep the event inside the spoken response. Replay sends the file again.
- The Python process runs inference and controls **Mac audio output**. In this mode Safari never asks for a microphone. Use headphones first. The output label documents your setup. Choose actual routing with macOS Sound settings or `--output`.
- `--wifi` selects en0. If the QR link fails, pass `--host YOUR_MAC_WIFI_IPV4` instead. Check that the network allows devices to communicate. Without either flag, the server is only accessible on the Mac. Add `--silent` to simulate the playback window without opening an output device.
- This is a single-user development server. Each launch creates a new secret link. Keep it private. The file-only HTTP mode is unencrypted, so use only trusted private networks and non-sensitive clips. Anyone with the link can submit audio, trigger output and edit labels. Do not expose this port to the internet.
- Uploads are limited to 24 MB. Use WAV or M4A, mono or stereo, up to 96 kHz and 120 seconds. Python uses a temporary directory for uploads and macOS `afconvert` for M4A. Temporary files are removed on normal exit from the trial. A hard crash can leave temporary files. Live microphone audio is never saved. No paid API or cloud inference is involved.

## Terminal experiments

```sh
uv run voice-lab devices
uv run voice-lab prepare
uv run voice-lab replay nearby.wav --scenario S03 --expected no
uv run voice-lab replay wait.m4a --scenario S09 --expected yes --onset 1250 --threshold 0.5 --min-speech-ms 96
uv run voice-lab report --scenario S09
uv run voice-lab report --mode headphones
uv run voice-lab label TRIAL_ID yes --onset 1250
uv run pytest
uv run ruff check src tests
```

Replace the example filenames, device names, trial ID and onset with your own. Omit onset when unknown. `prepare` caches the spoken response from macOS `say` in `runs/response.wav`. CLI trials also accept `--response your.wav`. Repeat a command to replay. Use the same settings across comparisons.

### Optional live input

Only `live` opens a Mac input device. Select a unique device substring or current numeric ID from `devices`. IDs can change after reconnecting. Check System Settings → Privacy & Security → Microphone for the terminal if opening input fails. Restart the terminal after granting access. If the meter stays flat, check the selected input and its level.

```sh
uv run voice-lab live --input "MacBook Air Microphone" --output "Nord Buds" --mode headphones --scenario S01 --expected no
uv run voice-lab live --input "MacBook Air Microphone" --output "MacBook Air Speakers" --mode speakers --scenario S10 --expected no
```

For direct iPhone playback audio over USB, connect and unlock the phone, enable it in [Audio MIDI Setup](https://support.apple.com/en-is/guide/audio-midi-setup/ams59f301fda/mac), then choose its listed input with `live --input`. This is distinct from the Safari upload workflow. Direct digital input and isolated file replay cannot measure room echo. For S10, capture the room live or replay a recording that already includes leakage. Hold output volume, distance and room conditions constant. No echo cancellation is applied by this project.

## What to test

| ID | Event | Expected stop |
|---|---|---|
| S01 | Silence | No |
| S02 | Intended interruption | Yes |
| S03 | Nearby person | No |
| S04 | Background music | No |
| S05 | TV dialogue | No |
| S06 | Cough or environmental noise | No |
| S07 | Acknowledgement such as hmm or okay | No |
| S08 | Overlapping voices | Label by intent |
| S09 | Wait or stop | Yes |
| S10 | Agent playback leakage | No |

Try one target recording and one nearby speaker recording with similar speech timing and level. Label them before inspecting the outcome. If both stop playback, the nearby-speaker trial is a false interruption. Repeat across speakers and conditions before drawing conclusions. Changing only the label on a single recording tests scoring, not speaker discrimination.

## How the Python pipeline works

1. A microphone produces sampled amplitudes. A PCM frame contains one sample per channel. At 16,000 frames per second, 512 mono samples span 32 ms. NumPy float32 arrays are similar to JavaScript Float32Array.
2. In `audio.py`, the input callback copies roughly 10 ms at a time into an eight-block deque. Oldest blocks are evicted under load. The consumer averages channels, resamples with soxr and assembles 512-sample frames. Sequence gaps or device overflow reset framing, resampling and detector state. File replay uses a monotonic schedule and zero-pads the final partial frame.
3. `vad.py` loads the ONNX asset from [Silero VAD](https://github.com/snakers4/silero-vad). uv excludes Torch dependencies because the model runs directly through single-threaded ONNX Runtime. The model carries recurrent state and 64 prior samples across frames. Each trial warms up and resets the model.
4. `interruption.py` counts consecutive probabilities at or above the threshold. One lower score resets the count. The default 96 ms needs three frames. Durations round up to whole frames. Shorter settings can respond sooner and may also trigger more false stops.
5. `experiment.py` runs inference outside PortAudio callbacks. `playback.py` fills an independent output stream from memory. A stop flag makes the next callback write silence. Detection continues until the original response window or file ends, with at most one interruption per trial. The app uses soft real-time scheduling. Dashboard refresh and phone polling are independent of the stop signal.
6. `server.py` runs one trial at a time in a worker thread. `cli.py` provides the Rich monitor. `metrics.py` combines trial records with the latest manual corrections.

## Metrics and interpretation

Local `runs/events.jsonl` contains interrupt, trial and label events. The interruption record includes monotonic decision time, reason, probability, thresholds, sustained duration and output cursor. UTC is recorded at trial completion. Monotonic timestamps are meaningful within a run. Reports include all matching completed trials with frames. Cancelled trials are excluded. Unlabelled trials contribute only to operational metrics. Missing values appear as None, null or unavailable.

| Measurement | Definition |
|---|---|
| False interruption rate | Negative trials that stopped divided by all labelled negative trials, FP / (FP + TN). |
| Missed interruption rate | Positive trials without a valid stop divided by eligible positives, FN / (FN + TP). A stop before known onset counts as early and missed. Onsets outside observed audio are excluded. With unknown onset any stop counts as a hit. |
| Detection latency | Decision time relative to first output callback (simulated start in silent mode) minus manually supplied target onset in ms on that timeline. File onset is relative to clip start. Excludes upload and setup. Only valid positive hits with known onset qualify. Live manual timing is approximate. |
| P50 and P95 | Linear 50th and 95th percentiles of valid detection latencies in ms. Check timed_hits for sample count. |
| VAD time | Mean monotonic duration of score calls in ms per frame, weighted by processed frames. Excludes warmup, resampling and UI. |
| Drops and overflows | Sum of missing input block sequence numbers observed by the consumer. Separate overflows count PortAudio input overflow flags and underflows count output starvation flags. Flags cannot identify the exact number of lost samples. File input has no capture queue. |
| CPU | Process CPU percentage over the playback window via psutil, averaged across trials. 100% represents one logical core. Includes the server when active. |
| Memory | Mean of end-of-trial process resident set size snapshots in MiB, not peak allocation. |
| Stop callback | Milliseconds from decision to first output callback observing the stop. Device buffers and Bluetooth may delay audible silence. Physical stop latency is unavailable. |
| Activity | Frame RMS in dBFS relative to amplitude 1, floored at −120. Speech probability is Silero's score from 0 to 1. |

The default report pools settings. Use filters or separate run directories for controlled comparisons. Keep generated audio, private research data and logs out of Git. Select a project license before public distribution and review third-party model and voice terms.
