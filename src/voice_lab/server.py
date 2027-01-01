"""Single-user phone remote. All model and device work runs off the HTTP loop."""

import asyncio
import base64
import json
import secrets
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from threading import Event

import qrcode
from aiohttp import WSMsgType, web

from .audio import PhoneInput
from .conversation import Conversation
from .experiment import run
from .metrics import label, report, trials
from .monitor import monitor
from .playback import TEXT
from .sample import Sample
from .tls import context, identity
from .transcript import Captions, compact_recognizer, recognizer


def options(params):
    return dict(
        threshold=float(params["threshold"]),
        minimum=int(params["minimum"]),
        scenario=params["scenario"],
        mode=params["mode"],
        expected=params["expected"],
        onset=float(params["onset"]) if params.get("onset") else None,
    )


def application(
    token, output=None, silent=False, talk=False, monitor_url=None, monitor_port=8766
):
    try:
        model = recognizer()
    except Exception as error:
        print(f"Captions unavailable: {error}")
        model = None
    try:
        compact = compact_recognizer() if talk else None
    except Exception as error:
        print(f"Moonshine unavailable: {error}")
        compact = None
    chat_model = compact or model
    captions = Captions(model)
    stop = Event()
    state = {"status": "Ready"}
    task = None

    def update(data):
        nonlocal state
        state = data

    def sample_state(data):
        update({**data, "sample": True})

    def experiment(settings, source=None, suffix=None, data=None, chat=None):
        try:
            if isinstance(source, Sample):
                chat = Conversation(chat_model, output, True, settings, sample_state)
                chat.run(source, stop.is_set)
                update(
                    {**state, "status": "Sample complete", "probability": 0, "db": -120}
                )
                return
            if chat:
                chat.run(source, stop.is_set)
                update({"status": "Stopped", "chat": True})
                return
            with tempfile.TemporaryDirectory() as tmp, captions:
                if suffix:
                    path = Path(tmp) / ("clip" + suffix)
                    if suffix == ".demo":
                        settings["lead_ms"] = 2000
                        path = Path(tmp) / "demo.aiff"
                        subprocess.run(
                            ["say", "-o", str(path), "Please stop for a moment."],
                            check=True,
                            timeout=15,
                        )
                    else:
                        path.write_bytes(data)
                    settings["clip"] = path
                result = run(
                    source=source,
                    output=output,
                    silent=silent,
                    publish=update,
                    caption=captions.feed if model else None,
                    cancelled=stop.is_set,
                    **settings,
                )
                update(
                    dict(
                        status="Stopped" if result["cancelled"] else "Complete",
                        result=result,
                    )
                )
        except Exception as error:
            update(dict(status="Error", error=str(error)))

    def begin(settings, **kwargs):
        nonlocal task, captions
        if task and not task.done():
            raise ValueError("Trial already running")
        captions = Captions(model)
        stop.clear()
        update({"status": "Preparing"})
        task = asyncio.create_task(asyncio.to_thread(experiment, settings, **kwargs))
        return task

    async def remote(request):
        if not secrets.compare_digest(
            request.headers.get("X-Key", "").encode(), token.encode()
        ):
            return web.json_response({}, status=403)
        params = request.query
        try:
            if request.path == "/state":
                return web.json_response(
                    {
                        "talk": talk,
                        "asr": chat_model is not None,
                        "chat_model": compact.name if compact else "Zipformer",
                        "transcript": captions.text,
                        "caption_notice": captions.notice,
                        "script": TEXT,
                        **state,
                    }
                )
            if request.path == "/check":
                begin({"threshold": 0.5, "minimum": 96}, source=Sample())
            elif request.path == "/stop":
                stop.set()
            elif request.path == "/label":
                onset = float(params["onset"]) if params.get("onset") else None
                label(params["id"], params["expected"], onset)
                return web.json_response(report(trials().values()))
            else:
                suffix = params["suffix"].lower()
                if (
                    suffix not in (".wav", ".m4a", ".demo")
                    or not 0 < (request.content_length or 0) <= 24000000
                ):
                    raise ValueError("Choose a WAV or M4A up to 24 MB")
                begin(options(params), suffix=suffix, data=await request.read())
            return web.json_response({})
        except (KeyError, ValueError) as error:
            return web.json_response({"error": str(error)}, status=400)

    async def microphone(request):
        ws = web.WebSocketResponse(max_msg_size=4096, compress=False)
        await ws.prepare(request)
        trial = None
        try:
            hello = await ws.receive_json(timeout=5)
            if not isinstance(hello, dict) or not secrets.compare_digest(
                str(hello.get("key", "")).encode(), token.encode()
            ):
                return ws
            mic = PhoneInput(int(hello["rate"]))
            settings = options(hello)
            chat = None
            if hello.get("session", "chat") == "chat":
                settings["match"] = float(hello.get("match", 0.50))
                if not 0.25 <= settings["match"] <= 0.90:
                    raise ValueError("Voice threshold must be between 0.25 and 0.90")
                if task and not task.done():
                    raise ValueError("Trial already running")
                # Load both models before sending the browser any audio credit.
                chat = await asyncio.to_thread(
                    Conversation, chat_model, output, silent, settings, update
                )
            phone = chat and hello.get("playback") == "phone"
            if phone:
                if not silent:
                    chat.outbox = deque()
                previous = None
            await ws.send_str("ready")
            async for msg in ws:
                if (
                    phone
                    and msg.type == WSMsgType.TEXT
                    and msg.data.startswith("ended:")
                ):
                    reply_id = chat.reply_id
                    if msg.data == f"ended:{reply_id}":
                        chat.ended = reply_id
                    continue
                if msg.type != WSMsgType.BINARY:
                    break
                if trial and trial.done():
                    if phone and "error" in state:
                        await ws.send_json(state)
                    await ws.send_str("done")
                    break
                mic.receive(msg.data)
                if trial is None:
                    trial = begin(settings, source=mic, chat=chat)
                # Drain worker commands on the 10 ms microphone cadence.
                if phone:
                    if state is not previous:
                        previous = state
                        await ws.send_json(previous)
                    while chat.outbox:
                        command = chat.outbox.popleft()
                        if isinstance(command, bytes):
                            await ws.send_bytes(command)
                        else:
                            await ws.send_str(command)
        except (KeyError, ValueError, TypeError, TimeoutError, RuntimeError) as error:
            await ws.send_json({"error": str(error)})
        finally:
            if trial and not trial.done():
                stop.set()
            await ws.close()
        return ws

    async def asset(request):
        name = "index.html" if request.path == "/" else "mic.js"
        return web.FileResponse(
            Path(__file__).with_name(name), headers={"Cache-Control": "no-store"}
        )

    async def shutdown(app):
        stop.set()
        if task:
            await task

    app = web.Application(client_max_size=24000001)
    if monitor_url:

        async def local_display(app):
            async for item in monitor(token, monitor_url, monitor_port, remote):
                yield item

        app.cleanup_ctx.append(local_display)
    app.on_shutdown.append(shutdown)
    app.router.add_get("/", asset)
    app.router.add_get("/state", remote)
    for path in ("/stop", "/run", "/label"):
        app.router.add_post(path, remote)
    if talk:
        app.router.add_get("/mic.js", asset)
        app.router.add_get("/mic", microphone)
    return app


def serve(host, port, output=None, silent=False, talk=False, token=None, ios=False):
    token = token or secrets.token_urlsafe(24)
    phone_url = f"https://{host}:{port}/?live=1#{token}" if talk else None
    tls = context(host) if talk else None

    if ios:
        root, _ = identity(host)
        config = Path("ios/VoiceLab/Connection.json")
        with config.open("w") as file:
            config.chmod(0o600)
            json.dump(
                dict(
                    url=f"wss://{host}:{port}/mic",
                    key=token,
                    certificate=base64.b64encode(root.read_bytes()).decode(),
                ),
                file,
            )
        print("Rebuild VoiceLab in Xcode for this session.", flush=True)

    def display(_address):
        url = f"{'https' if talk else 'http'}://{host}:{port}/#{token}"
        qr = qrcode.QRCode(border=3)
        qr.add_data(url)
        qr.print_ascii(invert=True)
        print(f"Open {url}", flush=True)

    web.run_app(
        application(token, output, silent, talk, phone_url, port + 1),
        host=host,
        port=port,
        ssl_context=tls,
        access_log=None,
        print=display,
    )
