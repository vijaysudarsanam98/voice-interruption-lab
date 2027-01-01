"""Loopback-only Mac display for the running phone session."""

import asyncio
import secrets
from pathlib import Path

import qrcode
from aiohttp import ClientSession, ClientTimeout, web
from qrcode.image.svg import SvgPathImage

from .conversation import MODEL


async def monitor(token, phone_url, port, remote):
    qr = qrcode.QRCode(border=4)
    qr.add_data(phone_url)
    image = qr.make_image(image_factory=SvgPathImage).to_string()
    model_status = "Checking"

    async def watch():
        nonlocal model_status
        async with ClientSession(timeout=ClientTimeout(total=2)) as client:
            while True:
                try:
                    async with client.get("http://127.0.0.1:11434/api/ps") as response:
                        data = await response.json()
                        model_status = (
                            "Loaded"
                            if any(m["name"] == MODEL for m in data["models"])
                            else "Idle · loads on first question"
                        )
                except (OSError, TimeoutError, ValueError, KeyError):
                    model_status = "Ollama unavailable"
                await asyncio.sleep(2)

    async def display(request):
        if request.path == "/":
            return web.FileResponse(
                Path(__file__).with_name("monitor.html"),
                headers={"Cache-Control": "no-store"},
            )
        if not secrets.compare_digest(
            request.headers.get("X-Key", "").encode(), token.encode()
        ):
            return web.Response(status=403)
        if request.path == "/qr":
            return web.Response(
                body=image,
                content_type="image/svg+xml",
                headers={"Cache-Control": "no-store"},
            )
        if request.path == "/model":
            return web.json_response({"name": MODEL, "status": model_status})
        return await remote(request)

    app = web.Application()
    for path in ("/", "/state", "/qr", "/model"):
        app.router.add_get(path, display)
    app.router.add_post("/check", display)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    watcher = asyncio.create_task(watch())
    print(f"Mac monitor http://127.0.0.1:{port}/#{token}", flush=True)
    try:
        yield
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        await runner.cleanup()
