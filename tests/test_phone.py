import asyncio
import ssl

import numpy as np
import pytest
import soundfile as sf
from aiohttp import ClientSession, WSMsgType, web

from voice_lab.audio import PhoneInput
from voice_lab.server import application
from voice_lab.tls import context, identity


def test_wire_gap():
    mic = PhoneInput(16000)
    for i in (40, 42, 43, 44, 45):
        mic.receive(i.to_bytes(4, "little") + bytes(640))
    block, _, gap = next(mic.chunks(lambda: bool(mic.blocks)))
    assert gap and mic.drops == 1 and len(block) == 512
    with pytest.raises(ValueError):
        mic.receive(b"short")


def test_secure_talk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    sf.write("runs/response.wav", np.zeros(8000), 16000)
    host = "127.0.0.1"
    root, leaf = identity(host)
    assert leaf.stat().st_mode & 0o077 == 0
    trust = ssl.create_default_context(
        cadata=ssl.DER_cert_to_PEM_cert(root.read_bytes())
    )

    async def exercise():
        runner = web.AppRunner(application("secret", silent=True, talk=True))
        await runner.setup()
        try:
            site = web.TCPSite(runner, host, 0, ssl_context=context(host))
            await site.start()
            url = f"https://{host}:{runner.addresses[0][1]}"
            async with ClientSession(
                base_url=url, headers={"X-Key": "secret"}
            ) as client:
                assert (await client.get("/mic.js", ssl=trust)).status == 200
                async with client.ws_connect("/mic", ssl=trust) as ws:
                    await ws.send_json({"key": "wrong"})
                    assert (await ws.receive()).type == WSMsgType.CLOSE
                for cancel in (False, True):
                    async with client.ws_connect("/mic", ssl=trust) as ws:
                        await ws.send_json(
                            dict(
                                key="secret",
                                session="trial",
                                rate=48000,
                                threshold=0.5,
                                minimum=96,
                                scenario="S01",
                                mode="headphones",
                                expected="no",
                            )
                        )
                        assert await ws.receive_str() == "ready"
                        for i in range(20 if cancel else 100):
                            if ws.closed:
                                break
                            try:
                                await ws.send_bytes(
                                    i.to_bytes(4, "little") + bytes(1920)
                                )
                            except ConnectionResetError:
                                break
                            await asyncio.sleep(0.01)
                            if not cancel and i % 5 == 0:
                                state = await (
                                    await client.get("/state", ssl=trust)
                                ).json()
                                if state["status"] == "Complete":
                                    assert await ws.receive_str() == "done"
                                    break
                    for _ in range(30):
                        state = await (await client.get("/state", ssl=trust)).json()
                        if "result" in state:
                            break
                        await asyncio.sleep(0.02)
                    assert state["result"]["source"] == "phone"
                    assert state["result"]["cancelled"] is cancel
                    assert state["result"]["frames"] > 0
        finally:
            await runner.cleanup()

    asyncio.run(asyncio.wait_for(exercise(), 10))
