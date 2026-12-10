"""Loopback integration check for HTTP, Omni WebSocket and WebRTC media."""
import asyncio
import base64
import json
import os
import socket
import struct
import uuid
from contextlib import contextmanager
from unittest.mock import patch

import httpx
import uvicorn
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from websockets.asyncio.client import connect

from realtime.business_voice import PlaybackTrack, create_app
from sglang_omni.serve.realtime.output import AudioDelta, ResponseFinished, ResponseStarted
from sglang_omni.serve.realtime.types import InteractionAdapter



class FixtureAdapter(InteractionAdapter):
    def __init__(self, *_):
        self.responded = False

    async def open(self, session_id, config, emit):
        self.emit = emit

    async def process(self, unit):
        if not self.responded and any(unit.pcm):
            self.responded = True
            await self.emit(ResponseStarted("r1"))
            tone = struct.pack("<hh", 12000, -12000) * 12000
            await self.emit(AudioDelta("r1", "r1", tone))
        return unit.real_samples

    async def cancel(self):
        await self.emit(ResponseFinished("r1", "r1", "", True, "cancelled", "interrupted"))

    async def close(self):
        pass


@contextmanager
def fixtures():
    from sglang_omni.serve.realtime import grok_voice

    with (
        patch.object(grok_voice, "GrokVoiceAdapter", FixtureAdapter),
        patch("realtime.business_voice.api_key", return_value="fixture"),
        patch("realtime.business_voice.local_config", return_value={"url": "http://127.0.0.1:1"}),
        patch.dict(os.environ, {
            "XAI_API_KEY": "fixture",
            "DRAMA3_REFERENCE": "{}", "BUSINESS_ICE_SERVERS": "[]",
        }),
        patch("realtime.business_voice.transcribe", return_value={"text": "识别结果"}) as asr,
        patch("realtime.business_voice.process", return_value={"spoken": "你好", "audio": "fixture"}) as reply,
    ):
        yield asr, reply


async def check():
    with fixtures() as (asr, reply), socket.socket() as listener:
        app = create_app()
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        service = asyncio.create_task(server.serve(sockets=[listener]))
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            while not server.started:
                await asyncio.sleep(0.02)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as http:
                path = "/v1/audio/chat"
                text = await http.post(path, json={"text": "你好"})
                assert text.json()["reply_text"] == "你好" and text.json()["transcript"] is None
                asr.assert_not_called()
                audio = await http.post(path, json={"audio_wav": "UklGRg=="})
                assert audio.json()["transcript"] == "识别结果"
                assert reply.call_args.args[0]["text"] == "识别结果"

                async with connect(f"ws://127.0.0.1:{port}/v1/realtime", proxy=None) as ws:
                    assert json.loads(await ws.recv())["type"] == "session.created"
                    await ws.send(json.dumps(dict(type="session.update", event_id=uuid.uuid4().hex,
                                                  session={"output_modalities": ["text", "audio"]})))
                    assert json.loads(await ws.recv())["type"] == "session.updated"
                    await ws.send(json.dumps(dict(type="input_audio_buffer.append", event_id="test-audio",
                                                  audio=base64.b64encode(b"\x01\x00" * 320).decode(),
                                                  sglang={"seq": 0})))
                    while json.loads(await ws.recv())["type"] != "response.output_audio.delta":
                        pass
                print("HTTP text/audio and Omni WebSocket audio passed", flush=True)

                track = PlaybackTrack()
                peer.addTrack(track)
                events = peer.createDataChannel("events")
                ready = asyncio.Event()
                cancelled = asyncio.Event()
                downlink = asyncio.get_running_loop().create_future()

                @peer.on("track")
                def on_track(remote_track):
                    downlink.set_result(remote_track)

                @events.on("message")
                def on_event(raw):
                    event = json.loads(raw)
                    if event["type"] == "session.updated":
                        ready.set()
                    if event["type"] == "response.done" and event["response"]["status"] == "cancelled":
                        cancelled.set()
                    assert event["type"] != "response.output_audio.delta"

                await peer.setLocalDescription(await peer.createOffer())
                response = await http.post("/v1/realtime/call",
                                           json={"sdp": peer.localDescription.sdp, "type": "offer"})
                response.raise_for_status()
                answer = response.json()
                await peer.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
                await ready.wait()
                track.append(struct.pack("<hhhh", 10000, 10000, -10000, -10000) * 6000)
                received = await downlink
                while True:
                    frame = await received.recv()
                    if max(abs(value[0]) for value in struct.iter_unpack("<h", bytes(frame.planes[0]))) > 100:
                        break
                events.send(json.dumps({"type": "response.cancel"}))
                await cancelled.wait()
                events.send(json.dumps({"type": "session.close"}))
                print("WebRTC offer/answer, bidirectional RTP and DataChannel cancellation passed", flush=True)
        finally:
            await peer.close()
            server.should_exit = True
            await service


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(check(), 45))
