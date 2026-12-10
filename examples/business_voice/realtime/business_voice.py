"""Two direct business interfaces backed by the Omni realtime runtime."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
import uuid
from contextlib import aclosing, asynccontextmanager
from fractions import Fraction
from pathlib import Path
from typing import Literal

from aiortc import MediaStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, AudioResampler
from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from sglang_omni.serve.realtime.control import ControlEvent
from sglang_omni.serve.realtime.output import AudioDelta, ResponseFinished, SpeechStarted
from sglang_omni.serve.realtime.projection import project_control, project_output
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.types import RuntimeLimits

from realtime.server_timing import ReplyTiming
from realtime.half_stream import stream_turn

from companion_api import api_key, process, transcribe
from replay_api import local_config, local_speech, preview_input

logger = logging.getLogger(__name__)
INPUT_RATE = 16000
OUTPUT_RATE = 24000
PLAYBACK_SAMPLES = OUTPUT_RATE // 50
DEMO_ROOT = Path(__file__).resolve().parents[1] / "public" / "docs"
REFERENCE_ROOT = DEMO_ROOT.parent / "references"


class VoiceTurn(BaseModel):
    text: str | None = Field(None, min_length=1, max_length=1800)
    audio_wav: str | None = Field(None, max_length=2_000_000)
    language: Literal["auto", "zh", "en"] = "auto"
    speaker: Literal["F00A", "M00A"] = "F00A"
    character: str = Field("温和、自然的陪伴伙伴", max_length=60)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)
    tts_backend: Literal["drama3-local", "drama3"] = "drama3-local"

    @model_validator(mode="after")
    def exactly_one_input(self):
        if (self.text is None) == (self.audio_wav is None):
            raise ValueError("Provide exactly one of text and audio_wav")
        return self


class CallOffer(BaseModel):
    type: Literal["offer"]
    sdp: str = Field(min_length=1, max_length=64_000)
    instructions: str = Field("用用户的语言自然、简洁地回应。", max_length=4000)


def execute_turn(request: VoiceTurn, *, synthesize=None):
    """Reuse one-turn ASR, director and synthesis without calling Demo HTTP routes."""
    if request.tts_backend == "drama3":
        api_key("FISH_API_KEY")
    started = time.monotonic()
    trace = []
    transcript = None
    text = request.text
    if request.audio_wav is not None:
        data = base64.b64decode(request.audio_wav, validate=True)
        transcript = transcribe(data, request.language, trace)["text"]
        text = transcript
    body = dict(mode="chat", text=text, tts_model=request.tts_backend, speaker=request.speaker,
                character=request.character, history=request.history)
    if synthesize is None or request.tts_backend != "drama3-local":
        result = process(body, trace)
    else:
        result = process(body, trace, synthesize=synthesize)
    return dict(transcript=transcript, reply_text=result["spoken"], reply_audio=result.get("audio"),
                audio_format="wav" if result.get("audio") else None, tts_backend=request.tts_backend,
                audio_error="speech_unavailable" if result.get("tts_error") else None,
                server_timing=dict(
                    total_ms=round((time.monotonic() - started) * 1000, 1),
                    **{item['stage'] + '_ms': round(item['seconds'] * 1000, 1)
                       for item in trace if item['stage'] in ('asr', 'chat', 'tts')}))


class PlaybackTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self):
        super().__init__()
        self.pending = bytearray()
        self.samples_sent = 0
        self.next_frame = None

    def append(self, pcm):
        if len(pcm) % 2 or len(self.pending) + len(pcm) > OUTPUT_RATE * 2 * 30:
            raise ValueError("Invalid or excessive queued audio")
        self.pending.extend(pcm)

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        loop = asyncio.get_running_loop()
        now = loop.time()
        if self.next_frame is None:
            self.next_frame = now
        await asyncio.sleep(max(0, self.next_frame - now))
        self.next_frame = max(self.next_frame + 0.02, loop.time())
        size = PLAYBACK_SAMPLES * 2
        pcm = bytes(self.pending[:size]).ljust(size, b"\0")
        del self.pending[:size]
        frame = AudioFrame(format="s16", layout="mono", samples=PLAYBACK_SAMPLES)
        frame.planes[0].update(pcm)
        frame.sample_rate = OUTPUT_RATE
        frame.pts = self.samples_sent
        frame.time_base = Fraction(1, OUTPUT_RATE)
        self.samples_sent += PLAYBACK_SAMPLES
        return frame


class RealtimeCall:
    def __init__(self, peer, runtime):
        self.peer = peer
        self.runtime = runtime
        self.playback = PlaybackTrack()
        self.events = None
        self.audio_input = asyncio.Event()
        self.events_ready = asyncio.Event()
        self.ready = asyncio.Event()
        self.tasks = set()
        self.closed = False
        self.timing = ReplyTiming()

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            tasks = self.tasks - {asyncio.current_task()}
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.runtime.close("client_closed")
        finally:
            self.playback.stop()
            await self.peer.close()

    def send_event(self, event):
        if self.events and self.events.readyState == "open":
            if self.events.bufferedAmount > 128 * 1024:
                raise ValueError("DataChannel backpressure")
            self.events.send(json.dumps(dict(event_id=uuid.uuid4().hex, **event), ensure_ascii=False))

    async def prepare(self, instructions):
        try:
            await asyncio.wait_for(self.events_ready.wait(), timeout=20)
            self.runtime.start()
            self.spawn(self.output())
            await self.runtime.update(dict(instructions=instructions, output_modalities=["text", "audio"],
                                           audio={"input": {"turn_detection": {"type": "server_vad",
                                                                               "silence_duration_ms": 500}}}),
                                      uuid.uuid4().hex)
            if self.runtime.state == "OPEN":
                self.ready.set()
        except Exception:
            logger.exception("Failed to open Omni realtime session")
            await self.close()

    async def receive(self, track):
        resampler = AudioResampler(format="s16", layout="mono", rate=INPUT_RATE)
        sequence = 0
        try:
            while True:
                frame = await track.recv()
                if not self.ready.is_set():
                    continue
                for chunk in resampler.resample(frame):
                    pcm = bytes(chunk.planes[0])[:chunk.samples * 2]
                    await self.runtime.append(pcm, sequence, None, uuid.uuid4().hex)
                    sequence += 1
        except MediaStreamError:
            pass
        except Exception:
            logger.exception("Realtime input failed")
        finally:
            if not self.closed:
                await self.close()

    async def output(self):
        try:
            async for envelope in self.runtime.outputs():
                event = envelope.event
                self.runtime.output_buffer.before_send(envelope)
                if isinstance(event, AudioDelta):
                    self.playback.append(event.pcm)
                    timing = self.timing.observe({}, pcm=True)
                else:
                    if isinstance(event, SpeechStarted) or isinstance(event, ResponseFinished) and event.status == "cancelled":
                        self.playback.pending.clear()
                    projected = project_control(event) if isinstance(event, ControlEvent) else project_output(
                        event, output_modalities=envelope.output_modalities)
                    self.send_event(projected)
                    timing = self.timing.observe(projected)
                if timing:
                    self.send_event(timing)
                self.runtime.output_buffer.sent(envelope)
        except Exception:
            logger.exception("Realtime output failed")
        finally:
            if not self.closed:
                await self.close()

    async def control(self, raw):
        if not isinstance(raw, str) or len(raw) > 1024:
            return
        try:
            data = json.loads(raw)
            kind = data.get("type") if isinstance(data, dict) else None
            if kind == "session.close":
                await self.close()
            elif kind == "response.cancel" and self.ready.is_set():
                self.playback.pending.clear()
                await self.runtime.cancel()
                self.playback.pending.clear()
                self.send_event({"type": "output_audio_buffer.cleared"})
        except ValueError:
            return
        except Exception:
            logger.exception("Realtime control failed")
            await self.close()


def create_app():
    """Launch inside the existing Omni environment with the Grok Voice adapter."""
    from sglang_omni.serve.realtime.grok_voice import CAPABILITIES, GrokVoiceAdapter, create_app as omni_app

    speech_url = local_config()["url"]
    if not speech_url:
        raise ValueError("Set DRAMA3_LOCAL_URL for both voice interfaces")
    os.environ["DRAMA3_URL"] = speech_url
    voice_key = api_key("XAI_API_KEY")
    reference = json.loads(os.environ["DRAMA3_REFERENCE"])
    app = omni_app()
    register_voice_routes(app, lambda: SessionRuntime(
        "grok-voice-drama3", CAPABILITIES,
        lambda: GrokVoiceAdapter(app.state.speech_client, voice_key, reference), RuntimeLimits()))
    return app


def register_voice_routes(app, runtime_factory, *, turn_handler=execute_turn,
                          async_turn_handler=None, stream_speech=None, preview_speech=None):
    """Add HTTP turns and WebRTC to the application that serves Omni WebSocket."""
    calls = set()
    turn_slot = asyncio.Lock()
    ice_servers = [RTCIceServer(**entry) for entry in json.loads(os.environ.get("BUSINESS_ICE_SERVERS", "[]"))]

    def demo_page(filename):
        content = (DEMO_ROOT / filename).read_text(encoding="utf-8")
        return HTMLResponse(content.replace("<html ", '<html data-business-voice="true" ', 1))

    @app.get("/", include_in_schema=False)
    @app.get("/index.html", include_in_schema=False)
    def demo_home():
        return FileResponse(DEMO_ROOT.parent / "index.html")

    @app.get("/go/grok-voice", include_in_schema=False)
    def realtime_demo_link():
        return RedirectResponse("/docs/realtime.html")

    @app.get("/docs/half_duplex.html", include_in_schema=False)
    def half_duplex_demo():
        return demo_page("half_duplex.html")

    @app.get("/docs/realtime.html", include_in_schema=False)
    def realtime_demo():
        return demo_page("realtime.html")

    @app.get("/docs/tts.html", include_in_schema=False)
    def tts_demo():
        return demo_page("tts.html")

    @app.post("/api/tts/preview")
    async def tts_preview(body: dict):
        try:
            text, reference = preview_input(body)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        if turn_slot.locked():
            raise HTTPException(429, "语音服务正在处理另一轮，请稍后再试。")
        async with turn_slot:
            try:
                wav = await (preview_speech(text, reference) if preview_speech else
                             asyncio.to_thread(local_speech, text, reference))
            except (OSError, RuntimeError, ValueError) as error:
                raise HTTPException(502, "自部署 Drama3 暂不可用。") from error
        return Response(wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.get("/docs/prompts/manifest.json", include_in_schema=False)
    def demo_prompt_manifest():
        return FileResponse(DEMO_ROOT / "prompts" / "manifest.json")

    @app.get("/docs/{name}", include_in_schema=False)
    def demo_prompt(name: Literal["half_duplex_chat_prompt.md", "half_duplex_drama3_prompt.txt"]):
        return FileResponse(DEMO_ROOT / name, media_type="text/plain")

    @app.get("/references/{speaker}_{language}_continuous.wav", include_in_schema=False)
    def original_voice(speaker: Literal["M00A", "F00A"], language: Literal["man", "eng"]):
        path = REFERENCE_ROOT / f"{speaker}_{language}_continuous.wav"
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav")

    app.mount("/references/half_duplex/scenes", StaticFiles(directory=REFERENCE_ROOT / "half_duplex" / "scenes"))
    emotion_bank = REFERENCE_ROOT / "v3_emotion_bank"
    if emotion_bank.is_dir():
        app.mount("/references/v3_emotion_bank", StaticFiles(directory=emotion_bank))
    for directory in ("conversations", "replays"):
        replay_path = DEMO_ROOT.parent / directory
        if replay_path.is_dir():
            app.mount(f"/{directory}", StaticFiles(directory=replay_path), name=directory)

    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with original_lifespan(application) as state:
            try:
                yield state
            finally:
                await asyncio.gather(*(call.close() for call in list(calls)), return_exceptions=True)

    app.router.lifespan_context = lifespan

    @app.post("/v1/audio/chat")
    async def voice_turn(request: VoiceTurn):
        if turn_slot.locked():
            raise HTTPException(429, "Voice turn already in progress")
        async with turn_slot:
            try:
                if async_turn_handler is not None:
                    return await async_turn_handler(request)
                return await asyncio.to_thread(turn_handler, request)
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
            except (OSError, RuntimeError) as error:
                logger.exception("Voice turn failed")
                raise HTTPException(502, "Voice turn upstream failed") from error

    @app.post("/v1/audio/chat/stream")
    async def voice_turn_stream(request: VoiceTurn):
        started = time.monotonic()
        if turn_slot.locked():
            raise HTTPException(429, "Voice turn already in progress")

        async def events():
            async with turn_slot:
                async with aclosing(stream_turn(request, started=started, stream_speech=stream_speech)) as stream:
                    async for event in stream:
                        yield event

        return StreamingResponse(events(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/v1/realtime/call")
    async def realtime_call(offer: CallOffer):
        if len(calls) >= 2:
            raise HTTPException(429, "Realtime capacity reached")
        peer = RTCPeerConnection(RTCConfiguration(iceServers=ice_servers))
        call = RealtimeCall(peer, runtime_factory())
        calls.add(call)

        @peer.on("track")
        def on_track(track):
            if track.kind == "audio" and not call.audio_input.is_set():
                call.audio_input.set()
                call.spawn(call.receive(track))

        @peer.on("datachannel")
        def on_channel(channel):
            if channel.label == "events" and call.events is None:
                call.events = channel
                call.events_ready.set()
                channel.on("message", lambda raw: call.spawn(call.control(raw)))

        @peer.on("connectionstatechange")
        async def on_state():
            if peer.connectionState in ("failed", "closed", "disconnected"):
                try:
                    await call.close()
                finally:
                    calls.discard(call)

        try:
            async with asyncio.timeout(15):
                await peer.setRemoteDescription(RTCSessionDescription(sdp=offer.sdp, type=offer.type))
                if not call.audio_input.is_set():
                    raise ValueError("Offer must include a microphone audio track")
                peer.addTrack(call.playback)
                await peer.setLocalDescription(await peer.createAnswer())
        except Exception as error:
            await call.close()
            calls.discard(call)
            logger.info("Rejected WebRTC offer", exc_info=True)
            raise HTTPException(400, "WebRTC audio negotiation failed") from error
        call.spawn(call.prepare(offer.instructions))
        return dict(type="answer", sdp=peer.localDescription.sdp, session_id=call.runtime.session_id)
