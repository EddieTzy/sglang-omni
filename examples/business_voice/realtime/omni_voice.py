"""Serve business voice routes and the Drama3 pipeline on one Omni app."""

import argparse
import json
import os
import uuid
from contextlib import aclosing
from functools import partial
from pathlib import Path

import anyio
from fastapi import FastAPI
from grok_voice import CAPABILITIES, GrokVoiceAdapter
from sglang_omni.client import Client
from sglang_omni.config.manager import ConfigManager
from sglang_omni.serve.launcher import launch_server
from sglang_omni.serve.openai_api import register_realtime
from sglang_omni.serve.realtime.manager import RealtimeDeployment
from sglang_omni.serve.realtime.output import (
    AudioDelta, AudioFinished, ResponseFinished, TextFinished, TurnFailure,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.speech_streaming import SpeechAudioStream

from companion_api import api_key
from realtime.business_voice import OUTPUT_RATE, REFERENCE_ROOT, execute_turn, register_voice_routes


class PipelineSpeech:
    def __init__(self, app: FastAPI):
        self.client: Client = app.state.client
        self.validator = app.state.speech_service

    def prepare(self, text, reference, *, stream):
        source = reference.get("reference") or reference.get("audio_path")
        if not isinstance(source, str):
            raise ValueError("Drama3 reference requires an audio path")
        if source.startswith("/references/"):
            path = REFERENCE_ROOT / source.removeprefix("/references/")
        else:
            path = Path(source)
        path = path.resolve(strict=True)
        if not path.is_relative_to(REFERENCE_ROOT.resolve()):
            raise ValueError("Drama3 reference is outside the configured audio directory")
        prepared = self.validator.parse_generation_request(dict(
            input=text,
            stream=stream,
            response_format="pcm" if stream else "wav",
            references=[dict(audio_path=str(path), text=reference.get("transcript", reference.get("text")))],
        ))
        return self.validator.build_generate_request(
            prepared.request,
            validate=False,
            reference_descriptors=prepared.reference_descriptors,
            uploaded_voice=prepared.uploaded_voice,
        )

    async def wav(self, text, reference):
        request_id = f"voice-{uuid.uuid4()}"
        try:
            request = await anyio.to_thread.run_sync(partial(self.prepare, text, reference, stream=False))
            try:
                result = await self.client.speech(request, request_id=request_id, response_format="wav")
            except BaseException:
                with anyio.CancelScope(shield=True):
                    await self.client.abort(request_id)
                raise
        except Exception as error:
            raise RuntimeError("Drama3 synthesis failed") from error
        return result.audio_bytes

    async def pcm(self, text, reference):
        try:
            request = await anyio.to_thread.run_sync(partial(self.prepare, text, reference, stream=True))
            request_id = f"voice-{uuid.uuid4()}"
            encoder = SpeechAudioStream(output_sample_rate=OUTPUT_RATE, speed=1.0)
            chunks = self.client.generate(request, request_id=request_id)
            completed = False
            try:
                async for chunk in chunks:
                    if chunk.audio_data is not None and (pcm := encoder.push(chunk)):
                        yield pcm
                completed = True
                if tail := encoder.finish():
                    yield tail
            finally:
                with anyio.CancelScope(shield=True):
                    try:
                        if not completed:
                            await self.client.abort(request_id)
                    finally:
                        await chunks.aclose()
        except Exception as error:
            raise RuntimeError("Drama3 synthesis failed") from error


class PipelineGrokVoiceAdapter(GrokVoiceAdapter):
    def __init__(self, speech, voice_key, reference):
        super().__init__(None, voice_key, reference)
        self.pipeline_speech = speech

    async def play(self, response_id, queue):
        try:
            while (segment := await queue.get()) is not None:
                text, direction = segment
                if direction:
                    text = f"[{direction}] {text}"
                async with aclosing(self.pipeline_speech.pcm(text, self.reference)) as chunks:
                    async for pcm in chunks:
                        async with self.output_lock:
                            if self.response_id != response_id:
                                return
                            self.has_audio = True
                            await self.emit(AudioDelta(response_id, response_id, pcm))
            async with self.output_lock:
                if self.response_id == response_id:
                    await self.emit(TextFinished(response_id, response_id, self.reply_text))
                    if self.has_audio:
                        await self.emit(AudioFinished(response_id, response_id))
                    await self.emit(ResponseFinished(response_id, response_id, self.reply_text,
                                                     self.has_audio, "completed", "stop"))
                    self.response_id = None
        except Exception as error:
            await self.emit(TurnFailure("server_error", "speech_failed", str(error)))


def register_business_voice(app: FastAPI) -> None:
    speech = PipelineSpeech(app)
    voice_key = api_key("XAI_API_KEY")
    reference = json.loads(os.environ["DRAMA3_REFERENCE"])
    deployment = RealtimeDeployment(
        capabilities=CAPABILITIES,
        adapter_factory=lambda: PipelineGrokVoiceAdapter(speech, voice_key, reference),
        max_connections=2,
    )
    app.state.realtime_deployment = deployment
    app.state.realtime_enabled = True
    register_realtime(app)

    async def handle_turn(request):
        def synthesize(text, voice_reference):
            return anyio.from_thread.run(speech.wav, text, voice_reference)

        return await anyio.to_thread.run_sync(
            partial(execute_turn, request, synthesize=synthesize),
        )

    register_voice_routes(
        app,
        lambda: SessionRuntime(app.state.model_name, deployment.capabilities,
                               deployment.adapter_factory, deployment.limits),
        async_turn_handler=handle_turn,
        stream_speech=speech.pcm,
        preview_speech=speech.wav,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Existing Drama3 pipeline YAML")
    parser.add_argument("--model-path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    config = ConfigManager.from_file(args.config, model_path_override=args.model_path).config
    launch_server(
        config, host=args.host, port=args.port,
        allowed_local_media_path=str(REFERENCE_ROOT.resolve()),
        application_setup=register_business_voice,
    )


if __name__ == "__main__":
    main()
