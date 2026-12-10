# Business voice API source snapshot

Saved on December 10, 2026 from the local Demo and the sglang-omni checkout at a488e6cfd66bcfee8b99149425b6d630325b9cd5.

## Included interfaces

- POST /v1/audio/chat processes a text or recorded audio turn and returns the reply.
- POST /v1/audio/chat/stream streams transcript, directed sentences, PCM audio, and completion events.
- WS /v1/realtime runs the Omni realtime session.
- POST /v1/realtime/call negotiates WebRTC with audio and a control DataChannel.

The launcher change adds application_setup to register these routes on the same FastAPI app and reuse the loaded Drama3 client. The example contains the local endpoint implementation, sentence streaming, prompt templates, reference catalogs, browser pages, integration check, and their local Python dependencies. source-manifest.json records the original file hashes. The original workspaces were copied into this snapshot without refactoring.

## Restore prerequisites

Use the matching sglang-omni revision and its Python environment. The additional imported packages are listed in requirements.txt. The implementation uses audioop, which is available with Python 3.12. ASR needs the external Whisper executable and model configured by companion_api.py. Reference catalogs retain their original audio paths, and the corresponding reference recordings must be restored separately.

The Grok Voice adapter grok_voice.py was deployed from the historical temporary checkout /tmp/omni-grok-drama3-1127/sglang_omni/serve/realtime/grok_voice.py. That file is missing from the current local workspace. Recover it from the original GPU disk or another retained copy before launching the full duplex runtime. It must be importable both as grok_voice and sglang_omni.serve.realtime.grok_voice, as required by the saved entry points. Full runtime startup remains unverified in this snapshot.

Set XAI_API_KEY and DRAMA3_REFERENCE in the process environment. DRAMA3_REFERENCE is a JSON object containing the reference path and transcript. The standalone business server also requires DRAMA3_LOCAL_URL. The local settings loader can read an example-local .env file. The snapshot contains the loader and catalogs, with credentials, original conversations, model weights and generated audio excluded from the commit.

After restoring the adapter and reference audio, a same-process launch is available from the repository root.

```bash
export PYTHONPATH="$PWD/examples/business_voice:$PWD:$PYTHONPATH"
python -m realtime.omni_voice --config /path/to/drama3-pipeline.yaml --model-path /path/to/drama3 --host 127.0.0.1 --port 8080
```

The preserved API documentation is in voice-demo-api.md and voice-integration-guide.md. It describes the historical deployment and contains paths and addresses to review when restoring on a new machine. The existing mocked integration entry point is tests/check_business_voice.py. It also requires the recovered Grok Voice adapter.
