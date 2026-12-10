"""Generate one directed half-duplex reply and stream each sentence to Drama3."""
import asyncio
import audioop
import base64
import io
import json
import time
import wave
from contextlib import aclosing

import httpx

from companion_api import CHAT_REPLY_SCOPE, LLM_NAME, api_key, fish_speech, transcribe
from replay_api import local_config
from realtime.performance import SegmentReader, director_prompt, prepare_plan, response_schema


HALF_DUPLEX_DIRECTION = (
    "Use one spoken sentence per segment. Keep the first sentence immediately useful, "
    "and finish the full requested reply across the segments. Preserve the user's explicit wording "
    "and sentence boundaries when reading supplied text. For each sentence independently, select "
    "the closest available reference style for how it should sound. Reuse the style while the "
    "delivery stays consistent, and change it when the emotional intent changes. Infer the shift "
    "from the story or dialogue even when the source has no explicit emotion labels. "
    "Use direction for a concrete, audible delivery choice such as pace, tension, softness, "
    "or where to pause. Add inline tags sparingly when a specific audible action or emphasis "
    "belongs at that position. Preserve the spoken words exactly when adding marks."
)


async def stream_turn(request, *, started=None, stream_speech=None):
    if started is None:
        started = time.monotonic()
    elapsed = lambda: round((time.monotonic() - started) * 1000, 1)
    outgoing = asyncio.Queue(maxsize=24)
    sentences = asyncio.Queue(maxsize=12)
    timing = {}
    audio_failed = False

    async def write(event, **values):
        await outgoing.put(dict(type=event, **values))

    provider = request.tts_backend
    async def generate():
        if provider == "drama3":
            api_key("FISH_API_KEY")
        text = request.text
        if request.audio_wav is not None:
            result = await asyncio.to_thread(transcribe, base64.b64decode(request.audio_wav, validate=True),
                                             request.language, [])
            text = result['text'].strip()
            timing['asr_ms'] = elapsed()
            await write('transcript', text=text)
        if not text:
            raise ValueError('未识别到对白，请再试一次。')
        settings = json.dumps(dict(role_description=request.character, speaker=request.speaker,
                                   requested_reference='auto', reference='emotion'))
        prompt, _ = director_prompt(settings)
        prompt += '\n' + CHAT_REPLY_SCOPE + '\n' + HALF_DUPLEX_DIRECTION
        messages = [dict(role='system', content=prompt)]
        messages.extend(dict(role=item['role'], content=item['content']) for item in request.history
                        if item.get('role') in ('user', 'assistant') and item.get('content'))
        messages.append(dict(role='user', content=text))
        payload = dict(model=LLM_NAME, temperature=.35, max_tokens=2048, reasoning_effort='none',
                       messages=messages, response_format=response_schema(), stream=True)
        reader = SegmentReader()
        async with httpx.AsyncClient(timeout=100) as client:
            llm_started = time.monotonic()
            async with client.stream('POST', 'https://api.x.ai/v1/chat/completions',
                                     headers={'Authorization': 'Bearer ' + api_key('XAI_API_KEY')},
                                     json=payload) as response:
                response.raise_for_status()
                finished = None
                async for line in response.aiter_lines():
                    if not line.startswith('data:'):
                        continue
                    data = line[5:].strip()
                    if data == '[DONE]':
                        break
                    choices = json.loads(data).get('choices') or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finished = choice.get('finish_reason') or finished
                    delta = choice.get('delta', {}).get('content') or ''
                    for segment in reader.feed(delta):
                        plan = prepare_plan(segment, settings, {})
                        if plan['silent']:
                            continue
                        if 'first_sentence_ms' not in timing:
                            timing['first_sentence_ms'] = elapsed()
                            timing['llm_to_first_sentence_ms'] = round((time.monotonic() - llm_started) * 1000, 1)
                        plan['sentence_id'] = reader.count
                        await write('sentence', sentence_id=plan['sentence_id'], text=plan['spoken'],
                                    style=plan['label'], reference=plan['reference'],
                                    direction=plan['direction'], tts_input=plan['tts_input'],
                                    tagged_dialogue=plan['tagged_dialogue'])
                        await sentences.put(plan)
                if finished != 'stop':
                    raise ValueError('本轮回复未完整结束。')
                reader.finish()
        timing['llm_done_ms'] = elapsed()
        await sentences.put(None)

    async def synthesize():
        nonlocal audio_failed
        cfg = local_config()
        async with httpx.AsyncClient(timeout=90) as client:
            while (plan := await sentences.get()) is not None:
                if audio_failed:
                    continue
                ref = plan['reference']
                payload = dict(model=cfg['model'], input=plan['tts_input'], stream=True, response_format='pcm',
                               references=[dict(audio_path=ref['reference'], text=ref['transcript'])])
                sentence_id = plan['sentence_id']

                async def emit_pcm(pcm):
                    if pcm:
                        if 'first_pcm_ms' not in timing:
                            timing['first_pcm_ms'] = elapsed()
                            timing['tts_to_first_pcm_ms'] = round((time.monotonic() - tts_started) * 1000, 1)
                        await write('pcm', sentence_id=sentence_id, data=base64.b64encode(pcm).decode('ascii'))

                try:
                    tts_started = time.monotonic()
                    if provider == 'drama3':
                        wav = await asyncio.to_thread(fish_speech, plan['tts_input'], ref)
                        with wave.open(io.BytesIO(wav)) as audio:
                            pcm, _ = audioop.ratecv(audio.readframes(audio.getnframes()), 2, 1,
                                                     audio.getframerate(), 24000, None)
                        for offset in range(0, len(pcm), 8192):
                            await emit_pcm(pcm[offset:offset+8192])
                        continue
                    if stream_speech is not None:
                        async with aclosing(stream_speech(plan['tts_input'], ref)) as chunks:
                            async for pcm in chunks:
                                await emit_pcm(pcm)
                        continue
                    async with client.stream('POST', cfg['url'] + '/v1/audio/speech', json=payload) as response:
                        response.raise_for_status()
                        sample_rate = int(response.headers['X-Sample-Rate'])
                        state, carry = None, b''
                        async for chunk in response.aiter_bytes():
                            packet = carry + chunk
                            end = len(packet) & ~1
                            carry = packet[end:]
                            if end:
                                pcm, state = audioop.ratecv(packet[:end], 2, 1, sample_rate, 24000, state)
                                await emit_pcm(pcm)
                except (httpx.HTTPError, OSError, RuntimeError, wave.Error, EOFError, KeyError, ValueError):
                    audio_failed = True

    async def run():
        tasks = [asyncio.create_task(generate()), asyncio.create_task(synthesize())]
        try:
            await asyncio.gather(*tasks)
            await write('done', server_timing={**timing, 'total_ms': elapsed()},
                        audio_error='speech_unavailable' if audio_failed else None)
        except Exception as error:
            await write('error', message=str(error) if isinstance(error, ValueError) else '语音服务暂不可用。')
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        await outgoing.put(None)

    worker = asyncio.create_task(run())
    try:
        while (event := await outgoing.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + '\n'
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
