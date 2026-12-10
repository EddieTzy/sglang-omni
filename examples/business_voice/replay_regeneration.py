"""Generate a fresh live-chat answer for a recorded user turn; synthesize locally."""
import base64
import fcntl
import io
import json
import os
import re
import secrets
import urllib.error
import wave
from datetime import datetime, timezone
from pathlib import Path

import companion_api as api
import replay_api as replay
from conversation_catalog import source_key
from prompt_templates import load_prompt


def _path(generation_id):
    if not isinstance(generation_id, str) or not re.fullmatch(r'[0-9a-f]{32}', generation_id):
        raise ValueError('无效的新回复编号。')
    return replay.CACHE / 'regenerations' / (generation_id + '.json')


def _public(result):
    fields = ('generation_id', 'source', 'record_id', 'created_at', 'input_text', 'character',
              'history_rounds', 'history_policy', 'history_fingerprint', 'history_record_ids', 'history_sources', 'opening_used', 'llm_calls', 'raw', 'spoken', 'performance', 'prompt_metadata',
              'speaker', 'model', 'response_language', 'scene_speakers', 'tts_input', 'url', 'duration', 'audio_error', 'silent')
    output = {key: result[key] for key in fields if key in result}
    reference = result.get('reference')
    if reference and not result.get('silent'):
        output['reference'] = {key: reference[key] for key in
            ('speaker', 'style', 'label', 'reference', 'transcript', 'duration', 'scene', 'variant')
            if key in reference}
    return output


def _save(result):
    replay.atomic_json(_path(result['generation_id']), result)
    key = source_key(result['source'])
    lock = replay.CACHE / 'locks' / ('regeneration-index-' + key + '.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        path = replay.PUBLIC / 'replays/regenerated' / (key + '.json')
        snapshot = json.loads(path.read_text()) if path.is_file() else {'source': result['source'], 'replies': []}
        latest = {str(item['record_id']): item for item in snapshot['replies']}
        # An audio retry on an older answer must not replace a newer generated answer.
        current = latest.get(str(result['record_id']))
        if not current or current['created_at'] <= result['created_at']:
            latest[str(result['record_id'])] = _public(result)
        replay.atomic_json(path, dict(source=result['source'], response_language=result.get('response_language') or snapshot.get('response_language'), replies=list(latest.values())))


def _store_audio(result, sample):
    with wave.open(io.BytesIO(sample)) as audio:
        duration = audio.getnframes() / audio.getframerate()
        if duration <= 0:
            raise RuntimeError('自部署语音返回空文件。')
    filename = result['generation_id'] + '.wav'
    path = replay.PUBLIC / 'replays/regenerated/audio' / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.' + secrets.token_hex(6) + '.tmp')
    try:
        temp.write_bytes(sample)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    result.update(url='/' + path.relative_to(replay.PUBLIC).as_posix(), duration=round(duration, 2))
    result.pop('audio_error', None)


def _audio_error(error):
    if isinstance(error, urllib.error.HTTPError):
        return f'Drama3 自部署返回 HTTP {error.code}，新回复已保留，可仅重试语音。'
    return 'Drama3 自部署暂时不可用，新回复已保留，可仅重试语音。'


HISTORY_POLICY = 'previous-five-with-opening-v1'


def conversation_context(data, index):
    """Use preceding completed turns only; prefer their saved new answers."""
    snapshot_path = replay.PUBLIC / 'replays/regenerated' / (source_key(data['source']) + '.json')
    snapshot = json.loads(snapshot_path.read_text()) if snapshot_path.is_file() else {'replies': []}
    saved = {str(item['record_id']): item for item in snapshot['replies']}
    rounds = []
    for record in data['records'][:index]:
        if not record['user'].strip():
            continue
        generated = saved.get(str(record['id']))
        if generated and generated.get('input_text') == record['user'].strip():
            answer = generated['raw']
            origin = 'generated'
        else:
            answer = record['text']
            origin = 'original'
        if answer.strip():
            rounds.append(dict(record_id=record['id'], user=record['user'].strip(),
                               assistant=answer.strip(), origin=origin))
    rounds = rounds[-5:]
    history = []
    for item in rounds:
        history.extend([dict(role='user', content=item['user']), dict(role='assistant', content=item['assistant'])])
    opening = next((r['text'] for r in data['records'] if r['type']=='开场白'), '') if len(rounds)<5 else ''
    fingerprint = replay.digest(dict(policy=HISTORY_POLICY, opening=opening, history=history,
                                     record_ids=[item['record_id'] for item in rounds]))
    return dict(history=history, opening=opening, fingerprint=fingerprint,
                record_ids=[item['record_id'] for item in rounds],
                sources=[item['origin'] for item in rounds])


def generate(body, trace):
    if body.get('model', 'drama3-local') != 'drama3-local':
        raise ValueError('新回复当前仅使用 Drama3 自部署。')
    data, index = replay.record_data(body)
    record = data['records'][index]
    text = body.get('text', record['user'])
    if body.get('history_mode') == 'provided':
        context = dict(history=body.get('history', []), opening=None, fingerprint=None, record_ids=[], sources=[])
        history_policy = 'provided'
    else:
        context = conversation_context(data, index)
        history_policy = HISTORY_POLICY
    payload = dict(mode='chat', text=text, history=context['history'],
                   character=body.get('character', data['title']),
                   speaker=body.get('speaker', 'M00A'), style=body.get('style', 'auto'),
                   reference=body.get('reference', 'emotion'), tts_model='drama3')
    if 'opening' in body:
        payload['opening'] = body['opening']
    snapshot_path = replay.PUBLIC / 'replays/regenerated' / (source_key(data['source']) + '.json')
    saved_language = json.loads(snapshot_path.read_text()).get('response_language') if snapshot_path.is_file() else None
    response_language = body.get('response_language') or saved_language
    if response_language:
        payload['response_language'] = response_language
    selected_reference = {}

    def local_backend(actual, reference):
        selected_reference.update(reference)
        config = replay.local_config()
        # The existing process owns this TTS trace and all live-chat validation.
        stage = trace[-1]
        stage['model'] = 'Drama3 self-hosted'
        stage['request'].update(provider='Drama3 self-hosted', model=config['model'])
        return replay.local_speech(actual, reference)

    error = None
    try:
        answer = api.process(payload, trace, synthesize=local_backend, include_actors=True, context_opening=context['opening'])
    except (urllib.error.URLError, OSError, ValueError, RuntimeError, wave.Error, EOFError) as exc:
        chat = next((item for item in trace if item['stage'] == 'chat' and item.get('output')), None)
        tts = next((item for item in trace if item['stage'] == 'tts'), None)
        if not chat or not tts:
            raise
        # Keep the completed LLM answer when only the local synthesizer failed.
        actual = tts['request']['text']
        answer = dict(raw=chat['tavern_reply'], spoken=api.clean_marked(actual), tts_input=actual)
        error = _audio_error(exc)
    chat = next(item for item in trace if item['stage'] == 'chat')
    performance = json.loads(chat['output'])
    result = dict(generation_id=secrets.token_hex(16), source=data['source'], record_id=record['id'],
                  created_at=datetime.now(timezone.utc).isoformat(), input_text=text.strip(),
                  character=str(payload['character'])[:60], history_rounds=chat['context']['rounds'],
                  history_policy=history_policy, history_fingerprint=context['fingerprint'],
                  history_record_ids=context['record_ids'], history_sources=context['sources'],
                  opening_used=chat['context']['opening_used'],
                  llm_calls=sum(item['stage'] in ('chat', 'director') for item in trace),
                  raw=answer['raw'], spoken=answer.get('spoken', ''), performance=performance,
                  prompt_metadata=answer.get('prompt_metadata', load_prompt('chat').metadata),
                  speaker=payload['speaker'], model='drama3-local', response_language=response_language, scene_speakers=True, tts_input=answer.get('tts_input', ''),
                  reference=selected_reference, silent=answer.get('silent', False), trace=list(trace))
    if 'audio' in answer:
        _store_audio(result, base64.b64decode(answer['audio']))
    if error:
        result['audio_error'] = error
    _save(result)
    return _public(result)


def audio(body, trace):
    if body.get('model', 'drama3-local') != 'drama3-local':
        raise ValueError('新回复当前仅使用 Drama3 自部署。')
    path = _path(body.get('generation_id'))
    if not path.is_file():
        raise ValueError('找不到已生成的新回复。')
    lock_path = path.with_suffix('.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = json.loads(path.read_text())
        if result.get('url') and (replay.PUBLIC / result['url'].lstrip('/')).is_file():
            return dict(_public(result), cached=True)
        if result.get('silent') or not result.get('tts_input'):
            raise ValueError('这版回复没有可朗读台词。')
        reference = result.get('reference')
        if not reference:
            raise ValueError('缺少这版回复使用的参考音频。')
        with api.traced(trace, 'tts', 'Drama3 self-hosted', dict(text=result['tts_input'], speaker=result['speaker'])):
            sample = replay.local_speech(result['tts_input'], reference)
        _store_audio(result, sample)
        _save(result)
        return dict(_public(result), cached=False)
