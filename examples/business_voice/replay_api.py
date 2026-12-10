"""Recorded-conversation direction and per-segment synthesis, with disk caching."""
import base64
import hashlib
import io
import json
import os
import re
import secrets
import wave
import fcntl
import urllib.request
from pathlib import Path
from conversation_catalog import load_conversations, source_key
from prompt_templates import load_prompt
from performance_annotations import validate_local_dialogue

APP = Path(__file__).resolve().parent
PUBLIC = APP / 'public'
CACHE = APP / '.replay-cache'
VERSION = 1
ANNOTATION_VERSION = 3
MODELS = {'s2.1-pro-free', 'drama3', 'elevenlabs', 'drama3-local'}
FISH_DRAMA3_MODEL = 'drama-3'
ENGLISH_REPLAY_MODEL = 'drama3-local-en'
SCENE_REPLAY_MODEL = 'drama3-local-scene'



def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + secrets.token_hex(6) + '.tmp')
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def local_config():
    from local_settings import load_local_env
    load_local_env()
    return dict(url=os.environ.get('DRAMA3_LOCAL_URL', '').rstrip('/'),
                model=os.environ.get('DRAMA3_LOCAL_MODEL', 'fishaudio/drama-3'),
                version=os.environ.get('DRAMA3_LOCAL_VERSION', 'default'))


def audio_key(model, actual, speaker, reference, *, legacy=False):
    parameters = dict(version=VERSION, model=model, text=actual, speaker=speaker, reference=reference)
    if model == 'drama3-local':
        parameters['deployment'] = local_config()
    if model == 'drama3' and not legacy:
        parameters['upstream_model'] = FISH_DRAMA3_MODEL
    return digest(parameters)


def local_speech(actual, reference, *, url=None, server_reference=False):
    config = local_config()
    transport = url or os.environ.get('DRAMA3_TRANSPORT_URL')
    if transport:
        config['url'] = transport.rstrip('/')
    if not config['url']:
        raise ValueError('请在 .env 中配置 DRAMA3_LOCAL_URL。')
    path = PUBLIC / reference['reference'].lstrip('/')
    source = (dict(audio_path=reference['reference']) if server_reference else
              dict(data=base64.b64encode(path.read_bytes()).decode(), media_type='audio/wav'))
    payload = dict(input=actual, model=config['model'], response_format='wav', stream=False,
                   references=[dict(source, text=reference['transcript'])])
    request = urllib.request.Request(config['url'] + '/v1/audio/speech',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        sample = response.read()
    # Validate an independently playable WAV before caching it locally.
    with wave.open(io.BytesIO(sample)) as wav:
        if not wav.getnframes():
            raise RuntimeError('B200 返回空音频。')
    return sample


def record_data(body):
    data = load_conversations(PUBLIC).get(body.get('source'))
    if data is None:
        raise ValueError('未知会话，请刷新页面后重试。')
    index = next((i for i, r in enumerate(data['records']) if str(r['id']) == str(body.get('record_id'))), None)
    if index is None:
        raise ValueError('找不到这轮会话。')
    return data, index


def reference_info(reference):
    return {key: reference[key] for key in
            ('speaker', 'style', 'label', 'reference', 'transcript', 'duration', 'scene', 'variant', 'language')
            if key in reference}


def english_references():
    from companion_api import BANK
    catalog = BANK.with_name('tts-english.json')
    if not catalog.is_file():
        return {}
    return {(entry['speaker'], entry['style']): entry for entry in json.loads(catalog.read_text())}


def english_defaults():
    return {speaker: ref for (speaker, style), ref in english_references().items() if style == 'en-default'}


def scene_replay_catalogs():
    directory = PUBLIC / 'replays' / 'comparison'
    paths = [directory / 'cooper-context-references.json',
             *sorted((directory / 'context-references').glob('*.json'))]
    return [json.loads(path.read_text()) for path in paths if path.is_file()]


def scene_replay_styles():
    return {(data['source'], key): style for data in scene_replay_catalogs()
            for key, style in data['styles'].items() if style.startswith('en-')}


def scene_replay_selections():
    return {(data['source'], key): selection for data in scene_replay_catalogs()
            for key, selection in data.get('decisions', {}).items()}


def english_replay_baseline(take):
    return take['model'] == 'drama3-local' and (take.get('reference') or {}).get('style') == 'default'


def english_reference_baseline(take):
    style = (take.get('reference') or {}).get('style')
    return (take.get('model') == 'drama3-local' and take.get('speaker') in ('M00A', 'F00A')
            and isinstance(style, str) and not style.startswith('en-'))


def english_scene_selection(baseline, source, record_id, *, styles=None, selections=None):
    original = baseline['reference']
    if original['style'] != 'default':
        style = 'en-' + original['style']
        return style, dict(method='original-emotion', style=style,
            speaker=baseline['speaker'], baseline_url=baseline['url'],
            original_style=original['style'], original_label=original.get('label', original['style']),
            reason='沿用原片段情绪，选择同音色的对应英文情绪参考。')
    key = (source, f"{record_id}:{baseline['segment_id']}")
    return ((scene_replay_styles() if styles is None else styles).get(key),
            (scene_replay_selections() if selections is None else selections).get(key))


def english_replay_key(baseline, reference, *, model=ENGLISH_REPLAY_MODEL):
    return audio_key(model, baseline['tts_input'], baseline['speaker'], reference)


def english_replay_take(baseline, reference, *, publish=True, model=ENGLISH_REPLAY_MODEL,
                        server_reference=False):
    if not english_reference_baseline(baseline) or reference['speaker'] != baseline['speaker']:
        raise ValueError('找不到同音色的自部署原版。')
    key = english_replay_key(baseline, reference, model=model)
    lock_path = CACHE / 'locks' / (key + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path = PUBLIC / 'replays' / 'audio' / (key + '.wav')
    meta_path = CACHE / 'audio' / (key + '.json')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = wav_path.is_file() and meta_path.is_file()
        if cached:
            result = json.loads(meta_path.read_text())
        else:
            local_config()
            options = dict(url=os.environ.get('DRAMA3_PREVIEW_URL'))
            if server_reference:
                options['server_reference'] = True
            sample = local_speech(baseline['tts_input'], reference, **options)
            result = save_audio_take(wav_path, meta_path, sample, speaker=baseline['speaker'],
                                     actor=baseline.get('actor'), model=model,
                                     tts_input=baseline['tts_input'], reference=reference_info(reference))
    if publish:
        publish_cache()
    return dict(result, cached=cached, segment_id=baseline['segment_id'], baseline_url=baseline['url'])


def english_replay_from_request(body):
    data, index = record_data(body)
    record_id = str(data['records'][index]['id'])
    cache = PUBLIC / 'replays' / 'caches' / (source_key(data['source']) + '.json')
    if not cache.is_file():
        raise ValueError('找不到原版音频，请重新载入会话。')
    published = json.loads(cache.read_text())
    baseline = next((take for plan in published['plans'] if str(plan['record_id']) == record_id
                     for take in plan['takes'] if english_reference_baseline(take)
                     and take['segment_id'] == body.get('segment_id')
                     and take['url'] == body.get('baseline_url')), None)
    if baseline is None:
        raise ValueError('找不到对应的自部署原版，请重新载入会话。')
    model = body['model']
    scene_style, selection = english_scene_selection(baseline, data['source'], record_id)
    style = 'en-default' if model == ENGLISH_REPLAY_MODEL else scene_style
    reference = english_references().get((baseline['speaker'], style))
    if reference is None:
        raise ValueError('找不到该台词对应的参考音频。')
    result = english_replay_take(baseline, reference, model=model)
    if model == SCENE_REPLAY_MODEL:
        result['selection'] = selection
    return result


def preview_input(body):
    """Resolve a preview's reference from the existing emotion bank."""
    from companion_api import BANK
    if not isinstance(body, dict):
        raise ValueError('请求格式无效。')
    text, speaker, style = (body.get(key) for key in ('text', 'speaker', 'style'))
    if not isinstance(text, str) or not text.strip() or len(text) > 1800:
        raise ValueError('请输入 1 至 1800 字的合成文本。')
    if speaker not in ('M00A', 'F00A') or not isinstance(style, str):
        raise ValueError('请选择音色和情绪参考。')
    catalog = BANK
    if style.startswith('en-'):
        catalog = BANK.with_name('tts-english.json')
    elif style.startswith('zh-'):
        catalog = BANK.with_name('tts-zh-levels.json')
    reference = next((entry for entry in json.loads(catalog.read_text())
                      if entry['speaker'] == speaker and entry['style'] == style), None)
    if reference is None:
        raise ValueError('找不到所选的情绪参考。')
    return text, reference


def tts_text(segment, reference):
    tagged = segment.get('tagged_dialogue', segment['text'])
    validate_local_dialogue(segment['text'], tagged)
    cue = segment['direction'] or reference['control']
    return (f'[{cue}] ' if cue else '') + tagged


def validate_assignments(assignments, lines, styles):
    if not isinstance(assignments, list) or len(assignments) != len(lines):
        raise ValueError('导演未覆盖全部台词，请重试。')
    result = []
    for i, (a, line) in enumerate(zip(assignments, lines)):
        if not isinstance(a, dict) or type(a.get('line')) is not int or a['line'] != i:
            raise ValueError('导演改变了台词顺序，请重试。')
        if a.get('speaker') not in ('M00A', 'F00A') or a.get('kind') not in ('speech', 'message') or a.get('style') not in styles:
            raise ValueError('导演返回了未知音色、类型或情绪。')
        for field, limit in [('actor', 80), ('direction', 160), ('evidence', 320)]:
            value = a.get(field)
            if not isinstance(value, str) or len(value) > limit or (field == 'actor' and not value.strip()):
                raise ValueError('导演返回的角色或表演描述无效。')
        if any(c in a['direction'] for c in '[]<>\n\r'):
            raise ValueError('导演指令格式无效。')
        tags = validate_local_dialogue(line, a.get('tagged_dialogue'))
        if a['kind'] == 'message' and tags:
            raise ValueError('短信不得添加朗读动作。')
        # Source dialogue remains separate from its insertion-only performance copy.
        result.append(dict(a, text=line, id=i, local_tags=tags))
    return result


def record_lines(record):
    # Imported comparison clips may cover several lines; preserve the exact clip boundary.
    if record.get('audio_segments') is not None:
        return [segment['text'] for segment in record['audio_segments']]
    return [line.strip() for line in record['speech'].splitlines() if line.strip()]


def plan(body, trace):
    import companion_api as api
    data, index = record_data(body)
    record = data['records'][index]
    bank = json.loads(api.BANK.read_text())
    styles = {r['style']: r['label'] for r in bank if r['speaker'] == 'M00A'}
    lines = record_lines(record)
    context = data['records'][max(0, index - 2):index]
    request = dict(original=record['text'], user_turn=record['user'],
                   context=[dict(user=r['user'], scene=r['text']) for r in context],
                   lines=[dict(line=i, text=t) for i, t in enumerate(lines)], reference_styles=styles)
    prompt_spec = load_prompt('replay')
    director_prompt = prompt_spec.text
    plan_id = digest(dict(version=VERSION, prompt=director_prompt, llm=api.LLM_NAME,
                          source=data['source'], record_id=record['id'], request=request))
    path = CACHE / 'plans' / (plan_id + '.json')
    if path.is_file():
        return dict(json.loads(path.read_text()), cached=True)
    segments = []
    if lines:
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['assignments'], 'properties': {
            'assignments': {'type': 'array', 'minItems': len(lines), 'maxItems': len(lines), 'items': {
                'type': 'object', 'additionalProperties': False,
                'required': ['line', 'actor', 'speaker', 'kind', 'style', 'direction', 'evidence', 'tagged_dialogue'],
                'properties': {'line': {'type': 'integer'}, 'actor': {'type': 'string'},
                    'speaker': {'type': 'string', 'enum': ['M00A', 'F00A']},
                    'kind': {'type': 'string', 'enum': ['speech', 'message']},
                    'style': {'type': 'string', 'enum': list(styles)},
                    'direction': {'type': 'string'}, 'evidence': {'type': 'string'},
                    'tagged_dialogue': {'type': 'string'}}}}}}
        messages = [{'role': 'system', 'content': director_prompt}, {'role': 'user', 'content': json.dumps(request, ensure_ascii=False)}]
        for attempt in range(2):
            raw = api.llm(messages, trace, 'director', schema, max_tokens=8192, prompt_metadata=prompt_spec.metadata)
            try:
                segments = validate_assignments(json.loads(raw).get('assignments'), lines, styles)
                break
            except (ValueError, AttributeError) as exc:
                if attempt:
                    raise ValueError('会话导演结果校验失败：' + str(exc)) from exc
                messages.append({'role': 'user', 'content': 'Invalid metadata: '+str(exc)+'. Return all numbered assignments again.'})
    output = dict(plan_id=plan_id, source=data['source'], record_id=record['id'],
                  annotation_version=ANNOTATION_VERSION, prompt_metadata=prompt_spec.metadata, segments=segments)
    atomic_json(path, output)
    return dict(output, cached=False)


def publish_cache():
    """Publish existing replay assets only; never calls a director or synthesizer."""
    import companion_api as api
    conversations = load_conversations(PUBLIC)
    records = {(source, str(r['id'])): r for source, data in conversations.items() for r in data['records']}
    bank = json.loads(api.BANK.read_text())
    candidates = {}
    current_prompt = load_prompt('replay').metadata
    references = english_references()
    scene_styles = scene_replay_styles()
    scene_selections = scene_replay_selections()
    def priority(item):
        meta = item.get('prompt_metadata', {})
        return (meta.get('sha256') == current_prompt['sha256'] and meta.get('version') == current_prompt['version'], item.get('annotation_version', 1))
    for path in sorted((CACHE / 'plans').glob('*.json'), key=lambda p: p.stat().st_mtime):
        try:
            item = json.loads(path.read_text())
            record = records.get((item.get('source'), str(item.get('record_id'))))
            if not record:
                continue
            if [s['text'] for s in item['segments']] != record_lines(record):
                continue
            takes = []
            for segment in item['segments']:
                if segment['kind'] != 'speech':
                    continue
                for reference in bank:
                    if reference['style'] != segment['style']:
                        continue
                    actual = tts_text(segment, reference)
                    for model in MODELS:
                        key = audio_key(model, actual, reference['speaker'], reference)
                        meta = CACHE / 'audio' / (key + '.json')
                        wav = PUBLIC / 'replays' / 'audio' / (key + '.wav')
                        if model == 'drama3' and not (meta.is_file() and wav.is_file()):
                            key = audio_key(model, actual, reference['speaker'], reference, legacy=True)
                            meta = CACHE / 'audio' / (key + '.json')
                            wav = PUBLIC / 'replays' / 'audio' / (key + '.wav')
                        if meta.is_file() and wav.is_file():
                            take = json.loads(meta.read_text())
                            takes.append(dict(take, segment_id=segment['id'], cached=True, model=model,
                                              speaker=reference['speaker'],
                                              reference=reference_info(reference) if model in ('drama3', 'drama3-local', 's2.1-pro-free') else None))
            key = (item['source'], str(item['record_id']))
            candidates.setdefault(key, []).append(dict(item, takes=takes))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    plans = {}
    for key, versions in candidates.items():
        current, *older = sorted(reversed(versions), key=priority, reverse=True)
        available = {(take['segment_id'], take['model'], take['speaker']): take for take in current['takes']}
        spoken = {segment['id']: segment['text'] for segment in current['segments'] if segment['kind'] == 'speech'}
        for version in older:
            previous = {segment['id']: segment['text'] for segment in version['segments']}
            for take in version['takes']:
                segment_id = take['segment_id']
                slot = (segment_id, take['model'], take['speaker'])
                if segment_id in spoken and spoken[segment_id] == previous.get(segment_id) and slot not in available:
                    available[slot] = dict(take, historical_plan=True)
        takes = list(available.values())
        for baseline in available.values():
            if not english_reference_baseline(baseline):
                continue
            style, selection = english_scene_selection(baseline, key[0], key[1],
                                                       styles=scene_styles, selections=scene_selections)
            for model, ref_style in ((ENGLISH_REPLAY_MODEL, 'en-default'), (SCENE_REPLAY_MODEL, style)):
                ref = references.get((baseline['speaker'], ref_style))
                if not ref:
                    continue
                if model == SCENE_REPLAY_MODEL:
                    baseline['scene_reference'] = reference_info(ref)
                    if selection:
                        baseline['scene_selection'] = selection
                variant_key = english_replay_key(baseline, ref, model=model)
                meta = CACHE / 'audio' / (variant_key + '.json')
                wav = PUBLIC / 'replays' / 'audio' / (variant_key + '.wav')
                if meta.is_file() and wav.is_file():
                    variant = json.loads(meta.read_text())
                    take = dict(variant, segment_id=baseline['segment_id'], cached=True,
                                baseline_url=baseline['url'])
                    if model == SCENE_REPLAY_MODEL and baseline.get('scene_selection'):
                        take['selection'] = baseline['scene_selection']
                    takes.append(take)
        plans[key] = dict(current, takes=takes)
    snapshots = {}
    for source in conversations:
        result = dict(source=source, plans=[plan for (s, _), plan in plans.items() if s == source])
        atomic_json(PUBLIC / 'replays' / 'caches' / (source_key(source) + '.json'), result)
        snapshots[source] = result
    legacy_source = json.loads((PUBLIC / 'conversation.json').read_text())['source']
    result = snapshots[legacy_source]
    atomic_json(PUBLIC / 'replays' / 'cache.json', result)
    return result


def take(body, trace, publish=True):
    import companion_api as api
    if body.get('model') in (ENGLISH_REPLAY_MODEL, SCENE_REPLAY_MODEL):
        return english_replay_from_request(body)
    plan_id, segment_id = body.get('plan_id'), body.get('segment_id')
    if not isinstance(plan_id, str) or len(plan_id) != 64 or any(c not in '0123456789abcdef' for c in plan_id):
        raise ValueError('无效的会话导演编号。')
    path = CACHE / 'plans' / (plan_id + '.json')
    if not path.is_file():
        raise ValueError('请先为本轮生成导演方案。')
    output = json.loads(path.read_text())
    if type(segment_id) is not int or not 0 <= segment_id < len(output['segments']):
        raise ValueError('无效的台词编号。')
    segment = output['segments'][segment_id]
    if segment['kind'] != 'speech':
        raise ValueError('短信不参与语音播放。')
    model = body.get('model', 's2.1-pro-free')
    if model not in MODELS:
        raise ValueError('未知 TTS 模型。')
    # Optional correction of a director's gender/voice attribution.
    speaker = body.get('speaker', segment['speaker'])
    if speaker not in ('M00A', 'F00A'):
        raise ValueError('未知音色。')
    bank = json.loads(api.BANK.read_text())
    reference = next(r for r in bank if r['speaker'] == speaker and r['style'] == segment['style'])
    actual = tts_text(segment, reference)
    key = audio_key(model, actual, speaker, reference)
    lock_path = CACHE / 'locks' / (key + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wav_path = PUBLIC / 'replays' / 'audio' / (key + '.wav')
        meta_path = CACHE / 'audio' / (key + '.json')
        if wav_path.is_file() and meta_path.is_file():
            if publish:
                publish_cache()
            return dict(json.loads(meta_path.read_text()), cached=True,
                        reference=reference_info(reference) if model != 'elevenlabs' else None)
        if model == 'drama3-local':
            with api.traced(trace, 'tts', 'Drama3 自部署', dict(text=actual, speaker=speaker)):
                sample = local_speech(actual, reference)
        elif model == 'elevenlabs':
            generated = api.synth_eleven(actual, speaker, reference['voice_id'], trace)
            sample = base64.b64decode(generated['audio'])
        else:
            upstream_model = FISH_DRAMA3_MODEL if model == 'drama3' else model
            with api.traced(trace, 'tts', 'fishaudio/' + upstream_model, dict(text=actual, speaker=speaker,
                            reference=reference['reference'])) as item:
                sample = api.fish_speech(actual, reference, model=upstream_model)
                item['reference'] = dict(speaker=speaker, label=reference['label'])
        extra = {}
        if model == 'drama3':
            extra['upstream_model'] = FISH_DRAMA3_MODEL
        result = save_audio_take(wav_path, meta_path, sample, speaker=speaker, actor=segment['actor'],
                                 model=model, tts_input=actual,
                                 reference=reference_info(reference) if model != 'elevenlabs' else None, **extra)
        if publish:
            publish_cache()
        return dict(result, cached=False)


def save_audio_take(wav_path, meta_path, sample, **metadata):
    with wave.open(io.BytesIO(sample)) as wav:
        duration = wav.getnframes() / wav.getframerate()
        if duration <= 0:
            raise RuntimeError('合成返回空音频。')
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    temp = wav_path.with_suffix('.' + secrets.token_hex(6) + '.tmp')
    try:
        temp.write_bytes(sample)
        os.replace(temp, wav_path)
    finally:
        temp.unlink(missing_ok=True)
    result = dict(url='/' + wav_path.relative_to(PUBLIC).as_posix(), duration=round(duration, 2), **metadata)
    atomic_json(meta_path, result)
    return result
