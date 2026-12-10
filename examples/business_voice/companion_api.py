"""HTTP adapter for the half-duplex demo."""
import base64
import msgpack
import shutil
import secrets
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree
from request_policy import allowed_request
from prompt_templates import load_prompt
from performance_annotations import validate_local_dialogue

APP = Path(__file__).resolve().parent
PUBLIC = APP/'public'
BANK = PUBLIC/'references/half_duplex/scenes/active.json'
SLOT = threading.BoundedSemaphore(1)
PAIRS = set('whisper emphasis soft fast slow stress forceful french spanish german japanese chinese korean italian english'.split())
BRACKETS = re.compile(r'\[[^\[\]<>\n]{1,180}\]')
PAIR_MARK = re.compile(r'</?(?:' + '|'.join(sorted(PAIRS)) + r')>')
STAGE = re.compile(r'\*[^*]*\*',re.S)

def reply_json(handler, code, data):
    body=json.dumps(data,ensure_ascii=False).encode()
    handler.send_response(code)
    handler.send_header('Content-Type','application/json; charset=utf-8')
    handler.send_header('Cache-Control','no-store')
    handler.send_header('Content-Length',str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)

def api_key(name):
    from local_settings import load_local_env
    load_local_env()
    value = os.environ.get(name, '').strip()
    if not value:
        raise ValueError(f'本机未配置 {name}，请重新启动并在终端输入。')
    return value


def fish_speech(text, reference, model="drama-3"):
    path = PUBLIC / reference['reference'].lstrip('/')
    payload = {
        'text': text,
        'references': [{'audio': path.read_bytes(), 'text': reference['transcript']}],
        'format': 'pcm',
        'sample_rate': 44100,
    }
    request = urllib.request.Request(
        'https://api.fish.audio/v1/tts',
        data=msgpack.packb(payload, use_bin_type=True),
        headers={'Authorization': 'Bearer ' + api_key('FISH_API_KEY'),
                 'Content-Type': 'application/msgpack', 'model': model},
    )
    with urllib.request.urlopen(request, timeout=150) as response:
        pcm = response.read()
        if response.headers.get_content_type() in ('application/json', 'text/html') or not pcm or len(pcm) % 2:
            raise RuntimeError('Fish Audio 返回的 PCM 音频无效。')
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as audio:
        audio.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
        audio.writeframes(pcm)
    return buf.getvalue()

LLM_NAME = 'grok-4.3'
TTS_MODEL = 'fishaudio/drama-3'
ASR_WEIGHTS = 'ggml-base.bin'
DEFAULT_OPENING = '你来啦。今天想和我聊点什么？'
HISTORY_ROUNDS = 10
CHAT_REPLY_SCOPE = (
    "Match the user's requested scope. For a story, start telling it immediately. "
    "Tell the whole story in spoken dialogue in this reply: introduce a situation, "
    "give the protagonist a problem and a choice, and show the outcome with a concrete ending. "
    "For a short Chinese story without a specified length, aim for 150 to 220 characters. "
    "Honor explicit length requests and leave the story open only when the user requests that."
)



@contextmanager
def traced(trace, stage, model, request):
    item = dict(stage=stage, model=model, request=request)
    trace.append(item)
    began = time.monotonic()
    try:
        yield item
    except Exception:
        item['failed'] = True
        raise
    finally:
        item['seconds'] = round(time.monotonic() - began, 2)


def llm(messages, trace, stage, schema=None, max_tokens=2048, prompt_metadata=None):
    params=dict(model=LLM_NAME,messages=messages,temperature=0.35,max_tokens=max_tokens)
    if stage == 'chat':
        params['reasoning_effort'] = 'none'
    if schema:
        params['response_format']={'type':'json_schema','json_schema':{'name':'performance','schema':schema}}
    request_info = {**params, 'messages':list(messages)}
    if prompt_metadata:
        request_info['prompt_metadata'] = prompt_metadata
    with traced(trace, stage, LLM_NAME, request_info) as item:
        request = urllib.request.Request(
            'https://api.x.ai/v1/chat/completions',
            data=json.dumps(params).encode(),
            headers={'Authorization': 'Bearer ' + api_key('XAI_API_KEY'),
                     'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(request, timeout=100) as response:
            completion = json.load(response)
        item['model'] = completion['model']
        result = completion['choices'][0]
        item['output'] = result['message']['content'].strip()
        if result['finish_reason'] == 'length':
            raise ValueError('回复过长，请缩短输入后重试。')
        return item['output']


def clean_marked(text):
    text=re.sub(r'<\|phoneme_start\|>([A-Za-zÀ-ž0-9 ˈˌ.:-]{1,150})<\|phoneme_end\|>',r'\1',text)
    if '<|' in text or '|>' in text or '*' in text:
        raise ValueError('对白含未处理的角色标记。')
    bare=BRACKETS.sub('',text)
    if '[' in bare or ']' in bare:
        raise ValueError('方括号指令不完整。')
    try:
        tree=ElementTree.fromstring('<line>'+bare.replace('&','&amp;')+'</line>')
    except ElementTree.ParseError as exc:
        raise ValueError('成对标签没有正确闭合。') from exc
    if any(node.tag not in PAIRS or node.attrib for node in list(tree.iter())[1:]):
        raise ValueError('含未支持的成对标签。')
    return ''.join(tree.itertext()).strip()

def normalize_scene_tags(text):
    # Some outputs Markdown-escape the angle brackets of delivery instructions.
    return re.sub(r'\\(?=</?(?:' + '|'.join(sorted(PAIRS)) + r')>)', '', text)


def characters(text):
    return ''.join(c.casefold() for c in text if c.isalnum())

ELEVEN_MODEL = 'eleven_v4'
COMPARE_SLOT = threading.BoundedSemaphore(1)
RECENT_COMPARISONS = {}


ELEVEN_TAGS = {'soft':'softly', 'whisper':'whispers', 'emphasis':'with emphasis',
              'stress':'with emphasis', 'forceful':'forcefully', 'slow':'slowly', 'fast':'quickly'}


def eleven_text(actual):
    # ElevenLabs accepts inline audio tags. Its cloned voice ID supplies the timbre.
    text = PAIR_MARK.sub(lambda m: ('[' + ELEVEN_TAGS[m[0][1:-1]] + '] ')
                         if m[0][1:-1] in ELEVEN_TAGS else '', actual)
    if '<|' in text:
        raise ValueError('ElevenLabs 对照需要可朗读的原词，当前输入含 Drama3 专用音素。')
    return text


def synth_eleven(actual, speaker, voice, trace):
    text = eleven_text(actual)
    payload = dict(model_id=ELEVEN_MODEL, text=text)
    request_info = dict(**payload, voice_id=voice, output_format='pcm_24000')
    with traced(trace, 'elevenlabs', ELEVEN_MODEL, request_info) as item:
        item['speaker'] = speaker
        key = api_key('ELEVENLABS_API_KEY')
        url = f'https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=pcm_24000'
        request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                    headers={'xi-api-key':key, 'Content-Type':'application/json'})
        with urllib.request.urlopen(request, timeout=45) as res:
            pcm = res.read()
            if not pcm or len(pcm)%2 or res.headers.get_content_type() not in ('audio/pcm','application/octet-stream'):
                raise RuntimeError('ElevenLabs 返回的音频格式异常。')
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as audio:
            audio.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            audio.writeframes(pcm)
        duration = round(len(pcm)/48000, 2)
        item['output'] = dict(format='WAV', seconds=duration, sample_rate=24000, channels=1)
        return dict(audio=base64.b64encode(buf.getvalue()).decode(), duration=duration, tts_input=text)


def process(body, trace, *, synthesize=None, include_actors=False, context_opening=None):
    if not isinstance(body,dict): raise ValueError('请求应为对象。')
    text=body.get('text','')
    if not isinstance(text,str) or not 1<=len(text.strip())<=1800: raise ValueError('请输入 1 至 1800 字。')
    model = body.get('tts_model','drama3-local')
    compare = body.get('compare_elevenlabs', False)
    if model not in ('drama3','drama3-local','elevenlabs') or type(compare) is not bool:
        raise ValueError('TTS 模型或对照选项无效。')
    mode=body.get('mode','chat')
    speaker=body.get('speaker','F00A')
    entries={r['style']:r for r in json.loads(BANK.read_text()) if r['speaker']==speaker}
    if not entries or speaker not in ('F00A','M00A'): raise ValueError('请选择已有音色。')
    history=body.get('history',[])
    if not isinstance(history,list): raise ValueError('对话上下文格式无效。')
    messages = []
    pending = None
    for message in history:
        if not isinstance(message, dict) or not isinstance(message.get('content'), str):
            continue
        content = message['content'].strip()
        if not content:
            continue
        if message.get('role') == 'user':
            pending = {'role':'user', 'content':content}
        elif message.get('role') == 'assistant' and pending:
            messages.extend([pending, {'role':'assistant', 'content':content}])
            pending = None
    messages = messages[-2 * HISTORY_ROUNDS:]
    style=body.get('style','auto')
    if style!='auto' and style not in entries: raise ValueError('未知口吻。')
    character=str(body.get('character','陪伴伙伴'))[:60]
    began=time.monotonic()
    if mode not in ('chat','tavern','direct'):
        raise ValueError('未知模式。')
    raw = text.strip()
    intent = ''
    labels = {key: entry['label'] for key, entry in entries.items()}
    schema={'type':'object','additionalProperties':False,'properties':{'intent':{'type':'string'},'style':{'type':'string','enum':list(entries)},'direction':{'type':'string'},'tagged_dialogue':{'type':'string'}},'required':['intent','style','direction','tagged_dialogue']}
    if mode == 'chat':
        prompt_spec = load_prompt('chat')
        prompt = prompt_spec.text
        settings = dict(role_description=character, reference_styles=list(labels), requested_reference=style)
        if not include_actors:
            settings['reply_scope'] = CHAT_REPLY_SCOPE
        if include_actors and body.get('response_language'):
            response_language = body['response_language']
            if not isinstance(response_language, str) or len(response_language)>40 or not re.fullmatch(r'[A-Za-z][A-Za-z -]*', response_language):
                raise ValueError('回复语言设置无效。')
            settings['response_language'] = response_language
            settings['response_language_instruction'] = ('This explicit response_language overrides the default of matching the user language. '
                'Write scene narration and spoken dialogue in response_language. Preserve the original language of input messages and history.')
        if include_actors:
            settings['scene_authoring'] = ('You may portray the described character and other established non-user participants in the supplied scene. '
                'For every scene block, set actor to the character name, or an empty string for impersonal narration. '
                'Keep names consistent. Do not invent spoken replies for the user. '
                'Actor names are metadata: do not prepend names to text or tagged_dialogue. '
                'All spoken parts will use the same selected voice in their original order.')
        if context_opening is not None:
            if context_opening:
                settings['already_spoken_opening'] = context_opening
        elif not messages:
            opening = body.get('opening', DEFAULT_OPENING)
            if not isinstance(opening, str) or len(opening) > 500:
                raise ValueError('开场白最多 500 字。')
            settings['already_spoken_opening'] = opening.strip() or DEFAULT_OPENING
        system = prompt + '\n' + json.dumps(settings, ensure_ascii=False)
        instruction = 'Reply directly in the language of the user below, taking the previous turns into account.'
        if re.search(r'[\u4e00-\u9fff]', raw):
            instruction = 'Taking the conversation history into account, reply directly to the user below in character. Do not repeat the question or the opening already spoken.'
        elif re.search(r"\b(i|you|the|is|are|what|can|how|my|got|hello|hi|thanks)\b", raw, re.I):
            instruction = 'Answer the user below in English with a new reply. Do not repeat the greeting or question.'
        task = [{'role':'system','content':system}, *messages, {'role':'user','content':instruction+'\n'+raw}]
        schema['properties']['scene'] = {
            'type':'array', 'minItems':1, 'maxItems':6,
            'items':{'type':'object', 'additionalProperties':False,
                     'properties':{'kind':{'type':'string','enum':['action','speech']},
                                   'text':{'type':'string'}}, 'required':['kind','text']}
        }
        if include_actors:
            block_schema = schema['properties']['scene']['items']
            block_schema['properties']['actor'] = {'type':'string', 'description':'Character name for this block; empty for impersonal narration.'}
            block_schema['required'].append('actor')
        chat_fields = ['scene', 'intent', 'style', 'direction', 'tagged_dialogue']
        chat_schema = {**schema, 'properties': {k: schema['properties'][k] for k in chat_fields}, 'required': chat_fields}
        result = json.loads(llm(task, trace, 'chat', chat_schema, prompt_metadata=prompt_spec.metadata))
        trace[-1]['context'] = dict(rounds=len(messages)//2, opening_used=bool(context_opening) if context_opening is not None else not messages)
        parts, lines, readings = [], [], []
        for block in result['scene']:
            part = normalize_scene_tags(block['text'].strip())
            if block['kind'] == 'action':
                action = PAIR_MARK.sub('', part).strip('*[] ').strip()
                if action:
                    parts.append(f'*{action}*')
            else:
                reading = STAGE.sub('', part).strip('“”" ')
                line = BRACKETS.sub('', PAIR_MARK.sub('', reading)).strip()
                if line:
                    try:
                        clean_marked(reading)
                    except ValueError:
                        reading = line
                    readings.append(reading)
                    lines.append(line)
                    parts.append(f'“{line}”')
        raw = ' '.join(parts)
        trace[-1]['tavern_reply'] = raw
        dialogue = ' '.join(lines)
        if not characters(dialogue):
            return {'silent': True, 'raw': raw, 'spoken': ''}
        scene_reading = ' '.join(readings)
        tagged = normalize_scene_tags(result['tagged_dialogue']).strip('“”" ').strip()
        if scene_reading != dialogue and not (PAIR_MARK.search(tagged) or BRACKETS.search(tagged)) and characters(tagged) == characters(dialogue):
            tagged = scene_reading
        try:
            validate_local_dialogue(dialogue, tagged)
        except ValueError:
            # The canonical quotation wins when the annotation paraphrases or leaks an action.
            tagged = dialogue
            trace[-1]['fallback'] = '局部标注与原文不符，采用未改写的原对白。'
        direction = result['direction'].strip().strip('[]').strip()
        if len(direction)>200 or re.search(r'[\[\]<>\n]', direction):
            direction = ''
            trace[-1]['fallback'] = '整句表演描述格式无效，沿用所选口吻的描述。'
        intent = result['intent'].strip()
        if style == 'auto':
            style = result['style']
    elif mode == 'direct':
        tagged=raw
        direction=''
        if style=='auto': style='default'
    elif not characters(STAGE.sub('',raw)):
        return {'silent':True,'raw':raw,'spoken':''}
    else:
        llm_data=dict(requested_reference=style, character=character, history=messages, input=raw, styles=labels)
        prompt=(APP/'director.txt').read_text()
        task=[{'role':'system','content':prompt},{'role':'user','content':json.dumps(llm_data,ensure_ascii=False)}]
        for attempt in range(2):
            result=json.loads(llm(task, trace, 'director', schema))
            intent = result['intent'].strip()
            try:
                tagged=result['tagged_dialogue'].strip()
                spoken=clean_marked(tagged)
                # Dialogue may be distributed across narration, but words must occur in order.
                source=iter(characters(STAGE.sub('',raw)))
                if any(c not in source for c in characters(spoken)):
                    raise ValueError('处理后的对白改变了原词。')
                direction=result['direction'].strip()
                if len(direction)>200 or re.search(r'[\[\]<>\n]',direction): raise ValueError('整句导演指令格式无效。')
                if style=='auto': style=result['style']
                break
            except ValueError as error:
                if attempt:
                    raise
                task.append({'role':'user','content':'请重新提取。'+str(error)+' 严格保留对白原词，必要时使用纯对白。'})
    spoken=clean_marked(tagged)
    if not characters(spoken):
        return {'silent':True,'raw':raw,'spoken':''}
    entry=entries[style]
    selected=body.get('reference','emotion')
    if selected not in ('emotion','ordinary'): raise ValueError('参考类型无效。')
    ref=entries['default'] if selected=='ordinary' else entry
    # Direct mode transmits exactly the user's performance instructions.
    cue=(direction or entry['control']) if mode!='direct' else ''
    actual=(f'[{cue}] ' if cue else '')+tagged
    prep=time.monotonic()
    base = dict(raw=raw, spoken=spoken, style=style, label=entry['label'], speaker=speaker,
                tts_model=model, llm_seconds=round(prep-began, 2))
    if mode == 'chat':
        base['prompt_metadata'] = prompt_spec.metadata
    if model == 'elevenlabs':
        base.update(synth_eleven(actual, speaker, entry['voice_id'], trace))
        return dict(**base, reference=None, drama_reference=ref['reference'], drama_input=actual, tts_seconds=trace[-1]['seconds'])
    last = body.get('last_reference', {})
    if not isinstance(last, dict):
        raise ValueError('上轮参考记录格式无效。')
    options = [ref, *ref.get('alternatives', [])]
    previous = last.get(ref['style'])
    last_index = next((i for i, option in enumerate(options) if option['variant']==previous), -1)
    ref = options[(last_index+1) % len(options)]
    payload = dict(provider='Fish Audio', model='drama-3', text=actual, references=[{'file':ref['reference'],'text':ref['transcript']}], format='pcm', sample_rate=44100)
    trace_model = TTS_MODEL
    if model == 'drama3-local':
        from replay_api import local_config, local_speech
        trace_model = 'Drama3 自部署'
        payload.update(provider=trace_model, model=local_config()['model'], format='wav')
        payload.pop('sample_rate')
        synthesize = synthesize or local_speech
    with traced(trace, 'tts', trace_model, payload) as item:
        item['reference'] = dict(speaker=speaker, style=ref['style'], label=ref['label'], path=ref['reference'], transcript=ref['transcript'], variant=ref['variant'], scene=ref['scene'])
        item['target'] = entry['label']
        if selected == 'ordinary':
            source = '设置使用日常平静口吻'
        elif body.get('style', 'auto') != 'auto':
            source = '手动指定参考口吻'
        elif mode == 'direct':
            source = '直接合成未指定口吻，沿用日常平静'
        elif mode == 'chat':
            source = '聊天 LLM 自动选择'
        else:
            source = '导演自动选择'
        item['selection'] = dict(source=source, intent=intent)
        try:
            sample = (synthesize or fish_speech)(actual, ref)
            with wave.open(io.BytesIO(sample)) as w:
                duration = w.getnframes()/w.getframerate()
                if not duration:
                    raise RuntimeError('合成返回空文件。')
                item['output'] = dict(format='WAV', seconds=round(duration,2), sample_rate=w.getframerate(), channels=w.getnchannels())
        except (OSError, RuntimeError, ValueError, wave.Error, EOFError) as exc:
            if model != 'drama3-local':
                raise
            item['failed'] = True
            return dict(base, tts_input=actual, reference=ref['reference'],
                        tts_error='自部署合成失败，可重试或手动使用付费 API。')
    base.update(tts_input=actual, reference=ref['reference'], duration=round(duration,2),
                tts_seconds=trace[-1]['seconds'], audio=base64.b64encode(sample).decode())
    if compare:
        try:
            base['comparison'] = synth_eleven(actual, speaker, entry['voice_id'], trace)
        except (OSError, ValueError, RuntimeError) as exc:
            base['comparison_error'] = 'ElevenLabs 对照生成失败：' + str(exc)[:120]
    return base


def transcribe(data,lang,trace):
    try:
        with wave.open(io.BytesIO(data)) as recording:
            valid=recording.getnchannels()==1 and recording.getframerate()==16000 and recording.getsampwidth()==2 and 3000<=recording.getnframes()<=16000*45
    except (wave.Error,EOFError):
        valid=False
    if not valid or lang not in ('auto','zh','en'): raise ValueError('请录制 0.2 至 45 秒单声道语音。')
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'input.wav'
        path.write_bytes(data)
        temp=Path(d)/'transcript'
        binary = shutil.which('whisper-cli')
        if not binary: raise ValueError('语音输入需要 Whisper，请在 Mac 终端运行 brew install whisper-cpp。')
        cmd=[binary,'-m',str(APP/'models'/ASR_WEIGHTS),'-f',str(path),'-l',lang,'-t','6','-nt','-otxt','-of',str(temp)]
        request = dict(weights=ASR_WEIGHTS, language=lang, seconds=round(recording.getnframes()/16000,2), sample_rate=16000)
        with traced(trace, 'asr', 'Whisper base · multilingual', request) as item:
            subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True,timeout=70)
            item['output'] = temp.with_suffix('.txt').read_text().strip()
            return {'text':item['output']}

def compare_reply(body, trace):
    if not isinstance(body, dict):
        raise ValueError('缺少本轮回复。')
    actual, speaker, turn_id = (body.get(k) for k in ('tts_input', 'speaker', 'reply_id'))
    if not isinstance(actual, str) or not 0 < len(actual.strip()) <= 5000:
        raise ValueError('本轮合成文本无效。')
    if speaker not in ('F00A', 'M00A') or not isinstance(turn_id, str) or not re.fullmatch('[0-9a-f]{32}', turn_id):
        raise ValueError('本轮音色或回复编号无效。')
    model = body.get('model', 'elevenlabs')
    if model not in ('drama3-local', 'drama3', 'elevenlabs'):
        raise ValueError('未知对照模型。')
    key = (turn_id, speaker, actual, model, body.get('reference', '') if model != 'elevenlabs' else '')
    now = time.monotonic()
    for old_key, (expires, _, _) in list(RECENT_COMPARISONS.items()):
        if expires <= now:
            del RECENT_COMPARISONS[old_key]
    if key in RECENT_COMPARISONS:
        _, take, saved_trace = RECENT_COMPARISONS[key]
        trace.extend(saved_trace)
        return dict(take)
    voices = json.loads(BANK.read_text())
    voice = next(row['voice_id'] for row in voices if row['speaker'] == speaker)
    if model == 'elevenlabs':
        take = synth_eleven(actual, speaker, voice, trace)
    else:
        ref = next((r for entry in voices for r in [entry, *entry.get('alternatives', [])]
                    if r['speaker'] == speaker and r['reference'] == body.get('reference')), None)
        if not ref:
            raise ValueError('参考音频不在当前音色的参考库中。')
        from replay_api import local_speech
        generate = local_speech if model == 'drama3-local' else fish_speech
        sample = generate(actual, ref)
        with wave.open(io.BytesIO(sample)) as w:
            duration = w.getnframes()/w.getframerate()
        take = dict(audio=base64.b64encode(sample).decode(), duration=round(duration, 2))
    if len(RECENT_COMPARISONS) >= 16:
        del RECENT_COMPARISONS[next(iter(RECENT_COMPARISONS))]
    RECENT_COMPARISONS[key] = (now + 900, take, list(trace))
    return dict(take)


def handle(handler):
    route=urlsplit(handler.path).path
    if route not in ('/api/tts/preview','/api/companion/turn','/api/companion/asr','/api/companion/compare','/api/companion/access','/api/companion/replay/plan','/api/companion/replay/take','/api/companion/replay/regenerate','/api/companion/replay/regenerate-audio'):
        handler.send_error(404); return
    if not allowed_request(handler.headers, handler.server.server_port):
        reply_json(handler,403,{'error':'请求来源未获允许。'});return
    if route.endswith('/access'):
        reply_json(handler,200,{'valid':True})
        return
    comparison = route.endswith('/compare')
    slot = COMPARE_SLOT if comparison else SLOT
    if not slot.acquire(blocking=False):
        reply_json(handler,429,{'error':'语音服务正在处理另一轮，请稍后再试。'});return
    trace=[]
    try:
        size=int(handler.headers.get('Content-Length',0))
        limit=1500000 if route.endswith('/asr') else 220000
        if not 0<size<=limit: raise ValueError('输入长度不符合范围。')
        handler.connection.settimeout(15)
        raw=handler.rfile.read(size)
        if route.endswith('/asr'):
            output=transcribe(raw,handler.headers.get('X-Speech-Language','auto'),trace)
        else:
            body=json.loads(raw)
            if route == '/api/tts/preview':
                from replay_api import local_speech, preview_input
                text, reference = preview_input(body)
                audio = local_speech(text, reference, url=os.environ.get('DRAMA3_PREVIEW_URL'))
                handler.send_response(200)
                handler.send_header('Content-Type', 'audio/wav')
                handler.send_header('Content-Length', str(len(audio)))
                handler.send_header('Cache-Control', 'no-store')
                handler.end_headers()
                handler.wfile.write(audio)
                return
            if route.startswith('/api/companion/replay/'):
                import replay_api
                if not isinstance(body, dict):
                    raise ValueError('请求格式无效。')
                if route.endswith('/regenerate') or route.endswith('/regenerate-audio'):
                    import replay_regeneration
                    output = replay_regeneration.generate(body, trace) if route.endswith('/regenerate') else replay_regeneration.audio(body, trace)
                else:
                    output = replay_api.plan(body, trace) if route.endswith('/plan') else replay_api.take(body, trace)
            else:
                output=compare_reply(body,trace) if comparison else process(body,trace)
            if output.get('tts_model') in ('drama3','drama3-local','elevenlabs'):
                output['reply_id'] = secrets.token_hex(16)
        output['trace'] = trace
        reply_json(handler,200,output)
    except (BrokenPipeError,ConnectionResetError):
        pass
    except ConnectionError as exc:
        reply_json(handler,503,{'error':str(exc)[:200],'trace':trace})
    except (ValueError,KeyError) as exc:
        reply_json(handler,400,{'error':str(exc)[:200],'trace':trace})
    except urllib.error.HTTPError as exc:
        reply_json(handler,502,{'error':f'{urlsplit(exc.url).hostname} 返回 HTTP {exc.code}，请检查本机 API key、额度和模型权限。','trace':trace})
    except (urllib.error.URLError,OSError,subprocess.SubprocessError,RuntimeError) as exc:
        reply_json(handler,503,{'error':'推理服务暂时无法完成请求。','detail':str(exc)[:160],'trace':trace})
    finally:
        slot.release()
