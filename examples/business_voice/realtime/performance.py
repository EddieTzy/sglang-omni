"""Validated performance plans using the half-duplex prompt and reference bank."""
import json
import re
from pathlib import Path

from performance_annotations import normalize_local_spacing, validate_local_dialogue
from prompt_templates import load_prompt

ROOT = Path(__file__).resolve().parent
BANK = ROOT / 'active.json'
if not BANK.exists():
    BANK = ROOT.parent / 'public/references/half_duplex/scenes/active.json'
PAIRS = re.compile(r'</?(?:soft|whisper|emphasis|stress|forceful|slow|fast)>')
BRACKETS = re.compile(r'\[[^\[\]<>\n]{1,180}\]')


def settings_from(instructions):
    try:
        settings = json.loads(instructions)
    except (ValueError, TypeError):
        settings = {'role_description': instructions}
    if not isinstance(settings, dict):
        raise ValueError('Invalid realtime character settings')
    speaker = settings.get('speaker', 'M00A')
    entries = {item['style']: item for item in json.loads(BANK.read_text()) if item['speaker'] == speaker}
    if not entries:
        raise ValueError('Unknown voice')
    style = settings.get('requested_reference', 'auto')
    if style != 'auto' and style not in entries:
        raise ValueError('Unknown reference style')
    if settings.get('reference', 'emotion') not in ('emotion', 'ordinary'):
        raise ValueError('Unknown reference mode')
    return {**settings, 'speaker': speaker, 'requested_reference': style}, entries


def director_prompt(instructions):
    settings, entries = settings_from(instructions)
    prompt = load_prompt('chat')
    data = {'role_description': settings.get('role_description', 'A warm voice companion'),
            'reference_styles': list(entries), 'requested_reference': settings['requested_reference']}
    instruction = (
        "For a live call return one object with a segments array. Each array item is a complete "
        "performance plan following the rules below, for ONLY ONE short spoken sentence or one silent "
        "action. Start with the first useful spoken sentence when appropriate. Complete its scene, "
        "intent, style, direction and tagged_dialogue before writing the next item. Keep inline tags "
        "balanced within each sentence. The field order and contract below apply within EACH item."
    )
    return instruction + '\n' + prompt.text + '\n' + json.dumps(data, ensure_ascii=False), prompt.metadata


def response_schema():
    segment = {
        'type': 'object', 'additionalProperties': False,
        'properties': {
            'scene': {'type': 'array', 'minItems': 1, 'maxItems': 1, 'items': {
                'type': 'object', 'additionalProperties': False,
                'properties': {'kind': {'type': 'string', 'enum': ['action', 'speech']}, 'text': {'type': 'string'}},
                'required': ['kind', 'text']}},
            'intent': {'type': 'string'}, 'style': {'type': 'string', 'enum': sorted({item['style'] for item in json.loads(BANK.read_text())})},
            'direction': {'type': 'string', 'description': 'Overall tone only. Never schedule audible events here; their positions belong in tagged_dialogue.'}, 'tagged_dialogue': {'type': 'string', 'description': 'Join speech.text with one space, preserve every source character, and insert only performance tags. Every audible event established in scene must have its English bracket tag at the corresponding position. For example, an initial sigh followed by Hello. is [sighs]Hello. Silent gestures are never audible tags.'}},
        'required': ['scene', 'intent', 'style', 'direction', 'tagged_dialogue']}
    return {'type': 'json_schema', 'json_schema': {'name': 'voice_performance_segments', 'strict': True,
            'schema': {'type': 'object', 'additionalProperties': False, 'required': ['segments'],
                       'properties': {'segments': {'type': 'array', 'minItems': 1, 'maxItems': 12,
                                                   'items': segment}}}}}


class SegmentReader:
    """Release complete JSON array items as soon as their closing brace arrives."""

    def __init__(self):
        self.document = ''
        self.cursor = 0
        self.count = 0
        self.started = False
        self.decoder = json.JSONDecoder()

    def feed(self, delta):
        self.document += delta
        if len(self.document) > 32000:
            raise ValueError('Director response exceeded the realtime limit')
        if not self.started:
            header = re.match(r'\s*\{\s*"segments"\s*:\s*\[', self.document)
            if not header:
                return
            self.cursor = header.end()
            self.started = True
        while True:
            tail = self.document[self.cursor:].lstrip()
            if self.count:
                if not tail.startswith(','):
                    return
                tail = tail[1:].lstrip()
            if not tail.startswith('{'):
                return
            try:
                segment, end = self.decoder.raw_decode(tail)
            except json.JSONDecodeError:
                return
            if self.count >= 12:
                raise ValueError('Too many director segments')
            self.cursor = len(self.document) - len(tail) + end
            self.count += 1
            yield segment

    def finish(self):
        value = json.loads(self.document)
        if set(value) != {'segments'} or not self.count or len(value['segments']) != self.count:
            raise ValueError('Incomplete streamed director response')


def prepare_plan(result, instructions, last_reference):
    settings, entries = settings_from(instructions)
    parts, lines = [], []
    scene = result.get('scene')
    if not isinstance(scene, list) or not 1 <= len(scene) <= 6:
        raise ValueError('Invalid director scene')
    for block in scene:
        if block.get('kind') not in ('action', 'speech') or not isinstance(block.get('text'), str):
            raise ValueError('Invalid director scene block')
        text = block['text'].strip()
        if block['kind'] == 'action':
            if text:
                parts.append('*' + text.strip('*') + '*')
        else:
            # Scene speech is canonical. Narration and performance markup are never spoken as words.
            text = BRACKETS.sub('', PAIRS.sub('', re.sub(r'\*[^*]*\*', '', text))).strip('“”" ')
            if text:
                lines.append(text)
                parts.append('“' + text + '”')
    dialogue = ' '.join(lines)
    tagged = normalize_local_spacing(dialogue, result.get('tagged_dialogue', ''))
    fallback = None
    try:
        validate_local_dialogue(dialogue, tagged)
    except ValueError:
        tagged = dialogue
        fallback = '局部标注改变了对白，已采用原对白。'
    direction = result.get('direction', '').strip().strip('[]').strip()
    if len(direction) > 200 or re.search(r'[\[\]<>\n]', direction):
        direction = ''
    style = settings['requested_reference']
    if style == 'auto':
        style = result.get('style')
    if style not in entries:
        raise ValueError('Director selected an unknown reference style')
    target = entries[style]
    reference = entries['default'] if settings.get('reference', 'emotion') == 'ordinary' else target
    options = [reference, *reference.get('alternatives', [])]
    key = settings['speaker'] + ':' + reference['style']
    previous = last_reference.get(key)
    index = next((i for i, item in enumerate(options) if item['variant'] == previous), -1)
    reference = options[(index + 1) % len(options)]
    if dialogue:
        last_reference[key] = reference['variant']
    cue = direction or target['control']
    actual = (('[' + cue + '] ') if cue else '') + tagged if dialogue else ''
    return {'raw': ' '.join(parts), 'spoken': dialogue, 'scene': scene, 'silent': not bool(dialogue),
            'intent': result.get('intent', ''), 'style': style, 'label': target['label'],
            'direction': direction, 'tagged_dialogue': tagged, 'tts_input': actual,
            'speaker': settings['speaker'], 'fallback': fallback,
            'reference': {key: reference[key] for key in
                ('speaker', 'style', 'label', 'reference', 'transcript', 'variant', 'scene')},
            'prompt_metadata': load_prompt('chat').metadata}
