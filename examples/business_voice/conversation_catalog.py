"""Import local conversation CSV/XLSX files without spreadsheet dependencies."""
import csv
import hashlib
import json
import posixpath
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

APP = Path(__file__).resolve().parent
FIELDS = {'id': '序号', 'type': '类型', 'user': '用户输入', 'speech': 'AI_台词(转语音)',
          'narration': 'AI_旁白动作', 'text': 'AI_原文'}
NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
MESSAGE_BOOKS = {'JanitorAI中文剧情向对话.xlsx': 'JanitorAI', '筑梦岛最长20场对话.xlsx': '筑梦岛'}


def dialogue_parts(text, janitor):
    # Mark only explicit stage directions. Quotes inside an italic passage stay in narration.
    marked = r'(?<!\*)\*(?!\*)[^*]+\*(?!\*)|（[^（）]*(?:（[^（）]*）[^（）]*)*）|\([^()]*(?:\([^()]*\)[^()]*)*\)'
    spans = []
    for part in re.split('(' + marked + ')', text):
        if not part.strip():
            continue
        if re.fullmatch(marked, part):
            spans.append(('narration', part.strip()))
        elif janitor and re.search('“[^”]+”', part):
            for fragment in re.split('(“[^”]+”)', part):
                if fragment.strip():
                    spans.append(('speech' if fragment.startswith('“') else 'narration', fragment.strip()))
        else:
            spans.append(('speech', part.strip()))
    return spans


def message_records(rows, janitor):
    records = []
    for row in rows[1:]:
        cells = dict(zip(rows[0], row))
        role, text = cells.get('说话方'), cells.get('对话内容', '')
        if role not in ('AI', '用户') or not text.strip():
            continue
        parts = dialogue_parts(text, janitor) if role == 'AI' else []
        records.append(dict(id=cells['序号'], role=role, name=cells.get('名字（用户人设 / AI角色）', ''),
                            type=cells.get('轮次', ''), section=cells.get('片段', ''),
                            user=text if role == '用户' else '', text=text if role == 'AI' else '',
                            parts=parts, speech='\n'.join(s for k,s in parts if k=='speech'),
                            narration='\n'.join(s for k,s in parts if k=='narration')))
    return records


def source_key(source):
    return hashlib.sha256(source.encode()).hexdigest()[:20]


def xlsx_sheets(path):
    with zipfile.ZipFile(path) as archive:
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            root = ET.fromstring(archive.read('xl/sharedStrings.xml'))
            strings = [''.join(item.itertext()) for item in root]
        relationships = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        targets = {r.attrib['Id']: r.attrib['Target'] for r in relationships}
        workbook = ET.fromstring(archive.read('xl/workbook.xml'))
        for sheet in workbook.find('s:sheets', NS):
            rid = sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            target = targets[rid]
            target = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
            root = ET.fromstring(archive.read(target))
            rows = []
            for row in root.findall('s:sheetData/s:row', NS):
                values = []
                for cell in row.findall('s:c', NS):
                    letters = ''.join(c for c in cell.attrib['r'] if c.isalpha())
                    column = 0
                    for letter in letters:
                        column = column * 26 + ord(letter) - ord('A') + 1
                    while len(values) < column:
                        values.append('')
                    kind = cell.attrib.get('t')
                    value = cell.findtext('s:v', default='', namespaces=NS)
                    if kind == 's':
                        value = strings[int(value)]
                    elif kind == 'inlineStr':
                        value = ''.join(t.text or '' for t in cell.findall('s:is//s:t', NS))
                    values[column - 1] = value
                rows.append(values)
            yield sheet.attrib['name'], rows


def normalize(rows):
    records = []
    for row in rows:
        if not any(row.get(field) for field in FIELDS.values()):
            continue
        record = {key: str(row.get(field) or '') for key, field in FIELDS.items()}
        if row.get('消息编号'):
            record['message_id'] = str(row['消息编号'])
        records.append(record)
    return records


def attach_imported_audio(item, rows, data_dir, public):
    """Match supplied recordings to source message IDs without calling any models."""
    header = rows[0]
    by_message = {record.get('message_id'): record for record in item['records']}
    audio_dir = (data_dir / item['title']).resolve()
    destination = public / 'replays' / 'imported' / source_key(item['source'])
    destination.mkdir(parents=True, exist_ok=True)
    for record in item['records']:
        record['audio_segments'] = []
    for row in rows[1:]:
        values = dict(zip(header, row))
        if not values.get('台词'):
            continue
        record = by_message.get(values.get('消息编号'))
        if record is None:
            raise ValueError('音频表的消息编号没有对应会话：' + str(values.get('消息编号')))
        filename = values.get('音频文件', '')
        segment = dict(id=len(record['audio_segments']), part=values.get('第几段语音', ''),
                       text=values['台词'], model='tipsy', available=False)
        if filename.startswith(('（未生成', '(未生成')):
            segment['missing_reason'] = '原表标注：余额不足' if '余额不足' in filename else '原表标注：未生成'
        else:
            path = (audio_dir / filename).resolve()
            if path.parent != audio_dir or path.suffix.lower() not in ('.mp3', '.wav', '.m4a'):
                raise ValueError('音频文件路径无效：' + filename)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError('音频文件缺失或为空：' + filename)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            target = destination / (digest[:24] + path.suffix.lower())
            if not target.is_file():
                shutil.copyfile(path, target)
            segment.update(available=True, url='/' + target.relative_to(public).as_posix(),
                           duration=float(values['时长(秒)']), original_filename=filename)
        record['audio_segments'].append(segment)
    for record in item['records']:
        original = [line.strip() for line in record['speech'].splitlines() if line.strip()]
        mapped = [line.strip() for segment in record['audio_segments']
                  for line in segment['text'].splitlines() if line.strip()]
        if ' '.join(' '.join(mapped).split()) != ' '.join(' '.join(original).split()):
            raise ValueError('音频台词与原始台词不一致：消息 ' + record.get('message_id', ''))
    item['imported_audio'] = True
    item['audio_label'] = 'Tipsy'



def load_conversations(public):
    """Read only generated paths from the local catalog, never a client path."""
    public = Path(public)
    legacy = json.loads((public / 'conversation.json').read_text(encoding='utf-8'))
    result = {legacy['source']: legacy}
    manifest = public / 'conversations' / 'index.json'
    if manifest.is_file():
        for entry in json.loads(manifest.read_text(encoding='utf-8'))['conversations']:
            path = (public / entry['url'].lstrip('/')).resolve()
            if not path.is_relative_to(public.resolve()) or not path.is_file():
                continue
            item = json.loads(path.read_text(encoding='utf-8'))
            result[item['source']] = item
    return result


def build_catalog(data_dir=APP / 'conversation-data', public=APP / 'public'):
    data_dir, public = Path(data_dir), Path(public)
    conversations = []
    for path in sorted(data_dir.glob('*.csv')):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            records = normalize(list(csv.DictReader(stream)))
        if records:
            conversations.append(dict(title=path.stem.rsplit('_', 1)[0].replace('_', ' '),
                                      source=path.name, records=records))
    for path in sorted(data_dir.glob('*.xlsx')):
        if path.name.startswith(('.', '~$')):
            continue
        sheets = list(xlsx_sheets(path))
        audio_rows = next((rows for name, rows in sheets if name == '语音对照'), None)
        overview = {}
        for name, rows in sheets:
            if name == '总览':
                overview = {r[0]: dict(zip(rows[0], r)) for r in rows[1:] if r}
        for name, rows in sheets:
            if path.name in MESSAGE_BOOKS and rows and {'序号', '说话方', '对话内容'} <= set(rows[0]):
                platform = MESSAGE_BOOKS[path.name]
                janitor = platform == 'JanitorAI'
                records = message_records(rows, janitor)
                if records:
                    conversations.append(dict(title=name, source=path.name+'#'+name, records=records,
                                              language='zh', chat_title=platform,
                                              message_rows=True))
                continue
            if not rows or not set(FIELDS.values()).issubset(rows[0]):
                continue
            records = normalize([dict(zip(rows[0], r)) for r in rows[1:]])
            if not records:
                continue
            metadata = overview.get(name, {})
            duplicate = next((c for c in conversations if c['records'] == records), None)
            item = duplicate if duplicate is not None else dict(title=metadata.get('角色') or (path.stem.removesuffix('对话与语音') if name == '对话' and audio_rows else name),
                        source=path.name + '#' + name, records=records)
            item.update(chat_title=metadata.get('对话标题', ''), sheet=name,
                        from_opening=metadata.get('从开场白开始', ''),
                        opening_modified=metadata.get('开场白被改过', ''))
            if audio_rows and name == '对话':
                attach_imported_audio(item, audio_rows, data_dir, public)
            if duplicate is None:
                conversations.append(item)
    if not conversations:
        return None
    destination = public / 'conversations'
    destination.mkdir(parents=True, exist_ok=True)
    entries = []
    prior_manifest = destination / 'index.json'
    if prior_manifest.is_file():
        prior = {c['source']: i for i, c in enumerate(json.loads(prior_manifest.read_text())['conversations'])}
        conversations.sort(key=lambda c: prior.get(c['source'], len(prior)))
    for item in conversations:
        key = source_key(item['source'])
        (destination / (key + '.json')).write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding='utf-8')
        entries.append(dict(source=item['source'], title=item['title'], chat_title=item.get('chat_title', ''),
                            record_count=len(item['records']), language=item.get('language','en'), url='/conversations/' + key + '.json',
                            cache_url='/replays/caches/' + key + '.json'))
        if item.get('message_rows') and (destination / (key + '.director.json')).is_file():
            entries[-1]['director_url'] = '/conversations/' + key + '.director.json'
    legacy_path = public / 'conversation.json'
    if not legacy_path.is_file():
        legacy_path.write_text(json.dumps(conversations[0], ensure_ascii=False, indent=2), encoding='utf-8')
    legacy_source = json.loads(legacy_path.read_text(encoding='utf-8'))['source']
    manifest = dict(default_source=legacy_source, conversations=entries)
    (destination / 'index.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


if __name__ == '__main__':
    catalog = build_catalog()
    for item in catalog['conversations']:
        print(item['title'], item['record_count'])
