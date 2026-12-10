"""Load this Demo's local settings without executing shell code."""
import os
from pathlib import Path

APP = Path(__file__).resolve().parent
ALLOWED = {'DEEPSEEK_API_KEY', 'DEEPSEEK_MODEL', 'DEEPSEEK_BASE_URL', 'XAI_API_KEY', 'FISH_API_KEY', 'ELEVENLABS_API_KEY', 'DEMO_PORT',
           'DRAMA3_LOCAL_URL', 'DRAMA3_LOCAL_MODEL', 'DRAMA3_LOCAL_VERSION', 'DRAMA3_PREVIEW_URL', 'DRAMA3_TRANSPORT_URL',
           'DEMO_PUBLIC_ORIGINS', 'REALTIME_URL', 'BUSINESS_VOICE_URL', 'BUSINESS_VOICE_TOKEN'}
_FILE_VALUES = {}


def load_local_env():
    path = APP / '.env'
    if not path.is_file():
        return
    values = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[7:].strip()
        key, separator, value = line.partition('=')
        key, value = key.strip(), value.strip()
        if separator and key in ALLOWED:
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            values[key] = value
    for key, value in values.items():
        current = os.environ.get(key)
        if not current or (key in _FILE_VALUES and current == _FILE_VALUES[key]):
            if value:
                os.environ[key] = value
                _FILE_VALUES[key] = value
            else:
                os.environ.pop(key, None)
                _FILE_VALUES.pop(key, None)
    for key in list(_FILE_VALUES):
        if key not in values:
            if os.environ.get(key) == _FILE_VALUES[key]:
                os.environ.pop(key, None)
            del _FILE_VALUES[key]
