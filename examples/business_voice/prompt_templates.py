"""Compose versioned task contracts with one shared performance-rule source."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

APP = Path(__file__).resolve().parent
PROMPTS = APP / 'public/docs/prompts'
OUTPUTS = {'chat': 'half_duplex_chat_prompt.md', 'replay': 'replay_director_prompt.md'}
TOKEN = '{{PERFORMANCE_RULES}}'


@dataclass(frozen=True)
class Prompt:
    text: str
    metadata: dict


def load_prompt(task):
    manifest = json.loads((PROMPTS / 'manifest.json').read_text(encoding='utf-8'))
    if task not in manifest['tasks']:
        raise ValueError('Unknown prompt task: ' + task)
    rules = (PROMPTS / manifest['rules']).read_text(encoding='utf-8').strip()
    template = (PROMPTS / manifest['tasks'][task]).read_text(encoding='utf-8')
    if template.count(TOKEN) != 1:
        raise ValueError('Prompt task must include the shared performance rules exactly once.')
    text = template.replace(TOKEN, rules).strip() + '\n'
    return Prompt(text, dict(version=manifest['version'], task=task,
                sha256=hashlib.sha256(text.encode()).hexdigest(),
                rules_sha256=hashlib.sha256(rules.encode()).hexdigest()))


def publish_current_prompts():
    for task, filename in OUTPUTS.items():
        (PROMPTS.parent / filename).write_text(load_prompt(task).text, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish', action='store_true', help='Export the exact composed prompts for inspection')
    args = parser.parse_args()
    if args.publish:
        publish_current_prompts()
    else:
        for task in OUTPUTS:
            print(json.dumps(load_prompt(task).metadata))
