"""Assemble messages from verbatim source prompt assets."""
import hashlib
import json
from pathlib import Path

from .data import resolve_image
from task1 import protocol as ordering
from task2 import protocol as progress
from task3.protocol import CONFIG_ROOT

EVALUATION = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).parent / 'prompt_manifest.json'
TASKS = ('ordering-image', 'ordering-global', 'ordering-block', 'progress')
PROFILES = ('api', 'local')


def prompt_path(task):
    directory = 'task2' if task == 'progress' else 'task1'
    return EVALUATION / directory / 'prompts' / (task + '.json')


def load_prompt(profile, task):
    if profile not in PROFILES or task not in TASKS:
        raise ValueError('Unknown prompt profile or task')
    path = prompt_path(task)
    if not path.is_file():
        raise ValueError('No original prompt for this profile/task')
    asset = json.loads(path.read_text(encoding='utf-8'))
    overrides = asset.pop('profiles')[profile]
    asset.update(overrides)
    return asset


def verify_prompts():
    records = json.loads(MANIFEST.read_text(encoding='utf-8'))
    expected = {(profile, task) for profile in PROFILES for task in TASKS}
    expected.update({('emu-daily', 'future-frame'), ('emu-robot', 'future-frame')})
    if len(records) != len(expected) or {(row['profile'], row['task']) for row in records} != expected:
        raise ValueError('Prompt manifest is incomplete or contains unexpected source variants')
    for row in records:
        if row['profile'] in PROFILES:
            p = prompt_path(row['task'])
            asset = load_prompt(row['profile'], row['task'])
        elif row['profile'] in ('emu-daily', 'emu-robot'):
            p = CONFIG_ROOT / (row['profile'][4:] + '.json')
            asset = json.loads(p.read_text(encoding='utf-8'))
        else:
            raise ValueError('Unknown source profile in prompt manifest')
        if p != EVALUATION.parent / row['asset']:
            raise ValueError('Unexpected prompt manifest path: ' + row['asset'])
        if hashlib.sha256(p.read_bytes()).hexdigest() != row['asset_sha256']:
            raise ValueError('Prompt asset was modified: ' + str(p))
        for field, digest in row['fields_sha256'].items():
            value = asset[field]
            if hashlib.sha256(value.encode('utf-8')).hexdigest() != digest:
                raise ValueError('Prompt field was modified: ' + field)
    return {'task_prompts': len(TASKS), 'generation_configs': 2}


def build_messages(item, task, profile, image_root):
    asset = load_prompt(profile, task)

    def image_blocks(paths):
        return [{'type': 'image', 'image': str(resolve_image(image_root, p))} for p in paths]

    if task == 'progress':
        content = progress.build_content(item, asset, image_blocks)
    else:
        content = ordering.build_content(item, task, asset, image_blocks)
    messages = []
    if asset['system'] is not None:
        messages.append({'role': 'system', 'content': asset['system']})
    messages.append({'role': 'user', 'content': content})
    return messages
