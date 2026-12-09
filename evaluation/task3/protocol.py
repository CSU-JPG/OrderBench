"""Four-frame conditioning and the Emu3.5 source prompt.

Copyright 2025 BAAI. and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
"""
import hashlib
from pathlib import Path

from orderbench.data import resolve_image, validate_record
from orderbench.io import read_json

CONFIG_ROOT = Path(__file__).parent / 'prompts'


def load_config(domain):
    if domain not in ('daily', 'robot'):
        raise ValueError('Unknown domain')
    return read_json(CONFIG_ROOT / (domain + '.json'))


def build_source_prompts(asset, context, image_tokens):
    # infer_task3.py uses STAGE1_PROMPT, not the unused cfg.template.
    prompt = asset['template'].strip().format(context=context.strip())
    return (prompt.replace('<|IMAGE|>', image_tokens),
            asset['unconditional_prompt'].replace('<|IMAGE|>', image_tokens))


def prepare_job(item, args, seed):
    errors = validate_record(item, task='future-frame')
    if errors:
        raise ValueError(item['id'] + ': ' + '; '.join(errors))
    paths = [resolve_image(args.image_root, p) for p in item['selected_images'][:4]]
    if not all(p.is_file() for p in paths):
        raise ValueError('Missing conditioning image for ' + item['id'])
    sample_seed = None
    if args.seed_mode == 'per-sample':
        key = (args.domain + '/' + item['id']).encode()
        sample_seed = (seed + int(hashlib.sha256(key).hexdigest()[:8], 16)) % (2**31)
    return {'id': item['id'], 'context': item['global_annotation'].strip(),
            'reference_image_paths': [str(p) for p in paths], 'seed': sample_seed}
