"""Prepare the four conditioning frames for next-frame prediction.

Copyright 2025 BAAI. and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
"""
import hashlib

from orderbench.data import resolve_image, validate_record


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
