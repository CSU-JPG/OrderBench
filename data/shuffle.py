"""Prepare five-frame permutations and consecutive cue blocks from a raw manifest."""
import argparse
import os
from pathlib import Path
import random
import sys
import tempfile

from check_data import VIEWS, add_image_arguments, check_records, require_valid
from orderbench.data import chronological_images, load_records
from orderbench.io import save_json


def shuffled_records(rows, seed=42, frames_field=None):
    rng = random.Random(seed)
    results = []
    raw_fields = {'image_paths', 'image_paths_main', *VIEWS}
    for row in rows:
        selected = list(chronological_images(row, frames_field))
        shuffled = selected.copy()
        rng.shuffle(shuffled)
        result = {key: value for key, value in row.items() if key not in raw_fields}
        result.update(selected_images=selected, shuffled_images=shuffled,
                      order=[shuffled.index(image)+1 for image in selected])
        results.append(result)
    # The reference pipeline adds cue blocks in a second pass after all permutations.
    for row in results:
        selected = row['selected_images']
        length = rng.choice((2, 3))
        start = rng.randint(0, len(selected)-length)
        row['block_images'] = selected[start:start+length]
    return results


def prepare(raw, shuffled, image_root, seed=42, verify_images=False, frames_field=None):
    if raw.resolve() == shuffled.resolve():
        raise ValueError('Raw and shuffled manifests must have different paths')
    created = False
    if not shuffled.exists():
        if not raw.is_file():
            raise FileNotFoundError(f'No shuffled manifest at {shuffled}; need raw manifest at {raw} to build one')
        records = load_records(raw)
        build_root = image_root or raw.parent
        require_valid(check_records(records, 'raw', build_root, verify_images, frames_field))
        prepared = shuffled_records(records, seed, frames_field)
        shuffled.parent.mkdir(parents=True, exist_ok=True)
        # Publish an entire JSON atomically only if no other builder has published first.
        with tempfile.TemporaryDirectory(prefix='.orderbench-', dir=shuffled.parent) as directory:
            draft = Path(directory) / shuffled.name
            save_json(draft, prepared)
            require_valid(check_records(load_records(draft), 'shuffled', build_root, verify_images))
            try:
                if os.name == 'nt':
                    # Windows rename refuses to replace an existing destination.
                    os.rename(draft, shuffled)
                else:
                    os.link(draft, shuffled)
                created = True
            except FileExistsError:
                pass
    if not created:
        prepared = load_records(shuffled)
        require_valid(check_records(prepared, 'shuffled', image_root or shuffled.parent, verify_images))
    state = f'created using seed {seed}' if created else 'reused'
    print(f'{state}: {shuffled} ({len(prepared)} validated events)')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True, help='Raw chronological JSON or JSONL')
    parser.add_argument('--shuffled', type=Path, required=True, help='Destination (existing files are validated and reused)')
    parser.add_argument('--seed', type=int, default=42)
    add_image_arguments(parser)
    args = parser.parse_args(argv)
    try:
        prepare(args.raw, args.shuffled, args.image_root, args.seed,
                args.verify_images, args.frames_field)
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
