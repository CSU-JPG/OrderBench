"""Check raw annotations, build the shuffled manifest once, and validate it.

An existing shuffled manifest is authoritative and can be used without raw data.
"""
import argparse
from pathlib import Path
import sys

from check_data import add_image_arguments
from shuffle import prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=('daily', 'robot'), default='daily')
    parser.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parent,
                        help='Dataset directory containing daily/ and robot/ (default: this data directory)')
    parser.add_argument('--raw', type=Path, help='Default: DATA_ROOT/DOMAIN/raw_DOMAIN.json')
    parser.add_argument('--shuffled', type=Path, help='Default: DATA_ROOT/DOMAIN/shuffled_DOMAIN.json')
    parser.add_argument('--seed', type=int, default=42, help='Seed for new builds only (default: 42)')
    add_image_arguments(parser)
    args = parser.parse_args(argv)
    directory = args.data_root / args.domain
    shuffled = args.shuffled or directory / f'shuffled_{args.domain}.json'
    raw = args.raw or shuffled.parent / f'raw_{args.domain}.json'
    try:
        prepare(raw, shuffled, args.image_root, args.seed, args.verify_images, args.frames_field)
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
