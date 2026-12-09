"""Check raw chronological annotations or a prepared OrderBench manifest."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation'))
from orderbench.data import chronological_images, load_records, resolve_image, validate_record
from orderbench.io import save_json


VIEWS = ('image_paths_left', 'image_paths_right', 'image_paths_other')


def raw_errors(item, root, verify_images, frames_field):
    errors = []
    if 'image_paths' not in item and 'image_paths_main' not in item:
        errors.append('Raw annotations require image_paths (or the legacy image_paths_main)')
    try:
        frames = list(chronological_images(item, frames_field))
    except ValueError as exc:
        errors.append(str(exc))
        frames = []
    for field in ('image_paths', 'image_paths_main', *VIEWS):
        view = item.get(field, [])
        if not isinstance(view, list) or not all(isinstance(p, str) and p for p in view):
            errors.append(f'{field} must be a list of image paths')
        else:
            frames.extend(view)
            if field in ('image_paths', 'image_paths_main') and field in item and (len(view) != 5 or len(set(view)) != 5):
                errors.append(f'{field} must contain five distinct chronological paths')
    for path in dict.fromkeys(frames):
        try:
            image = resolve_image(root, path)
            if not image.is_file():
                raise ValueError(f'Missing image: {path}')
            if verify_images:
                from PIL import Image
                with Image.open(image) as opened:
                    opened.verify()
        except (ValueError, OSError) as exc:
            errors.append(f'{path}: {exc}')
    return errors


def check_records(records, stage, root, verify_images=False, frames_field=None):
    failures = []
    for item in records:
        errors = []
        for field in ('type', 'subtype', 'global_annotation'):
            if not isinstance(item.get(field), str) or not item[field].strip():
                errors.append(f'{field} must be a nonempty string')
        captions = item.get('per_image_annotations', [])
        if (not isinstance(captions, list) or len(captions) not in (0, 5)
                or not all(isinstance(text, str) and text.strip() for text in captions)):
            errors.append('per_image_annotations must be empty or contain five nonempty strings')
        if stage == 'raw':
            errors.extend(raw_errors(item, root, verify_images, frames_field))
        else:
            errors.extend(validate_record(item, root, verify_images=verify_images))
        if errors:
            failures.append({'id': item['id'], 'errors': list(dict.fromkeys(errors))})
    return {'stage': stage, 'total': len(records), 'invalid': len(failures), 'failures': failures}


def require_valid(report):
    if report['invalid']:
        errors = [f"{row['id']}: {', '.join(row['errors'])}" for row in report['failures'][:10]]
        raise ValueError(f"{report['stage']}: {report['invalid']}/{report['total']} invalid\n"
                         + '\n'.join(errors))


def add_image_arguments(parser):
    parser.add_argument('--image-root', type=Path, help='Directory containing relative frame paths (default: manifest directory)')
    parser.add_argument('--verify-images', action='store_true', help='Also check image integrity with Pillow')
    parser.add_argument('--frames-field', choices=('image_paths','image_paths_main','selected_images'),
                        help='Chronological raw field to use when multiple fields disagree')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('raw','shuffled'))
    parser.add_argument('--input', type=Path, required=True, help='JSON or JSONL manifest')
    parser.add_argument('--report', type=Path, help='Write a JSON report with all invalid records')
    add_image_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.report and args.report.resolve() == args.input.resolve():
            raise ValueError('--report must differ from --input')
        records = load_records(args.input)
        report = check_records(records, args.stage, args.image_root or args.input.parent,
                               args.verify_images, args.frames_field)
        if args.report:
            save_json(args.report, report)
        require_valid(report)
        print(f"{args.stage}: {len(records)} valid records ({args.input})")
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
