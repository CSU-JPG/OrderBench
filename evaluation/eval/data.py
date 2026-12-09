"""Validate and prepare the five-frame benchmark metadata."""
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import random

from .io import read_json, reject_constant

FRAME_COUNT = 5


def valid_permutation(value):
    return (isinstance(value, list) and len(value) == FRAME_COUNT
            and all(type(x) is int for x in value)
            and set(value) == set(range(1, FRAME_COUNT + 1)))


def resolve_image(root, relative):
    if not isinstance(relative, str) or not relative or '\\' in relative:
        raise ValueError('Image paths must be nonempty relative POSIX paths')
    p = PurePosixPath(relative)
    if p.is_absolute() or PureWindowsPath(relative).drive or '..' in p.parts:
        raise ValueError('Image path escapes the dataset root: ' + relative)
    root = Path(root).resolve()
    target = (root / relative).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        raise ValueError('Image symlink escapes the dataset root: ' + relative)
    return target


def load_records(path, allow_empty=False):
    path = Path(path)
    if path.suffix.lower() == '.jsonl':
        with path.open(encoding='utf-8-sig') as f:
            records = [json.loads(line,parse_constant=reject_constant) for line in f if line.strip()]
    else:
        records = read_json(path)
    if not isinstance(records, list) or (not records and not allow_empty):
        raise ValueError('Expected a nonempty JSON array or JSONL file')
    index_records(records)
    return records


def index_records(records):
    result = {}
    for item in records:
        if not isinstance(item, dict) or not isinstance(item.get('id'), str) or not item['id'].strip():
            raise ValueError('Each record requires a nonempty string id')
        if item['id'] in result:
            raise ValueError('Duplicate id: ' + item['id'] + '; evaluate domains separately')
        result[item['id']] = item
    return result


def validate_categories(item):
    return [name+' must be a nonempty string' for name in ('type','subtype')
            if name in item and (not isinstance(item[name],str) or not item[name].strip())]


def validate_record(item, image_root=None, task=None, verify_images=False):
    errors = []
    if not isinstance(item, dict):
        return ['Record must be an object']
    if not isinstance(item.get('id'), str) or not item['id'].strip():
        errors.append('id must be a nonempty string')
    errors.extend(validate_categories(item))
    ordered = item.get('selected_images')
    shuffled = item.get('shuffled_images')
    for name, values in [('selected_images', ordered), ('shuffled_images', shuffled)]:
        if task == 'future-frame' and name == 'shuffled_images':
            continue
        if (not isinstance(values, list) or len(values) != FRAME_COUNT
                or not all(isinstance(x, str) and x for x in values) or len(set(values)) != FRAME_COUNT):
            errors.append(name + ' must contain five distinct image paths')
    if errors:
        return errors
    if task != 'future-frame':
        if set(ordered) != set(shuffled):
            errors.append('selected_images and shuffled_images contain different frames')
        elif not valid_permutation(item.get('order')):
            errors.append('order must be a permutation of integers 1..5')
        elif [shuffled[i-1] for i in item['order']] != ordered:
            errors.append('order is not the inverse permutation of shuffled_images')
    block = item.get('block_images', [])
    if not isinstance(block, list) or not all(isinstance(x, str) for x in block):
        errors.append('block_images must be a list of image paths')
        block = []
    if block and (len(block) not in (2, 3) or not any(ordered[i:i+len(block)] == block for i in range(FRAME_COUNT-len(block)+1))):
        errors.append('block_images must be an ordered consecutive block of 2 or 3 selected frames')
    if task == 'ordering-block' and not block:
        errors.append('The block protocol requires block_images')
    context = item.get('global_annotation', '')
    if not isinstance(context, str):
        errors.append('global_annotation must be a string')
    elif task in ('ordering-global', 'progress', 'future-frame') and not context.strip():
        errors.append('This protocol requires global_annotation')
    # Validate all metadata paths; inference only opens frames passed by the protocol.
    paths = ordered + ([] if task == 'future-frame' else shuffled) + block
    for relative in dict.fromkeys(paths):
        try:
            p = resolve_image(image_root or '.', relative)
            if image_root is not None and not p.is_file():
                errors.append('Missing image: ' + relative)
            elif image_root is not None and verify_images:
                from PIL import Image
                with Image.open(p) as im:
                    im.verify()
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    return errors


def chronological_images(item, frames_field=None):
    """Read explicit chronological metadata without sorting or guessing filenames."""
    fields=('selected_images','image_paths','image_paths_main')
    if frames_field is not None:
        if frames_field not in fields or frames_field not in item:
            raise ValueError('The requested chronological frames field is missing')
        selected=item[frames_field]
    else:
        present=[item[field] for field in fields if field in item]
        if not present:
            raise ValueError('Provide selected_images, image_paths or image_paths_main in chronological order')
        if any(value!=present[0] for value in present[1:]):
            raise ValueError('Chronological image fields conflict; choose --frames-field explicitly')
        selected=present[0]
    if (not isinstance(selected,list) or len(selected)!=FRAME_COUNT
            or not all(isinstance(x,str) and x for x in selected) or len(set(selected))!=FRAME_COUNT):
        raise ValueError('Provide exactly five distinct chronological image paths')
    return list(selected)


def select_records(records, ids):
    """Create an exact externally specified subset, retaining requested order."""
    if not isinstance(ids,list) or not ids or not all(isinstance(x,str) and x.strip() for x in ids):
        raise ValueError('Subset IDs must be a nonempty JSON array of strings')
    if len(set(ids))!=len(ids):
        raise ValueError('Subset IDs contain duplicates')
    indexed=index_records(records)
    missing=[sid for sid in ids if sid not in indexed]
    if missing:
        raise ValueError('Subset IDs absent from input: '+', '.join(missing[:10]))
    return [copy.deepcopy(indexed[sid]) for sid in ids]


def prepare_record(item, seed, block_size=None, frames_field=None):
    """Shuffle trusted chronological frames; never infer chronology from filenames."""
    result = copy.deepcopy(item)
    selected = chronological_images(result,frames_field)
    result['selected_images']=selected
    if not isinstance(result.get('id'), str) or not result['id']:
        raise ValueError('A nonempty id is required')
    rng = random.Random(int.from_bytes(hashlib.sha256((str(seed)+'\0'+result['id']).encode('utf-8')).digest(), 'big'))
    shuffled = list(selected)
    while shuffled == selected:
        rng.shuffle(shuffled)
    result['shuffled_images'] = shuffled
    result['order'] = [shuffled.index(p)+1 for p in selected]
    size = block_size if block_size is not None else rng.choice((2, 3))
    if size not in (2, 3):
        raise ValueError('block_size must be 2 or 3')
    start = rng.randrange(FRAME_COUNT-size+1)
    result['block_images'] = selected[start:start+size]
    errors = validate_record(result)
    if errors:
        raise ValueError('; '.join(errors))
    return result
