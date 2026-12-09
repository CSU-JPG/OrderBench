"""UTF-8 JSON I/O with atomic writes."""
import json
import hashlib
import os
from pathlib import Path
import tempfile


def content_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()


def file_digest(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def reject_constant(value):
    raise ValueError('Nonfinite JSON number is not allowed: '+value)


def read_json(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return json.load(f,parse_constant=reject_constant)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            if path.suffix.lower() == '.jsonl':
                for row in value if isinstance(value,list) else [value]:
                    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            else:
                json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
