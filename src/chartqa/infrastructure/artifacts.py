import hashlib
import json
from datetime import datetime
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now().astimezone().isoformat()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def read_jsonl(path):
    with Path(path).open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf8')


def write_jsonl(path, rows):
    with Path(path).open('x', encoding='utf8') as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def by_id(rows, key):
    index = {row[key]: row for row in rows}
    require(len(index) == len(rows), 'Duplicate ' + key)
    return index
