#!/usr/bin/env python3
"""Run the frozen ChartQA A/B/C protocol against an OpenAI-compatible VLM."""

import argparse
import base64
import datetime as dt
import fcntl
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile


PROJECT = Path('/data/models2/mlm-post').resolve()
LOCK = PROJECT / 'experiments/chartqa-v2-phase7-20261205-203455/final_evaluation_lock.json'
FROZEN = PROJECT / 'experiments/chartqa-v2-sft-20261203-091450/dev-evaluator'
SPLITS = ('A', 'B', 'C')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def stamp():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=path.parent,
                                prefix='.' + path.name + '.', suffix='.tmp', delete=False) as handle:
            name = handle.name
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def write_json(path, value):
    atomic_write(path, lambda handle: handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n'))


def write_jsonl(path, rows):
    def writer(handle):
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    atomic_write(path, writer)


def checked_ref(ref):
    path = (PROJECT / ref['path']).resolve()
    require(path.is_relative_to(PROJECT) and path.is_file(), 'Missing or unsafe locked file: ' + ref['path'])
    require(sha(path) == ref['sha256'], 'Locked file hash differs: ' + ref['path'])
    return path


def load_protocol():
    lock = read_json(LOCK)
    for name, digest in lock['code_sha256'].items():
        require(sha(PROJECT / name) == digest, 'Locked evaluation code differs: ' + name)
    for name, digest in lock['grading']['dev_frozen_sources'].items():
        require(sha(FROZEN / name) == digest, 'Frozen evaluator differs: ' + name)
        if name.startswith('chartqa-cf-v2-repair/phase3/'):
            require(sha(PROJECT / name) == digest, 'Active scorer differs from frozen scorer: ' + name)
    data = {}
    for split in SPLITS:
        spec = lock['datasets'][split]
        source = checked_ref(spec['inputs']['structured'])
        index = checked_ref(spec['image_index'])
        root = (PROJECT / spec['image_root']).resolve()
        require(root.is_relative_to(PROJECT) and root.is_dir(), 'Unsafe image root: ' + split)
        rows = read_jsonl(source)
        images = read_jsonl(index)
        by_image = {item['image']: item for item in images}
        require(len(rows) == spec['rows'] and len({r['sample_id'] for r in rows}) == len(rows),
                'Input count or identity differs: ' + split)
        require(len(by_image) == len(images) == spec['image_count'], 'Image index differs: ' + split)
        for row in rows:
            require(set(row) == {'sample_id', 'messages', 'images'} and len(row['images']) == 1
                    and len(row['messages']) == 1 and row['messages'][0]['role'] == 'user'
                    and row['messages'][0]['content'].startswith('<image>\n')
                    and row['images'][0] in by_image, 'Invalid gold-free request: ' + row['sample_id'])
        data[split] = {'spec': spec, 'rows': rows, 'images': by_image, 'image_root': root}
    return lock, data


def clean_error(value, secret):
    return str(value).replace(secret, '[REDACTED]')[:1200]


def request_json(url, key, payload=None, timeout=900, retries=12):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
    headers = {'Authorization': 'Bearer ' + key}
    if data is not None:
        headers['Content-Type'] = 'application/json'
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            body = clean_error(error.read(2048).decode('utf-8', 'replace'), key)
            if error.code != 429 and error.code < 500:
                raise RuntimeError(f'HTTP {error.code}: {body}') from None
            problem = f'HTTP {error.code}: {body}'
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            problem = type(error).__name__ + ': ' + clean_error(error, key)
        if attempt == retries:
            raise RuntimeError(f'API failed after {retries} attempts: {problem}')
        delay = min(180, 2 ** min(attempt, 7)) + random.random()
        print(stamp(), 'API retry', attempt, clean_error(problem, key), 'waiting', round(delay, 1), 'seconds', flush=True)
        time.sleep(delay)


def model_check(base, model, key):
    payload = request_json(base + '/models', key, timeout=20, retries=3)
    matches = [item for item in payload.get('data', []) if item.get('id') == model]
    require(len(matches) == 1, 'Requested model is not uniquely available from this service')
    modes = matches[0].get('architecture', {}).get('input_modalities')
    require(modes is None or 'image' in modes, 'Service reports that this model cannot accept images')
    return matches[0]


def make_payload(row, dataset, model, max_tokens):
    relative = row['images'][0]
    image = (dataset['image_root'] / relative).resolve()
    require(image.is_relative_to(dataset['image_root']) and image.is_file(), 'Missing or unsafe image: ' + relative)
    raw = image.read_bytes()
    image_sha = hashlib.sha256(raw).hexdigest()
    require(image_sha == dataset['images'][relative]['sha256'], 'Image hash differs: ' + relative)
    if raw.startswith(b'\x89PNG\r\n\x1a\n'):
        mime = 'image/png'
    elif raw.startswith(b'\xff\xd8\xff'):
        mime = 'image/jpeg'
    else:
        raise RuntimeError('Unsupported image bytes: ' + relative)
    data_url = 'data:' + mime + ';base64,' + base64.b64encode(raw).decode('ascii')
    text = row['messages'][0]['content'].removeprefix('<image>\n')
    payload = {'model': model, 'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': data_url}}, {'type': 'text', 'text': text}]}],
        'temperature': 0.0, 'top_p': 1.0, 'seed': 42, 'max_tokens': max_tokens, 'stream': False}
    return payload, image_sha


def response_path(run, split, index):
    return run / 'responses' / split / f'{index:06d}.json'


def prior_responses(run, dataset, split):
    results = {}
    for index, row in enumerate(dataset['rows']):
        path = response_path(run, split, index)
        if path.exists():
            value = read_json(path)
            require(value['sample_id'] == row['sample_id'], 'Saved response has wrong identity: ' + str(path))
            require(isinstance(value.get('completion'), str), 'Saved completion is invalid: ' + str(path))
            results[index] = value
    return results


def predict(base, model, key, row, dataset, max_tokens, timeout):
    payload, image_sha = make_payload(row, dataset, model, max_tokens)
    start = time.monotonic()
    response = request_json(base + '/chat/completions', key, payload, timeout)
    choices = response.get('choices') or []
    require(len(choices) == 1, 'API did not return exactly one choice')
    if response.get('model'):
        require(response['model'] == model, 'API returned an unexpected model identity')
    choice = choices[0]
    message = choice.get('message') or {}
    completion = message.get('content')
    require(completion is None or isinstance(completion, str), 'API returned non-text completion')
    reasoning = message.get('reasoning_content') or message.get('reasoning') or ''
    require(isinstance(reasoning, str), 'API returned non-text reasoning')
    completion = (completion or '').replace(key, '[REDACTED]')
    reasoning = reasoning.replace(key, '[REDACTED]')
    usage = response.get('usage') or {}
    return {'sample_id': row['sample_id'], 'completion': completion, 'reasoning_content': reasoning,
            'finish_reason': choice.get('finish_reason'), 'model': response.get('model', model),
            'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': usage.get('completion_tokens'),
            'image_sha256': image_sha, 'seconds': round(time.monotonic() - start, 3), 'finished_at': stamp()}


def record_view(value):
    return {key: value[key] for key in ('sample_id', 'completion', 'finish_reason', 'prompt_tokens',
                                        'completion_tokens', 'image_sha256', 'seconds', 'finished_at')}


def score(run, lock, data, existing, limit=None):
    sys.path.insert(0, str(PROJECT / 'chartqa-cf-v2-repair/phase7'))
    import scoring7

    official = scoring7.open_author(lock)
    pair_meta = scoring7.read_jsonl(scoring7.assert_signature(lock['datasets']['B']['pair_metadata']))
    reports = {}
    for split in SPLITS:
        dataset = data[split]
        n = len(dataset['rows']) if limit is None else min(limit, len(dataset['rows']))
        require(all(i in existing[split] for i in range(n)), 'Missing responses for scoring: ' + split)
        predictions = [record_view(existing[split][i]) for i in range(n)]
        gold = read_jsonl(checked_ref(dataset['spec']['gold']))[:n]
        require([r['sample_id'] for r in gold] == [r['sample_id'] for r in predictions],
                'Scoring gold order differs: ' + split)
        if split == 'B':
            scoring7.check_gold(gold)
            pair_ids = {row['pair_id'] for row in gold}
            pairs = {row['pair_id']: row for row in pair_meta if row['role'] == 'test' and row['pair_id'] in pair_ids}
            graded = scoring7.fresh_rows(gold, predictions, pairs)
            if limit is None:
                report = scoring7.fresh_metrics(graded, dataset['spec']['denominators'])
            else:
                report = {'overall': scoring7.summarize(graded)['overall']}
        else:
            pixels = {name: value['pixel_sha256'] for name, value in dataset['images'].items()}
            excluded = set(dataset['spec']['registered_sensitivity_excluded_ids'])
            graded, report = scoring7.public_grade(split, gold, predictions, pixels, official, excluded)
        reports[split] = report
        if limit is None:
            write_jsonl(run / 'predictions' / (split + '.jsonl'), predictions)
            write_jsonl(run / 'graded' / (split + '.jsonl'), graded)
            write_json(run / 'metrics' / (split + '.json'), report)
        print(stamp(), 'scored', split, 'rows', n, flush=True)
    return reports


def run(args, key):
    run_dir = args.run_dir.resolve()
    require(run_dir.is_relative_to(PROJECT / 'experiments') and run_dir != PROJECT / 'experiments',
            'Run directory must be under the project experiments directory')
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = (run_dir / '.worker.lock').open('a')
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another worker already owns this run directory') from None
    lock, data = load_protocol()
    base = args.base_url.rstrip('/')
    require(base.startswith(('http://', 'https://')) and base.endswith('/v1'), 'Base URL must end in /v1')
    config = {'schema': 'chartqa-openai-vlm-eval-1', 'model': args.model, 'base_url': base,
              'evaluation_lock_sha256': sha(LOCK), 'worker_sha256': sha(Path(__file__).resolve()),
              'inputs': {s: data[s]['spec']['inputs']['structured']['sha256'] for s in SPLITS},
              'image_indices': {s: data[s]['spec']['image_index']['sha256'] for s in SPLITS},
              'sampling': {'temperature': 0.0, 'top_p': 1.0, 'seed': 42, 'max_tokens': args.max_tokens},
              'images': 'original bytes in OpenAI image_url data URL', 'prompts': 'phase7 frozen structured inputs',
              'reasoning': 'service default; returned reasoning_content is retained', 'workers': 1}
    manifest = run_dir / 'run_config.json'
    if manifest.exists():
        require(read_json(manifest) == config, 'Run configuration changed; choose another output directory')
    else:
        write_json(manifest, config)
    service = model_check(base, args.model, key)
    write_json(run_dir / 'service_model.json', {'checked_at': stamp(), 'model': service})
    existing = {s: prior_responses(run_dir, data[s], s) for s in SPLITS}
    totals = {s: len(data[s]['rows']) for s in SPLITS}
    counts = {s: len(existing[s]) for s in SPLITS}

    def progress(state, **extra):
        write_json(run_dir / 'progress.json', {'state': state, 'updated_at': stamp(), 'counts': dict(counts),
                   'totals': totals, 'pid': os.getpid(), 'process_group': os.getpgrp(), **extra})

    progress('running')
    try:
        maximum = max(totals.values()) if not args.smoke_per_split else args.smoke_per_split
        for index in range(maximum):
            for split in SPLITS:
                rows = data[split]['rows']
                if index >= len(rows) or index in existing[split]:
                    continue
                row = rows[index]
                progress('running', current={'split': split, 'index': index, 'sample_id': row['sample_id']})
                value = predict(base, args.model, key, row, data[split], args.max_tokens, args.timeout)
                path = response_path(run_dir, split, index)
                require(not path.exists(), 'Response unexpectedly exists: ' + str(path))
                write_json(path, value)
                existing[split][index] = value
                counts[split] += 1
                progress('running', last={'split': split, 'sample_id': row['sample_id'], 'seconds': value['seconds'],
                                         'finish_reason': value['finish_reason'], 'completion_tokens': value['completion_tokens'],
                                         'reasoning_chars': len(value['reasoning_content'])})
                print(stamp(), split, counts[split], '/', totals[split], row['sample_id'],
                      'seconds', value['seconds'], 'finish', value['finish_reason'],
                      'tokens', value['completion_tokens'], 'reasoning_chars', len(value['reasoning_content']), flush=True)
        if args.smoke_per_split:
            require(args.smoke_per_split == 2, 'Smoke scoring expects the first complete B pair')
            reports = score(run_dir, lock, data, existing, limit=args.smoke_per_split)
            write_json(run_dir / 'smoke_validation.json', {'rows_per_split': args.smoke_per_split,
                       'validated_at': stamp(), 'overall': {s: reports[s]['overall'] for s in SPLITS}})
            progress('smoke_passed')
            print(stamp(), 'smoke validation passed', counts, flush=True)
            return
        require(counts == totals, 'Not all predictions were completed')
        progress('scoring')
        reports = score(run_dir, lock, data, existing)
        write_json(run_dir / 'summary.json', {'completed_at': stamp(), 'model': args.model,
                   'evaluation_lock_sha256': sha(LOCK), 'counts': counts,
                   'overall': {s: reports[s]['overall'] for s in SPLITS},
                   'metrics_files': {s: f'metrics/{s}.json' for s in SPLITS},
                   'graded_files': {s: f'graded/{s}.jsonl' for s in SPLITS}})
        progress('completed')
        print(stamp(), 'all evaluation and scoring complete', flush=True)
    except BaseException as error:
        progress('failed', error=clean_error(type(error).__name__ + ': ' + str(error), key))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8080/v1')
    parser.add_argument('--model', default='qwen3.8-flash-next-unsloth-ud-q4_k_xl')
    parser.add_argument('--max-tokens', type=int, default=32768)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--smoke-per-split', type=int, default=0, choices=(0, 2))
    parser.add_argument('--key-fd', type=int)
    args = parser.parse_args()
    require(args.max_tokens > 0 and args.timeout > 0, 'Invalid token limit or timeout')
    if args.key_fd is not None:
        with os.fdopen(args.key_fd, 'r', encoding='utf-8') as handle:
            key = handle.read().strip()
    else:
        key = os.environ.pop('CHARTQA_API_KEY', '')
    require(bool(key), 'Provide the API key via CHARTQA_API_KEY or an inherited --key-fd')
    try:
        run(args, key)
    except Exception as error:
        print(stamp(), 'FAILED:', clean_error(type(error).__name__ + ': ' + str(error), key), file=sys.stderr, flush=True)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
