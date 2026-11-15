#!/usr/bin/env python3
"""Step 208c: package SUTRADHAR tokenizer *without* requiring a tokenizer runtime.

Read-only static check of the exact serialized tokenizer + HF configuration.
The DGX tokenizers / transformers wheels may not understand newer tokenizers JSON.
No encode/decode tests are claimed: those require a compatible tokenizer runtime.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

FILES = (
    'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
    'added_tokens.json', 'vocab.json', 'merges.txt',
)
EXPECTED = {'bos_token': 0, 'eos_token': 1, 'pad_token': 2}


def token_label(obj):
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get('content'), str):
        return obj['content']
    return None


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def get_vocabulary(raw):
    model = raw.get('model') or {}
    model_vocab = model.get('vocab')
    if not isinstance(model_vocab, dict) or not model_vocab:
        raise RuntimeError('Expected tokenizer.json model.vocab dictionary; inspect tokenizer format (no assumptions made)')

    # Map token string -> id, checking IDs explicitly without trying to instantiate a tokenizer.
    tokens = {}
    for token, id_value in model_vocab.items():
        if isinstance(id_value, bool) or not isinstance(id_value, int):
            raise RuntimeError(f'Non-integer base token ID: {token!r} -> {id_value!r}')
        tokens[str(token)] = id_value

    for entry in raw.get('added_tokens', []):
        if not isinstance(entry, dict):
            raise RuntimeError('Malformed tokenizer.json added_tokens entry')
        name, number = entry.get('content'), entry.get('id')
        if not isinstance(name, str) or isinstance(number, bool) or not isinstance(number, int):
            raise RuntimeError(f'Malformed added token: {entry!r}')
        if name in tokens and tokens[name] != number:
            raise RuntimeError(f'Conflicting token IDs between base and added: {name!r}')
        tokens[name] = number

    ids = set(tokens.values())
    if len(ids) != 32000 or ids != set(range(32000)):
        raise RuntimeError(
            f'Tokenizer serialized IDs are not exactly 0..31999: '
            f'unique_ids={len(ids)}, min={min(ids) if ids else None}, max={max(ids) if ids else None}'
        )
    return tokens, len(model_vocab), len(raw.get('added_tokens', []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    folder = a.folder.resolve()
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    if a.out.exists():
        raise FileExistsError(f'Refusing to overwrite: {a.out}')

    cfg = load_json(folder / 'tokenizer_config.json')
    raw = load_json(folder / 'tokenizer.json')
    spath = folder / 'special_tokens_map.json'
    specials = load_json(spath) if spath.is_file() else {}
    tokens, model_vocab_size, added_count = get_vocabulary(raw)

    observed = {}
    for key, required_id in EXPECTED.items():
        config_value = cfg.get(key)
        map_value = specials.get(key)
        from_config = token_label(config_value)
        from_map = token_label(map_value)
        if from_config and from_map and from_config != from_map:
            raise RuntimeError(f'Conflicting {key} labels in config and map: {from_config!r} vs {from_map!r}')
        label = from_config or from_map
        if not label:
            raise RuntimeError(f'Missing {key} token label in tokenizer config / special token map')
        actual_id = tokens.get(label)
        declared = cfg.get(key + '_id')
        if actual_id != required_id:
            raise RuntimeError(f'{key} actual serialized ID {actual_id} != expected {required_id}: {label!r}')
        if declared is not None and (str(declared) != str(required_id)):
            raise RuntimeError(f'{key} config *_id {declared!r} != {required_id}')
        observed[key] = {'token': label, 'id': actual_id, 'config_id': declared}

    payloads = {name: (folder / name).read_bytes() for name in FILES if (folder / name).is_file()}
    digest = {name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()}
    manifest = {
        'status': 'STATIC_TOKENIZER_METADATA_PASS',
        'verification_scope': 'serialized vocabulary IDs and BOS/EOS/PAD labels (NO encode/decode runtime test)',
        'unique_ids': 32000,
        'model_vocab_entries': model_vocab_size,
        'added_token_entries': added_count,
        'specials': observed,
        'files_sha256': digest,
        'source_files_unchanged': True,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.out, mode='x', compression=zipfile.ZIP_DEFLATED) as z:
        for name, content in payloads.items():
            z.writestr(name, content)
        z.writestr('verification_manifest.json', json.dumps(manifest, indent=2, ensure_ascii=False).encode('utf-8'))

    print('ORIGINAL_TOKENIZER_MAPPING_PASS', json.dumps({'vocab_size': 32000, 'specials': observed}, ensure_ascii=False), flush=True)
    print('TOKENIZER_BEHAVIORAL_ROUNDTRIP', 'NOT_TESTED_LOADER_INCOMPATIBLE', flush=True)
    print('TOKENIZER_PACKAGE', a.out, 'BYTES', a.out.stat().st_size, 'FILES', list(payloads), flush=True)
    print('TOKENIZER_ARCHIVE_SHA256', hashlib.sha256(a.out.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
