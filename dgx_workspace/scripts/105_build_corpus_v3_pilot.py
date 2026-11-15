#!/usr/bin/env python3
"""Create a deterministic, language-balanced Corpus v3 *candidate* pilot.

Produces uint16 arrays of 1024-token rows compatible with LABS/PQH caches.
Each source document is consumed at most once; long docs may span rows.
A small tail is explicitly EOS-filled, never silently truncating documents.
No training or modification of input files is performed.
"""
import argparse
import hashlib
import json
import os
from array import array
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SOURCES = {
    'hi': 'data/hindi_v3_candidate/train.jsonl',
    'pa': 'data/punjabi_v3_clean_candidate/train.jsonl',
    'en': 'data/english_v3_candidate/train.jsonl',
    'hinglish': 'data/hinglish_v3_clean_candidate/train.jsonl',
}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def build_offsets(path):
    offsets = array('Q')
    digest = hashlib.sha256()
    with path.open('rb') as fh:
        while True:
            pos = fh.tell()
            line = fh.readline()
            if not line:
                break
            digest.update(line)
            if line.strip():
                offsets.append(pos)
    return offsets, digest.hexdigest()


def encode_batch(tok, batch):
    encoded = tok(batch, add_special_tokens=False,
                  return_attention_mask=False,
                  return_token_type_ids=False,
                  truncation=False)['input_ids']
    assert len(encoded) == len(batch)
    return encoded


def make_stream(tok, name, source, destination, block, blocks, seed, eos):
    wanted = block * blocks
    offsets, source_hash = build_offsets(source)
    assert offsets, f'No source records: {source}'
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(offsets))
    stream = np.memmap(destination, mode='w+', dtype='<u2', shape=(blocks, block))
    flat = stream.reshape(-1)
    cursor = 0
    used = 0
    skipped_at_tail = 0
    considered_at_tail = 0
    tail_mode = False
    docs_longer_than_block = 0
    eos_written = 0
    longest_doc = 0
    pending = []
    finished = False

    def consume():
        nonlocal cursor, used, skipped_at_tail, considered_at_tail
        nonlocal tail_mode, docs_longer_than_block, eos_written
        nonlocal longest_doc, finished
        if not pending or finished:
            pending.clear()
            return
        texts = [x[1] for x in pending]
        ids = encode_batch(tok, texts)
        for sequence in ids:
            if finished:
                break
            assert isinstance(sequence, list)
            n = len(sequence) + 1
            longest_doc = max(longest_doc, n)
            if sequence:
                assert min(sequence) >= 0 and max(sequence) < 32000
            remaining = wanted - cursor
            if n > remaining:
                tail_mode = True
                skipped_at_tail += 1
                considered_at_tail += 1
                if considered_at_tail >= 2048:
                    finished = True
                continue
            if tail_mode:
                considered_at_tail += 1
            if n > block:
                docs_longer_than_block += 1
            if sequence:
                flat[cursor:cursor + len(sequence)] = np.asarray(sequence, dtype='<u2')
            flat[cursor + len(sequence)] = eos
            cursor += n
            eos_written += 1
            used += 1
            if cursor == wanted or (tail_mode and considered_at_tail >= 2048):
                finished = True
        pending.clear()

    with source.open('rb') as fh:
        for j in order:
            if finished:
                break
            fh.seek(int(offsets[int(j)]))
            row = json.loads(fh.readline())
            s = row.get('text', '')
            if not isinstance(s, str) or not s.strip():
                continue
            pending.append((int(j), s))
            if len(pending) >= 128:
                consume()
        consume()
    if not finished and cursor < wanted and not tail_mode:
        raise RuntimeError(f'{name}: insufficient unique source tokens: {cursor}/{wanted}')
    pad_eos = wanted - cursor
    if pad_eos:
        # At most the remaining few positions of the *last* stream row.
        # This is explicit synthetic EOS padding, NOT source-document truncation.
        assert tail_mode and pad_eos < max(longest_doc, 1)
        flat[cursor:wanted] = eos
        cursor = wanted
    assert cursor == wanted
    stream.flush()
    del flat, stream
    result = {
        'source_file': str(source),
        'source_sha256': source_hash,
        'available_source_records': len(offsets),
        'unique_documents_used': used,
        'documents_longer_than_block_used': docs_longer_than_block,
        'max_document_positions_seen': longest_doc,
        'source_eos_positions': eos_written,
        'tail_documents_skipped_without_partial_use': skipped_at_tail,
        'artificial_eos_tail_positions': pad_eos,
        'rows': blocks,
        'token_positions': wanted,
        'stream_sha256': sha256(destination),
    }
    print('STREAM_COMPLETE', name, json.dumps(result), flush=True)
    return result


def build(root, dest, blocks, block, seed, tok):
    assert block == 1024, 'LABS/PQH cache contract requires 1024 positions per row'
    assert blocks > 0
    assert len(tok) == 32000, 'Original tokenizer vocabulary expected (32,000)'
    assert tok.eos_token_id == 1 and tok.bos_token_id == 0 and tok.pad_token_id == 2, (
        'Original tokenizer BOS/EOS/PAD IDs must be 0/1/2')
    assert not dest.exists(), f'Destination exists; refusing overwrite: {dest}'
    building = dest.with_name(dest.name + '.building')
    assert not building.exists(), f'Incomplete build exists; inspect first: {building}'
    sources = {lang: root / rel for lang, rel in SOURCES.items()}
    assert all(p.is_file() for p in sources.values()), 'One or more candidate JSONL files missing'
    tokenizer_path = root / 'tokenizer/sutradhar_hf/tokenizer.json'
    assert tokenizer_path.is_file()
    building.mkdir(parents=True)
    stats = {}
    stream_memmaps = {}
    for i, (lang, source) in enumerate(sources.items()):
        filename = building / f'{lang}_1024.bin'
        stats[lang] = make_stream(tok, lang, source, filename, block, blocks, seed + i * 101, 1)
        stream_memmaps[lang] = np.memmap(filename, dtype='<u2', mode='r', shape=(blocks, block))

    labels = np.repeat(np.arange(len(sources), dtype=np.uint8), blocks)
    mix_rng = np.random.default_rng(seed + 99991)
    mix_rng.shuffle(labels)
    per_stream_order = {lang: mix_rng.permutation(blocks) for lang in sources}
    cursors = {lang: 0 for lang in sources}
    names = list(sources)
    mixed_path = building / 'train_1024.bin'
    mixed = np.memmap(mixed_path, dtype='<u2', mode='w+',
                      shape=(len(labels), block))
    for i, lab in enumerate(labels):
        lang = names[int(lab)]
        j = int(per_stream_order[lang][cursors[lang]])
        mixed[i] = stream_memmaps[lang][j]
        cursors[lang] += 1
    mixed.flush()
    del mixed, stream_memmaps
    assert all(value == blocks for value in cursors.values())
    manifest = {
        'status': 'CANDIDATE_PILOT_NOT_QA_APPROVED',
        'ready_for_training': False,
        'training_experiment_only': True,
        'warning': 'Linguistic quality, near-duplicate leakage, privacy and source licenses remain incomplete.',
        'tokenizer': 'Original SUTRADHAR 32K',
        'tokenizer_sha256': sha256(tokenizer_path),
        'bos_id': 0, 'eos_id': 1, 'pad_id': 2, 'vocab_size': 32000,
        'seed': seed, 'sequence_length': block,
        'blocks_per_language': blocks,
        'total_blocks': len(labels),
        'total_token_positions': len(labels) * block,
        'cache_dtype': '<u2',
        'cache_shape': [len(labels), block],
        'language_token_shares': {lang: 1 / len(sources) for lang in sources},
        'streams': stats,
        'mixed_cache_path': str(dest / 'train_1024.bin'),
        'mixed_cache_sha256': sha256(mixed_path),
        'packing_policy': (
            'Seeded random ordering without source-document repetition; full documents '
            'may span 1024-token rows; no document is partially used at stream end; '
            'unfilled final positions contain explicit EOS padding.'
        ),
    }
    (building / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    os.rename(building, dest)
    assert (dest / 'train_1024.bin').stat().st_size == len(labels) * block * 2
    print('CORPUS_V3_PILOT_PACK_COMPLETE', flush=True)
    print('CACHE', dest / 'train_1024.bin', flush=True)
    print('MANIFEST', dest / 'manifest.json', flush=True)
    print('BLOCKS', len(labels), flush=True)
    print('TOTAL_POSITIONS', len(labels) * block, flush=True)
    print('STATUS', manifest['status'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--dest', type=Path, default=None)
    parser.add_argument('--blocks-per-language', type=int, default=8000)
    parser.add_argument('--block', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    root = args.root.resolve()
    dest = args.dest or (root / 'packed/multilingual_v3_pilot_32m_8000')
    if not dest.is_absolute():
        dest = root / dest
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        str(root / 'tokenizer/sutradhar_hf'), use_fast=True, local_files_only=True)
    build(root, dest, args.blocks_per_language, args.block, args.seed, tok)

if __name__ == '__main__':
    main()
