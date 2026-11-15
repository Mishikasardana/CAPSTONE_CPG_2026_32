#!/usr/bin/env python3
"""SUTRADHAR 212 v2 — read-only packed-cache exact token window screen.

Screens the 79 Script202 evaluation documents against V1, V3 and V6 packed
training caches using the current verified SUTRADHAR tokenizer. Scans *all*
16- and 32-token windows within every 1024-token row (no sampled anchors).
Also searches for exact full-document token strings within single cache rows.

A match proves presence in the cache, not that a specific SGD update saw it.
No match is NOT proof of independent evaluation: prior checkpoints, different
encodings, raw text near duplicates, or tokenizer-training exposure may remain.
Does not load checkpoints, train, download, or change existing results.

Usage:
  python external_sources/212_sutradhar_ancestral_cache_token_screen_v2.py --self-test
  python -u external_sources/212_sutradhar_ancestral_cache_token_screen_v2.py
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import datetime as dt
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import sys
import time

os.umask(0o077)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/sutradhar_212_ancestral_cache_token_screen_v2'
CAND = ROOT / 'runs/sutradhar_196_matched_benchmark_candidates_v1/matched_eval_candidates_PRIVATE.jsonl'
IDS = ROOT / 'runs/sutradhar_197_hindi_punjabi_v6_benchmark_v1/scored_sample_ids_PRIVATE.json'
REF = ROOT / 'runs/sutradhar_202_qwen_matched_bpb_v1/report.json'
TOK = ROOT / 'tokenizer/sutradhar_hf/tokenizer.json'
PAIRED = ROOT / 'runs/sutradhar_202_qwen_matched_bpb_v1/paired_scores_PRIVATE.json'
BASE = 1000003
MASK = (1 << 64) - 1
WIDTHS = (16, 32)
CACHES = (
    ('v1_early_training', 'packed/multilingual_v1'),
    ('v3_inherited_training', 'packed/multilingual_v3_pilot_32m_8000'),
    ('v6_continuation_training', 'packed/sutradhar_v6_gov_privacy_filtered_4x2048_v2'),
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest_file(path, block=8 * 1024 * 1024):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def rolling_hash_py(tokens):
    h = 0
    for t in tokens:
        h = ((h * BASE) + (int(t) + 1)) & MASK
    return h


def build_eval_window_index(docs, width):
    """64-bit rolling hashes index; all matches are checked token-by-token."""
    idx = defaultdict(list)
    for di, doc in enumerate(docs):
        ids = doc['tokens']
        if len(ids) < width:
            continue
        power = pow(BASE, width - 1, 1 << 64)
        h = rolling_hash_py(ids[:width])
        idx[h].append((di, 0))
        for pos in range(1, len(ids) - width + 1):
            h = ((h - (ids[pos - 1] + 1) * power) * BASE + ids[pos + width - 1] + 1) & MASK
            idx[h].append((di, pos))
    return idx


def scan_window_hashes(arr, windows_index, width, hits, chunk_rows=512):
    """Hash every within-row token window; confirm matches by exact IDs."""
    import numpy as np
    keys = np.fromiter(windows_index, dtype=np.uint64)
    if not len(keys):
        return {'windows_checked': 0, 'hash_candidates_checked': 0, 'exact_hits': 0}
    p = np.uint64(pow(BASE, width - 1, 1 << 64))
    b = np.uint64(BASE)
    checked = 0
    candidate_count = 0
    hit_count = 0
    row_count, cols = arr.shape
    for start in range(0, row_count, chunk_rows):
        part = arr[start:start + chunk_rows]
        n = len(part)
        count = cols - width + 1
        hashes = np.empty((n, count), dtype=np.uint64)
        h = np.zeros(n, dtype=np.uint64)
        with np.errstate(over='ignore'):
            for j in range(width):
                h = h * b + part[:, j].astype(np.uint64) + np.uint64(1)
            hashes[:, 0] = h
            for j in range(1, count):
                h = (
                    (h - (part[:, j - 1].astype(np.uint64) + np.uint64(1)) * p) * b
                    + part[:, j + width - 1].astype(np.uint64) + np.uint64(1)
                )
                hashes[:, j] = h
        checked += n * count
        mask = np.isin(hashes, keys, assume_unique=False, kind='sort')
        ii, jj = np.nonzero(mask)
        candidate_count += len(ii)
        for local_row, pos in zip(ii.tolist(), jj.tolist()):
            hv = int(hashes[local_row, pos])
            sequence = part[local_row, pos:pos + width]
            for di, offset in windows_index.get(hv, ()):
                expected = hits['docs'][di]['tokens'][offset:offset + width]
                if np.array_equal(sequence, expected):
                    hits['matching_docs'][width].add(di)
                    hit_count += 1
                    if len(hits['examples'][width][di]) < 3:
                        hits['examples'][width][di].append({
                            'row': start + local_row, 'position': pos,
                            'eval_token_offset': offset,
                        })
        if (start // chunk_rows) % 16 == 0 or start + n == row_count:
            print('  TOKEN_WINDOW_PROGRESS', width, min(start + n, row_count), '/', row_count, flush=True)
    return {'windows_checked': checked, 'hash_candidates_checked': candidate_count,
            'exact_hits': hit_count}


def search_full_docs(path, docs, row_tokens):
    """Search cache bytes, rejecting misalignment and cross-row false positives."""
    import struct
    result = {}
    row_bytes = row_tokens * 2
    with path.open('rb') as f:
        with mmap.mmap(f.fileno(), length=0, access=mmap.ACCESS_READ) as data:
            for di, doc in enumerate(docs):
                tokens = doc['tokens']
                if not tokens or len(tokens) > row_tokens:
                    result[di] = {'searched': False, 'found': False,
                                  'reason': 'empty_or_longer_than_one_cache_row'}
                    continue
                needle = struct.pack('<' + 'H' * len(tokens), *tokens)
                offset = data.find(needle)
                found = None
                while offset != -1:
                    if offset % 2 == 0 and (offset % row_bytes) + len(needle) <= row_bytes:
                        found = {'row': offset // row_bytes, 'position': (offset % row_bytes) // 2}
                        break
                    offset = data.find(needle, offset + 1)
                result[di] = {'searched': True, 'found': found is not None, 'first_match': found}
    return result


def read_documents():
    from tokenizers import Tokenizer
    ref = json.loads(REF.read_text(encoding='utf-8'))
    require(ref.get('same_exact_texts_for_both_models') is True,
            'Script202 not verified as same-text comparison')
    require(digest_file(CAND) == ref.get('dataset_sha256'), 'Candidate dataset hash changed')
    sel = json.loads(IDS.read_text(encoding='utf-8'))
    require(len(sel['hi']) == 35 and len(sel['pa']) == 44, 'Unexpected selected document counts')
    needed = set(sel['hi'] + sel['pa'])
    require(len(needed) == 79, 'Duplicate evaluation selection IDs')
    rows = {}
    with CAND.open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            sid = r['sample_id']
            if sid in needed:
                require(sid not in rows, 'Duplicate candidate ID')
                rows[sid] = r
    require(set(rows) == needed, 'Selected document not found in candidate source')
    # Read the exact tokenizer.json used for the cache, independent of
    # Transformers' version-sensitive AutoTokenizer class dispatch.
    tokenizer = Tokenizer.from_file(str(TOK))
    require(tokenizer.get_vocab_size(with_added_tokens=True) == 32000,
            'Unexpected tokenizer vocabulary size')
    v3_manifest = json.loads((ROOT / 'packed/multilingual_v3_pilot_32m_8000/manifest.json').read_text(encoding='utf-8'))
    require(v3_manifest.get('bos_id') == 0 and tokenizer.id_to_token(0) is not None,
            'Tokenizer BOS manifest/token-ID mismatch')
    # Compare every document length and byte count with the original model
    # scoring run: a tokenizer-version regression must fail closed.
    prior = json.loads(PAIRED.read_text(encoding='utf-8'))
    require(isinstance(prior.get('sutradhar'), list), 'Missing Script202 paired SUTRADHAR scores')
    prior_by_id = {entry['sample_id']: entry for entry in prior['sutradhar']}
    require(len(prior_by_id) == len(prior['sutradhar']) == 79, 'Unexpected Script202 paired score count')
    require(set(prior_by_id) == needed, 'Script202 selected IDs changed')
    docs = []
    for lang in ('hi', 'pa'):
        for sid in sel[lang]:
            r = rows[sid]
            require(r['language'] == lang, 'Language mismatch')
            text = r['text']
            calc = hashlib.sha256(' '.join(text.casefold().split()).encode('utf-8')).hexdigest()
            require(calc == sid, 'Sample-ID/text integrity mismatch')
            encoded = tokenizer.encode(text, add_special_tokens=False).ids
            decoded = tokenizer.decode(encoded, skip_special_tokens=False)
            require(bool(encoded) and decoded == text, 'Tokenizer roundtrip failed')
            require(max(encoded) < 32000, 'Out-of-range token')
            previous = prior_by_id[sid]
            require(len(encoded) == previous['model_tokens'],
                    'Token count does not reproduce Script202 for selected document')
            require(len(text.encode('utf-8')) == previous['utf8_bytes'],
                    'Byte count does not reproduce Script202 for selected document')
            docs.append({'sample_id': sid, 'language': lang, 'tokens': encoded,
                         'bytes': len(text.encode('utf-8'))})
    return docs, ref


def get_caches():
    result = []
    toksha = digest_file(TOK)
    for label, dirname in CACHES:
        path = ROOT / dirname
        manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
        cache = path / 'train_1024.bin'
        require(cache.is_file(), f'Missing cache {cache}')
        require(manifest['sequence_length'] == 1024, f'Unexpected row width {dirname}')
        total = int(manifest['total_blocks'])
        require(total > 0 and cache.stat().st_size == total * 1024 * 2,
                f'Cache shape/size mismatch {dirname}')
        recorded = manifest['mixed_cache_sha256']
        actual = digest_file(cache)
        require(actual == recorded, f'Cache SHA mismatch {dirname}')
        if 'tokenizer_sha256' in manifest:
            require(manifest['tokenizer_sha256'] == toksha,
                    f'Tokenizer snapshot mismatch {dirname}')
        if label == 'v3_inherited_training':
            progress = json.loads((ROOT / 'runs/sutradhar_original_tok_v3_long_5000step_v1/progress.json').read_text())
            require(progress['data_sha256'] == actual, 'V3 checkpoint/cache lineage mismatch')
        result.append({'label': label, 'cache': cache, 'sha256': actual, 'blocks': total,
                       'tokenizer_fingerprint_verified': ('tokenizer_sha256' in manifest),
                       'cache_status': manifest.get('status', 'unspecified')})
    return result, toksha


def main():
    import numpy as np
    require(not OUT.exists(), f'OUTPUT_EXISTS {OUT}')
    for path in (CAND, IDS, REF, TOK, PAIRED):
        require(path.is_file(), f'MISSING_INPUT {path}')
    docs, source_report = read_documents()
    caches, toksha = get_caches()
    print('SCRIPT212_TOKENIZER_BACKEND', 'tokenizers.Tokenizer.from_file', flush=True)
    print('SCRIPT212_PAIRED_SCORE_TOKEN_COUNTS', 'MATCH', flush=True)
    print('SCRIPT212_DOCUMENTS', len(docs), 'LANG_COUNTS', {'hi': 35, 'pa': 44}, flush=True)
    print('SCRIPT212_CACHE_LIST', [r['label'] for r in caches], flush=True)
    print('SCRIPT212_WINDOW_POLICY', 'ALL within-row 16- and 32-token windows; exact full-document patterns', flush=True)
    indexes = {w: build_eval_window_index(docs, w) for w in WIDTHS}
    print('SCRIPT212_EVAL_WINDOW_HASHES', {w: len(indexes[w]) for w in WIDTHS}, flush=True)
    results = {}
    begin = time.perf_counter()
    for cache_meta in caches:
        label = cache_meta['label']
        print('SCANNING', label, flush=True)
        data = np.memmap(cache_meta['cache'], dtype='<u2', mode='r',
                         shape=(cache_meta['blocks'], 1024))
        require(int(data.max()) < 32000, f'Cache token ID out of range {label}')
        hits = {'docs': docs, 'matching_docs': {w: set() for w in WIDTHS},
                'examples': {w: defaultdict(list) for w in WIDTHS}}
        stats = {str(w): scan_window_hashes(data, indexes[w], w, hits) for w in WIDTHS}
        del data
        full = search_full_docs(cache_meta['cache'], docs, 1024)
        results[label] = {
            'cache_metadata': {k: str(v) if isinstance(v, Path) else v for k, v in cache_meta.items()},
            'scan': stats,
            'by_language': {
                lang: {
                    'total': sum(x['language'] == lang for x in docs),
                    'hit_16_docs': sum(i in hits['matching_docs'][16] for i, x in enumerate(docs) if x['language'] == lang),
                    'hit_32_docs': sum(i in hits['matching_docs'][32] for i, x in enumerate(docs) if x['language'] == lang),
                    'full_doc_hits': sum(full[i]['found'] for i, x in enumerate(docs) if x['language'] == lang),
                }
                for lang in ('hi', 'pa')
            },
            'per_document_PRIVATE': [
                {
                    'sample_id': x['sample_id'], 'language': x['language'],
                    'eval_token_count': len(x['tokens']),
                    'hit_16': i in hits['matching_docs'][16],
                    'hit_32': i in hits['matching_docs'][32],
                    'full_doc': full[i],
                    'match_examples_16': hits['examples'][16].get(i, []),
                    'match_examples_32': hits['examples'][32].get(i, []),
                }
                for i, x in enumerate(docs)
            ],
        }
        print('CACHE_RESULT', label, 'LANG_STATS', json.dumps(results[label]['by_language']), flush=True)
    report = {
        'experiment': 'SUTRADHAR_212_V2', 'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'source_script202_checkpoint_sha256': source_report.get('sutradhar_checkpoint_sha256'),
        'input_candidate_sha256': digest_file(CAND),
        'tokenizer_sha256': toksha,
        'tokenizer_loading_backend': 'tokenizers.Tokenizer.from_file',
        'script202_token_count_and_bytes_reconciled': True,
        'documents': len(docs),
        'token_windows_tested': list(WIDTHS),
        'comparison_scope': 'Within-row matching against three known packed caches, not proof of actual gradient exposure',
        'results': results,
        'limitations': [
            'Cache membership is not proof that a training update sampled that exact window.',
            'No detection is not proof of no contamination: earlier/unidentified checkpoint caches and tokenizer-training data may remain.',
            'Only verbatim token sequences are detected; re-tokenization, textual near duplicates, semantic overlap, and shifted boundaries may evade detection.',
            'The V1 manifest labels the tokenizer but lacks a tokenizer SHA-256, so V1 tokenizer identity is not cryptographically proven.',
            'Original data rights, privacy review, and institutional training approval remain unresolved.',
            'Evaluation set was not independently provenance-cleared.',
        ],
        'elapsed_seconds': round(time.perf_counter() - begin, 2),
    }
    OUT.mkdir(parents=True, exist_ok=False)
    out = OUT / 'report_PRIVATE.json'
    with out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    os.chmod(out, 0o600)
    print('REPORT', out, flush=True)
    print('SUTRADHAR_212_V2_CACHE_TOKEN_SCREEN_COMPLETE', flush=True)


def self_test():
    import numpy as np
    import tempfile
    import struct
    docs = [
        {'tokens': list(range(10, 62)), 'language': 'hi', 'sample_id': 'a'},
        {'tokens': list(range(90, 123)), 'language': 'pa', 'sample_id': 'b'},
        {'tokens': list(range(180, 198)), 'language': 'hi', 'sample_id': 'c'},
    ]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'cache.bin'
        arr = np.full((3, 1024), 3, dtype='<u2')
        arr[0, 999:1024] = np.arange(10, 35)  # 25-token prefix ending exactly at boundary
        arr[1, 0:27] = np.arange(35, 62)    # should not produce cross-row full match
        arr[1, 100:133] = np.arange(90, 123)  # exact 33 token document
        arr[2, 30:48] = np.arange(180, 198)   # exact 18 token document
        arr.tofile(p)
        data = np.memmap(p, dtype='<u2', mode='r', shape=(3, 1024))
        hits = {'docs': docs, 'matching_docs': {16: set(), 32: set()},
                'examples': {16: defaultdict(list), 32: defaultdict(list)}}
        for width in WIDTHS:
            index = build_eval_window_index(docs, width)
            result = scan_window_hashes(data, index, width, hits, chunk_rows=2)
            require(result['windows_checked'] == 3 * (1024 - width + 1), 'Window count incorrect')
        require(hits['matching_docs'][16] == {0, 1, 2}, '16-window detection incorrect')
        require(hits['matching_docs'][32] == {1}, '32-window detection incorrect')
        full = search_full_docs(p, docs, 1024)
        require(not full[0]['found'], 'False match across cache row boundary')
        require(full[1]['found'] and full[2]['found'], 'Expected exact full-document match missed')
    print('SUTRADHAR_212_V2_SYNTHETIC_SELF_TEST_PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    self_test() if args.self_test else main()
