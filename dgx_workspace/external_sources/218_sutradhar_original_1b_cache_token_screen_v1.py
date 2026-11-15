#!/usr/bin/env python3
"""SUTRADHAR 218 — read-only original 1B packed-cache contamination audit.

Uses the exact sequence matching machinery from Script 212 V2, with no training
or modification of caches/checkpoints. Scans every *within-row* 16- and 32-
token window, plus exact single-row full-document sequences, for the same
79 Hindi/Punjabi examples used in Scripts 202–215.

Historical caveat: the training scripts reference packed/train_1024.bin, but
without a contemporaneously recorded hash in a checkpoint or training log, the
current cache's bytes cannot be cryptographically attested as the historical
bytes used at train time. Do not claim complete ancestry decontamination.

Run from project root in the WORKING project virtualenv:
  .venv_sutradhar/bin/python external_sources/218_sutradhar_original_1b_cache_token_screen_v1.py --self-test
  .venv_sutradhar/bin/python -u external_sources/218_sutradhar_original_1b_cache_token_screen_v1.py
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.umask(0o077)
ROOT = Path(__file__).resolve().parents[1]
SCANNER = ROOT / 'external_sources/212_sutradhar_ancestral_cache_token_screen_v2.py'
PRIOR_212 = ROOT / 'runs/sutradhar_212_ancestral_cache_token_screen_v2/report_PRIVATE.json'
PRIOR_215 = ROOT / 'runs/sutradhar_215_v2_ancestral_cache_token_screen_v1/report_PRIVATE.json'
CACHE = ROOT / 'packed/train_1024.bin'
TRAINER_36 = ROOT / 'scripts/36_train_sutradhar_bitnet_1b.py'
TRAINER_47 = ROOT / 'scripts/47_train_bitnet_native_low_lr.py'
FOLLOWER_55 = ROOT / 'scripts/55_multilingual_bitnet_pilot.py'
BASELINE = ROOT / 'runs/sutradhar_bitnet_1b_cpt_v1/latest.pt'
EARLY = ROOT / 'runs/sutradhar_bitnet_1b_native_low_lr_v1/latest.pt'
OUT = ROOT / 'runs/sutradhar_218_original_1b_cache_token_screen_v1'
ROW_TOKENS = 1024
EXPECTED_VOCAB = 32000


def require(test, message):
    if not test:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def scanner_module():
    source = SCANNER if SCANNER.is_file() else Path(__file__).with_name(SCANNER.name)
    require(source.is_file(), f'MISSING_SCANNER {source}')
    spec = importlib.util.spec_from_file_location('sutradhar218_scanner212', source)
    require(spec is not None and spec.loader is not None, 'SCANNER_SPEC_FAILED')
    obj = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = obj
    spec.loader.exec_module(obj)
    return obj


def verify_preceding_audits(ref):
    require(PRIOR_212.is_file() and PRIOR_215.is_file(), 'MISSING_PRIOR_AUDIT_REPORT')
    a, b = read_json(PRIOR_212), read_json(PRIOR_215)
    require(a.get('experiment') == 'SUTRADHAR_212_V2', 'NOT_SCRIPT212_V2_REPORT')
    require(a.get('documents') == 79, 'PRIOR_212_WRONG_DOC_COUNT')
    require(a.get('script202_token_count_and_bytes_reconciled') is True,
            'PRIOR_212_TOKEN_ALIGNMENT_NOT_PROVEN')
    require(set(a.get('results', {})) == {
        'v1_early_training', 'v3_inherited_training', 'v6_continuation_training'
    }, 'PRIOR_212_SCOPE_CHANGED')
    for label, entry in a['results'].items():
        for lang, expected in [('hi', 35), ('pa', 44)]:
            stats = entry['by_language'][lang]
            require(stats.get('total') == expected, f'PRIOR_212_LANG_COUNT {label}/{lang}')
            require(all(stats.get(k) == 0 for k in ['hit_16_docs', 'hit_32_docs', 'full_doc_hits']),
                    f'PRIOR_212_MATCHES_PRESENT {label}/{lang}')
    require(b.get('experiment') == 'SUTRADHAR_215', 'NOT_SCRIPT215_REPORT')
    require(b.get('evaluated_documents') == 79, 'PRIOR_215_WRONG_DOC_COUNT')
    for lang, expected in [('hi', 35), ('pa', 44)]:
        stats = b['language_results'][lang]
        require(stats.get('documents') == expected, f'PRIOR_215_LANG_COUNT {lang}')
        require(all(stats.get(k) == 0 for k in ['hit_16_docs', 'hit_32_docs', 'full_doc_hits']),
                f'PRIOR_215_MATCHES_PRESENT {lang}')
    tokhash = ref.digest_file(ref.TOK)
    require(a.get('tokenizer_sha256') == b.get('tokenizer_sha256') == tokhash,
            'TOKENIZER_HASH_CHANGED')
    require(a.get('input_candidate_sha256') == b.get('candidate_sha256') == ref.digest_file(ref.CAND),
            'CANDIDATES_HASH_CHANGED')
    return {'prior_212_report_sha256': sha256(PRIOR_212),
            'prior_215_report_sha256': sha256(PRIOR_215),
            'prior_212_scanned': sorted(a['results']),
            'prior_215_v2_cache_sha256': b['v2_cache_sha256'],
            'tokenizer_sha256': tokhash}


def verify_source_lineage():
    paths = (TRAINER_36, TRAINER_47, FOLLOWER_55)
    for path in paths:
        require(path.is_file(), f'MISSING_TRAINER {path}')
    a, b, c = [p.read_text(encoding='utf-8', errors='replace') for p in paths]
    require('packed/train_1024.bin' in a, 'SCRIPT36_CACHE_PATH_NOT_FOUND')
    require('packed/train_1024.bin' in b, 'SCRIPT47_CACHE_PATH_NOT_FOUND')
    require('sutradhar_bitnet_1b_cpt_v1/latest.pt' in b,
            'SCRIPT47_PARENT_CHECKPOINT_NOT_FOUND')
    require('sutradhar_bitnet_1b_native_low_lr_v1/latest.pt' in c,
            'SCRIPT55_INHERITANCE_NOT_FOUND')
    for path in (BASELINE, EARLY):
        require(path.is_file() and path.stat().st_size > 1_000_000,
                f'MISSING_EARLY_CHECKPOINT {path}')
    return {
        'trainers': [{'file': str(p.relative_to(ROOT)), 'sha256': sha256(p)} for p in paths],
        'source_code_training_cache_reference': str(CACHE.relative_to(ROOT)),
        'script47_parent_checkpoint_reference': str(BASELINE.relative_to(ROOT)),
        'script55_inherited_checkpoint_reference': str(EARLY.relative_to(ROOT)),
        'model_files_present_but_NOT_loaded': [str(BASELINE.relative_to(ROOT)),
                                             str(EARLY.relative_to(ROOT))],
        'cache_bytes_at_historical_training_time_proven': False,
        'caveat': 'Training-script references prove intended input paths; no training-time cache SHA attestation supplied.'
    }


def main():
    import numpy as np
    require(not OUT.exists(), f'REFUSE_OVERWRITE {OUT}')
    require(CACHE.is_file(), f'ORIGINAL_CACHE_MISSING {CACHE}')
    ref = scanner_module()
    prior = verify_preceding_audits(ref)
    lineage = verify_source_lineage()
    docs, input_report = ref.read_documents()
    require(len(docs) == 79, 'WRONG_EVALUATION_DOCUMENT_COUNT')
    require(sum(d['language'] == 'hi' for d in docs) == 35, 'WRONG_HINDI_COUNT')
    require(sum(d['language'] == 'pa' for d in docs) == 44, 'WRONG_PUNJABI_COUNT')
    require(input_report.get('same_exact_texts_for_both_models') is True,
            'SCRIPT202_TEXT_ALIGNMENT_NOT_VERIFIED')
    row_bytes = ROW_TOKENS * 2
    size = CACHE.stat().st_size
    require(size > 0 and size % row_bytes == 0, 'ORIGINAL_CACHE_INVALID_1024_UINT16_SHAPE')
    nrows = size // row_bytes
    require(nrows > 0, 'ORIGINAL_CACHE_EMPTY')
    cache_sha = ref.digest_file(CACHE)
    arr = np.memmap(CACHE, dtype='<u2', mode='r', shape=(nrows, ROW_TOKENS))
    min_id, max_id = int(arr.min()), int(arr.max())
    require(0 <= min_id <= max_id < EXPECTED_VOCAB, 'ORIGINAL_CACHE_TOKEN_IDS_OUT_OF_RANGE')

    print('SCRIPT218_TOKENIZER_AND_202_ALIGNMENT PASS', flush=True)
    print('SCRIPT218_PRIOR_212_215_AUDITS VERIFIED', flush=True)
    print('SCRIPT218_TRAINER_LINEAGE_REFERENCES FOUND', flush=True)
    print('SCRIPT218_ORIGINAL_CACHE_SHAPE', [nrows, ROW_TOKENS], 'TOKEN_POSITIONS', nrows * ROW_TOKENS, flush=True)
    print('SCRIPT218_CURRENT_CACHE_SHA256', cache_sha, flush=True)
    print('SCRIPT218_TRAINING_TIME_CACHE_HASH_ATTESTED False', flush=True)
    print('SCRIPT218_WINDOW_SCOPE all within-row 16,32 token windows plus single-row full docs', flush=True)

    started = time.perf_counter()
    idx = {w: ref.build_eval_window_index(docs, w) for w in (16, 32)}
    hits = {'docs': docs,
            'matching_docs': {16: set(), 32: set()},
            'examples': {16: defaultdict(list), 32: defaultdict(list)}}
    scan = {}
    for w in (16, 32):
        scan[str(w)] = ref.scan_window_hashes(arr, idx[w], w, hits)
        require(scan[str(w)]['windows_checked'] == nrows * (ROW_TOKENS - w + 1),
                f'INCOMPLETE_WINDOW_SCAN_{w}')
    del arr
    full = ref.search_full_docs(CACHE, docs, ROW_TOKENS)
    lang_stats = {}
    for lang, expected_count in [('hi', 35), ('pa', 44)]:
        indices = [i for i, doc in enumerate(docs) if doc['language'] == lang]
        require(len(indices) == expected_count, 'DOCUMENT_LANGUAGE_COUNT_CHANGED')
        lang_stats[lang] = {
            'documents': len(indices),
            'hit_16_docs': sum(i in hits['matching_docs'][16] for i in indices),
            'hit_32_docs': sum(i in hits['matching_docs'][32] for i in indices),
            'full_doc_hits': sum(full[i]['found'] for i in indices),
            'full_document_search_skipped_gt_1024': sum(not full[i]['searched'] for i in indices),
        }
    print('CACHE_RESULT original_1b_packed LANG_STATS', json.dumps(lang_stats, sort_keys=True), flush=True)
    report = {
        'experiment': 'SUTRADHAR_218_ORIGINAL_1B_PACKED',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'original_cache_path': str(CACHE.relative_to(ROOT)),
        'current_original_cache_sha256': cache_sha,
        'cache_shape': [nrows, ROW_TOKENS],
        'cache_token_ids_min_max': [min_id, max_id],
        'evidence_of_lineage': lineage,
        'prior_verified': prior,
        'same_eval_documents_as_script202': True,
        'candidate_sha256': ref.digest_file(ref.CAND),
        'scanning_method_sha256': ref.digest_file(SCANNER),
        'stats': scan,
        'by_language': lang_stats,
        'per_document_PRIVATE': [{
            'sample_id': doc['sample_id'],
            'language': doc['language'],
            'token_count': len(doc['tokens']),
            'hit_16': i in hits['matching_docs'][16],
            'hit_32': i in hits['matching_docs'][32],
            'full_doc': full[i],
            'match_examples_16': hits['examples'][16].get(i, []),
            'match_examples_32': hits['examples'][32].get(i, []),
        } for i, doc in enumerate(docs)],
        'limitations': [
            'Script refs prove paths, not archived training-time data bytes: original cache SHA at training is not established.',
            'Only exact token windows wholly within individual 1024-token rows were screened.',
            'No cross-row, sub-16-token, differently tokenized or semantic/near-duplicate exposure check.',
            'Presence in a cache does not establish that the optimizer actually sampled a passage.',
            'Absence of matches does not imply the model or tokenizer is independently decontaminated.',
            'Tokenizer training-data lineage and original corpus source-rights/privacy remain unverified.',
            'Separate teacher-distillation and other experimental branches may have additional exposures.',
        ],
        'elapsed_seconds': round(time.perf_counter() - started, 3),
    }
    OUT.mkdir(parents=True, exist_ok=False)
    destination = OUT / 'report_PRIVATE.json'
    with destination.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    os.chmod(destination, 0o600)
    print('REPORT', destination, flush=True)
    print('SUTRADHAR_218_ORIGINAL_1B_CACHE_SCREEN_COMPLETE', flush=True)


def self_test():
    import numpy as np
    ref = scanner_module()
    # Include a definitive hit, then a changed-token no-hit control.
    docs = [{'tokens': list(range(100, 140)), 'language': 'hi', 'sample_id': 'synthetic-hit'},
            {'tokens': list(range(220, 260)), 'language': 'pa', 'sample_id': 'synthetic-no-hit'}]
    arr = np.full((3, 1024), 2, dtype='<u2')
    arr[0, 100:140] = np.asarray(docs[0]['tokens'], dtype=np.uint16)
    arr[1, 100:140] = np.asarray(docs[1]['tokens'], dtype=np.uint16)
    arr[1, 110] = 999
    hits = {'docs': docs,
            'matching_docs': {16: set(), 32: set()},
            'examples': {16: defaultdict(list), 32: defaultdict(list)}}
    for w in (16, 32):
        stats = ref.scan_window_hashes(arr, ref.build_eval_window_index(docs, w), w, hits,
                                       chunk_rows=2)
        require(stats['windows_checked'] == 3 * (1024 - w + 1), 'SELF_TEST_WINDOWS_INCOMPLETE')
        require(0 in hits['matching_docs'][w], f'SELF_TEST_EXPECTED_HIT_{w}_MISSING')
        if w == 32:
            require(1 not in hits['matching_docs'][w], 'SELF_TEST_FALSE_POSITIVE_32')
    print('SUTRADHAR_218_SYNTHETIC_SELF_TEST_PASS')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--self-test', action='store_true')
    args = cli.parse_args()
    self_test() if args.self_test else main()
