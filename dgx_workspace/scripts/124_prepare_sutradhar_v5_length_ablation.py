#!/usr/bin/env python3
"""SUTRADHAR 124: prepare an immutable, length-enriched *candidate*, no training.

Hypothesis test only: reduce the fraction of short Hindi/Hinglish source documents
while preserving a reproducible subset of short records. Uses ONLY existing V4
screened JSONL, byte-copies retained records, never joins unrelated documents,
never changes tokenizer, checkpoints, original data, or packed caches.

IMPORTANT: V4 and this candidate are NOT approved for training, use, or release;
source rights, personal data, near-duplicate and human language QA remain open.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

ROOT_DEFAULT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SOURCE_REL = 'data/corpus_v4_experimental_v1'
LANGUAGES = ('hi', 'hinglish')


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def deterministic_keep(raw, lang, seed, rate):
    if rate == 0.0:
        return False
    if rate == 1.0:
        return True
    key = f'SUTRADHAR_V5:{seed}:{lang}:'.encode('ascii')
    h = hashlib.blake2b(key + raw, digest_size=8).digest()
    return int.from_bytes(h, 'big') < int(rate * (1 << 64))


def accumulate(buckets, token_positions):
    buckets['records'] += 1
    buckets['positions_including_eos'] += token_positions
    if token_positions < 32:
        buckets['under_32'] += 1
    if token_positions < 64:
        buckets['under_64'] += 1
    if token_positions > 256:
        buckets['over_256'] += 1


def process_language(tok, source, destination, lang, original_info, seed, cutoff, rate):
    stats_in, stats_out = Counter(), Counter()
    source_hash, output_hash = hashlib.sha256(), hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    batch = []
    line_number = 0

    def consume(fout):
        nonlocal batch
        if not batch:
            return
        texts = [item[1] for item in batch]
        enc = tok(texts, add_special_tokens=False,
                  return_attention_mask=False,
                  return_token_type_ids=False,
                  truncation=False)['input_ids']
        if len(enc) != len(batch):
            raise RuntimeError('Tokenizer returned unexpected batch size')
        for (raw, _), ids in zip(batch, enc):
            n = len(ids) + 1  # same counting policy as the prior audit
            accumulate(stats_in, n)
            short = n < cutoff
            if short:
                stats_in['short_by_cutoff'] += 1
            else:
                stats_in['long_by_cutoff'] += 1
            if not short or deterministic_keep(raw, lang, seed, rate):
                fout.write(raw)
                output_hash.update(raw)
                accumulate(stats_out, n)
                if short:
                    stats_out['short_by_cutoff'] += 1
                else:
                    stats_out['long_by_cutoff'] += 1
        batch = []

    with source.open('rb') as src, destination.open('xb') as dst:
        for raw in src:
            line_number += 1
            source_hash.update(raw)
            if not raw.strip():
                raise ValueError(f'Unexpected empty source line: {source}:{line_number}')
            obj = json.loads(raw)
            if not isinstance(obj, dict) or not isinstance(obj.get('text'), str) or not obj['text'].strip():
                raise ValueError(f'Malformed source row: {source}:{line_number}')
            batch.append((raw, obj['text']))
            if len(batch) == 128:
                consume(dst)
            if line_number % 500000 == 0:
                print('PROGRESS', lang, line_number, flush=True)
        consume(dst)

    expected_hash = original_info['output_sha256']
    if source_hash.hexdigest() != expected_hash:
        raise ValueError(f'V4 source checksum mismatch: {source}')
    if stats_in['records'] != original_info['counts']['retained']:
        raise ValueError(f'V4 source count mismatch: {source}')
    if stats_out['records'] == 0:
        raise ValueError(f'Empty filtered candidate: {lang}')
    if stats_out['positions_including_eos'] < 2048 * 1024:
        raise ValueError(f'Insufficient total token positions for planned pilot: {lang}')
    if digest_file(destination) != output_hash.hexdigest():
        raise ValueError(f'Output checksum mismatch: {destination}')
    summary = {
        'source': str(source),
        'v4_source_sha256': source_hash.hexdigest(),
        'output_sha256': output_hash.hexdigest(),
        'input': dict(stats_in),
        'output': dict(stats_out),
        'input_short_fraction': stats_in['short_by_cutoff'] / stats_in['records'],
        'output_short_fraction': stats_out['short_by_cutoff'] / stats_out['records'],
        'input_eos_per_256_approx': 256 * stats_in['records'] / stats_in['positions_including_eos'],
        'output_eos_per_256_approx': 256 * stats_out['records'] / stats_out['positions_including_eos'],
    }
    print('LANGUAGE_PREPARED', lang, json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT_DEFAULT)
    p.add_argument('--dest', type=Path, default=None)
    p.add_argument('--short-retention', type=float, default=0.30)
    p.add_argument('--short-cutoff', type=int, default=64)
    p.add_argument('--seed', type=int, default=2026)
    args = p.parse_args()
    if not (0 <= args.short_retention <= 1):
        raise ValueError('short-retention must be between 0 and 1')
    if not (32 <= args.short_cutoff <= 256):
        raise ValueError('short-cutoff must be between 32 and 256')
    root = args.root.resolve()
    source_dir = root / SOURCE_REL
    dest = (args.dest or root / 'data/corpus_v5_length_ablation_candidate_v1').resolve()
    if dest == root or dest == source_dir or source_dir in dest.parents or dest in source_dir.parents:
        raise ValueError('Unsafe output directory')
    if dest.exists() or dest.with_name(dest.name + '.building').exists():
        raise FileExistsError(f'Output or .building exists; refusing to overwrite: {dest}')
    v4_manifest_path = source_dir / 'manifest.json'
    v4_manifest = json.loads(v4_manifest_path.read_text(encoding='utf-8'))
    if v4_manifest.get('status') != 'V4_EXPERIMENTAL_NOT_QA_OR_RIGHTS_APPROVED':
        raise ValueError('V4 manifest status is not the expected unapproved status')
    if v4_manifest.get('max_records_per_language_for_test_only') is not None:
        raise ValueError('Refusing to prepare candidate from a truncated test corpus')
    from transformers import AutoTokenizer
    tokenizer_dir = root / 'tokenizer/sutradhar_hf'
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir),
                                               use_fast=True, local_files_only=True)
    if len(tokenizer) != 32000 or tokenizer.eos_token_id != 1:
        raise ValueError('Expected original SUTRADHAR tokenizer, vocab=32000, EOS=1')
    tokenizer_sha = digest_file(tokenizer_dir / 'tokenizer.json')
    building = dest.with_name(dest.name + '.building')
    building.mkdir(parents=True)
    try:
        report = {
            'status': 'V5_LENGTH_ABLATION_CANDIDATE_NOT_QA_OR_RIGHTS_APPROVED',
            'ready_for_long_training': False,
            'purpose': 'Isolated source-length distribution hypothesis; no generated or stitched documents',
            'source_v4_manifest': str(v4_manifest_path),
            'source_v4_manifest_sha256': digest_file(v4_manifest_path),
            'tokenizer_sha256': tokenizer_sha,
            'seed': args.seed,
            'short_cutoff_including_eos': args.short_cutoff,
            'short_document_retention_rate': args.short_retention,
            'language_outputs': {},
            'unchanged_languages': {
                lang: str(source_dir / lang / 'train.jsonl') for lang in ('pa', 'en')
            },
            'rights_review_complete': False,
            'full_human_quality_review_complete': False,
            'privacy_review_complete': False,
            'leakage_review_complete': False,
        }
        for lang in LANGUAGES:
            source = source_dir / lang / 'train.jsonl'
            out = building / lang / 'train.jsonl'
            report['language_outputs'][lang] = process_language(
                tokenizer, source, out, lang, v4_manifest['languages'][lang],
                args.seed, args.short_cutoff, args.short_retention)
            report['language_outputs'][lang]['output_path'] = str(dest / lang / 'train.jsonl')
        (building / 'manifest.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        os.rename(building, dest)
    except Exception:
        print('INCOMPLETE_V5_BUILD_INSPECT', building, flush=True)
        raise
    print('SUTRADHAR_124_LENGTH_ABLATION_CANDIDATE_COMPLETE', flush=True)
    print('CANDIDATE', dest, flush=True)
    print('MANIFEST', dest / 'manifest.json', flush=True)
    print('TRAINING_NOT_STARTED', flush=True)


if __name__ == '__main__':
    main()
