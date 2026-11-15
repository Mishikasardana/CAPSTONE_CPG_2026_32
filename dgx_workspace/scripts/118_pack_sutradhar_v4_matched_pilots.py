#!/usr/bin/env python3
"""SUTRADHAR 118 -- build equal-size v3 CONTROL and v4 EXPERIMENT caches.

Uses the existing, previously exercised Script 105 packing implementation.
No source files, old caches, checkpoint or tokenizer changes. 2048 blocks/language
per cache by default (8,388,608 positions each; four language balanced).
"""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SOURCES_V4 = {
    'hi': 'data/corpus_v4_experimental_v1/hi/train.jsonl',
    'pa': 'data/corpus_v4_experimental_v1/pa/train.jsonl',
    'en': 'data/corpus_v4_experimental_v1/en/train.jsonl',
    'hinglish': 'data/corpus_v4_experimental_v1/hinglish/train.jsonl',
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--blocks-per-language', type=int, default=2048)
    p.add_argument('--seed', type=int, default=2026)
    args = p.parse_args()
    root = args.root.resolve()
    if args.blocks_per_language < 256:
        raise ValueError('Choose >=256 blocks/language for representative smoke pilot')
    original = root / 'scripts/105_build_corpus_v3_pilot.py'
    if not original.is_file():
        raise FileNotFoundError(original)
    staged = root / 'data/corpus_v4_experimental_v1/manifest.json'
    if not staged.is_file():
        raise FileNotFoundError('Run Script 117 first')
    m = json.loads(staged.read_text(encoding='utf-8'))
    if m['status'] != 'V4_EXPERIMENTAL_NOT_QA_OR_RIGHTS_APPROVED':
        raise ValueError('Unexpected staging status')
    if m.get('max_records_per_language_for_test_only') is not None:
        raise ValueError('Refusing to pack a truncated smoke-test dataset')
    dests = {
        'v4_experimental': root / f'packed/sutradhar_v4_experimental_4x{args.blocks_per_language}_v1',
        'v3_control': root / f'packed/sutradhar_v3_control_4x{args.blocks_per_language}_v1',
    }
    if any(dest.with_name(dest.name + '.building').exists() for dest in dests.values()):
        raise FileExistsError('Incomplete cache .building exists; inspect before rerun.')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(root / 'tokenizer/sutradhar_hf'), use_fast=True, local_files_only=True)
    spec = importlib.util.spec_from_file_location('sutradhar105_original', original)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_sources = dict(module.SOURCES)
    assert set(original_sources) == set(SOURCES_V4)
    for name, dest in dests.items():
        if dest.exists():
            report_path = dest / 'manifest.json'
            if not report_path.is_file():
                raise FileExistsError(f'Existing cache has no manifest: {dest}')
            existing = json.loads(report_path.read_text())
            expected = ('V3_MATCHED_CONTROL_NOT_QA_APPROVED' if name == 'v3_control'
                        else 'V4_MATCHED_EXPERIMENT_NOT_QA_OR_RIGHTS_APPROVED')
            if (existing.get('status') != expected or
                existing.get('cache_shape') != [4 * args.blocks_per_language, 1024] or
                existing.get('seed') != args.seed):
                raise FileExistsError(f'Existing cache does not match this experiment: {dest}')
            cache = dest / 'train_1024.bin'
            if not cache.is_file() or cache.stat().st_size != 4 * args.blocks_per_language * 1024 * 2:
                raise FileExistsError(f'Existing cache missing/wrong size: {cache}')
            if module.sha256(cache) != existing.get('mixed_cache_sha256'):
                raise ValueError(f'Existing cache checksum mismatch: {cache}')
            print('SKIP_VERIFIED_EXISTING_CACHE', name, dest, flush=True)
            continue
        module.SOURCES = dict(original_sources if name == 'v3_control' else SOURCES_V4)
        print('BEGIN_PACK', name, dest, flush=True)
        module.build(root, dest, args.blocks_per_language, 1024, args.seed, tokenizer)
        report_path = dest / 'manifest.json'
        report = json.loads(report_path.read_text(encoding='utf-8'))
        report['status'] = ('V3_MATCHED_CONTROL_NOT_QA_APPROVED' if name == 'v3_control'
                            else 'V4_MATCHED_EXPERIMENT_NOT_QA_OR_RIGHTS_APPROVED')
        report['corpus_comparison_arm'] = name
        report['matched_cache_packing_script'] = str(original)
        report['same_tokenizer_seed_and_token_budget'] = True
        report['human_language_quality_approval'] = False
        report['source_rights_for_training_verified'] = False
        if name == 'v4_experimental':
            report['staging_manifest'] = str(staged)
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('PACKED_MATCHED_CACHE', name, report['cache_shape'], report['mixed_cache_sha256'], flush=True)
    print('SUTRADHAR_118_MATCHED_CACHE_BUILD_COMPLETE', flush=True)
    for name, dest in dests.items():
        print('CACHE', name, dest / 'train_1024.bin', flush=True)

if __name__ == '__main__':
    main()
