#!/usr/bin/env python3
"""SUTRADHAR 125: pack V5 length-ablation candidate against existing V4 control.

Read-only to source corpora, tokenizer, existing V3/V4 caches and checkpoints.
Creates only packed/sutradhar_v5_length_ablation_4x2048_v1 (default).
Uses original Script 105 packing implementation with the exact seed and shape
of Script 118's V4 control cache. Does NOT start model training.

WARNING: Candidate corpus has NOT passed human QA, source-rights/privacy or
heldout/near-duplicate clearance. This cache is for experiment staging only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

DEFAULT_ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
LANGS = ('hi', 'pa', 'en', 'hinglish')
V4_STATUS = 'V4_EXPERIMENTAL_NOT_QA_OR_RIGHTS_APPROVED'
V5_STATUS = 'V5_LENGTH_ABLATION_CANDIDATE_NOT_QA_OR_RIGHTS_APPROVED'
V4_CACHE_STATUS = 'V4_MATCHED_EXPERIMENT_NOT_QA_OR_RIGHTS_APPROVED'
V5_CACHE_STATUS = 'V5_MATCHED_LENGTH_ABLATION_NOT_QA_OR_RIGHTS_APPROVED'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def read_json(path):
    require(path.is_file(), f'Missing manifest: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def check_cache(root, dest, expected_status, seed, blocks, tok_hash, expected_v5_hash=None):
    manifest_path = dest / 'manifest.json'
    m = read_json(manifest_path)
    require(m.get('status') == expected_status, f'Wrong status: {manifest_path}')
    require(m.get('cache_shape') == [4*blocks, 1024], f'Wrong shape: {dest}')
    require(m.get('cache_dtype') == '<u2', f'Wrong cache dtype: {dest}')
    require(m.get('total_token_positions') == 4*blocks*1024,
            f'Wrong token positions: {dest}')
    require(m.get('seed') == seed, f'Wrong cache seed: {dest}')
    require(m.get('tokenizer_sha256') == tok_hash,
            f'Wrong tokenizer hash: {dest}')
    data = dest / 'train_1024.bin'
    require(data.is_file() and data.stat().st_size == 4*blocks*1024*2,
            f'Missing or wrong-size cache: {data}')
    digest = sha256(data)
    require(digest == m.get('mixed_cache_sha256'), f'Cache hash mismatch: {data}')
    if expected_v5_hash is not None:
        require(m.get('v5_candidate_manifest_sha256') == expected_v5_hash,
                'Existing V5 cache was made from a different candidate manifest')
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--blocks-per-language', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    root = args.root.resolve()
    blocks = args.blocks_per_language
    require(blocks >= 256, 'Use at least 256 blocks per language')
    require(args.seed >= 0, 'Seed must be nonnegative')
    script105 = root / 'scripts/105_build_corpus_v3_pilot.py'
    require(script105.is_file(), f'Missing existing Script 105: {script105}')
    tok_file = root / 'tokenizer/sutradhar_hf/tokenizer.json'
    require(tok_file.is_file(), f'Missing original tokenizer: {tok_file}')
    tok_hash = sha256(tok_file)

    v4dir = root / 'data/corpus_v4_experimental_v1'
    v5dir = root / 'data/corpus_v5_length_ablation_candidate_v1'
    v4manifest = v4dir / 'manifest.json'
    v5manifest = v5dir / 'manifest.json'
    v4 = read_json(v4manifest)
    v5 = read_json(v5manifest)
    require(v4.get('status') == V4_STATUS, 'Unexpected V4 corpus status')
    require(v5.get('status') == V5_STATUS, 'Unexpected V5 candidate status')
    require(v4.get('max_records_per_language_for_test_only') is None,
            'V4 is a truncated smoke-test dataset')
    require(v5.get('ready_for_long_training') is False,
            'V5 experiment status unexpectedly changed; review before packing')
    require(v5.get('source_v4_manifest_sha256') == sha256(v4manifest),
            'V4 manifest changed since V5 was prepared')
    require(v5.get('tokenizer_sha256') == tok_hash,
            'V5 source and original tokenizer fingerprints disagree')
    for field in ('rights_review_complete', 'privacy_review_complete',
                  'full_human_quality_review_complete', 'leakage_review_complete'):
        require(v5.get(field) is False,
                f'Unexpected V5 status field {field}; inspect first')

    sources = {}
    for lang in LANGS:
        if lang in ('hi', 'hinglish'):
            info = v5['language_outputs'][lang]
            path = v5dir / lang / 'train.jsonl'
            expected_hash = info['output_sha256']
            require(info['output']['records'] > 0, f'Empty V5 source: {lang}')
        else:
            path = v4dir / lang / 'train.jsonl'
            expected_hash = v4['languages'][lang]['output_sha256']
            require(Path(v5['unchanged_languages'][lang]).resolve() == path.resolve(),
                    f'V5 manifest points to a different {lang} source')
        require(path.is_file(), f'Missing {lang} training JSONL: {path}')
        require(sha256(path) == expected_hash, f'{lang} source fingerprint mismatch')
        sources[lang] = str(path.relative_to(root))
        print('VERIFIED_SOURCE', lang, expected_hash, flush=True)

    v4cache = root / f'packed/sutradhar_v4_experimental_4x{blocks}_v1'
    v4packed = check_cache(root, v4cache, V4_CACHE_STATUS, args.seed, blocks, tok_hash)
    for lang in LANGS:
        require(v4packed['streams'][lang]['source_sha256'] ==
                v4['languages'][lang]['output_sha256'],
                f'Existing V4 cache source changed: {lang}')
    print('VERIFIED_EXISTING_V4_CONTROL', v4packed['mixed_cache_sha256'], flush=True)

    dest = root / f'packed/sutradhar_v5_length_ablation_4x{blocks}_v1'
    building = dest.with_name(dest.name + '.building')
    require(not building.exists(), f'Incomplete cache build exists: {building}')
    candidate_hash = sha256(v5manifest)
    if dest.exists():
        prior = check_cache(root, dest, V5_CACHE_STATUS, args.seed, blocks,
                            tok_hash, expected_v5_hash=candidate_hash)
        require(prior.get('matched_v4_cache_sha256') == v4packed['mixed_cache_sha256'],
                'Existing V5 cache was matched to a different V4 control')
        for lang in LANGS:
            require(prior['streams'][lang]['source_sha256'] == sha256(root / sources[lang]),
                    f'Existing V5 {lang} source hash mismatch')
        for lang in ('pa', 'en'):
            require(prior['streams'][lang]['stream_sha256'] ==
                    v4packed['streams'][lang]['stream_sha256'],
                    f'Existing V5 {lang} stream does not match V4 control')
        print('SKIP_VERIFIED_EXISTING_V5_CACHE', dest, flush=True)
        print('SUTRADHAR_125_V5_MATCHED_CACHE_COMPLETE', flush=True)
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tok_file.parent),
                                         use_fast=True, local_files_only=True)
    require(len(tok) == 32000 and tok.bos_token_id == 0 and
            tok.eos_token_id == 1 and tok.pad_token_id == 2,
            'Original tokenizer contract mismatch')
    spec = importlib.util.spec_from_file_location('sutradhar_105_for_125', script105)
    require(spec is not None and spec.loader is not None,
            'Cannot load the existing Script 105 implementation')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(tuple(module.SOURCES) == LANGS,
            'Script 105 language order differs from matched V4 packing')
    module.SOURCES = sources
    print('BEGIN_V5_MATCHED_PACK', dest, flush=True)
    print('V4_CONTROL', v4cache, flush=True)
    module.build(root, dest, blocks, 1024, args.seed, tok)

    report_path = dest / 'manifest.json'
    report = read_json(report_path)
    for lang in LANGS:
        expected_hash = sha256(root / sources[lang])
        require(report['streams'][lang]['source_sha256'] == expected_hash,
                f'Packed {lang} stream source hash differs')
    for lang in ('pa', 'en'):
        require(report['streams'][lang]['stream_sha256'] ==
                v4packed['streams'][lang]['stream_sha256'],
                f'Packed {lang} differs from V4. Cannot treat as matched ablation')
        print('UNCHANGED_LANGUAGE_STREAM_MATCHES_V4', lang, flush=True)

    report.update({
        'status': V5_CACHE_STATUS,
        'corpus_comparison_arm': 'v5_length_ablation',
        'v5_candidate_manifest': str(v5manifest),
        'v5_candidate_manifest_sha256': candidate_hash,
        'v4_control_manifest': str(v4cache / 'manifest.json'),
        'matched_v4_cache_sha256': v4packed['mixed_cache_sha256'],
        'matched_cache_packing_script': str(script105),
        'same_tokenizer_seed_and_token_budget': True,
        'unchanged_pa_en_streams_sha256_verified': True,
        'human_language_quality_approval': False,
        'source_rights_for_training_verified': False,
        'privacy_and_leakage_clearance_verified': False,
        'ready_for_long_training': False,
    })
    temp_manifest = report_path.with_name('manifest.json.tmp')
    require(not temp_manifest.exists(), f'Unexpected temp manifest: {temp_manifest}')
    with temp_manifest.open('x', encoding='utf-8') as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
    os.replace(temp_manifest, report_path)
    check_cache(root, dest, V5_CACHE_STATUS, args.seed, blocks, tok_hash,
                expected_v5_hash=candidate_hash)
    print('PACKED_MATCHED_CACHE', report['cache_shape'],
          report['mixed_cache_sha256'], flush=True)
    for lang in ('hi', 'hinglish'):
        stream = report['streams'][lang]
        print('PACKED_EOS_DENSITY', lang,
              round(256 * stream['source_eos_positions'] / stream['token_positions'], 6),
              'per_256', flush=True)
    print('CANDIDATE_NOT_QA_OR_RIGHTS_APPROVED', flush=True)
    print('V5_CACHE', dest / 'train_1024.bin', flush=True)
    print('V5_MANIFEST', report_path, flush=True)
    print('SUTRADHAR_125_V5_MATCHED_CACHE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
