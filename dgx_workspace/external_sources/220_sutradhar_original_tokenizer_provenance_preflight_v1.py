#!/usr/bin/env python3
"""SUTRADHAR Script 220: read-only original-tokenizer provenance preflight.

This script compares the original tokenizer's ref_stage2 and frozen HF snapshots,
locates in-project construction/provenance references, and verifies the most
recent post-hoc sensitivity report. It does NOT assert that tokenizer-training
material is decontaminated, and does not reconstruct private text.

No model loading, GPU, network calls, package installation, or modification of
existing checkpoints, caches, tokenizer JSON, or previous reports.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

os.umask(0o077)
ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'tokenizer/ref_stage2.json'
HF = ROOT / 'tokenizer/sutradhar_hf/tokenizer.json'
HF_CONFIG = ROOT / 'tokenizer/sutradhar_hf/tokenizer_config.json'
PRIOR = ROOT / 'runs/sutradhar_219_ancestral_overlap_union_sensitivity_v1/report_PRIVATE.json'
OUT = ROOT / 'runs/sutradhar_220_original_tokenizer_provenance_preflight_v1'

# These are code-discovery hints, not evidence that any given data source was used.
PATTERNS = {
    'original_stage2_reference': re.compile(r'ref_stage2(?:\.json)?', re.I),
    'hf_tokenizer_reference': re.compile(r'sutradhar_hf', re.I),
    'tokenizer_training_calls': re.compile(
        r'train_from_iterator|train_new_from_iterator|BpeTrainer|'
        r'SentencePieceTrainer|\.train\s*\(', re.I),
    'possible_original_preparation': re.compile(
        r'prepare_hf_tokenizer|tokenizer.*stage2|stage2.*tokenizer|'
        r'original.*tokenizer|tokenizer.*original', re.I),
}
SEARCH_DIRS = ('scripts', 'external_sources', 'tokenizer')


def require(cond: bool, message: str) -> None:
    if not cond:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for piece in iter(lambda: f.read(1 << 20), b''):
            h.update(piece)
    return h.hexdigest()


def canonical_hash(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                     separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def tokenizer_compare(a: dict, b: dict) -> dict:
    require(isinstance(a, dict) and isinstance(b, dict), 'TOKENIZER_ROOT_NOT_OBJECT')
    pa, pb = a.get('model'), b.get('model')
    require(isinstance(pa, dict) and isinstance(pb, dict), 'TOKENIZER_MODEL_MISSING')
    va, vb = pa.get('vocab'), pb.get('vocab')
    require(isinstance(va, dict) and isinstance(vb, dict), 'TOKENIZER_VOCAB_NOT_OBJECT')
    assert len(va) > 0 and len(vb) > 0
    fields = ['model', 'normalizer', 'pre_tokenizer', 'decoder', 'post_processor',
              'truncation', 'padding', 'added_tokens']
    components = {}
    for field in fields:
        av, bv = a.get(field), b.get(field)
        components[field] = {
            'same': av == bv,
            'ref_canonical_sha256': canonical_hash(av),
            'hf_canonical_sha256': canonical_hash(bv),
        }
    return {
        'ref_model_type': pa.get('type'),
        'hf_model_type': pb.get('type'),
        'ref_vocab_entries': len(va),
        'hf_vocab_entries': len(vb),
        'same_model_vocabulary_and_ids': va == vb,
        'same_merge_table': pa.get('merges') == pb.get('merges'),
        'same_core_model': pa == pb,
        'ref_added_tokens_count': len(a.get('added_tokens') or []),
        'hf_added_tokens_count': len(b.get('added_tokens') or []),
        'different_top_level_fields': sorted(k for k in set(a) | set(b)
                                             if a.get(k) != b.get(k)),
        'components': components,
    }


def source_references(root: Path, max_per_category: int = 60) -> dict:
    found = {name: [] for name in PATTERNS}
    file_counter = 0
    for dirname in SEARCH_DIRS:
        base = root / dirname
        if not base.is_dir():
            continue
        for path in sorted(base.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in ('.py', '.sh', '.md'):
                continue
            if path.name.startswith('220_sutradhar_original_tokenizer_provenance_preflight'):
                continue
            if path.stat().st_size > 2_000_000:
                continue
            file_counter += 1
            try:
                lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
            except OSError:
                continue
            for line_no, line in enumerate(lines, 1):
                for name, pattern in PATTERNS.items():
                    if len(found[name]) >= max_per_category or not pattern.search(line):
                        continue
                    # Source code only, never evaluation samples or raw datasets.
                    snippet = line.strip()[:180]
                    # Avoid surfacing accidental credentials embedded in comments.
                    if re.search(r'api[_-]?key|password|secret|token\s*=\s*[\'\"]sk-',
                                 snippet, re.I):
                        snippet = '[REDACTED_POTENTIAL_SECRET]'
                    found[name].append({
                        'source_file': str(path.relative_to(root)),
                        'line': line_no,
                        'code_excerpt': snippet,
                    })
    return {'files_examined': file_counter,
            'search_root': [str(root / name) for name in SEARCH_DIRS],
            'matches': found,
            'max_per_category': max_per_category,
            'search_is_not_proof_of_original_training_data': True}


def provenance_candidates() -> list:
    results = []
    for dirname in ('tokenizer', 'configs'):
        base = ROOT / dirname
        if not base.is_dir():
            continue
        for path in sorted(base.rglob('*')):
            if not path.is_file():
                continue
            name = path.name.lower()
            if not any(t in name for t in ('manifest', 'provenance', 'source',
                                           'train', 'readme', 'metadata')):
                continue
            if path.stat().st_size > 2_000_000:
                continue
            results.append({'path': str(path.relative_to(ROOT)),
                            'bytes': path.stat().st_size})
            if len(results) >= 100:
                break
    return results


def read_prior() -> dict:
    require(PRIOR.is_file(), f'SCRIPT219_REPORT_MISSING {PRIOR}')
    obj = json.loads(PRIOR.read_text(encoding='utf-8'))
    require(obj.get('experiment') == 'SUTRADHAR_219', 'WRONG_SCRIPT219_REPORT')
    flags = obj.get('flag_counts') or {}
    require(flags.get('total_union_excluded') == 3, 'SCRIPT219_UNION_COUNT_UNEXPECTED')
    require(flags.get('union_by_language') == {'hi': 1, 'pa': 2},
            'SCRIPT219_FLAG_LANGUAGE_COUNT_UNEXPECTED')
    row = (obj.get('results') or {}).get(
        'exclude_original_cache_plus_raw_excerpt_union', {}).get('combined_stratified', {})
    require(row.get('documents') == 76 and row.get('sutradhar_document_wins') == 76,
            'SCRIPT219_FILTERED_RESULT_CHANGED')
    return {'sha256': sha256_file(PRIOR),
            'excluded': flags['total_union_excluded'],
            'remaining_documents': row['documents'],
            'relative_bpb_reduction_percent': row['relative_reduction_percent'],
            'paired_bootstrap_ci': row['relative_reduction_95pct_paired_bootstrap_ci'],
            'is_post_hoc_sensitivity_not_independent_evaluation': True}


def main():
    require(not OUT.exists(), f'REFUSE_OVERWRITE {OUT}')
    for p in (REF, HF, HF_CONFIG):
        require(p.is_file(), f'MISSING_TOKENIZER_FILE {p}')
    prior = read_prior()
    ref, hf = (json.loads(p.read_text(encoding='utf-8')) for p in (REF, HF))
    comparison = tokenizer_compare(ref, hf)
    require(comparison['ref_vocab_entries'] == 32000 and
            comparison['hf_vocab_entries'] == 32000,
            'ORIGINAL_32K_VOCAB_INCONSISTENT')
    config = json.loads(HF_CONFIG.read_text(encoding='utf-8'))
    require(isinstance(config, dict), 'TOKENIZER_CONFIG_NOT_OBJECT')
    relevant_config = {k: v for k, v in config.items()
                       if k in ('tokenizer_class', 'bos_token', 'eos_token', 'pad_token',
                                'unk_token', 'model_max_length', 'add_bos_token')}
    refs = source_references(ROOT)
    candidates = provenance_candidates()
    evidence = {
        'experiment': 'SUTRADHAR_220_ORIGINAL_TOKENIZER_PROVENANCE_PREFLIGHT',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'scope': 'In-project tokenizer artifact comparison and code-location preflight',
        'files_sha256': {str(p.relative_to(ROOT)): sha256_file(p)
                         for p in (REF, HF, HF_CONFIG)},
        'tokenizer_structure_comparison': comparison,
        'hf_tokenizer_config_subset': relevant_config,
        'source_code_references': refs,
        'provenance_metadata_candidates': candidates,
        'script219_sensitivity_report_verified': prior,
        'training_corpus_identity_and_version_for_original_tokenizer_verified': False,
        'tokenizer_training_eval_contamination_clearance_verified': False,
        'training_licensing_and_privacy_clearance_verified': False,
        'limitations': [
            'Comparing tokenizer JSON artifacts cannot identify their training corpus.',
            'In-project script search is incomplete if the original tokenizer was trained elsewhere.',
            'Tokenizer-training leakage cannot be ruled out by testing encoded document round trips.',
            'Source-code references are not proof a training process ran or which bytes it consumed.',
            'The 76-document BPB sensitivity is post-hoc and not an independent benchmark.',
            'Do not mark any dataset clearance, privacy or rights review as approved from this audit.',
        ],
        'existing_artifacts_untouched': True,
        'no_model_or_tokenizer_training': True,
    }
    OUT.mkdir(parents=True, mode=0o700, exist_ok=False)
    path = OUT / 'report_PRIVATE.json'
    with path.open('x', encoding='utf-8') as f:
        json.dump(evidence, f, indent=2, ensure_ascii=False)
        f.write('\n')
    os.chmod(path, 0o600)
    print('SCRIPT220_219_SENSITIVITY_RECONCILED docs', prior['remaining_documents'],
          'reduction_pct', round(prior['relative_bpb_reduction_percent'], 3), flush=True)
    print('SCRIPT220_TOKENIZER_SHA256 ref_stage2', sha256_file(REF),
          'hf', sha256_file(HF), flush=True)
    print('SCRIPT220_VOCAB_SAME_IDS', comparison['same_model_vocabulary_and_ids'],
          'MODEL_SAME', comparison['same_core_model'],
          'MERGES_SAME', comparison['same_merge_table'], flush=True)
    print('SCRIPT220_COMPONENT_DIFFERENCES', json.dumps(comparison['different_top_level_fields']),
          flush=True)
    for key, value in refs['matches'].items():
        print('SCRIPT220_REFERENCE_HITS', key, len(value), flush=True)
        for example in value[:12]:
            print('  REFERENCE', example['source_file'], 'LINE', example['line'],
                  example['code_excerpt'], flush=True)
    print('SCRIPT220_PROVENANCE_METADATA_CANDIDATES',
          json.dumps([v['path'] for v in candidates][:30]), flush=True)
    print('SCRIPT220_ORIGINAL_TOKENIZER_CORPUS_PROVENANCE VERIFIED', False, flush=True)
    print('REPORT', path, flush=True)
    print('SUTRADHAR_220_TOKENIZER_PROVENANCE_PREFLIGHT_COMPLETE', flush=True)


def self_test():
    original = {'model': {'type':'BPE','vocab':{'a':0,'b':1}, 'merges':[['a','b']]},
                'normalizer': None, 'added_tokens': []}
    hf = json.loads(json.dumps(original))
    hf['added_tokens'] = [{'id':0,'content':'<s>','special':True}]
    result = tokenizer_compare(original, hf)
    require(result['same_core_model'] and result['same_merge_table'] and
            result['same_model_vocabulary_and_ids'] and
            result['different_top_level_fields'] == ['added_tokens'],
            'COMPARISON_SELF_TEST_FAILURE')
    with tempfile.TemporaryDirectory() as tmp:
        temp_root = Path(tmp)
        (temp_root/'scripts').mkdir()
        (temp_root/'scripts'/'mock.py').write_text(
            "tok = 'tokenizer/ref_stage2.json'\noriginal.train_new_from_iterator(corpus)\n",
            encoding='utf-8')
        refs = source_references(temp_root)
        require(len(refs['matches']['original_stage2_reference']) == 1 and
                len(refs['matches']['tokenizer_training_calls']) == 1,
                'CODE_REFERENCE_SELF_TEST_FAILURE')
    print('SUTRADHAR_220_SYNTHETIC_SELF_TEST_PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        main()
