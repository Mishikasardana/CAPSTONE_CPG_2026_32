#!/usr/bin/env python3
"""SUTRADHAR Script 204: GPU-free, non-destructive provenance preflight.

Checks that the selected evaluation documents, source text hashes, UTF-8
byte counts, and paired scores agree exactly. Inventories upstream script
references and possible data artifacts; DOES NOT certify train/test separation
or establish the tokenizer's training provenance.

Writes a new, private audit report only if all hard checks pass. Never writes
to existing source, checkpoint, tokenizer, or evaluation files.
"""
from collections import Counter
from pathlib import Path
import datetime as dt
import hashlib
import json
import math
import os
import re

os.umask(0o077)
ROOT = Path(os.environ.get('SUTRADHAR_ROOT',
                           '/workspace/SUTRADHAR_1B_A100_PHASE1')).resolve()
CAND = ROOT / 'runs/sutradhar_196_matched_benchmark_candidates_v1/matched_eval_candidates_PRIVATE.jsonl'
IDS = ROOT / 'runs/sutradhar_197_hindi_punjabi_v6_benchmark_v1/scored_sample_ids_PRIVATE.json'
P202 = ROOT / 'runs/sutradhar_202_qwen_matched_bpb_v1/paired_scores_PRIVATE.json'
R202 = ROOT / 'runs/sutradhar_202_qwen_matched_bpb_v1/report.json'
R203 = ROOT / 'runs/sutradhar_203_paired_stat_validation_v1/report.json'
S202 = ROOT / 'external_sources/202_sutradhar_qwen_matched_bpb_v1.py'
OUT = ROOT / 'runs/sutradhar_204_provenance_preflight_v1'


def require(test, message):
    if not test:
        raise RuntimeError(message)


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def source_lines():
    pattern = re.compile(
        r'(train|training|heldout|split|dataset|candidate|tokenizer|'
        r'overlap|provenance|dedup|sample_ids?|selection|source|seed|'
        r'checkpoint|manifest)', re.I)
    summaries = []
    for number in ('148', '167', '196', '197', '200', '202'):
        matches = sorted((ROOT / 'external_sources').glob(number + '_*.py'))
        for path in matches[:3]:
            selected = []
            for i, line in enumerate(path.read_text(encoding='utf-8',
                                                    errors='replace').splitlines(), 1):
                if pattern.search(line) and len(selected) < 28:
                    redacted = ('[REDACTED POTENTIAL SECRET]' if re.search(
                        r'(api[_-]?key|hf[_-]?token|password|secret|private[_-]?key)',
                        line, re.I) else line.strip()[:200])
                    selected.append(f'{i}: {redacted}')
            summaries.append({'script': path.name, 'relevant_lines': selected})
    return summaries


def possible_data_artifacts():
    """Shallow discovery only. Nothing here is assumed to have trained the model."""
    token = re.compile(r'(train|heldout|eval|manifest|lineage|provenance|'
                       r'tokenizer|ablation|corpus|dataset|split)', re.I)
    roots = ['inputs', 'data', 'datasets', 'tokenizer', 'training', 'runs']
    found = []
    visited = 0
    for name in roots:
        base = ROOT / name
        if not base.is_dir():
            continue
        for dirname, dirs, files in os.walk(base):
            visited += 1
            if visited > 2500:
                return {'scanned_directories': visited, 'inventory_truncated': True,
                        'candidate_file_count': len(found),
                        'files': sorted(found, key=lambda x: x['path'])[:60]}
            rel = Path(dirname).relative_to(base)
            depth = len(rel.parts)
            dirs[:] = [d for d in dirs if d not in
                       {'.git', '.venv', '.venv_sutradhar', '__pycache__',
                        'site-packages', 'huggingface', 'hub', 'tmp'}]
            if depth >= (2 if name == 'runs' else 3):
                dirs[:] = []
            for filename in files:
                p = Path(dirname) / filename
                if not token.search(filename):
                    continue
                if p.suffix.lower() not in {'.json', '.jsonl', '.md', '.txt',
                                            '.yaml', '.yml', '.parquet'}:
                    continue
                try:
                    found.append({'path': str(p.relative_to(ROOT)),
                                  'bytes': p.stat().st_size})
                except OSError:
                    continue
    found.sort(key=lambda x: x['path'])
    return {'scanned_directories': visited,
            'inventory_truncated': len(found) > 60,
            'candidate_file_count': len(found),
            'files': found[:60]}


def main():
    for p in (CAND, IDS, P202, R202, S202):
        require(p.is_file(), f'MISSING_INPUT {p}')
    require(not OUT.exists(), f'OUTPUT_EXISTS {OUT}; refusing overwrite')

    report = json.loads(R202.read_text(encoding='utf-8'))
    scores = json.loads(P202.read_text(encoding='utf-8'))
    chosen = json.loads(IDS.read_text(encoding='utf-8'))

    require(report.get('experiment') == 'SUTRADHAR_202', 'Unexpected report')
    require(report.get('same_exact_texts_for_both_models') is True,
            'Script202 does not attest matched text')
    require(report.get('excluded_roundtrip_documents') == 0,
            'Script202 reported roundtrip exclusions')
    require(report.get('dataset_sha256') == digest(CAND),
            'Candidate input changed since Script202')
    require(Path(report['dataset_source']).resolve() == CAND.resolve(),
            'Script202 dataset path differs')
    require(set(chosen) >= {'hi', 'pa'}, 'Missing chosen language groups')
    require(len(chosen['hi']) == 35 and len(chosen['pa']) == 44,
            'Unexpected selection counts')
    selected = chosen['hi'] + chosen['pa']
    require(len(selected) == len(set(selected)) == 79,
            'Selected IDs are repeated or incomplete')
    by_id = {}
    selected_set = set(selected)
    split_field_counts = Counter()
    inspected = 0
    candidate_rows = 0
    field_names = set()
    with CAND.open(encoding='utf-8') as handle:
        for lineno, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            candidate_rows += 1
            row = json.loads(raw)
            require(isinstance(row, dict), f'Non-object candidate row {lineno}')
            field_names.update(row.keys())
            sid = row.get('sample_id')
            if sid not in selected_set:
                continue
            require(sid not in by_id, 'Duplicate selected ID in candidate input')
            text = row.get('text')
            require(isinstance(text, str) and text, 'Selected document has no text')
            expected = hashlib.sha256(' '.join(text.casefold().split()).encode('utf-8')).hexdigest()
            require(sid == expected, 'Selected ID does not hash to selected text')
            lang = row.get('language')
            require(lang in ('hi', 'pa'), 'Unexpected selected language')
            require(sid in chosen[lang], 'Selected language mismatch')
            by_id[sid] = {'language': lang, 'bytes': len(text.encode('utf-8'))}
            inspected += 1
            for key in ('split', 'dataset_split', 'source_split'):
                if key in row:
                    split_field_counts[f'{key}={str(row[key])[:60]}'] += 1
    require(inspected == 79, 'Some selected IDs not found in candidate input')

    combined_scores = {}
    for model in ('sutradhar', 'qwen'):
        rows = scores.get(model)
        require(isinstance(rows, list) and len(rows) == 79,
                f'Invalid {model} score list')
        indexed = {}
        for r in rows:
            sid = r['sample_id']
            require(sid not in indexed, f'Duplicate {model} score ID')
            require(sid in by_id, f'Unselected document scored by {model}')
            require(r['language'] == by_id[sid]['language'],
                    f'{model} document language mismatch')
            require(r['utf8_bytes'] == by_id[sid]['bytes'],
                    f'{model} UTF8 byte mismatch')
            require(isinstance(r['nll_nats'], (int, float)) and
                    math.isfinite(r['nll_nats']) and r['nll_nats'] >= 0,
                    f'Invalid {model} loss')
            indexed[sid] = r
        require(set(indexed) == set(by_id), f'{model} document set mismatch')
        combined_scores[model] = indexed

    model_to_report = {'sutradhar': 'sutradhar_v6', 'qwen': 'qwen2_5_1_5b'}
    for model, label in model_to_report.items():
        for language in ('hi', 'pa'):
            filtered = [r for r in combined_scores[model].values()
                        if r['language'] == language]
            expected = report['results'][label][language]
            require(len(filtered) == expected['documents'], 'Count differs from report')
            require(sum(r['utf8_bytes'] for r in filtered) == expected['utf8_bytes'],
                    'Bytes differ from report')
            require(math.isclose(math.fsum(r['nll_nats'] for r in filtered),
                                 expected['total_nll_nats'], rel_tol=1e-10, abs_tol=1e-5),
                    'NLL differs from report')

    if R203.is_file():
        reference203 = json.loads(R203.read_text(encoding='utf-8'))
        require(reference203.get('paired_score_sha256') == digest(P202),
                'Script203 paired file hash does not match present scores')
        require(reference203.get('script202_report_sha256') == digest(R202),
                'Script203 report202 hash does not match current report')

    lineage = source_lines()
    inventory = possible_data_artifacts()
    result = {
        'experiment': 'SUTRADHAR_204_PROVENANCE_PREFLIGHT',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'input_hashes_sha256': {
            'candidates': digest(CAND),
            'selection_ids': digest(IDS),
            'paired_scores': digest(P202),
            'report202': digest(R202),
            'source202': digest(S202)},
        'candidate_rows': candidate_rows,
        'candidate_fields': sorted(field_names),
        'selected': {'hi': 35, 'pa': 44, 'total': 79},
        'selected_text_sha256_check': 'PASS',
        'selected_ids_unique': True,
        'score_ids_and_utf8_bytes_match_original_text': True,
        'paired_score_aggregate_check': 'PASS',
        'report203_input_hash_check': 'PASS' if R203.is_file() else 'UNAVAILABLE',
        'candidate_split_field_counts': dict(split_field_counts),
        'upstream_script_reference_excerpts': lineage,
        'candidate_training_data_artifacts_NOT_VERIFIED': inventory,
        'train_overlap_audit': 'NOT_PERFORMED; training corpus not authoritatively identified',
        'tokenizer_train_overlap_audit': 'NOT_PERFORMED; tokenizer training data not authoritatively identified',
        'qwen_prefix_sensitivity_audit': 'NOT_PERFORMED',
        'dataset_independence': 'UNRESOLVED',
        'statistical_generalization': 'UNRESOLVED; docs may have correlated provenance',
    }
    OUT.mkdir(parents=True, exist_ok=False)
    dest = OUT / 'report_PRIVATE.json'
    with dest.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write('\n')

    print('SCRIPT204_INPUT_INTEGRITY PASS')
    print('CANDIDATE_ROWS', candidate_rows)
    print('SELECTED_DOCUMENTS', 79, 'HINDI', 35, 'PUNJABI', 44)
    print('SELECTED_ID_HASH_BYTES_PAIR_ALIGNMENT PASS')
    print('SCRIPT203_INPUT_HASH_CHECK', result['report203_input_hash_check'])
    print('CANDIDATE_FIELDS', json.dumps(sorted(field_names)))
    print('SPLIT_FIELD_COUNTS', json.dumps(dict(split_field_counts)))
    print('UPSTREAM_SOURCE_REFERENCES_BEGIN')
    for entry in lineage:
        print('FILE', entry['script'])
        for line in entry['relevant_lines']:
            print(' ', line)
    print('UPSTREAM_SOURCE_REFERENCES_END')
    print('POSSIBLE_DATA_ARTIFACTS', inventory.get('candidate_file_count', 0),
          'INVENTORY_TRUNCATED', inventory['inventory_truncated'])
    for item in inventory['files'][:25]:
        print(' ARTIFACT', item['path'], 'BYTES', item['bytes'])
    print('DATASET_INDEPENDENCE UNRESOLVED')
    print('REPORT', dest)
    print('SUTRADHAR_204_PROVENANCE_PREFLIGHT_COMPLETE')


if __name__ == '__main__':
    main()
