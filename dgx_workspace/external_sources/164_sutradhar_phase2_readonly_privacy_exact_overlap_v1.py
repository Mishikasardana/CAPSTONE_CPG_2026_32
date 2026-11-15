#!/usr/bin/env python3
"""SUTRADHAR 164: streamed read-only candidate privacy/exact-overlap/rights audit.

NEVER changes training approvals, datasets, or checkpoints. Outputs no raw text/PII.
Exact normalized-text overlap is not near-duplicate/semantic-leakage clearance.
Regex PII heuristics are not a complete PII assessment. Rights require human review.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata

MAIN = 'data/sutradhar_phase2_screened_review_only_v1'
HINDI = 'data/sutradhar_phase2_indiccorp_hindi_window_sample_v1/hi_review_candidates.jsonl'
EVAL_PATHS = (
    'data/balanced_ablation_heldout.jsonl',
    'data/english_longform_v2/validation.jsonl',
    'data/english_pilot_v1/validation.jsonl',
    'data/eval_clean/test.jsonl',
    'data/eval_clean/validation.jsonl',
    'data/eval_clean/validation_clean_v2.jsonl',
    'data/hindenglish_pilot_v1/validation.jsonl',
    'data/punjabi_longform_v2/validation.jsonl',
)
TRAIN_PATH = 'data/balanced_ablation_train.jsonl'
WS = re.compile(r'\s+')
EMAIL = re.compile(r'(?i)\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b')
PHONE10 = re.compile(r'(?<!\d)\d{10}(?!\d)')
AADHAAR_SHAPE = re.compile(r'(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)')
PAN_SHAPE = re.compile(r'(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])')
URL = re.compile(r'(?i)https?://|www\.')


def normalized(text: str) -> str:
    return WS.sub(' ', unicodedata.normalize('NFC', text).casefold()).strip()


def signature(text: str) -> bytes:
    return hashlib.sha256(normalized(text).encode('utf-8')).digest()


def read_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as stream:
        for line_num, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                raise ValueError(f'Invalid JSON at {path}:{line_num}: {e}') from e
            if not isinstance(obj, dict) or not isinstance(obj.get('text'), str):
                raise ValueError(f'Missing text in JSON object at {path}:{line_num}')
            yield line_num, obj


def load_hashes(root: Path, paths: list[str], label: str, require_one: bool):
    signatures = set()
    summary = {}
    found_any = False
    for rel in paths:
        p = root / rel
        if not p.is_file():
            print('REFERENCE_MISSING', label, rel, flush=True)
            summary[rel] = {'available': False, 'records': 0}
            continue
        found_any = True
        count = 0
        for _, obj in read_jsonl(p):
            signatures.add(signature(obj['text']))
            count += 1
            if count % 500000 == 0:
                print('REFERENCE_PROGRESS', label, rel, count, flush=True)
        summary[rel] = {'available': True, 'records': count, 'bytes': p.stat().st_size}
        print('REFERENCE_INDEXED', label, rel, 'ROWS', count, flush=True)
    if require_one and not found_any:
        raise RuntimeError(f'No accessible {label} files. Refuse to report overlap check.')
    return signatures, summary


def flags_for(text: str) -> list[str]:
    flags = []
    if EMAIL.search(text): flags.append('possible_email')
    if PHONE10.search(text): flags.append('possible_10_digit_phone_or_id')
    if AADHAAR_SHAPE.search(text): flags.append('possible_aadhaar_shape')
    if PAN_SHAPE.search(text): flags.append('possible_pan_shape')
    if URL.search(text): flags.append('contains_url_not_automatically_pii')
    return flags


def read_rights(root: Path):
    candidates = [
        root / MAIN / 'source_rights_evidence_review_v1.csv',
        root / MAIN / 'source_rights_inventory_v1.csv',
    ]
    results = {}
    for p in candidates:
        if not p.is_file():
            continue
        with p.open('r', encoding='utf-8-sig', newline='') as stream:
            rd = csv.DictReader(stream)
            fields = rd.fieldnames or []
            for row in rd:
                # Right-approval semantics are NOT inferred from arbitrary field values.
                for key in ('rights_review_status','underlying_content_rights_verified','training_approved',
                            'privacy_review_status','source_rights_status','rights_evidence_status'):
                    if key in fields:
                        results.setdefault(key, Counter())[str(row.get(key) or 'BLANK')] += 1
            results.setdefault('source_files', []).append(str(p.relative_to(root)))
    return {k:(dict(v) if isinstance(v, Counter) else v) for k,v in results.items()}


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('/workspace/SUTRADHAR_1B_A100_PHASE1'))
    ap.add_argument('--output', default='runs/sutradhar_164_phase2_readonly_audit_v1')
    ap.add_argument('--include-original-train', action='store_true', help='Read and hash original balanced_ablation_train.jsonl')
    ap.add_argument('--skip-hindi-sample', action='store_true')
    args = ap.parse_args()
    root = args.root.resolve(strict=True)
    target = Path(args.output)
    if not target.is_absolute(): target = root / target
    if target.exists(): raise FileExistsError(f'Never overwrite audit outputs: {target}')
    main_path = root / MAIN
    manifest_path = main_path / 'manifest.json'
    if not manifest_path.is_file(): raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('training_approved') is not False:
        raise ValueError('Main manifest training approval unexpectedly not false; audit aborted')

    candidates = [(lang, f'{MAIN}/{lang}/review_candidates.jsonl') for lang in ('hi','pa','en','hinglish')]
    for lang, rel in candidates:
        if not (root / rel).is_file(): raise FileNotFoundError(root / rel)
    if not args.skip_hindi_sample:
        if not (root / HINDI).is_file(): raise FileNotFoundError(root / HINDI)
        candidates.append(('hi_indiccorp_review_sample',HINDI))

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.sutradhar_164_', dir=target.parent))
    try:
        print('INDEXING_EVALUATION_REFERENCES', flush=True)
        eval_sigs, eval_detail = load_hashes(root, list(EVAL_PATHS), 'heldout', require_one=True)
        train_sigs, train_detail = (set(), {})
        if args.include_original_train:
            train_sigs, train_detail = load_hashes(root, [TRAIN_PATH], 'original_train', require_one=True)

        prior = {}  # Exact hashes, first record location; never raw text
        counters = {}
        flagged_path = tmp / 'review_flags_PRIVATE.csv'
        with flagged_path.open('x', encoding='utf-8', newline='') as fo:
            fields = ['corpus','language','line_number','normalized_text_sha256',
                      'possible_pii_flags','exact_duplicate_inside_candidates',
                      'exact_overlap_heldout','exact_overlap_original_train']
            writer = csv.DictWriter(fo, fieldnames=fields)
            writer.writeheader()
            for language, rel in candidates:
                stats = Counter()
                source_counters = defaultdict(Counter)
                for line_num, obj in read_jsonl(root / rel):
                    if obj.get('training_approved') is True:
                        raise AssertionError(f'Unexpected training-approved record at {rel}:{line_num}')
                    if language != 'hi_indiccorp_review_sample' and obj.get('lang') != language:
                        raise AssertionError(f'Unexpected language in {rel}:{line_num}')
                    if language == 'hi_indiccorp_review_sample' and obj.get('lang') != 'hi':
                        raise AssertionError(f'Unexpected Hindi language tag in {rel}:{line_num}')
                    text = obj['text']
                    sig = signature(text)
                    flags = flags_for(text)
                    privacy = [x for x in flags if not x.startswith('contains_url')]
                    prior_first = prior.get(sig)
                    duplicate = prior_first is not None
                    eval_hit = sig in eval_sigs
                    train_hit = sig in train_sigs if args.include_original_train else False
                    stats['total'] += 1
                    if not normalized(text): stats['empty_after_normalization'] += 1
                    if duplicate: stats['candidate_exact_duplicate'] += 1
                    if eval_hit: stats['exact_heldout_overlap'] += 1
                    if train_hit: stats['exact_original_train_overlap'] += 1
                    if privacy: stats['potential_pii_records'] += 1
                    if 'contains_url_not_automatically_pii' in flags: stats['url_records'] += 1
                    for flag in flags: stats['flag_'+flag] += 1
                    src = str(obj.get('source') or obj.get('source_file') or 'SOURCE_NOT_LABELED')
                    # Do not write source file paths derived from content or raw text to outputs.
                    source_key = hashlib.sha256(src.encode('utf-8')).hexdigest()[:16]
                    source_counters[source_key]['total'] += 1
                    if eval_hit: source_counters[source_key]['exact_eval_overlap'] += 1
                    if privacy: source_counters[source_key]['potential_pii'] += 1
                    if not duplicate: prior[sig] = (language, rel, line_num)
                    if privacy or duplicate or eval_hit or train_hit:
                        writer.writerow({
                            'corpus': rel, 'language': language, 'line_number': line_num,
                            'normalized_text_sha256': sig.hex(),
                            'possible_pii_flags': ';'.join(privacy),
                            'exact_duplicate_inside_candidates': int(duplicate),
                            'exact_overlap_heldout': int(eval_hit),
                            'exact_overlap_original_train': int(train_hit),
                        })
                    if stats['total'] % 100000 == 0:
                        print('CANDIDATE_PROGRESS', language, stats['total'], flush=True)
                counters[language] = {'counts': dict(stats), 'path': rel,
                                      'source_groups_hash_only': {k:dict(v) for k,v in source_counters.items()}}
                print('CANDIDATE_AUDITED',language,json.dumps(dict(stats),sort_keys=True),flush=True)

        main_count = sum(counters[x]['counts'].get('total',0) for x in ('hi','pa','en','hinglish'))
        expected = manifest.get('total_retained_review_only_records')
        if main_count != expected:
            raise AssertionError(f'Main manifest count mismatch: got {main_count} expected {expected}')
        if not args.skip_hindi_sample:
            hcount = counters['hi_indiccorp_review_sample']['counts']['total']
            hi_manifest_path = root / 'data/sutradhar_phase2_indiccorp_hindi_window_sample_v1/manifest.json'
            if hi_manifest_path.is_file():
                hi_manifest = json.loads(hi_manifest_path.read_text(encoding='utf-8'))
                if hi_manifest.get('training_approved') is not False:
                    raise AssertionError('Hindi review manifest is not explicitly unapproved')
                if int(hi_manifest.get('retained_review_candidates', -1)) != hcount:
                    raise AssertionError('Hindi review count differs from manifest')
        rights = read_rights(root)
        summary = {
            'script':'164_sutradhar_phase2_readonly_privacy_exact_overlap_v1',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'read_only_inputs': True,
            'training_approved': False,
            'input_manifest_training_approved': manifest.get('training_approved'),
            'main_records_verified': main_count,
            'hindi_sample_included': not args.skip_hindi_sample,
            'eval_reference_files': eval_detail,
            'original_train_reference_included': args.include_original_train,
            'original_train_reference': train_detail,
            'per_corpus': counters,
            'rights_existing_status_evidence': rights,
            'exact_overlap_evaluation_comprehensive': all(v['available'] for v in eval_detail.values()),
            'source_rights_cleared_by_this_script': False,
            'corpus_privacy_cleared_by_this_script': False,
            'near_duplicate_cleared_by_this_script': False,
            'semantic_contamination_cleared_by_this_script': False,
            'human_review_complete': False,
            'limitations': [
                'Regex privacy matches are provisional, with false positives/negatives. No matched PII strings are exported.',
                'Within-candidate and reference overlap is normalized full-text equality only, NOT fuzzy/passage/semantic near-duplicates.',
                'Missing held-out reference files remain untested; all mandatory reference coverage must be evidenced.',
                'Reference texts may appear in multiple validation splits; this tool does not establish benchmark independence.',
                'Source rights, underlying third-party rights, and privacy clearance require external human/legal verification.',
                'No new training, data promotion, source edits or checkpoint modifications performed.',
            ],
        }
        (tmp/'report.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        lines = ['# SUTRADHAR 164 — Phase 2 read-only audit', '',
                 f'Main review-only candidate count: **{main_count:,}**.',
                 f'Hindi separate sample: **{counters.get("hi_indiccorp_review_sample",{}).get("counts",{}).get("total",0):,}**.',
                 '', '| Corpus | Records | Possible PII | Duplicates within reviewed candidates | Exact eval overlap | Exact original-train overlap |',
                 '|---|---:|---:|---:|---:|---:|']
        for k,v in counters.items():
            c=v['counts']
            lines.append(f'| {k} | {c.get("total",0):,} | {c.get("potential_pii_records",0):,} | {c.get("candidate_exact_duplicate",0):,} | {c.get("exact_heldout_overlap",0):,} | {c.get("exact_original_train_overlap",0):,} |')
        lines += ['', '## Coverage and limitations',
                  f'- All eight named eval reference files available: **{summary["exact_overlap_evaluation_comprehensive"]}**.',
                  f'- Original train dataset indexed: **{args.include_original_train}**.',
                  '- Possible PII flags are private review leads, NOT proof of PII presence or absence.',
                  '- Exact full-text overlap is **not** passage-level, near-duplicate, or semantic contamination clearance.',
                  '- Rights inventory is descriptive evidence only. Training approval remains **FALSE**.',
                  '- `review_flags_PRIVATE.csv` contains hashed record references only; do not redistribute indiscriminately.',
                  '']
        (tmp/'SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8')
        if target.exists(): raise FileExistsError(target)
        tmp.rename(target)
    finally:
        if tmp.exists(): shutil.rmtree(tmp,ignore_errors=True)
    print('REPORT',target/'report.json',flush=True)
    print('SUMMARY',target/'SUMMARY.md',flush=True)
    print('TRAINING_APPROVED',False,flush=True)
    print('SUTRADHAR_164_READONLY_PHASE2_EXACT_PRIVACY_AUDIT_COMPLETE',flush=True)

if __name__=='__main__':main()
