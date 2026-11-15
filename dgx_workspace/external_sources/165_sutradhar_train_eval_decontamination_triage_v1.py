#!/usr/bin/env python3
"""SUTRADHAR 165: original-train/eval exact-contamination audit and Phase-2 review triage.

READ-ONLY inputs. No training approval, no raw text or PII in outputs.
This is normalized exact-match screening, NOT fuzzy/passage/semantic leakage clearance.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unicodedata
import re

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
TRAIN = 'data/balanced_ablation_train.jsonl'
NORM_WS = re.compile(r'\s+')


def sha(text: str) -> str:
    n = NORM_WS.sub(' ', unicodedata.normalize('NFC', text).casefold()).strip()
    return hashlib.sha256(n.encode('utf-8')).hexdigest()


def stream(path: Path):
    with path.open('r', encoding='utf-8') as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                ob = json.loads(line)
            except Exception as e:
                raise ValueError(f'Invalid JSON: {path.name}:{line_no}') from e
            if not isinstance(ob, dict) or not isinstance(ob.get('text'), str):
                raise ValueError(f'Text missing: {path.name}:{line_no}')
            yield line_no, ob


def get_flags(path: Path):
    """Flags written by Script164. One row per flagged candidate."""
    flags = {}
    with path.open('r', encoding='utf-8', newline='') as f:
        rd = csv.DictReader(f)
        needed = {'corpus','language','line_number','normalized_text_sha256',
                  'possible_pii_flags','exact_duplicate_inside_candidates',
                  'exact_overlap_heldout','exact_overlap_original_train'}
        if not needed.issubset(rd.fieldnames or []):
            raise ValueError('Script164 private flags schema is different')
        for r in rd:
            key = (r['corpus'], int(r['line_number']))
            if key in flags:
                raise ValueError(f'Duplicate Script164 flag key: {key}')
            flags[key] = r
    return flags


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('/workspace/SUTRADHAR_1B_A100_PHASE1'))
    ap.add_argument('--audit-dir', default='runs/sutradhar_164_phase2_readonly_audit_v1')
    ap.add_argument('--output', default='runs/sutradhar_165_train_eval_exact_and_phase2_triage_v1')
    args = ap.parse_args()
    root = args.root.resolve(strict=True)
    out = Path(args.output)
    if not out.is_absolute(): out = root / out
    if out.exists():
        raise FileExistsError(f'Output already exists; refusing overwrite: {out}')
    audit = Path(args.audit_dir)
    if not audit.is_absolute(): audit = root / audit
    rep = json.loads((audit/'report.json').read_text(encoding='utf-8'))
    assert rep['training_approved'] is False, 'Script164 must prohibit training'
    assert rep['original_train_reference_included'] is True, 'Script164 must have indexed original training corpus'
    assert rep['exact_overlap_evaluation_comprehensive'] is True, 'Script164 eval coverage incomplete'
    allflags = get_flags(audit/'review_flags_PRIVATE.csv')
    print('SCRIPT164_PRIVATE_FLAGS_READ', len(allflags), flush=True)
    eval_sets = {}
    eval_counts = {}
    for rel in EVAL_PATHS:
        p = root/rel
        if not p.is_file(): raise FileNotFoundError(p)
        hs = set()
        rows=0
        for _, obj in stream(p):
            rows += 1
            hs.add(sha(obj['text']))
        eval_sets[rel] = hs
        eval_counts[rel] = {'rows': rows, 'unique_normalized_texts':len(hs),
                            'within_file_duplicate_rows': rows-len(hs)}
        print('EVAL_INDEXED',rel,'ROWS',rows,'UNIQUE',len(hs),flush=True)
    # Quantify shared exact texts across nominal eval splits; overlap is not necessarily leakage.
    pairs = []
    for i,a in enumerate(EVAL_PATHS):
        for b in EVAL_PATHS[i+1:]:
            n = len(eval_sets[a] & eval_sets[b])
            if n: pairs.append({'a':a,'b':b,'unique_shared_texts':n})
    eval_all = set().union(*eval_sets.values())
    train_eval_hits = Counter()
    train_rows = 0
    unique_train = set()
    train_to_eval_unique = set()
    train_rows_with_any_eval_match = 0
    p_train = root/TRAIN
    if not p_train.is_file(): raise FileNotFoundError(p_train)
    for _, obj in stream(p_train):
        train_rows += 1
        h = sha(obj['text'])
        unique_train.add(h)
        if h in eval_all:
            train_rows_with_any_eval_match += 1
            train_to_eval_unique.add(h)
            for rel, hs in eval_sets.items():
                if h in hs: train_eval_hits[rel] += 1
        if train_rows % 500000 == 0:
            print('TRAIN_EVAL_PROGRESS',train_rows,flush=True)
    print('TRAIN_EVAL_COMPLETE','ROWS',train_rows,'OVERLAPPING_ROWS',train_rows_with_any_eval_match,flush=True)
    # Strict triage of all review-only samples; it creates no training-ready records.
    candidates = [(lang, f'{MAIN}/{lang}/review_candidates.jsonl') for lang in ('hi','pa','en','hinglish')]
    candidates.append(('hi_indiccorp_review_sample', HINDI))
    tmp_parent = out.parent
    tmp_parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=tmp_parent, prefix='.sutradhar_165_'))
    try:
        by_lang = {}
        flags_seen = set()
        with (tmp/'review_triage_PRIVATE.csv').open('x', encoding='utf-8',newline='') as fh:
            cols=['corpus','line_number','normalized_text_sha256','review_route','flag_possible_pii',
                  'flag_eval_overlap','flag_original_training_overlap','flag_internal_duplicate']
            writer=csv.DictWriter(fh,fieldnames=cols)
            writer.writeheader()
            for lang, rel in candidates:
                c = Counter()
                for line_no, obj in stream(root/rel):
                    if obj.get('training_approved') is True:
                        raise AssertionError(f'Unexpected training-approved sample {rel}:{line_no}')
                    key=(rel,line_no)
                    rec=allflags.get(key)
                    h=sha(obj['text'])
                    if rec is not None:
                        flags_seen.add(key)
                        if rec['normalized_text_sha256'] != h:
                            raise AssertionError(f'Script164 record drift at {rel}:{line_no}')
                    pii=bool(rec and rec['possible_pii_flags'])
                    overlap_eval=bool(rec and rec['exact_overlap_heldout']=='1')
                    overlap_train=bool(rec and rec['exact_overlap_original_train']=='1')
                    dup=bool(rec and rec['exact_duplicate_inside_candidates']=='1')
                    if overlap_eval:
                        route='EXCLUDE_EXACT_EVAL_MATCH'
                    elif overlap_train:
                        route='EXCLUDE_EXACT_ORIGINAL_TRAIN_REUSE'
                    elif pii:
                        route='QUARANTINE_POSSIBLE_PII'
                    elif dup:
                        route='QUARANTINE_DUPLICATE'
                    else:
                        route='REVIEW_NEARDUP_PRIVACY_SOURCE_RIGHTS_REQUIRED'
                    c['total']+=1
                    c[route]+=1
                    if pii:c['possible_pii']+=1
                    if overlap_eval:c['exact_eval_overlap']+=1
                    if overlap_train:c['exact_original_train_overlap']+=1
                    if dup:c['internal_exact_duplicate']+=1
                    writer.writerow({'corpus':rel,'line_number':line_no,'normalized_text_sha256':h,
                        'review_route':route,'flag_possible_pii':int(pii),'flag_eval_overlap':int(overlap_eval),
                        'flag_original_training_overlap':int(overlap_train),'flag_internal_duplicate':int(dup)})
                by_lang[lang] = dict(c)
                expected=rep['per_corpus'][lang]['counts']
                for label,key in [('total','total'),('possible_pii','potential_pii_records'),
                                  ('exact_eval_overlap','exact_heldout_overlap'),
                                  ('exact_original_train_overlap','exact_original_train_overlap'),
                                  ('internal_exact_duplicate','candidate_exact_duplicate')]:
                    if c[label] != expected.get(key,0):
                        raise AssertionError(f'Script164 count mismatch {lang}:{label} {c[label]} != {expected.get(key,0)}')
                print('TRIAGE',lang,json.dumps(dict(c),sort_keys=True),flush=True)
        if flags_seen != set(allflags):
            raise AssertionError(f'Unmatched Script164 flags: {len(set(allflags)-flags_seen)}')
        data={
            'script':'165_sutradhar_train_eval_decontamination_triage_v1',
            'time_utc':datetime.now(timezone.utc).isoformat(),
            'training_approved':False,'no_training_performed':True,'read_only_sources':True,
            'original_train_rows':train_rows,
            'original_train_unique_normalized_texts':len(unique_train),
            'original_train_duplicate_rows':train_rows-len(unique_train),
            'original_train_rows_with_any_exact_eval_match':train_rows_with_any_eval_match,
            'original_train_unique_texts_with_any_exact_eval_match':len(train_to_eval_unique),
            'train_rows_matching_each_eval_file':dict(train_eval_hits),
            'evaluation_inventory':eval_counts,
            'evaluation_pairwise_exact_text_overlap':pairs,
            'phase2_review_routes':by_lang,
            'phase2_main_train_approval':False,
            'indiccorp_sample_train_approval':False,
            'source_rights_evidence_from_164':rep.get('rights_existing_status_evidence',{}),
            'data_constraints': [
                'Only normalized full-text exact comparisons; no passage-level, near duplicate, or semantic leakage clearance.',
                'An exact train/eval match can arise for many reasons; it is a contamination risk needing investigation, not proof of intentional leakage.',
                'Per-file train-overlap counts may include shared texts across multiple eval splits; do not sum them as unique training rows.',
                'Flags from Script164 are only heuristic privacy leads and do not constitute comprehensive privacy clearance.',
                'Source-rights, privacy, review quality, and near-duplicate status are unresolved for all retained candidates.',
                'The PRIVATE CSV includes hashed content and source line numbers; do not publish it without appropriate review.',
                'No data promotion, data modification, checkpoint modification, or model training has occurred.',
            ]
        }
        (tmp/'report.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        ls=['# SUTRADHAR 165 — Exact train/eval decontamination and Phase 2 triage','',
            '**READ-ONLY. NO TRAINING APPROVAL. NOT A COMPLETE LEAKAGE AUDIT.**','',
            f'Original train rows scanned: **{train_rows:,}**; unique normalized texts: **{len(unique_train):,}**.',
            f'Unique normalized original-train texts overlapping ≥1 eval reference: **{len(train_to_eval_unique):,}**.','',
            '| Eval reference | Eval rows | Exact matching training rows |', '|---|---:|---:|']
        for rel in EVAL_PATHS:
            ls.append(f'| {rel} | {eval_counts[rel]["rows"]:,} | {train_eval_hits[rel]:,} |')
        ls+=['','## Review-only Phase 2 routing','',
             '| Corpus | Records | Exclude eval | Reuse of original training | PII review | Duplicate review | Other records needing rights + near-dupe review |',
             '|---|---:|---:|---:|---:|---:|---:|']
        for lang,c in by_lang.items():
            ls.append(f'| {lang} | {c.get("total",0):,} | {c.get("EXCLUDE_EXACT_EVAL_MATCH",0):,} | {c.get("EXCLUDE_EXACT_ORIGINAL_TRAIN_REUSE",0):,} | {c.get("QUARANTINE_POSSIBLE_PII",0):,} | {c.get("QUARANTINE_DUPLICATE",0):,} | {c.get("REVIEW_NEARDUP_PRIVACY_SOURCE_RIGHTS_REQUIRED",0):,} |')
        ls+=['','All routing categories are **non-training-approved**; the final category explicitly requires near-duplicate/privacy/source-rights work.',
              'Every input is read-only and no source text is exported. Review the private CSV under access controls.','',
              'Evaluation pairs sharing normalized exact texts are listed in `report.json`; duplication among evaluation sets does not by itself imply train leakage.','']
        (tmp/'SUMMARY.md').write_text('\n'.join(ls),encoding='utf-8')
        os.chmod(tmp/'review_triage_PRIVATE.csv',0o600)
        if out.exists():raise FileExistsError(out)
        tmp.rename(out)
    finally:
        if tmp.exists():shutil.rmtree(tmp,ignore_errors=True)
    print('REPORT',out/'report.json',flush=True)
    print('SUMMARY',out/'SUMMARY.md',flush=True)
    print('PRIVATE_TRIAGE',out/'review_triage_PRIVATE.csv',flush=True)
    print('TRAINING_APPROVED',False,flush=True)
    print('SUTRADHAR_165_TRAIN_EVAL_TRIAGE_COMPLETE',flush=True)

if __name__=='__main__': main()
