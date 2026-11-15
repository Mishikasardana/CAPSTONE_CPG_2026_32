#!/usr/bin/env python3
"""Conservative, non-destructive Hinglish v3 cleaning and quarantine.

Output is a candidate and requires manual/language/license review before training.
"""
from __future__ import annotations

import hashlib
import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SOURCE = ROOT / 'data/hinglish_v3_candidate/train.jsonl'
DEST = ROOT / 'data/hinglish_v3_clean_candidate'
HELDOUT_PATHS = [
    'data/hindenglish_pilot_v1/validation.jsonl',
    'data/balanced_ablation_heldout.jsonl',
    'data/eval_clean/validation.jsonl',
    'data/eval_clean/validation_clean_v2.jsonl',
    'data/eval_clean/test.jsonl',
    'data/punjabi_longform_v2/validation.jsonl',
    'data/english_longform_v2/validation.jsonl',
    'data/english_pilot_v1/validation.jsonl',
]
LONG_NUMBER = re.compile(r'(?<!\w)\d{7,}(?!\w)')
TRAILING_COUNTER = re.compile(r'\s+\d{1,6}$')
VISIBLE_SPACE = re.compile(r'\s+')
BAD_CHAR = '\ufffd'


def norm(text: str) -> str:
    return VISIBLE_SPACE.sub(' ', html.unescape(text).casefold()).strip()


def digest(text: str) -> bytes:
    return hashlib.blake2b(norm(text).encode('utf-8'), digest_size=16).digest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            text = obj.get('text')
            if isinstance(text, str) and text.strip():
                yield line_number, obj, text


def main():
    assert SOURCE.is_file(), SOURCE
    assert not DEST.exists(), f'Refusing overwrite: {DEST}'
    heldouts = [ROOT / x for x in HELDOUT_PATHS]
    assert all(x.is_file() for x in heldouts)

    heldout_hashes = set()
    for p in heldouts:
        n = 0
        for _, _, text in read_jsonl(p):
            heldout_hashes.add(digest(text))
            n += 1
        print('HELDOUT_INDEXED', p.relative_to(ROOT), n, flush=True)

    # A two-pass family count ensures counter removal is applied only when a
    # repeated base text was actually observed, not to every legitimate number.
    family_counts = Counter()
    for _, _, text in read_jsonl(SOURCE):
        cleaned = html.unescape(text)
        family = TRAILING_COUNTER.sub('', norm(cleaned))
        family_counts[family] += 1

    DEST.mkdir(parents=True)
    train = DEST / 'train.jsonl'
    quarantine = DEST / 'quarantine.jsonl'
    report = DEST / 'report.json'
    sample_path = DEST / 'review_sample.txt'
    rng = random.Random(2026)
    review = []
    stats = Counter()
    seen_final = set()
    quarantine_reasons = Counter()

    with train.open('w', encoding='utf-8') as out, quarantine.open('w', encoding='utf-8') as q:
        for source_line, obj, raw in read_jsonl(SOURCE):
            stats['input'] += 1
            fixed = html.unescape(raw)
            if fixed != raw:
                stats['html_unescaped'] += 1
            reasons = []
            if BAD_CHAR in fixed:
                reasons.append('replacement_character')
            if LONG_NUMBER.search(fixed):
                reasons.append('long_numeric_identifier_candidate')

            # A repeated comment differing only by short terminal counters
            # contributes only one normalized version to the clean dataset.
            family = TRAILING_COUNTER.sub('', norm(fixed))
            if family_counts[family] > 1 and TRAILING_COUNTER.search(norm(fixed)):
                fixed = TRAILING_COUNTER.sub('', fixed).rstrip()
                stats['trailing_counter_removed_in_repeated_family'] += 1

            fingerprint = digest(fixed)
            if fingerprint in heldout_hashes:
                reasons.append('heldout_exact_overlap_after_normalization')
            if fingerprint in seen_final:
                reasons.append('duplicate_after_normalization')

            if reasons:
                stats['quarantined'] += 1
                for reason in set(reasons):
                    quarantine_reasons[reason] += 1
                # Quarantine text is kept local and should not be uploaded or
                # published without a privacy review.
                q.write(json.dumps({'source_line': source_line, 'reason': sorted(set(reasons)),
                                    'record': obj}, ensure_ascii=False) + '\n')
                continue

            seen_final.add(fingerprint)
            item = dict(obj)
            item['text'] = fixed
            item['v3_stage'] = 'conservative_clean_candidate'
            out.write(json.dumps(item, ensure_ascii=False) + '\n')
            stats['accepted'] += 1
            if len(review) < 30:
                review.append(fixed)
            else:
                j = rng.randrange(stats['accepted'])
                if j < 30:
                    review[j] = fixed

    sample_path.write_text('\n\n'.join(f'{i}. {s}' for i, s in enumerate(review, 1)), encoding='utf-8')
    payload = {
        'status': 'CANDIDATE_NOT_QUALITY_APPROVED',
        'input': str(SOURCE), 'input_sha256': sha256(SOURCE),
        'output': str(train), 'output_sha256': sha256(train),
        'quarantine_file': str(quarantine),
        'heldouts': [str(p) for p in heldouts],
        'counts': dict(stats), 'quarantine_reasons': dict(quarantine_reasons),
        'html_entity_decoded': True,
        'counter_rule': 'remove trailing 1-6 digit number only if its normalized base appears repeatedly',
        'hash_rule': 'casefold + whitespace + html.unescape',
        'near_duplicate_checked': 'only trailing-counter families, not general near-duplicate search',
        'linguistic_quality_approved': False, 'license_verified': False,
        'privacy_review_complete': False, 'ready_for_training': False,
    }
    report.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    print('COUNTS', json.dumps(dict(stats)), flush=True)
    print('QUARANTINE_REASONS', json.dumps(dict(quarantine_reasons)), flush=True)
    print('OUTPUT', train, flush=True)
    print('REVIEW_SAMPLE', sample_path, flush=True)
    print('REPORT', report, flush=True)
    print('HINGLISH_V3_CONSERVATIVE_CLEAN_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
