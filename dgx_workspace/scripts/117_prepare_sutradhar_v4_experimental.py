#!/usr/bin/env python3
"""SUTRADHAR 117 -- conservative, auditable v4 experimental candidate.

Non-destructive. No source is designated licensed or fully QA-approved. This
is a small noncommercial research-pilot data preparation aid, not a release gate.
Existing v3 sources, 32K tokenizer, evaluations and checkpoints are untouched.
Standard library only; refuses to overwrite any destination.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata

DEFAULT_ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SOURCES = {
    'hi': 'data/hindi_v3_candidate/train.jsonl',
    'pa': 'data/punjabi_v3_clean_candidate/train.jsonl',
    'en': 'data/english_v3_candidate/train.jsonl',
    'hinglish': 'data/hinglish_v3_clean_candidate/train.jsonl',
}
HELDS = [
    'data/balanced_ablation_heldout.jsonl',
    'data/eval_clean/validation.jsonl',
    'data/eval_clean/validation_clean_v2.jsonl',
    'data/eval_clean/test.jsonl',
    'data/punjabi_longform_v2/validation.jsonl',
    'data/english_longform_v2/validation.jsonl',
    'data/english_pilot_v1/validation.jsonl',
    'data/hindenglish_pilot_v1/validation.jsonl',
]
EMAIL = re.compile(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b')
URL = re.compile(r'https?://|www\.', re.I)
LONG_NUMBER = re.compile(r'(?<!\d)\d{10,}(?!\d)')
BAD_CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')


def norm(text):
    return ' '.join(text.casefold().split())


def fp(text):
    return hashlib.blake2b(norm(text).encode('utf-8'), digest_size=16).digest()


def word_tokens(text):
    buf = []
    for ch in text.casefold():
        if unicodedata.category(ch)[0] in ('L', 'M', 'N'):
            buf.append(ch)
        elif buf:
            yield ''.join(buf)
            buf.clear()
    if buf:
        yield ''.join(buf)


def punct_fp(text):
    """Conservative punctuation-insensitive equality; NOT fuzzy near dedup."""
    return hashlib.blake2b(' '.join(word_tokens(text)).encode('utf-8'), digest_size=16).digest()


def repeated_phrase(text):
    words = list(word_tokens(text))
    if len(words) < 28:
        return False
    counts = Counter(zip(words, words[1:], words[2:], words[3:]))
    return max(counts.values(), default=0) >= 5


def script_ratio(text, lang):
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    if lang == 'hi':
        good = sum('\u0900' <= ch <= '\u097f' for ch in letters)
    elif lang == 'pa':
        good = sum('\u0a00' <= ch <= '\u0a7f' for ch in letters)
    else:
        good = sum('a' <= ch.lower() <= 'z' for ch in letters)
    return good / len(letters)


def screen(text, lang):
    """Returns hard excludes and advisory flags. Never makes a rights decision."""
    hard, review = [], []
    if '\ufffd' in text or BAD_CONTROL.search(text):
        hard.append('encoding_or_control')
    if EMAIL.search(text) or LONG_NUMBER.search(text):
        hard.append('potential_private_identifier')
    if URL.search(text):
        # Conservative: avoid source URLs and URL-linked text in experimental cache.
        hard.append('link_present_requires_rights_review')
    letters = sum(ch.isalpha() for ch in text)
    if letters < 12 or len(text.strip()) < (18 if lang == 'hinglish' else 30):
        hard.append('insufficient_language_signal')
    ratio = script_ratio(text, lang)
    if lang in ('hi', 'pa') and letters >= 24 and ratio < .45:
        hard.append('unexpected_primary_script')
    if lang == 'en' and letters >= 24 and ratio < .50:
        review.append('english_script_mix')
    if lang == 'hinglish' and letters >= 24 and ratio < .30:
        review.append('hinglish_script_mix')
    if repeated_phrase(text):
        hard.append('strong_repetition')
    if lang == 'pa':
        review.append('punjabi_naturalness_not_verified')
    if lang == 'en' and (text.count('|') >= 5 or text.count('==') >= 3):
        review.append('possible_reference_or_markup')
    if lang == 'hinglish' and len(text) < 140:
        review.append('short_conversation_intentionally_retained')
    return hard, review


def iter_lines(path):
    with path.open('rb') as f:
        for lineno, raw in enumerate(f, 1):
            if raw.strip():
                try:
                    obj = json.loads(raw)
                except (ValueError, UnicodeError):
                    yield lineno, None, raw
                    continue
                yield lineno, obj, raw


def build_heldout(root):
    exact = set()
    punctuation = set()
    stats = {}
    for rel in HELDS:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f'Required heldout absent: {path}')
        inspected = usable = 0
        for _, obj, _ in iter_lines(path):
            inspected += 1
            if not isinstance(obj, dict):
                continue
            s = obj.get('text', '')
            if isinstance(s, str) and s.strip():
                exact.add(fp(s))
                if len(s) >= 80 and sum(ch.isalpha() for ch in s) >= 40:
                    punctuation.add(punct_fp(s))
                usable += 1
        stats[rel] = {'inspected': inspected, 'text_records': usable}
        print('HELDOUT_INDEXED', rel, usable, flush=True)
    return exact, punctuation, stats


def prepare(root, dest, max_records, manual_exclusions_path):
    if dest.exists():
        raise FileExistsError(f'Refusing overwrite: {dest}')
    building = dest.with_name(dest.name + '.building')
    if building.exists():
        raise FileExistsError(f'Incomplete output already exists: {building}')
    for rel in SOURCES.values():
        if not (root / rel).is_file():
            raise FileNotFoundError(root / rel)
    if not manual_exclusions_path.is_file():
        raise FileNotFoundError(f'Upload manual exclusions JSON: {manual_exclusions_path}')
    manual = json.loads(manual_exclusions_path.read_text(encoding='utf-8'))
    manual_exclusions = {lang: set(map(int, manual['exclude_source_lines'][lang]))
                         for lang in SOURCES}
    if sum(len(x) for x in manual_exclusions.values()) != 9:
        raise ValueError('Unexpected manual exclusion counts; review JSON')
    exact_hold, punct_hold, held_stats = build_heldout(root)
    seen_exact, seen_punct = set(), set()
    building.mkdir(parents=True)
    manifest = {
        'status': 'V4_EXPERIMENTAL_NOT_QA_OR_RIGHTS_APPROVED',
        'training_experiment_only': True,
        'full_training_release_or_commercial_use_approved': False,
        'policy_version': '117_v4_conservative_2026_10_30',
        'seed': 2026,
        'sources': SOURCES,
        'heldout_files': held_stats,
        'manual_exclusions_json': str(manual_exclusions_path),
        'manual_exclusions_by_language': {k: sorted(v) for k, v in manual_exclusions.items()},
        'heldout_method': 'exact casefold+whitespace; punctuation-insensitive equality only for text >=80 characters',
        'heldout_not_done': 'True fuzzy near-duplicates and semantic contamination NOT tested',
        'licensing_notes': {
            'hi': 'Recorded upstream IndicCorpV2; record-level rights and transformation still incomplete',
            'pa': 'Sangraha: document-level underlying web/PDF rights and fluency unresolved',
            'en': 'Wikipedia: verify attribution/share-alike obligations',
            'hinglish': 'L3Cube-HingCorpus: CC BY-NC-SA 4.0; only conditional noncommercial research',
        },
        'quality_notes': [
            'Punjabi grammaticality/translation naturalness NOT automatically certified',
            'Short valid Hinglish deliberately retained',
            'Advisory flags do not imply rejection or certification',
            'Possible identifiers/URLs are conservatively excluded from experimental data only',
            'Romanised Punjabi source not independently verified',
            'Quality remains unrepresentative until stratified uncapped QA is complete',
            'Do not claim Corpus v4 is suitable for release or unrestricted training',
        ],
        'languages': {},
    }
    try:
        for lang, rel in SOURCES.items():
            src = root / rel
            langdir = building / lang
            langdir.mkdir()
            out = langdir / 'train.jsonl'
            rejects = langdir / 'excluded_reason_counts.json'
            counts, reasons, advisories = Counter(), Counter(), Counter()
            src_hash, out_hash = hashlib.sha256(), hashlib.sha256()
            with src.open('rb') as f, out.open('wb') as w:
                for lineno, raw in enumerate(f, 1):
                    if max_records and lineno > max_records:
                        break
                    src_hash.update(raw)
                    counts['records_read'] += 1
                    if lineno in manual_exclusions[lang]:
                        reasons['excluded_by_human_review_no'] += 1
                        continue
                    try:
                        obj = json.loads(raw)
                    except (ValueError, UnicodeError):
                        reasons['invalid_json'] += 1
                        continue
                    if not isinstance(obj, dict):
                        reasons['invalid_record'] += 1
                        continue
                    text = obj.get('text', '')
                    if not isinstance(text, str) or not text.strip():
                        reasons['empty_or_nontext'] += 1
                        continue
                    # Hinglish source retains its verified upstream tag.
                    allowed_tags = ((None, 'hinglish', 'hinglish_candidate')
                                    if lang == 'hinglish' else (None, lang))
                    if obj.get('lang') not in allowed_tags:
                        reasons['unexpected_lang_tag'] += 1
                        continue
                    if obj.get('split', 'train') != 'train':
                        reasons['nontrain_split'] += 1
                        continue
                    if lang == 'hi' and obj.get('source') == 'ai4bharat_indicglue_wnli':
                        reasons['benchmark_wnli_excluded'] += 1
                        continue
                    hard, review = screen(text, lang)
                    if hard:
                        reasons.update(hard)
                        counts['excluded_any_quality_flag'] += 1
                        continue
                    # Exact duplication across all four languages and all heldout splits.
                    a = fp(text)
                    if a in exact_hold:
                        reasons['heldout_exact'] += 1
                        continue
                    if a in seen_exact:
                        reasons['train_exact_duplicate'] += 1
                        continue
                    b = None
                    if len(text) >= 80 and sum(ch.isalpha() for ch in text) >= 40:
                        b = punct_fp(text)
                        if b in punct_hold:
                            reasons['heldout_punctuation_equal'] += 1
                            continue
                        if b in seen_punct:
                            reasons['train_punctuation_equal'] += 1
                            continue
                    obj = dict(obj)
                    obj['v4_source_line'] = lineno
                    obj['v4_quality_status'] = 'EXPERIMENTAL_SCREENED_NOT_QA_APPROVED'
                    if review:
                        obj['v4_review_flags'] = review
                        advisories.update(review)
                    payload = (json.dumps(obj, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
                    w.write(payload)
                    out_hash.update(payload)
                    seen_exact.add(a)
                    if b is not None:
                        seen_punct.add(b)
                    counts['retained'] += 1
                    if lineno % 500000 == 0:
                        print('PROGRESS', lang, lineno, dict(counts), flush=True)
            rejects.write_text(json.dumps({'reasons_overlapping': dict(reasons), 'advisory_flags_retained': dict(advisories)}, indent=2), encoding='utf-8')
            manifest['languages'][lang] = {
                'source': rel,
                'source_sha256': src_hash.hexdigest() if max_records is None else None,
                'source_prefix_sha256': src_hash.hexdigest() if max_records is not None else None,
                'output_sha256': out_hash.hexdigest(),
                'output': str(dest / lang / 'train.jsonl'),
                'counts': dict(counts),
                'exclusions_by_reason_overlap': dict(reasons),
                'advisory_flags_retained': dict(advisories),
            }
            print('LANGUAGE_PREPARED', lang, json.dumps(manifest['languages'][lang]['counts']), flush=True)
        for name, info in manifest['languages'].items():
            if info['counts'].get('retained', 0) <= 0:
                raise RuntimeError(f'No usable records for {name}; '  
                                   f'counts={info["counts"]}, '  
                                   f'reasons={info["exclusions_by_reason_overlap"]}')
        manifest['max_records_per_language_for_test_only'] = max_records
        (building / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
        os.rename(building, dest)
        print('V4_EXPERIMENTAL_DATA_PREP_COMPLETE', flush=True)
        print('DATA', dest, flush=True)
        print('MANIFEST', dest / 'manifest.json', flush=True)
    except Exception:
        print('INCOMPLETE_BUILD_REQUIRES_INSPECTION', building, flush=True)
        raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--dest', type=Path)
    ap.add_argument('--manual-exclusions', type=Path, default=None)
    ap.add_argument('--max-records', type=int, default=None,
                    help='Tests only: first N source records per language; no approval claims')
    args = ap.parse_args()
    root = args.root.resolve()
    dest = (args.dest or root / 'data/corpus_v4_experimental_v1').resolve()
    assert args.max_records is None or args.max_records > 0
    if dest == root or dest in [root / rel for rel in SOURCES.values()]:
        raise ValueError("Unsafe destination")
    manual_path = (args.manual_exclusions or root / 'data/SUTRADHAR_117_manual_exclusions_v1.json').resolve()
    prepare(root, dest, args.max_records, manual_path)
