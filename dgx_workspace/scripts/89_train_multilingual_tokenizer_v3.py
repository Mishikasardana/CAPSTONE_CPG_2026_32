#!/usr/bin/env python3
"""SUTRADHAR 32K balanced tokenizer *candidate*. Never modifies the model or baseline tokenizer."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
BASELINE = ROOT / 'tokenizer/sutradhar_hf'
TRAIN = {
    'hi': (ROOT / 'data/balanced_ablation_train.jsonl', 'hi'),
    'pa': (ROOT / 'data/punjabi_longform_v2/train.jsonl', None),
    'en': (ROOT / 'data/english_pilot_v1/train.jsonl', None),
    'hinglish': (ROOT / 'data/hindenglish_pilot_v1/train.jsonl', None),
}
EVAL = {
    'hi': (ROOT / 'data/balanced_ablation_heldout.jsonl', 'hi'),
    'pa': (ROOT / 'data/balanced_ablation_heldout.jsonl', 'pa'),
    'en': (ROOT / 'data/english_pilot_v1/validation.jsonl', None),
    'hinglish': (ROOT / 'data/hindenglish_pilot_v1/validation.jsonl', None),
}
OUT = ROOT / 'tokenizer/experiments/balanced_32k_candidate_v3'


def reservoir(path, where_lang, limit, seed, max_chars=800):
    """Deterministic uniform record sample. Sample uses only training files."""
    rng = random.Random(seed)
    result = []
    eligible = 0
    with path.open('r', encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if where_lang is not None and obj.get('lang') != where_lang:
                continue
            txt = obj.get('text')
            if not isinstance(txt, str):
                continue
            txt = txt.strip()
            if len(txt.split()) < 5:
                continue
            # Document truncation is only for the vocabulary-training probe.
            # This preserves representative source tokens and bounds RAM/time.
            if max_chars:
                txt = txt[:max_chars]
            eligible += 1
            if len(result) < limit:
                result.append(txt)
            else:
                j = rng.randrange(eligible)
                if j < limit:
                    result[j] = txt
    return result, eligible


def metric(tokenizer, texts):
    tokens = 0
    words = 0
    for k in range(0, len(texts), 64):
        batch = texts[k:k+64]
        ids = tokenizer(batch, add_special_tokens=False, truncation=False)['input_ids']
        tokens += sum(len(x) for x in ids)
        words += sum(len(t.split()) for t in batch)
    return {'words': words, 'text_tokens': tokens, 'fertility': tokens / words}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-records', type=int, default=25000)
    ap.add_argument('--eval-records', type=int, default=3000)
    ap.add_argument('--vocab-size', type=int, default=32000)
    args = ap.parse_args()
    assert args.train_records >= 1000 and args.eval_records >= 100
    assert args.vocab_size >= 1000
    assert BASELINE.is_dir()
    if OUT.exists():
        raise SystemExit(f'Candidate directory already exists; refusing to overwrite: {OUT}')
    for path, _ in list(TRAIN.values()) + list(EVAL.values()):
        assert path.is_file(), f'Missing: {path}'

    original = AutoTokenizer.from_pretrained(str(BASELINE), local_files_only=True, use_fast=True)
    assert original.is_fast and len(original) == 32000
    print('BASELINE_SPECIAL_IDS:', {'bos': original.bos_token_id,
        'eos': original.eos_token_id, 'pad': original.pad_token_id}, flush=True)

    training = {}
    for i, (lang, (path, label)) in enumerate(TRAIN.items()):
        rows, eligible = reservoir(path, label, args.train_records, 100 + i, 500)
        assert rows, lang
        training[lang] = rows
        print('TRAIN_SAMPLE:', lang, 'records', len(rows), 'eligible', eligible,
              'characters', sum(map(len, rows)), flush=True)

    validation = {}
    for i, (lang, (path, label)) in enumerate(EVAL.items()):
        rows, eligible = reservoir(path, label, args.eval_records, 700 + i, 0)
        assert rows, lang
        validation[lang] = rows
        print('EVAL_SAMPLE:', lang, 'records', len(rows), 'eligible', eligible, flush=True)

    # Explicitly increase the presence of English/Hinglish during merge learning;
    # leave Hindi/Punjabi in the corpus to protect their efficiency.
    schedule = ['hi', 'hi', 'hi', 'hi', 'pa', 'pa', 'en', 'en', 'hinglish', 'hinglish']
    def batches():
        rng = random.Random(2026)
        buckets = {lang: list(rows) for lang, rows in training.items()}
        for rows in buckets.values():
            rng.shuffle(rows)
        for lang in schedule:
            rows = buckets[lang]
            for i in range(0, len(rows), 256):
                yield rows[i:i+256]

    print('TRAINING_SEPARATE_CANDIDATE_TOKENIZER', flush=True)
    candidate = original.train_new_from_iterator(
        batches(), vocab_size=args.vocab_size, min_frequency=2
    )
    print('CANDIDATE_VOCAB_LENGTH:', len(candidate), flush=True)
    assert candidate.is_fast

    results = {}
    all_improved = True
    for lang, examples in validation.items():
        old = metric(original, examples)
        new = metric(candidate, examples)
        reduction = 100 * (old['fertility'] - new['fertility']) / old['fertility']
        results[lang] = {'original': old, 'candidate': new,
                         'change_percent': round(-reduction, 3),
                         'token_reduction_percent': round(reduction, 3)}
        if new['fertility'] >= old['fertility']:
            all_improved = False
        print(f"RESULT {lang}: original={old['fertility']:.6f} "
              f"candidate={new['fertility']:.6f} reduction={reduction:.2f}%", flush=True)

    for lang, sentence in {
        'hi': 'भारत में शिक्षा का महत्व बहुत अधिक है।',
        'pa': 'ਪੰਜਾਬ ਵਿੱਚ ਸਿੱਖਿਆ ਦਾ ਬਹੁਤ ਮਹੱਤਵ ਹੈ।',
        'en': 'Education is important for the future of society.',
        'hinglish': 'Aaj university mein bahut important lecture hai.',
    }.items():
        ids = candidate.encode(sentence, add_special_tokens=False)
        decoded = candidate.decode(ids, skip_special_tokens=False)
        print('ROUNDTRIP', lang, decoded == sentence, 'TOKENS', len(ids), flush=True)
        assert decoded == sentence, f'Roundtrip failed for {lang}'

    OUT.mkdir(parents=True, exist_ok=False)
    candidate.save_pretrained(str(OUT))
    report = {
        'status': 'EXPERIMENTAL; INCOMPATIBLE WITH CURRENT 69600-STEP CHECKPOINT',
        'baseline': str(BASELINE),
        'candidate': str(OUT),
        'candidate_vocabulary_size': len(candidate),
        'train_record_limit_per_language': args.train_records,
        'eval_record_limit_per_language': args.eval_records,
        'training_schedule': schedule,
        'metrics': results,
        'all_four_improved': all_improved,
        'warning': 'Training is sampled; evaluate on stricter, deduplicated held-out texts. '
                   'Never replace original tokenizer or existing model checkpoint.',
    }
    (OUT / 'comparison.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print('TOKENIZER_CANDIDATE_AUDIT_COMPLETE', flush=True)
    print('RESULT_FILE:', OUT / 'comparison.json', flush=True)

if __name__ == '__main__':
    main()
