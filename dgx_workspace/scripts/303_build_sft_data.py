#!/usr/bin/env python3
"""SUTRADHAR 303: build the SFT dataset (packed, loss-masked) from the downloaded public instruction sets.

Chat format (plain text; the tokenizer has no chat special tokens):
    ### User:\n{user}\n\n### Assistant:\n{assistant}<|end_of_text|>\n\n### User:\n...
Loss is computed only on assistant text and its <|end_of_text|> (id 1).

Output (data/sft_v1/): train.tokens.u16 / train.mask.u8 / val.* as [rows, 1025] arrays,
manifest.json (counts per language and source), preview.jsonl (examples per language).
Run: .venv_sutradhar/bin/python scripts/303_build_sft_data.py
"""
import ast
import glob
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
RAW = ROOT / 'data/sft_raw'
OUT = ROOT / 'data/sft_v1'
SYN = ROOT / 'data/sft_synthetic'          # hinglish.jsonl / roman_punjabi.jsonl if present
SEQ = 1025
SEED = 2026
EOS, PAD = 1, 2
USER_TAG, ASSIST_TAG = '### User:\n', '### Assistant:\n'

IA = RAW / 'ai4bharat/indic-align/indicalign-instruct'
CAPS = {  # (source, lang) -> max examples kept
    ('aya', 'hi'): None, ('aya', 'pa'): None, ('aya', 'en'): None,
    ('dolly', 'hi'): None, ('dolly', 'pa'): None, ('dolly', 'en'): 4000,
    ('sharellama', 'hi'): None, ('sharellama', 'pa'): None,
    ('oasst', 'hi'): None, ('oasst', 'pa'): None,
    ('wiki_chat', 'hi'): None, ('wiki_chat', 'pa'): None,
    ('wiki_conv', 'hi'): 30000, ('wiki_conv', 'pa'): 30000,
    ('wikihow', 'hi'): 10000, ('wikihow', 'pa'): 10000,
    ('anudesh', 'hi'): None, ('anudesh', 'pa'): None, ('anudesh', 'en'): 12000, ('anudesh', 'hinglish'): None,
    ('alpaca_pa', 'pa'): 15000,
    ('smoltalk', 'en'): 50000,
    ('dolly_hinglish', 'hinglish'): None,
    ('pan_latn', 'roman_pa'): 6000,
    ('synthetic', 'hinglish'): None, ('synthetic', 'roman_pa'): None,
    ('safety', 'hi'): 2000, ('safety', 'pa'): 2000, ('safety', 'en'): 2000,
}
REPEAT = {'hinglish': 2, 'roman_pa': 2}   # small languages seen twice per epoch
SMOL_KEEP = {'smol-magpie-ultra-short', 'everyday-conversations', 'smol-contraints', 'openhermes-50k',
             'explore-instruct-rewrite', 'smollm-rewrite-30k'}
HINDI_ROMAN = re.compile(r'\b(hai|hain|kya|nahi|nahin|mein|aur|kaise|kyun|mujhe|tum|aap|karna|kar|raha|rahi|'
                         r'gaya|thi|tha|bhi|ko|se|ki|ka|ke)\b', re.I)


def script_share(text, lo, hi):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(lo <= ord(c) <= hi for c in letters) / len(letters)


def deva(t): return script_share(t, 0x0900, 0x097F)
def guru(t): return script_share(t, 0x0A00, 0x0A7F)
def latin(t): return script_share(t, 0x0041, 0x024F)


def lang_ok(lang, text):
    if lang == 'hi':
        return deva(text) >= 0.6
    if lang == 'pa':
        return guru(text) >= 0.6
    if lang in ('en', 'hinglish', 'roman_pa'):
        return latin(text) >= 0.9
    return True


def clean(t):
    if t is None:
        return ''
    t = str(t).replace('\r\n', '\n').strip()
    return '' if t.lower() in ('none', 'nan') else t


def pairs_from_cell(cell):
    """IndicAlign cells are str(list of [user, assistant]) or a real list."""
    if cell is None:
        return None
    if isinstance(cell, str):
        try:
            cell = ast.literal_eval(cell)
        except Exception:
            return None
    try:
        turns = [(clean(u), clean(a)) for u, a in cell]
    except Exception:
        return None
    return turns or None


def valid(turns, lang):
    if not turns:
        return False
    for u, a in turns:
        if len(u) < 2 or len(a) < 2:
            return False
        if not lang_ok(lang, a) or not lang_ok(lang, u):
            return False
    return True


def read(path, columns=None):
    return pq.read_table(path, columns=columns).to_pylist()


def collect():
    ex = defaultdict(list)   # (source, lang) -> list of turns

    def add(src, lang, turns):
        add.n += 1
        if add.n % 50000 == 0:
            print('  scanned', add.n, 'kept so far', sum(len(v) for v in ex.values()), flush=True)
        if valid(turns, lang):
            ex[(src, lang)].append(turns)
    add.n = 0

    for row in read(RAW / 'CohereLabs/aya_dataset/data/train-00000-of-00001.parquet',
                    ['inputs', 'targets', 'language_code']):
        lang = {'hin': 'hi', 'pan': 'pa', 'eng': 'en'}.get(row['language_code'])
        if lang:
            add('aya', lang, [(clean(row['inputs']), clean(row['targets']))])

    col = {'hi': 'hin_Deva', 'pa': 'pan_Guru', 'en': 'eng_Latn'}
    files = {'dolly': [IA / 'dolly/Dolly.parquet'],
             'sharellama': [IA / 'indicsharellama/indic_sharellama.parquet'],
             'oasst': [IA / 'oasst/oasst.parquet'],
             'wiki_chat': sorted((IA / 'wiki_chat').glob('*.parquet')),
             'wiki_conv': sorted((IA / 'wiki_conv').glob('*.parquet')),
             'wikihow': sorted((IA / 'wikihow').glob('*.parquet'))}
    for src, paths in files.items():
        for p in paths:
            print('reading', p.name, flush=True)
            names = pq.ParquetFile(p).schema_arrow.names
            wanted = [c for c in ('hin_Deva', 'pan_Guru', 'eng_Latn', 'pan_Latn') if c in names]
            for row in read(p, wanted):
                for lang in ('hi', 'pa'):
                    add(src, lang, pairs_from_cell(row.get(col[lang])))
                if src == 'dolly':
                    add('dolly', 'en', pairs_from_cell(row.get('eng_Latn')))
                if src in ('sharellama', 'oasst', 'dolly') and row.get('pan_Latn') is not None:
                    turns = pairs_from_cell(row['pan_Latn'])
                    # transliterated data sometimes swaps user/assistant: keep only clean-looking rows
                    if turns and all(u.rstrip().endswith('?') and len(a) > len(u) for u, a in turns):
                        add('pan_latn', 'roman_pa', turns)

    for row in read(IA / 'anudesh/anudesh1.parquet', ['interactions']):
        turns = pairs_from_cell(row['interactions'])
        if not turns:
            continue
        u = turns[0][0]
        if deva(u) >= 0.6:
            add('anudesh', 'hi', turns)
        elif guru(u) >= 0.6:
            add('anudesh', 'pa', turns)
        elif latin(u) >= 0.9:
            lang = 'hinglish' if len(HINDI_ROMAN.findall(u)) >= 2 and len(HINDI_ROMAN.findall(turns[0][1])) >= 3 else 'en'
            add('anudesh', lang, turns)

    for p in sorted((RAW / 'HuggingFaceTB/smol-smoltalk/data').glob('train-*.parquet')):
        for row in read(p, ['messages', 'source']):
            if row['source'] not in SMOL_KEEP:
                continue
            msgs = [m for m in row['messages'] if m['role'] != 'system']
            if len(msgs) < 2 or len(msgs) % 2 or any(m['role'] != r for m, r in zip(msgs, ['user', 'assistant'] * 50)):
                continue
            add('smoltalk', 'en', [(clean(msgs[i]['content']), clean(msgs[i + 1]['content']))
                                   for i in range(0, len(msgs), 2)])

    for row in read(RAW / 'aaditya/databricks-dolly-15k-Hinglish-Codemix/data/train-00000-of-00001.parquet'):
        q = clean(row['codemix_instruction'])
        ctx = clean(row['codemix_input'])
        if ctx:
            q = f'{q}\n\n{ctx}'
        add('dolly_hinglish', 'hinglish', [(q, clean(row['codemix_output']))])

    for p in glob.glob(str(RAW / 'japneets/Alpaca_instruction_fine_tune_Punjabi/data/*.parquet')):
        for row in read(p):
            q = clean(row['instruction'])
            if clean(row['input']):
                q = f'{q}\n\n{clean(row["input"])}'
            add('alpaca_pa', 'pa', [(q, clean(row['output']))])

    for p in sorted((IA.parent / 'indicalign-toxic').glob('*/*.parquet')):
        names = pq.ParquetFile(p).schema_arrow.names
        for row in read(p, [c for c in ('hin_Deva', 'pan_Guru', 'eng_Latn') if c in names]):
            for lang, c in col.items():
                add('safety', lang, pairs_from_cell(row.get(c)))

    for name, lang in (('hinglish.jsonl', 'hinglish'), ('roman_punjabi.jsonl', 'roman_pa')):
        f = SYN / name
        if f.exists():
            for line in f.read_text(encoding='utf-8').splitlines():
                m = json.loads(line)['messages']
                add('synthetic', lang, [(clean(m[i]['content']), clean(m[i + 1]['content']))
                                        for i in range(0, len(m) - 1, 2)])
    return ex


def render(tok, turns):
    ids, mask = [], []
    for u, a in turns:
        prompt = tok.encode(f'{USER_TAG}{u}\n\n{ASSIST_TAG}', add_special_tokens=False).ids
        answer = tok.encode(a, add_special_tokens=False).ids + [EOS]
        sep = tok.encode('\n\n', add_special_tokens=False).ids
        if len(ids) + len(prompt) + len(answer) > SEQ:
            break
        ids += prompt + answer
        mask += [0] * len(prompt) + [1] * len(answer)
        if len(ids) + len(sep) < SEQ:
            ids += sep
            mask += [0] * len(sep)
    return (ids, mask) if any(mask) else None


def pack(items, open_bins=64):
    """First-fit over a small window of open rows (fast, little padding); padding gets mask 0."""
    rows, space = [], []
    for ids, mask in items:
        for i, free in enumerate(space):
            if free >= len(ids):
                rows[i][0].extend(ids); rows[i][1].extend(mask); space[i] -= len(ids)
                break
        else:
            rows.append((list(ids), list(mask))); space.append(SEQ - len(ids))
            if len(rows) > open_bins:
                yield rows.pop(0); space.pop(0)
    yield from rows


def write(rows, prefix):
    n = len(rows)
    t = np.full((n, SEQ), PAD, dtype=np.uint16)
    m = np.zeros((n, SEQ), dtype=np.uint8)
    for i, (ids, mask) in enumerate(rows):
        t[i, :len(ids)] = ids
        m[i, :len(mask)] = mask
    t.tofile(OUT / f'{prefix}.tokens.u16')
    m.tofile(OUT / f'{prefix}.mask.u8')
    return n, int(m.sum()), int((t != PAD).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(ROOT / 'tokenizer/sutradhar_hf/tokenizer.json'))
    tok.no_padding(); tok.no_truncation()
    rng = random.Random(SEED)
    ex = collect()
    manifest = {'format': {'user_tag': USER_TAG, 'assistant_tag': ASSIST_TAG, 'eos': EOS, 'seq': SEQ},
                'sources': {}, 'by_lang': Counter()}
    train, val, preview = [], [], []
    seen = set()
    for (src, lang), items in sorted(ex.items()):
        rng.shuffle(items)
        cap = CAPS.get((src, lang), 0)
        if cap == 0 and (src, lang) not in CAPS:
            continue
        kept = 0
        for turns in items:
            if cap is not None and kept >= cap:
                break
            key = hashlib.md5((lang + '|' + turns[0][0].lower()).encode()).hexdigest()
            if key in seen:
                continue
            r = render(tok, turns)
            if r is None:
                continue
            seen.add(key)
            kept += 1
            if rng.random() < 0.01:
                val.append(r)
            else:
                train.extend([r] * REPEAT.get(lang, 1))
            if kept <= 3:
                preview.append({'source': src, 'lang': lang, 'turns': turns[:2]})
        manifest['sources'][f'{src}/{lang}'] = {'available': len(items), 'kept': kept}
        manifest['by_lang'][lang] += kept
        print(f'{src:15s} {lang:9s} available={len(items):7d} kept={kept:7d}', flush=True)
    rng.shuffle(train)
    n_tr, sup_tr, tok_tr = write(list(pack(train)), 'train')
    n_va, sup_va, tok_va = write(list(pack(val)), 'val')
    manifest.update({'train_rows': n_tr, 'train_supervised_tokens': sup_tr, 'train_tokens': tok_tr,
                     'val_rows': n_va, 'val_supervised_tokens': sup_va, 'val_tokens': tok_va,
                     'synthetic_included': (SYN / 'hinglish.jsonl').exists()})
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    with open(OUT / 'preview.jsonl', 'w', encoding='utf-8') as f:
        for p in preview:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'sources'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
