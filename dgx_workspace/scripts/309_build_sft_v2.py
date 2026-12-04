#!/usr/bin/env python3
"""SUTRADHAR 309: build the round-2 SFT set (data/sft_v2) that targets the weak areas of SFT v1.

Mix (same chat format, loss masking and packing as 303):
  * synthetic Hinglish (1,200) and romanised Punjabi (800) conversations, repeated 3x per epoch;
  * English<->Hindi and English<->Punjabi translation pairs from Samanantar (one shard each), filtered for
    length, length ratio, script, numbers and HTML, and with any pair sharing an 8-word span with a FLORES
    passage (the evaluation text behind Belebele) removed;
  * replay: packed rows sampled from data/sft_v1 so the general SFT skills are not forgotten.
Run: .venv_sutradhar/bin/python scripts/309_build_sft_v2.py
"""
import hashlib
import importlib.util
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
spec = importlib.util.spec_from_file_location('b303', ROOT / 'scripts/303_build_sft_data.py')
b303 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b303)

OUT = ROOT / 'data/sft_v2'
V1 = ROOT / 'data/sft_v1'
SYN = ROOT / 'data/sft_synthetic'
SAM = ROOT / 'data/sft_raw/samanantar'
BELE = ROOT / 'data/eval_raw/facebook/belebele/data'
SEQ, SEED = b303.SEQ, 2027
PAIRS_PER_LANG = 8000
SYN_REPEAT = 3
REPLAY_TRAIN_ROWS, REPLAY_VAL_ROWS = 2600, 48
NAMES = {'en': 'English', 'hi': 'Hindi', 'pa': 'Punjabi'}
TO_EN_NATIVE = {'hi': 'इसका अंग्रेज़ी में अनुवाद करें:\n{t}', 'pa': 'ਇਸ ਦਾ ਅੰਗਰੇਜ਼ੀ ਵਿੱਚ ਅਨੁਵਾਦ ਕਰੋ:\n{t}'}
TEMPLATES = ['Translate the following text from {s} to {g}.\n\n{t}', 'Translate to {g}: {t}',
             '{t}\n\nTranslate this into {g}.']
WORD = re.compile(r'\w+', re.UNICODE)
NUM = re.compile(r'\d+')


def shingles(text, n=8):
    w = [x.lower() for x in WORD.findall(text)]
    return {' '.join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def flores_shingles():
    s = set()
    for code in ('eng_Latn', 'hin_Deva', 'pan_Guru'):
        seen = set()
        for line in open(BELE / f'{code}.jsonl', encoding='utf-8'):
            p = json.loads(line)['flores_passage']
            if p not in seen:
                seen.add(p)
                s |= shingles(p)
    return s


def good_pair(en, xx, lang, banned):
    if not en or not xx or '&' in en + xx or '<' in en + xx or 'http' in en + xx:
        return False
    ne, nx = len(en.split()), len(xx.split())
    if not (8 <= ne <= 60 and 6 <= nx <= 80) or en[-1] not in '.?!':
        return False
    if not 0.7 <= len(xx) / len(en) <= 1.6:
        return False
    if b303.latin(en) < 0.95 or not b303.lang_ok(lang, xx):
        return False
    if sorted(NUM.findall(en)) != sorted(NUM.findall(xx)):
        return False
    return not (shingles(en) & banned or shingles(xx) & banned)


def translation_items(rng, banned):
    items = []
    for lang in ('hi', 'pa'):
        t = pq.read_table(SAM / f'{lang}.train0.parquet', columns=['src', 'tgt']).to_pylist()
        rng.shuffle(t)
        kept, seen = 0, set()
        for r in t:
            en, xx = b303.clean(r['src']), b303.clean(r['tgt'])
            k = hashlib.md5(en.lower().encode()).hexdigest()
            if k in seen or not good_pair(en, xx, lang, banned):
                continue
            seen.add(k)
            if kept % 2 == 0:   # English -> Indic
                u = rng.choice(TEMPLATES).format(s='English', g=NAMES[lang], t=en); a = xx
            else:               # Indic -> English
                tmpl = rng.choice(TEMPLATES + [TO_EN_NATIVE[lang]])
                u = tmpl.format(s=NAMES[lang], g='English', t=xx); a = en
            items.append((f'translate_{lang}', [(u, a)]))
            kept += 1
            if kept >= PAIRS_PER_LANG:
                break
        print(f'translation {lang}: kept {kept} of {len(t)} candidates', flush=True)
    return items


def synthetic_items():
    items = []
    for name, lang in (('hinglish.jsonl', 'hinglish'), ('roman_punjabi.jsonl', 'roman_pa')):
        for line in (SYN / name).read_text(encoding='utf-8').splitlines():
            m = json.loads(line)['messages']
            items.append((lang, [(b303.clean(m[i]['content']), b303.clean(m[i + 1]['content']))
                                 for i in range(0, len(m) - 1, 2)]))
    return items


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b303.OUT = OUT
    tok = Tokenizer.from_file(str(ROOT / 'tokenizer/sutradhar_hf/tokenizer.json'))
    tok.no_padding(); tok.no_truncation()
    rng = random.Random(SEED)
    banned = flores_shingles()
    print(f'FLORES 8-word spans banned: {len(banned)}', flush=True)
    train, val, counts, preview = [], [], Counter(), []
    for kind, turns in synthetic_items() + translation_items(rng, banned):
        r = b303.render(tok, turns)
        if r is None:
            continue
        counts[kind] += 1
        if counts[kind] <= 2:
            preview.append({'kind': kind, 'turns': turns[:1]})
        held = rng.random() < (0.05 if kind in ('hinglish', 'roman_pa') else 0.01)
        if held:
            val.append(r)
        else:
            train.extend([r] * (SYN_REPEAT if kind in ('hinglish', 'roman_pa') else 1))
    rng.shuffle(train)
    new_train, new_val = list(b303.pack(train)), list(b303.pack(val))

    def v1_rows(prefix, n):
        t = np.memmap(V1 / f'{prefix}.tokens.u16', dtype=np.uint16, mode='r').reshape(-1, SEQ)
        m = np.memmap(V1 / f'{prefix}.mask.u8', dtype=np.uint8, mode='r').reshape(-1, SEQ)
        idx = np.random.default_rng(SEED).choice(t.shape[0], size=min(n, t.shape[0]), replace=False)
        out = []
        for i in sorted(idx):
            ids = t[i].astype(np.int64)
            end = int(np.nonzero(ids != b303.PAD)[0].max()) + 1
            out.append((ids[:end].tolist(), m[i, :end].astype(np.int64).tolist()))
        return out

    rows_train = new_train + v1_rows('train', REPLAY_TRAIN_ROWS)
    rows_val = new_val + v1_rows('val', REPLAY_VAL_ROWS)
    rng.shuffle(rows_train)
    n_tr, sup_tr, tok_tr = b303.write(rows_train, 'train')
    n_va, sup_va, tok_va = b303.write(rows_val, 'val')
    manifest = {'format': {'user_tag': b303.USER_TAG, 'assistant_tag': b303.ASSIST_TAG, 'eos': b303.EOS, 'seq': SEQ},
                'examples': dict(counts), 'synthetic_repeat': SYN_REPEAT,
                'new_train_rows': len(new_train), 'replay_train_rows': REPLAY_TRAIN_ROWS,
                'train_rows': n_tr, 'train_supervised_tokens': sup_tr, 'train_tokens': tok_tr,
                'val_rows': n_va, 'val_supervised_tokens': sup_va, 'val_tokens': tok_va,
                'translation_source': 'ai4bharat/samanantar hi and pa shard 0, FLORES 8-gram overlap removed',
                'flores_spans_banned': len(banned)}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    with open(OUT / 'preview.jsonl', 'w', encoding='utf-8') as f:
        for p in preview:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
