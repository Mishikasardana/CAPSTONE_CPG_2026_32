#!/usr/bin/env python3
"""Deadline-first, inference-only matched V4/V6 comparison for SUTRADHAR.

Reuses the same 24x256-token per-language validation construction as script 123;
performs a small *new* manually-authored 12-prompt continuation probe.
No training, data rights promotion, checkpoint writes, or new model features.
A clean result is experimental evidence, not linguistic-quality certification.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
sys.path.insert(0, str(ROOT / 'scripts'))
from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
from sutradhar_labs_pqh_v1 import configure_labs_pqh

OUT = ROOT / 'runs/sutradhar_147_deadline_matched_gpu_eval_v1'
TOK = ROOT / 'tokenizer/sutradhar_hf'
SEQ, WINDOWS, SEED, MAX_NEW = 256, 24, 2026, 32
CHECKPOINTS = {
    'v4_72420': (ROOT / 'runs/sutradhar_119_v4_experimental_100step_v1/checkpoint_step_72420.pt', 72420),
    'v6_77420': (ROOT / 'runs/sutradhar_133_v6_provisional_5000step_v1/checkpoint_step_77420.pt', 77420),
}
LABS = dict(threshold_mix=1.0, scale_strength=0.10, soft_fraction=0.0, temperature=0.05)
# Different from previous scripts' 10-prompt diagnostic; still too small for a final benchmark.
PROMPTS = {
    'hi_science': 'पानी का संरक्षण आवश्यक है क्योंकि',
    'hi_health': 'स्वस्थ जीवन के लिए नियमित व्यायाम',
    'hi_travel': 'रेलवे स्टेशन पहुँचने के बाद यात्रियों ने',
    'pa_culture': 'ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਦੀ ਸੰਭਾਲ ਲਈ',
    'pa_school': 'ਅੱਜ ਸਕੂਲ ਵਿੱਚ ਬੱਚਿਆਂ ਨੇ',
    'pa_agriculture': 'ਕਿਸਾਨਾਂ ਲਈ ਪਾਣੀ ਦੀ ਬਚਤ',
    'en_science': 'The experiment showed that the results',
    'en_daily': 'After arriving at the railway station,',
    'en_explanation': 'Renewable energy can benefit communities by',
    'hinglish_campus': 'Kal college ke baad humne',
    'hinglish_travel': 'Aaj train late thi isliye',
    'roman_pa_daily': 'Kal pind vich asi sare',
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(buf)
    return digest.hexdigest()


def select_texts(path: Path, lang: str | None = None, capacity: int = 1200):
    """Matches script 123's deterministic per-file reservoir and shuffle."""
    chosen = []
    seen = 0
    sampler = random.Random(SEED)
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            if lang is not None and record.get('lang') != lang:
                continue
            text = record.get('text', '')
            if not isinstance(text, str) or len(text.strip()) < 20:
                continue
            seen += 1
            if len(chosen) < capacity:
                chosen.append(text)
            else:
                j = sampler.randrange(seen)
                if j < capacity:
                    chosen[j] = text
    sampler.shuffle(chosen)
    assert chosen, f'No usable validation texts in {path}, language={lang}'
    return chosen, seen


def make_validation(tok):
    heldout = ROOT / 'data/balanced_ablation_heldout.jsonl'
    specs = {
        'hi': (heldout, 'hi'),
        'pa': (heldout, 'pa'),
        'hinglish': (ROOT / 'data/hindenglish_pilot_v1/validation.jsonl', None),
        'en': (ROOT / 'data/english_pilot_v1/validation.jsonl', None),
    }
    result, meta = {}, {}
    for lang, (path, lang_filter) in specs.items():
        assert path.is_file(), f'Missing validation source: {path}'
        texts, seen = select_texts(path, lang_filter)
        needed = WINDOWS * (SEQ + 1)
        ids = []
        for i in range(0, len(texts), 128):
            encoded = tok(texts[i:i + 128], add_special_tokens=False)['input_ids']
            for seq in encoded:
                ids.extend(seq)
                ids.append(1)
                if len(ids) >= needed:
                    break
            if len(ids) >= needed:
                break
        assert len(ids) >= needed, f'Not enough tokens for {lang}: {len(ids)} / {needed}'
        assert min(ids[:needed]) >= 0 and max(ids[:needed]) < 32000
        result[lang] = torch.from_numpy(np.asarray(ids[:needed], dtype=np.int64).reshape(WINDOWS, SEQ + 1).copy())
        meta[lang] = {'source': str(path), 'matching_texts_seen': seen, 'selected_texts': len(texts), 'windows': WINDOWS, 'tokens_in_windows': needed}
        print('VALIDATION_READY', lang, 'TEXTS', seen, 'WINDOWS', WINDOWS, flush=True)
    return result, meta


def repeat3(ids):
    spans = [tuple(ids[i:i + 3]) for i in range(len(ids) - 2)]
    return round(1 - len(set(spans)) / len(spans), 6) if spans else None


@torch.inference_mode()
def generate(model, tok, prompt, mode, seed):
    pids = tok.encode(prompt, add_special_tokens=False)
    assert 0 < len(pids) <= 256 - MAX_NEW and max(pids) < 32000
    ids = torch.tensor([pids], device='cuda', dtype=torch.long)
    rng = torch.Generator(device='cuda')
    rng.manual_seed(seed)
    emitted, ended = [], False
    for _ in range(MAX_NEW):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(ids)[:, -1, :].float()
        if not bool(torch.isfinite(logits).all()):
            raise ValueError('Non-finite generation logits')
        if mode == 'greedy':
            token = int(logits.argmax(dim=-1).item())
        elif mode == 'topk40_rep115':
            if emitted:
                indexes = sorted(set(emitted))
                index = torch.tensor(indexes, device=logits.device, dtype=torch.long)
                selected = logits[:, index]
                logits[:, index] = torch.where(selected < 0, selected * 1.15, selected / 1.15)
            values, candidates = torch.topk(logits / 0.8, 40, dim=-1)
            draw = torch.multinomial(torch.softmax(values, dim=-1), 1, generator=rng)
            token = int(candidates.gather(1, draw).item())
        else:
            raise ValueError(mode)
        if token == 1:
            ended = True
            break
        emitted.append(token)
        ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
    return {'text': tok.decode(emitted, skip_special_tokens=True), 'generated_tokens': len(emitted),
            'ended_eos': ended, 'repeat3': repeat3(emitted), 'seed': seed}


@torch.inference_mode()
def validate(model, windows):
    values = {}
    for lang, collection in windows.items():
        losses = []
        for record in collection:
            x = record[:-1].unsqueeze(0).to('cuda')
            y = record[1:].unsqueeze(0).to('cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
            assert tuple(logits.shape) == (1, SEQ, 32000)
            loss = F.cross_entropy(logits.float().reshape(-1, 32000), y.reshape(-1))
            val = float(loss.item())
            assert math.isfinite(val), f'Non-finite loss {lang}'
            losses.append(val)
        values[lang] = {'mean_ce': round(mean(losses), 7), 'per_window_ce': [round(v, 7) for v in losses]}
        print('VALIDATION_CE', lang, values[lang]['mean_ce'], flush=True)
    return values


def load_model(path, expected_step):
    print('LOADING', path, flush=True)
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    assert int(state['step']) == expected_step
    assert int(state['config']['vocab_size']) == 32000
    assert all(state['labs_pqh_schedule'].get(k) == v for k, v in LABS.items())
    config = Config(**state['config'])
    with torch.device('meta'):
        model = SutradharBitNet(config)
    model.load_state_dict(state['model'], strict=True, assign=True)
    model = model.to('cuda').eval()
    assert configure_labs_pqh(model, **LABS) == 64
    del state
    gc.collect()
    return model


def main():
    os.umask(0o077)
    assert Path.cwd().resolve() == ROOT, 'Run from project root'
    assert torch.cuda.is_available(), 'CUDA unavailable'
    assert not OUT.exists(), f'Output already exists (refusing overwrite): {OUT}'
    assert TOK.joinpath('tokenizer.json').is_file()
    assert all(p.is_file() for p, _ in CHECKPOINTS.values()), 'Missing protected checkpoint'
    tok = AutoTokenizer.from_pretrained(str(TOK), local_files_only=True, use_fast=True)
    assert len(tok) == 32000
    assert (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (0, 1, 2)
    windows, val_meta = make_validation(tok)
    result = {
        'method': 'Inference-only V4/V6 matched validation (same window construction as script 123) and small novel prompt probe',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seed': SEED, 'seq_length': SEQ, 'windows_per_language': WINDOWS, 'max_new_tokens': MAX_NEW,
        'tokenizer_sha256': file_sha256(TOK / 'tokenizer.json'),
        'validation_manifest': val_meta, 'labeled_limits': [
            'No record-level semantic or near-duplicate contamination clearance',
            'Evaluation samples are deterministic but drawn from existing local validation files',
            'Generation prompts are an exploratory, small hand-authored set, not an independent human quality benchmark',
            'Decoding repetition penalties may lower repetitions without improving coherence',
            'Sources are not automatically cleared for new training or distribution',
        ], 'checkpoints': {},
    }
    for name, (path, step) in CHECKPOINTS.items():
        model = load_model(path, step)
        losses = validate(model, windows)
        examples = {}
        for index, (key, prompt) in enumerate(PROMPTS.items()):
            samples = {mode: generate(model, tok, prompt, mode, SEED + index)
                       for mode in ('greedy', 'topk40_rep115')}
            examples[key] = {'prompt': prompt, 'samples': samples}
            print('GENERATION', name, key, 'GREEDY', repr(samples['greedy']['text']),
                  'TOPK', repr(samples['topk40_rep115']['text']), flush=True)
        result['checkpoints'][name] = {'path': str(path), 'step': step, 'bytes': path.stat().st_size,
                                      'validation': losses, 'prompt_generations': examples}
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print('CHECKPOINT_COMPLETE', name, flush=True)
    delta = {lang: round(result['checkpoints']['v6_77420']['validation'][lang]['mean_ce']
                         - result['checkpoints']['v4_72420']['validation'][lang]['mean_ce'], 7)
             for lang in windows}
    result['v6_minus_v4_validation_ce'] = delta
    summary_lines = [
        '# SUTRADHAR 147 — Deadline matched evaluation', '',
        'Inference-only comparison; no new training or automatic training approval.', '',
        '| Language | V4 CE | V6 CE | V6 − V4 (lower is better) |',
        '|---|---:|---:|---:|',
    ]
    for lang in windows:
        a = result['checkpoints']['v4_72420']['validation'][lang]['mean_ce']
        b = result['checkpoints']['v6_77420']['validation'][lang]['mean_ce']
        summary_lines.append(f'| {lang} | {a:.6f} | {b:.6f} | {delta[lang]:+.6f} |')
    summary_lines += ['', '## Limitations', *[f'- {s}' for s in result['labeled_limits']],
                      '', 'See `report.json` for full prompts, completions, per-window losses and checkpoint metadata.']
    OUT.mkdir(parents=True, exist_ok=False)
    with (OUT / 'report.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    (OUT / 'SUMMARY.md').write_text('\n'.join(summary_lines) + '\n', encoding='utf-8')
    print('V6_MINUS_V4_CE', json.dumps(delta, sort_keys=True), flush=True)
    print('REPORT', OUT / 'report.json', flush=True)
    print('SUTRADHAR_147_DEADLINE_MATCHED_GPU_EVAL_COMPLETE', flush=True)

if __name__ == '__main__':
    main()
