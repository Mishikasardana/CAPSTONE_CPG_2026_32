#!/usr/bin/env python3
"""SUTRADHAR original-tokenizer Corpus-v3 *provisional* 20-step resume.

Adapted from the observed Script 95 / Script 74 LABS-PQH continuation contract.
Loads the protected step-69700 *model and AdamW moments*, uses the existing
held-out windows, validates regression, and writes only to a separate run dir.
Not a declaration of Corpus-v3 linguistic, privacy, or license approval.
"""
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
sys.path.insert(0, str(ROOT / 'scripts'))
from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
from sutradhar_labs_pqh_v1 import configure_labs_pqh

SOURCE = ROOT / 'runs/sutradhar_original_tok_v2_100step/latest.pt'
OUT = ROOT / 'runs/sutradhar_original_tok_v3_smoke_20step_v1'
CACHE_DIR = ROOT / 'packed/multilingual_v3_pilot_32m_8000'
BASE_STEP = 69700
STEPS = 20
SEQ = 256
ACCUM = 4
LR = 1e-6
SEED = 2026
VWINDOWS = 24
GATE = 0.05
BLOCK = 1024
ROWS = 32000


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(buf)
    return digest.hexdigest()


def atomic_json(path, obj):
    temporary = path.with_name(path.name + '.tmp')
    assert not temporary.exists(), f'Stale temporary report: {temporary}'
    temporary.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def select_texts(path, lang=None, capacity=1200):
    # Deliberately match Script 95, to keep validation windows comparable.
    chosen = []
    seen = 0
    sampler = random.Random(SEED)
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            obj = json.loads(line)
            if lang is not None and obj.get('lang') != lang:
                continue
            txt = obj.get('text', '')
            if not isinstance(txt, str) or len(txt.strip()) < 20:
                continue
            seen += 1
            if len(chosen) < capacity:
                chosen.append(txt)
            else:
                j = sampler.randrange(seen)
                if j < capacity:
                    chosen[j] = txt
    sampler.shuffle(chosen)
    assert chosen, f'No validation texts in {path}'
    return chosen


def make_validation(tok):
    heldout = ROOT / 'data/balanced_ablation_heldout.jsonl'
    sources = {
        'hi': select_texts(heldout, 'hi'),
        'pa': select_texts(heldout, 'pa'),
        'hinglish': select_texts(ROOT / 'data/hindenglish_pilot_v1/validation.jsonl'),
        'en': select_texts(ROOT / 'data/english_pilot_v1/validation.jsonl'),
    }
    result = {}
    for lang, texts in sources.items():
        needed = VWINDOWS * (SEQ + 1)
        ids = []
        for start in range(0, len(texts), 128):
            encoded = tok(texts[start:start + 128], add_special_tokens=False)['input_ids']
            for seq in encoded:
                ids.extend(seq)
                ids.append(1)
                if len(ids) >= needed:
                    break
            if len(ids) >= needed:
                break
        assert len(ids) >= needed, f'Insufficient validation for {lang}'
        arr = np.asarray(ids[:needed], dtype=np.int64)
        result[lang] = torch.from_numpy(arr.reshape(VWINDOWS, SEQ + 1).copy())
        print('VALIDATION_READY', lang, flush=True)
    return result


def main():
    assert SOURCE.is_file(), f'Missing protected baseline: {SOURCE}'
    assert torch.cuda.is_available(), 'CUDA is unavailable'
    assert shutil.disk_usage(ROOT).free > 30 * 2**30, 'Need >30GiB free for atomic checkpoint'
    assert SEQ == 256 and ACCUM == 4 and LR == 1e-6
    assert OUT != SOURCE.parent and OUT != CACHE_DIR

    temp_ckpt = OUT / 'latest.pt.tmp'
    latest = OUT / 'latest.pt'
    base_file = OUT / 'baseline_24_windows.json'
    progress_file = OUT / 'progress.json'
    assert not temp_ckpt.exists(), f'Inspect incomplete checkpoint: {temp_ckpt}'
    assert not (OUT / 'progress.json.tmp').exists(), 'Inspect incomplete progress report'
    assert not (OUT / 'baseline_24_windows.json.tmp').exists(), 'Inspect incomplete baseline report'
    if OUT.exists() and not latest.exists():
        assert not base_file.exists() and not progress_file.exists(), (
            'Existing unfinished run directory; inspect before retrying')
    OUT.mkdir(parents=True, exist_ok=True)

    tok_file = ROOT / 'tokenizer/sutradhar_hf/tokenizer.json'
    assert tok_file.is_file()
    tok = AutoTokenizer.from_pretrained(str(tok_file.parent), use_fast=True, local_files_only=True)
    assert len(tok) == 32000 and tok.bos_token_id == 0
    assert tok.eos_token_id == 1 and tok.pad_token_id == 2

    cache_path = CACHE_DIR / 'train_1024.bin'
    manifest_file = CACHE_DIR / 'manifest.json'
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    assert manifest['total_blocks'] == ROWS
    assert manifest['total_token_positions'] == ROWS * BLOCK
    assert manifest['sequence_length'] == BLOCK
    assert manifest.get('cache_shape') == [ROWS, BLOCK]
    assert manifest.get('cache_dtype') == '<u2'
    assert manifest['tokenizer_sha256'] == sha256(tok_file), 'Tokenizer fingerprint mismatch'
    assert manifest['eos_id'] == 1 and manifest['vocab_size'] == 32000
    assert manifest['status'] == 'CANDIDATE_PILOT_NOT_QA_APPROVED'
    assert cache_path.stat().st_size == ROWS * BLOCK * 2
    cache_hash = sha256(cache_path)
    assert cache_hash == manifest['mixed_cache_sha256'], 'Training cache SHA mismatch'
    train = np.memmap(cache_path, dtype='<u2', mode='r', shape=(ROWS, BLOCK))
    assert int(train.max()) < 32000
    print('CACHE_VERIFIED', cache_hash, 'shape', train.shape, flush=True)

    torch.manual_seed(SEED)
    random.seed(SEED)
    rng = np.random.default_rng(SEED)
    validation = make_validation(tok)

    load_path = latest if latest.is_file() else SOURCE
    print('RESUME_PATH', load_path, flush=True)
    state = torch.load(load_path, map_location='cpu', mmap=True, weights_only=False)
    step = int(state['step'])
    assert BASE_STEP <= step <= BASE_STEP + STEPS, f'Unexpected step {step}'
    assert 'optimizer' in state and 'model' in state and 'config' in state
    schedule = state.get('labs_pqh_schedule')
    assert isinstance(schedule, dict), 'Missing LABS/PQH schedule'
    assert schedule['threshold_mix'] == 1.0
    assert schedule['scale_strength'] == 0.10
    assert schedule['soft_fraction'] == 0.0
    assert 'rng_state' in state

    cfg = Config(**state['config'])
    assert cfg.vocab_size == 32000
    model = SutradharBitNet(cfg)
    model.load_state_dict(state['model'], strict=True)
    model = model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, fused=True)
    optimizer.load_state_dict(state['optimizer'])
    for group in optimizer.param_groups:
        group['lr'] = LR
    rng.bit_generator.state = state['rng_state']
    if 'torch_rng_state' in state:
        torch.set_rng_state(state['torch_rng_state'])
    if 'cuda_rng_state' in state:
        torch.cuda.set_rng_state(state['cuda_rng_state'])
    del state

    modules = configure_labs_pqh(
        model, threshold_mix=1.0, scale_strength=0.10,
        soft_fraction=0.0, temperature=0.05,
    )
    assert modules == 64, f'Expected 64 LABS/PQH modules; found {modules}'
    print('LABS_PQH_MODULES', modules, flush=True)

    @torch.no_grad()
    def evaluate():
        model.eval()
        scores = {}
        for lang, windows in validation.items():
            values = []
            for window in windows:
                x = window[:-1].unsqueeze(0).cuda()
                y = window[1:].unsqueeze(0).cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x)
                ce = F.cross_entropy(
                    logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
                values.append(float(ce.detach()))
            scores[lang] = sum(values) / len(values)
        return scores

    def batch():
        row = int(rng.integers(0, ROWS))
        start = int(rng.integers(0, BLOCK - SEQ))
        window = np.asarray(train[row, start:start + SEQ + 1], dtype=np.int64).copy()
        ids = torch.from_numpy(window).cuda()
        assert int(ids.max()) < cfg.vocab_size
        return ids[:-1][None, :], ids[1:][None, :]

    def forward_checkpointed(ids):
        hidden = model.embed(ids)
        for block in model.blocks:
            hidden = checkpoint(block, hidden, use_reentrant=False)
        return model.lm_head(model.final_norm(hidden))

    if base_file.exists():
        baseline = json.loads(base_file.read_text(encoding='utf-8'))
    else:
        assert step == BASE_STEP, 'Resume baseline missing; refusing inconsistent evaluation'
        baseline = evaluate()
        assert set(baseline) == {'hi', 'pa', 'en', 'hinglish'}
        assert all(math.isfinite(x) for x in baseline.values())
        atomic_json(base_file, baseline)
    assert all(math.isfinite(x) for x in baseline.values())
    print('BASELINE_STEP', BASE_STEP, 'CE', json.dumps(baseline), flush=True)
    print('START_STEP', step, 'TARGET_STEP', BASE_STEP + STEPS, flush=True)

    if step == BASE_STEP + STEPS:
        print('CORPUS_V3_SMOKE_ALREADY_COMPLETE', flush=True)
        return

    for absolute_step in range(step + 1, BASE_STEP + STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(ACCUM):
            x, y = batch()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = forward_checkpointed(x)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
            if not math.isfinite(float(loss.detach())):
                raise RuntimeError(f'Non-finite training loss at step {absolute_step}')
            total_loss += float(loss.detach())
            (loss / ACCUM).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if not math.isfinite(float(grad)):
            raise RuntimeError(f'Non-finite gradient at step {absolute_step}')
        optimizer.step()
        if absolute_step == step + 1 or absolute_step % 5 == 0:
            print('TRAIN_STEP', absolute_step,
                  'CE', round(total_loss / ACCUM, 6),
                  'GRAD', round(float(grad), 5), flush=True)

    scores = evaluate()
    delta = {name: scores[name] - baseline[name] for name in baseline}
    acceptable = all(math.isfinite(v) and v <= GATE for v in delta.values())
    print('EVAL_STEP', BASE_STEP + STEPS, flush=True)
    print('EVAL_CE', json.dumps(scores), flush=True)
    print('EVAL_DELTA', json.dumps(delta), flush=True)
    print('VALIDATION_GATE_ACCEPTED', acceptable, flush=True)
    progress = {
        'step': BASE_STEP + STEPS,
        'baseline_checkpoint': str(SOURCE),
        'data_cache': str(cache_path),
        'data_sha256': cache_hash,
        'data_status': manifest['status'],
        'baseline_ce': baseline,
        'current_ce': scores,
        'delta_ce': delta,
        'gate': GATE,
        'accepted': acceptable,
        'tokens_per_update': SEQ * ACCUM,
        'optimizer_restored': True,
        'seed': SEED,
        'quantization': {
            'threshold_mix': 1.0, 'scale_strength': 0.10,
            'soft_fraction': 0.0, 'temperature': 0.05,
        },
    }
    atomic_json(progress_file, progress)
    if not acceptable:
        print('AUTOMATIC_STOP_VALIDATION_REGRESSION', BASE_STEP + STEPS, flush=True)
        print('PROTECTED_SOURCE_UNCHANGED', SOURCE, flush=True)
        raise SystemExit(2)

    assert shutil.disk_usage(ROOT).free > 18 * 2**30
    next_schedule = {
        'threshold_mix': 1.0,
        'scale_strength': 0.10,
        'soft_fraction': 0.0,
        'temperature': 0.05,
        'base_step': BASE_STEP,
        'adaptation_steps': STEPS,
        'lr': LR,
    }
    torch.save({
        'step': BASE_STEP + STEPS,
        'config': cfg.__dict__,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'rng_state': rng.bit_generator.state,
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state(),
        'labs_pqh_schedule': next_schedule,
        'source_checkpoint': str(SOURCE),
        'cache_sha256': cache_hash,
        'data_status': manifest['status'],
    }, temp_ckpt)
    os.replace(temp_ckpt, latest)
    print('CHECKPOINT_SAVED', BASE_STEP + STEPS, str(latest), flush=True)
    print('SUTRADHAR_V3_SMOKE_20STEP_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
