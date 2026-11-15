#!/usr/bin/env python3
"""SUTRADHAR 130: V6 privacy-filtered Hindi, matched 100-step diagnostic pilot.

Starts from SAME protected 72,320 full-state checkpoint as Script 119 V4 arm;
uses exact Script 119 validation, seed, LR, updates and model generation prompts.
Tests the V6 privacy-filtered mixture against completed V4 pilot; no prior files modified.
The source data remains a candidate NOT cleared for long training or publication.
"""
from datetime import datetime
import argparse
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

SOURCE = ROOT / 'runs/sutradhar_132_v6_provisional_noncommercial_100step_v1/checkpoint_step_72420.pt'
OUT = ROOT / 'runs/sutradhar_133_v6_provisional_5000step_v1'
CACHE_DIR = ROOT / 'packed/sutradhar_v6_gov_privacy_filtered_4x2048_v2'
V4_CACHE_DIR = ROOT / 'packed/sutradhar_v4_experimental_4x2048_v1'
V4_RUN_DIR = ROOT / 'runs/sutradhar_119_v4_experimental_100step_v1'
V6_CANDIDATE_DIR = ROOT / 'data/corpus_v6_gov_mix_privacy_filtered_v2'
EXPECTED_V6_CACHE_HASH = 'fd6e19bbe221d6a5d2ca14381a195ae39cd2b14846e7c512a0732db8f5bc28e4'
V6_STATUS = 'V6_GOV_PRIVACY_FILTERED_NOT_TRAINING_APPROVED' 
BASE_STEP = 72420
STEPS = 5000
SEQ = 256
ACCUM = 4
LR = 1e-6
SEED = 2026
VWINDOWS = 24
GATE = 0.05
EVAL_EVERY = 250
BLOCK = 1024
ROWS = 8192  # default: 2048 blocks/language; 4 arms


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


def verify_extended_research_attestation():
    """Explicitly extended research authorization; no assertion of full rights clearance."""
    p = ROOT / 'external_sources/v6_133_extended_noncommercial_attestation_v1.json'
    if not p.is_file():
        raise RuntimeError('EXTENDED_RESEARCH_NOT_AUTHORIZED: separate attestation missing')
    a = json.loads(p.read_text(encoding='utf-8'))
    if not (a.get('mode') == 'provisional_extended_noncommercial_research'
            and a.get('institutional_use_permission_confirmed') is True
            and a.get('acknowledges_incomplete_reviews') is True
            and a.get('no_public_release') is True
            and a.get('cache_sha256') == 'fd6e19bbe221d6a5d2ca14381a195ae39cd2b14846e7c512a0732db8f5bc28e4'
            and a.get('start_step') == 72420
            and a.get('max_additional_steps') == 5000):
        raise RuntimeError('EXTENDED_RESEARCH_NOT_AUTHORIZED: attestation inconsistent')
    master = ROOT / 'external_sources/v6_training_approval_privacy_filtered_v2.json'
    if json.loads(master.read_text(encoding='utf-8')).get('training_approved') is not False:
        raise RuntimeError('Master approval document unexpectedly changed')
    print('EXTENDED_PROVISIONAL_RESEARCH_ONLY_UNRESOLVED_REVIEWS_ACKNOWLEDGED', flush=True)




def main():
    verify_extended_research_attestation()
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
    assert not (OUT / 'generation_step.tmp').exists(), 'Inspect incomplete generation report'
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
    assert manifest['status'] == V6_STATUS, 'Wrong candidate cache status'
    assert manifest.get('ready_for_training') is False
    assert manifest['corpus_comparison_arm'] == 'v6_gov_privacy_filtered_vs_v4'
    assert set(manifest['streams']) == {'hi', 'pa', 'en', 'hinglish'}
    assert manifest.get('seed') == SEED
    v4_cache = V4_CACHE_DIR / 'train_1024.bin'
    v4_manifest_file = V4_CACHE_DIR / 'manifest.json'
    assert v4_cache.is_file() and v4_manifest_file.is_file()
    v4_manifest = json.loads(v4_manifest_file.read_text(encoding='utf-8'))
    assert v4_manifest['status'] == 'V4_MATCHED_EXPERIMENT_NOT_QA_OR_RIGHTS_APPROVED'
    assert v4_manifest['tokenizer_sha256'] == sha256(tok_file)
    assert sha256(v4_cache) == v4_manifest['mixed_cache_sha256']
    assert manifest['v4_control_cache_sha256'] == v4_manifest['mixed_cache_sha256']
    assert manifest['cache_shape'] == v4_manifest['cache_shape']
    assert manifest['seed'] == v4_manifest['seed']
    for language in ('pa', 'en', 'hinglish'):
        assert (manifest['streams'][language]['stream_sha256'] ==
                v4_manifest['streams'][language]['stream_sha256']), (
                f'Unchanged {language} packing differs from V4')
    candidate_manifest = V6_CANDIDATE_DIR / 'manifest.json'
    assert candidate_manifest.is_file()
    assert sha256(candidate_manifest) == manifest['v6_hindi_manifest_sha256'], (
        'V6 corpus manifest has changed')
    assert STEPS == 5000 and EVAL_EVERY == 250 and BASE_STEP == 72420
    assert cache_path.stat().st_size == ROWS * BLOCK * 2
    cache_hash = sha256(cache_path)
    assert cache_hash == manifest['mixed_cache_sha256'], 'Training cache SHA mismatch'
    assert cache_hash == EXPECTED_V6_CACHE_HASH, 'Unexpected V6 cache hash; review before training'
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
    assert step == BASE_STEP or (step-BASE_STEP) % EVAL_EVERY == 0, (
        f'Checkpoint must be on an accepted evaluation boundary: {step}')
    if step > BASE_STEP:
        assert state.get('cache_sha256') == cache_hash, 'Own resumed checkpoint cache mismatch'
    else:
        print('INTENTIONAL_CACHE_CHANGE_FROM_PROTECTED_BASELINE',
              state.get('cache_sha256'), 'TO', cache_hash, flush=True)
    assert 'optimizer' in state and 'model' in state and 'config' in state
    schedule = state.get('labs_pqh_schedule')
    assert isinstance(schedule, dict), 'Missing LABS/PQH schedule'
    assert schedule['threshold_mix'] == 1.0
    assert schedule['scale_strength'] == 0.10
    assert schedule['soft_fraction'] == 0.0
    assert 'rng_state' in state
    assert 'torch_rng_state' in state and 'cuda_rng_state' in state
    assert schedule.get('temperature') == 0.05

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

    @torch.inference_mode()
    def generation_probe():
        model.eval()
        prompts = {
            'hi': 'भारत में शिक्षा का महत्व',
            'hi_narrative': 'कल सुबह मैं घर से निकला और',
            'pa': 'ਪੰਜਾਬ ਦੀ ਸਿੱਖਿਆ ਅਤੇ',
            'en': 'The purpose of this research is',
            'hinglish': 'Aaj university mein',
            'roman_pa': 'Ajj Punjab vich',
        }
        generated = {}
        for name, prompt in prompts.items():
            token_ids = tok.encode(prompt, add_special_tokens=False)
            assert token_ids and max(token_ids) < cfg.vocab_size
            ids = torch.tensor([token_ids], device='cuda', dtype=torch.long)
            continuation = []
            ended_with_eos = False
            for _ in range(32):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(ids)[:, -1, :].float()
                next_id = int(logits.argmax(dim=-1).item())
                if next_id == 1:
                    ended_with_eos = True
                    break
                continuation.append(next_id)
                ids = torch.cat([ids, ids.new_tensor([[next_id]])], dim=1)
            generated[name] = {
                'prompt': prompt,
                'continuation': tok.decode(continuation, skip_special_tokens=True),
                'generated_tokens': len(continuation),
                'ended_with_eos': ended_with_eos,
            }
        return generated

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
    pilot_progress = json.loads((ROOT / 'runs/sutradhar_132_v6_provisional_noncommercial_100step_v1/progress.json').read_text(encoding='utf-8'))
    assert pilot_progress['step'] == 72420 and pilot_progress['accepted'] is True
    assert pilot_progress['data_sha256'] == cache_hash
    expected_baseline = pilot_progress['current_ce']
    assert set(expected_baseline) == set(baseline)
    assert all(abs(baseline[lang] - expected_baseline[lang]) < 1e-5
               for lang in baseline), 'Continuation baseline does not match V6 step 72420 evaluation'
    print('V6_STEP_72420_BASELINE_MATCHED', True, flush=True)
    print('BASELINE_STEP', BASE_STEP, 'CE', json.dumps(baseline), flush=True)
    print('START_STEP', step, 'TARGET_STEP', BASE_STEP + STEPS, flush=True)

    if step == BASE_STEP + STEPS:
        print('SUTRADHAR_130_V6_PRIVACY_FILTERED_PILOT_ALREADY_COMPLETE', flush=True)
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
        if absolute_step == step + 1 or absolute_step % 25 == 0:
            print('TRAIN_STEP', absolute_step,
                  'CE', round(total_loss / ACCUM, 6),
                  'GRAD', round(float(grad), 5), flush=True)

        if (absolute_step - BASE_STEP) % EVAL_EVERY != 0:
            continue

        scores = evaluate()
        delta = {name: scores[name] - baseline[name] for name in baseline}
        acceptable = all(math.isfinite(v) and v <= GATE for v in delta.values())
        print('EVAL_STEP', absolute_step, flush=True)
        print('EVAL_CE', json.dumps(scores), flush=True)
        print('EVAL_DELTA', json.dumps(delta), flush=True)
        print('VALIDATION_GATE_ACCEPTED', acceptable, flush=True)
        progress = {
            'step': absolute_step,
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
            'eval_every_steps': EVAL_EVERY,
            'target_step': BASE_STEP + STEPS,
            'run_type': 'v6_gov_privacy_filtered_5000step_continuation',
            'v4_control_cache_sha256': v4_manifest['mixed_cache_sha256'],
            'quantization': {
                'threshold_mix': 1.0, 'scale_strength': 0.10,
                'soft_fraction': 0.0, 'temperature': 0.05,
            },
        }
        atomic_json(progress_file, progress)
        if not acceptable:
            print('AUTOMATIC_STOP_VALIDATION_REGRESSION', absolute_step, flush=True)
            print('LAST_ACCEPTED_CHECKPOINT',
                  latest if latest.exists() else SOURCE, flush=True)
            raise SystemExit(2)

        assert shutil.disk_usage(ROOT).free > 18 * 2**30
        next_schedule = {
            'threshold_mix': 1.0,
            'scale_strength': 0.10,
            'soft_fraction': 0.0,
            'temperature': 0.05,
            'base_step': 72320,
            'adaptation_steps': absolute_step - 72320,
            'lr': LR,
        }
        torch.save({
            'step': absolute_step,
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
        print('CHECKPOINT_SAVED', absolute_step, str(latest), flush=True)

        if (absolute_step - BASE_STEP) % 1000 == 0:
            # Immutable full-state rollback snapshots; copying is intentional.
            snapshot = OUT / f'checkpoint_step_{absolute_step}.pt'
            snapshot_tmp = OUT / f'checkpoint_step_{absolute_step}.pt.tmp'
            assert not snapshot.exists() and not snapshot_tmp.exists(), (
                f'Snapshot exists or is incomplete: {snapshot}')
            assert shutil.disk_usage(ROOT).free > 30 * 2**30, (
                'Not enough storage for immutable snapshot')
            shutil.copy2(latest, snapshot_tmp)
            os.replace(snapshot_tmp, snapshot)
            assert snapshot.stat().st_size == latest.stat().st_size
            print('MILESTONE_SNAPSHOT_SAVED', absolute_step, str(snapshot), flush=True)

            probe_file = OUT / f'generation_step_{absolute_step}.json'
            assert not probe_file.exists(), f'Generation report already exists: {probe_file}'
            generations = generation_probe()
            atomic_json(probe_file, {
                'step': absolute_step,
                'decoding': 'greedy_32_tokens',
                'not_blind_quality_evaluation': True,
                'generations': generations,
            })
            print('GENERATION_PROBE_SAVED', absolute_step, str(probe_file), flush=True)

    print('SUTRADHAR_133_V6_EXTENDED_CONTINUATION_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()  # Explicitly reject stray --arm or unsafe overrides.
    assert CACHE_DIR.is_dir(), f'Missing V6 cache directory: {CACHE_DIR}'
    assert OUT != V4_RUN_DIR, 'Never write into prior V4 pilot run'
    assert SOURCE.is_file(), 'Missing protected checkpoint'
    print('PILOT_ARM', 'v6_gov_privacy_filtered', 'SOURCE_CHECKPOINT', SOURCE, flush=True)
    print('V4_MATCHED_CONTROL', V4_RUN_DIR, flush=True)
    print('EXTENDED_PROVISIONAL_DATA_REVIEW_NOT_COMPLETE', flush=True)
    main()
