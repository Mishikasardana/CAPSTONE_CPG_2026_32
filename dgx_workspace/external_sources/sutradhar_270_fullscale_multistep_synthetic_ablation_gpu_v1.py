#!/usr/bin/env python3
"""SUTRADHAR 270: multi-step real 1.104B LABS/PQH training-path diagnostic.

Six arms: 2 seeds x (BitNet no LABS, hard LABS, LABS + soft25).
Same V6 initial weights, same procedural synthetic train/validation rows, same
minibatch order for each arm in each seed. Forty-eight SGD steps per arm.
No historical corpora or external teacher texts used; no checkpoints altered.
Do NOT interpret this synthetic pilot as independent natural-language evidence,
a causal pretraining ablation from scratch, or approval to train on source corpora.
"""
from __future__ import annotations
import datetime as dt
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
OUT = ROOT / 'runs/sutradhar_270_fullscale_multistep_synthetic_ablation_gpu_v1'
SRC = ROOT / 'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt'
MODEL_PY = ROOT / 'scripts/sutradhar_bitnet_model_v2.py'
LABS_PY = ROOT / 'scripts/sutradhar_labs_pqh_v1.py'
SEEDS = (2026, 2027)
ARM_SCHEDULES = {
    'bitnet_no_labs': dict(threshold_mix=0.0, scale_strength=0.0, soft_fraction=0.0, temperature=0.05),
    'labs_hard': dict(threshold_mix=1.0, scale_strength=0.10, soft_fraction=0.0, temperature=0.05),
    'labs_plus_pqh_soft25': dict(threshold_mix=1.0, scale_strength=0.10, soft_fraction=0.25, temperature=0.05),
}
BASE_SCHEDULE = ARM_SCHEDULES['labs_hard']
STEPS = 48
BATCH = 2
SEQ = 64
LR = 0.001
TRAIN_ROWS = 384
VAL_ROWS = 48


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def synthetic_rows(torch, seed):
    """Different row combinations; same procedural mapping train and validation."""
    combinations = [(group, offset) for group in range(64) for offset in range(8)]
    random.Random(seed + 47000).shuffle(combinations)
    used = combinations[:TRAIN_ROWS + VAL_ROWS]
    assert len(set(used)) == TRAIN_ROWS + VAL_ROWS
    def row(group, offset):
        # Reserved BOS=0; every other code is a legal non-special token id.
        tokens = [0, 16 + group, 96 + offset]
        for i in range(SEQ - 2):
            tokens.append(256 + ((group * 17 + offset * 23 + (i % 8) * 11) % 256))
        assert len(tokens) == SEQ + 1
        return tokens
    all_rows = torch.tensor([row(*p) for p in used], dtype=torch.long)
    assert all_rows.shape == (TRAIN_ROWS + VAL_ROWS, SEQ + 1)
    assert all_rows.min().item() == 0 and all_rows.max().item() < 32000
    return all_rows[:TRAIN_ROWS], all_rows[TRAIN_ROWS:]


def sampled_weight_sha(model, torch):
    h = hashlib.sha256()
    for name, p in [('embed', model.embed.weight),
                    ('first_qkv', model.blocks[0].qkv.weight),
                    ('last_down', model.blocks[-1].down.weight)]:
        vals = p.detach().reshape(-1)
        positions = [0, vals.numel() // 3, vals.numel() // 2,
                     (vals.numel() * 2) // 3, vals.numel() - 1]
        h.update(name.encode('utf-8'))
        h.update(vals[positions].float().cpu().numpy().tobytes())
    return h.hexdigest()


def load_model(torch, Config, SutradharBitNet):
    state = torch.load(SRC, map_location='cpu', mmap=True, weights_only=False)  # Trusted local checkpoint
    assert state.get('format') == 'SUTRADHAR_FP32_INFERENCE_ONLY_V1'
    assert int(state.get('step')) == 77420
    assert all(state['labs_pqh_schedule'].get(k) == v for k, v in BASE_SCHEDULE.items())
    cfg = Config(**state['config'])
    assert cfg.vocab_size == 32000 and cfg.num_layers == 16
    with torch.device('meta'):
        model = SutradharBitNet(cfg)
    model.load_state_dict(state['model'], strict=True, assign=True)
    model = model.to('cuda')
    del state
    gc.collect()
    return model


def main():
    os.umask(0o077)
    assert Path.cwd().resolve() == ROOT, 'Must run from the SUTRADHAR project root'
    for path in (SRC, MODEL_PY, LABS_PY):
        assert path.is_file(), f'Missing dependency: {path}'
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    assert torch.cuda.is_available(), 'GPU required'
    free, total = torch.cuda.mem_get_info()
    print('CUDA_FREE_GIB', round(free / (2 ** 30), 3),
          'CUDA_TOTAL_GIB', round(total / (2 ** 30), 3), flush=True)
    assert free >= 29 * (2 ** 30), 'Not enough free GPU memory; stop competing workloads'
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(ROOT / 'scripts'))
    from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh

    ckpt_before = (SRC.stat().st_size, SRC.stat().st_mtime_ns)
    if OUT.exists():
        progress_file = OUT / 'progress.json'
        assert progress_file.is_file(), 'Existing output without progress; investigate'
        progress = json.loads(progress_file.read_text(encoding='utf-8'))
        assert progress['experiment'] == 270
        assert progress['source_checkpoint_sha256'] == sha256(SRC)
        assert progress['seeds'] == list(SEEDS)
        assert progress['steps_per_arm'] == STEPS
        assert not progress.get('complete', False), 'Already completed; do not rerun'
        print('RESUME_PARTIAL', len(progress['arms']), 'ARMS_COMPLETED', flush=True)
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        progress = {
            'experiment': 270,
            'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'source_checkpoint': str(SRC),
            'source_checkpoint_sha256': sha256(SRC),
            'source_checkpoint_step': 77420,
            'source_training_provenance_cleared': False,
            'procedural_synthetic_data_only': True,
            'training_corpus_read': False,
            'train_rows': TRAIN_ROWS,
            'heldout_rows': VAL_ROWS,
            'sequence_target_length': SEQ,
            'batch': BATCH,
            'optimizer': 'SGD, weight_decay=0, momentum=0, gradient clipping norm 1',
            'lr': LR,
            'seeds': list(SEEDS),
            'steps_per_arm': STEPS,
            'arms': {},
            'checkpoint_updated': False,
            'model_weights_saved': False,
            'fullscale_multistep_training_path_verified': False,
            'fullscale_natural_language_ablation_proven': False,
            'limitations': [
                'Entirely synthetic sequences, not natural-language learning evidence.',
                'Two seeds and 48 steps per arm cannot establish statistical superiority.',
                'All arms start from the same existing pretrained V6 checkpoint, whose original data rights remain unresolved.',
                'Not independent from-scratch training; V6 prior training used the LABS schedule.',
                'SGD pilot does not test AdamW optimizer-state resumption.',
                'Hard LABS and PQH softness represent separate schedule changes; the PQH arm is not a hard-ternary deployable model.',
                'The experimental post-update weights are discarded, not exported.',
                'Synthetic train/validation rows use distinct group/offset combinations but a common deterministic grammar.',
            ],
        }
        atomic_json(OUT / 'progress.json', progress)

    start = time.perf_counter()
    for seed in SEEDS:
        train_cpu, val_cpu = synthetic_rows(torch, seed)
        data_hash = hashlib.sha256(torch.cat([train_cpu, val_cpu], dim=0).numpy().tobytes()).hexdigest()
        order_generator = torch.Generator(device='cpu')
        order_generator.manual_seed(seed + 156700)
        batch_indices = torch.randint(0, TRAIN_ROWS, (STEPS, BATCH), generator=order_generator).tolist()
        init_checksum = None
        for arm, schedule in ARM_SCHEDULES.items():
            key = f'{seed}::{arm}'
            if key in progress['arms']:
                print('ALREADY_COMPLETED', key, flush=True)
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            model = load_model(torch, Config, SutradharBitNet)
            paramcount = sum(p.numel() for p in model.parameters())
            assert paramcount == 1104381952, f'Unexpected model size: {paramcount}'
            initial = sampled_weight_sha(model, torch)
            if init_checksum is None:
                init_checksum = initial
            assert initial == init_checksum, 'Initial weights must match across arms'
            assert configure_labs_pqh(model, **schedule) == 64
            model.train()
            model.requires_grad_(True)
            optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0, weight_decay=0)
            train = train_cpu.to('cuda')
            val = val_cpu.to('cuda')
            def checkpointed_logits(x):
                hidden = model.embed(x)
                for block in model.blocks:
                    hidden = checkpoint(block, hidden, use_reentrant=False)
                return model.lm_head(model.final_norm(hidden))
            def heldout_ce():
                model.eval()
                total_nll, count, good = 0., 0, 0
                # Limit to batch=2 to cap the activation-memory requirement.
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    for batch in val.split(BATCH):
                        logits = model(batch[:, :-1]).float().reshape(-1, 32000)
                        targets = batch[:, 1:].reshape(-1)
                        total_nll += float(F.cross_entropy(logits, targets, reduction='sum').item())
                        count += targets.numel()
                        good += int((logits.argmax(dim=-1) == targets).sum().item())
                model.train()
                assert count == VAL_ROWS * SEQ
                return {'ce': total_nll / count, 'accuracy': good / count, 'target_tokens': count}

            before = heldout_ce()
            trajectory = []
            print('ARM_START', key, 'PARAMETERS', paramcount,
                  'INITIAL_VALIDATION_CE', round(before['ce'], 6), flush=True)
            for i, chosen in enumerate(batch_indices, 1):
                batch = train[chosen]
                x, y = batch[:, :-1], batch[:, 1:]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = checkpointed_logits(x)
                objective = F.cross_entropy(logits.float().reshape(-1, 32000), y.reshape(-1))
                assert math.isfinite(float(objective.item())), 'Nonfinite loss'
                objective.backward()
                raw_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                assert math.isfinite(float(raw_norm.item())), 'Nonfinite gradient'
                optimizer.step()
                if i % 12 == 0:
                    traj = {'step': i, 'training_ce': round(float(objective.item()), 6),
                            'raw_gradient_norm': round(float(raw_norm.item()), 6)}
                    trajectory.append(traj)
                    print('TRAIN', key, 'STEP', i, 'CE', traj['training_ce'], flush=True)
                del batch, x, y, logits, objective, raw_norm

            after = heldout_ce()
            result = {
                'seed': seed, 'arm': arm, 'schedule': schedule,
                'initial_weight_sample_sha256': initial,
                'synthetic_data_sha256': data_hash,
                'student_parameters': paramcount,
                'train_rows': TRAIN_ROWS, 'val_rows': VAL_ROWS,
                'train_steps': STEPS, 'initial_validation': before,
                'final_validation': after, 'train_trace': trajectory,
                'cuda_peak_gib': round(torch.cuda.max_memory_allocated() / (2 ** 30), 3),
                'seconds': round(time.perf_counter() - started, 2),
                'weights_discarded': True,
            }
            progress['arms'][key] = result
            atomic_json(OUT / 'progress.json', progress)
            print('RESULT', key, 'VALID_CE_BEFORE', round(before['ce'], 6),
                  'VALID_CE_AFTER', round(after['ce'], 6),
                  'VALID_ACCURACY', round(after['accuracy'], 6),
                  'PEAK_GIB', result['cuda_peak_gib'], flush=True)
            del model, optimizer, train, val
            gc.collect()
            torch.cuda.empty_cache()

    assert len(progress['arms']) == len(SEEDS) * len(ARM_SCHEDULES)
    assert (SRC.stat().st_size, SRC.stat().st_mtime_ns) == ckpt_before
    report = {}
    for seed in SEEDS:
        report[str(seed)] = {}
        for arm in ARM_SCHEDULES:
            entry = progress['arms'][f'{seed}::{arm}']
            report[str(seed)][arm] = entry['final_validation']['ce']
        print('PAIRED_SYNTHETIC_HELDOUT', seed,
              json.dumps(report[str(seed)], sort_keys=True), flush=True)
    progress['summary'] = report
    progress['elapsed_seconds_current_invocation'] = round(time.perf_counter() - start, 2)
    progress['complete'] = True
    progress['fullscale_multistep_training_path_verified'] = True
    progress['source_checkpoint_unchanged'] = True
    atomic_json(OUT / 'report.json', progress)
    print('REPORT', OUT / 'report.json', flush=True)
    print('SUTRADHAR_270_FULLSCALE_SYNTHETIC_MULTISTEP_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
