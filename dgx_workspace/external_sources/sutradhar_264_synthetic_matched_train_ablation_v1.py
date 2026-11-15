#!/usr/bin/env python3
"""SUTRADHAR 264: MATCHED synthetic train-time LABS/PQH feasibility ablation.

Uses only procedurally generated token IDs; NO unapproved or historical corpus.
Same seed, initial weights, synthetic train/holdout rows and batch order
in each arm. Scaled-down original SUTRADHAR model class, not full 1.104B.
This verifies controlled training behavior, NOT natural-language improvement.
No source weights or training checkpoints modified.
"""
from __future__ import annotations
import datetime as dt
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
OUT = ROOT / 'runs/sutradhar_264_synthetic_matched_train_ablation_v1'
SOURCE_MODEL = ROOT / 'scripts/sutradhar_bitnet_model_v2.py'
SOURCE_LABS = ROOT / 'scripts/sutradhar_labs_pqh_v1.py'
STEPS = 100
BATCH = 8
SEQ = 64
VOCAB = 512
SEEDS = (2026, 2027)
LR = 3e-4
ARMS = {
  'bitnet_no_labs': dict(threshold_mix=0.0, scale_strength=0.0,
                         soft_fraction=0.0, temperature=0.05),
  'labs_hard': dict(threshold_mix=1.0, scale_strength=0.10,
                    soft_fraction=0.0, temperature=0.05),
  'labs_pqh_soft25': dict(threshold_mix=1.0, scale_strength=0.10,
                          soft_fraction=0.25, temperature=0.05),
}


def sequence(rng):
    # Artificial repeated motif with held-out motifs, not real text.
    period = int(rng.integers(2, 6))
    motif = rng.choice(64, size=period, replace=False).tolist()
    motif = [int(m) + 100 for m in motif]
    return [1] + [motif[i % period] for i in range(SEQ)]


def synthetic_corpus(seed, train_n, val_n):
    import numpy as np
    rng = np.random.default_rng(seed)
    tr, va, seen = [], [], set()
    while len(tr) < train_n:
        s = sequence(rng)
        x = tuple(s)
        if x not in seen:
            seen.add(x)
            tr.append(s)
    while len(va) < val_n:
        s = sequence(rng)
        x = tuple(s)
        if x not in seen:
            seen.add(x)
            va.append(s)
    a = np.asarray(tr, dtype=np.int64)
    b = np.asarray(va, dtype=np.int64)
    assert (a.shape, b.shape) == ((train_n, SEQ + 1), (val_n, SEQ + 1))
    assert len({tuple(x) for x in a} & {tuple(x) for x in b}) == 0
    return a, b


def atomic_json(path, obj):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp, path)


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError('Run from project root')
    if OUT.exists():
        raise FileExistsError('Output directory exists; refusing overwrite')
    assert SOURCE_MODEL.is_file() and SOURCE_LABS.is_file()
    os.umask(0o077)
    import numpy as np
    import torch
    import torch.nn.functional as F
    assert torch.cuda.is_available(), 'CUDA required'
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(ROOT / 'scripts'))
    from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh

    config = Config(vocab_size=VOCAB, hidden_size=256,
                    intermediate_size=768, num_layers=4,
                    num_heads=8, num_kv_heads=2)
    OUT.mkdir(parents=True, exist_ok=False)
    report = {
      'experiment': '264_synthetic_matched_train_ablation_v1',
      'date_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
      'gpu': torch.cuda.get_device_name(0),
      'torch': torch.__version__,
      'source_model_sha256': checksum(SOURCE_MODEL),
      'source_labs_sha256': checksum(SOURCE_LABS),
      'source_data': 'NEW procedural artificial repeated-token motif generator',
      'unapproved_corpora_accessed': False,
      'source_checkpoint_read_or_modified': False,
      'full_1b_model_trained': False,
      'natural_language_training': False,
      'causal_scope': 'Matched scaled-down synthetic-task training only',
      'independent_natural_language_training_ablation': False,
      'steps_per_run': STEPS, 'batch': BATCH, 'sequence': SEQ,
      'seeds': list(SEEDS), 'optimizer': 'AdamW', 'lr': LR,
      'arms': ARMS, 'results': [],
      'limitations': [
        'Toy repeated-motif task is not natural language or code-mixed text.',
        'Scaled-down 4-layer model differs from 1.104B SUTRADHAR model.',
        'Matched train-time intervention supports only toy-task causal interpretation.',
        'Two seeds are insufficient for robust generalization claims.',
        'Soft PQH weights are not strictly ternary in forward pass.',
        'No external baseline, human quality evidence, or production speed claim.',
        'Natural-language LABS/PQH causal training ablation remains incomplete.',
      ],
    }
    atomic_json(OUT/'progress.json', report)
    overall_start = time.perf_counter()
    for seed in SEEDS:
        train_np, val_np = synthetic_corpus(seed + 100, 512, 128)
        # Same artificial train and heldout tensors across all arms.
        train = torch.from_numpy(train_np).to('cuda')
        val = torch.from_numpy(val_np).to('cuda')
        g = torch.Generator(device='cpu')
        g.manual_seed(seed + 1000)
        choices = torch.randint(0, train.shape[0], (STEPS, BATCH), generator=g).tolist()
        initial_hash = None
        for arm, schedule in ARMS.items():
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = SutradharBitNet(config).to('cuda')
            model.train()
            n_modules = configure_labs_pqh(model, **schedule)
            assert n_modules == config.num_layers * 4, (arm, n_modules)
            # The initialization is identical across arms within each seed.
            p = model.embed.weight.detach().cpu().contiguous().numpy().tobytes()
            init_digest = hashlib.sha256(p).hexdigest()
            if initial_hash is None:
                initial_hash = init_digest
            assert init_digest == initial_hash
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
            t0 = time.perf_counter()
            print('START', seed, arm, 'PARAMETERS', sum(x.numel() for x in model.parameters()),
                  'LABS_MODULES', n_modules, flush=True)
            def evaluate():
                model.eval()
                numerator = 0.0
                denominator = 0
                correct = 0
                with torch.inference_mode():
                    for sub in val.split(BATCH):
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            logits = model(sub[:, :-1])
                        scores = logits.float().reshape(-1, VOCAB)
                        targets = sub[:, 1:].reshape(-1)
                        numerator += float(F.cross_entropy(scores, targets, reduction='sum').item())
                        correct += int((scores.argmax(-1) == targets).sum().item())
                        denominator += targets.numel()
                model.train()
                return {'ce': numerator / denominator, 'token_accuracy': correct / denominator}
            before = evaluate()
            losses = []
            for step, batch_indices in enumerate(choices, 1):
                ids = train[batch_indices]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(ids[:, :-1])
                    loss = F.cross_entropy(logits.float().reshape(-1, VOCAB),
                                           ids[:, 1:].reshape(-1))
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f'NONFINITE_LOSS seed={seed} arm={arm} step={step}')
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not bool(torch.isfinite(grad).item()):
                    raise RuntimeError(f'NONFINITE_GRAD seed={seed} arm={arm} step={step}')
                opt.step()
                losses.append(float(loss.detach().item()))
                if step % 20 == 0:
                    print('TRAIN', seed, arm, 'STEP', step, 'LOSS', round(losses[-1], 5),flush=True)
            after = evaluate()
            row = {'seed': seed, 'arm': arm, 'initial_embed_sha256': init_digest,
                   'parameter_count': sum(x.numel() for x in model.parameters()),
                   'initial_holdout': before, 'final_holdout': after,
                   'holdout_ce_change': after['ce'] - before['ce'],
                   'train_first10_ce': sum(losses[:10]) / 10,
                   'train_last10_ce': sum(losses[-10:]) / 10,
                   'seconds': round(time.perf_counter() - t0, 2),
                   'training_steps_completed': STEPS}
            report['results'].append(row)
            atomic_json(OUT/'progress.json', report)
            print('RESULT', seed, arm, 'CE_BEFORE', round(before['ce'], 5),
                  'CE_AFTER', round(after['ce'], 5),
                  'ACC_AFTER', round(after['token_accuracy'], 5),flush=True)
            del model, opt, logits, loss
            gc.collect()
            torch.cuda.empty_cache()
        del train, val
    report['elapsed_seconds'] = round(time.perf_counter() - overall_start, 2)
    report['complete'] = True
    atomic_json(OUT/'report.json', report)
    print('REPORT', OUT/'report.json',flush=True)
    print('SUTRADHAR_264_SYNTHETIC_MATCHED_TRAIN_ABLATION_COMPLETE',flush=True)

if __name__ == '__main__':
    main()
