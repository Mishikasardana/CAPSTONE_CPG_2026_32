#!/usr/bin/env python3
"""Read-only CPU thread-count and architecture feasibility probe for SUTRADHAR step 77420.

One model load, bounded forward passes, no training or edits to source checkpoints.
This does NOT establish 8-GiB-device compatibility or optimized ternary inference.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
CHECKPOINT = ROOT / 'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt'
OUT = ROOT / 'runs/sutradhar_150_cpu_thread_sweep_v1'
SCHEDULE = dict(threshold_mix=1.0, scale_strength=0.10, soft_fraction=0.0, temperature=0.05)


def mem_kib():
    ret = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:', 'VmSize:')):
            k, v = line.split(':', 1)
            ret[k] = int(v.strip().split()[0])
    return ret


def main():
    assert Path.cwd().resolve() == ROOT, f'Run from {ROOT}'
    assert CHECKPOINT.is_file() and not OUT.exists(), 'Missing inference export or output already exists'
    os.umask(0o077)

    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(ROOT / 'scripts'))
    from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh

    # Limit runnable threads to physical process affinity; avoid BLAS oversubscription.
    available_cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    tests = [n for n in (1, 2, 4, 8, 16, 32) if n <= available_cores]
    assert tests
    torch.set_num_threads(4 if available_cores >= 4 else 1)
    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT/'tokenizer/sutradhar_hf'), use_fast=True, local_files_only=True)
    assert len(tokenizer) == 32000
    assert (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) == (0, 1, 2)
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', mmap=True, weights_only=False)
    assert checkpoint['format'] == 'SUTRADHAR_FP32_INFERENCE_ONLY_V1'
    assert int(checkpoint['step']) == 77420
    assert all(checkpoint['labs_pqh_schedule'].get(k) == v for k, v in SCHEDULE.items())

    with torch.device('meta'):
        model = SutradharBitNet(Config(**checkpoint['config']))
    model.load_state_dict(checkpoint['model'], strict=True, assign=True)
    model.eval()
    assert configure_labs_pqh(model, **SCHEDULE) == 64
    module_types = Counter(type(m).__name__ for m in model.modules())
    linears = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    print('MODEL_LOADED', 'PARAMETERS', sum(p.numel() for p in model.parameters()),
          'CPU_AFFINITY_CORES', available_cores, 'PEAK_RSS_GIB',
          round(mem_kib().get('VmHWM', 0)/1024**2, 3), flush=True)
    print('STANDARD_NN_LINEAR_MODULES', linears, 'TOP_MODULE_TYPES',
          module_types.most_common(12), flush=True)

    # Fixed identical prefix per trial. Measure one greedy-forward call, not token generation quality.
    ids = tokenizer.encode('ਪੰਜਾਬ ਵਿੱਚ ਸਿੱਖਿਆ ਅਤੇ ਵਿਦਿਆਰਥੀਆਂ ਦਾ ਭਵਿੱਖ', add_special_tokens=False)
    assert 1 <= len(ids) <= 32 and max(ids) < 32000
    tokens = torch.tensor([ids], dtype=torch.long)
    trials = []
    baseline_token = None
    with torch.inference_mode():
        for threads in tests:
            torch.set_num_threads(threads)
            start = time.perf_counter()
            output = model(tokens)[:, -1, :].float()
            elapsed = time.perf_counter() - start
            assert output.shape == (1, 32000) and torch.isfinite(output).all().item()
            next_id = int(output.argmax(dim=-1).item())
            if baseline_token is None:
                baseline_token = next_id
            item = {'threads': threads, 'elapsed_sec': round(elapsed, 4),
                    'forward_per_sec': round(1.0 / elapsed, 5),
                    'next_token_id': next_id, 'same_argmax_as_one_thread': next_id == baseline_token,
                    'resident_gib': round(mem_kib().get('VmRSS', 0)/1024**2, 3)}
            trials.append(item)
            print('CPU_THREAD_TRIAL', json.dumps(item), flush=True)
            del output
        # Repeat best thread setting to reduce risk of selecting a one-off fast first pass.
        best = min(trials, key=lambda x: x['elapsed_sec'])
        torch.set_num_threads(best['threads'])
        times = []
        for _ in range(2):
            start = time.perf_counter()
            out = model(tokens)[:, -1, :].float()
            assert torch.isfinite(out).all().item()
            times.append(time.perf_counter() - start)
            del out
    print('BEST_THREADS_INITIAL', best['threads'], 'CONFIRMATION_SECONDS',
          [round(v, 4) for v in times], flush=True)
    record = {
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'python': platform.python_version(), 'torch': torch.__version__,
        'checkpoint_step': 77420, 'source_checkpoint': str(CHECKPOINT),
        'cpu_affinity_cores': available_cores, 'standard_nn_linear_count': linears,
        'module_type_counts': dict(module_types),
        'prompt_tokens': len(ids), 'trials': trials,
        'best_initial_threads': best['threads'],
        'best_confirmation_seconds': [round(v, 4) for v in times],
        'peak_process_rss_gib': round(mem_kib().get('VmHWM', 0)/1024**2, 3),
        'cpu_8gb_verified': False,
        'packed_ternary_inference_verified': False,
        'training_approved': False,
        'limitations': [
            'A single forward pass per thread setting, with two confirmations for the winner; exploratory only',
            'Timing on DGX server CPU; not representative of an 8-GB consumer CPU device',
            'No cgroup cap or actual 8-GB hardware test',
            'Original FP32 inference, not optimized bit-packed ternary inference',
            'Identical greedy next token does not demonstrate coherent generation',
        ],
    }
    assert not OUT.exists(), 'Output appeared while running; refusing overwrite'
    OUT.mkdir(parents=True)
    (OUT/'report.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('CPU_PEAK_RSS_GIB', record['peak_process_rss_gib'], flush=True)
    print('REPORT', OUT/'report.json', flush=True)
    print('SUTRADHAR_150_CPU_THREAD_SWEEP_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
