#!/usr/bin/env python3
"""Script 151: Benchmark architecture-preserving, inference-only LABS/PQH weight caching.

No training, no writes to source files or checkpoints, no claim of packed ternary
inference or an 8-GiB-device demonstration. It computes the *same* STE-forward
weights once, replaces only in-memory BitLinear parameters, and tests logits.

Run from /workspace/SUTRADHAR_1B_A100_PHASE1:
  .venv_sutradhar/bin/python -u external_sources/151_sutradhar_cached_labs_pqh_cpu_v1.py

This implementation is intentionally separate from your training code. Cached
weights are valid ONLY for frozen inference: don't save the modified model as
an ordinary trainable SUTRADHAR checkpoint and don't resume training from it.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import sys
import time
import types
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SOURCE = ROOT / 'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt'
OUT = ROOT / 'runs/sutradhar_151_cached_labs_pqh_cpu_v1'
SCHEDULE = dict(threshold_mix=1.0, scale_strength=0.10, soft_fraction=0.0, temperature=0.05)


def process_memory():
    d = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:', 'VmSize:')):
            k, v = line.split(':', 1)
            d[k] = int(v.strip().split()[0])
    return d


def precompute_ste_forward_weight(layer):
    """Reproduce the provided _labs_pqh_forward's exact *forward* FP32 weight.

    Called once per frozen layer. Using w + (eff - w).detach() rather than eff
    directly preserves possible FP32 cancellation/rounding in the original STE.
    Requires that inference schedule and original weights are not modified.
    """
    import torch

    tm = layer.labs_threshold_mix
    ss = layer.labs_scale_strength
    sf = layer.pqh_soft_fraction
    temp = layer.pqh_temperature
    assert (tm, ss, sf, temp) == (1.0, 0.10, 0.0, 0.05)
    w = layer.weight
    assert w.dtype == torch.float32 and w.device.type == 'cpu'
    with torch.no_grad():
        scale0 = w.abs().mean().clamp_min(1e-5)
        q0 = (w / scale0).round().clamp(-1, 1)
        positive = w.clamp_min(0)
        negative = (-w).clamp_min(0)
        gp = positive.sum(dim=1, keepdim=True) / (
            (w > 0).sum(dim=1, keepdim=True).clamp_min(1)
        )
        gn = negative.sum(dim=1, keepdim=True) / (
            (w < 0).sum(dim=1, keepdim=True).clamp_min(1)
        )
        tp = 0.5 * gp
        tn = 0.5 * gn
        q_labs = torch.where(
            w >= tp, torch.ones_like(w),
            torch.where(w <= -tn, -torch.ones_like(w), torch.zeros_like(w))
        )
        q = torch.lerp(q0, q_labs, tm)
        # sf=0 is asserted above. The model's soft-quantization branch is disabled.
        channel_scale = ((gp + gn) / 2).clamp_min(1e-5)
        ratio = (channel_scale / scale0).clamp(0.5, 1.5)
        effective_scale = scale0 * (1.0 + ss * (ratio - 1.0))
        effective_w = q * effective_scale
        w_ste = w + (effective_w - w).detach()
        assert torch.isfinite(w_ste).all().item(), 'Nonfinite cached effective weight'
        return w_ste


def cached_labs_pqh_forward(self, x):
    """Identical activation-norm/quant path, using precomputed FP32 weight."""
    import torch.nn.functional as F

    if not getattr(self, '_sutradhar_cached_inference_only', False):
        raise RuntimeError('This forward requires a frozen, precomputed LABS/PQH weight.')
    x = self.norm(x)
    xs = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
    xq = (x / xs).round().clamp(-128, 127) * xs
    xq = x + (xq - x).detach()
    return F.linear(xq, self.weight)


def install_cache_in_place(model, expected_layers=64):
    """Replace the model's IN-MEMORY weights, one layer at a time.

    Does not write or change the on-disk original FP32 checkpoint.
    No extra full-model cached copy is retained in the final model.
    This modifies the given model in memory; it is NOT suitable for training.
    """
    import torch
    from sutradhar_bitnet_model_v2 import BitLinear

    layers = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, BitLinear)]
    assert len(layers) == expected_layers, f'Expected {expected_layers} BitLinear modules, found {len(layers)}'
    replaced = 0
    parameter_elements = 0
    for name, layer in layers:
        assert not getattr(layer, '_sutradhar_cached_inference_only', False)
        assert not layer.training, f'Cannot cache training-mode layer: {name}'
        # Construct *replacement*, rather than holding a second cached full-weight
        # copy as an auxiliary buffer (which would double persistent parameter RAM).
        effective = precompute_ste_forward_weight(layer)
        assert effective.shape == layer.weight.shape
        layer.weight = torch.nn.Parameter(effective, requires_grad=False)
        layer._sutradhar_cached_inference_only = True
        layer.forward = types.MethodType(cached_labs_pqh_forward, layer)
        parameter_elements += effective.numel()
        replaced += 1
        if replaced % 8 == 0:
            print('CACHED_BITLINEAR_LAYERS', replaced, '/', len(layers),
                  'RSS_GIB', round(process_memory().get('VmRSS', 0) / 1024**2, 3), flush=True)
    return replaced, parameter_elements


def forward_logits(model, tokens):
    import torch
    with torch.inference_mode():
        x = model(tokens)[:, -1, :].float()
    assert x.shape == (1, 32000) and bool(torch.isfinite(x).all().item())
    return x.detach().clone()


def main():
    assert Path.cwd().resolve() == ROOT, f'Run from project root: {ROOT}'
    assert SOURCE.is_file(), f'Missing inference-only checkpoint: {SOURCE}'
    assert not OUT.exists(), f'Refusing overwrite: {OUT}'
    os.umask(0o077)

    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(ROOT / 'scripts'))
    from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh

    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    threads = min(16, cores)
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    print('CPU_THREADS', threads, 'PYTHON', platform.python_version(), 'TORCH', torch.__version__, flush=True)
    print('SOURCE_READ_ONLY', SOURCE, 'BYTES', SOURCE.stat().st_size, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / 'tokenizer/sutradhar_hf'),
                                               use_fast=True, local_files_only=True)
    assert len(tokenizer) == 32000
    assert (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) == (0, 1, 2)
    data = torch.load(SOURCE, map_location='cpu', mmap=True, weights_only=False)
    assert data['format'] == 'SUTRADHAR_FP32_INFERENCE_ONLY_V1' and int(data['step']) == 77420
    assert all(data['labs_pqh_schedule'].get(k) == v for k, v in SCHEDULE.items())
    with torch.device('meta'):
        model = SutradharBitNet(Config(**data['config']))
    model.load_state_dict(data['model'], strict=True, assign=True)
    model.eval()
    assert configure_labs_pqh(model, **SCHEDULE) == 64
    del data
    print('MODEL_LOADED', 'PARAMETERS', sum(p.numel() for p in model.parameters()),
          'LABS_PQH', 64, flush=True)

    prompts = {
        'hi': 'भारत में शिक्षा',
        'pa': 'ਪੰਜਾਬ ਵਿੱਚ ਸਿੱਖਿਆ',
        'en': 'The results show',
        'hinglish': 'Aaj college mein',
    }
    tokens = {}
    for lang, prompt in prompts.items():
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        assert 1 <= len(ids) <= 32 and max(ids) < 32000
        tokens[lang] = torch.tensor([ids], dtype=torch.long)

    # Baseline logits are small (4 x 32000 x FP32): retaining them costs ~0.5MB.
    before = {}
    print('WARMUP_BASELINE', flush=True)
    _ = forward_logits(model, tokens['hi'])
    for lang, ids in tokens.items():
        t0 = time.perf_counter()
        scores = forward_logits(model, ids)
        seconds = time.perf_counter() - t0
        before[lang] = (scores, seconds)
        print('BASELINE_FORWARD', lang, 'SECONDS', round(seconds, 4),
              'NEXT_TOKEN', scores.argmax(dim=-1).item(), flush=True)

    t0 = time.perf_counter()
    count, cached_elements = install_cache_in_place(model)
    cache_seconds = time.perf_counter() - t0
    print('WEIGHT_CACHE_BUILD_SECONDS', round(cache_seconds, 4),
          'IN_MEMORY_REPLACED', count, 'WEIGHT_ELEMENTS', cached_elements, flush=True)

    print('WARMUP_CACHED', flush=True)
    _ = forward_logits(model, tokens['hi'])
    checks = []
    for lang, ids in tokens.items():
        t0 = time.perf_counter()
        current = forward_logits(model, ids)
        seconds = time.perf_counter() - t0
        expected, baseline_seconds = before[lang]
        error = (expected - current).abs()
        max_abs = float(error.max().item())
        reference_scale = expected.abs().clamp_min(1e-5)
        max_relative = float((error / reference_scale).max().item())
        close = bool(torch.allclose(expected, current, atol=5e-5, rtol=1e-5))
        argmax_equal = int(expected.argmax(-1)) == int(current.argmax(-1))
        row = {'language': lang, 'baseline_seconds': round(baseline_seconds, 4),
               'cached_seconds': round(seconds, 4),
               'speedup_single_forward': round(baseline_seconds / seconds, 4),
               'max_logit_abs_error': max_abs, 'max_logit_relative_error': max_relative,
               'logits_allclose': close, 'greedy_token_equal': argmax_equal,
               'baseline_argmax': int(expected.argmax(-1)),
               'cached_argmax': int(current.argmax(-1))}
        print('CACHE_EQUIVALENCE_AND_SPEED', json.dumps(row), flush=True)
        checks.append(row)
        assert close and argmax_equal, ('Caching changed inference outputs', row)

    total_baseline = sum(x['baseline_seconds'] for x in checks)
    total_cached = sum(x['cached_seconds'] for x in checks)
    speedup = total_baseline / total_cached
    print('ALL_LANGUAGES_EQUIVALENT', True, flush=True)
    print('COMBINED_FORWARD_SPEEDUP', round(speedup, 3), flush=True)
    peak_gib = round(process_memory().get('VmHWM', 0) / 1024**2, 3)
    print('CPU_PROCESS_PEAK_RSS_GIB', peak_gib, flush=True)

    record = {
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'project': 'SUTRADHAR', 'checkpoint_step': 77420, 'model': 'SutradharBitNet',
        'cpu_threads': threads, 'source_file': str(SOURCE),
        'source_checkpoint_modified': False, 'cached_bitlinear_modules': count,
        'cached_weight_elements': cached_elements,
        'cache_creation_seconds': round(cache_seconds, 4),
        'results': checks, 'combined_forward_speedup': round(speedup, 4),
        'peak_process_rss_gib': peak_gib,
        'training_approved': False, 'cpu_8gb_device_verified': False,
        'packed_ternary_runtime': False, 'kv_cache': False,
        'exportable_as_standard_checkpoint': False,
        'limitations': [
            'The original weights were replaced ONLY in memory; never load/cache this state for training',
            'FP32 precomputed weights still use dense float matrix multiplies, NOT a ternary/INT8 CPU kernel',
            'Forward-only microbenchmark at short prefix lengths; no full decoding or perplexity test',
            'Speed on a DGX server CPU does not predict laptop CPU speed',
            'Process RSS below 8 GiB on an unconstrained machine does not verify 8-GiB RAM deployment',
            'Caching eliminates repeat weight quantization only for a frozen checkpoint and fixed LABS/PQH schedule',
            'Dataset approval and model-generated text quality are separate issues',
        ],
    }
    assert not OUT.exists(), f'Output appeared unexpectedly: {OUT}'
    OUT.mkdir(parents=True)
    (OUT / 'report.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                     encoding='utf-8')
    print('REPORT', OUT / 'report.json', flush=True)
    print('SUTRADHAR_151_CACHED_LABS_PQH_CPU_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
