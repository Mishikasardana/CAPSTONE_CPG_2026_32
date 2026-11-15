#!/usr/bin/env python3
"""SUTRADHAR 155b: LOSSLESS packed hard-LABS storage, including sparse STE corrections.

Why 155 failed: baseline STE weights are w+(q*effective_scale-w).detach(), which
can differ at the FP32 bit level from q*effective_scale.  Tiny weight differences
may be amplified by downstream activation rounding, so end-to-end logits can
change.  This variant stores two-bit codes + channel scales + sparse FP32
exceptions, sufficient to reconstruct original effective inference weights
exactly.  This is storage compression, NOT a packed computation kernel.

Does not modify the source checkpoint, train, or approve data. Writes a new
no-overwrite result directory. Requires scripts 151 and core model files on DGX.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import mmap
import os
import platform
import sys
import time
import types
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SRC = ROOT / 'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt'
OUT = ROOT / 'runs/sutradhar_155b_lossless_ternary_storage_v1'
SCHED = {'threshold_mix': 1.0, 'scale_strength': 0.10, 'soft_fraction': 0.0, 'temperature': 0.05}
PROMPTS = {'hi': 'भारत में शिक्षा', 'pa': 'ਪੰਜਾਬ ਵਿੱਚ ਸਿੱਖਿਆ', 'en': 'The results show', 'hinglish': 'Aaj college mein'}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pack_ternary(q):
    import torch
    assert q.dtype == torch.int8 and q.ndim == 2
    assert bool(((q >= -1) & (q <= 1)).all().item())
    n = q.numel()
    codes = torch.where(q.reshape(-1) < 0, 2,
                        torch.where(q.reshape(-1) > 0, 1, 0)).to(torch.uint8)
    pad = (-n) % 4
    if pad:
        codes = torch.cat([codes, torch.zeros(pad, dtype=torch.uint8)])
    blocks = codes.reshape(-1, 4)
    packed = (blocks[:, 0] | (blocks[:, 1] << 2) | (blocks[:, 2] << 4) | (blocks[:, 3] << 6)).contiguous()
    assert packed.numel() == (n + 3) // 4
    return packed


def unpack_ternary(packed, shape):
    import torch
    n = shape[0] * shape[1]
    b = packed.flatten()
    codes = torch.stack((b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3), dim=1).reshape(-1)[:n]
    assert not bool((codes == 3).any().item()), 'Invalid ternary 2-bit code 11'
    return torch.where(codes == 2, -1, codes.to(torch.int8)).reshape(shape)


def encode_layer(weight):
    """Return lossless packed representation of the *exact* LABS/PQH STE forward weight."""
    import torch
    w = weight.detach()
    assert w.ndim == 2 and w.dtype == torch.float32 and w.device.type == 'cpu'
    with torch.no_grad():
        # Follow the *actual* frozen checkpoint schedule (threshold=1, soft=0).
        scale0 = w.abs().mean().clamp_min(1e-5)
        positive = w.clamp_min(0)
        negative = (-w).clamp_min(0)
        gp = positive.sum(dim=1, keepdim=True) / (w > 0).sum(dim=1, keepdim=True).clamp_min(1)
        gn = negative.sum(dim=1, keepdim=True) / (w < 0).sum(dim=1, keepdim=True).clamp_min(1)
        tp, tn = 0.5 * gp, 0.5 * gn
        q = torch.where(w >= tp, torch.ones_like(w),
                        torch.where(w <= -tn, -torch.ones_like(w), torch.zeros_like(w)))
        channel_scale = ((gp + gn) / 2).clamp_min(1e-5)
        ratio = (channel_scale / scale0).clamp(0.5, 1.5)
        effective_scale = scale0 * (1.0 + 0.10 * (ratio - 1.0))
        exact_ste_weight = w + (q * effective_scale - w).detach()
        codes = q.to(torch.int8)
        packed = pack_ternary(codes)
        assert torch.equal(unpack_ternary(packed, tuple(w.shape)), codes)
        naive = codes.to(torch.float32) * effective_scale
        # Record exact FP32 exceptions, rather than rounded residuals.
        # Exception count is typically small but measured on the real model.
        indices_long = torch.nonzero((exact_ste_weight != naive).reshape(-1), as_tuple=False).reshape(-1)
        assert w.numel() < 2**31, 'Index encoding must be changed for this layer'
        indices = indices_long.to(torch.int32).contiguous()
        values = exact_ste_weight.reshape(-1).index_select(0, indices_long).contiguous()
        entry = {
            'packed_2bit': packed,
            'channel_scale_fp32': effective_scale.contiguous().clone(),
            'exception_flat_indices_int32': indices,
            'exception_exact_values_fp32': values,
            'shape': tuple(w.shape),
            'numel': w.numel(),
        }
        restored = decode_layer(entry)
        assert torch.equal(restored, exact_ste_weight), 'Bit-exact STE weight reconstruction failed'
        deviation = (exact_ste_weight - naive).abs()
        stats = {'exceptions': int(indices.numel()), 'elements': int(w.numel()),
                 'max_naive_abs_error': float(deviation.max().item())}
        return entry, stats


def decode_layer(entry):
    import torch
    shape = tuple(entry['shape'])
    rebuilt = unpack_ternary(entry['packed_2bit'], shape).to(torch.float32) * entry['channel_scale_fp32']
    ix = entry['exception_flat_indices_int32']
    val = entry['exception_exact_values_fp32']
    assert ix.dtype == torch.int32 and val.dtype == torch.float32
    assert ix.numel() == val.numel()
    if ix.numel():
        rebuilt.view(-1).index_copy_(0, ix.to(torch.int64), val)
    return rebuilt


def model_logits(model, ids):
    import torch
    with torch.inference_mode():
        out = model(ids)[:, -1, :].to(torch.float32).clone()
    assert out.shape == (1, 32000) and bool(torch.isfinite(out).all().item())
    return out


def import_helper(path: Path):
    from importlib import util
    spec = util.spec_from_file_location('sutradhar_151_for_155b', path)
    assert spec is not None and spec.loader is not None
    obj = util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def main():
    assert Path.cwd().resolve() == ROOT
    assert SRC.is_file() and not OUT.exists(), 'Source missing or output already exists'
    os.umask(0o077)
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(ROOT / 'scripts'))
    from sutradhar_bitnet_model_v2 import Config, SutradharBitNet, BitLinear
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    helper = import_helper(ROOT / 'external_sources/151_sutradhar_cached_labs_pqh_cpu_v1.py')
    torch.set_grad_enabled(False)
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)))
    print('LOSSLESS_PACKED_STORAGE_NO_PACKED_KERNEL', True, flush=True)
    print('SOURCE_READ_ONLY', SRC, flush=True)
    src_stat = SRC.stat()
    assert torch.serialization.get_default_mmap_options() == mmap.MAP_PRIVATE, 'Unsafe mmap option'
    saved = torch.load(SRC, map_location='cpu', mmap=True, weights_only=False)
    assert saved.get('format') == 'SUTRADHAR_FP32_INFERENCE_ONLY_V1' and saved.get('step') == 77420
    assert all(saved['labs_pqh_schedule'].get(k) == v for k, v in SCHED.items())
    with torch.device('meta'):
        model = SutradharBitNet(Config(**saved['config']))
    model.load_state_dict(saved['model'], strict=True, assign=True)
    model.eval()
    assert configure_labs_pqh(model, **SCHED) == 64
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / 'tokenizer/sutradhar_hf'), local_files_only=True, use_fast=True)
    assert (len(tokenizer), tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) == (32000, 0, 1, 2)
    tokens = {k: torch.tensor([tokenizer.encode(txt, add_special_tokens=False)], dtype=torch.long)
              for k, txt in PROMPTS.items()}
    reference = {lang: model_logits(model, ids) for lang, ids in tokens.items()}
    print('BASELINE_LOGITS_CAPTURED', len(reference), flush=True)

    compressed = {}
    count = 0
    total_elements = 0
    total_exceptions = 0
    max_naive = 0.
    source_bitlinear_keys = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, BitLinear):
            continue
        key = name + '.weight'
        source_bitlinear_keys.add(key)
        entry, stats = encode_layer(mod.weight)
        exact_reference = helper.precompute_ste_forward_weight(mod)
        exact_reconstructed = decode_layer(entry)
        assert torch.equal(exact_reference, exact_reconstructed), f'Expected exact weights: {name}'
        compressed[key] = entry
        count += 1
        total_elements += stats['elements']
        total_exceptions += stats['exceptions']
        max_naive = max(max_naive, stats['max_naive_abs_error'])
        if count % 8 == 0:
            print('PACKED_LAYERS', count, '/64', 'TERNARY_ELEMENTS', total_elements,
                  'EXACT_STE_EXCEPTIONS', total_exceptions, flush=True)
    assert count == 64 and total_elements == 973078528
    other = {k: v.contiguous().clone() for k, v in saved['model'].items() if k not in source_bitlinear_keys}
    assert len(other) + len(compressed) == len(saved['model']) == 131
    # Retest logits with weight objects reconstructed EXACTLY from the packed file data.
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, BitLinear):
                exact = decode_layer(compressed[name + '.weight'])
                mod.weight.copy_(exact)
                mod.weight.requires_grad_(False)
                mod._sutradhar_cached_inference_only = True
                mod.forward = types.MethodType(helper.cached_labs_pqh_forward, mod)
    checks = {}
    for lang, ids in tokens.items():
        after = model_logits(model, ids)
        before = reference[lang]
        exact = torch.equal(after, before)
        argmax = int(after.argmax().item()) == int(before.argmax().item())
        err = float((after - before).abs().max().item())
        print('PACKED_RECONSTRUCTION_LOGITS', lang, 'MAX_ERROR', err,
              'BIT_EXACT', exact, 'ARGMAX_EQUAL', argmax, flush=True)
        if not (exact and argmax):
            raise AssertionError(f'Bit-exact packed reconstruction failed: {lang}')
        checks[lang] = {'max_logit_abs_error': err, 'bit_exact': exact, 'greedy_argmax_equal': argmax}

    tmp = OUT.with_name(OUT.name + f'.incomplete_{os.getpid()}')
    tmp.mkdir(parents=True, exist_ok=False)
    path = tmp / 'packed_ternary_lossless_storage_v1.pt'
    package = {'format': 'SUTRADHAR_LOSSLESS_2BIT_HARD_LABS_STORAGE_V1_NOT_EXECUTABLE',
               'checkpoint_step': 77420, 'config': saved['config'], 'schedule': SCHED,
               'packing': '2-bit hard ternary, 4 codes/byte: 00=0,01=+1,10=-1; 11 invalid',
               'exception_definition': 'Sparse exact-FP32 STE effective weight values at positions differing from code*channel_scale',
               'packed_bitlinear': compressed, 'other_model_tensors_fp32': other}
    start = time.perf_counter()
    torch.save(package, path)
    print('PACKED_FILE_BYTES', path.stat().st_size, 'SAVE_SECONDS', round(time.perf_counter()-start, 3), flush=True)
    # Read back the actual file, and verify key tensors against our in-memory references.
    reopened = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    assert reopened['format'] == package['format']
    assert len(reopened['packed_bitlinear']) == 64 and len(reopened['other_model_tensors_fp32']) == len(other)
    for name, mod in model.named_modules():
        if isinstance(mod, BitLinear):
            assert torch.equal(decode_layer(reopened['packed_bitlinear'][name + '.weight']), mod.weight), name
    for key in other:
        assert torch.equal(reopened['other_model_tensors_fp32'][key], other[key]), key
    print('SERIALIZED_FILE_RELOAD_VERIFIED', True, flush=True)
    src_now = SRC.stat()
    assert (src_stat.st_size, src_stat.st_mtime_ns, src_stat.st_ino) == (src_now.st_size, src_now.st_mtime_ns, src_now.st_ino)
    report = {
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'type': 'lossless packed hard-LABS 2-bit storage with sparse exact FP32 STE exceptions; not executable kernel',
        'source_checkpoint': str(SRC), 'packed_file_size_bytes': path.stat().st_size,
        'source_inference_file_size_bytes': src_stat.st_size, 'packed_layer_count': count,
        'packed_layer_elements': total_elements, 'sparse_exception_count': total_exceptions,
        'exception_fraction': total_exceptions / total_elements, 'max_naive_weight_abs_error': max_naive,
        'logit_checks': checks, 'serialized_reload_verified': True,
        'source_checkpoint_unchanged': True, 'training_approved': False,
        'limitations': [
            'Two-bit compression applies only to hard-LABS layers, not to all model tensors.',
            'Sparse FP32 exceptions are required for bit-exact STE effective weight recovery.',
            'Existing PyTorch inference still unpacks to FP32; this does not prove T-MAC/LUT speedup.',
            'Compressed artifact is not a resumption/training checkpoint.',
            'No actual 8GB consumer hardware test, no causal architecture training ablation, no new training-data clearance.',
        ],
    }
    (tmp / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (tmp / 'CHECKSUMS_SHA256.txt').write_text(sha256(path) + '  ' + path.name + '\n', encoding='utf-8')
    assert not OUT.exists()
    tmp.rename(OUT)
    print('LOSSLESS_PACKED_STORAGE_ARTIFACT', OUT / path.name, flush=True)
    print('SOURCE_CHECKPOINT_UNCHANGED', True, flush=True)
    print('SUTRADHAR_155B_LOSSLESS_PACKED_STORAGE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
