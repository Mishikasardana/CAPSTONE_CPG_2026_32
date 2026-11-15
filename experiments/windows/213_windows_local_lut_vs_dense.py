#!/usr/bin/env python3
"""Step 213: compare Windows FP32 dense streaming reference with compiled group-4 LUT
on the SAME Windows CPU. This diagnostic requires the existing packed 155b artifact;
does not train or change any checkpoint; avoids allocating an entire dense model.

DGX dense-golden vs Windows dense, and Windows dense vs experimental group-4 LUT,
are reported SEPARATELY. No automatic tolerance changes or activation injection.
"""
from __future__ import annotations
import argparse, ctypes, gc, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if not spec or not spec.loader:
        raise FileNotFoundError(path)
    x = importlib.util.module_from_spec(spec)
    sys.modules[name] = x
    spec.loader.exec_module(x)
    return x


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def compare(x, y):
    """x = candidate Windows logits, y = reference logits."""
    if x.shape != y.shape or x.dtype != np.float32 or y.dtype != np.float32:
        raise RuntimeError('Shape or dtype mismatch')
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise RuntimeError('Non-finite logits')
    diff = np.abs(x - y)
    tolerance = np.float32(3e-4) + np.float32(3e-4) * np.abs(y)
    ratio = diff / np.maximum(tolerance, np.float32(1e-30))
    return dict(status='PASS' if bool(np.all(diff <= tolerance)) else 'FAIL',
                max_abs_error=float(diff.max()), max_ratio=float(ratio.max()),
                argmax_candidate=int(x.argmax()), argmax_reference=int(y.argmax()),
                greedy_match=bool(x.argmax() == y.argmax()),
                top5_match=bool(np.array_equal(np.argsort(x)[-5:][::-1], np.argsort(y)[-5:][::-1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('D:/SUTRADHAR_1B_CPU'))
    ap.add_argument('--cases', type=int, default=1)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', type=Path, default=Path('D:/SUTRADHAR_1B_CPU/runs/step213/local_lut_parity_2cases.json'))
    a = ap.parse_args()
    if sys.platform != 'win32':
        raise RuntimeError('Step213 must execute on Windows')
    if not 1 <= a.cases <= 8 or not 1 <= a.threads <= 12:
        raise ValueError('Invalid cases or threads')
    root = a.root.resolve()
    src = root / 'external_sources'
    step208 = root / 'sutradhar_capstone_verification_208'
    checkpoint = root / 'artifacts/packed_ternary_lossless_storage_v1.pt'
    golden = root / 'artifacts/step208_dense_goldens_8x8.npz'
    for required in (checkpoint, golden, src / '186b_sutradhar_fullmodel_packed_cpu_smoke_v1.py',
                     src / '199_sutradhar_compiled_tiled_mkl_v1.py',
                     src / '203_sutradhar_windows_compiled_mkl_smoke_v1.py',
                     step208 / 'dgx/155b_sutradhar_exact_packed_ternary_storage_v1.py'):
        if not required.is_file():
            raise FileNotFoundError(required)
    if a.out.exists():
        raise FileExistsError('Refusing to overwrite: ' + str(a.out))
    with np.load(golden, allow_pickle=False) as z:
        ids, refs, meta = z['ids'].copy(), z['logits'].copy(), json.loads(str(z['meta'].item()))
    if a.cases > len(ids) or meta['checkpoint_sha256'].lower() != sha(checkpoint):
        raise RuntimeError('Golden/checkpoint mismatch')
    torch.set_num_threads(a.threads)
    if torch.cuda.is_initialized():
        raise RuntimeError('No GPU operations allowed')
    sys.path.insert(0, str(root / 'scripts'))
    from sutradhar_bitnet_model_v2 import Config, BitLinear, SutradharBitNet
    m186 = module(src / '186b_sutradhar_fullmodel_packed_cpu_smoke_v1.py', 'm186_213')
    m199 = module(src / '199_sutradhar_compiled_tiled_mkl_v1.py', 'm199_213')
    m203 = module(src / '203_sutradhar_windows_compiled_mkl_smoke_v1.py', 'm203_213')
    m155 = module(step208 / 'dgx/155b_sutradhar_exact_packed_ternary_storage_v1.py', 'm155_213')
    mode = m186.install_gqa_sdpa_compat()
    pack = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    if pack['format'] != m186.FORMAT or int(pack['checkpoint_step']) != 77420:
        raise RuntimeError('Unexpected packed model')
    if len(pack['packed_bitlinear']) != 64 or len(pack['other_model_tensors_fp32']) != 67:
        raise RuntimeError('Unexpected packed payload')
    if any(pack['schedule'].get(k) != v for k,v in m186.SCHED.items()):
        raise RuntimeError('Wrong schedule')
    cfg = Config(**pack['config'])

    class StreamingDenseBitLinear(nn.Module):
        """Bounded-memory dense reference for one weight at a time (not inference backend)."""
        def __init__(self, original, name, entry):
            super().__init__()
            self.norm = original.norm
            self.name = name
            self.entry = entry
        def forward(self, x):
            xn = self.norm(x)
            scale = xn.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
            xq = (xn / scale).round().clamp(-128,127) * scale
            # Match cached_labs_pqh_forward from the actual dense DGX reference.
            xq = xn + (xq - xn).detach()
            weight = m155.decode_layer(self.entry)
            return F.linear(xq, weight)

    def init_model(stream):
        with torch.device('meta'):
            model = SutradharBitNet(cfg)
        names = {name+'.weight' for name, layer in model.named_modules() if isinstance(layer, BitLinear)}
        if names != set(pack['packed_bitlinear']):
            raise RuntimeError('Layer-name mismatch')
        for name in sorted(names):
            parts = name.removesuffix('.weight').split('.')
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            old = getattr(parent, parts[-1])
            entry = pack['packed_bitlinear'][name]
            new = StreamingDenseBitLinear(old, name, entry) if stream else m186.PackedBitLinear(name, old, entry, runtime)
            setattr(parent, parts[-1], new)
        model.load_state_dict(pack['other_model_tensors_fp32'], strict=True, assign=True)
        model.eval().requires_grad_(False)
        if any(param.is_meta for param in model.parameters()):
            raise RuntimeError('Uninitialized meta parameter')
        return model

    print('WINDOWS_STREAMING_REFERENCE_BEGIN', a.cases, 'cases', flush=True)
    dense = init_model(True)
    local_refs = []
    with torch.inference_mode():
        for i in range(a.cases):
            start = time.perf_counter()
            output = dense(torch.from_numpy(ids[i:i+1].copy()).long())[:, -1, :].contiguous().numpy()[0].copy()
            local_refs.append(output)
            d = compare(output, refs[i])
            print('WINDOWS_DENSE_VS_DGX', json.dumps({'case':i, **d, 'seconds':round(time.perf_counter()-start,2)}), flush=True)
    del dense
    gc.collect()
    print('WINDOWS_LUT_GROUP4_BEGIN', flush=True)
    # Reuse the DLL compiled and isolated-tested in Step 212.  This backend
    # takes the same 12-argument ABI as compiled_tiled_mkl_forward but uses a
    # real group-4 ternary lookup-table kernel.  It never calls MKL for its
    # BitLinear operations and does not decode dense matrices for the candidate.
    dll = step208 / 'results/208_ternary_group4_lut.dll'
    if not dll.is_file():
        raise FileNotFoundError('Isolated LUT DLL not found: ' + str(dll) +
          '. Run the fixed Step 212 208_build_lut.ps1 first.')
    class Runtime:
        pf=ctypes.POINTER(ctypes.c_float)
        pu=ctypes.POINTER(ctypes.c_uint8)
        pi=ctypes.POINTER(ctypes.c_int32)
        def __init__(self, path, threads):
            self.lib=ctypes.CDLL(str(path.resolve()))
            self.threads=threads
    runtime = Runtime(dll, a.threads)
    runtime.mkl_run = runtime.lib.sutradhar_packed_lut
    runtime.mkl_run.argtypes = [runtime.pf,runtime.pu,runtime.pf,runtime.pi,
                               runtime.pf,runtime.pf,ctypes.c_int64,ctypes.c_int64,
                               ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ctypes.c_int]
    runtime.mkl_run.restype=ctypes.c_int
    m186.PackedBitLinear._diagnostic_tile_rows = 64
    m186.PackedBitLinear.forward = m199.compiled_tiled_mkl_forward
    compiled = init_model(False)
    report=[]
    with torch.inference_mode():
        for i in range(a.cases):
            start = time.perf_counter()
            output = compiled(torch.from_numpy(ids[i:i+1].copy()).long())[:, -1, :].contiguous().numpy()[0].copy()
            local = compare(output, local_refs[i])
            dgx = compare(output, refs[i])
            r={'case':i,'windows_lut_vs_windows_dense':local,
               'windows_dense_vs_dgx_dense':compare(local_refs[i],refs[i]),
               'windows_lut_vs_dgx_dense':dgx,'compiled_seconds':round(time.perf_counter()-start,2)}
            report.append(r)
            print('WINDOWS_LUT_VS_DENSE', json.dumps({'case':i,**local}), flush=True)
    outcome = 'PASS' if all(r['windows_lut_vs_windows_dense']['status']=='PASS' for r in report) else 'FAIL'
    dgx_outcome = 'PASS' if all(r['windows_dense_vs_dgx_dense']['status']=='PASS' for r in report) else 'FAIL'
    result = {'local_windows_lut_parity':outcome, 'cross_platform_dense_parity':dgx_outcome,
              'cases':a.cases, 'threads':a.threads, 'backend':'experimental_group4_ternary_lut_not_official_tmac',
              'reference':'Windows streaming dense reference reconstructs only one effective BitLinear weight at a time',
              'checkpoint_sha256':sha(checkpoint),'original_golden_sha256':sha(golden),
              'tolerances':{'atol':3e-4,'rtol':3e-4},'torch_version':torch.__version__,
              'gqa_mode':mode,'evidence':report,
              'limitations':'Streaming dense model is diagnostic reference only. LUT candidate directly processes packed 2-bit ternary weights using group-4 tables, not official T-MAC. Isolated arithmetic PASS does not imply full-model parity, speedup, or all-input parity. Cross-platform DGX comparison is informational.'}
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('STEP213_SUMMARY',json.dumps({'local_windows_lut_parity':outcome,
                                      'cross_platform_dense_parity':dgx_outcome,'cases':a.cases,
                                      'report':str(a.out)}),flush=True)
    if outcome != 'PASS':
        sys.exit(2)

if __name__ == '__main__':
    main()
