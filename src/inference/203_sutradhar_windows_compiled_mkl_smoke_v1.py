#!/usr/bin/env python3
"""SUTRADHAR Windows CPU compiled MKL tiled smoke.

Uses original 2-bit packed artifact with bounded transient dense row tiles and
oneMKL SGEMM. Does not change weights, train, use GPU, or implement T-MAC.
Only synthetic IDs; EOS ID must be checked against deployed tokenizer.
"""
from __future__ import annotations
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import {path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def visual_studio_dev_cmd():
    pf86 = os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')
    vswhere = Path(pf86) / 'Microsoft Visual Studio' / 'Installer' / 'vswhere.exe'
    if vswhere.is_file():
        cmd = [str(vswhere), '-latest', '-products', '*', '-requires',
               'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
               '-property', 'installationPath']
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0 and p.stdout.strip():
            f = Path(p.stdout.strip()) / 'Common7' / 'Tools' / 'VsDevCmd.bat'
            if f.is_file():
                return f
    pf = Path(os.environ.get('ProgramFiles', r'C:\Program Files'))
    for edition in ('Community', 'Professional', 'Enterprise', 'BuildTools'):
        f = pf / 'Microsoft Visual Studio' / '2022' / edition / 'Common7' / 'Tools' / 'VsDevCmd.bat'
        if f.is_file():
            return f
    raise RuntimeError('Visual Studio Developer Command Prompt not found. Install VS 2022 C++ Desktop development tools.')


def mkl_windows_files():
    if sys.platform != 'win32':
        raise RuntimeError('This is the Windows-only launcher; use Step 201 on Linux')
    roots = []
    for value in (os.environ.get('MKLROOT'), os.environ.get('CONDA_PREFIX'),
                  sys.prefix, os.environ.get('ONEAPI_ROOT')):
        if value:
            roots.append(Path(value))
    candidates = []
    for base in roots:
        for sub in (Path('Library/lib'), Path('lib'), Path('lib/intel64'), Path('.')):
            folder = base / sub
            for name in ('mkl_rt.lib', 'mkl_rt.2.lib'):
                f = folder / name
                if f.is_file(): candidates.append(f.resolve())
    if not candidates:
        raise RuntimeError('mkl_rt.lib not found in Python environment or MKLROOT. Run: python -m pip install "mkl==2026.1.0" "mkl-devel==2026.1.0" in the deployment venv.')
    lib = candidates[0]
    dll_dirs = []
    for base in (lib.parent.parent, *roots):
        for sub in (Path('bin'), Path('Library/bin'), Path('redist/intel64_win/mkl'), Path('redist/intel64_win/compiler'), Path('.')):
            folder = base / sub
            if folder.is_dir(): dll_dirs.append(folder.resolve())
    # Search for MKL runtime DLL in known installation directories only.
    mkl_dll = []
    for folder in dll_dirs:
        for pat in ('mkl_rt*.dll', 'mkl_core*.dll', 'libiomp5md.dll'):
            mkl_dll.extend(folder.glob(pat))
    if not any('mkl_rt' in p.name.lower() for p in mkl_dll):
        raise RuntimeError('mkl_rt.dll not found near MKL development libraries. Install the matching mkl runtime into this Python venv.')
    # Needed for DLL dependencies when importing the native backend.
    retained = []
    for folder in dict.fromkeys(dll_dirs):
        try:
            retained.append(os.add_dll_directory(str(folder)))
        except OSError:
            pass
    return lib, retained, dll_dirs


def build_windows_mkl(src, target, import_lib, dev_cmd):
    target = target.resolve()
    src = src.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    batch = target.parent / 'compile_step203_msvc.cmd'
    # Windows x64 MSVC development environment is needed even with VS installed.
    commands = [
        '@echo off',
        'call "' + str(dev_cmd) + '" -no_logo -arch=x64 -host_arch=x64 >nul',
        'if errorlevel 1 exit /b 90',
        'cd /d "' + str(target.parent) + '"',
        'cl /nologo /O2 /EHsc /std:c++17 /LD "' + str(src) + '" /link "' + str(import_lib) + '" /OUT:"' + str(target) + '"',
        'exit /b %errorlevel%',
    ]
    batch.write_text('\r\n'.join(commands) + '\r\n', encoding='ascii')
    p = subprocess.run(['cmd.exe', '/d', '/c', str(batch)], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError('MSVC compile/link failed; code ' + str(p.returncode) + '\nSTDOUT:\n' + p.stdout[-5000:] + '\nSTDERR:\n' + p.stderr[-5000:])
    if not target.is_file():
        raise RuntimeError('MSVC reported success but DLL does not exist: ' + str(target))
    return p.stdout[-2500:]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]


def windows_memory():
    psapi = ctypes.WinDLL('psapi')
    kernel32 = ctypes.WinDLL('kernel32')
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    m = PROCESS_MEMORY_COUNTERS()
    m.cb = ctypes.sizeof(m)
    ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(m), m.cb)
    if not ok:
        return None, None
    return int(m.WorkingSetSize), int(m.PeakWorkingSetSize)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--packed', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--lib', required=True, type=Path)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--tile-rows', type=int, default=64, choices=(16, 32, 64, 128, 256))
    p.add_argument('--tokens', type=int, default=4)
    p.add_argument('--new-tokens', type=int, default=2)
    p.add_argument('--eos-id', type=int, default=1)
    a = p.parse_args()
    if sys.platform != 'win32': raise RuntimeError('Run this script on Windows')
    if not (1 <= a.threads <= 12 and 1 <= a.tokens <= 32 and 1 <= a.new_tokens <= 8):
        raise ValueError('Invalid threads/tokens')
    if a.out.exists(): raise FileExistsError(a.out)
    if not a.packed.is_file(): raise FileNotFoundError(a.packed)
    if torch.cuda.is_initialized(): raise RuntimeError('CUDA must not be initialized')
    torch.set_num_threads(a.threads)
    os.environ['OMP_NUM_THREADS'] = str(a.threads)
    root = Path.cwd()
    src = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / 'scripts'))
    from sutradhar_bitnet_model_v2 import BitLinear, Config, SutradharBitNet
    m186 = import_file(src / '186b_sutradhar_fullmodel_packed_cpu_smoke_v1.py', 'sutradhar186step203')
    m199 = import_file(src / '199_sutradhar_compiled_tiled_mkl_v1.py', 'sutradhar199step203')
    start = time.perf_counter()
    import_lib, dll_handles, dll_dirs = mkl_windows_files()
    devcmd = visual_studio_dev_cmd()
    compiler_output = build_windows_mkl(src / 'packed_mkl_tiled_cpu.cpp', a.lib, import_lib, devcmd)
    # Retain DLL directories until process exits.
    if not dll_handles: raise RuntimeError('Could not add any MKL DLL search directories')
    class Runtime:
        pf = ctypes.POINTER(ctypes.c_float)
        pu = ctypes.POINTER(ctypes.c_uint8)
        pi = ctypes.POINTER(ctypes.c_int32)
        def __init__(self, path, threads):
            self.lib = ctypes.CDLL(str(path.resolve()))
            self.threads = threads
    runtime = Runtime(a.lib, a.threads)
    m199.bind_mkl(runtime)
    pack = torch.load(a.packed, map_location='cpu', mmap=True, weights_only=False)
    if pack.get('format') != m186.FORMAT or int(pack.get('checkpoint_step', -1)) != 77420:
        raise RuntimeError('Unexpected packed format or checkpoint')
    if any(pack['schedule'].get(k) != v for k, v in m186.SCHED.items()):
        raise RuntimeError('Schedule mismatch')
    if len(pack['packed_bitlinear']) != 64 or len(pack['other_model_tensors_fp32']) != 67:
        raise RuntimeError('Unexpected tensor counts')
    if not (0 <= a.eos_id < int(pack['config']['vocab_size'])):
        raise ValueError('Invalid EOS ID')
    m186.PackedBitLinear._diagnostic_tile_rows = a.tile_rows
    m186.PackedBitLinear.forward = m199.compiled_tiled_mkl_forward
    with torch.device('meta'):
        model = SutradharBitNet(Config(**pack['config']))
    expected = {name + '.weight' for name, mod in model.named_modules() if isinstance(mod, BitLinear)}
    if set(pack['packed_bitlinear']) != expected:
        raise RuntimeError('Packed weight mapping mismatch')
    for name in sorted(expected):
        parts = name.removesuffix('.weight').split('.')
        parent = model
        for part in parts[:-1]: parent = getattr(parent, part)
        old = getattr(parent, parts[-1])
        setattr(parent, parts[-1], m186.PackedBitLinear(name, old, pack['packed_bitlinear'][name], runtime))
    if set(model.state_dict()) != set(pack['other_model_tensors_fp32']):
        raise RuntimeError('Non-packed tensor mapping mismatch')
    model.load_state_dict(pack['other_model_tensors_fp32'], strict=True, assign=True)
    model.eval().requires_grad_(False)
    sdpa_mode = m186.install_gqa_sdpa_compat()
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError('Unmaterialized parameter')
    load_seconds = time.perf_counter() - start
    rss_after_load, _ = windows_memory()
    rng = torch.Generator(device='cpu').manual_seed(1862026)
    ids = torch.randint(3, int(pack['config']['vocab_size']), (1, a.tokens), generator=rng, dtype=torch.long)
    generated = []
    seconds = []
    stopped_at_eos = False
    with torch.inference_mode():
        for _ in range(a.new_tokens):
            t = time.perf_counter()
            logits = model(ids)
            seconds.append(time.perf_counter() - t)
            if logits.shape != (1, ids.shape[1], int(pack['config']['vocab_size'])) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError('Invalid logits')
            token = int(logits[0, -1].argmax())
            generated.append(token)
            if token == a.eos_id:
                stopped_at_eos = True
                break
            ids = torch.cat((ids, torch.tensor([[token]], dtype=torch.long)), dim=1)
    _, peak = windows_memory()
    report = {
        'status': 'PASS', 'backend': 'windows_compiled_mkl_transient_dense_row_tiles_not_direct_packed',
        'cpu_only': True, 'tmac': False, 'packed_layers': 64, 'checkpoint_step': 77420,
        'tile_rows': a.tile_rows, 'threads': a.threads,
        'requested_new_tokens': a.new_tokens, 'actual_generated_tokens': len(generated),
        'generated_token_ids': generated, 'eos_id_configured': a.eos_id,
        'eos_tokenizer_mapping_independently_verified': False, 'stopped_at_eos': stopped_at_eos,
        'forward_seconds': seconds, 'load_seconds': load_seconds,
        'rss_after_load_bytes_windows': rss_after_load, 'peak_working_set_bytes_windows': peak,
        'packed_artifact_bytes': a.packed.stat().st_size,
        'mkl_import_lib': str(import_lib), 'mkl_dll_directories': [str(x) for x in dll_dirs],
        'vc_dev_cmd': str(devcmd), 'torch': torch.__version__, 'platform': platform.platform(),
        'note': 'Windows standalone smoke. Temporary dense row tiles, no KV cache, synthetic IDs; no native-direct-packed/T-MAC/quality claims. Windows reference equivalence not yet tested.',
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    show = ('status', 'backend', 'packed_layers', 'cpu_only', 'generated_token_ids',
            'stopped_at_eos', 'load_seconds', 'forward_seconds',
            'rss_after_load_bytes_windows', 'peak_working_set_bytes_windows', 'tmac')
    print('SUMMARY', json.dumps({k:report[k] for k in show}), 'REPORT', str(a.out), flush=True)


if __name__ == '__main__':
    main()
