#!/usr/bin/env python3
"""Step 199: compiled MKL tiled-row packed-storage experiment vs dense.

Loads existing trusted 155b artifact (never the original checkpoint), computes
reference first, disposes it, then computes packed. CPU only; read-only artifact.
No training, no publication of proprietary logits or checkpoint. Not T-MAC.
NOT direct-packed arithmetic: compiled C++ reconstructs bounded dense row tiles transiently.
Does not force reference activations. Original native backend is not modified.
"""
from __future__ import annotations
import argparse, gc, importlib.util, json, os, sys, time, types
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F

def compiled_tiled_mkl_forward(self, x):
    """Independent activation quantization; compiled bounded-tile MKL backend."""
    if x.device.type != 'cpu' or x.dtype != torch.float32 or x.shape[-1] != self.width:
        raise RuntimeError(f'{self.name}: invalid CPU float32 input')
    xn=self.norm(x)
    scale=xn.detach().abs().amax(dim=-1,keepdim=True).clamp_min(1e-5)/127.0
    xq=((xn/scale).round().clamp(-128,127)*scale).reshape(-1,self.width).contiguous()
    if not bool(torch.isfinite(xq).all()): raise RuntimeError('Nonfinite quantized activation')
    arr=xq.numpy()
    out=np.empty((arr.shape[0],self.rows),dtype=np.float32)
    rt=self.runtime
    rc=rt.mkl_run(arr.ctypes.data_as(rt.pf),self.packed.ctypes.data_as(rt.pu),
         self.scales.ctypes.data_as(rt.pf),self.indices.ctypes.data_as(rt.pi),
         self.values.ctypes.data_as(rt.pf),out.ctypes.data_as(rt.pf),
         arr.shape[0],self.rows,self.width,len(self.indices),self._diagnostic_tile_rows,rt.threads)
    if rc:raise RuntimeError(f'{self.name}: tiled MKL kernel return code {rc}')
    return torch.from_numpy(out).reshape(*x.shape[:-1],self.rows)


def find_mkl_runtime():
    """Locate actual MKL runtime library without assuming user-specific paths."""
    import ctypes.util
    candidates=[]
    env=os.environ.get('MKLROOT')
    if env:
        base=Path(env)
        candidates += list(base.glob('lib/intel64/libmkl_rt.so*'))
        candidates += list(base.glob('lib/libmkl_rt.so*'))
    for base in (Path(torch.__file__).resolve().parent, Path('/usr/local/lib'),
                 Path('/usr/lib'), Path('/opt/intel/oneapi/mkl/latest')):
        for pattern in ('**/libmkl_rt.so','**/libmkl_rt.so.2'):
            # Glob the likely locations only; do not recurse whole filesystem.
            if base.name == 'lib' and base == Path('/usr/lib'):continue
            candidates += list(base.glob(pattern))
    if ctypes.util.find_library('mkl_rt'):
        candidates.append(ctypes.util.find_library('mkl_rt'))
    for c in candidates:
        try:
            lib=ctypes.CDLL(str(c),mode=ctypes.RTLD_GLOBAL)
            if getattr(lib,'cblas_sgemm',None):
                # ctypes may load by SONAME (e.g. libmkl_rt.so.2) even when
                # the unversioned libmkl_rt.so linker symlink is absent.
                # Resolve the *loaded* file via Linux procfs and link directly.
                candidate=Path(str(c))
                if candidate.is_file(): return str(candidate.resolve())
                maps=Path('/proc/self/maps')
                if maps.is_file():
                    for line in maps.read_text().splitlines():
                        fields=line.split()
                        if fields and 'libmkl_rt.so' in fields[-1]:
                            mapped=Path(fields[-1])
                            if mapped.is_file():return str(mapped.resolve())
                raise RuntimeError(
                    'Loaded MKL runtime by soname but could not resolve its real path. '
                    'Inspect /proc/self/maps or ldconfig -p; linker cannot use -lmkl_rt '
                    'without the unversioned development symlink.')
        except (OSError,AttributeError):pass
    # Some PyTorch installations expose MKL as libmkl_intel_lp64 + core + gnu_thread
    raise RuntimeError('libmkl_rt with cblas_sgemm not found. Supply MKLROOT or inspect torch MKL libraries; do not fall back to a different BLAS silently.')


def compile_tiled_mkl(src,target,compiler,mkl_path):
    import subprocess
    target.parent.mkdir(parents=True,exist_ok=True)
    cmds=[]
    # A full absolute path is valid as a linker input, while name-based paths use -lmkl_rt.
    linker=[str(mkl_path)] if Path(mkl_path).is_file() else ['-lmkl_rt']
    for flags in (['-fopenmp'], []):
        cmd=[compiler,'-O3','-std=c++17','-fPIC','-shared',*flags,str(src),
             *linker,'-Wl,-rpath,'+str(Path(mkl_path).resolve().parent) if Path(mkl_path).is_file() else '',
             '-o',str(target)]
        cmd=[v for v in cmd if v]
        p=subprocess.run(cmd,capture_output=True,text=True)
        cmds.append({'cmd':cmd,'exit':p.returncode,'stderr':p.stderr[-2500:]})
        if p.returncode==0:return bool(flags)
    raise RuntimeError('MKL C++ compilation failed: '+json.dumps(cmds))


def bind_mkl(runtime):
    import ctypes
    runtime.mkl_run=runtime.lib.sutradhar_packed_tiled_mkl
    runtime.mkl_run.argtypes=[runtime.pf,runtime.pu,runtime.pf,runtime.pi,runtime.pf,
        runtime.pf,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ctypes.c_int]
    runtime.mkl_run.restype=ctypes.c_int

def module_from_file(path, name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    if spec is None or spec.loader is None: raise RuntimeError(f'Cannot import {path}')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--packed',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--tokens',type=int,default=4)
    p.add_argument('--cases',type=int,default=2)
    p.add_argument('--atol',type=float,default=3e-4)
    p.add_argument('--rtol',type=float,default=3e-4)
    p.add_argument('--compiler',default='g++')
    p.add_argument('--tile-rows', type=int, default=64, choices=(16,32,64,128,256))
    p.add_argument('--lib',type=Path,default=Path('runs/sutradhar_187_packed_cpu/libsutradhar_packed.so'))
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    if not a.packed.is_file(): raise FileNotFoundError(a.packed)
    if not (1<=a.threads<=64 and 1<=a.tokens<=32 and 1<=a.cases<=8 and a.atol>=0 and a.rtol>=0):raise ValueError('Invalid input parameters')
    if torch.cuda.is_initialized(): raise RuntimeError('CUDA should not be initialized')
    # Original packed kernel still compiles, but tiled diagnostic bypasses its matmul.
    torch.set_num_threads(a.threads)
    os.environ['OMP_NUM_THREADS']=str(a.threads)
    root=Path.cwd()
    sys.path.insert(0,str(root/'scripts'))
    from sutradhar_bitnet_model_v2 import BitLinear,Config,SutradharBitNet
    scripts=Path(__file__).resolve().parent
    m186=module_from_file(scripts/'186b_sutradhar_fullmodel_packed_cpu_smoke_v1.py','sutradhar_186b_for_187')
    m155=module_from_file(root/'external_sources/155b_sutradhar_exact_packed_ternary_storage_v1.py','sutradhar_155b_for_187')
    m151=module_from_file(root/'external_sources/151_sutradhar_cached_labs_pqh_cpu_v1.py','sutradhar_151_for_187')
    mode=m186.install_gqa_sdpa_compat()
    pack=torch.load(a.packed,map_location='cpu',mmap=True,weights_only=False)
    if pack.get('format')!=m186.FORMAT or int(pack.get('checkpoint_step',-1))!=77420:
        raise RuntimeError('Unexpected artifact format or step')
    if any(pack['schedule'].get(k)!=v for k,v in m186.SCHED.items()):raise RuntimeError('Schedule mismatch')
    if len(pack['packed_bitlinear'])!=64 or len(pack['other_model_tensors_fp32'])!=67:raise RuntimeError('Unexpected packing payload count')
    # Same synthetic IDs for both modes, no tokenizer/decode claims.
    gen=torch.Generator(device='cpu').manual_seed(1872026)
    ids=[torch.randint(3,int(pack['config']['vocab_size']),(1,a.tokens),generator=gen,dtype=torch.long) for _ in range(a.cases)]
    print('DENSE_REFERENCE_BEGIN',flush=True)
    t=time.perf_counter()
    with torch.device('meta'):
        dense=SutradharBitNet(Config(**pack['config']))
    state=dict(pack['other_model_tensors_fp32'])
    for i,(name,entry) in enumerate(sorted(pack['packed_bitlinear'].items()),1):
        state[name]=m155.decode_layer(entry)
        if i%16==0:print('DENSE_REFERENCE_DECODED',i,flush=True)
    dense.load_state_dict(state,strict=True,assign=True)
    dense.eval().requires_grad_(False)
    for name,layer in dense.named_modules():
        if isinstance(layer,BitLinear):
            layer._sutradhar_cached_inference_only=True
            layer.forward=types.MethodType(m151.cached_labs_pqh_forward,layer)
    del state
    with torch.inference_mode():
        references=[dense(z)[:,-1,:].clone() for z in ids]
    dense_time=time.perf_counter()-t
    del dense
    gc.collect()
    print('DENSE_REFERENCE_END',round(dense_time,3),'PACKED_BEGIN',flush=True)
    mkl_path=find_mkl_runtime()
    omp=compile_tiled_mkl(scripts/'packed_mkl_tiled_cpu.cpp',a.lib,a.compiler,mkl_path)
    # The experimental library exposes only the tiled MKL symbol; bind using a small adapter.
    import ctypes
    class MKLRuntime:
        pf=ctypes.POINTER(ctypes.c_float)
        pu=ctypes.POINTER(ctypes.c_uint8)
        pi=ctypes.POINTER(ctypes.c_int32)
        def __init__(self,path,threads):
            self.lib=ctypes.CDLL(str(path.resolve()))
            self.threads=threads
    runtime=MKLRuntime(a.lib,a.threads)
    bind_mkl(runtime)
    # Monkeypatch experimental diagnostic only after dense reference has finished.
    # This is NOT the deployable direct-packed kernel.
    m186.PackedBitLinear._diagnostic_tile_rows = a.tile_rows
    m186.PackedBitLinear.forward = compiled_tiled_mkl_forward
    with torch.device('meta'):
        packed=SutradharBitNet(Config(**pack['config']))
    expected={n+'.weight' for n,m in packed.named_modules() if isinstance(m,BitLinear)}
    if set(pack['packed_bitlinear'])!=expected:raise RuntimeError('Unexpected packed layer names')
    for name in sorted(expected):
        parts=name.removesuffix('.weight').split('.')
        parent=packed
        for key in parts[:-1]:parent=getattr(parent,key)
        old=getattr(parent,parts[-1])
        setattr(parent,parts[-1],m186.PackedBitLinear(name,old,pack['packed_bitlinear'][name],runtime))
    if set(packed.state_dict())!=set(pack['other_model_tensors_fp32']):raise RuntimeError('Unexpected non-BitLinear tensor names')
    packed.load_state_dict(pack['other_model_tensors_fp32'],strict=True,assign=True)
    packed.eval().requires_grad_(False)
    t=time.perf_counter()
    with torch.inference_mode():
        outputs=[packed(z)[:,-1,:].clone() for z in ids]
    packed_time=time.perf_counter()-t
    report=[]
    for i,(ref,out) in enumerate(zip(references,outputs)):
        if not (bool(torch.isfinite(ref).all()) and bool(torch.isfinite(out).all())):raise RuntimeError('Non-finite logits')
        err=(out-ref).abs()
        bound=a.atol+a.rtol*ref.abs()
        ratio=err/bound.clamp_min(1e-30)
        ok=bool((err<=bound).all())
        report.append({'case':i,'status':'PASS' if ok else 'FAIL','max_abs_logit_error':float(err.max()),'max_tolerance_ratio':float(ratio.max()),'argmax_dense':int(ref.argmax()),'argmax_packed':int(out.argmax()),'greedy_match':int(ref.argmax())==int(out.argmax()),'top5_match':torch.equal(ref.topk(5).indices,out.topk(5).indices)})
        print('CASE',i,report[-1],flush=True)
    status='PASS' if len(report)==a.cases and all(r['status']=='PASS' and r['greedy_match'] for r in report) else 'FAIL'
    result={'status':status,'tested_cases':a.cases,'packed_layers':64,'dense_reference_from_same_packed_artifact':True,'uses_cpu_only':True,'tmac':False,'torch_version':torch.__version__,'sdpa_mode':mode,'omp':omp,'mkl_runtime_path':mkl_path,'threads':a.threads,'tile_rows':a.tile_rows,'experimental_backend':'compiled_cpp_mkl_transient_dense_row_tiles_not_direct_packed','tokens':a.tokens,'atol':a.atol,'rtol':a.rtol,'dense_reference_seconds':dense_time,'packed_forward_seconds_total':packed_time,'cases':report,'notes':'STEP199 EXPERIMENTAL: C++ decodes bounded FP32 row tiles and invokes MKL cblas_sgemm. Not direct-packed arithmetic. No forced activations; synthetic IDs. No speed claims.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print('SUMMARY',json.dumps({'backend':'compiled_cpp_mkl_transient_dense_row_tiles_not_direct_packed','tile_rows':a.tile_rows,'status':status,'cases':len(report),'packed_layers':64,'max_ratio':max(r['max_tolerance_ratio'] for r in report),'all_greedy_match':all(r['greedy_match'] for r in report)}),'REPORT',a.out,flush=True)
    if status!='PASS':sys.exit(2)

if __name__=='__main__':main()
