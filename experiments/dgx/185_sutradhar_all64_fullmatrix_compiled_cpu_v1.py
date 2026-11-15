#!/usr/bin/env python3
"""Full-matrix, all-layer validation of the existing compiled SUTRADHAR packed CPU kernel.

Read-only with respect to model artifact. No GPU needed. Does not reconstruct whole
matrices: reference is generated in row tiles of at most --reference-row-tile.
NOTE: this is numerical verification, not full-model integration or T-MAC.
"""
from __future__ import annotations
import argparse, ctypes, json, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

FORMAT='SUTRADHAR_LOSSLESS_2BIT_HARD_LABS_STORAGE_V1_NOT_EXECUTABLE'

def compile_kernel(source, dest, compiler):
    dest.parent.mkdir(parents=True,exist_ok=True)
    base=[compiler,'-O3','-std=c++17','-fPIC','-shared']
    for flags in (['-fopenmp'], []):
        run=subprocess.run(base+flags+[str(source),'-o',str(dest)],capture_output=True,text=True)
        if run.returncode==0:
            return bool(flags)
    raise RuntimeError('Unable to compile C++ kernel: '+run.stderr[-2000:])

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--packed',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--tokens',type=int,default=2)
    ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--reference-row-tile',type=int,default=32)
    ap.add_argument('--max-layers',type=int,default=64)
    ap.add_argument('--compiler',default='g++')
    ap.add_argument('--lib',type=Path,default=Path('runs/sutradhar_185_compiled_cpu/libsutradhar_packed.so'))
    a=ap.parse_args()
    if a.out.exists():raise FileExistsError(f'Output exists: {a.out}')
    if min(a.tokens,a.threads,a.reference_row_tile,a.max_layers)<1:raise ValueError('Positive numeric arguments required')
    if not a.packed.is_file():raise FileNotFoundError(a.packed)
    omp=compile_kernel(Path(__file__).resolve().parent/'packed_ternary_cpu.cpp',a.lib,a.compiler)
    os.environ['OMP_NUM_THREADS']=str(a.threads)
    torch.set_num_threads(a.threads)
    lib=ctypes.CDLL(str(a.lib.resolve()))
    pf=ctypes.POINTER(ctypes.c_float)
    pu=ctypes.POINTER(ctypes.c_uint8)
    pi=ctypes.POINTER(ctypes.c_int32)
    f=lib.sutradhar_packed_matmul
    f.argtypes=[pf,pu,pf,pi,pf,pf,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int]
    f.restype=ctypes.c_int
    pkg=torch.load(a.packed,map_location='cpu',mmap=True,weights_only=False)
    if pkg.get('format')!=FORMAT:raise RuntimeError('Unsupported artifact format')
    layers=sorted(pkg['packed_bitlinear'])
    if len(layers)!=64:raise RuntimeError(f'Expected exactly 64 packed BitLinear matrices, got {len(layers)}')
    results=[]
    start_all=time.perf_counter()
    try:
      with torch.no_grad():
       for ix, name in enumerate(layers[:a.max_layers],1):
        e=pkg['packed_bitlinear'][name]
        rows,width=map(int,e['shape'])
        if width%4:raise RuntimeError(f'{name}: width not divisible by 4')
        norm_key=name.removesuffix('.weight')+'.norm.weight'
        if norm_key not in pkg['other_model_tensors_fp32']:raise KeyError(norm_key)
        norm=pkg['other_model_tensors_fp32'][norm_key]
        g=torch.Generator().manual_seed(1842026+ix)
        x=torch.randn((a.tokens,width),generator=g,dtype=torch.float32)
        xn=F.rms_norm(x,(width,),norm)
        factor=xn.abs().amax(-1,keepdim=True).clamp_min(1e-5)/127.0
        xq=((xn/factor).round().clamp(-128,127)*factor).contiguous()
        pp=e['packed_2bit'].contiguous().numpy()
        scales=e['channel_scale_fp32'].reshape(rows).contiguous().numpy()
        indices=e['exception_flat_indices_int32'].contiguous().numpy()
        values=e['exception_exact_values_fp32'].contiguous().numpy()
        if pp.size!=rows*width//4:raise RuntimeError(f'{name}: packed buffer mismatch')
        if len(indices)!=len(values):raise RuntimeError(f'{name}: sparse correction mismatch')
        if len(indices) and (indices.min()<0 or indices.max()>=rows*width):raise RuntimeError(f'{name}: correction index out of range')
        output=np.empty((a.tokens,rows),dtype=np.float32)
        t=time.perf_counter()
        rc=f(xq.numpy().ctypes.data_as(pf),pp.ctypes.data_as(pu),scales.ctypes.data_as(pf),indices.ctypes.data_as(pi),values.ctypes.data_as(pf),output.ctypes.data_as(pf),a.tokens,rows,width,len(indices),a.threads)
        runtime=time.perf_counter()-t
        if rc:raise RuntimeError(f'{name}: native kernel rc={rc}')
        # Bounded reference reconstruction; never decode the whole weight matrix.
        max_abs=0.0;max_ratio=0.0;passed=True
        codes=pp.reshape(rows,width//4)
        for r0 in range(0,rows,a.reference_row_tile):
            r1=min(rows,r0+a.reference_row_tile)
            b=torch.from_numpy(codes[r0:r1].copy())
            ternary=torch.stack([((b>>shift)&3) for shift in (0,2,4,6)],dim=-1).reshape(r1-r0,width)
            if bool((ternary==3).any()):raise RuntimeError(f'{name}: invalid ternary code')
            w=((ternary==1).float()-(ternary==2).float())*torch.from_numpy(scales[r0:r1]).reshape(-1,1)
            lo=r0*width;hi=r1*width
            active=(indices>=lo)&(indices<hi)
            if active.any():
                loc=torch.from_numpy((indices[active].astype(np.int64)-lo).copy())
                w.reshape(-1)[loc]=torch.from_numpy(values[active].copy())
            reference=F.linear(xq,w).numpy()
            diff=np.abs(output[:,r0:r1]-reference)
            threshold=3e-4+3e-4*np.abs(reference)
            max_abs=max(max_abs,float(diff.max()))
            max_ratio=max(max_ratio,float(np.max(diff/threshold)))
            passed=passed and bool(np.all(diff<=threshold))
        entry={'layer':name,'status':'PASS' if passed else 'FAIL','rows':rows,'width':width,'tokens':a.tokens,'exceptions':len(indices),'kernel_seconds':runtime,'max_abs_error':max_abs,'max_tolerance_ratio':max_ratio}
        results.append(entry)
        print(f'[{ix:02d}/{min(a.max_layers,len(layers)):02d}] {entry["status"]} {name} ratio={max_ratio:.6g} seconds={runtime:.4f}',flush=True)
    finally:
        summary={'status':'PASS' if len(results)==min(a.max_layers,len(layers)) and all(r['status']=='PASS' for r in results) else 'FAIL', 'passed':sum(r['status']=='PASS' for r in results),'tested':len(results),'expected_total':64,'total_seconds':time.perf_counter()-start_all,'threads':a.threads,'tokens':a.tokens,'reference_row_tile':a.reference_row_tile,'compiler':a.compiler,'openmp_compiled':omp,'host':platform.platform(),'backend':'compiled_direct_packed_cpu','full_model_inference':False,'tmac':False,'tolerances':{'atol':3e-4,'rtol':3e-4},'results':results}
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(summary,indent=2)+'\n')
        print('SUMMARY',json.dumps({k:summary[k] for k in ('status','passed','tested','expected_total','total_seconds','openmp_compiled')}),'REPORT',a.out,flush=True)
    if summary['status']!='PASS':sys.exit(2)
if __name__=='__main__':run()
