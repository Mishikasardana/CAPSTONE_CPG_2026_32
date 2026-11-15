#!/usr/bin/env python3
"""Step 197: diagnostic paired full-model, MKL tiled-row reconstruction vs dense.

Loads existing trusted 155b artifact (never the original checkpoint), computes
reference first, disposes it, then computes packed. CPU only; read-only artifact.
No training, no publication of proprietary logits or checkpoint. Not T-MAC.
NOT a packed-matmul runtime: reconstructs small dense row tiles transiently.
Does not force reference activations. Original native backend is not modified.
"""
from __future__ import annotations
import argparse, gc, importlib.util, json, os, sys, time, types
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F

def tiled_mkl_forward(self, x):
    """Independent quantization; on-demand small FP32 weight tiles from 2bit storage.

    Diagnostic MKL arithmetic oracle, NOT direct-packed inference.
    Never retains a complete dense weight matrix.
    """
    if x.device.type != "cpu" or x.dtype != torch.float32 or x.shape[-1] != self.width:
        raise RuntimeError(f"{self.name}: expected CPU float32 input")
    xn = self.norm(x)
    scale = xn.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
    xq = ((xn / scale).round().clamp(-128, 127) * scale).reshape(-1, self.width).contiguous()
    if not bool(torch.isfinite(xq).all()):
        raise RuntimeError("Nonfinite quantized activation")
    outputs = []
    width = int(self.width)
    stride = width // 4
    tile = int(self._diagnostic_tile_rows)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    for begin in range(0, self.rows, tile):
        end = min(begin + tile, self.rows)
        segment = self.packed[begin*stride:end*stride].reshape(end-begin, stride)
        codes = ((segment[:, :, None] >> shifts[None, None, :]) & 3).reshape(end-begin, width)
        if np.any(codes == 3):
            raise RuntimeError("Invalid ternary packing code 3")
        weights = (codes == 1).astype(np.float32) - (codes == 2).astype(np.float32)
        weights *= self.scales[begin:end, None]
        # Sparse exact-value overrides match the trusted 155b decoder.
        indices = self.indices
        row_ids = indices.astype(np.int64) // width
        keep = (row_ids >= begin) & (row_ids < end)
        if bool(keep.any()):
            flat_ix = indices[keep].astype(np.int64) - begin * width
            weights.reshape(-1)[flat_ix] = self.values[keep]
        wt = torch.from_numpy(weights)
        outputs.append(F.linear(xq, wt))
    return torch.cat(outputs, dim=-1).reshape(*x.shape[:-1], self.rows)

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
    omp=m186.compile_native(scripts/'packed_ternary_cpu.cpp',a.lib,a.compiler)
    runtime=m186.PackedRuntime(a.lib,a.threads)
    # Monkeypatch experimental diagnostic only after dense reference has finished.
    # This is NOT the deployable direct-packed kernel.
    m186.PackedBitLinear._diagnostic_tile_rows = a.tile_rows
    m186.PackedBitLinear.forward = tiled_mkl_forward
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
    result={'status':status,'tested_cases':a.cases,'packed_layers':64,'dense_reference_from_same_packed_artifact':True,'uses_cpu_only':True,'tmac':False,'torch_version':torch.__version__,'sdpa_mode':mode,'omp':omp,'threads':a.threads,'tile_rows':a.tile_rows,'experimental_backend':'temporary_dense_row_tiles_mkl_not_native_packed','tokens':a.tokens,'atol':a.atol,'rtol':a.rtol,'dense_reference_seconds':dense_time,'packed_forward_seconds_total':packed_time,'cases':report,'notes':'STEP197 DIAGNOSTIC ONLY: dynamically decoded limited FP32 row tiles for PyTorch MKL F.linear, not direct-packed native inference. No forced activations; synthetic IDs; dense reference freed before candidate run. Not T-MAC; no portable performance claims.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print('SUMMARY',json.dumps({'backend':'temporary_dense_row_tiles_mkl_not_native_packed','tile_rows':a.tile_rows,'status':status,'cases':len(report),'packed_layers':64,'max_ratio':max(r['max_tolerance_ratio'] for r in report),'all_greedy_match':all(r['greedy_match'] for r in report)}),'REPORT',a.out,flush=True)
    if status!='PASS':sys.exit(2)

if __name__=='__main__':main()
