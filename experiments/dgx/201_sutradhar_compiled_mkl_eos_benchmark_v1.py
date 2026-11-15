#!/usr/bin/env python3
"""Step 201: CPU-only compiled MKL tiled decoder generation and process RSS.

Uses the user's trusted 155b packed artifact and pre-existing Step 199b code.
No dense reference model, no forced activations, no direct-packed/T-MAC claim.
"""
from __future__ import annotations
import argparse, ctypes, importlib.util, json, os, platform, sys, time
from pathlib import Path
import torch

def import_file(path, name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    if spec is None or spec.loader is None: raise RuntimeError(f'Cannot import {path}')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

def peak_rss_bytes():
    import resource
    n=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(n * (1 if sys.platform == 'darwin' else 1024))

def current_rss_bytes():
    p=Path('/proc/self/status')
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1])*1024
    return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--packed',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--lib',required=True,type=Path)
    ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--tile-rows',type=int,default=64,choices=(16,32,64,128,256))
    ap.add_argument('--tokens',type=int,default=8)
    ap.add_argument('--new-tokens',type=int,default=8)
    ap.add_argument('--eos-id',type=int,default=1)
    ap.add_argument('--compiler',default='g++')
    a=ap.parse_args()
    if not (1<=a.threads<=64 and 1<=a.tokens<=64 and 1<=a.new_tokens<=16): raise ValueError('Invalid args')
    if a.out.exists():raise FileExistsError(f'Cannot overwrite {a.out}')
    if not a.packed.is_file():raise FileNotFoundError(a.packed)
    if torch.cuda.is_initialized():raise RuntimeError('CUDA already initialized')
    torch.set_num_threads(a.threads)
    os.environ['OMP_NUM_THREADS']=str(a.threads)
    root=Path.cwd()
    source=Path(__file__).resolve().parent
    sys.path.insert(0,str(root/'scripts'))
    from sutradhar_bitnet_model_v2 import BitLinear,Config,SutradharBitNet
    m186=import_file(source/'186b_sutradhar_fullmodel_packed_cpu_smoke_v1.py','sutradhar_186b_step201')
    m199=import_file(source/'199_sutradhar_compiled_tiled_mkl_v1.py','sutradhar_199_step201')
    start=time.perf_counter()
    mkl_path=m199.find_mkl_runtime()
    omp=m199.compile_tiled_mkl(source/'packed_mkl_tiled_cpu.cpp',a.lib,a.compiler,mkl_path)
    class Runtime:
        pf=ctypes.POINTER(ctypes.c_float)
        pu=ctypes.POINTER(ctypes.c_uint8)
        pi=ctypes.POINTER(ctypes.c_int32)
        def __init__(self,path,threads):
            self.lib=ctypes.CDLL(str(path.resolve()))
            self.threads=threads
    runtime=Runtime(a.lib,a.threads)
    m199.bind_mkl(runtime)
    pack=torch.load(a.packed,map_location='cpu',mmap=True,weights_only=False)
    if pack.get('format')!=m186.FORMAT or int(pack.get('checkpoint_step',-1))!=77420:
        raise RuntimeError('Incorrect checkpoint format or step')
    if any(pack['schedule'].get(k)!=v for k,v in m186.SCHED.items()):
        raise RuntimeError('Schedule mismatch')
    if len(pack['packed_bitlinear'])!=64 or len(pack['other_model_tensors_fp32'])!=67:
        raise RuntimeError('Unexpected payload counts')
    if not (0<=a.eos_id<int(pack['config']['vocab_size'])):
        raise ValueError('Invalid EOS ID')
    m186.PackedBitLinear._diagnostic_tile_rows=a.tile_rows
    m186.PackedBitLinear.forward=m199.compiled_tiled_mkl_forward
    with torch.device('meta'):
        model=SutradharBitNet(Config(**pack['config']))
    expected={n+'.weight' for n,m in model.named_modules() if isinstance(m,BitLinear)}
    if set(pack['packed_bitlinear'])!=expected:
        raise RuntimeError('Packed layer mapping mismatch')
    for name in sorted(expected):
        parts=name.removesuffix('.weight').split('.')
        parent=model
        for part in parts[:-1]:parent=getattr(parent,part)
        old=getattr(parent,parts[-1])
        setattr(parent,parts[-1],m186.PackedBitLinear(name,old,pack['packed_bitlinear'][name],runtime))
    if set(model.state_dict())!=set(pack['other_model_tensors_fp32']):
        raise RuntimeError('Non-packed tensor mapping mismatch')
    model.load_state_dict(pack['other_model_tensors_fp32'],strict=True,assign=True)
    model.eval().requires_grad_(False)
    mode=m186.install_gqa_sdpa_compat()
    if any(p.is_meta for p in model.parameters()):raise RuntimeError('Unmaterialized parameter')
    load_seconds=time.perf_counter()-start
    loaded_rss=current_rss_bytes()
    rng=torch.Generator(device='cpu').manual_seed(1862026)
    ids=torch.randint(3,int(pack['config']['vocab_size']),(1,a.tokens),generator=rng,dtype=torch.long)
    generated=[]
    times=[]
    stop=False
    with torch.inference_mode():
        for _ in range(a.new_tokens):
            begin=time.perf_counter()
            logits=model(ids)
            times.append(time.perf_counter()-begin)
            if logits.shape!=(1,ids.shape[1],int(pack['config']['vocab_size'])) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError('Invalid logits')
            tok=int(logits[0,-1].argmax())
            generated.append(tok)
            if tok==a.eos_id:
                stop=True
                break
            ids=torch.cat((ids,torch.tensor([[tok]],dtype=torch.long)),dim=1)
    report={
        'status':'PASS','backend':'compiled_cpp_mkl_transient_dense_row_tiles_not_direct_packed',
        'cpu_only':True,'tmac':False,'checkpoint_step':77420,'packed_layers':64,
        'tile_rows':a.tile_rows,'threads':a.threads,'eos_id_configured':a.eos_id,
        'eos_tokenizer_mapping_independently_verified':False,
        'stopped_at_eos':stop,'generated_token_ids':generated,
        'actual_generated_tokens':len(generated),'requested_new_tokens':a.new_tokens,
        'input_tokens':a.tokens,'forward_seconds':times,'total_forward_seconds':sum(times),
        'load_seconds':load_seconds,'rss_after_load_bytes':loaded_rss,
        'peak_rss_bytes_linux':peak_rss_bytes(),'packed_artifact_bytes':a.packed.stat().st_size,
        'mkl_path':mkl_path,'compile_openmp':omp,'sdpa_mode':mode,
        'torch_version':torch.__version__,'platform':platform.platform(),
        'notes':'Temporary dense row tiles; no resident full dense BitLinear tensors. EOS-aware synthetic-token greedy smoke; not quality or Windows benchmark. Recomputes full prefix (no KV cache).'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print('SUMMARY',json.dumps({key:report[key] for key in ('status','backend','packed_layers','cpu_only','generated_token_ids','stopped_at_eos','actual_generated_tokens','load_seconds','forward_seconds','rss_after_load_bytes','peak_rss_bytes_linux','tmac')}),'REPORT',str(a.out),flush=True)

if __name__=='__main__':main()
