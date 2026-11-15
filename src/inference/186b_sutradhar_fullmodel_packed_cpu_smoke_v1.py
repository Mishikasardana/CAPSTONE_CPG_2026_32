#!/usr/bin/env python3
"""SUTRADHAR Step 186: full-model packed CPU smoke (no dense BitLinear weights).

Trusted local 155b artifact only. No CUDA, training, writes to source artifact,
model output-quality claim, or T-MAC claim. Uses the compiled Step-185 kernel.
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

FORMAT='SUTRADHAR_LOSSLESS_2BIT_HARD_LABS_STORAGE_V1_NOT_EXECUTABLE'
SCHED={'threshold_mix':1.0,'scale_strength':0.10,'soft_fraction':0.0,'temperature':0.05}


def rss_bytes():
    try:
        import resource
        v=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(v*(1024 if sys.platform!='darwin' else 1))
    except Exception:
        return None


def compile_native(src, target, compiler):
    target.parent.mkdir(parents=True,exist_ok=True)
    for flags in (['-fopenmp'], []):
        p=subprocess.run([compiler,'-O3','-std=c++17','-fPIC','-shared',*flags,str(src),'-o',str(target)],capture_output=True,text=True)
        if p.returncode==0: return bool(flags)
    raise RuntimeError('Compilation failed: '+p.stderr[-2000:])


class PackedRuntime:
    def __init__(self, path, threads):
        self.lib=ctypes.CDLL(str(path.resolve()))
        self.pf=ctypes.POINTER(ctypes.c_float)
        self.pu=ctypes.POINTER(ctypes.c_uint8)
        self.pi=ctypes.POINTER(ctypes.c_int32)
        self.run=self.lib.sutradhar_packed_matmul
        self.run.argtypes=[self.pf,self.pu,self.pf,self.pi,self.pf,self.pf,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int]
        self.run.restype=ctypes.c_int
        self.threads=threads


class PackedBitLinear(nn.Module):
    def __init__(self, name, original, entry, runtime):
        super().__init__()
        self.name=name
        self.runtime=runtime
        self.width=original.weight.shape[1]
        self.rows=original.weight.shape[0]
        if tuple(entry['shape']) != (self.rows,self.width) or self.width%4:
            raise ValueError(f'{name}: invalid shape')
        # Preserve norm parameter naming for strict loading from other_model_tensors_fp32.
        self.norm=original.norm
        self.packed=entry['packed_2bit'].contiguous().numpy()
        self.scales=entry['channel_scale_fp32'].reshape(-1).contiguous().numpy()
        self.indices=entry['exception_flat_indices_int32'].contiguous().numpy()
        self.values=entry['exception_exact_values_fp32'].contiguous().numpy()
        if self.packed.dtype!=np.uint8 or self.scales.dtype!=np.float32 or self.indices.dtype!=np.int32 or self.values.dtype!=np.float32:
            raise TypeError(f'{name}: unexpected storage dtype')
        if self.packed.size!=self.rows*self.width//4 or self.scales.size!=self.rows or self.indices.size!=self.values.size:
            raise ValueError(f'{name}: inconsistent payload size')
        if self.indices.size and (int(self.indices.min())<0 or int(self.indices.max())>=self.rows*self.width):
            raise ValueError(f'{name}: invalid sparse indices')
        for arr in (self.packed,self.scales,self.indices,self.values): arr.setflags(write=False)

    def forward(self,x):
        if x.device.type!='cpu' or x.dtype!=torch.float32 or x.shape[-1]!=self.width:
            raise RuntimeError(f'{self.name}: expected CPU float32 activation with width {self.width}')
        orig_shape=x.shape[:-1]
        xn=self.norm(x)
        scale=xn.detach().abs().amax(dim=-1,keepdim=True).clamp_min(1e-5)/127.0
        xq=((xn/scale).round().clamp(-128,127)*scale).reshape(-1,self.width).contiguous()
        if not torch.isfinite(xq).all(): raise RuntimeError(f'{self.name}: nonfinite activation')
        input_np=xq.numpy()
        out_np=np.empty((input_np.shape[0],self.rows),dtype=np.float32)
        rt=self.runtime
        rc=rt.run(input_np.ctypes.data_as(rt.pf),self.packed.ctypes.data_as(rt.pu),self.scales.ctypes.data_as(rt.pf),self.indices.ctypes.data_as(rt.pi),self.values.ctypes.data_as(rt.pf),out_np.ctypes.data_as(rt.pf),input_np.shape[0],self.rows,self.width,len(self.indices),rt.threads)
        if rc: raise RuntimeError(f'{self.name}: native CPU kernel returned {rc}')
        return torch.from_numpy(out_np).reshape(*orig_shape,self.rows)



def install_gqa_sdpa_compat():
    """Compatibility shim for older PyTorch SDPA without enable_gqa.

    Original model calls F.scaled_dot_product_attention(..., enable_gqa=True)
    for Q=32 heads and KV=8 heads. Repeat KV heads in grouped order only
    when the installed PyTorch lacks this keyword.
    """
    import torch.nn.functional as F
    q=torch.zeros((1,4,2,8),dtype=torch.float32)
    k=torch.zeros((1,2,2,8),dtype=torch.float32)
    v=torch.zeros_like(k)
    try:
        F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
        return 'native_enable_gqa'
    except TypeError as exc:
        if 'enable_gqa' not in str(exc):
            raise
    original=F.scaled_dot_product_attention
    def compatible_sdpa(query,key,value,*args,enable_gqa=False,**kwargs):
        if enable_gqa:
            nq=query.shape[-3]
            nk=key.shape[-3]
            nv=value.shape[-3]
            if nk!=nv or nk<=0 or nq%nk:
                raise ValueError(f'Invalid GQA head counts: Q={nq}, K={nk}, V={nv}')
            factor=nq//nk
            key=key.repeat_interleave(factor,dim=-3)
            value=value.repeat_interleave(factor,dim=-3)
        return original(query,key,value,*args,**kwargs)
    F.scaled_dot_product_attention=compatible_sdpa
    return 'explicit_kv_repeat_for_legacy_sdpa'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--packed',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--tokens',type=int,default=4,help='Input token count; synthetic IDs')
    p.add_argument('--new-tokens',type=int,default=1,help='Greedy autoregressive tokens, 1-3 recommended for first smoke')
    p.add_argument('--compiler',default='g++')
    p.add_argument('--lib',type=Path,default=Path('runs/sutradhar_186_packed_cpu/libsutradhar_packed.so'))
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(f'Refusing to overwrite {a.out}')
    if not a.packed.is_file(): raise FileNotFoundError(a.packed)
    if not (1<=a.threads<=256 and 1<=a.tokens<=64 and 1<=a.new_tokens<=16): raise ValueError('Invalid numerical argument')
    if torch.cuda.is_initialized(): raise RuntimeError('CUDA must remain unused')
    torch.set_num_threads(a.threads)
    os.environ['OMP_NUM_THREADS']=str(a.threads)
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    from sutradhar_bitnet_model_v2 import BitLinear,Config,SutradharBitNet
    start=time.perf_counter()
    omp=compile_native(Path(__file__).with_name('packed_ternary_cpu.cpp'),a.lib,a.compiler)
    runtime=PackedRuntime(a.lib,a.threads)
    # Load exclusively from user's trusted own packed checkpoint.
    pkg=torch.load(a.packed,map_location='cpu',mmap=True,weights_only=False)
    if pkg.get('format')!=FORMAT or int(pkg.get('checkpoint_step',-1))!=77420 or any(pkg['schedule'].get(k)!=v for k,v in SCHED.items()):
        raise RuntimeError('Wrong packed checkpoint format, step, or LABS/PQH schedule')
    if len(pkg['packed_bitlinear'])!=64 or len(pkg['other_model_tensors_fp32'])!=67:
        raise RuntimeError('Unexpected number of model payloads')
    with torch.device('meta'):
        model=SutradharBitNet(Config(**pkg['config']))
    weights=sorted(pkg['packed_bitlinear'])
    expected={name+'.weight' for name,mod in model.named_modules() if isinstance(mod,BitLinear)}
    if set(weights)!=expected:raise RuntimeError('Packed layer keys do not match architecture')
    for name in weights:
        bits=name.removesuffix('.weight').split('.')
        parent=model
        for x in bits[:-1]: parent=getattr(parent,x)
        old=getattr(parent,bits[-1])
        setattr(parent,bits[-1],PackedBitLinear(name,old,pkg['packed_bitlinear'][name],runtime))
    # All 67 other tensors include 64 BitLinear norm weights; none is dense BitLinear.
    observed=set(model.state_dict())
    if observed!=set(pkg['other_model_tensors_fp32']):
        raise RuntimeError('State mismatch: missing=%s extra=%s' % (sorted(observed-set(pkg['other_model_tensors_fp32'])),sorted(set(pkg['other_model_tensors_fp32'])-observed)))
    model.load_state_dict(pkg['other_model_tensors_fp32'],strict=True,assign=True)
    model.eval().requires_grad_(False)
    sdpa_mode=install_gqa_sdpa_compat()
    if any(x.is_meta for x in model.parameters()): raise RuntimeError('Unmaterialized meta parameter')
    load_s=time.perf_counter()-start
    # Random but deterministic token IDs; don't claim this is text-quality evaluation.
    gen=torch.Generator(device='cpu').manual_seed(1862026)
    ids=torch.randint(3,int(pkg['config']['vocab_size']),(1,a.tokens),generator=gen,dtype=torch.long)
    generated=[];forward_times=[];max_abs_logit=0.0
    with torch.inference_mode():
        for _ in range(a.new_tokens):
            t=time.perf_counter();logits=model(ids); forward_times.append(time.perf_counter()-t)
            if logits.shape!=(1,ids.shape[1],int(pkg['config']['vocab_size'])) or not torch.isfinite(logits).all():
                raise RuntimeError('Invalid full-model output')
            max_abs_logit=max(max_abs_logit,float(logits.abs().max().item()))
            token=int(logits[0,-1].argmax().item());generated.append(token)
            ids=torch.cat((ids,torch.tensor([[token]],dtype=torch.long)),dim=1)
    result={'status':'PASS','test':'full-model native packed CPU forward and greedy smoke','checkpoint_step':77420,'packed_layers':64,'full_bitlinear_weight_reconstruction':False,'non_bitlinear_fp32_tensors':67,'tmac':False,'cpu_only':True,'sdpa_gqa_mode':sdpa_mode,'compile_openmp':omp,'threads':a.threads,'initial_input_tokens':a.tokens,'generated_token_ids':generated,'forward_seconds':forward_times,'load_seconds':load_s,'max_abs_logit':max_abs_logit,'maxrss_bytes_platform_estimate':rss_bytes(),'artifact_bytes':a.packed.stat().st_size,'python':sys.version.split()[0],'torch':torch.__version__,'platform':platform.platform(),'notes':'Legacy SDPA compatibility repeats KV heads without changing attention semantics; no transformer KV cache; greedy smoke recomputes full prefix. No model quality or token/s performance claim.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print('SUMMARY',json.dumps({k:result[k] for k in ('status','packed_layers','cpu_only','generated_token_ids','forward_seconds','maxrss_bytes_platform_estimate','tmac')}),'REPORT',a.out,flush=True)

if __name__=='__main__':main()
