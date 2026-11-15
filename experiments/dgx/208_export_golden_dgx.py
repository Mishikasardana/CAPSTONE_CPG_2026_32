#!/usr/bin/env python3
"""Export deterministic FP32 dense-reference logits from trusted SUTRADHAR pack.
Small golden NPZ for Windows comparison; NO model weights are exported.
Requires existing DGX environment, local trusted checkpoint, and source scripts.
"""
import argparse, gc, hashlib, importlib.util, json, os, sys, types
from pathlib import Path
import numpy as np
import torch

def import_file(p, name):
    spec=importlib.util.spec_from_file_location(name,str(p))
    if not spec or not spec.loader: raise RuntimeError(f'Missing module {p}')
    obj=importlib.util.module_from_spec(spec); sys.modules[name]=obj; spec.loader.exec_module(obj)
    return obj

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--packed',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--cases',type=int,default=8)
    ap.add_argument('--tokens',type=int,default=8)
    ap.add_argument('--threads',type=int,default=8)
    a=ap.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    if not (1 <= a.cases <= 8 and 1 <= a.tokens <= 32 and 1 <= a.threads <= 64):raise ValueError('Argument range')
    if not a.packed.is_file():raise FileNotFoundError(a.packed)
    torch.set_num_threads(a.threads)
    if torch.cuda.is_initialized():raise RuntimeError('Must run CPU-only')
    root=Path.cwd();sys.path.insert(0,str(root/'scripts'))
    from sutradhar_bitnet_model_v2 import Config,BitLinear,SutradharBitNet
    m186=import_file(root/'external_sources/186b_sutradhar_fullmodel_packed_cpu_smoke_v1.py','sutradhar208_m186')
    m151=import_file(root/'external_sources/151_sutradhar_cached_labs_pqh_cpu_v1.py','sutradhar208_m151')
    m155=import_file(root/'external_sources/155b_sutradhar_exact_packed_ternary_storage_v1.py','sutradhar208_m155')
    m186.install_gqa_sdpa_compat()
    artifact_sha=sha256(a.packed)
    pack=torch.load(a.packed, map_location='cpu', mmap=True, weights_only=False)
    assert pack['format']==m186.FORMAT and int(pack['checkpoint_step'])==77420
    assert len(pack['packed_bitlinear'])==64 and len(pack['other_model_tensors_fp32'])==67
    gen=torch.Generator(device='cpu').manual_seed(1872026)
    ids=torch.stack([torch.randint(3,int(pack['config']['vocab_size']),(a.tokens,),generator=gen,dtype=torch.long) for _ in range(a.cases)])
    with torch.device('meta'):
        model=SutradharBitNet(Config(**pack['config']))
    state=dict(pack['other_model_tensors_fp32'])
    for i,(name,entry) in enumerate(sorted(pack['packed_bitlinear'].items()),1):
        state[name]=m155.decode_layer(entry)
        if i%16==0:print('REFERENCE_LAYERS_DECODED',i,flush=True)
    model.load_state_dict(state,strict=True,assign=True)
    model.eval().requires_grad_(False)
    for layer in model.modules():
        if isinstance(layer,BitLinear):
            layer._sutradhar_cached_inference_only=True
            layer.forward=types.MethodType(m151.cached_labs_pqh_forward,layer)
    del state;gc.collect()
    logits=[]
    with torch.inference_mode():
        for i in range(a.cases):
            v=model(ids[i:i+1])[:,-1,:].to(torch.float32).contiguous()
            if not bool(torch.isfinite(v).all()): raise RuntimeError('Nonfinite dense logits')
            logits.append(v[0].numpy().copy())
            print('GOLDEN_CASE',i,'argmax',int(v.argmax()),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    meta={'generator':'208_export_golden_dgx','seed':1872026,'cases':a.cases,'tokens':a.tokens,
          'vocab_size':int(pack['config']['vocab_size']),'checkpoint_step':77420,
          'checkpoint_sha256':artifact_sha,'torch_version':torch.__version__,
          'reference':'dense reconstructed effective weights from packed checkpoint; cached LABS/PQH FP32 CPU',
          'logits':'last-token logits only; eight synthetic deterministic input sequences'}
    np.savez_compressed(a.out,ids=ids.numpy(),logits=np.stack(logits).astype(np.float32),meta=json.dumps(meta))
    print('GOLDEN_EXPORT_PASS',str(a.out),'BYTES',a.out.stat().st_size,'SHA256',sha256(a.out),flush=True)
    print('GOLDEN_ARTIFACT_SHA256',artifact_sha,flush=True)

if __name__=='__main__':main()
