#!/usr/bin/env python3
"""Step 190: causal diagnostic using identical dense-reference quantized inputs.

Loads existing trusted 155b artifact (never the original checkpoint), computes
reference first, disposes it, then computes packed. CPU only; read-only artifact.
No training, no publication of proprietary logits or checkpoint. Not T-MAC.
"""
from __future__ import annotations
import argparse, gc, importlib.util, json, os, sys, time, types
from pathlib import Path
import torch

def module_from_file(path, name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    if spec is None or spec.loader is None: raise RuntimeError(f'Cannot import {path}')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

def capture_quantization(model, store):
    # Input and quantized-activation captures for every BitLinear, without modifications.
    handles=[]
    for name, layer in model.named_modules():
        if not (name.startswith('blocks.') and name.endswith(('.qkv','.attn_out','.gate_up','.down'))):
            continue
        def take_input(module, args, key=name):
            x=args[0].detach()
            xn=module.norm(x)
            xs=xn.abs().amax(dim=-1,keepdim=True).clamp_min(1e-5)/127.0
            codes=(xn/xs).round().clamp(-128,127).to(torch.int16)
            # Keep only the pre-norm inputs, codes, scales, and quantized values.
            store.setdefault(key,[]).append({
                'input':x.cpu().float().clone(),
                'codes':codes.cpu().clone(),
                'scale':xs.cpu().float().clone(),
                'xq':(codes.to(xn.dtype)*xs).cpu().float().clone(),
            })
        handles.append(layer.register_forward_pre_hook(take_input))
    return handles


def compare_quantization(a,b):
    results=[]
    if set(a)!=set(b): raise RuntimeError('BitLinear names mismatch')
    for key in a:
        for case,(u,v) in enumerate(zip(a[key],b[key])):
            d=(u['codes'].to(torch.int32)-v['codes'].to(torch.int32)).abs()
            xdiff=(u['input']-v['input']).abs()
            qdiff=(u['xq']-v['xq']).abs()
            total=d.numel()
            results.append({'case':case,'stage':key,
                'code_mismatch_count':int((d!=0).sum()),'code_mismatch_fraction':float((d!=0).sum()/total),
                'max_code_delta':int(d.max()),
                'max_input_abs_delta':float(xdiff.max()),
                'max_scale_abs_delta':float((u['scale']-v['scale']).abs().max()),
                'max_quantized_activation_abs_delta':float(qdiff.max())})
    return results


def capture_hooks(model, store):
    # Hook the actual module outputs in causal execution order, without changing them.
    handles=[]
    for name, module in model.named_modules():
        if name in ('embed', 'final_norm', 'lm_head') or (name.startswith('blocks.') and (name.count('.') == 1 or name.endswith(('.qkv','.attn_out','.gate_up','.down')))):
            def take_output(mod, args, output, key=name):
                if not isinstance(output, torch.Tensor):
                    raise TypeError(f'Non-tensor output in {key}')
                store.setdefault(key,[]).append(output.detach().float().cpu().clone())
            handles.append(module.register_forward_hook(take_output))
    return handles

def compare_stages(a,b,atol,rtol):
    import math
    ans=[]
    for key in a:
        if key not in b:
            raise RuntimeError(f'Missing packed output hook: {key}')
        if len(a[key])!=len(b[key]):
            raise RuntimeError(f'Mismatched number of captures: {key}')
        for case,(u,v) in enumerate(zip(a[key],b[key])):
            if u.shape!=v.shape:
                raise RuntimeError(f'Shape mismatch at {key}: {u.shape} != {v.shape}')
            error=(u-v).abs()
            denom=atol+rtol*u.abs()
            scale=(error/denom.clamp_min(1e-30))
            rel_rms=float(torch.linalg.vector_norm(error.double())/torch.linalg.vector_norm(u.double()).clamp_min(1e-30))
            ans.append({'case':case,'stage':key,'shape':list(u.shape),
                'max_abs_diff':float(error.max()),'rms_rel_diff':rel_rms,
                'max_tolerance_ratio':float(scale.max()),'within_tolerance':bool((error<=denom).all())})
    return ans

def replace_with_forced_reference_xq(model, reference_quant, cases):
    """Diagnostic ONLY: native packed operations receive exactly the dense path's xq.

    This is an intervention, NOT a deployable model implementation. The test
    isolates the output of the packed matmul from activation bin discrepancies.
    """
    import ctypes
    import numpy as np
    import types
    counters={key:0 for key in reference_quant}
    def forward_forced(self, x, key):
        idx=counters[key]
        if idx>=len(reference_quant[key]):
            raise RuntimeError(f"Exhausted reference activations for {key}")
        forced=reference_quant[key][idx]['xq'].contiguous()
        counters[key]+=1
        if forced.shape!=x.shape or forced.shape[-1]!=self.width:
            raise RuntimeError(f"Mismatched forced activation shape for {key}: {forced.shape}, {x.shape}")
        xnp=forced.reshape(-1,self.width).numpy()
        ynp=np.empty((xnp.shape[0],self.rows),dtype=np.float32)
        rt=self.runtime
        rc=rt.run(xnp.ctypes.data_as(rt.pf),self.packed.ctypes.data_as(rt.pu),
                  self.scales.ctypes.data_as(rt.pf),self.indices.ctypes.data_as(rt.pi),
                  self.values.ctypes.data_as(rt.pf),ynp.ctypes.data_as(rt.pf),
                  xnp.shape[0],self.rows,self.width,len(self.indices),rt.threads)
        if rc:raise RuntimeError(f"Native kernel failed for {key}: {rc}")
        return torch.from_numpy(ynp).reshape(*x.shape[:-1],self.rows)
    for key in reference_quant:
        layer=model
        for part in key.split('.'):
            layer=getattr(layer,part)
        layer.forward=types.MethodType(lambda self,x,key=key: forward_forced(self,x,key),layer)
    return counters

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
    p.add_argument('--lib',type=Path,default=Path('runs/sutradhar_190_packed_cpu/libsutradhar_packed.so'))
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    if not a.packed.is_file(): raise FileNotFoundError(a.packed)
    if not (1<=a.threads<=64 and 1<=a.tokens<=32 and 1<=a.cases<=8 and a.atol>=0 and a.rtol>=0):raise ValueError('Invalid input parameters')
    if torch.cuda.is_initialized(): raise RuntimeError('CUDA should not be initialized')
    torch.set_num_threads(a.threads)
    os.environ['OMP_NUM_THREADS']=str(a.threads)
    root=Path.cwd()
    sys.path.insert(0,str(root/'scripts'))
    from sutradhar_bitnet_model_v2 import BitLinear,Config,SutradharBitNet
    scripts=Path(__file__).resolve().parent
    m186=module_from_file(scripts/'186b_sutradhar_fullmodel_packed_cpu_smoke_v1.py','sutradhar_186b_for_188')
    m155=module_from_file(root/'external_sources/155b_sutradhar_exact_packed_ternary_storage_v1.py','sutradhar_155b_for_188')
    m151=module_from_file(root/'external_sources/151_sutradhar_cached_labs_pqh_cpu_v1.py','sutradhar_151_for_188')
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
    dense_stages={}
    dense_quant={}
    dense_quant_handles=capture_quantization(dense,dense_quant)
    dense_handles=capture_hooks(dense,dense_stages)
    with torch.inference_mode():
        references=[dense(z)[:,-1,:].clone() for z in ids]
    for h in dense_handles+dense_quant_handles: h.remove()
    dense_time=time.perf_counter()-t
    del dense
    gc.collect()
    print('DENSE_REFERENCE_END',round(dense_time,3),'PACKED_BEGIN',flush=True)
    omp=m186.compile_native(scripts/'packed_ternary_cpu.cpp',a.lib,a.compiler)
    runtime=m186.PackedRuntime(a.lib,a.threads)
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
    forced_counters=replace_with_forced_reference_xq(packed,dense_quant,a.cases)
    t=time.perf_counter()
    packed_stages={}
    packed_quant={}
    packed_quant_handles=capture_quantization(packed,packed_quant)
    packed_handles=capture_hooks(packed,packed_stages)
    with torch.inference_mode():
        outputs=[packed(z)[:,-1,:].clone() for z in ids]
    for h in packed_handles+packed_quant_handles: h.remove()
    packed_time=time.perf_counter()-t
    stage_results=compare_stages(dense_stages,packed_stages,a.atol,a.rtol)
    quant_results=[]  # Prehooks observe nonintervened inputs; not meaningful under forced-xq execution.
    if any(v != a.cases for v in forced_counters.values()):
        raise RuntimeError(f'Incomplete forced quantization coverage: {forced_counters}')
    print('STAGE_COMPARISON_BEGIN',len(stage_results),flush=True)
    for case in range(a.cases):
        for z in [v for v in stage_results if v['case']==case]:
            print(f"CASE {case} {z['stage']}: max_abs={z['max_abs_diff']:.8g} rms_rel={z['rms_rel_diff']:.6g} tol_ratio={z['max_tolerance_ratio']:.6g}",flush=True)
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
    result={'status':status,'tested_cases':a.cases,'packed_layers':64,'dense_reference_from_same_packed_artifact':True,'uses_cpu_only':True,'tmac':False,'torch_version':torch.__version__,'sdpa_mode':mode,'omp':omp,'threads':a.threads,'tokens':a.tokens,'atol':a.atol,'rtol':a.rtol,'dense_reference_seconds':dense_time,'packed_forward_seconds_total':packed_time,'cases':report,'stage_comparisons':stage_results,'quantization_comparisons':[], 'forced_reference_xq':True, 'forced_counts':forced_counters,'first_out_of_tolerance_stage_by_case':{str(c):next((r['stage'] for r in stage_results if r['case']==c and not r['within_tolerance']),None) for c in range(a.cases)},'notes':'NON-DEPLOYABLE CAUSAL DIAGNOSTIC: all packed BitLinear operations use quantized inputs captured from the dense reference. Quantization boundary diagnostic only: layerwise hooks identify propagation of numerical differences; PASS on individual matmuls does not imply final logits tolerance. Synthetic IDs, full-model final logits. No text quality or consumer CPU speed claim. Dense reference materialized only for comparison and freed before packed execution.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print('SUMMARY',json.dumps({'forced_reference_xq':True,'status':status,'cases':len(report),'packed_layers':64,'max_ratio':max(r['max_tolerance_ratio'] for r in report),'all_greedy_match':all(r['greedy_match'] for r in report)}),'REPORT',a.out,flush=True)
    # Diagnostic is successful if it produces a complete comparison, even if logits differ.
    if len(stage_results)!=(a.cases*len(dense_stages)):
        raise RuntimeError('Incomplete hook coverage')

if __name__=='__main__':main()
