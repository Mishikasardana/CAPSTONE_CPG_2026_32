#!/usr/bin/env python3
"""SUTRADHAR 163: packed-artifact CPU CLI and optional enforceable cgroup memory probe.

Read-only inference; uses Script157's verified packed->FP32 weight loader and
Script153's decoder. No direct packed arithmetic. No change to the model.

--require-cgroup-limit-gib 7.0 refuses to claim a constrained test if an
observable cgroup limit <=7 GiB is not in force. It checks memory.current/peak
when available, but those values may include other processes in the cgroup.
"""
from __future__ import annotations
import argparse
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
S157=ROOT/'external_sources/157_sutradhar_overnight_packed_loader_longform_v1.py'
S153=ROOT/'external_sources/153_sutradhar_cpu_generation_quality_v1.py'
PACK=ROOT/'runs/sutradhar_155b_lossless_ternary_storage_v1/packed_ternary_lossless_storage_v1.pt'


def load_py(p,name):
    spec=importlib.util.spec_from_file_location(name,p)
    if not spec or not spec.loader:raise RuntimeError(f'Cannot import {p}')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def memory_status():
    out={'cgroup_version':None,'limit_bytes':None,'current_bytes':None,'peak_bytes':None,
         'cgroup_may_include_other_processes':True}
    try:
        control=Path('/proc/self/cgroup').read_text().splitlines()
        v2=[s.split('::',1)[1] for s in control if s.startswith('0::')]
        if v2:
            p=Path('/sys/fs/cgroup')/v2[0].lstrip('/')
            out['cgroup_version']=2
            for key,filename in [('limit_bytes','memory.max'),('current_bytes','memory.current'),('peak_bytes','memory.peak')]:
                f=p/filename
                if f.is_file():
                    raw=f.read_text().strip()
                    out[key]=int(raw) if raw.isdecimal() else None
        else:
            v1=[s.split(':',2)[2] for s in control if len(s.split(':',2))==3 and 'memory' in s.split(':',2)[1].split(',')]
            if v1:
                p=Path('/sys/fs/cgroup/memory')/v1[0].lstrip('/')
                out['cgroup_version']=1
                for key,filename in [('limit_bytes','memory.limit_in_bytes'),('current_bytes','memory.usage_in_bytes'),('peak_bytes','memory.max_usage_in_bytes')]:
                    f=p/filename
                    if f.is_file():out[key]=int(f.read_text().strip())
    except (OSError,ValueError):pass
    return out


def proc_mem():
    out={}
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith(('VmRSS:','VmHWM:','VmSize:')):
                k,v=line.split(':',1)
                out[k+'_bytes']=int(v.strip().split()[0])*1024
    except (OSError,ValueError):pass
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prompt',default='भारत में जल संरक्षण के लिए स्थानीय समुदायों ने')
    ap.add_argument('--mode',choices=('greedy','greedy_rep115_norepeat3','topk40_rep115'),default='greedy_rep115_norepeat3')
    ap.add_argument('--max-new-tokens',type=int,default=32)
    ap.add_argument('--threads',type=int,default=16)
    ap.add_argument('--require-cgroup-limit-gib',type=float,default=0,
                    help='Fail rather than claim memory-constrained test unless cgroup limit <= this GiB')
    ap.add_argument('--output',type=Path,default=ROOT/'runs/sutradhar_163_packed_cpu_cli_v1.json')
    args=ap.parse_args()
    assert Path.cwd().resolve()==ROOT,f'Run from {ROOT}'
    assert S157.is_file() and S153.is_file() and PACK.is_file()
    assert 1<=args.max_new_tokens<=128 and 1<=args.threads<=128
    assert 0<=args.require_cgroup_limit_gib<=64
    assert not args.output.exists(), f'Refusing to overwrite existing result: {args.output}'
    before=memory_status()
    allowed_gib=args.require_cgroup_limit_gib
    if allowed_gib:
        ceiling=int(allowed_gib*1024**3)
        if before['limit_bytes'] is None or before['limit_bytes']>ceiling:
            raise RuntimeError(f'NO_ENFORCED_CGROUP_LIMIT: expected <= {ceiling} bytes; detected {before}. '
                               'Use an authorized memory-constrained cgroup, or omit require flag and report unconstrained.')
    print('MEMORY_LIMIT_AT_START',json.dumps(before),flush=True)
    print('COMPACT_STORAGE_SOURCE',PACK,flush=True)
    print('NO_FP32_EXPORT_LOADED',True,flush=True)
    print('NOT_A_PACKED_ARITHMETIC_KERNEL',True,flush=True)
    import torch
    from transformers import AutoTokenizer
    torch.set_grad_enabled(False)
    torch.set_num_threads(min(args.threads,os.cpu_count() or args.threads))
    sys.path.insert(0,str(ROOT/'scripts'))
    loader=load_py(S157,'sutradhar157_for163')
    decoder=load_py(S153,'sutradhar153_for163')
    tok=AutoTokenizer.from_pretrained(str(ROOT/'tokenizer/sutradhar_hf'),local_files_only=True,use_fast=True)
    assert len(tok)==32000 and (tok.bos_token_id,tok.eos_token_id,tok.pad_token_id)==(0,1,2)
    print('LOADING_MODEL',flush=True)
    start=time.perf_counter()
    model=loader.load_model()
    load_time=time.perf_counter()-start
    print('MODEL_LOADED_SEC',round(load_time,3),flush=True)
    result=decoder.decode(model,tok,args.prompt,args.mode,1632026,max_new=args.max_new_tokens)
    after=memory_status()
    p=proc_mem()
    report={
        'timestamp_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'source_packed_artifact':str(PACK),'source_fp32_export_not_loaded':True,
        'packed_arithmetic_kernel':False,'runtime_dense_fp32_reconstruction':True,
        'prompt':args.prompt,'mode':args.mode,'max_new_tokens':args.max_new_tokens,
        'torch_threads':torch.get_num_threads(),'load_seconds':round(load_time,3),
        'generation':result,'cgroup_before':before,'cgroup_after':after,'process_memory':p,
        'requested_gib_ceiling':allowed_gib or None,
        'cgroup_limit_verified':bool(allowed_gib and before['limit_bytes'] is not None and before['limit_bytes']<=int(allowed_gib*1024**3)),
        'actual_consumer_8gb_hardware_verified':False,'training_performed':False,
        'limitations':['Constrained DGX cgroup is not a consumer laptop test',
                       'cgroup peak may include prior jobs or other tasks',
                       'CPU model is reconstructed FP32, not direct packed multiplication',
                       'A single generation prompt is a functional smoke test, not language-quality validation']
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print('GENERATED_CONTINUATION',repr(result['continuation']),flush=True)
    print('TOKENS_PER_SECOND',result['tokens_per_sec'],flush=True)
    print('PROCESS_PEAK_GIB',round(p.get('VmHWM_bytes',0)/1024**3,4),flush=True)
    print('CGROUP_LIMIT_VERIFIED',report['cgroup_limit_verified'],flush=True)
    print('ACTUAL_8GB_CONSUMER_HARDWARE_VERIFIED',False,flush=True)
    print('REPORT',args.output,flush=True)
    print('SUTRADHAR_163_PACKED_CPU_CLI_COMPLETE',flush=True)

if __name__=='__main__':main()
