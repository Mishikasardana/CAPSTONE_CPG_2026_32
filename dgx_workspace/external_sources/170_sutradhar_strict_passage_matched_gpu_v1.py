#!/usr/bin/env python3
"""SUTRADHAR 170: matched V4/V6 and frozen LABS tests on Script169 passage-filtered windows.

Read-only GPU evaluation; not a causal training ablation or independent-document benchmark.
"""
from __future__ import annotations
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SOURCE=ROOT/'runs/sutradhar_169_strict_passage_filtered_v1'
ORIGINAL=ROOT/'runs/sutradhar_166_eval_provenance_clean_exact_v1/evaluation_tokens_PRIVATE.pt'
OUT=ROOT/'runs/sutradhar_170_strict_passage_matched_gpu_v1'
REF167=ROOT/'external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py'
REF154=ROOT/'external_sources/154_sutradhar_frozen_labs_sensitivity_v1.py'
V6=ROOT/'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt'
V4=ROOT/'runs/sutradhar_119_v4_experimental_100step_v1/checkpoint_step_72420.pt'
LANGS=('hi','pa','hinglish','en')
FULL=dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05)
THRESHOLD=dict(threshold_mix=1.0,scale_strength=0.0,soft_fraction=0.0,temperature=0.05)
NO_LABS=dict(threshold_mix=0.0,scale_strength=0.0,soft_fraction=0.0,temperature=0.05)


def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def import_mod(p,name):
    s=importlib.util.spec_from_file_location(name,p)
    if not s or not s.loader:raise RuntimeError('Import unavailable '+str(p))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m


def atomic_json(path,obj):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def main():
    if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run from SUTRADHAR project root')
    if OUT.exists():raise FileExistsError('Existing report directory refused: '+str(OUT))
    inputs=(SOURCE/'report.json',SOURCE/'evaluation_tokens_PRIVATE.pt',
            SOURCE/'retained_indices_PRIVATE.json',ORIGINAL,REF167,REF154,V4,V6)
    for p in inputs:
        if not p.is_file():raise FileNotFoundError(p)
    os.umask(0o077)
    import torch
    import numpy as np
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
    torch.manual_seed(2026)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark=False
    sys.path.insert(0,str(ROOT/'scripts'))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    reader=import_mod(REF167,'sutradhar167_for170')
    evaluator=import_mod(REF154,'sutradhar154_for170')
    meta=json.loads((SOURCE/'report.json').read_text(encoding='utf-8'))
    if meta.get('source168_reproduced_exactly') is not True:raise AssertionError('Script169 exact reproduction not verified')
    if sha256(SOURCE/'evaluation_tokens_PRIVATE.pt')!=meta['private_tensor_sha256']:
        raise AssertionError('Strict passage-filtered tokens modified')
    if sha256(SOURCE/'retained_indices_PRIVATE.json')!=meta['private_indices_sha256']:
        raise AssertionError('Private indices modified')
    indices=json.loads((SOURCE/'retained_indices_PRIVATE.json').read_text(encoding='utf-8'))
    windows=torch.load(SOURCE/'evaluation_tokens_PRIVATE.pt',map_location='cpu',weights_only=True)
    orig=torch.load(ORIGINAL,map_location='cpu',weights_only=True)
    if set(windows)!=set(LANGS) or set(orig)!=set(LANGS):raise AssertionError('Unexpected languages')
    counts={'hi':224,'pa':235,'hinglish':256,'en':256}
    for lang in LANGS:
        vals=indices[lang]
        if len(vals)!=counts[lang] or vals!=sorted(set(vals)) or any(not 0<=v<256 for v in vals):
            raise AssertionError('Incorrect retained window index set '+lang)
        t=windows[lang]
        if tuple(t.shape)!=(counts[lang],257):raise AssertionError('Incorrect data dimensions '+lang)
        if not torch.equal(t,orig[lang].index_select(0,torch.tensor(vals,dtype=torch.long))):
            raise AssertionError('Retained windows not an exact subset '+lang)
        if reader.tensor_sha(t)!=meta['retained'][lang]['tensor_sha256']:
            raise AssertionError('Token tensor fingerprint mismatch '+lang)
        print('STRICT_GPU_INPUT_VERIFIED',lang,'WINDOWS',len(vals),'EXCLUDED',256-len(vals),flush=True)
    snapshots={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in (V4,V6,SOURCE/'evaluation_tokens_PRIVATE.pt')}
    OUT.mkdir(parents=True,exist_ok=False)
    result={'script':'170_sutradhar_strict_passage_matched_gpu_v1',
            'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
            'source169':str(SOURCE/'report.json'),
            'evaluation_windows_per_language':counts,
            'eval_screened_for_exact_training_passages_tokens':[16,32],
            'evaluation_source_verified':True,
            'checkpoint_weights_unchanged':None,'training_performed':False,
            'training_approved':False,'causal_training_ablation':False,
            'gpu_device':torch.cuda.get_device_name(0),'results':{},
            'limitations':['Exact passage matches can be boilerplate rather than actual contamination',
              'No semantic, paraphrase or shorter-than-16-token leakage clearance',
              'Filtering changes evaluation composition; results are not directly comparable with unfiltered CE',
              'Packed windows may mix documents and do not support independent document-level confidence intervals',
              'Changing frozen inference LABS settings is not a matched train-time ablation',
              'PQH soft_fraction zero; no independent PQH training effect measured',
              'External model baselines and true human fluency remain unverified']}
    atomic_json(OUT/'progress.json',result)
    plans=(('v6_77420',V6,77420,(('labs_full_checkpoint',FULL),('labs_threshold_only',THRESHOLD),('bitnet_reference_no_labs',NO_LABS))),
           ('v4_72420',V4,72420,(('labs_full_checkpoint',FULL),)))
    for modelname,path,step,variants in plans:
        model,_=reader.load_checkpoint(path,step,torch,Config,SutradharBitNet,configure_labs_pqh)
        for label,params in variants:
            if configure_labs_pqh(model,**params)!=64:raise AssertionError('Incorrect LABS layer count')
            key=modelname+'__'+label
            print('GPU_EVALUATING_STRICT',key,flush=True)
            torch.cuda.synchronize()
            ts=time.perf_counter()
            evaluated=evaluator.run_eval(model,windows)
            torch.cuda.synchronize()
            result['results'][key]={'step':step,'frozen_settings':params,
                                    'validation':evaluated,'elapsed_sec':round(time.perf_counter()-ts,3)}
            atomic_json(OUT/'progress.json',result)
            print('STRICT_GPU_RESULT_READY',key,flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    full=result['results']['v6_77420__labs_full_checkpoint']['validation']
    deltas={}
    for other in ('v6_77420__labs_threshold_only','v6_77420__bitnet_reference_no_labs','v4_72420__labs_full_checkpoint'):
        delta={}
        for lang in LANGS:
            a=result['results'][other]['validation'][lang]
            b=full[lang]
            x=a['per_window_ce'];y=b['per_window_ce']
            if len(x)!=len(y) or len(x)!=counts[lang]:raise AssertionError('Mismatched window losses')
            d=[u-v for u,v in zip(x,y)]
            delta[lang]={'alt_minus_v6_full_mean_ce':round(statistics.mean(d),8),
                         'fraction_windows_v6_full_lower_ce':round(sum(v>0 for v in d)/len(d),6),
                         'n_paired_windows':len(d)}
        deltas[other]=delta
        print('STRICT_CE_DELTA',other,json.dumps(delta),flush=True)
    result['paired_comparison']=deltas
    result['cuda_max_allocated_gib']=round(torch.cuda.max_memory_allocated()/1024**3,3)
    for p in (V4,V6,SOURCE/'evaluation_tokens_PRIVATE.pt'):
        if (p.stat().st_size,p.stat().st_mtime_ns)!=snapshots[str(p)]:
            raise AssertionError('Read-only input changed '+str(p))
    result['checkpoint_weights_unchanged']=True
    atomic_json(OUT/'report.json',result)
    lines=['# SUTRADHAR 170 — Strict exact-passage-filtered matched GPU evaluation','',
       '**Not fully contamination-free, not a causal training ablation.**','',
       '| Checkpoint / setting | Hindi CE | Punjabi CE | Hinglish CE | English CE |',
       '|---|---:|---:|---:|---:|']
    for label,data in result['results'].items():
        lines.append('| '+label+' | '+' | '.join(f"{data['validation'][lang]['mean_cross_entropy']:.6f}" for lang in LANGS)+' |')
    lines.extend(['','## Retained windows',*[f'- {l}: {counts[l]}/256 retained' for l in LANGS],
                  '','## Limitations',*[f'- {s}' for s in result['limitations']]])
    (OUT/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT',OUT/'report.json',flush=True)
    print('SUTRADHAR_170_STRICT_PASSAGE_GPU_EVAL_COMPLETE',flush=True)

if __name__=='__main__':main()
