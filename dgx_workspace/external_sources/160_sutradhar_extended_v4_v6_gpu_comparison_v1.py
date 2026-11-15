#!/usr/bin/env python3
"""SUTRADHAR 160: matched V4/V6 expanded held-out GPU evaluation.

Both existing checkpoints are read-only. 256 identical packed 256-token windows
per language. This tests checkpoint evolution, NOT causal LABS/PQH ablation:
V4 and V6 differ in training step/data exposure as well as potentially schedule.
In particular Phase 2 remains NOT approved for further training or distribution.
No new training, no rights assertion, and no synthetic GPU keepalive.
"""
from __future__ import annotations
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
OUT=ROOT/'runs/sutradhar_160_extended_matched_v4_v6_gpu_v1'
REF147=ROOT/'external_sources/147_sutradhar_deadline_matched_gpu_evaluation_v1.py'
EVAL154=ROOT/'external_sources/154_sutradhar_frozen_labs_sensitivity_v1.py'
SENS158=ROOT/'runs/sutradhar_158b_extended_gpu_validation_fixed_v1/report.json'
CKPTS={
 'v6_77420': (ROOT/'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt',77420),
 'v4_72420': (ROOT/'runs/sutradhar_119_v4_experimental_100step_v1/checkpoint_step_72420.pt',72420),
}
LABS=dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05)
LANGS=('hi','pa','hinglish','en')

def load_py(path,name):
    if not path.is_file(): raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,path)
    if not spec or not spec.loader:raise RuntimeError('Bad module: '+str(path))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def safe_json(path,obj):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def block_band(delta, block=16, bootstrap=2500, seed=20261101):
    n=len(delta);r=random.Random(seed);b=[]
    for _ in range(bootstrap):
        samples=[]
        for _ in range(math.ceil(n/block)):
            start=r.randrange(n)
            samples.extend(delta[(start+j)%n] for j in range(block))
        b.append(statistics.mean(samples[:n]))
    b.sort()
    return [round(b[int(0.025*(bootstrap-1))],8),round(b[int(0.975*(bootstrap-1))],8)]

def load_model(path,step,torch,Config,SutradharBitNet,configure_labs_pqh):
    print('READ_ONLY_CHECKPOINT_LOADING',path,flush=True)
    st=torch.load(path,map_location='cpu',mmap=True,weights_only=False) # trusted local checkpoint
    assert int(st['step'])==step
    assert int(st['config']['vocab_size'])==32000
    assert all(st['labs_pqh_schedule'].get(k)==v for k,v in LABS.items())
    with torch.device('meta'):
        model=SutradharBitNet(Config(**st['config']))
    model.load_state_dict(st['model'],strict=True,assign=True)
    model=model.to('cuda').eval()
    assert configure_labs_pqh(model,**LABS)==64
    model.requires_grad_(False)
    del st
    gc.collect()
    return model

def main():
    if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run from root: '+str(ROOT))
    if OUT.exists():raise FileExistsError('Will not overwrite '+str(OUT))
    for p in [REF147,EVAL154,SENS158,ROOT/'tokenizer/sutradhar_hf/tokenizer.json']+[x[0] for x in CKPTS.values()]:
        if not p.is_file():raise FileNotFoundError(p)
    import torch
    from transformers import AutoTokenizer
    assert torch.cuda.is_available(),'GPU required: run on DGX CUDA'
    sys.path.insert(0,str(ROOT/'scripts'))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    torch.set_grad_enabled(False)
    torch.manual_seed(2026)
    torch.backends.cudnn.benchmark=False
    old=json.loads(SENS158.read_text(encoding='utf-8'))
    assert old['windows_per_language']==256 and old['window_length']==256
    reference=load_py(REF147,'sutradhar147_for160')
    metrics=load_py(EVAL154,'sutradhar154_for160')
    tok=AutoTokenizer.from_pretrained(str(ROOT/'tokenizer/sutradhar_hf'),local_files_only=True,use_fast=True)
    assert (len(tok),tok.bos_token_id,tok.eos_token_id,tok.pad_token_id)==(32000,0,1,2)
    original_selector=reference.select_texts
    def extended_selector(path,lang=None):
        return original_selector(path,lang,capacity=4000)
    reference.select_texts=extended_selector
    reference.WINDOWS=256
    windows,manifest=reference.make_validation(tok)
    if manifest!=old['validation_manifest']:
        raise AssertionError('Validation manifest differs from 158b. Stop; do not compare different samples.')
    hashes={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in windows.items()}
    snapshots={k:(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino) for k,(p,_) in CKPTS.items()}
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=False)
    report={
        'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'purpose':'Matched extended 256-window per-language comparison of existing V4 and V6 checkpoints',
        'device':torch.cuda.get_device_name(0),'torch':torch.__version__,
        'python':platform.python_version(),'windows_per_language':256,'window_length':256,
        'selection_seed':2026,'reservoir_capacity':4000,
        'validation_manifest':manifest,'validation_tensor_sha256':hashes,
        'frozen_inference_parameters':LABS,'training_performed':False,
        'dataset_rights_clearance_conferred':False,'causal_architecture_ablation':False,
        'checkpoints':{},
        'limitations':[
          'Checkpoint evolution comparison; V4 and V6 differ in training steps and possibly data exposure',
          'Cannot isolate the causal training contribution of LABS or PQH',
          'Consecutive windows packed across texts are not independent document-level samples',
          'Block-bootstrap uncertainty band only exploratory, not document-level confidence interval',
          'Held-out contamination/source rights incompletely audited',
          'V6 previous 5000-step continuation used provisional experimental permission; no new training performed',
          'Cross entropy is not human fluency or factuality',
        ]}
    safe_json(OUT/'progress.json',report)
    for idx,(name,(path,step)) in enumerate(CKPTS.items()):
        print('GPU_MODEL_EVALUATION',name,'STEP',step,flush=True)
        model=load_model(path,step,torch,Config,SutradharBitNet,configure_labs_pqh)
        torch.cuda.synchronize()
        started=time.perf_counter()
        val=metrics.run_eval(model,windows)
        torch.cuda.synchronize()
        report['checkpoints'][name]={
            'step':step,'source_path':str(path),'validation':val,
            'elapsed_gpu_eval_s':round(time.perf_counter()-started,3)}
        safe_json(OUT/'progress.json',report)
        print('V4_V6_CHECKPOINT_COMPLETE',name,flush=True)
        del model
        gc.collect();torch.cuda.empty_cache()
        if name=='v6_77420':
            archived=old['schedules']['labs_full_checkpoint']['validation']
            for lang in LANGS:
                curr=val[lang]['per_window_ce']
                prev=archived[lang]['per_window_ce']
                assert len(curr)==len(prev)==256
                maxerr=max(abs(float(a)-float(b)) for a,b in zip(curr,prev))
                print('REPRODUCED_158B_V6',lang,'MAX_PER_WINDOW_ERROR',maxerr,flush=True)
                if maxerr>0.001:
                    raise AssertionError(f'V6 validation differs from 158b on {lang}: {maxerr}. Check window sources.')
    v4=report['checkpoints']['v4_72420']['validation']
    v6=report['checkpoints']['v6_77420']['validation']
    paired={}
    for i,lang in enumerate(LANGS):
        arr4=[float(x) for x in v4[lang]['per_window_ce']]
        arr6=[float(x) for x in v6[lang]['per_window_ce']]
        dif=[b-a for a,b in zip(arr4,arr6)] # v6 minus v4, negative means improvement
        assert len(dif)==256
        paired[lang]={
            'v4_mean_ce':v4[lang]['mean_cross_entropy'],
            'v6_mean_ce':v6[lang]['mean_cross_entropy'],
            'v6_minus_v4_mean_ce':round(statistics.mean(dif),8),
            'fraction_windows_v6_lower_ce':round(sum(d<0 for d in dif)/256,6),
            'exploratory_circular_block16_band':block_band(dif,16,2500,20261101+i),
            'n_windows':256}
        print('PAIRED_V6_MINUS_V4',lang,json.dumps(paired[lang]),flush=True)
    report['paired_comparison']=paired
    report['cuda_peak_allocated_gib']=round(torch.cuda.max_memory_allocated()/1024**3,3)
    for name,(p,step) in CKPTS.items():
        if snapshots[name]!=(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino):
            raise AssertionError('Checkpoint changed: '+name)
    report['checkpoint_files_unchanged']=True
    safe_json(OUT/'report.json',report)
    lines=['# SUTRADHAR 160 — Extended matched V4 / V6 evaluation','',
           '**Not a causal architecture ablation. No new training performed.**','',
           '256 packed token windows per language, 256 prediction tokens/window.','',
           '| Language | V4 CE | V6 CE | V6 − V4 CE (negative is better) | V6 lower-loss windows |',
           '|---|---:|---:|---:|---:|']
    for lang,r in paired.items():
        lines.append(f"| {lang} | {r['v4_mean_ce']:.6f} | {r['v6_mean_ce']:.6f} | "
                     f"{r['v6_minus_v4_mean_ce']:+.6f} | {r['fraction_windows_v6_lower_ce']:.1%} |")
    lines+=['','## Scientific limitations',*[f'- {x}' for x in report['limitations']]]
    (OUT/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT',OUT/'report.json',flush=True)
    print('SUTRADHAR_160_EXTENDED_V4_V6_EVAL_COMPLETE',flush=True)

if __name__=='__main__':main()
