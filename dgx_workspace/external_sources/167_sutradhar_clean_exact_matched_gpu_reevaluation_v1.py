#!/usr/bin/env python3
"""SUTRADHAR 167: V4/V6 and frozen LABS comparisons on Script166 train-exact-filtered eval.

NO training. NO Phase 2 data access. No claims of near-duplicate/passage clearance,
source-rights approval, or independent causal architecture effects.
"""
from __future__ import annotations
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SOURCE=ROOT/'runs/sutradhar_166_eval_provenance_clean_exact_v1'
OUT=ROOT/'runs/sutradhar_167_clean_exact_gpu_reevaluation_v1'
REF154=ROOT/'external_sources/154_sutradhar_frozen_labs_sensitivity_v1.py'
OLD160=ROOT/'runs/sutradhar_160_extended_matched_v4_v6_gpu_v1/report.json'
V6=ROOT/'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt'
V4=ROOT/'runs/sutradhar_119_v4_experimental_100step_v1/checkpoint_step_72420.pt'
FULL=dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05)
THRESHOLD=dict(threshold_mix=1.0,scale_strength=0.0,soft_fraction=0.0,temperature=0.05)
NO_LABS=dict(threshold_mix=0.0,scale_strength=0.0,soft_fraction=0.0,temperature=0.05)
LANGS=('hi','pa','hinglish','en')


def import_py(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    if not spec or not spec.loader:raise RuntimeError('Missing import '+str(path))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atomic_write(path,obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def tensor_sha(t):
    import numpy as np
    return hashlib.sha256(t.contiguous().numpy().astype(np.int64,copy=False).tobytes()).hexdigest()


def load_checkpoint(path,step,torch,Config,SutradharBitNet,configure_labs_pqh):
    before=path.stat()
    print('READONLY_MODEL_LOADING',path,flush=True)
    state=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    assert int(state['step'])==step
    if not all(state['labs_pqh_schedule'].get(k)==v for k,v in FULL.items()):
        raise AssertionError('Checkpoint LABS schedule does not match expected training config')
    assert int(state['config']['vocab_size'])==32000
    with torch.device('meta'):
        model=SutradharBitNet(Config(**state['config']))
    model.load_state_dict(state['model'],strict=True,assign=True)
    model=model.to('cuda').eval()
    model.requires_grad_(False)
    del state
    gc.collect()
    assert configure_labs_pqh(model,**FULL)==64
    return model,before


def main():
    if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run from SUTRADHAR project root')
    if OUT.exists():raise FileExistsError('Refusing overwrite '+str(OUT))
    for p in (SOURCE/'report.json',SOURCE/'evaluation_tokens_PRIVATE.pt',REF154,OLD160,V6,V4):
        if not p.is_file():raise FileNotFoundError(p)
    os.umask(0o077)
    import torch
    assert torch.cuda.is_available(),'CUDA required for GPU re-evaluation'
    torch.manual_seed(2026)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark=False
    import numpy as np
    sys.path.insert(0,str(ROOT/'scripts'))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    evaluate=import_py(REF154,'sutradhar154_for167')
    provenance=json.loads((SOURCE/'report.json').read_text(encoding='utf-8'))
    old=json.loads(OLD160.read_text(encoding='utf-8'))
    assert provenance['all_four_languages_ready'] is True, 'Script166 did not prepare all four languages'
    tensor_file=SOURCE/'evaluation_tokens_PRIVATE.pt'
    h=hashlib.sha256()
    with tensor_file.open('rb') as f:
        for buf in iter(lambda:f.read(8*1024*1024),b''):h.update(buf)
    assert h.hexdigest()==provenance['evaluation_tokens_sha256'],'Private validation tokens changed'
    windows=torch.load(tensor_file,map_location='cpu',weights_only=True)
    assert set(windows)==set(LANGS)
    for lang,t in windows.items():
        assert t.ndim==2 and t.shape[1]==257 and t.shape[0]>=48 and t.shape[0]<=256
        assert int(t.min())>=0 and int(t.max())<32000
        expected=provenance['filtered_eval'][lang]['tensor_sha256']
        assert tensor_sha(t)==expected,f'Modified validation token windows: {lang}'
        if lang in ('hi','pa'):
            assert provenance['filtered_eval'][lang]['windows_with_any_exact_train_derived_target']==0
        else:
            assert expected==old['validation_tensor_sha256'][lang]
        print('CLEAN_EVAL_INPUT_VERIFIED',lang,'WINDOWS',t.shape[0],flush=True)
    snapshots={str(p):(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino) for p in (V4,V6,tensor_file)}
    OUT.mkdir(parents=True,exist_ok=False)
    result={'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
            'evaluation':'train-full-text-exact-filtered Hindi/Punjabi; original clean-exact pilots for other languages',
            'source166':str(SOURCE/'report.json'),'window_shapes':{lang:list(t.shape) for lang,t in windows.items()},
            'window_sha256':{lang:tensor_sha(t) for lang,t in windows.items()},
            'training_performed':False,'training_approved':False,
            'causal_training_ablation':False,'original_checkpoint_weights_untouched':None,
            'device':torch.cuda.get_device_name(0),'experimental_results':{},
            'limitations':[
              'Train contamination screening is normalized exact full-text only.',
              'No near-duplicate, passage-level, semantic, or source-rights clearance.',
              'Token windows are sequential chunks across possibly multiple documents; not independent units.',
              'Frozen LABS comparison is inference sensitivity, not causal training ablation.',
              'V4 vs V6 differs in checkpoint step and historical training exposure.',
              'PQH soft_fraction=0, training contribution untested.',
              'Lower cross entropy does not demonstrate reliable human fluency.',
              'Validation token IDs are private; do not distribute or publish.'
            ]}
    atomic_write(OUT/'progress.json',result)
    for modelname,path,step,variants in (
      ('v6_77420',V6,77420,(('labs_full_checkpoint',FULL),('labs_threshold_only',THRESHOLD),('bitnet_reference_no_labs',NO_LABS))),
      ('v4_72420',V4,72420,(('labs_full_checkpoint',FULL),)),
    ):
        model,_=load_checkpoint(path,step,torch,Config,SutradharBitNet,configure_labs_pqh)
        for label,params in variants:
            assert configure_labs_pqh(model,**params)==64
            key=modelname+'__'+label
            print('GPU_EVALUATING_CLEAN_EXACT',key,flush=True)
            torch.cuda.synchronize()
            start=time.perf_counter()
            ev=evaluate.run_eval(model,windows)
            torch.cuda.synchronize()
            result['experimental_results'][key]={
                'checkpoint_step':step,'frozen_settings':params,'validation':ev,
                'elapsed_sec':round(time.perf_counter()-start,3)}
            atomic_write(OUT/'progress.json',result)
            print('CLEAN_GPU_RESULT_READY',key,flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    baseline=result['experimental_results']['v6_77420__labs_full_checkpoint']['validation']
    comparison={}
    for label in ('v6_77420__labs_threshold_only','v6_77420__bitnet_reference_no_labs','v4_72420__labs_full_checkpoint'):
        rows=result['experimental_results'][label]['validation']
        comparison[label]={lang:round(rows[lang]['mean_cross_entropy']-baseline[lang]['mean_cross_entropy'],8) for lang in LANGS}
        print('CLEAN_CE_DELTA_ALT_MINUS_V6_FULL',label,json.dumps(comparison[label]),flush=True)
    result['comparison_delta_ce_vs_v6_full']=comparison
    result['source166_all_four_ready']=True
    result['cuda_peak_allocated_gib']=round(torch.cuda.max_memory_allocated()/1024**3,3)
    for p in (V4,V6,tensor_file):
        if snapshots[str(p)]!=(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino):
            raise AssertionError('Read-only input changed unexpectedly: '+str(p))
    result['original_checkpoint_weights_untouched']=True
    atomic_write(OUT/'report.json',result)
    lines=['# SUTRADHAR 167 — Train-exact-filtered multilingual GPU validation','',
       '**Read-only, not a causal training ablation, not a complete contamination clearance.**','',
       '| Checkpoint/setting | Hindi CE | Punjabi CE | Hinglish CE | English CE |','|---|---:|---:|---:|---:|']
    for label,record in result['experimental_results'].items():
        v=record['validation']
        lines.append('| '+label+' | '+' | '.join(f"{v[lang]['mean_cross_entropy']:.6f}" for lang in LANGS)+' |')
    lines += ['','## Evaluation sizes',*[f"- {lang}: {windows[lang].shape[0]} packed 256-target-token windows" for lang in LANGS],
       '','## Critical limitations',*[f'- {s}' for s in result['limitations']]]
    (OUT/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT',OUT/'report.json',flush=True)
    print('SUTRADHAR_167_CLEAN_EXACT_GPU_REEVALUATION_COMPLETE',flush=True)

if __name__=='__main__':main()
