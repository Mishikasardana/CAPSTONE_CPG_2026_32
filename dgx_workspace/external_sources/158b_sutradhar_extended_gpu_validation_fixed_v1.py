#!/usr/bin/env python3
"""SUTRADHAR 158b: legitimate finite GPU experiment, extended validation.

Read-only step 77420 checkpoint and existing held-out data. Compares frozen
LABS full, threshold-only, and no-LABS schedules on a larger deterministic
sample than Script154. Saves partial progress by schedule. NO TRAINING,
NO DATA CLEARANCE, NO CAUSAL ABLATION, NO claim of independent windows.
Do not loop merely to generate artificial GPU utilization.
"""
from __future__ import annotations

import datetime as dt
import gc
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
OUT=ROOT/'runs/sutradhar_158b_extended_gpu_validation_fixed_v1'
SRC147=ROOT/'external_sources/147_sutradhar_deadline_matched_gpu_evaluation_v1.py'
SRC154=ROOT/'external_sources/154_sutradhar_frozen_labs_sensitivity_v1.py'
CKPT=ROOT/'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt'
TOKENIZER=ROOT/'tokenizer/sutradhar_hf'
SCHEDULES=[
 ('labs_full_checkpoint',dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05)),
 ('labs_threshold_only',dict(threshold_mix=1.0,scale_strength=0.0,soft_fraction=0.0,temperature=0.05)),
 ('bitnet_reference_no_labs',dict(threshold_mix=0.0,scale_strength=0.0,soft_fraction=0.0,temperature=0.05)),
]

def import_py(path,name):
    assert path.is_file(),f'Missing: {path}'
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def write_json_atomic(path,payload):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(payload,f,indent=2,ensure_ascii=False)
        f.write('\n')
        f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def main():
    os.umask(0o077)
    if Path.cwd().resolve()!=ROOT:raise RuntimeError('Run from SUTRADHAR project root')
    if OUT.exists():raise FileExistsError(f'Will not overwrite previous output: {OUT}')
    for p in (SRC147,SRC154,CKPT,TOKENIZER/'tokenizer.json'):
        if not p.is_file():raise FileNotFoundError(p)
    import torch
    from transformers import AutoTokenizer
    assert torch.cuda.is_available(),'CUDA device is required; not a CPU workload'
    sys.path.insert(0,str(ROOT/'scripts'))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    torch.set_grad_enabled(False)
    torch.manual_seed(2026)
    torch.backends.cudnn.benchmark=False
    print('SUTRADHAR_158B_GENUINE_GPU_VALIDATION',torch.cuda.get_device_name(0),flush=True)
    ref=import_py(SRC147,'sutradhar147_for158')
    metrics=import_py(SRC154,'sutradhar154_for158')
    tok=AutoTokenizer.from_pretrained(str(TOKENIZER),local_files_only=True,use_fast=True)
    assert (len(tok),tok.bos_token_id,tok.eos_token_id,tok.pad_token_id)==(32000,0,1,2)
    # Sample more texts than the original 24-window test; deterministic 2026
    # reservoir sampling, same read-only held-out files.
    original_select=ref.select_texts
    def select_more(path,lang=None):
        return original_select(path,lang,capacity=4000)
    ref.select_texts=select_more
    windows=None
    for count in (256,192,128,96,48):
        ref.WINDOWS=count
        try:
            windows,manifest=ref.make_validation(tok)
            print('EXTENDED_WINDOWS_SELECTED',count,'PER_LANGUAGE',flush=True)
            break
        except AssertionError as exc:
            if 'Not enough tokens' not in str(exc):raise
            print('WINDOW_SAMPLE_TOO_LARGE',count,str(exc),flush=True)
    if windows is None:raise RuntimeError('Extended held-out validation data insufficient')
    assert ref.WINDOWS>=48,'Extended benchmark must exceed 24 windows'
    snapshot=CKPT.stat()
    print('LOADING_READ_ONLY_CHECKPOINT',CKPT,flush=True)
    state=torch.load(CKPT,map_location='cpu',mmap=True,weights_only=False)
    assert state['format']=='SUTRADHAR_FP32_INFERENCE_ONLY_V1'
    assert int(state['step'])==77420
    saved_schedule = state.get('labs_pqh_schedule')
    expected_schedule = SCHEDULES[0][1]
    if not isinstance(saved_schedule, dict):
        raise ValueError('Missing or invalid LABS/PQH schedule metadata')
    mismatch = {k: {'saved': saved_schedule.get(k), 'expected': v}
                for k, v in expected_schedule.items() if saved_schedule.get(k) != v}
    extra_keys = sorted(set(saved_schedule) - set(expected_schedule))
    print('CHECKPOINT_LABS_SCHEDULE_EXTRA_KEYS', extra_keys, flush=True)
    if mismatch:
        raise ValueError('Trained schedule core parameters do not match: '
                         + json.dumps(mismatch, sort_keys=True))
    print('CHECKPOINT_LABS_CORE_PARAMETERS_VERIFIED', True, flush=True)
    with torch.device('meta'):
        model=SutradharBitNet(Config(**state['config']))
    model.load_state_dict(state['model'],strict=True,assign=True)
    model=model.to('cuda').eval()
    del state
    gc.collect()
    print('GPU_MODEL_LOADED',sum(p.numel() for p in model.parameters()),flush=True)
    OUT.mkdir(parents=True,exist_ok=False)
    report={'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
            'goal':'extended frozen-checkpoint validation; real GPU computation',
            'training_performed':False,'data_rights_clearance_conferred':False,
            'causal_training_ablation':False,'checkpoint_step':77420,
            'python':platform.python_version(),'torch':torch.__version__,
            'cuda_device':torch.cuda.get_device_name(0),
            'windows_per_language':ref.WINDOWS,'window_length':ref.SEQ,
            'selection_seed':2026,'reservoir_capacity':4000,
            'validation_manifest':manifest,'schedules':{},
            'limitations':[
              'Frozen same checkpoint: not a causal training ablation',
              'Sequential windows packed across texts are not independent document-level units',
              'Held-out train contamination and source rights not comprehensively audited',
              'PQH soft fraction is zero; PQH training effect not tested',
              'Model generation fluency not established by cross-entropy',
              'CUDA BF16 results may differ from FP32 CPU inference',
              'Finite benchmark; not an artificial GPU-utilization keepalive']}
    write_json_atomic(OUT/'progress.json',report)
    try:
        for label,params in SCHEDULES:
            changed=configure_labs_pqh(model,**params)
            assert changed==64,changed
            print('GPU_EVALUATING',label,'WINDOWS',ref.WINDOWS,'PER_LANGUAGE',flush=True)
            torch.cuda.synchronize()
            t=time.perf_counter()
            results=metrics.run_eval(model,windows)
            torch.cuda.synchronize()
            report['schedules'][label]={'settings':params,'validation':results,
                                         'total_eval_sec':round(time.perf_counter()-t,3)}
            write_json_atomic(OUT/'progress.json',report)
            print('GPU_SCHEDULE_COMPLETE',label,flush=True)
        full=report['schedules']['labs_full_checkpoint']['validation']
        for label,entry in report['schedules'].items():
            entry['delta_ce_vs_full']={lang:round(entry['validation'][lang]['mean_cross_entropy']-
                                                   full[lang]['mean_cross_entropy'],7)
                                       for lang in full}
            print('GPU_CE_DELTA_VS_FULL',label,json.dumps(entry['delta_ce_vs_full']),flush=True)
        report['cuda_peak_allocated_gib']=round(torch.cuda.max_memory_allocated()/1024**3,3)
        new=CKPT.stat()
        report['checkpoint_unchanged']=all(getattr(snapshot,k)==getattr(new,k)
                                           for k in ('st_size','st_mtime_ns','st_ino'))
        assert report['checkpoint_unchanged']
        write_json_atomic(OUT/'report.json',report)
        lines=['# SUTRADHAR 158 — Extended frozen-checkpoint GPU validation','',
               '**Not a causal training ablation, not a dataset-rights clearance.**','',
               f'Windows/language: {ref.WINDOWS}; 256 input tokens/window.','',
               '| Schedule | Hindi CE | Punjabi CE | Hinglish CE | English CE |',
               '|---|---:|---:|---:|---:|']
        for label,entry in report['schedules'].items():
            v=entry['validation']
            lines.append('| '+label+' | '+' | '.join(str(v[l]['mean_cross_entropy'])
                         for l in ('hi','pa','hinglish','en'))+' |')
        lines+=['','## Limitations',*['- '+x for x in report['limitations']]]
        (OUT/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print('REPORT',OUT/'report.json',flush=True)
        print('SUTRADHAR_158B_EXTENDED_GPU_VALIDATION_COMPLETE',flush=True)
    except BaseException:
        write_json_atomic(OUT/'progress.json',report)
        raise

if __name__=='__main__':main()
