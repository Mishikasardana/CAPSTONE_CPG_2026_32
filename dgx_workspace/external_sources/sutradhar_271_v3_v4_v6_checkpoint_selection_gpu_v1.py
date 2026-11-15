#!/usr/bin/env python3
"""SUTRADHAR 271 — score only missing V3 on exact Experiment 268 passages.

Reuses existing V4, V6, Qwen 268 per-passage scores; no repeat of expensive
model evaluation. Human ratings are not available, so selection is strictly
provisional with respect to generation and model utility.
"""
from __future__ import annotations
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import unicodedata

ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
OUT=ROOT/'runs/sutradhar_271_v3_v4_v6_checkpoint_selection_gpu_v1'
SOURCE268=ROOT/'external_sources/sutradhar_268_newpassage_matched_bpb_gpu_v1.py'
SOURCE167=ROOT/'external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py'
REF268=ROOT/'runs/sutradhar_268_newpassage_matched_bpb_gpu_v1/report.json'
V3=ROOT/'runs/sutradhar_original_tok_v3_long_5000step_v1/checkpoint_step_72320.pt'
TOK=ROOT/'tokenizer/sutradhar_hf'
SCHEDULE=dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8 << 20),b''):
            h.update(b)
    return h.hexdigest()


def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def import_file(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def main():
    os.umask(0o077)
    assert Path.cwd().resolve()==ROOT,'Run from SUTRADHAR project root'
    assert not OUT.exists(),'Output already exists, refusing overwrite'
    for path in (SOURCE268,SOURCE167,REF268,V3,TOK/'tokenizer.json'):
        assert path.is_file(),f'Missing source: {path}'

    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    assert torch.cuda.is_available(),'GPU required'
    torch.manual_seed(2026)
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    sys.path.insert(0,str(ROOT/'scripts'))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh

    exp268=import_file(SOURCE268,'sutradhar268_for271')
    loader=import_file(SOURCE167,'sutradhar167_for271')
    prior=json.loads(REF268.read_text(encoding='utf-8'))
    assert prior.get('complete') is True,'Experiment 268 report not complete'
    assert prior['num_passages']==60 and prior['passages_per_language']==10
    langs=list(exp268.PASSAGES)
    assert langs==['hi','pa','en','hinglish','roman_hi','roman_pa']
    docs=[(lang,i,unicodedata.normalize('NFC',text))
          for lang,parts in exp268.PASSAGES.items()
          for i,text in enumerate(parts,1)]
    assert len(docs)==60
    digest=hashlib.sha256(json.dumps(docs,ensure_ascii=False,separators=(',',':')).encode('utf-8')).hexdigest()
    assert digest==prior['dataset_sha256'],'Source passages changed since 268'
    assert all(model in prior['results'] for model in ('sutradhar_v6','sutradhar_v4','qwen_2_5_1_5b'))

    tokenizer=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True,use_fast=True)
    assert (len(tokenizer),tokenizer.bos_token_id,tokenizer.eos_token_id)==(32000,0,1)
    before=(V3.stat().st_size,V3.stat().st_mtime_ns)
    info={
        'experiment':271,
        'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'source268_report':str(REF268),
        'source268_report_sha256':sha(REF268),
        'newly_scored_checkpoint':str(V3),
        'newly_scored_step':72320,
        'data_fingerprint_matches_268':True,
        'same_scoring_rule_as_268':True,
        'training_performed':False,
        'checkpoint_modified':False,
        'natural_language_checkpoint_selection_final':False,
        'human_ratings_completed':False,
        'limitations':[
            'Ten hand-authored passages per language; not independent standardized benchmarking.',
            'Passages have related themes and are not statistically independent across language groups.',
            'Different training histories or source exposure may confound checkpoint ranking.',
            'BPB cannot establish fluency or instruction following.',
            'Human-rated generation results from Experiment 269 are not available.',
            'V3 and V4 are full training checkpoints but evaluated under hard LABS schedule.',
            'Do not interpret checkpoint differences as controlled training ablations.',
        ],
        'v3':{},
    }
    OUT.mkdir(parents=True,exist_ok=False)
    atomic(OUT/'progress.json',info)

    print('LOADING_V3_ONLY',V3,flush=True)
    model,_=loader.load_checkpoint(V3,72320,torch,Config,SutradharBitNet,configure_labs_pqh)
    assert configure_labs_pqh(model,**SCHEDULE)==64
    assert sum(p.numel() for p in model.parameters())==1104381952
    model.eval()
    started=time.perf_counter()
    rows=[]
    for lang,i,body in docs:
        suffix=tokenizer.encode(body,add_special_tokens=False)
        assert 2<=len(suffix)<=512
        inp=torch.tensor([[tokenizer.bos_token_id]+suffix[:-1]],device='cuda',dtype=torch.long)
        target=torch.tensor(suffix,device='cuda',dtype=torch.long)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(inp)
        assert tuple(logits.shape)==(1,len(suffix),32000)
        loss=F.cross_entropy(logits.float().reshape(-1,32000),target,reduction='sum')
        nll=float(loss.item())
        assert math.isfinite(nll) and nll>=0
        nbytes=len(body.encode('utf-8'))
        rows.append({'language':lang,'index':i,'utf8_bytes':nbytes,
                     'model_tokens':len(suffix),'nll_nats':nll,
                     'bpb':nll/math.log(2)/nbytes})
        if i==10:
            print('V3_SCORED',lang,'10/10',flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    assert (V3.stat().st_size,V3.stat().st_mtime_ns)==before

    # Compare to saved data, avoiding an unnecessary second run of V4/V6/Qwen.
    for key in ('sutradhar_v6','sutradhar_v4','qwen_2_5_1_5b'):
        old=prior['results'][key]['per_passage']
        assert len(old)==len(rows)==60
        for a,b in zip(rows,old):
            assert (a['language'],a['index'],a['utf8_bytes'])==(b['language'],b['index'],b['utf8_bytes'])

    summary={}
    for lang in langs:
        subset=[r for r in rows if r['language']==lang]
        summary[lang]={
            'documents':len(subset),
            'total_bytes':sum(r['utf8_bytes'] for r in subset),
            'total_tokens':sum(r['model_tokens'] for r in subset),
            'micro_bpb':sum(r['nll_nats'] for r in subset)/math.log(2)/sum(r['utf8_bytes'] for r in subset),
            'macro_document_mean_bpb':statistics.mean(r['bpb'] for r in subset),
        }
        print('V3_BPB',lang,round(summary[lang]['micro_bpb'],6),flush=True)
    info['v3']={'per_passage':rows,'summary':summary,
                'seconds':round(time.perf_counter()-started,2)}

    comparisons={}
    for lang in langs:
        candidate={
            'sutradhar_v3':summary[lang]['micro_bpb'],
            'sutradhar_v4':prior['results']['sutradhar_v4']['summary'][lang]['micro_bpb'],
            'sutradhar_v6':prior['results']['sutradhar_v6']['summary'][lang]['micro_bpb'],
            'qwen_2_5_1_5b':prior['results']['qwen_2_5_1_5b']['summary'][lang]['micro_bpb'],
        }
        winner=min(candidate.items(),key=lambda x:x[1])[0]
        sutradhar_winner=min((k for k in candidate if k.startswith('sutradhar')),
                             key=lambda k:candidate[k])
        samples={
            'sutradhar_v3':rows,
            'sutradhar_v4':prior['results']['sutradhar_v4']['per_passage'],
            'sutradhar_v6':prior['results']['sutradhar_v6']['per_passage'],
        }
        v6_beats={k:sum(a['bpb']<b['bpb']
                        for a,b in zip(samples['sutradhar_v6'],samples[k])
                        if a['language']==b['language']==lang)
                  for k in ('sutradhar_v3','sutradhar_v4')}
        comparisons[lang]={
            'micro_bpb':candidate,
            'best_overall':winner,
            'best_sutradhar':sutradhar_winner,
            'v6_lower_bpb_document_counts_out_of_10':v6_beats,
        }
        print('CHECKPOINT_RANKING',lang,
              'V3',round(candidate['sutradhar_v3'],5),
              'V4',round(candidate['sutradhar_v4'],5),
              'V6',round(candidate['sutradhar_v6'],5),
              'QWEN',round(candidate['qwen_2_5_1_5b'],5),
              'BEST_SUTRADHAR',sutradhar_winner,flush=True)
    info['comparisons']=comparisons
    wins={key:sum(v['best_sutradhar']==key for v in comparisons.values())
          for key in ('sutradhar_v3','sutradhar_v4','sutradhar_v6')}
    info['sutradhar_category_wins']=wins
    if wins['sutradhar_v6']>=4:
        info['provisional_bpb_checkpoint_choice']='sutradhar_v6'
    else:
        info['provisional_bpb_checkpoint_choice']='inconclusive'
    info['checkpoint_modified']=False
    info['complete']=True
    atomic(OUT/'report.json',info)
    print('CHECKPOINT_CATEGORY_WINS',json.dumps(wins),flush=True)
    print('PROVISIONAL_BPB_SELECTION',info['provisional_bpb_checkpoint_choice'],flush=True)
    print('REPORT',OUT/'report.json',flush=True)
    print('SUTRADHAR_271_CHECKPOINT_TRIAD_COMPARISON_COMPLETE',flush=True)

if __name__=='__main__':
    main()
