#!/usr/bin/env python3
"""SUTRADHAR Script 153: deterministic, read-only CPU generation/decoding audit.

Starts from the verified FP32 inference-only checkpoint. Uses Script 152's
in-place, frozen inference cache. Does not save modified weights or train.
Evaluates 12 fixed prompts x 3 decoding modes. Produces per-example outputs,
aggregated quantitative repetition/throughput metrics, and a HUMAN scoring CSV.

This DOES NOT demonstrate fluent generation, packed ternary kernels, or an
8-GiB consumer-device deployment. Requires Scripts 151 and 152 on DGX.
"""
from __future__ import annotations
import csv
import datetime
import gc
import hashlib
import importlib.util
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SRC=ROOT/'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt'
HELPER=ROOT/'external_sources/152_sutradhar_inplace_cache_cpu_generation_v1.py'
OUT=ROOT/'runs/sutradhar_153_cpu_generation_quality_v1'
SCHEDULE={'threshold_mix':1.0,'scale_strength':0.10,'soft_fraction':0.0,'temperature':0.05}
MAX_NEW=32
SEED=2026
PROMPTS={
    'hi_science': ('hi','पानी का संरक्षण आवश्यक है क्योंकि'),
    'hi_health': ('hi','स्वस्थ जीवन के लिए नियमित व्यायाम'),
    'hi_travel': ('hi','रेलवे स्टेशन पहुँचने के बाद यात्रियों ने'),
    'pa_culture': ('pa','ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਦੀ ਸੰਭਾਲ ਲਈ'),
    'pa_school': ('pa','ਅੱਜ ਸਕੂਲ ਵਿੱਚ ਬੱਚਿਆਂ ਨੇ'),
    'pa_agriculture': ('pa','ਕਿਸਾਨਾਂ ਲਈ ਪਾਣੀ ਦੀ ਬਚਤ'),
    'en_science': ('en','The experiment showed that the results'),
    'en_daily': ('en','After arriving at the railway station,'),
    'en_explanation': ('en','Renewable energy can benefit communities by'),
    'hinglish_campus': ('hinglish','Kal college ke baad humne'),
    'hinglish_travel': ('hinglish','Aaj train late thi isliye'),
    'roman_pa_daily': ('roman_pa','Kal pind vich asi sare'),
}
MODES=['greedy','greedy_rep115_norepeat3','topk40_rep115']


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


def import_helper(path,modname):
    spec=importlib.util.spec_from_file_location(modname, path)
    assert spec and spec.loader
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def repeat3(ids):
    if len(ids)<3: return 0.0
    tris=[tuple(ids[i:i+3]) for i in range(len(ids)-2)]
    return (len(tris)-len(set(tris)))/len(tris)


def repetition_penalty(logits, previously_generated, penalty):
    import torch
    if previously_generated:
        indices=torch.tensor(sorted(set(previously_generated)),device=logits.device,dtype=torch.long)
        vals=logits[:, indices]
        logits[:, indices]=torch.where(vals < 0, vals * penalty, vals / penalty)
    return logits


def block_repeated_ngrams(logits, prefix, n=3):
    # Explicitly prevent producing any repeated ngram in generated continuation.
    # Tokenization-level constraint, does not guarantee semantic quality.
    if len(prefix)<n-1: return logits
    last=tuple(prefix[-(n-1):])
    blocked=set()
    for i in range(len(prefix)-n+1):
        if tuple(prefix[i:i+n-1])==last:
            blocked.add(prefix[i+n-1])
    for token in blocked:
        logits[0, token]=-float('inf')
    return logits


def decode(model,tok,prompt,mode,seed,max_new=MAX_NEW):
    import torch
    pids=tok.encode(prompt,add_special_tokens=False)
    assert 1<=len(pids)<=64 and max(pids)<32000
    # Model context limit from original training pipeline is 256 tokens.
    assert len(pids)+max_new<=256
    sequence=torch.tensor([pids],dtype=torch.long)
    rng=torch.Generator(device='cpu').manual_seed(seed)
    emitted=[]; ended=False; passes=0
    start=time.perf_counter()
    for _ in range(max_new):
        with torch.inference_mode():
            raw_logits=model(sequence)[:,-1,:].float()
        # Clone outside inference_mode: decoding penalties modify logits in place.
        logits=raw_logits.clone()
        passes+=1
        assert logits.shape==(1,32000) and bool(torch.isfinite(logits).all().item())
        if mode=='greedy':
            token=int(logits.argmax(-1).item())
        elif mode=='greedy_rep115_norepeat3':
            logits=repetition_penalty(logits,emitted,1.15)
            logits=block_repeated_ngrams(logits,emitted,n=3)
            token=int(logits.argmax(-1).item())
        elif mode=='topk40_rep115':
            logits=repetition_penalty(logits,emitted,1.15)
            values,candidates=torch.topk(logits / 0.8,40,dim=-1)
            probabilities=torch.softmax(values,dim=-1)
            assert bool(torch.isfinite(probabilities).all().item())
            sample=torch.multinomial(probabilities,num_samples=1,generator=rng)
            token=int(candidates.gather(1,sample).item())
        else:
            raise ValueError(mode)
        if token==tok.eos_token_id:
            ended=True; break
        assert 0<=token<32000
        emitted.append(token)
        sequence=torch.cat((sequence,sequence.new_tensor([[token]])),dim=1)
    elapsed=time.perf_counter()-start
    return {'continuation':tok.decode(emitted,skip_special_tokens=True),
            'generated_tokens':len(emitted),'forward_passes':passes,
            'elapsed_sec':round(elapsed,4),
            'tokens_per_sec':round(len(emitted)/elapsed,4),
            'ended_by_eos':ended,'repeat3_rate':round(repeat3(emitted),5),
            'seed':seed,'prompt_tokens':len(pids),
            'continuation_token_ids_sha256':hashlib.sha256(json.dumps(emitted).encode()).hexdigest()}


def main():
    assert Path.cwd().resolve()==ROOT, f'Run from {ROOT}'
    assert SRC.is_file() and HELPER.is_file(), 'Need verified export and Script 152'
    assert not OUT.exists(), f'Output exists, refusing overwrite: {OUT}'
    os.umask(0o077)
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0,str(ROOT/'scripts'))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    helper=import_helper(HELPER,'sutradhar152helpers')
    subhelpers=helper.load_script151()
    cores=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    threads=min(16,cores)
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    print('DEVICE cpu','TORCH',torch.__version__,'THREADS',threads,flush=True)
    stat0=SRC.stat()
    print('SOURCE_CHECKPOINT',SRC,'BYTES',stat0.st_size,flush=True)
    tok=AutoTokenizer.from_pretrained(str(ROOT/'tokenizer/sutradhar_hf'),local_files_only=True,use_fast=True)
    assert len(tok)==32000 and (tok.bos_token_id,tok.eos_token_id,tok.pad_token_id)==(0,1,2)
    data=torch.load(SRC,map_location='cpu',mmap=False,weights_only=False)
    assert data.get('format')=='SUTRADHAR_FP32_INFERENCE_ONLY_V1'
    assert int(data['step'])==77420
    assert all(data['labs_pqh_schedule'].get(k)==v for k,v in SCHEDULE.items())
    with torch.device('meta'):
        model=SutradharBitNet(Config(**data['config']))
    model.load_state_dict(data['model'],strict=True,assign=True)
    model.eval()
    assert configure_labs_pqh(model,**SCHEDULE)==64
    del data
    gc.collect()
    print('MODEL_LOADED',sum(p.numel() for p in model.parameters()),flush=True)

    # Verify that the optimized inference path produces exactly the same logits
    # on four short language prefixes before generating any results.
    references={}
    for key in ('hi_science','pa_school','en_science','hinglish_campus'):
        text=PROMPTS[key][1]
        ids=torch.tensor([tok.encode(text,add_special_tokens=False)],dtype=torch.long)
        with torch.inference_mode():
            references[key]=model(ids)[:,-1,:].detach().clone()
    cached_count,elements=helper.inplace_cache(model,subhelpers)
    assert cached_count==64
    for key,old in references.items():
        ids=torch.tensor([tok.encode(PROMPTS[key][1],add_special_tokens=False)],dtype=torch.long)
        with torch.inference_mode():
            now=model(ids)[:,-1,:]
        maxerr=float((old-now).abs().max().item())
        assert torch.equal(old,now), f'Cache changed output on {key}, max error {maxerr}'
        print('BASELINE_CACHED_EXACT',key,maxerr,flush=True)
    print('ALL_FOUR_REFERENCE_LOGITS_EXACT',True,flush=True)
    del references
    gc.collect()

    rows=[]
    for index,(key,(lang,prompt)) in enumerate(PROMPTS.items()):
        for mode in MODES:
            result=decode(model,tok,prompt,mode,SEED+index)
            row={'sample_id':key,'language':lang,'prompt':prompt,'decoding_mode':mode,**result}
            rows.append(row)
            print('QUALITY_SAMPLE',key,mode,'TOKENS',result['generated_tokens'],
                  'REPEAT3',result['repeat3_rate'],'TOK_PER_S',result['tokens_per_sec'],
                  'EOS',result['ended_by_eos'],'TEXT',repr(result['continuation'][:160]),flush=True)

    by_mode={}
    for mode in MODES:
        subset=[r for r in rows if r['decoding_mode']==mode]
        by_mode[mode]={
            'n_prompts':len(subset),
            'mean_repeat3_rate':round(statistics.mean(r['repeat3_rate'] for r in subset),5),
            'early_eos_count':sum(r['ended_by_eos'] for r in subset),
            'mean_tokens_per_sec':round(statistics.mean(r['tokens_per_sec'] for r in subset),4),
            'total_generated_tokens':sum(r['generated_tokens'] for r in subset),
            'total_elapsed_sec':round(sum(r['elapsed_sec'] for r in subset),3),
            'aggregate_tokens_per_sec':round(sum(r['generated_tokens'] for r in subset)/sum(r['elapsed_sec'] for r in subset),4),
        }
        print('DECODING_MODE_SUMMARY',mode,json.dumps(by_mode[mode]),flush=True)
    peak_kib=0
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmHWM:'):
            peak_kib=int(line.split()[1]);break
    peak_gib=round(peak_kib/1024**2,3)
    assert peak_kib>0
    assert (SRC.stat().st_size,SRC.stat().st_mtime_ns,SRC.stat().st_ino)==(stat0.st_size,stat0.st_mtime_ns,stat0.st_ino)
    report={
        'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'model':'SUTRADHAR BitNet b1.58 with frozen LABS/PQH',
        'checkpoint_step':77420,'script':153,'cpu_threads':threads,
        'frozen_effective_weight_elements':elements,
        'logit_equivalence_verified_on_four_prompts':True,
        'max_new_tokens':MAX_NEW,'fixed_seed':SEED,
        'results':rows,'summary_by_mode':by_mode,
        'peak_process_rss_gib':peak_gib,'measured_below_8_gib':peak_gib<8,
        'actual_8_gib_device_tested':False,
        'checkpoint_preserved':True,'packed_ternary_cpu':False,
        'kv_cache':False,'training_approved':False,
        'limitations':[
          'Only 12 researcher-selected prompts and one seed per stochastic prompt; this is not a representative multilingual benchmark',
          'Lower repeated trigram rate does not imply factual accuracy or coherent language',
          'This script reports short-context autoregressive speed on the DGX CPU, not laptop throughput',
          'In-place caching is for frozen inference only: do not save cached weights as training checkpoint',
          'Ternary decisions/scaling are precomputed but runtime uses dense FP32 matmul, not packed ternary/LUT kernels',
          'No key/value cache: throughput changes as the context gets longer',
          'Actual 8-GiB host system not tested; process RSS does not include all OS and system memory',
        ]
    }
    assert not OUT.exists(), 'Output directory appeared during calculation; refuse overwrite'
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (OUT/'manual_quality_scoring.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['sample_id','language','decoding_mode','prompt','continuation','generated_tokens','repeat3_rate','ended_by_eos','fluency_0_to_5','relevance_0_to_5','coherence_0_to_5','factuality_0_to_5','reviewer_notes']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for row in rows:
            w.writerow(row)
    with (OUT/'README.md').open('x',encoding='utf-8') as f:
        f.write('# Script 153: SUTRADHAR CPU decoding quality audit\n\n'
                'Compare `report.json` and manually score `manual_quality_scoring.csv` (0=poor, 5=strong). '\
                'Machine-derived repetition and speed do not certify coherence. '\
                'Sources are not newly approved for training, and actual 8-GB device is unverified.\n')
    print('CPU_PROCESS_PEAK_RSS_GIB',peak_gib,flush=True)
    print('REPORT',OUT/'report.json',flush=True)
    print('MANUAL_REVIEW_CSV',OUT/'manual_quality_scoring.csv',flush=True)
    print('SOURCE_CHECKPOINT_UNCHANGED',True,flush=True)
    print('SUTRADHAR_153_CPU_DECODING_QUALITY_COMPLETE',flush=True)

if __name__=='__main__':
    main()
