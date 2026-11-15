#!/usr/bin/env python3
"""SUTRADHAR 157: overnight read-only packed-storage load and long-form CPU evaluation.

Loads the small 155b lossless packed artifact WITHOUT opening original FP32 export.
Reconstructs FP32 effective weights for vanilla PyTorch dense CPU forward (NOT a
packed arithmetic kernel). Cross-checks four 20-token greedy generations against
Script 152's published machine report, then runs 20 new prompts x three decoder
modes at up to 96 tokens. Captures full continuation, systematic measurements,
human-scoring CSV, and peak RSS. Does NOT train, touch Phase 2 data, or claim
actual 8-GiB consumer device validation.
"""
from __future__ import annotations

import csv
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
import types
from pathlib import Path

ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
PACK=ROOT/'runs/sutradhar_155b_lossless_ternary_storage_v1/packed_ternary_lossless_storage_v1.pt'
REPORT152=ROOT/'runs/sutradhar_152_inplace_cached_cpu_generation_v1/report.json'
SRC151=ROOT/'external_sources/151_sutradhar_cached_labs_pqh_cpu_v1.py'
SRC153=ROOT/'external_sources/153_sutradhar_cpu_generation_quality_v1.py'
SRC155B=ROOT/'external_sources/155b_sutradhar_exact_packed_ternary_storage_v1.py'
OUT=ROOT/'runs/sutradhar_157_overnight_packed_loader_longform_v1'
SCHED={'threshold_mix':1.0,'scale_strength':0.10,'soft_fraction':0.0,'temperature':0.05}
SEED=1572026
MAX_NEW=96
PROMPTS={
 'hi_water':('hi','भारत में जल संरक्षण के लिए स्थानीय समुदायों ने'),
 'hi_school':('hi','विद्यालय में विज्ञान पढ़ाने का एक प्रभावी तरीका है'),
 'hi_story':('hi','गाँव की एक छोटी लाइब्रेरी में बच्चों को'),
 'hi_energy':('hi','सौर ऊर्जा के उपयोग से ग्रामीण क्षेत्रों में'),
 'hi_transport':('hi','जब यात्री स्टेशन पर पहुँचे तो घोषणा हुई कि'),
 'pa_water':('pa','ਪੰਜਾਬ ਦੇ ਪਿੰਡਾਂ ਵਿੱਚ ਪਾਣੀ ਬਚਾਉਣ ਲਈ'),
 'pa_school':('pa','ਸਕੂਲ ਦੀ ਲਾਇਬ੍ਰੇਰੀ ਵਿੱਚ ਵਿਦਿਆਰਥੀਆਂ ਨੇ'),
 'pa_science':('pa','ਵਿਗਿਆਨਕ ਖੋਜ ਦਾ ਮੁੱਖ ਉਦੇਸ਼ ਇਹ ਹੈ ਕਿ'),
 'pa_farming':('pa','ਕਿਸਾਨਾਂ ਦੀ ਮਦਦ ਲਈ ਨਵੀਂ ਤਕਨੀਕ'),
 'pa_culture':('pa','ਪੰਜਾਬੀ ਸਾਹਿਤ ਬਾਰੇ ਗੱਲ ਕਰਦਿਆਂ ਅਧਿਆਪਕ ਨੇ'),
 'en_science':('en','The experiment was designed to test whether'),
 'en_school':('en','A good teacher can help students understand'),
 'en_energy':('en','Solar energy could improve access to electricity because'),
 'en_travel':('en','When the train finally arrived at the station,'),
 'hinglish_campus':('hinglish','Aaj college mein presentation ke baad humne'),
 'hinglish_travel':('hinglish','Kal train late ho gayi toh humne'),
 'hinglish_study':('hinglish','Exam ke liye maine apne dost ko bola ki'),
 'roman_pa_home':('roman_pa','Ajj pind vich sade ghar de kol'),
 'roman_pa_study':('roman_pa','Kal school vich sanu teacher ne dassya ki'),
 'roman_pa_travel':('roman_pa','Jadon bus station te pahunche tan'),
}
MODES=['greedy','greedy_rep115_norepeat3','topk40_rep115']


def load_module(p:Path, name:str):
    assert p.is_file(), p
    spec=importlib.util.spec_from_file_location(name,p)
    assert spec is not None and spec.loader is not None
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(p:Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for blk in iter(lambda:f.read(16*1024*1024),b''): h.update(blk)
    return h.hexdigest()


def memory():
    d={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:','VmSize:')):
            key,val=line.split(':',1)
            d[key]=int(val.split()[0])*1024
    return d


def cgroup_memory():
    result={'cgroup_v2_supported':False,'memory_max_bytes':None,'memory_peak_bytes':None,
            'memory_peak_includes_other_cgroup_processes':True}
    try:
        lines=Path('/proc/self/cgroup').read_text().splitlines()
        paths=[s.split('::',1)[1] for s in lines if s.startswith('0::')]
        if not paths:return result
        p=Path('/sys/fs/cgroup')/paths[0].lstrip('/')
        cap=p/'memory.max';peak=p/'memory.peak'
        if cap.is_file():
            result['cgroup_v2_supported']=True
            v=cap.read_text().strip()
            result['memory_max_bytes']=int(v) if v.isdecimal() else None
            if peak.is_file():
                v=peak.read_text().strip()
                result['memory_peak_bytes']=int(v) if v.isdecimal() else None
    except (OSError,ValueError,IndexError):pass
    return result


def text_for_152_prompt(lang):
    return {'hi':'भारत में शिक्षा','pa':'ਪੰਜਾਬ ਵਿੱਚ ਸਿੱਖਿਆ',
            'en':'The results show','hinglish':'Aaj college mein'}[lang]


def greedy_20(model,tok,prompt):
    import torch
    emitted=[]
    ids=tok.encode(prompt,add_special_tokens=False)
    x=torch.tensor([ids],dtype=torch.long)
    eos=False
    for _ in range(20):
        with torch.inference_mode():
            logits=model(x)[:,-1,:]
        tokid=int(logits.argmax(-1).item())
        if tokid==tok.eos_token_id:
            eos=True
            break
        emitted.append(tokid)
        x=torch.cat((x,x.new_tensor([[tokid]])),dim=1)
    return {'continuation':tok.decode(emitted,skip_special_tokens=True),
            'generated_tokens':len(emitted),'ended_by_eos':eos}


def load_model():
    import torch
    from sutradhar_bitnet_model_v2 import BitLinear,Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    helper151=load_module(SRC151,'sutradhar151_for157')
    helper155b=load_module(SRC155B,'sutradhar155b_for157')
    # mmap=True keeps packed payload lazily accessible. No FP32 source checkpoint read.
    pack=torch.load(PACK,map_location='cpu',mmap=True,weights_only=False)
    assert pack['format']=='SUTRADHAR_LOSSLESS_2BIT_HARD_LABS_STORAGE_V1_NOT_EXECUTABLE'
    assert int(pack['checkpoint_step'])==77420
    assert all(pack['schedule'][k]==v for k,v in SCHED.items())
    assert len(pack['packed_bitlinear'])==64
    with torch.device('meta'):
        model=SutradharBitNet(Config(**pack['config']))
    expected=set(model.state_dict().keys())
    state=dict(pack['other_model_tensors_fp32'])
    assert len(state)==67, f'Expected 67 remaining model tensors, got {len(state)}'
    index={name+'.weight':module for name,module in model.named_modules() if isinstance(module,BitLinear)}
    assert len(index)==64 and set(index)==set(pack['packed_bitlinear'])
    for i,(name,entry) in enumerate(pack['packed_bitlinear'].items(),1):
        restored=helper155b.decode_layer(entry)
        assert restored.dtype==torch.float32 and restored.shape==index[name].weight.shape
        state[name]=restored
        if i%8==0:
            print('RECONSTRUCTED_LAYERS',i,'/64',
                  'RSS_GIB',round(memory().get('VmRSS',0)/1024**3,3),flush=True)
    assert len(state)==131 and set(state)==expected
    model.load_state_dict(state,strict=True,assign=True)
    model.eval()
    assert configure_labs_pqh(model,**SCHED)==64
    for name,layer in model.named_modules():
        if isinstance(layer,BitLinear):
            assert layer.weight.device.type=='cpu' and layer.weight.dtype==torch.float32
            layer.weight.requires_grad_(False)
            layer._sutradhar_cached_inference_only=True
            layer.forward=types.MethodType(helper151.cached_labs_pqh_forward,layer)
    model.requires_grad_(False)
    # State and packed objects may share references; the loaded model is independent
    # for inference but still computes with dense FP32 matrices.
    del state,pack,index
    gc.collect()
    assert all(not p.is_meta for p in model.parameters())
    return model


def main():
    assert Path.cwd().resolve()==ROOT, 'Run from project root'
    assert PACK.is_file() and REPORT152.is_file(), 'Need verified 155b and 152 results'
    assert SRC151.is_file() and SRC153.is_file() and SRC155B.is_file()
    assert not OUT.exists(), f'Refusing overwrite: {OUT}'
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=False)
    print('SUTRADHAR_157_STARTED',dt.datetime.now(dt.timezone.utc).isoformat(),flush=True)
    print('COMPACT_ARTIFACT_BYTES',PACK.stat().st_size,flush=True)
    print('NO_TRAINING_OR_DATASET_MUTATION',True,flush=True)
    print('DENSE_FP32_EXECUTION_NOT_PACKED_KERNEL',True,flush=True)
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0,str(ROOT/'scripts'))
    torch.set_grad_enabled(False)
    threads=min(16,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1))
    torch.set_num_threads(threads)
    print('TORCH',torch.__version__,'THREADS',threads,'PYTHON',platform.python_version(),flush=True)
    tok=AutoTokenizer.from_pretrained(str(ROOT/'tokenizer/sutradhar_hf'),local_files_only=True,use_fast=True)
    assert len(tok)==32000 and (tok.bos_token_id,tok.eos_token_id,tok.pad_token_id)==(0,1,2)
    start=time.perf_counter()
    model=load_model()
    load_sec=time.perf_counter()-start
    print('PACKED_ARTIFACT_MODEL_LOADED',sum(p.numel() for p in model.parameters()),
          'LOAD_SECONDS',round(load_sec,3),
          'RSS_GIB',round(memory()['VmRSS']/1024**3,3),flush=True)
    # Check an independent, previously completed reference (not a new FP32 load).
    prior=json.loads(REPORT152.read_text(encoding='utf-8'))
    bylang={r['language']:r for r in prior['generation']}
    assert set(bylang)=={'hi','pa','en','hinglish'}
    eqs=[]
    for lang in ['hi','pa','en','hinglish']:
        observed=greedy_20(model,tok,text_for_152_prompt(lang))
        ref=bylang[lang]
        same=(observed['continuation']==ref['continuation'] and
              observed['generated_tokens']==ref['generated_tokens'] and
              observed['ended_by_eos']==ref['ended_by_eos'])
        eqs.append({'language':lang,'greedy_20_matches_script152':same,**observed})
        print('PACKED_LOADER_MATCHES_152',lang,same,
              'TOKENS',observed['generated_tokens'],flush=True)
        assert same, f'Packed loader differs from independent Script152 run on {lang}'
    print('PACKED_LOADER_REFERENCE_REPRODUCTION_PASS',True,flush=True)
    # Reuse Script153's verified decoder and repetition metric, with NEW prompts.
    decoder=load_module(SRC153,'sutradhar153_for157')
    results=[]
    rowsfile=OUT/'generation_results.jsonl'
    with rowsfile.open('x',encoding='utf-8') as out:
        for idx,(key,(lang,prompt)) in enumerate(PROMPTS.items()):
            assert len(tok.encode(prompt,add_special_tokens=False))+MAX_NEW<=256
            for mode in MODES:
                record=decoder.decode(model,tok,prompt,mode,SEED+idx,max_new=MAX_NEW)
                row={'sample_id':key,'language':lang,'prompt':prompt,'decoding_mode':mode,**record}
                results.append(row)
                out.write(json.dumps(row,ensure_ascii=False)+'\n')
                out.flush()
                print('EXTENDED_QUALITY_SAMPLE',key,mode,
                      'TOKENS',record['generated_tokens'],
                      'REPEAT3',record['repeat3_rate'],
                      'EOS',record['ended_by_eos'],
                      'TOK_PER_S',record['tokens_per_sec'],flush=True)
    summaries={}
    for mode in MODES:
        subset=[r for r in results if r['decoding_mode']==mode]
        total_tokens=sum(r['generated_tokens'] for r in subset)
        total_seconds=sum(r['elapsed_sec'] for r in subset)
        summaries[mode]={
            'n_prompts':len(subset),
            'mean_repeated_trigram_fraction':round(statistics.mean(r['repeat3_rate'] for r in subset),6),
            'eos_terminations':sum(r['ended_by_eos'] for r in subset),
            'total_generated_tokens':total_tokens,
            'aggregate_tokens_per_second':round(total_tokens/total_seconds,4) if total_seconds else 0,
            'max_new_tokens':MAX_NEW,
        }
        print('EXTENDED_MODE_SUMMARY',mode,json.dumps(summaries[mode]),flush=True)
    fields=['sample_id','language','decoding_mode','prompt','continuation','generated_tokens',
            'repeat3_rate','ended_by_eos','fluency_0_to_5','relevance_0_to_5',
            'coherence_0_to_5','factuality_0_to_5','reviewer_notes']
    with (OUT/'human_quality_scoring.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for record in results:writer.writerow(record)
    m=memory();cg=cgroup_memory()
    cap=cg.get('memory_max_bytes')
    report={
      'script':157,'generated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
      'source_packed_artifact':str(PACK),'source_packed_bytes':PACK.stat().st_size,
      'source_packed_sha256':sha256(PACK),
      'source_original_fp32_checkpoint_not_loaded':True,
      'source_full_training_checkpoint_not_loaded':True,
      'packed_artifact_reconstruction_64_layers':True,
      'packed_artifact_reloaded_cpu_inference':True,
      'script152_greedy_reference_reproduction':eqs,
      'all_four_greedy_reference_matches':all(x['greedy_20_matches_script152'] for x in eqs),
      'model_parameters':sum(p.numel() for p in model.parameters()),
      'cpu_threads':threads,'load_seconds':round(load_sec,3),
      'peak_process_rss_gib':round(m['VmHWM']/1024**3,4),
      'final_process_rss_gib':round(m['VmRSS']/1024**3,4),
      'process_peak_below_8_gib':m['VmHWM']<8*1024**3,
      'cgroup':cg,
      'eight_gib_memory_limit_enforced':cap is not None and cap<=8*1024**3,
      'actual_8gb_consumer_device_verified':False,
      'n_new_prompts':len(PROMPTS),'n_completed_generations':len(results),
      'decoding_modes':MODES,'max_new_tokens':MAX_NEW,
      'summary_by_mode':summaries,
      'training_approved':False,'source_rights_approved':False,
      'packed_cpu_kernel':False,'dense_fp32_unpacked_weight_runtime':True,'kv_cache':False,
      'limitations':[
        'Packed storage loaded without original large checkpoint; inference still reconstructs FP32 dense matrices',
        'A DGX CPU process or even an 8-GiB cgroup cap is not an actual 8-GB consumer-hardware test',
        'Generated samples are not human-scored until the CSV is reviewed independently',
        'Model quality can be very poor despite valid numerical comparisons',
        'No trainable checkpoint or optimizer state in compressed artifact',
        'No Phase2 data training or license/privacy approvals; no new training',
        '20 prompts x 3 modes do not establish population-level quality',
      ],
    }
    (OUT/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (OUT/'README.md').write_text(
      '# SUTRADHAR Script 157 overnight compact-loader and longform quality check\n\n'
      'Review `generation_results.jsonl` and score `human_quality_scoring.csv`. '
      'The packed artifact is an exact frozen weight storage format, **not a packed execution kernel**. '
      'Peak process RSS on DGX is not actual consumer-hardware verification. '
      'No source-rights approval or training occurred.\n',encoding='utf-8')
    print('PACKED_LOADER_PEAK_PROCESS_RSS_GIB',report['peak_process_rss_gib'],flush=True)
    print('CGROUP_MEMORY_LIMIT_BYTES',cap,flush=True)
    print('ACTUAL_CONSUMER_8GB_DEVICE_VERIFIED',False,flush=True)
    print('REPORT',OUT/'report.json',flush=True)
    print('QUALITY_SCORE_CSV',OUT/'human_quality_scoring.csv',flush=True)
    print('SUTRADHAR_157_OVERNIGHT_PACKED_LOADER_COMPLETE',flush=True)

if __name__=='__main__':main()
