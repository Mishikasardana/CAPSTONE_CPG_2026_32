#!/usr/bin/env python3
"""Experiment 263: multilingual forced-choice ability. Frozen GPU models only.
Exploratory authored diagnostic, not validated independent benchmark.
"""
from pathlib import Path
import datetime as dt
import gc, importlib.util, json, os, sys, time
os.umask(0o077)
ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
OUT=ROOT/'runs/sutradhar_263_multilingual_forced_choice_gpu_v1'
REF=ROOT/'runs/sutradhar_170_strict_passage_matched_gpu_v1/report.json'
REFWIN=ROOT/'runs/sutradhar_169_strict_passage_filtered_v1/evaluation_tokens_PRIVATE.pt'
LOADER=ROOT/'external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py'
TOKENIZER=ROOT/'tokenizer/sutradhar_hf'
CKPTS={
 'v6_77420':(ROOT/'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt',77420),
 'v4_72420':(ROOT/'runs/sutradhar_119_v4_experimental_100step_v1/checkpoint_step_72420.pt',72420),
}
FULL={'threshold_mix':1.0,'scale_strength':0.10,'soft_fraction':0.0,'temperature':0.05}
# Each row: prefix, plausible completion, deliberately incongruent completion.
# Eight authored cases per language, not a validated corpus.
ITEMS={
'hi':[
 ('सूरज पूर्व दिशा से',' उगता है।',' खाता है।'),
 ('मछली पानी में',' तैरती है।',' उड़ती है।'),
 ('पृथ्वी सूर्य की',' परिक्रमा करती है।',' चाय बनाती है।'),
 ('आम एक',' फल है।',' जानवर है।'),
 ('रात में आसमान पर',' तारे दिखाई देते हैं।',' पेड़ पढ़ाई करते हैं।'),
 ('प्यास लगने पर लोग',' पानी पीते हैं।',' पत्थर पीते हैं।'),
 ('डॉक्टर मरीज का',' इलाज करता है।',' समुद्र पकाता है।'),
 ('बारिश के बाद सड़क',' गीली हो जाती है।',' बोलने लगती है।'),
],
'pa':[
 ('ਸੂਰਜ ਪੂਰਬ ਵੱਲੋਂ',' ਚੜ੍ਹਦਾ ਹੈ।',' ਖਾਂਦਾ ਹੈ।'),
 ('ਮੱਛੀ ਪਾਣੀ ਵਿੱਚ',' ਤੈਰਦੀ ਹੈ।',' ਉੱਡਦੀ ਹੈ।'),
 ('ਧਰਤੀ ਸੂਰਜ ਦੇ ਦੁਆਲੇ',' ਘੁੰਮਦੀ ਹੈ।',' ਚਾਹ ਬਣਾਉਂਦੀ ਹੈ।'),
 ('ਸੇਬ ਇੱਕ',' ਫਲ ਹੈ।',' ਜਾਨਵਰ ਹੈ।'),
 ('ਰਾਤ ਨੂੰ ਅਸਮਾਨ ਵਿੱਚ',' ਤਾਰੇ ਦਿਖਾਈ ਦਿੰਦੇ ਹਨ।',' ਕਿਤਾਬਾਂ ਤੁਰਦੀਆਂ ਹਨ।'),
 ('ਪਿਆਸ ਲੱਗਣ ਤੇ ਅਸੀਂ',' ਪਾਣੀ ਪੀਂਦੇ ਹਾਂ।',' ਪੱਥਰ ਪੀਂਦੇ ਹਾਂ।'),
 ('ਡਾਕਟਰ ਮਰੀਜ਼ ਦਾ',' ਇਲਾਜ ਕਰਦਾ ਹੈ।',' ਸਮੁੰਦਰ ਪਕਾਉਂਦਾ ਹੈ।'),
 ('ਮੀਂਹ ਪੈਣ ਤੋਂ ਬਾਅਦ ਸੜਕ',' ਗਿੱਲੀ ਹੋ ਜਾਂਦੀ ਹੈ।',' ਗਾਣਾ ਗਾਉਂਦੀ ਹੈ।'),
],
'en':[
 ('Fish live in',' water.',' fire.'),
 ('The Earth orbits the',' Sun.',' refrigerator.'),
 ('People drink water when they are',' thirsty.',' made of stone.'),
 ('The opposite of hot is',' cold.',' banana.'),
 ('An apple is a',' fruit.',' planet.'),
 ('Doctors treat',' patients.',' mountains.'),
 ('After heavy rain the road is',' wet.',' singing.'),
 ('The moon appears in the',' sky.',' saucepan.'),
],
'hinglish':[
 ('Suraj subah east se',' nikalta hai.',' khata hai.'),
 ('Aaj baarish hai, toh main',' chhata lunga.',' suraj khaunga.'),
 ('Machhli paani mein',' tairti hai.',' udti hai.'),
 ('Exam ke liye main roz',' padhai karta hoon.',' paani jalata hoon.'),
 ('Train station par',' rukti hai.',' tairti hai.'),
 ('Doctor hospital mein',' patients ka ilaaj karta hai.',' pahad banata hai.'),
 ('Pyaas lagi hai toh main',' paani piyunga.',' pathar piyunga.'),
 ('Raat ko aasman mein',' taare chamakte hain.',' kursiyan tairti hain.'),
],
'roman_hi':[
 ('Suraj purab se',' ugta hai.',' khata hai.'),
 ('Machhli pani me',' tairti hai.',' udti hai.'),
 ('Ped ko pani na mile to wo',' sukh jata hai.',' gaana gata hai.'),
 ('Kitab se hum',' padhte hain.',' tairte hain.'),
 ('Thand me log sweater',' pehente hain.',' peete hain.'),
 ('Barish mein sadak',' geeli ho jati hai.',' nachne lagti hai.'),
 ('Doctor bimaar aadmi ka',' ilaaj karta hai.',' samundar pakata hai.'),
 ('Raat ko aasman mein',' taare dikhte hain.',' katoriyan padhti hain.'),
],
'roman_pa':[
 ('Suraj purab walon',' charda hai.',' khanda hai.'),
 ('Machhi paani vich',' tairdi hai.',' udd di hai.'),
 ('School vich bache',' parhde ne.',' tairde ne.'),
 ('Thand vich lok sweater',' paunde ne.',' peende ne.'),
 ('Seb ikk',' phal hai.',' grah hai.'),
 ('Meeh ton baad sadak',' gilli ho jandi hai.',' geet gaundi hai.'),
 ('Doctor mareez da',' ilaaj karda hai.',' dariya pakaunda hai.'),
 ('Raat nu asmaan vich',' taare disde ne.',' kursiyan udd diyan ne.'),
],
}
def import_file(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod

def save(path,obj):
    temp=path.with_suffix('.json.tmp')
    with temp.open('w',encoding='utf-8') as fp:
        json.dump(obj,fp,ensure_ascii=False,indent=2)
        fp.write('\n');fp.flush();os.fsync(fp.fileno())
    os.replace(temp,path)

def main():
    assert Path.cwd().resolve()==ROOT, 'Run from project root'
    assert not OUT.exists(),'Output already exists; refusing overwrite'
    for p in [REF,REFWIN,LOADER,TOKENIZER/'tokenizer.json',*(p for p,_ in CKPTS.values())]:
        assert p.is_file(),f'Missing required input {p}'
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    assert torch.cuda.is_available(), 'GPU unavailable'
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    torch.set_grad_enabled(False)
    tokenizer=AutoTokenizer.from_pretrained(str(TOKENIZER),local_files_only=True,use_fast=True)
    assert (len(tokenizer),tokenizer.bos_token_id,tokenizer.eos_token_id,tokenizer.pad_token_id)==(32000,0,1,2)
    ref=json.loads(REF.read_text(encoding='utf-8'))
    windows=torch.load(REFWIN,map_location='cpu',weights_only=True)
    reader=import_file(LOADER,'sutradhar167_for263')
    record={
     'experiment':'263_multilingual_forced_choice_gpu_v1',
     'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
     'items_per_language':8,'languages':list(ITEMS),'results':{},
     'training_performed':False,'causal_training_ablation':False,
     'scoring':'BF16 teacher-forced suffix log-probability, identical prefix tokens per item',
     'limitations':[
       'Exploratory authored prompts, not a validated independent benchmark.',
       'Original training exposure is unknown; semantic overlap is possible.',
       'Candidate lengths differ; both summed and per-token mean log probabilities reported.',
       'Deliberately absurd distractors are often easy and do not establish instruction following.',
       'Different checkpoint training histories prevent causal architecture claims.',
       'This is a diagnostic only, not a statistically powered test of fluency or factuality.'
      ],
    }
    OUT.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    for name,(path,step) in CKPTS.items():
        stat=(path.stat().st_size,path.stat().st_mtime_ns)
        print('LOADING',name,flush=True)
        model,_=reader.load_checkpoint(path,step,torch,Config,SutradharBitNet,configure_labs_pqh)
        model.eval()
        assert configure_labs_pqh(model,**FULL)==64
        device=next(model.parameters()).device
        assert device.type=='cuda'
        first=windows['hi'][0].to(device=device,dtype=torch.long)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            reference_logits=model(first[:-1].unsqueeze(0))
        got=float(F.cross_entropy(reference_logits.float().reshape(-1,32000),first[1:]).item())
        want=float(ref['results'][name+'__labs_full_checkpoint']['validation']['hi']['per_window_ce'][0])
        print('REFERENCE_CHECK',name,'EXPECTED',want,'OBSERVED',got,'DIFF',abs(want-got),flush=True)
        assert abs(want-got)<0.002,'Reference forward mismatch'
        del first,reference_logits

        def score(prompt,suffix):
            a=tokenizer.encode(prompt,add_special_tokens=False)
            b=tokenizer.encode(suffix,add_special_tokens=False)
            assert 1<=len(a)<=128 and 1<=len(b)<=128
            ids=torch.tensor([a+b],dtype=torch.long,device=device)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(ids[:,:-1])
            selected=logits[0,len(a)-1:len(a)+len(b)-1].float()
            nll=float(F.cross_entropy(selected,ids[0,len(a):],reduction='sum').item())
            return {'sum_logp':-nll,'mean_logp_per_token':-nll/len(b),
                    'nll_per_utf8_byte':nll/len(suffix.encode('utf-8')),
                    'token_length':len(b)}

        grouped={}
        for language,items in ITEMS.items():
            rows=[]
            for i,(prompt,plausible,implausible) in enumerate(items,1):
                good,bad=score(prompt,plausible),score(prompt,implausible)
                s=good['sum_logp']>bad['sum_logp']
                m=good['mean_logp_per_token']>bad['mean_logp_per_token']
                rows.append({'item':i,'prompt':prompt,'plausible':plausible,'implausible':implausible,
                             'plausible_score':good,'implausible_score':bad,
                             'preferred_plausible_sum':s,'preferred_plausible_token_mean':m})
            grouped[language]={
                'items':rows,'correct_sum':sum(x['preferred_plausible_sum'] for x in rows),
                'correct_token_mean':sum(x['preferred_plausible_token_mean'] for x in rows),
                'scoring_method_disagreements':sum(x['preferred_plausible_sum'] != x['preferred_plausible_token_mean'] for x in rows)}
            print('RESULT',name,language,'SUM',grouped[language]['correct_sum'],'/8',
                  'MEAN',grouped[language]['correct_token_mean'],'/8',
                  'LENGTH_DISAGREEMENTS',grouped[language]['scoring_method_disagreements'],flush=True)
        assert stat==(path.stat().st_size,path.stat().st_mtime_ns)
        record['results'][name]=grouped
        save(OUT/'progress.json',record)
        del model
        gc.collect();torch.cuda.empty_cache()
    record['complete']=True
    record['elapsed_seconds']=round(time.perf_counter()-start,3)
    save(OUT/'report.json',record)
    print('REPORT',OUT/'report.json',flush=True)
    print('SUTRADHAR_263_FORCED_CHOICE_GPU_COMPLETE',flush=True)
if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'scripts'))
    main()
