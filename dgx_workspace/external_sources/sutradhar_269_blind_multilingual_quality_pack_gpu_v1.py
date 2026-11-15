#!/usr/bin/env python3
"""SUTRADHAR 269: blind human-quality evaluation generation pack (GPU).

36 NEW authored prompts, six languages x six tasks, frozen SUTRADHAR V4/V6,
locally cached Qwen2.5-1.5B base. 40-token greedy completion. Saves a
human-ratable masked sheet with paired A/B/C responses and private answer key.
No model weights modified, no training, no historical corpus read.
Resume-safe: progress saved after EVERY prompt; relaunch same script if interrupted.
Human ratings are NOT performed automatically. This generates a rating packet.
"""
from __future__ import annotations
import csv
import datetime as dt
import gc
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT=Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
OUT=ROOT/"runs/sutradhar_269_blind_multilingual_quality_pack_gpu_v1"
LOADER=ROOT/"external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py"
REFERENCE=ROOT/"runs/sutradhar_170_strict_passage_matched_gpu_v1/report.json"
EVALWINDOW=ROOT/"runs/sutradhar_169_strict_passage_filtered_v1/evaluation_tokens_PRIVATE.pt"
SUTRATOK=ROOT/"tokenizer/sutradhar_hf"
QWEN=Path("/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323")
MODELS=[
    ("v6_77420",ROOT/"runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt",77420),
    ("v4_72420",ROOT/"runs/sutradhar_119_v4_experimental_100step_v1/checkpoint_step_72420.pt",72420),
    ("qwen_2_5_1_5b",QWEN,None),
]
SCHEDULE=dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05)
MAX_NEW=40
RATING_FIELDS=("fluency_0to4","relevance_0to4","language_correctness_0to4","repetition_0or1")

# All prompts freshly authored, not copied from a benchmark or prior training set.
PROMPTS={
"hi":[
("fact","प्रश्न: इंद्रधनुष सामान्यतः कब दिखाई देता है?\nउत्तर:"),
("reason","प्रश्न: यदि सड़क पर पानी जमा हो, तो चालक को गति क्यों कम करनी चाहिए?\nउत्तर:"),
("instruction","प्रश्न: हाथ धोने के तीन सरल चरण बताइए।\nउत्तर:"),
("explain","प्रश्न: विद्यालय के पुस्तकालय में किताबें समय पर लौटाना क्यों जरूरी है?\nउत्तर:"),
("rewrite","अनुरोध: इस वाक्य को सरल भाषा में लिखें: 'प्रतिकूल मौसम की परिस्थिति में यात्रा स्थगित कर दी गई।'\nउत्तर:"),
("creative","अनुरोध: एक बच्चे और खोई हुई पतंग के बारे में दो वाक्य लिखिए।\nउत्तर:"),
],
"pa":[
("fact","ਸਵਾਲ: ਸਤਰੰਗੀ ਪੀਂਘ ਆਮ ਤੌਰ ਉੱਤੇ ਕਦੋਂ ਦਿਖਾਈ ਦਿੰਦੀ ਹੈ?\nਜਵਾਬ:"),
("reason","ਸਵਾਲ: ਸੜਕ ਉੱਤੇ ਪਾਣੀ ਖੜ੍ਹਾ ਹੋਵੇ ਤਾਂ ਡਰਾਈਵਰ ਨੂੰ ਰਫ਼ਤਾਰ ਕਿਉਂ ਘੱਟ ਕਰਨੀ ਚਾਹੀਦੀ ਹੈ?\nਜਵਾਬ:"),
("instruction","ਸਵਾਲ: ਹੱਥ ਧੋਣ ਦੇ ਤਿੰਨ ਸੌਖੇ ਕਦਮ ਦੱਸੋ।\nਜਵਾਬ:"),
("explain","ਸਵਾਲ: ਸਕੂਲ ਦੀ ਲਾਇਬ੍ਰੇਰੀ ਦੀ ਕਿਤਾਬ ਸਮੇਂ ਸਿਰ ਵਾਪਸ ਕਰਨੀ ਕਿਉਂ ਜ਼ਰੂਰੀ ਹੈ?\nਜਵਾਬ:"),
("rewrite","ਬੇਨਤੀ: ਇਹ ਵਾਕ ਸੌਖੀ ਪੰਜਾਬੀ ਵਿੱਚ ਲਿਖੋ: 'ਖਰਾਬ ਮੌਸਮ ਕਾਰਨ ਯਾਤਰਾ ਮੁਲਤਵੀ ਕਰ ਦਿੱਤੀ ਗਈ।'\nਜਵਾਬ:"),
("creative","ਬੇਨਤੀ: ਇੱਕ ਬੱਚੇ ਅਤੇ ਗੁੰਮ ਹੋਈ ਪਤੰਗ ਬਾਰੇ ਦੋ ਵਾਕ ਲਿਖੋ।\nਜਵਾਬ:"),
],
"en":[
("fact","Question: When is a rainbow most likely to appear?\nAnswer:"),
("reason","Question: Why should a driver slow down when water covers the road?\nAnswer:"),
("instruction","Question: Give three simple steps for washing hands.\nAnswer:"),
("explain","Question: Why should library books be returned on time?\nAnswer:"),
("rewrite","Request: Rewrite this sentence in plain English: 'Adverse meteorological conditions necessitated postponement of travel.'\nAnswer:"),
("creative","Request: Write two sentences about a child looking for a lost kite.\nAnswer:"),
],
"hinglish":[
("fact","Question: Rainbow usually kab dikhta hai?\nAnswer:"),
("reason","Question: Road pe paani jama ho toh driver ko speed slow kyun karni chahiye?\nAnswer:"),
("instruction","Question: Hands wash karne ke three easy steps batao.\nAnswer:"),
("explain","Question: School library ki books time pe return karna kyun important hai?\nAnswer:"),
("rewrite","Request: Is line ko simple Hinglish mein likho: 'Adverse weather ke chalte travel postpone kiya gaya.'\nAnswer:"),
("creative","Request: Ek bacche aur uski lost patang ke baare mein two short sentences likho.\nAnswer:"),
],
"roman_hi":[
("fact","Prashn: Indradhanush aam taur par kab dikhai deta hai?\nUttar:"),
("reason","Prashn: Sadak par paani bhara ho to chalak ko raftaar kam kyon karni chahiye?\nUttar:"),
("instruction","Prashn: Haath dhone ke teen saral charan bataiye.\nUttar:"),
("explain","Prashn: School ke pustakalay ki kitabein samay par lautana kyon zaruri hai?\nUttar:"),
("rewrite","Nivedan: Is vakya ko saral roman Hindi mein likhiye: 'Kharab mausam ke karan yatra sthagit kar di gayi.'\nUttar:"),
("creative","Nivedan: Ek bacche aur khoyi hui patang par do vakya likhiye.\nUttar:"),
],
"roman_pa":[
("fact","Sawaal: Satrangi peengh aam taur te kadon disdi hai?\nJawab:"),
("reason","Sawaal: Sadak te paani kharha hove ta driver nu speed ghat kyon karni chahidi hai?\nJawab:"),
("instruction","Sawaal: Hath dhon de tin saukhe kadam dasso.\nJawab:"),
("explain","Sawaal: School di library di kitaab samay sir wapas karni kyon zaruri hai?\nJawab:"),
("rewrite","Benti: Eh gall saukhi roman Punjabi vich likho: 'Kharab mausam karke safar multavi kar ditta gaya.'\nJawab:"),
("creative","Benti: Ik bacche te gum hoi patang bare do chhote vak likho.\nJawab:"),
],
}

def atomic_json(path,obj):
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):
            h.update(b)
    return h.hexdigest()

def import_file(path):
    spec=importlib.util.spec_from_file_location("sutradhar167_for269",path)
    assert spec and spec.loader
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def write_csv_atomic(path,rows,fields):
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",
                              lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)

def main():
    os.umask(0o077)
    assert Path.cwd().resolve()==ROOT,"Run from project root"
    for item in [LOADER,REFERENCE,EVALWINDOW,SUTRATOK/"tokenizer.json",
                 QWEN/"config.json",QWEN/"model.safetensors",
                 QWEN/"tokenizer.json",*(p for _,p,step in MODELS if step is not None)]:
        assert item.is_file(),f"Missing {item}"
    assert all(len(v)==6 for v in PROMPTS.values()) and len(PROMPTS)==6
    assert all([task for task,_ in v]==
               ["fact","reason","instruction","explain","rewrite","creative"]
               for v in PROMPTS.values())
    all_prompts=[{"id":f"{lang}_{idx:02d}","lang":lang,"task":task,
                  "prompt":text}
                 for lang,group in PROMPTS.items()
                 for idx,(task,text) in enumerate(group,1)]
    assert len(all_prompts)==36
    prompt_fingerprint=hashlib.sha256(
        json.dumps(all_prompts,ensure_ascii=False,sort_keys=True).encode("utf-8")
    ).hexdigest()

    os.environ["TRANSFORMERS_OFFLINE"]="1"
    os.environ["HF_HUB_OFFLINE"]="1"
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert torch.cuda.is_available(),"CUDA GPU required"
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    torch.set_grad_enabled(False)
    sys.path.insert(0,str(ROOT/"scripts"))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    reader=import_file(LOADER)
    tok=AutoTokenizer.from_pretrained(str(SUTRATOK),local_files_only=True,use_fast=True)
    assert (len(tok),tok.bos_token_id,tok.eos_token_id)==(32000,0,1)
    qtok=AutoTokenizer.from_pretrained(str(QWEN),trust_remote_code=False,
                                       local_files_only=True,use_fast=True)
    assert qtok.eos_token_id is not None
    qstart=qtok.bos_token_id if qtok.bos_token_id is not None else qtok.eos_token_id
    reference=json.loads(REFERENCE.read_text(encoding="utf-8"))
    windows=torch.load(EVALWINDOW,map_location="cpu",weights_only=True)
    if OUT.exists():
        progress_path=OUT/"progress.json"
        assert progress_path.is_file(),"Output folder exists without progress.json"
        state=json.loads(progress_path.read_text(encoding="utf-8"))
        assert state["prompt_sha256"]==prompt_fingerprint
        assert state["max_new_tokens"]==MAX_NEW
        assert state["model_names"]==[p[0] for p in MODELS]
        assert not state.get("complete",False),"Already completed: refusing unnecessary rerun"
        print("RESUMING_EXISTING_PROGRESS",len(state["responses"]),flush=True)
    else:
        OUT.mkdir(parents=True,exist_ok=False)
        state={
            "experiment":"269_blind_multilingual_quality_pack_gpu_v1",
            "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
            "prompt_sha256":prompt_fingerprint,
            "max_new_tokens":MAX_NEW,
            "decoding":"greedy, no repetition penalty, no n-gram prohibition",
            "model_names":[p[0] for p in MODELS],
            "original_model_files_modified":False,
            "historical_corpus_used":False,
            "training_performed":False,
            "human_ratings_collected":False,
            "evaluation_scope":"Freshly authored QA/response prompts, not certified holdout",
            "limitations":[
                "Three base pretrained models, none is instruction-tuned here.",
                "Greedy continuation is not a chat/instruction benchmark.",
                "No independent human ratings are collected by this script.",
                "36 short prompts (6 per language); prompt translation quality not expertly verified.",
                "Different tokenizers and pretraining histories complicate relative comparisons.",
                "Qwen uses its local cached pretrained base checkpoint, not Qwen Instruct.",
                "Repetition and early stop may remain major errors.",
                "Response sheet is blinded; do not share private key with raters.",
            ],
            "responses":{},
        }
        atomic_json(OUT/"progress.json",state)

    protected={str(path):(path.stat().st_size,path.stat().st_mtime_ns)
               for _,path,step in MODELS if step is not None}
    start=time.perf_counter()
    def complete_one(name,model,tokenizer,start_id,eos_id,is_qwen):
        done=0
        for sample in all_prompts:
            key=f"{name}::{sample['id']}"
            if key in state["responses"]:
                continue
            token_ids=tokenizer.encode(sample["prompt"],add_special_tokens=False)
            assert 2<=len(token_ids)<192,(key,len(token_ids))
            original_ids=[start_id]+token_ids
            inputs=torch.tensor([original_ids],dtype=torch.long,device="cuda")
            generated=[]
            started=time.perf_counter()
            with torch.inference_mode():
                for _ in range(MAX_NEW):
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        out=model(inputs)
                        logits=out.logits if is_qwen else out
                    top=int(logits[0,-1,:].float().argmax().item())
                    del out,logits
                    if top==eos_id:
                        break
                    generated.append(top)
                    inputs=torch.cat([inputs,torch.tensor([[top]],
                                        dtype=torch.long,device="cuda")],dim=1)
            response=tokenizer.decode(generated,skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
            assert isinstance(response,str)
            item={
                "model":name,"id":sample["id"],"lang":sample["lang"],
                "task":sample["task"],"prompt":sample["prompt"],
                "response":response,
                "generated_tokens":len(generated),
                "early_stop":len(generated)<MAX_NEW,
                "prompt_tokens":len(token_ids),
                "seconds":round(time.perf_counter()-started,3),
            }
            state["responses"][key]=item
            atomic_json(OUT/"progress.json",state)
            done+=1
            if done%3==0:
                print("GENERATED",name,done,"NEW","OF",36,
                      "LAST",sample["id"],"TOKENS",len(generated),
                      "SECONDS",item["seconds"],flush=True)
        print("MODEL_COMPLETED",name,"NEW_PROMPTS",done,flush=True)

    for name,path,step in MODELS:
        missing=sum(f"{name}::{p['id']}" not in state["responses"]
                    for p in all_prompts)
        if not missing:
            print("MODEL_ALREADY_COMPLETE",name,flush=True)
            continue
        torch.cuda.empty_cache()
        if step is not None:
            print("LOADING_SUTRADHAR",name,flush=True)
            model,_=reader.load_checkpoint(path,step,torch,Config,SutradharBitNet,
                                            configure_labs_pqh)
            assert configure_labs_pqh(model,**SCHEDULE)==64
            w=windows["hi"][0].to("cuda")
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(w[:-1][None,:])
            observed=float(F.cross_entropy(logits.float().reshape(-1,32000),
                                            w[1:]).item())
            refkey=f"{name}__labs_full_checkpoint"
            expected=float(reference["results"][refkey]["validation"]["hi"]["per_window_ce"][0])
            assert abs(observed-expected)<0.002,(expected,observed)
            print("REFERENCE_CHECK",name,"DIFF",abs(expected-observed),flush=True)
            del w,logits
            complete_one(name,model,tok,tok.bos_token_id,tok.eos_token_id,False)
        else:
            print("LOADING_CACHED_QWEN",flush=True)
            model=AutoModelForCausalLM.from_pretrained(str(QWEN),
                torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,
                trust_remote_code=False,local_files_only=True).to("cuda").eval()
            complete_one(name,model,qtok,qstart,qtok.eos_token_id,True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    assert len(state["responses"])==36*3
    assert all(protected[str(path)]==(path.stat().st_size,path.stat().st_mtime_ns)
               for _,path,step in MODELS if step is not None)

    # Create a deterministic blinded permutation per prompt, not a single
    # A=constant model mapping across all prompts. Keep key OUTSIDE review TSV.
    blinded=[]
    private_key=[]
    for sample in all_prompts:
        names=[p[0] for p in MODELS]
        random.Random(123456+int(hashlib.sha256(sample["id"].encode()).hexdigest()[:8],16)).shuffle(names)
        row={"id":sample["id"],"language":sample["lang"],
             "task":sample["task"],"prompt":sample["prompt"]}
        keyrow={"id":sample["id"],"models":{}}
        for letter,name in zip("ABC",names):
            response=state["responses"][f"{name}::{sample['id']}"]
            row[f"response_{letter}"]=response["response"]
            row[f"fluency_{letter}_0to4"]=""
            row[f"relevance_{letter}_0to4"]=""
            row[f"language_{letter}_0to4"]=""
            row[f"repetition_{letter}_0or1"]=""
            row[f"notes_{letter}"]=""
            keyrow["models"][letter]=name
        blinded.append(row)
        private_key.append(keyrow)
    fields=list(blinded[0])
    write_csv_atomic(OUT/"BLIND_HUMAN_RATING_SHEET.csv",blinded,fields)
    atomic_json(OUT/"PRIVATE_DO_NOT_SHARE_MODEL_KEY.json",{
        "warning":"DO NOT GIVE THIS FILE TO HUMAN RATERS",
        "prompt_sha256":prompt_fingerprint,
        "mapping":private_key,
    })
    rubric="""# SUTRADHAR Experiment 269 — Blinded Human Evaluation

**Purpose:** Independent human evaluation of the quality of 3 anonymous base-model
continuations for each prompt, across six script/language groups.
**No results are scored by the generation script.**

## Instructions for raters

Open `BLIND_HUMAN_RATING_SHEET.csv` in a spreadsheet application. Rate all
three responses A, B, and C separately. Do not access the private model key.
Ideally use at least two independent raters who can read the target language.
Randomize prompt order across raters if possible.

For each A/B/C response:

- **Fluency 0–4:** 0 unreadable, 1 mostly broken, 2 partially readable,
  3 understandable with some errors, 4 natural/fluent.
- **Relevance 0–4:** 0 unrelated/empty, 1 mostly unrelated, 2 partly addresses
  question, 3 adequately responds, 4 fully responds.
- **Language correctness 0–4:** 0 wrong language/script, 1 mostly wrong,
  2 significant language errors/mixing, 3 mostly target language,
  4 fully appropriate target language/script.
- **Repetition 0–1:** 1 if conspicuous repeated tokens, phrases or clauses,
  otherwise 0.
- **Notes:** Mention factual errors, refusal, response clipping at 40 tokens,
  empty continuation, or ambiguity.

Use the SAME policy for all three responses. Never fill in scores from the
model identity or from BPB loss. If no competent human rater is available for
a language, mark that language unrated; do not invent scores.

This is a small unblinded-source hand-authored prompt test, not a standardized
benchmark. These are base LMs, not instruction-tuned models. The
generation cap may truncate valid answers. Preserve scored sheets separately.
"""
    (OUT/"RATER_INSTRUCTIONS.md").write_text(rubric,encoding="utf-8")
    state["complete"]=True
    state["human_ratings_collected"]=False
    state["original_model_files_modified"]=False
    state["generation_elapsed_seconds"]=round(time.perf_counter()-start,2)
    state["blind_sheet_sha256"]=sha(OUT/"BLIND_HUMAN_RATING_SHEET.csv")
    atomic_json(OUT/"report.json",state)
    print("BLIND_RATING_SHEET",OUT/"BLIND_HUMAN_RATING_SHEET.csv",flush=True)
    print("DO_NOT_SHARE_MODEL_KEY",OUT/"PRIVATE_DO_NOT_SHARE_MODEL_KEY.json",flush=True)
    print("PROMPTS",len(all_prompts),"RESPONSES",len(state["responses"]),flush=True)
    print("HUMAN_RATINGS_COLLECTED",False,flush=True)
    print("REPORT",OUT/"report.json",flush=True)
    print("SUTRADHAR_269_BLIND_GENERATION_PACK_COMPLETE",flush=True)

if __name__=="__main__":
    main()
