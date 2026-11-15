#!/usr/bin/env python3
"""Experiment 258: offline, matched-prompt Qwen qualitative GPU baseline.
No training, downloads, checkpoint modification, or quality claims from metrics.
Reuses the exact 12 user-authored prompts from SUTRADHAR Script 255.
The Qwen model/revision are taken from completed Script 202 report.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
REPORT202=ROOT/"runs/sutradhar_202_qwen_matched_bpb_v1/report.json"
REPORT255=ROOT/"runs/sutradhar_255_paired_multilingual_generation_gpu_v1/report.json"
REPORT256=ROOT/"runs/sutradhar_256_gpu_decoding_intervention_v1/report.json"
SCRIPT255=ROOT/"external_sources/sutradhar_255_gpu_multilingual_generation_v1.py"
OUT=ROOT/"runs/sutradhar_258_gpu_qwen_generation_baseline_v1"

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(8*1024*1024),b""):
            h.update(part)
    return h.hexdigest()

def load_python(path,name):
    s=importlib.util.spec_from_file_location(name,path)
    assert s and s.loader
    m=importlib.util.module_from_spec(s)
    sys.modules[name]=m
    s.loader.exec_module(m)
    return m

def write_atomic(path,datum):
    tmp=path.with_suffix(".json.tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(datum,f,ensure_ascii=False,indent=2)
        f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def main():
    os.umask(0o077)
    assert Path.cwd().resolve()==ROOT, "Run from project root"
    assert not OUT.exists(), "Refusing overwrite of Experiment 258"
    for p in (REPORT202,REPORT255,REPORT256,SCRIPT255):
        assert p.is_file(),f"Input missing: {p}"
    # Never allow a silent download of an unexpected Qwen model.
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"

    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM

    assert torch.cuda.is_available(),"CUDA GPU unavailable"
    torch.manual_seed(2026)
    torch.set_num_threads(8)
    model_meta=json.loads(REPORT202.read_text(encoding="utf-8"))
    repo=model_meta["external_repo"]
    revision=model_meta["external_revision"]
    assert isinstance(repo,str) and repo.startswith("Qwen/") and "1.5B" in repo
    assert isinstance(revision,str) and len(revision)>=7
    print("PINNED_QWEN",repo,revision,flush=True)

    prompt_module=load_python(SCRIPT255,"sutradhar255_for258")
    prompts=[(lang,i,prompt) for lang,entries in prompt_module.PROMPTS.items()
             for i,prompt in enumerate(entries,1)]
    assert len(prompts)==12
    previous=json.loads(REPORT255.read_text(encoding="utf-8"))
    base={(r["language"],r["prompt_index"]):r for r in previous["runs"]
          if r["checkpoint"]=="v6_step_77420"}
    assert len(base)==12
    for lang,i,prompt in prompts:
        assert base[(lang,i)]["prompt"]==prompt

    print("LOADING_QWEN_OFFLINE",flush=True)
    t0=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(
        repo,revision=revision,trust_remote_code=False,
        local_files_only=True,use_fast=True
    )
    model=AutoModelForCausalLM.from_pretrained(
        repo,revision=revision,trust_remote_code=False,
        local_files_only=True,torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )
    model.to("cuda").eval()
    assert all(p.device.type=="cuda" for p in model.parameters())
    print("QWEN_MODEL_LOADED_SECONDS",round(time.perf_counter()-t0,2),flush=True)

    modes=[
        ("greedy",dict(do_sample=False)),
        ("sample_repetition_controlled",
         dict(do_sample=True,temperature=0.8,top_p=0.9,top_k=50,
              repetition_penalty=1.15,no_repeat_ngram_size=3))
    ]
    record={
        "experiment":"sutradhar_258_gpu_qwen_generation_baseline_v1",
        "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "external_repo":repo,"external_revision":revision,
        "external202_report_sha256":digest(REPORT202),
        "prompt_script255_sha256":digest(SCRIPT255),
        "report255_sha256":digest(REPORT255),
        "report256_sha256":digest(REPORT256),
        "precision":"bfloat16",
        "gpu":torch.cuda.get_device_name(0),
        "training_performed":False,
        "model_download_performed":False,
        "same_prompts_as_sutradhar255":True,
        "new_tokens_max":48,
        "generated":[],
        "limitations":[
            "Exploratory prompts are not independently held out.",
            "This is a cross-model qualitative comparison, not a causal ablation.",
            "Models use different tokenizers, training corpora, and pretraining exposures.",
            "Native-token generation lengths need not represent equal text lengths.",
            "Decoding algorithms cannot guarantee factuality or fluent language.",
            "No human fluency annotation or population-level statistical test."
        ]
    }
    OUT.mkdir(parents=True,exist_ok=False)
    write_atomic(OUT/"progress.json",record)
    pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    assert pad is not None

    for mode_idx,(mode,options) in enumerate(modes):
        for case_idx,(lang,i,prompt) in enumerate(prompts):
            encoded=tokenizer(prompt,return_tensors="pt",add_special_tokens=False)
            assert encoded["input_ids"].shape[1]>0
            encoded={k:v.to("cuda") for k,v in encoded.items()}
            torch.manual_seed(2026+case_idx+100*mode_idx)
            start=time.perf_counter()
            with torch.inference_mode():
                result=model.generate(
                    **encoded, max_new_tokens=48, pad_token_id=pad,
                    eos_token_id=tokenizer.eos_token_id,
                    **options
                )
            torch.cuda.synchronize()
            tail=result[0,encoded["input_ids"].shape[1]:].tolist()
            eos=tokenizer.eos_token_id in tail if tokenizer.eos_token_id is not None else False
            if eos:
                tail=tail[:tail.index(tokenizer.eos_token_id)]
            text=tokenizer.decode(tail,skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)
            item={"model":"qwen2_5_1_5b","mode":mode,"language":lang,
                  "prompt_index":i,"prompt":prompt,
                  "generated_tokens":len(tail),"eos_reached":eos,
                  "generated_text":text,
                  "seconds":round(time.perf_counter()-start,3)}
            record["generated"].append(item)
            write_atomic(OUT/"progress.json",record)
            print("QWEN_GENERATION",mode,lang,i,"TOKENS",len(tail),
                  "EOS",eos,"TEXT",json.dumps(text,ensure_ascii=False)[:400],
                  flush=True)
            del encoded,result
    record["completed"]=True
    write_atomic(OUT/"report.json",record)
    print("REPORT",OUT/"report.json",flush=True)
    print("SUTRADHAR_258_GPU_QWEN_GENERATION_COMPLETE",flush=True)

if __name__=="__main__":
    main()
