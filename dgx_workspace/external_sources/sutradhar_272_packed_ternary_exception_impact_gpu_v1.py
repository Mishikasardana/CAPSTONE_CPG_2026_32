#!/usr/bin/env python3
"""SUTRADHAR 272: quantify packed STE exception necessity on real 1.104B V6.

Rebuild V6 from its existing verified packed-storage artifact; first evaluate
EXACT reconstruction, then erase the sparse FP32 exceptions IN MEMORY to model
strict 2-bit codes + scales. Run same 30 hand-authored passages from Exp268.

This is FP32/BF16 PyTorch simulation, NOT executable packed-bit ternary kernel;
no training, no original checkpoints/caches modified. BPB comparison is exploratory.
"""
from __future__ import annotations
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path

ROOT=Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
OUT=ROOT/"runs/sutradhar_272_packed_exception_impact_gpu_v1"
PACKED=ROOT/"runs/sutradhar_155b_lossless_ternary_storage_v1/packed_ternary_lossless_storage_v1.pt"
EXP268=ROOT/"external_sources/sutradhar_268_newpassage_matched_bpb_gpu_v1.py"
REF268=ROOT/"runs/sutradhar_268_newpassage_matched_bpb_gpu_v1/report.json"
SCRIPT155=ROOT/"external_sources/155b_sutradhar_exact_packed_ternary_storage_v1.py"
SCRIPT151=ROOT/"external_sources/151_sutradhar_cached_labs_pqh_cpu_v1.py"
TOK=ROOT/"tokenizer/sutradhar_hf"
SCHEDULE=dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05)

def import_module(path,name):
    sp=importlib.util.spec_from_file_location(name,path)
    assert sp and sp.loader
    m=importlib.util.module_from_spec(sp)
    sys.modules[name]=m
    sp.loader.exec_module(m)
    return m

def hashfile(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def write_json(path,obj):
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def main():
    os.umask(0o077)
    assert Path.cwd().resolve()==ROOT
    assert not OUT.exists(),"Output folder already exists: refusing overwrite"
    for f in (PACKED,EXP268,REF268,SCRIPT155,SCRIPT151,TOK/"tokenizer.json"):
        assert f.is_file(),f"Dependency missing: {f}"
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    assert torch.cuda.is_available(),"CUDA GPU required"
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    sys.path.insert(0,str(ROOT/"scripts"))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet,BitLinear
    from sutradhar_labs_pqh_v1 import configure_labs_pqh

    old_stats=(PACKED.stat().st_size,PACKED.stat().st_mtime_ns)
    source=import_module(EXP268,"sutradhar268_for272")
    decoder=import_module(SCRIPT155,"sutradhar155_for272")
    helper=import_module(SCRIPT151,"sutradhar151_for272")
    prior=json.loads(REF268.read_text(encoding="utf-8"))
    assert prior.get("complete") is True and prior["num_passages"]==60
    tokenizer=AutoTokenizer.from_pretrained(str(TOK),use_fast=True,local_files_only=True)
    assert (len(tokenizer),tokenizer.bos_token_id,tokenizer.eos_token_id)==(32000,0,1)
    all_docs=[(lang,idx,body)
              for lang,contents in source.PASSAGES.items()
              for idx,body in enumerate(contents,1) if idx<=5]
    assert len(all_docs)==30

    report={
        "experiment":"272_packed_ternary_exception_impact_gpu_v1",
        "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "packed_storage_file":str(PACKED),
        "packed_storage_sha256":hashfile(PACKED),
        "exp268_report_sha256":hashfile(REF268),
        "original_full_checkpoint_loaded":False,
        "num_documents":30,
        "languages":list(source.PASSAGES),
        "sequences_reused_from_exp268":True,
        "bit_exact_ste_exceptions_removed_only_in_memory":True,
        "two_bit_cpu_or_gpu_kernel_implemented":False,
        "training_performed":False,
        "results":{},
        "limitations":[
            "Scores use floating-point decompressed weight matrices, not a native packed ternary GEMM.",
            "Removing the sparse exceptions only approximates the original FP32 STE-effective weights.",
            "Results depend on BF16 GPU autocast and may vary across hardware.",
            "Only 5 related hand-authored texts per language; no independent benchmark.",
            "Does not validate quality of generated text or CPU inference throughput.",
            "Current packed artifact has additional non-BitLinear FP32 tensors and channel scales.",
        ],
    }
    OUT.mkdir(parents=True,exist_ok=False)
    write_json(OUT/"progress.json",report)

    print("LOADING_PACKED_STORAGE",PACKED,flush=True)
    package=torch.load(PACKED,map_location="cpu",mmap=True,weights_only=False)
    assert package["format"]=="SUTRADHAR_LOSSLESS_2BIT_HARD_LABS_STORAGE_V1_NOT_EXECUTABLE"
    assert package["checkpoint_step"]==77420
    assert all(package["schedule"].get(k)==v for k,v in SCHEDULE.items())
    entries=package["packed_bitlinear"]
    other=package["other_model_tensors_fp32"]
    assert len(entries)==64 and len(other)+len(entries)==131
    assert tuple(package["config"][k] for k in
       ["vocab_size","hidden_size","num_layers"])==(32000,2048,16)

    # Assemble model with the exact FP32 STE-effective weights recovered
    # from lossless packed storage, without reading any original full checkpoint.
    print("DECODING_EXACT_STE_WEIGHTS",flush=True)
    state=dict(other)
    count=0
    for name,entry in entries.items():
        assert name.endswith(".weight")
        reconstructed=decoder.decode_layer(entry)
        assert reconstructed.dtype==torch.float32
        state[name]=reconstructed
        count+=1
        if count%8==0:
            print("EXACT_LAYERS_RECONSTRUCTED",count,"/64",flush=True)
    assert len(state)==131
    with torch.device("meta"):
        model=SutradharBitNet(Config(**package["config"]))
    incompat=model.load_state_dict(state,strict=True,assign=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys
    del state
    model=model.to("cuda").eval()
    model.requires_grad_(False)
    assert configure_labs_pqh(model,**SCHEDULE)==64
    layers={n:mod for n,mod in model.named_modules() if isinstance(mod,BitLinear)}
    assert len(layers)==64
    for name,layer in layers.items():
        assert name+".weight" in entries
        layer._sutradhar_cached_inference_only=True
        layer.forward=types.MethodType(helper.cached_labs_pqh_forward,layer)
    gc.collect()
    torch.cuda.empty_cache()

    reference={ (r["language"],r["index"]):r
      for r in prior["results"]["sutradhar_v6"]["per_passage"] }
    assert len(reference)==60

    def evaluate(which):
        data=[]
        for lang,idx,text in all_docs:
            expected=reference[(lang,idx)]
            assert expected["utf8_bytes"]==len(text.encode("utf-8"))
            suffix=tokenizer.encode(text,add_special_tokens=False)
            assert len(suffix)==expected["model_tokens"]
            input_ids=torch.tensor([[tokenizer.bos_token_id]+suffix[:-1]],
                                   dtype=torch.long,device="cuda")
            targets=torch.tensor(suffix,dtype=torch.long,device="cuda")
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(input_ids)
            assert logits.shape==(1,len(suffix),32000)
            flat=logits.float().reshape(-1,32000)
            loss=F.cross_entropy(flat,targets,reduction="sum")
            nll=float(loss.item())
            assert math.isfinite(nll) and nll>=0
            row={
                "language":lang,"index":idx,"utf8_bytes":expected["utf8_bytes"],
                "model_tokens":len(suffix),"nll_nats":nll,
                "bpb":nll/math.log(2)/expected["utf8_bytes"],
                "last_position_top1_token":int(flat[-1].argmax().item()),
                "exp268_full_checkpoint_bpb":expected["bpb"],
                "exp268_full_checkpoint_nll_nats":expected["nll_nats"],
            }
            data.append(row)
            if idx==5:
                print("SCORED",which,lang,5,"PASSAGES",flush=True)
        report["results"][which]=data
        write_json(OUT/"progress.json",report)
        for lang in source.PASSAGES:
            s=[r for r in data if r["language"]==lang]
            v=sum(r["nll_nats"] for r in s)/math.log(2)/sum(r["utf8_bytes"] for r in s)
            print("BPB",which,lang,round(v,7),flush=True)
        return data

    t0=time.perf_counter()
    exact=evaluate("exact_packed_ste")
    maximum_exact_vs_ref=max(abs(r["nll_nats"]-r["exp268_full_checkpoint_nll_nats"])
                             for r in exact)
    max_bpb_exact_ref=max(abs(r["bpb"]-r["exp268_full_checkpoint_bpb"])
                          for r in exact)
    report["max_exact_reconstruction_minus_full_checkpoint_nll"]=maximum_exact_vs_ref
    report["max_exact_reconstruction_minus_full_checkpoint_bpb"]=max_bpb_exact_ref
    print("EXACT_PACKED_VS_FULL_CKPT_MAX_NLL_DIFF",maximum_exact_vs_ref,flush=True)
    if maximum_exact_vs_ref>0.02:
        report["reference_fidelity_pass"]=False
        write_json(OUT/"report.json",report)
        raise AssertionError("Exact packed path differs excessively from prior GPU baseline; refusing approximate comparison")
    report["reference_fidelity_pass"]=True

    # Remove only the exception corrections.  The 2-bit codes and channel
    # scales are unchanged.  Altered parameters exist only in GPU memory.
    print("REMOVING_FP32_EXCEPTIONS_IN_MEMORY",flush=True)
    total_elements=0
    total_exceptions=0
    max_weight_delta=0.
    with torch.no_grad():
        for j,(layername,layer) in enumerate(layers.items(),1):
            entry=entries[layername+".weight"]
            m,n=entry["shape"]
            assert layer.weight.shape==(m,n)
            ix=entry["exception_flat_indices_int32"].to(device="cuda",
                                                           dtype=torch.long)
            assert ix.ndim==1 and ix.numel()<m*n
            total_elements+=m*n
            total_exceptions+=ix.numel()
            if ix.numel():
                b=entry["packed_2bit"].to(device="cuda")
                code=(b.index_select(0,ix//4).to(torch.long)
                      >> (2*(ix%4))) & 3
                assert not bool((code==3).any().item())
                q=torch.where(code==2,-1,code).float()
                s=entry["channel_scale_fp32"].to(device="cuda").reshape(-1)
                naive=q*s.index_select(0,ix//n)
                old=layer.weight.view(-1).index_select(0,ix)
                diff=float((old-naive).abs().max().item())
                max_weight_delta=max(max_weight_delta,diff)
                layer.weight.view(-1).index_copy_(0,ix,naive)
                del b,code,q,s,naive,old
            del ix
            if j%8==0:
                print("LAYERS_WITH_EXCEPTIONS_REMOVED",j,"/64",flush=True)
    assert total_elements==973078528
    print("BITLINEAR_ELEMENTS",total_elements,
          "EXCEPTION_POSITIONS",total_exceptions,
          "EXCEPTION_FRACTION",round(total_exceptions/total_elements,8),
          "MAX_EXACT_VS_NAIVE_WEIGHT_DIFF",max_weight_delta,
          flush=True)
    report["packed_bitlinear_elements"]=total_elements
    report["fp32_exception_positions"]=total_exceptions
    report["fp32_exception_fraction"]=total_exceptions/total_elements
    report["max_abs_exact_vs_naive_weight"]=max_weight_delta

    approximate=evaluate("naive_codes_and_scales_only")
    assert all((a["language"],a["index"])==(b["language"],b["index"])
               for a,b in zip(exact,approximate))
    change={}
    for lang in source.PASSAGES:
        a=[r for r in exact if r["language"]==lang]
        b=[r for r in approximate if r["language"]==lang]
        den=sum(r["utf8_bytes"] for r in a)
        exact_bpb=sum(r["nll_nats"] for r in a)/math.log(2)/den
        naive_bpb=sum(r["nll_nats"] for r in b)/math.log(2)/den
        mismatches=sum(r["last_position_top1_token"]!=s["last_position_top1_token"]
                       for r,s in zip(a,b))
        change[lang]={"exact_bpb":exact_bpb,"naive_bpb":naive_bpb,
                      "delta_bpb":naive_bpb-exact_bpb,
                      "last_position_argmax_mismatches":mismatches,
                      "passages":5}
        print("DELTA",lang,"NAIVE_MINUS_EXACT_BPB",
              round(change[lang]["delta_bpb"],8),
              "LAST_POSITION_TOP1_MISMATCHES",mismatches,"/5",flush=True)
    report["comparison"]=change
    report["packed_source_file_unchanged"]=(old_stats==
                                    (PACKED.stat().st_size,PACKED.stat().st_mtime_ns))
    assert report["packed_source_file_unchanged"]
    report["completed"]=True
    report["elapsed_seconds"]=round(time.perf_counter()-t0,2)
    write_json(OUT/"report.json",report)
    print("REPORT",OUT/"report.json",flush=True)
    print("SUTRADHAR_272_PACKED_EXCEPTION_IMPACT_COMPLETE",flush=True)

if __name__=="__main__":
    main()
