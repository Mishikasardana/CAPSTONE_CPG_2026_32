#!/usr/bin/env python3
"""SUTRADHAR 265 — matched synthetic teacher→ternary-student distillation pilot.

A larger, floating-weight SUTRADHAR-style teacher is trained on entirely
procedural repeated-motif sequences. Compare two identical-initialization
LABS-hard student runs: CE-only versus CE+temperature-scaled teacher KL.
All arms use the same train/heldout data and same student minibatches per seed.
This DOES NOT demonstrate 1B-scale distillation, multilingual natural-language
improvement, or any benefit over a similarly pretrained teacher.
Do not use or modify historical training corpora, 1B checkpoints, or artifacts.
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
OUT=ROOT/"runs/sutradhar_265_synthetic_teacher_student_distillation_v1"
SOURCE264=ROOT/"external_sources/sutradhar_264_synthetic_matched_train_ablation_v1.py"
SOURCE_MODEL=ROOT/"scripts/sutradhar_bitnet_model_v2.py"
SOURCE_LABS=ROOT/"scripts/sutradhar_labs_pqh_v1.py"

SEEDS=(2026,2027)
VOCAB=512
SEQ=64
BATCH=8
TRAIN_ROWS=512
VAL_ROWS=128
TEACHER_STEPS=240
STUDENT_STEPS=100
LR=3e-4
TEMPERATURE=2.0
KD_WEIGHT=0.5
BASELINE_KD_WEIGHT=0.0
LABS=dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05)

def hashfile(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8 << 20),b""):
            h.update(b)
    return h.hexdigest()

def atomic_json(path,data):
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8") as f:
        json.dump(data,f,indent=2,ensure_ascii=False)
        f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def import_py(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

def fullprecision_forward(self,x):
    """Teacher uses floating weights and normalized activations without STE."""
    import torch.nn.functional as F
    return F.linear(self.norm(x),self.weight)

def assert_model_same_init(model,other,hashlib):
    # Verify every model parameter, not just the embedding.
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    digest=h.hexdigest()
    assert other is None or digest==other, "Student initialization differed"
    return digest

def main():
    assert Path.cwd().resolve()==ROOT,"Run from project root"
    assert not OUT.exists(),"Experiment 265 output exists; refusing overwrite"
    for p in (SOURCE264,SOURCE_MODEL,SOURCE_LABS):
        assert p.is_file(),f"Missing source: {p}"
    os.umask(0o077)
    import numpy as np
    import torch
    import torch.nn.functional as F
    import torch.nn as nn
    assert torch.cuda.is_available(),"CUDA GPU required"
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark=False
    torch.manual_seed(2026)
    sys.path.insert(0,str(ROOT/"scripts"))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet,BitLinear
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    original=import_py(SOURCE264,"sutradhar264_for265")
    assert (original.SEQ,original.VOCAB)==(SEQ,VOCAB)
    assert original.synthetic_corpus is not None
    small_cfg=Config(vocab_size=VOCAB,hidden_size=256,intermediate_size=768,
                     num_layers=4,num_heads=8,num_kv_heads=2)
    teacher_cfg=Config(vocab_size=VOCAB,hidden_size=384,intermediate_size=1152,
                       num_layers=6,num_heads=8,num_kv_heads=2)

    OUT.mkdir(parents=True,exist_ok=False)
    report={
        "experiment":"265_synthetic_teacher_student_distillation_v1",
        "date_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,
        "source_model_sha256":hashfile(SOURCE_MODEL),
        "source_labs_sha256":hashfile(SOURCE_LABS),
        "source_synthetic_generator_sha256":hashfile(SOURCE264),
        "data":"Entirely procedural motif tokens from Script 264, exact train/val row exclusions",
        "uses_unapproved_data":False,"historical_checkpoint_read":False,
        "full_1b_model_trained":False,"natural_language_training":False,
        "teacher":{"type":"SUTRADHAR-style floating-weight teacher, NOT external LLM",
                   "config":vars(teacher_cfg),"steps":TEACHER_STEPS},
        "student":{"type":"SUTRADHAR-style LABS-hard ternary STE student",
                   "config":vars(small_cfg),"steps":STUDENT_STEPS},
        "distillation_objective":"0.5*hard-label CE + 0.5*T^2*KL(softmax(teacher/T)||softmax(student/T))",
        "temperature":TEMPERATURE,
        "student_arms":["ce_only","ce_plus_kd"],
        "seeds":list(SEEDS),
        "lr":LR,"training_batch":BATCH,
        "results":[],
        "limitations":[
            "Synthetic toy next-token task only; no natural-language generalization.",
            "Small (few-million-parameter) student, not 1B or 8B.",
            "Teacher and student are trained on overlapping synthetic TRAIN rows; separate heldout motifs used for evaluation.",
            "The teacher is a trained synthetic SUTRADHAR-style float model, not a pretrained external foundation model.",
            "Two seeds; not a statistically powered effectiveness study.",
            "No per-layer feature distillation, no cross-tokenizer distillation, no CPU kernel test.",
            "Distillation code and student training are demonstrated, not full research-scale teacher-student success.",
        ],
    }
    atomic_json(OUT/"progress.json",report)
    start=time.perf_counter()

    def evaluate(model,val):
        model.eval()
        total,n,correct=0.0,0,0
        with torch.inference_mode():
            for batch in val.split(BATCH):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits=model(batch[:,:-1])
                scores=logits.float().reshape(-1,VOCAB)
                target=batch[:,1:].reshape(-1)
                total+=float(F.cross_entropy(scores,target,reduction="sum").item())
                correct+=int((scores.argmax(-1)==target).sum().item())
                n+=target.numel()
        model.train()
        return {"ce":total/n,"accuracy":correct/n,"target_tokens":n}

    for seed in SEEDS:
        tr_np,va_np=original.synthetic_corpus(seed+100,TRAIN_ROWS,VAL_ROWS)
        assert not ({tuple(x) for x in tr_np}&{tuple(x) for x in va_np})
        train=torch.from_numpy(tr_np).to("cuda")
        val=torch.from_numpy(va_np).to("cuda")
        indices=torch.Generator(device="cpu")
        indices.manual_seed(seed+1000)
        teacher_choices=torch.randint(0,TRAIN_ROWS,(TEACHER_STEPS,BATCH),generator=indices).tolist()
        student_choices=torch.randint(0,TRAIN_ROWS,(STUDENT_STEPS,BATCH),generator=indices).tolist()
        print("SEED",seed,"TRAIN_ROWS",TRAIN_ROWS,"VAL_ROWS",VAL_ROWS,flush=True)

        torch.manual_seed(seed+50000)
        teacher=SutradharBitNet(teacher_cfg).to("cuda")
        float_layers=0
        for mod in teacher.modules():
            if isinstance(mod,BitLinear):
                mod.forward=types.MethodType(fullprecision_forward,mod)
                float_layers+=1
        assert float_layers==teacher_cfg.num_layers*4
        teacher_params=sum(p.numel() for p in teacher.parameters())
        teacher_opt=torch.optim.AdamW(teacher.parameters(),lr=LR,weight_decay=0.01)
        teacher_before=evaluate(teacher,val)
        print("TEACHER_START",seed,"PARAMETERS",teacher_params,
              "CE_BEFORE",round(teacher_before["ce"],5),flush=True)
        for idx,choice in enumerate(teacher_choices,1):
            inp=train[choice]
            teacher_opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=teacher(inp[:,:-1])
            loss=F.cross_entropy(logits.float().reshape(-1,VOCAB),inp[:,1:].reshape(-1))
            assert bool(torch.isfinite(loss).item()),"Nonfinite teacher loss"
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(teacher.parameters(),1.0)
            assert bool(torch.isfinite(grad).item()),"Nonfinite teacher grad"
            teacher_opt.step()
            if idx%60==0:
                print("TEACHER_TRAIN",seed,"STEP",idx,"LOSS",round(float(loss.item()),5),flush=True)
        teacher_after=evaluate(teacher,val)
        print("TEACHER_DONE",seed,"CE_AFTER",round(teacher_after["ce"],5),
              "ACCURACY",round(teacher_after["accuracy"],5),flush=True)
        assert teacher_after["ce"]<teacher_before["ce"],"Teacher failed even the synthetic learning diagnostic"
        del teacher_opt,logits,loss
        teacher.eval()
        teacher.requires_grad_(False)

        # Cache teacher's soft targets on TRAIN rows to ensure identical targets
        # and avoid repeated teacher forwards within the two student arms.
        with torch.inference_mode():
            cached=[]
            for inp in train.split(16):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=teacher(inp[:,:-1])
                cached.append(z.detach().to(dtype=torch.bfloat16))
            teacher_logits=torch.cat(cached,dim=0).contiguous()
        assert tuple(teacher_logits.shape)==(TRAIN_ROWS,SEQ,VOCAB)
        assert bool(torch.isfinite(teacher_logits).all().item())

        seed_record={
            "seed":seed,
            "teacher":{"parameter_count":teacher_params,
                       "initial_heldout":teacher_before,
                       "final_heldout":teacher_after,
                       "float_bitlinear_modules":float_layers},
            "students":[]
        }
        del teacher
        gc.collect()
        torch.cuda.empty_cache()

        init_checksum=None
        for arm,alpha in [("ce_only",BASELINE_KD_WEIGHT),("ce_plus_kd",KD_WEIGHT)]:
            torch.manual_seed(seed+60000)
            torch.cuda.manual_seed_all(seed+60000)
            model=SutradharBitNet(small_cfg).to("cuda")
            n_modules=configure_labs_pqh(model,**LABS)
            assert n_modules==small_cfg.num_layers*4
            init_checksum=assert_model_same_init(model,init_checksum,hashlib)
            opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
            before=evaluate(model,val)
            trajectory=[]
            print("STUDENT_START",seed,arm,"INITIAL_CE",round(before["ce"],5),
                  "INIT_SHA256",init_checksum,flush=True)

            for step,choice in enumerate(student_choices,1):
                inp=train[choice]
                target=inp[:,1:].reshape(-1)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    pred=model(inp[:,:-1])
                pred32=pred.float()
                ce=F.cross_entropy(pred32.reshape(-1,VOCAB),target)
                if alpha>0:
                    ref=teacher_logits[choice].float().detach()
                    assert pred32.shape==ref.shape
                    s_logits=pred32.reshape(-1,VOCAB)/TEMPERATURE
                    t_logits=ref.reshape(-1,VOCAB)/TEMPERATURE
                    kl=F.kl_div(F.log_softmax(s_logits,dim=-1),
                                F.softmax(t_logits,dim=-1),
                                reduction="batchmean")*(TEMPERATURE**2)
                    objective=(1-alpha)*ce+alpha*kl
                else:
                    objective=ce
                    kl=None
                assert bool(torch.isfinite(objective).item()),"Nonfinite student loss"
                objective.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                assert bool(torch.isfinite(grad).item()),"Nonfinite student gradient"
                opt.step()
                if step%20==0 or step==1:
                    snapshot={"step":step,"ce":round(float(ce.item()),6),
                              "objective":round(float(objective.item()),6)}
                    if kl is not None:
                        snapshot["kl"]=round(float(kl.item()),6)
                    trajectory.append(snapshot)
                    if step%20==0:
                        print("STUDENT_TRAIN",seed,arm,"STEP",step,
                              "CE",snapshot["ce"],"OBJECTIVE",snapshot["objective"],flush=True)
            after=evaluate(model,val)
            model_file=OUT/f"student_seed{seed}_{arm}.pt"
            assert not model_file.exists()
            # Weights only, for reproducible tests; never save original model.
            torch.save({"format":"SUTRADHAR_265_SMALL_SYNTHETIC_STUDENT_WEIGHTS",
                        "seed":seed,"arm":arm,"config":vars(small_cfg),
                        "labs_schedule":LABS,"model":model.cpu().state_dict()},
                       model_file)
            student_row={
                "arm":arm,"seed":seed,
                "parameter_count":sum(x.numel() for x in model.parameters()),
                "initial_sha256":init_checksum,
                "initial_heldout":before,
                "final_heldout":after,
                "trajectory":trajectory,
                "weights_file":model_file.name,
                "weights_sha256":hashfile(model_file),
            }
            seed_record["students"].append(student_row)
            print("STUDENT_RESULT",seed,arm,"CE_BEFORE",round(before["ce"],5),
                  "CE_AFTER",round(after["ce"],5),
                  "ACCURACY",round(after["accuracy"],5),flush=True)
            report["results"].append(seed_record) if len(seed_record["students"])==2 else None
            atomic_json(OUT/"progress.json",report)
            del model,opt,pred,objective,ce
            gc.collect()
            torch.cuda.empty_cache()
        del train,val,teacher_logits
        gc.collect()
    report["complete"]=True
    report["duration_seconds"]=round(time.perf_counter()-start,2)
    atomic_json(OUT/"report.json",report)
    for entry in report["results"]:
        scores={x["arm"]:x["final_heldout"]["ce"] for x in entry["students"]}
        print("PAIRED_HELDOUT_CE_DIFFERENCE",entry["seed"],
              "KD_MINUS_CE",round(scores["ce_plus_kd"]-scores["ce_only"],6),
              flush=True)
    print("REPORT",OUT/"report.json",flush=True)
    print("SUTRADHAR_265_SYNTHETIC_DISTILLATION_COMPLETE",flush=True)

if __name__=="__main__":
    main()
