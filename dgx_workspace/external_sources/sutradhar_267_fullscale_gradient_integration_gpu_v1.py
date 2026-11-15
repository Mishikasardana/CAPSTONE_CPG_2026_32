#!/usr/bin/env python3
"""SUTRADHAR 267 — real 1.104B full-backward/optimizer integration on procedural tokens.

Three inference-compatible LABS/PQH schedules, SAME full trained V6 starting
weights and SAME wholly synthetic single update minibatch.
One optimizer step is an engineering check ONLY, not comparative architecture
training, performance gain, or natural-language data use. No model weights
or optimizer state saved. Original 1B checkpoint/source data remain untouched.
"""
from __future__ import annotations
import datetime as dt
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT=Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
OUT=ROOT/"runs/sutradhar_267_fullscale_gradient_integration_gpu_v1"
CKPT=ROOT/"runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt"
REF=ROOT/"runs/sutradhar_170_strict_passage_matched_gpu_v1/report.json"
REFWIN=ROOT/"runs/sutradhar_169_strict_passage_filtered_v1/evaluation_tokens_PRIVATE.pt"
SUTRADHAR=ROOT/"scripts/sutradhar_bitnet_model_v2.py"
LABS=ROOT/"scripts/sutradhar_labs_pqh_v1.py"
MODES={
  "bitnet_reference_no_labs":dict(threshold_mix=0.0,scale_strength=0.0,soft_fraction=0.0,temperature=0.05),
  "labs_hard":dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05),
  "labs_pqh_soft25":dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.25,temperature=0.05),
}
FULL=MODES["labs_hard"]
BATCH=1
SEQ=64
LR=0.001
SEED=2026

def sha256(p):
    h=hashlib.sha256()
    with p.open("rb") as stream:
        for part in iter(lambda:stream.read(8<<20),b""):
            h.update(part)
    return h.hexdigest()

def atomic(path,data):
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8") as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp,path)

def sampled_parameter_hash(model):
    """SHA of fixed projections, to establish same starting state on each reload."""
    h=hashlib.sha256()
    for name,p in (
        ("embed",model.embed.weight),
        ("first_qkv",model.blocks[0].qkv.weight),
        ("last_down",model.blocks[-1].down.weight),
    ):
        t=p.detach().view(-1)
        positions=[0,t.numel()//3,t.numel()//2,(2*t.numel())//3,t.numel()-1]
        h.update(name.encode())
        h.update(t[positions].float().cpu().numpy().tobytes())
    return h.hexdigest()

def load_frozen_start(torch,Config,SutradharBitNet,configure_labs_pqh):
    print("READONLY_LOADING_1B",CKPT,flush=True)
    state=torch.load(CKPT,map_location="cpu",mmap=True,weights_only=False)  # Trusted local artifact.
    assert state.get("format")=="SUTRADHAR_FP32_INFERENCE_ONLY_V1"
    assert state.get("step")==77420
    assert all(state["labs_pqh_schedule"].get(k)==v for k,v in FULL.items())
    config=Config(**state["config"])
    assert config.vocab_size==32000 and config.num_layers==16
    with torch.device("meta"):
        model=SutradharBitNet(config)
    model.load_state_dict(state["model"],strict=True,assign=True)
    model=model.to("cuda")
    del state
    gc.collect()
    assert configure_labs_pqh(model,**FULL)==64
    model.eval()
    return model

def main():
    os.umask(0o077)
    assert Path.cwd().resolve()==ROOT,"Run from project root"
    assert not OUT.exists(),"Output exists: refusing overwrite"
    for p in (CKPT,REF,REFWIN,SUTRADHAR,LABS):
        assert p.is_file(),f"Missing {p}"

    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    assert torch.cuda.is_available(),"GPU required"
    assert torch.cuda.get_device_properties(0).total_memory>=30*(1<<30), "Expect 40GB MIG device"
    free,total=torch.cuda.mem_get_info()
    print("CUDA_MEMORY_FREE_GIB",round(free/2**30,2),
          "TOTAL_GIB",round(total/2**30,2),flush=True)
    assert free>=29*(1<<30),"Need at least 29 GiB initially free; stop other GPU processes"
    torch.set_num_threads(8)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False

    sys.path.insert(0,str(ROOT/"scripts"))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh

    stats=(CKPT.stat().st_size,CKPT.stat().st_mtime_ns)
    refs=json.loads(REF.read_text(encoding="utf-8"))
    windows=torch.load(REFWIN,map_location="cpu",weights_only=True)
    reference=windows["hi"][0]
    expected=float(refs["results"]["v6_77420__labs_full_checkpoint"]["validation"]["hi"]["per_window_ce"][0])

    gen=torch.Generator(device="cpu")
    gen.manual_seed(SEED+987)
    # Original synthetic token sequence created on-the-fly, never from corpus/cache.
    ids_cpu=torch.randint(3,32000,(BATCH,SEQ+1),generator=gen,dtype=torch.long)
    ids_cpu[:,0]=0

    report={
        "experiment":"267_fullscale_gradient_integration_gpu_v1",
        "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "checkpoint_file":str(CKPT),
        "checkpoint_sha256":sha256(CKPT),
        "checkpoint_step":77420,
        "gpu_name":torch.cuda.get_device_name(0),
        "cuda_total_gib":round(total/2**30,3),
        "same_synthetic_batch_across_arms":True,
        "synthetic_token_batch_sha256":hashlib.sha256(ids_cpu.numpy().tobytes()).hexdigest(),
        "historical_training_data_read":False,
        "natural_language_training":False,
        "optimizer":"SGD one step, no momentum, no saved state",
        "learning_rate":LR,
        "batch":BATCH,"sequence_target_length":SEQ,
        "fullscale_forward_backward_optimizer_verified":False,
        "matched_train_time_ablation_proven":False,
        "model_weights_saved":False,
        "limitations":[
            "Only a single synthetic gradient update for each arm.",
            "Not a longitudinal training ablation or evidence of LABS/PQH benefit.",
            "It exercises a full-scale backward/SGD update path but not AdamW checkpoint resumption.",
            "The initial checkpoint was previously trained under LABS; configurations are tested from the same pretrained weights, not independent random initializations.",
            "One-step synthetic results do not establish better natural-language generation.",
            "PQH soft interpolation is not equivalent to a hard ternary deployed checkpoint.",
            "No weights from this experiment are saved.",
        ],
        "modes":{},
    }
    OUT.mkdir(parents=True,exist_ok=False)
    atomic(OUT/"progress.json",report)
    baseline_initial_hash=None
    start=time.perf_counter()
    for mode,schedule in MODES.items():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start_time=time.perf_counter()
        model=load_frozen_start(torch,Config,SutradharBitNet,configure_labs_pqh)
        init_hash=sampled_parameter_hash(model)
        if baseline_initial_hash is None:
            baseline_initial_hash=init_hash
        assert init_hash==baseline_initial_hash,"Different initial 1B weights across arms"

        # Reference check before any gradient or schedule changes
        reference_gpu=reference.to("cuda")
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            ref_logits=model(reference_gpu[:-1].unsqueeze(0))
        observed=float(F.cross_entropy(ref_logits.float().reshape(-1,32000),
                                        reference_gpu[1:]).item())
        print("SCORER_REFERENCE",mode,"EXPECTED",expected,"OBSERVED",observed,
              "DIFFERENCE",abs(expected-observed),flush=True)
        assert abs(expected-observed)<0.002,"Reference scorer mismatch"
        del ref_logits,reference_gpu

        assert configure_labs_pqh(model,**schedule)==64
        model.train()
        model.requires_grad_(True)
        ids=ids_cpu.to("cuda")
        x=ids[:,:-1]
        y=ids[:,1:]
        parameters=sum(p.numel() for p in model.parameters())
        assert 1_000_000_000<parameters<1_300_000_000,parameters

        # Forward with per-block non-reentrant gradient checkpointing,
        # exactly as previous SUTRADHAR long-training scripts implement.
        optimizer=torch.optim.SGD(model.parameters(),lr=LR,momentum=0,weight_decay=0)
        optimizer.zero_grad(set_to_none=True)
        def forward_checkpointed(input_ids):
            hidden=model.embed(input_ids)
            for block in model.blocks:
                hidden=checkpoint(block,hidden,use_reentrant=False)
            return model.lm_head(model.final_norm(hidden))

        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=forward_checkpointed(x)
        assert tuple(logits.shape)==(BATCH,SEQ,32000)
        loss=F.cross_entropy(logits.float().reshape(-1,32000),y.reshape(-1))
        assert bool(torch.isfinite(loss).item())
        print("FORWARD_COMPLETE",mode,"PARAMETERS",parameters,"LOSS",
              round(float(loss.item()),6),flush=True)
        loss.backward()

        gradients={}
        probes={
            "embed":model.embed.weight,
            "first_qkv":model.blocks[0].qkv.weight,
            "middle_down":model.blocks[8].down.weight,
            "last_down":model.blocks[-1].down.weight,
        }
        for name,p in probes.items():
            assert p.grad is not None,f"Missing gradient: {name}"
            assert bool(torch.isfinite(p.grad).all().item()),f"Nonfinite grad: {name}"
            norm=float(torch.linalg.vector_norm(p.grad.float()).item())
            assert math.isfinite(norm) and norm>0,f"Zero/invalid grad: {name}"
            gradients[name]=norm

        raw_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
        assert bool(torch.isfinite(raw_norm).item()),"Nonfinite whole-model gradient"
        before={name:p.detach().view(-1)[:8192].clone()
                for name,p in probes.items()}
        optimizer.step()
        updates={}
        for name,p in probes.items():
            diff=(p.detach().view(-1)[:8192]-before[name]).abs()
            updates[name]=float(diff.max().item())
            assert updates[name]>0,f"No parameter update detected for {name}"
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            out_after=model(x)
        after_loss=float(F.cross_entropy(out_after.float().reshape(-1,32000),
                                         y.reshape(-1)).item())
        assert math.isfinite(after_loss)

        stats_now=(CKPT.stat().st_size,CKPT.stat().st_mtime_ns)
        assert stats==stats_now,"Protected inference checkpoint changed"
        result={
            "mode":mode,
            "schedule":schedule,
            "model_parameters":parameters,
            "initial_weights_sampled_sha256":init_hash,
            "reference_ce_expected":expected,
            "reference_ce_observed":observed,
            "train_ce_before":float(loss.item()),
            "train_ce_after_same_synthetic_sample":after_loss,
            "raw_gradient_norm":float(raw_norm.item()),
            "gradient_l2_norms":gradients,
            "maximum_abs_parameter_delta_samples":updates,
            "peak_cuda_allocated_gib":round(torch.cuda.max_memory_allocated()/2**30,3),
            "duration_seconds":round(time.perf_counter()-start_time,2),
            "checkpoint_unchanged":True,
            "optimizer_step_completed":True,
        }
        print("FULLSCALE_UPDATE_OK",mode,
              "CE_BEFORE",round(result["train_ce_before"],5),
              "CE_AFTER",round(after_loss,5),
              "PEAK_GPU_GIB",result["peak_cuda_allocated_gib"],flush=True)
        report["modes"][mode]=result
        atomic(OUT/"progress.json",report)

        del model,optimizer,logits,loss,out_after,ids,x,y,before,probes,raw_norm
        gc.collect()
        torch.cuda.empty_cache()

    report["fullscale_forward_backward_optimizer_verified"]=len(report["modes"])==len(MODES)
    report["elapsed_seconds"]=round(time.perf_counter()-start,2)
    assert (CKPT.stat().st_size,CKPT.stat().st_mtime_ns)==stats
    atomic(OUT/"report.json",report)
    print("REPORT",OUT/"report.json",flush=True)
    print("SUTRADHAR_267_FULLSCALE_BACKPROP_INTEGRATION_COMPLETE",flush=True)

if __name__=="__main__":
    main()
