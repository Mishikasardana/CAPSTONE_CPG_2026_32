import hashlib
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

ROOT = Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
sys.path.insert(0, str(ROOT / "scripts"))

from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
from sutradhar_labs_pqh_v1 import configure_labs_pqh

SOURCE = ROOT / "runs/sutradhar_bitnet_1b_to_50k_v1/latest.pt"
OUT = ROOT / "runs/sutradhar_labs_pqh_100step_v1"
CACHE_DIR = ROOT / "packed/multilingual_v1"
STEPS = 100
SEQ = 256
ACCUM = 4
LR = 2e-6
SEED = 2026
VWINDOWS = 12

assert SOURCE.is_file()
assert torch.cuda.is_available()
assert not (OUT / "latest.pt").exists(), "Pilot already completed"
assert not (OUT / "latest.pt.tmp").exists(), "Old temporary checkpoint needs inspection"
assert shutil.disk_usage(ROOT).free > 30 * 2**30, "Insufficient free disk"

OUT.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
random.seed(SEED)
rng = np.random.default_rng(SEED)

tok = AutoTokenizer.from_pretrained(
    str(ROOT / "tokenizer/sutradhar_hf"),
    local_files_only=True,
    use_fast=True,
)
assert len(tok) == 32000

cache_path = CACHE_DIR / "train_1024.bin"
manifest = json.loads((CACHE_DIR / "manifest.json").read_text())

assert cache_path.stat().st_size == 16384000 * 2

digest = hashlib.sha256()
with cache_path.open("rb") as fh:
    for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
        digest.update(chunk)
assert digest.hexdigest() == manifest["mixed_cache_sha256"]

train = np.memmap(
    cache_path, dtype=np.uint16, mode="r", shape=(16000, 1024)
)

def select_texts(path, lang=None, capacity=1200):
    chosen = []
    seen = 0
    sampler = random.Random(SEED)

    with path.open(encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            if lang is not None and obj.get("lang") != lang:
                continue
            txt = obj.get("text", "")
            if not isinstance(txt, str) or len(txt.strip()) < 20:
                continue

            seen += 1
            if len(chosen) < capacity:
                chosen.append(txt)
            else:
                j = sampler.randrange(seen)
                if j < capacity:
                    chosen[j] = txt
    sampler.shuffle(chosen)
    assert chosen, str(path)
    return chosen

heldout = ROOT / "data/balanced_ablation_heldout.jsonl"

sources = {
    "hi": select_texts(heldout, "hi"),
    "pa": select_texts(heldout, "pa"),
    "hinglish": select_texts(
        ROOT / "data/hindenglish_pilot_v1/validation.jsonl"
    ),
    "en": select_texts(
        ROOT / "data/english_pilot_v1/validation.jsonl"
    ),
}

validation = {}
for lang, texts in sources.items():
    needed = VWINDOWS * (SEQ + 1)
    ids = []
    for start in range(0, len(texts), 128):
        encoded = tok(
            texts[start:start + 128],
            add_special_tokens=False
        )["input_ids"]
        for sequence in encoded:
            ids.extend(sequence)
            ids.append(1)
            if len(ids) >= needed:
                break
        if len(ids) >= needed:
            break

    assert len(ids) >= needed, lang
    arr = np.asarray(ids[:needed], dtype=np.int64)
    validation[lang] = torch.from_numpy(
        arr.reshape(VWINDOWS, SEQ + 1).copy()
    )
    print("VALIDATION_READY", lang, flush=True)

print("Loading protected 50K checkpoint...", flush=True)
state = torch.load(
    SOURCE, map_location="cpu", mmap=True, weights_only=False
)
assert state["step"] == 50000

cfg = Config(**state["config"])
model = SutradharBitNet(cfg)
model.load_state_dict(state["model"], strict=True)
model = model.cuda()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    fused=True
)
optimizer.load_state_dict(state["optimizer"])
for group in optimizer.param_groups:
    group["lr"] = LR

if "rng_state" in state:
    rng.bit_generator.state = state["rng_state"]

del state

@torch.no_grad()
def evaluate():
    model.eval()
    scores = {}
    for lang, windows in validation.items():
        losses = []
        for window in windows:
            x = window[:-1].unsqueeze(0).cuda()
            y = window[1:].unsqueeze(0).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            ce = F.cross_entropy(
                logits.float().reshape(-1, cfg.vocab_size),
                y.reshape(-1)
            )
            losses.append(float(ce))
        scores[lang] = sum(losses) / len(losses)
    return scores

def batch():
    row = int(rng.integers(0, 16000))
    start = int(rng.integers(0, 1024 - SEQ))
    window = np.asarray(
        train[row, start:start + SEQ + 1],
        dtype=np.int64
    ).copy()
    ids = torch.from_numpy(window).cuda()
    assert int(ids.max()) < cfg.vocab_size
    return ids[:-1][None, :], ids[1:][None, :]

def forward_checkpointed(ids):
    hidden = model.embed(ids)
    for block in model.blocks:
        hidden = checkpoint(block, hidden, use_reentrant=False)
    return model.lm_head(model.final_norm(hidden))

baseline = evaluate()
print("PILOT_BASELINE_CE", json.dumps(baseline), flush=True)

for local_step in range(1, STEPS + 1):
    p = local_step / STEPS

    threshold_mix = min(1.0, 2.0 * p)
    scale_strength = 0.10 * p
    temperature = math.exp(math.log(0.05) * p)
    soft_fraction = 0.05 * math.sin(math.pi * p)

    count = configure_labs_pqh(
        model,
        threshold_mix=threshold_mix,
        scale_strength=scale_strength,
        soft_fraction=max(0.0, soft_fraction),
        temperature=max(0.05, temperature),
    )
    assert count == 64, f"Unexpected BitLinear count: {count}"

    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_ce = 0.0

    for _ in range(ACCUM):
        x, y = batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_checkpointed(x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, cfg.vocab_size),
                y.reshape(-1)
            )
        total_ce += float(loss.detach())
        (loss / ACCUM).backward()

    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0
    )
    assert math.isfinite(float(grad)), "Nonfinite gradient"
    optimizer.step()

    if local_step == 1 or local_step % 25 == 0:
        print(
            f"ADAPT_STEP={local_step}/{STEPS} "
            f"CE={total_ce / ACCUM:.5f} "
            f"GRAD={float(grad):.4f} "
            f"THRESHOLD_MIX={threshold_mix:.3f} "
            f"SCALE_STRENGTH={scale_strength:.3f} "
            f"SOFT_FRACTION={soft_fraction:.4f}",
            flush=True
        )

final_ce = evaluate()
delta = {
    lang: final_ce[lang] - baseline[lang]
    for lang in baseline
}
print("PILOT_AFTER_CE", json.dumps(final_ce), flush=True)
print("PILOT_CE_DELTA", json.dumps(delta), flush=True)

schedule = {
    "threshold_mix": 1.0,
    "scale_strength": 0.10,
    "soft_fraction": 0.0,
    "temperature": 0.05,
    "base_step": 50000,
    "adaptation_steps": STEPS,
    "lr": LR,
}

report = {
    "source_checkpoint_step": 50000,
    "new_checkpoint_step": 50100,
    "baseline_ce": baseline,
    "after_ce": final_ce,
    "delta_ce": delta,
    "schedule": schedule,
    "teacher_distillation": False,
    "training_data": str(cache_path),
    "validation_windows_per_language": VWINDOWS,
}

report_path = OUT / "validation_report.json"
report_path.write_text(json.dumps(report, indent=2))

acceptable = all(
    math.isfinite(v) and v <= 0.10 for v in delta.values()
)

if not acceptable:
    print("PILOT_REGRESSION_GATE_FAILED", flush=True)
    print("Protected 50K checkpoint remains unchanged.", flush=True)
    raise SystemExit(2)

print("Saving independent adaptation checkpoint...", flush=True)

temp = OUT / "latest.pt.tmp"
dest = OUT / "latest.pt"
assert shutil.disk_usage(ROOT).free > 18 * 2**30

torch.save({
    "step": 50100,
    "config": cfg.__dict__,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "rng_state": rng.bit_generator.state,
    "torch_rng_state": torch.get_rng_state(),
    "cuda_rng_state": torch.cuda.get_rng_state(),
    "labs_pqh_schedule": schedule,
    "source_checkpoint": str(SOURCE),
}, temp)

os.replace(temp, dest)

print("PILOT_CHECKPOINT_SAVED", dest, flush=True)
print("SUTRADHAR_LABS_PQH_100STEP_COMPLETE", flush=True)
