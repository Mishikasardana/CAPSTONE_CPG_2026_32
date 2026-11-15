from datetime import datetime
from zoneinfo import ZoneInfo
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

SOURCE = ROOT / "runs/sutradhar_labs_pqh_overnight_v1/latest.pt"
OUT = ROOT / "runs/sutradhar_original_tok_v2_100step"
CACHE_DIR = ROOT / "packed/multilingual_v2_pilot_32m_8000"
STEPS = 100
SEQ = 256
ACCUM = 4
LR = 1e-6
SEED = 2026
VWINDOWS = 24

assert SOURCE.is_file()
assert torch.cuda.is_available()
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

assert cache_path.stat().st_size == 32768000 * 2

digest = hashlib.sha256()
with cache_path.open("rb") as fh:
    for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
        digest.update(chunk)
assert digest.hexdigest() == manifest["mixed_cache_sha256"]

train = np.memmap(
    cache_path, dtype=np.uint16, mode="r", shape=(32000, 1024)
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
LATEST = OUT / "latest.pt"
TEMP = OUT / "latest.pt.tmp"

assert not TEMP.exists(), (
    "Incomplete temporary checkpoint exists; inspect before resuming"
)

LOAD = LATEST if LATEST.is_file() else SOURCE
print("RESUME_PATH", LOAD, flush=True)

state = torch.load(
    LOAD, map_location="cpu", mmap=True, weights_only=False
)
assert 69600 <= state["step"] <= 69700

loaded_step = int(state["step"])
start_local = loaded_step - 69600

saved_schedule = state.get("labs_pqh_schedule")
assert isinstance(saved_schedule, dict)
assert saved_schedule["threshold_mix"] == 1.0
assert saved_schedule["scale_strength"] == 0.10
assert saved_schedule["soft_fraction"] == 0.0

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

assert "rng_state" in state
rng.bit_generator.state = state["rng_state"]

if "torch_rng_state" in state:
    torch.set_rng_state(state["torch_rng_state"])

if "cuda_rng_state" in state:
    torch.cuda.set_rng_state(state["cuda_rng_state"])

del state

count = configure_labs_pqh(
    model,
    threshold_mix=1.0,
    scale_strength=0.10,
    soft_fraction=0.0,
    temperature=0.05,
)
assert count == 64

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
    row = int(rng.integers(0, 32000))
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


BASELINE_FILE = OUT / "baseline_24_windows.json"
REPORT = OUT / "progress.json"

if BASELINE_FILE.exists():
    baseline = json.loads(BASELINE_FILE.read_text())
else:
    assert start_local == 0, "Missing original baseline for resume"
    baseline = evaluate()
    BASELINE_FILE.write_text(json.dumps(baseline, indent=2))

print("OVERNIGHT_START_STEP", loaded_step, flush=True)
print("OVERNIGHT_BASELINE_CE", json.dumps(baseline), flush=True)

if start_local == STEPS:
    print("OVERNIGHT_ALREADY_COMPLETE", flush=True)
    raise SystemExit(0)

GATE = 0.05


IST = ZoneInfo("Asia/Kolkata")
DEADLINE = datetime(2099, 1, 1, 0, 0, tzinfo=IST)

print("CONTINUATION_DEADLINE_IST", DEADLINE.isoformat(),
      flush=True)

if datetime.now(IST) >= DEADLINE:
    print("10AM_DEADLINE_ALREADY_REACHED", flush=True)
    raise SystemExit(0)

for local_step in range(start_local + 1, STEPS + 1):
    if datetime.now(IST) >= DEADLINE:
        print(
            "TIME_LIMIT_REACHED_AT_STEP",
            69600 + local_step - 1,
            flush=True
        )
        print(
            "LAST_ACCEPTED_CHECKPOINT",
            LATEST if LATEST.exists() else SOURCE,
            flush=True
        )
        break
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0

    for _ in range(ACCUM):
        x, y = batch()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_checkpointed(x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, cfg.vocab_size),
                y.reshape(-1)
            )

        total_loss += float(loss.detach())
        (loss / ACCUM).backward()

    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0
    )

    if not math.isfinite(float(grad)):
        print("STOP_NONFINITE_GRADIENT", local_step, flush=True)
        raise SystemExit(2)

    optimizer.step()

    absolute_step = 69600 + local_step

    if local_step == start_local + 1 or local_step % 100 == 0:
        print(
            "TRAIN_STEP",
            absolute_step,
            "CE", round(total_loss / ACCUM, 5),
            "GRAD", round(float(grad), 4),
            flush=True
        )

    if local_step % 500 != 0 and local_step != STEPS:
        continue

    scores = evaluate()
    delta = {
        language: scores[language] - baseline[language]
        for language in baseline
    }

    print("EVAL_STEP", absolute_step, flush=True)
    print("EVAL_CE", json.dumps(scores), flush=True)
    print("EVAL_DELTA", json.dumps(delta), flush=True)

    acceptable = all(
        math.isfinite(value) and value <= GATE
        for value in delta.values()
    )

    progress = {
        "step": absolute_step,
        "baseline_ce": baseline,
        "current_ce": scores,
        "delta_ce": delta,
        "gate": GATE,
        "accepted": acceptable,
        "teacher_distillation": False,
        "quantization": {
            "threshold_mix": 1.0,
            "scale_strength": 0.10,
            "soft_fraction": 0.0,
            "temperature": 0.05
        }
    }

    tmp_report = REPORT.with_suffix(".json.tmp")
    tmp_report.write_text(json.dumps(progress, indent=2))
    os.replace(tmp_report, REPORT)

    if not acceptable:
        print(
            "AUTOMATIC_STOP_VALIDATION_REGRESSION",
            absolute_step,
            flush=True
        )
        print(
            "LAST_ACCEPTED_CHECKPOINT",
            LATEST if LATEST.exists() else SOURCE,
            flush=True
        )
        raise SystemExit(2)

    assert shutil.disk_usage(ROOT).free > 18 * 2**30, (
        "Insufficient free disk for atomic checkpoint replacement"
    )

    schedule = {
        "threshold_mix": 1.0,
        "scale_strength": 0.10,
        "soft_fraction": 0.0,
        "temperature": 0.05,
        "base_step": 69600,
        "adaptation_steps": local_step,
        "lr": LR,
    }

    torch.save({
        "step": absolute_step,
        "config": cfg.__dict__,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng_state": rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
        "labs_pqh_schedule": schedule,
        "source_checkpoint": str(SOURCE),
    }, TEMP)

    os.replace(TEMP, LATEST)

    print("CHECKPOINT_SAVED", absolute_step, flush=True)

print("SUTRADHAR_10AM_CONTINUATION_EXITED", flush=True)
