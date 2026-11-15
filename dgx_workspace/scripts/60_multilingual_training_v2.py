import json
import os
import random
import hashlib
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

ROOT = Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
sys.path.insert(0, str(ROOT / "scripts"))

from sutradhar_bitnet_model_v2 import Config, SutradharBitNet

BASELINE = ROOT / (
    "runs/sutradhar_bitnet_1b_multilingual_extension_v1/latest.pt"
)
CACHE_DIR = ROOT / "packed/multilingual_v1"
CACHE = CACHE_DIR / "train_1024.bin"
OUT = ROOT / "runs/sutradhar_bitnet_1b_multilingual_training_v2"

OUT.mkdir(parents=True, exist_ok=True)

STEPS = 5000
SEQ = 256
ACCUM = 4
LR = 1e-5
VAL_WINDOWS = 24
SEED = 2026

assert BASELINE.is_file()
assert CACHE.is_file()
assert torch.cuda.is_available()
assert shutil.disk_usage(ROOT).free > 18 * 2**30

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

device = "cuda"

tok = AutoTokenizer.from_pretrained(
    str(ROOT / "tokenizer/sutradhar_hf"),
    local_files_only=True,
    use_fast=True
)

assert len(tok) == 32000
assert tok.bos_token_id == 0
assert tok.eos_token_id == 1
assert tok.pad_token_id == 2

manifest = json.loads(
    (CACHE_DIR / "manifest.json").read_text()
)

assert manifest["total_blocks"] == 16000
assert manifest["total_token_positions"] == 16384000
assert CACHE.stat().st_size == 16384000 * 2

h = hashlib.sha256()
with CACHE.open("rb") as f:
    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
        h.update(chunk)

assert h.hexdigest() == manifest["mixed_cache_sha256"]

train = np.memmap(
    CACHE, dtype=np.uint16,
    mode="r", shape=(16000, 1024)
)

def get_texts(path, lang=None, capacity=1200):
    chosen = []
    seen = 0
    random_gen = random.Random(SEED)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            obj = json.loads(line)

            if lang is not None and obj.get("lang") != lang:
                continue

            text = obj.get("text", "")

            if not isinstance(text, str) or len(text.strip()) < 20:
                continue

            seen += 1
            if len(chosen) < capacity:
                chosen.append(text)
            else:
                index = random_gen.randrange(seen)
                if index < capacity:
                    chosen[index] = text

    assert chosen, f"No validation records found: {path}"
    random_gen.shuffle(chosen)

    return chosen

heldout = ROOT / "data/balanced_ablation_heldout.jsonl"

sources = {
    "hi": get_texts(heldout, "hi"),
    "pa": get_texts(heldout, "pa"),
    "hinglish": get_texts(
        ROOT / "data/hindenglish_pilot_v1/validation.jsonl"
    ),
    "en": get_texts(
        ROOT / "data/english_pilot_v1/validation.jsonl"
    )
}

validation = {}

for lang, texts in sources.items():
    needed = VAL_WINDOWS * (SEQ + 1)
    packed = []

    for start in range(0, len(texts), 128):
        encoded = tok(
            texts[start:start + 128],
            add_special_tokens=False
        )["input_ids"]

        for ids in encoded:
            packed.extend(ids)
            packed.append(1)

            if len(packed) >= needed:
                break

        if len(packed) >= needed:
            break

    assert len(packed) >= needed, (
        f"Insufficient validation tokens for {lang}"
    )

    arr = np.asarray(
        packed[:needed], dtype=np.int64
    ).reshape(VAL_WINDOWS, SEQ + 1)

    assert arr.min() >= 0 and arr.max() < 32000

    validation[lang] = torch.from_numpy(arr.copy())
    print(
        "VALIDATION_READY",
        lang,
        "windows=", VAL_WINDOWS,
        flush=True
    )

del sources

print("Loading protected 26K checkpoint...", flush=True)

resume_file = OUT / "latest.pt"
load_path = resume_file if resume_file.exists() else BASELINE
print("RESUME_PATH:", load_path, flush=True)

state = torch.load(
    load_path,
    map_location="cpu",
    weights_only=False,
    mmap=True
)

assert 27500 <= state["step"] <= 32500

cfg = Config(**state["config"])
assert cfg.vocab_size == 32000

model = SutradharBitNet(cfg).to(device)
model.load_state_dict(state["model"])

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=0.1,
    fused=True
)

optimizer.load_state_dict(state["optimizer"])
rng.bit_generator.state = state["rng_state"]
start_step = state["step"] - 27500
print("EXTENSION_START_STEP:", start_step, flush=True)

for group in optimizer.param_groups:
    group["lr"] = LR

del state

def forward(ids, training):
    x = model.embed(ids)

    for block in model.blocks:
        if training:
            x = checkpoint(
                block, x, use_reentrant=False
            )
        else:
            x = block(x)

    return model.lm_head(model.final_norm(x))

@torch.no_grad()
def evaluate():
    model.eval()
    results = {}

    for lang, examples in validation.items():
        total = 0.0
        count = 0

        for item in examples:
            x = item[:-1].unsqueeze(0).to(device)
            y = item[1:].unsqueeze(0).to(device)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):
                logits = forward(x, training=False)

            loss = F.cross_entropy(
                logits.float().reshape(-1, 32000),
                y.reshape(-1)
            )

            total += float(loss)
            count += 1

        results[lang] = total / count

    model.train()
    return results

print("=== SUTRADHAR MULTILINGUAL PILOT ===", flush=True)
print("Starting checkpoint step:", 27500 + start_step, flush=True)
print("Learning rate:", LR, flush=True)
print("Teacher distillation: DISABLED", flush=True)
print("Original SUTRADHAR vocab:", 32000, flush=True)

before = evaluate()

print("BASELINE_PER_LANGUAGE_CE:",
      json.dumps(before), flush=True)

model.train()
started = time.monotonic()

for step in range(start_step + 1, STEPS + 1):
    optimizer.zero_grad(set_to_none=True)
    losses = []

    for _ in range(ACCUM):
        block_id = int(rng.integers(0, 16000))
        offset = int(rng.integers(0, 1024 - SEQ))

        ids = np.asarray(
            train[
                block_id,
                offset:offset + SEQ + 1
            ], dtype=np.int64
        )

        x = torch.tensor(
            ids[:-1].copy(),
            device=device
        ).unsqueeze(0)

        y = torch.tensor(
            ids[1:].copy(),
            device=device
        ).unsqueeze(0)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        ):
            logits = forward(x, training=True)

        ce = F.cross_entropy(
            logits.float().reshape(-1, 32000),
            y.reshape(-1)
        )

        assert torch.isfinite(ce).item()
        (ce / ACCUM).backward()

        losses.append(float(ce.detach()))

    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )
    assert torch.isfinite(grad).item()

    optimizer.step()

    if step % 300 == 0 and step < STEPS:
        intermediate = evaluate()
        print(
            "INTERMEDIATE_PER_LANGUAGE_CE",
            step,
            json.dumps(intermediate),
            flush=True
        )

        temporary = OUT / "latest.pt.tmp"
        destination = OUT / "latest.pt"

        torch.save({
            "step": 27500 + step,
            "config": cfg.__dict__,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng_state": rng.bit_generator.state
        }, temporary)

        os.replace(temporary, destination)

        print(
            "INTERMEDIATE_CHECKPOINT_SAVED",
            27500 + step,
            flush=True
        )

    if step == 1 or step % 25 == 0:
        print(
            f"PILOT_STEP={step}/{STEPS} "
            f"CE={sum(losses)/len(losses):.5f} "
            f"GRAD={float(grad):.4f} "
            f"GPU_GB={torch.cuda.max_memory_allocated()/2**30:.2f} "
            f"ELAPSED_SEC={time.monotonic()-started:.1f}",
            flush=True
        )

after = evaluate()

print("AFTER_PER_LANGUAGE_CE:",
      json.dumps(after), flush=True)

changes = {
    lang: after[lang] - before[lang]
    for lang in before
}

print("CE_CHANGE_NEGATIVE_IS_BETTER:",
      json.dumps(changes), flush=True)

summary = {
    "starting_step": 27500,
    "pilot_steps": STEPS,
    "training_token_positions": STEPS * ACCUM * SEQ,
    "learning_rate": LR,
    "validation_windows_per_language": VAL_WINDOWS,
    "baseline_ce": before,
    "after_ce": after,
    "ce_change": changes,
    "source_checkpoint": str(BASELINE),
    "training_cache": str(CACHE),
    "tokenizer": "SUTRADHAR original 32K",
    "status": "Pilot, not promoted to final model"
}

(OUT / "metrics.json").write_text(
    json.dumps(summary, indent=2)
)

temp = OUT / "latest.pt.tmp"
dest = OUT / "latest.pt"

torch.save({
    "step": 27500 + STEPS,
    "pilot_steps": STEPS,
    "config": cfg.__dict__,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "rng_state": rng.bit_generator.state,
    "source_checkpoint": str(BASELINE)
}, temp)

os.replace(temp, dest)

print("PILOT_CHECKPOINT_SAVED:", dest, flush=True)
print("MULTILINGUAL_PILOT_COMPLETE", flush=True)
