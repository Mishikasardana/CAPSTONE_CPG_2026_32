import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
sys.path.insert(0, str(ROOT / "scripts"))

from sutradhar_bitnet_model_v2 import Config, SutradharBitNet

RUN = ROOT / "runs/sutradhar_bitnet_1b_cpt_v1"
RUN.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = ROOT / "packed/train_1024.bin"
VAL_CANDIDATES = [
    ROOT / "packed/val_1024.bin",
    ROOT / "packed/validation_1024.bin",
    ROOT / "packed/heldout_1024.bin",
]

CKPT = RUN / "latest.pt"
SEQ = 512
ACCUM = 8
MAX_STEPS = int(os.environ.get("BITNET_MAX_STEPS", "4000"))
LR = 1e-4
BLOCK_SIZE = 1024

stop_requested = False

def request_stop(signum, frame):
    global stop_requested
    stop_requested = True
    print("Stop requested; saving after current step.", flush=True)

signal.signal(signal.SIGTERM, request_stop)
signal.signal(signal.SIGINT, request_stop)

assert torch.cuda.is_available(), "CUDA GPU required"
assert TRAIN_FILE.is_file(), TRAIN_FILE

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.set_float32_matmul_precision("high")

device = torch.device("cuda")
rng = np.random.default_rng(2026)

train_data = np.memmap(TRAIN_FILE, mode="r", dtype=np.uint16)
assert len(train_data) % BLOCK_SIZE == 0
n_rows = len(train_data) // BLOCK_SIZE
assert n_rows >= 32, "Insufficient training blocks"

val_path = next((p for p in VAL_CANDIDATES if p.exists()), None)

if val_path:
    val_data = np.memmap(val_path, mode="r", dtype=np.uint16)
    assert len(val_data) % BLOCK_SIZE == 0
    train_lo, train_hi = 0, n_rows
    val_lo, val_hi = 0, len(val_data) // BLOCK_SIZE
    assert val_hi > 0
    val_source = str(val_path)
else:
    val_data = train_data
    val_rows = max(16, n_rows // 100)
    train_lo, train_hi = 0, n_rows - val_rows
    val_lo, val_hi = train_hi, n_rows
    val_source = "last training-file blocks, excluded from training"

assert train_hi > train_lo

def sample(data, low, high, generator):
    row = int(generator.integers(low, high))
    start = int(generator.integers(0, BLOCK_SIZE - SEQ))
    offset = row * BLOCK_SIZE + start
    chunk = np.array(
        data[offset:offset + SEQ + 1], dtype=np.int64
    )
    assert chunk.size == SEQ + 1
    assert int(chunk.max()) < 32000
    ids = torch.from_numpy(chunk).to(device)
    return ids[:-1][None, :], ids[1:][None, :]

cfg = Config()
model = SutradharBitNet(cfg).to(device)
model.train()

params = sum(p.numel() for p in model.parameters())
assert params == 1_038_845_952, params

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=0.1,
    fused=True
)

def forward(ids):
    x = model.embed(ids)
    for block in model.blocks:
        x = checkpoint(block, x, use_reentrant=False)
    return model.lm_head(model.final_norm(x))

def get_loss(x, y):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = forward(x)
        loss = F.cross_entropy(
            logits.float().reshape(-1, cfg.vocab_size),
            y.reshape(-1)
        )
    return loss

def save(step):
    state = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "config": cfg.__dict__,
    }
    temporary = RUN / "latest.pt.tmp"
    torch.save(state, temporary)
    os.replace(temporary, CKPT)
    print(f"CHECKPOINT_SAVED step={step}", flush=True)

@torch.no_grad()
def validate():
    model.eval()
    losses = []
    generator = np.random.default_rng(12345)
    for _ in range(4):
        x, y = sample(val_data, val_lo, val_hi, generator)
        value = get_loss(x, y)
        losses.append(float(value))
    model.train()
    return sum(losses) / len(losses)

step = 0

if CKPT.is_file():
    print("RESUMING FROM:", CKPT, flush=True)
    state = torch.load(
        CKPT, map_location="cpu", weights_only=False
    )
    assert state["config"] == cfg.__dict__
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["numpy_rng"]
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    step = int(state["step"])
    del state

print("=== SUTRADHAR BITNET-1B TRAINING ===", flush=True)
print("Parameters:", params, flush=True)
print("GPU:", torch.cuda.get_device_name(), flush=True)
print("Training blocks:", train_hi - train_lo, flush=True)
print("Validation source:", val_source, flush=True)
print("Starting step:", step, flush=True)
print("Target optimizer steps:", MAX_STEPS, flush=True)
print("Tokens per optimizer step:", SEQ * ACCUM, flush=True)
print("Student tokenizer vocabulary:", cfg.vocab_size, flush=True)
print("Teacher distillation: DISABLED pending EOS remap", flush=True)

metrics = RUN / "metrics.jsonl"
last_time = time.monotonic()

while step < MAX_STEPS:
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0

    for _ in range(ACCUM):
        x, y = sample(train_data, train_lo, train_hi, rng)
        loss = get_loss(x, y)
        assert torch.isfinite(loss).item(), "Nonfinite loss"

        (loss / ACCUM).backward()
        total_loss += float(loss.detach())

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )

    assert torch.isfinite(grad_norm).item(), "Nonfinite gradient"

    optimizer.step()
    step += 1

    if step == 1 or step % 10 == 0:
        elapsed = time.monotonic() - last_time
        print(
            f"STEP={step} LOSS={total_loss / ACCUM:.5f} "
            f"GRAD={float(grad_norm):.4f} "
            f"GPU_GB={torch.cuda.max_memory_allocated()/2**30:.2f} "
            f"INTERVAL_SEC={elapsed:.1f}",
            flush=True
        )
        last_time = time.monotonic()

    if step % 100 == 0:
        val_loss = validate()
        row = {
            "step": step,
            "train_loss": total_loss / ACCUM,
            "validation_loss": val_loss,
            "tokens_seen": step * SEQ * ACCUM
        }
        with metrics.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("VALIDATION:", json.dumps(row), flush=True)

    if (
        step == 10
        or step % 100 == 0
        or stop_requested
        or step == MAX_STEPS
    ):
        save(step)

    if stop_requested:
        print("STOPPED_SAFELY", flush=True)
        break

if step == MAX_STEPS:
    print("BITNET_1B_TRAINING_TARGET_COMPLETE", flush=True)
