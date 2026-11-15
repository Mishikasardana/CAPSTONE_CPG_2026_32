import json
import os
import sys
import time
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

ROOT = Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
sys.path.insert(0, str(ROOT / "scripts"))

from sutradhar_bitnet_model_v2 import Config, SutradharBitNet

SOURCE = ROOT / "runs/sutradhar_bitnet_1b_cpt_v1/latest.pt"
TEACHER_PATH = Path(
    "/workspace/Capstone/teacher_poc/runs/"
    "sustained_cpt_80m_v1/stage_candidate"
)
TRAIN = ROOT / "packed/train_1024.bin"
VAL = ROOT / "packed/validation_1024.bin"
OUT = ROOT / "runs/sutradhar_bitnet_1b_ce_control_v1"
OUT.mkdir(parents=True, exist_ok=True)

STEPS = 30
SEQ = 256
ACCUM = 2
TEMPERATURE = 2.0
KD_WEIGHT = 0.0

assert torch.cuda.is_available()
assert SOURCE.is_file()
assert VAL.is_file()
assert TRAIN.is_file()
assert shutil.disk_usage(ROOT).free > 18 * 2**30, (
    "Need at least 18 GiB free disk space"
)

torch.manual_seed(2026)
torch.set_float32_matmul_precision("high")
device = "cuda"
rng = np.random.default_rng(2026)

train = np.memmap(TRAIN, dtype=np.uint16, mode="r")
val = np.memmap(VAL, dtype=np.uint16, mode="r")

assert len(train) % 1024 == 0
assert len(val) % 1024 == 0

def sample(data, generator):
    row = int(generator.integers(0, len(data) // 1024))
    offset = int(generator.integers(0, 1024 - SEQ))
    start = row * 1024 + offset
    ids = np.array(
        data[start:start + SEQ + 1],
        dtype=np.int64
    )
    assert len(ids) == SEQ + 1
    assert int(ids.max()) < 32000

    ids = torch.tensor(ids, device=device)
    return ids[:-1][None], ids[1:][None]


print("Loading SUTRADHAR 20K checkpoint...", flush=True)

state = torch.load(
    SOURCE, map_location="cpu",
    weights_only=False, mmap=True
)

assert state["step"] == 20000
cfg = Config(**state["config"])
assert cfg.vocab_size == 32000

model = SutradharBitNet(cfg).to(device)
model.load_state_dict(state["model"])

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.1,
    fused=True
)
optimizer.load_state_dict(state["optimizer"])
del state

print("Loading Qwen teacher...", flush=True)

teacher = AutoModelForCausalLM.from_pretrained(
    str(TEACHER_PATH),
    local_files_only=True,
    dtype=torch.bfloat16
).to(device).eval()

assert teacher.get_output_embeddings().weight.shape[0] == 32003

for parameter in teacher.parameters():
    parameter.requires_grad_(False)


def student_forward(ids, training):
    x = model.embed(ids)

    for block in model.blocks:
        if training:
            x = checkpoint(
                block, x, use_reentrant=False
            )
        else:
            x = block(x)

    return model.lm_head(model.final_norm(x))


def mapped_teacher_inputs(ids):
    # Student EOS/PAD/BOS remain 1/2/0.
    # Only the teacher's input representation changes.
    result = ids.clone()
    result[ids == 0] = 32001
    result[ids == 1] = 32002
    result[ids == 2] = 32000
    return result


def teacher_aligned_logits(ids):
    with torch.no_grad():
        teacher_ids = mapped_teacher_inputs(ids)
        logits = teacher(
            input_ids=teacher_ids
        ).logits.float()

        aligned = logits[..., :32000].clone()

        # Combine the teacher's two EOS-associated
        # output categories into student EOS ID 1.
        aligned[..., 1] = torch.logaddexp(
            logits[..., 1],
            logits[..., 32002]
        )

        # Extra teacher PAD/BOS classes are excluded;
        # softmax renormalizes the 32K student classes.
        return aligned


@torch.no_grad()
def evaluate():
    model.eval()
    generator = np.random.default_rng(12345)
    losses = []

    for _ in range(4):
        x, y = sample(val, generator)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        ):
            logits = student_forward(x, training=False)

        loss = F.cross_entropy(
            logits.float().reshape(-1, 32000),
            y.reshape(-1)
        )
        losses.append(float(loss))

    model.train()
    return sum(losses) / len(losses)


print("=== BITNET KNOWLEDGE DISTILLATION PILOT ===", flush=True)
print("Student: SUTRADHAR BitNet 1B, step 20000", flush=True)
print("Student tokenizer: original SUTRADHAR 32K", flush=True)
print("Teacher: existing Qwen checkpoint", flush=True)
print("KD weight:", KD_WEIGHT, flush=True)
print("Temperature:", TEMPERATURE, flush=True)

baseline_val = evaluate()
print(f"BEFORE_KD_VAL_CE={baseline_val:.6f}", flush=True)

model.train()
started = time.monotonic()

for step in range(1, STEPS + 1):
    optimizer.zero_grad(set_to_none=True)

    total_ce = 0.0
    total_kd = 0.0

    for _ in range(ACCUM):
        x, y = sample(train, rng)

        target_logits = teacher_aligned_logits(x)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        ):
            student_logits = student_forward(
                x, training=True
            )

        student_logits = student_logits.float()

        ce = F.cross_entropy(
            student_logits.reshape(-1, 32000),
            y.reshape(-1)
        )

        t = TEMPERATURE

        teacher_prob = F.softmax(
            target_logits / t, dim=-1
        )

        student_log_prob = F.log_softmax(
            student_logits / t, dim=-1
        )

        kd = F.kl_div(
            student_log_prob,
            teacher_prob,
            reduction="none"
        ).sum(dim=-1).mean() * t * t

        loss = (
            (1.0 - KD_WEIGHT) * ce +
            KD_WEIGHT * kd
        ) / ACCUM

        assert torch.isfinite(loss).item()
        loss.backward()

        total_ce += float(ce.detach())
        total_kd += float(kd.detach())

        del target_logits, teacher_prob
        del student_log_prob, student_logits

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )

    assert torch.isfinite(grad_norm).item()
    optimizer.step()

    if step == 1 or step % 5 == 0:
        print(
            f"KD_STEP={step}/{STEPS} "
            f"CE={total_ce / ACCUM:.5f} "
            f"KD={total_kd / ACCUM:.5f} "
            f"GRAD={float(grad_norm):.4f} "
            f"GPU_GB={torch.cuda.max_memory_allocated()/2**30:.2f} "
            f"ELAPSED_SEC={time.monotonic()-started:.1f}",
            flush=True
        )

after_val = evaluate()

print(f"BEFORE_KD_VAL_CE={baseline_val:.6f}", flush=True)
print(f"AFTER_KD_VAL_CE={after_val:.6f}", flush=True)

metrics = {
    "source_step": 20000,
    "kd_steps": STEPS,
    "student_vocab": 32000,
    "teacher_vocab": 32003,
    "kd_weight": KD_WEIGHT,
    "temperature": TEMPERATURE,
    "validation_before": baseline_val,
    "validation_after": after_val,
    "elapsed_seconds": time.monotonic() - started,
    "note": "Pilot only; no promotion to final checkpoint"
}

(OUT / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

temp = OUT / "latest.pt.tmp"
dest = OUT / "latest.pt"

torch.save({
    "source_step": 20000,
    "kd_step": STEPS,
    "config": cfg.__dict__,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "rng_state": rng.bit_generator.state
}, temp)

os.replace(temp, dest)

print("KD_PILOT_CHECKPOINT_SAVED", flush=True)
print("BITNET_KD_PILOT_COMPLETE", flush=True)
