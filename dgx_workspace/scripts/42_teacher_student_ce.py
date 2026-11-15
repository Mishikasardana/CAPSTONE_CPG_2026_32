import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ROOT = Path("/workspace/SUTRADHAR_1B_A100_PHASE1")

TEACHER = Path(
    "/workspace/Capstone/teacher_poc/runs/"
    "sustained_cpt_80m_v1/stage_candidate"
)

VAL = ROOT / "packed/validation_1024.bin"

torch.set_float32_matmul_precision("high")

print("Loading existing Qwen teacher...", flush=True)

teacher = AutoModelForCausalLM.from_pretrained(
    str(TEACHER),
    local_files_only=True,
    dtype=torch.bfloat16
).to("cuda").eval()

assert teacher.get_output_embeddings().weight.shape[0] == 32003

data = np.memmap(VAL, dtype=np.uint16, mode="r")
assert len(data) % 1024 == 0

rng = np.random.default_rng(12345)
losses = []

print("=== ALIGNED VALIDATION COMPARISON ===", flush=True)

with torch.inference_mode():
    for i in range(4):
        row = int(rng.integers(0, len(data) // 1024))
        start = int(rng.integers(0, 512))

        chunk = np.array(
            data[row * 1024 + start:
                 row * 1024 + start + 513],
            dtype=np.int64
        )

        x = torch.tensor(
            chunk[:-1], device="cuda"
        ).unsqueeze(0)

        y = torch.tensor(
            chunk[1:], device="cuda"
        ).unsqueeze(0)

        assert int(x.max()) < 32000
        assert int(y.max()) < 32000

        # Map SUTRADHAR special-token inputs to
        # teacher-specific special-token inputs.
        teacher_x = x.clone()
        teacher_x[x == 0] = 32001
        teacher_x[x == 1] = 32002
        teacher_x[x == 2] = 32000

        logits = teacher(
            input_ids=teacher_x
        ).logits.float()

        # Keep SUTRADHAR's 32000 output categories.
        aligned = logits[..., :32000].clone()

        # Merge teacher's additional EOS probability
        # into SUTRADHAR EOS ID 1.
        aligned[..., 1] = torch.logaddexp(
            aligned[..., 1],
            logits[..., 32002]
        )

        loss = F.cross_entropy(
            aligned.reshape(-1, 32000),
            y.reshape(-1)
        )

        losses.append(float(loss))
        print(
            f"Validation sample {i+1}/4: "
            f"teacher CE={float(loss):.5f}",
            flush=True
        )

teacher_loss = sum(losses) / len(losses)

print("\n=== RESULT ===")
print("Qwen teacher aligned validation CE:",
      round(teacher_loss, 5))
print("BitNet student validation CE at 20K: 4.31493")

if teacher_loss < 4.31493:
    print("TEACHER_BETTER_ON_MATCHED_VALIDATION")
else:
    print("TEACHER_NOT_BETTER_ON_MATCHED_VALIDATION")

result = {
    "teacher_aligned_ce": teacher_loss,
    "student_20k_ce_reported": 4.314926743507385,
    "same_validation_sampling_seed": 12345,
    "teacher_eos_mapped_to_student_id": 1,
    "student_tokenizer": "SUTRADHAR 32K"
}

out = ROOT / "configs/bitnet_teacher_vs_student_20k.json"
out.write_text(json.dumps(result, indent=2))

print("Saved:", out)
print("DISTILLATION_READINESS_TEST_COMPLETE")
