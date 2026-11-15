from pathlib import Path
import hashlib
import json
import os
import torch

ROOT = Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
SOURCE = ROOT / "runs/sutradhar_bitnet_1b_cpt_v1/latest.pt"
OUTDIR = ROOT / "exports/sutradhar_bitnet_1b_baseline"
OUTDIR.mkdir(parents=True, exist_ok=True)

DEST = OUTDIR / "model_bf16.pt"
TEMP = OUTDIR / "model_bf16.pt.tmp"

TOKENIZER = ROOT / "tokenizer/ref_stage2.json"
HF_TOKENIZER = ROOT / "tokenizer/sutradhar_hf/tokenizer.json"

assert SOURCE.exists(), "Training checkpoint missing"
assert TOKENIZER.exists(), "SUTRADHAR tokenizer missing"
assert HF_TOKENIZER.exists(), "HF tokenizer missing"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

print("Loading completed training checkpoint...", flush=True)

ckpt = torch.load(
    SOURCE,
    map_location="cpu",
    weights_only=False,
    mmap=True
)

assert ckpt["step"] == 4000, (
    f"Expected step 4000, got {ckpt['step']}"
)

assert ckpt["config"]["vocab_size"] == 32000

print("Converting model weights to BF16...", flush=True)

weights = {
    name: tensor.to(dtype=torch.bfloat16)
    if tensor.is_floating_point() else tensor
    for name, tensor in ckpt["model"].items()
}

artifact = {
    "format": "sutradhar_pytorch_model_only_v1",
    "step": ckpt["step"],
    "config": ckpt["config"],
    "model": weights,
    "tokenizer_sha256": sha256(TOKENIZER),
    "hf_tokenizer_sha256": sha256(HF_TOKENIZER),
    "quantization": (
        "BF16 stored parameters from BitLinear "
        "quantization-aware training; NOT packed ternary"
    ),
}

print("Saving portable checkpoint...", flush=True)

torch.save(artifact, TEMP)
os.replace(TEMP, DEST)

metadata = {
    "training_steps": 4000,
    "tokens_processed": 16384000,
    "model_parameters": 1038845952,
    "vocabulary_size": 32000,
    "tokenizer": str(TOKENIZER),
    "tokenizer_sha256": artifact["tokenizer_sha256"],
    "model_file": str(DEST),
    "model_size_bytes": DEST.stat().st_size,
    "model_sha256": sha256(DEST),
    "note": (
        "BF16 model-only export. CPU runtime compatibility "
        "and ternary packing remain unverified."
    ),
}

(OUTDIR / "manifest.json").write_text(
    json.dumps(metadata, indent=2)
)

print("Export:", DEST)
print("Size GiB:", round(DEST.stat().st_size / 2**30, 3))
print("SHA256:", metadata["model_sha256"])
print("SUTRADHAR_BITNET_1B_EXPORT_COMPLETE")
