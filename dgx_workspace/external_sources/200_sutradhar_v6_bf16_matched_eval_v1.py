from pathlib import Path
import datetime, hashlib, importlib.util
import json, math, os, statistics, sys, time

os.umask(0o077)
ROOT = Path(__file__).resolve().parents[1]

INP = ROOT / "runs/sutradhar_197_hindi_punjabi_v6_benchmark_v1"
OUT = ROOT / "runs/sutradhar_200_v6_bf16_matched_gpu_v1"

V6 = ROOT / (
    "runs/sutradhar_148_deadline_inference_export_v1/"
    "checkpoint_step_77420_inference_only.pt"
)
REF167 = ROOT / "external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py"
REF170 = ROOT / "runs/sutradhar_170_strict_passage_matched_gpu_v1/report.json"
REFWIN = ROOT / "runs/sutradhar_169_strict_passage_filtered_v1/evaluation_tokens_PRIVATE.pt"
CANDIDATES = ROOT / (
    "runs/sutradhar_196_matched_benchmark_candidates_v1/"
    "matched_eval_candidates_PRIVATE.jsonl"
)

for p in (V6, REF167, REF170, REFWIN, CANDIDATES,
          INP / "evaluation_tokens_PRIVATE.pt",
          INP / "scored_sample_ids_PRIVATE.json"):
    assert p.is_file(), f"MISSING {p}"

assert not OUT.exists(), f"Already exists: {OUT}"

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

assert torch.cuda.is_available(), "CUDA required"
torch.manual_seed(2026)
torch.set_grad_enabled(False)
torch.backends.cudnn.benchmark = False

sys.path.insert(0, str(ROOT / "scripts"))
from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
from sutradhar_labs_pqh_v1 import configure_labs_pqh

def load_py(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

windows = torch.load(
    INP / "evaluation_tokens_PRIVATE.pt",
    map_location="cpu", weights_only=True
)
ids = json.loads(
    (INP / "scored_sample_ids_PRIVATE.json").read_text()
)

assert set(windows) == {"hi", "pa"}
assert set(ids) == {"hi", "pa"}

print("LOADING_TOKENIZER", flush=True)
tok = AutoTokenizer.from_pretrained(
    str(ROOT / "tokenizer/sutradhar_hf"),
    local_files_only=True, use_fast=True
)

candidates = {}
with CANDIDATES.open(encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        candidates[row["sample_id"]] = row

for lang in ("hi", "pa"):
    tensor = windows[lang]
    assert tensor.ndim == 2 and tensor.shape[1] == 33
    assert len(ids[lang]) == tensor.shape[0]

    for i, sample_id in enumerate(ids[lang]):
        row = candidates[sample_id]
        assert row["language"] == lang
        expected = tok.encode(
            row["text"], add_special_tokens=False
        )[:33]
        assert expected == tensor[i].tolist(), (
            f"Token mismatch: {lang}, {sample_id}"
        )

    print(
        "VERIFIED_INPUT", lang,
        "DOCUMENTS", len(ids[lang]),
        "TARGETS_EACH", 32,
        flush=True
    )

reader = load_py(REF167, "sutradhar167_for198")

print("LOADING_V6_MODEL", flush=True)
start = time.perf_counter()

model, _ = reader.load_checkpoint(
    V6, 77420, torch, Config, SutradharBitNet,
    configure_labs_pqh
)
model.eval()

settings = dict(
    threshold_mix=1.0,
    scale_strength=0.10,
    soft_fraction=0.0,
    temperature=0.05
)

assert configure_labs_pqh(model, **settings) == 64
device = next(model.parameters()).device

def score_window(tokens):
    assert tokens.ndim == 1 and len(tokens) >= 2

    seq = tokens.unsqueeze(0).to(device)
    x = seq[:, :-1]
    y = seq[:, 1:]

    with torch.inference_mode(), torch.autocast(
        'cuda', dtype=torch.bfloat16
    ):
        logits = model(x)

        expected_shape = (1, x.shape[1], 32000)
        if not isinstance(logits, torch.Tensor):
            raise TypeError(
                f"Expected logits tensor; received {type(logits)}"
            )

        if tuple(logits.shape) != expected_shape:
            raise ValueError(
                f"Logits shape {tuple(logits.shape)} "
                f"!= {expected_shape}"
            )

        ce = F.cross_entropy(
            logits.float().reshape(-1, 32000),
            y.reshape(-1),
            reduction="mean"
        )

    value = float(ce.item())
    assert math.isfinite(value)
    return value

# Verify this scorer against an existing 256-target evaluation.
print("CHECKING_AGAINST_SCRIPT_170", flush=True)

old = json.loads(REF170.read_text())
old_windows = torch.load(
    REFWIN, map_location="cpu", weights_only=True
)

reference = float(
    old["results"]["v6_77420__labs_full_checkpoint"]
       ["validation"]["hi"]["per_window_ce"][0]
)
recomputed = score_window(old_windows["hi"][0])
difference = abs(reference - recomputed)

print("SCRIPT170_REFERENCE_CE", reference, flush=True)
print("SCRIPT198_RECOMPUTED_CE", recomputed, flush=True)
print("REFERENCE_ABSOLUTE_DIFFERENCE", difference, flush=True)

if difference > 0.0005:
    raise RuntimeError(
        "LOSS_SCORER_MISMATCH_WITH_SCRIPT170; "
        "do not publish new CE until investigated"
    )

print("REFERENCE_SCORER_VALIDATED", flush=True)

results = {}
private_scores = []

for lang in ("hi", "pa"):
    losses = []

    for i, sample_id in enumerate(ids[lang]):
        ce = score_window(windows[lang][i])
        losses.append(ce)
        private_scores.append({
            "sample_id": sample_id,
            "language": lang,
            "target_tokens": 32,
            "cross_entropy_nats_per_token": ce
        })

        if (i + 1) % 16 == 0 or (i + 1) == len(ids[lang]):
            print(
                "SCORING_PROGRESS", lang,
                i + 1, "/", len(ids[lang]),
                flush=True
            )

    mean = statistics.mean(losses)

    results[lang] = {
        "documents": len(losses),
        "targets_per_document": 32,
        "total_target_tokens": 32 * len(losses),
        "mean_cross_entropy_nats_per_token": mean,
        "perplexity": math.exp(mean)
    }

    print(
        "V6_RESULT", lang,
        "DOCS", len(losses),
        "CE", round(mean, 6),
        "PPL", round(math.exp(mean), 4),
        flush=True
    )

report = {
    "experiment": "SUTRADHAR_200",
    "created_utc": datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat(),
    "checkpoint_step": 77420,
    "forward_precision": "torch.autocast(cuda, bfloat16)",
    "loss_precision": "float32",
    "checkpoint_sha256": sha256(V6),
    "source_candidates_sha256": sha256(CANDIDATES),
    "scored_tensor_sha256": sha256(
        INP / "evaluation_tokens_PRIVATE.pt"
    ),
    "reference_scorer_difference": difference,
    "reference_scorer_validated": True,
    "frozen_labs_settings": settings,
    "results": results,
    "elapsed_seconds": round(time.perf_counter() - start, 2),
    "training_performed": False,
    "independent_holdout_proven": False,
    "external_baseline_completed": False,
    "limitations": [
        "Test provenance not independently established",
        "Exact whole-document overlap screening only",
        "32 SUTRADHAR target tokens per selected document",
        "Unequal language sample counts",
        "No independent baseline on matched text",
        "Not a causal train-time ablation",
        "Cross-tokenizer CE comparisons are not valid"
    ]
}

OUT.mkdir(parents=True, exist_ok=False)

(OUT / "report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n"
)

with (OUT / "per_document_scores_PRIVATE.jsonl").open(
    "x", encoding="utf-8"
) as f:
    for row in private_scores:
        f.write(json.dumps(row) + "\n")

print("REPORT", OUT / "report.json")
print("SUTRADHAR_200_V6_BF16_GPU_SCORING_COMPLETE")
