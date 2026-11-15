from pathlib import Path
import datetime as dt
import gc, hashlib, importlib.util, json, math
import os, statistics, sys, time

os.umask(0o077)
ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "runs/sutradhar_197_hindi_punjabi_v6_benchmark_v1"
BASE = ROOT / "runs/sutradhar_200_v6_bf16_matched_gpu_v1"
OUT = ROOT / "runs/sutradhar_201_matched_internal_baselines_v1"

V6 = ROOT / (
    "runs/sutradhar_148_deadline_inference_export_v1/"
    "checkpoint_step_77420_inference_only.pt"
)
V4 = ROOT / (
    "runs/sutradhar_119_v4_experimental_100step_v1/"
    "checkpoint_step_72420.pt"
)
REF = ROOT / (
    "external_sources/"
    "167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py"
)

required = [
    V6, V4, REF,
    DATA / "evaluation_tokens_PRIVATE.pt",
    DATA / "scored_sample_ids_PRIVATE.json",
    BASE / "report.json",
    BASE / "per_document_scores_PRIVATE.jsonl"
]

for p in required:
    assert p.is_file(), f"MISSING: {p}"
assert not OUT.exists(), f"OUTPUT_EXISTS: {OUT}"

import torch
import torch.nn.functional as F

assert torch.cuda.is_available()
torch.manual_seed(2026)
torch.set_grad_enabled(False)
torch.backends.cudnn.benchmark = False

sys.path.insert(0, str(ROOT / "scripts"))
from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
from sutradhar_labs_pqh_v1 import configure_labs_pqh

def import_py(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

windows = torch.load(
    DATA / "evaluation_tokens_PRIVATE.pt",
    map_location="cpu", weights_only=True
)

sample_ids = json.loads(
    (DATA / "scored_sample_ids_PRIVATE.json").read_text()
)

base_report = json.loads(
    (BASE / "report.json").read_text()
)

assert base_report["experiment"] == "SUTRADHAR_200"
assert base_report["checkpoint_step"] == 77420
assert base_report["scored_tensor_sha256"] == sha256(
    DATA / "evaluation_tokens_PRIVATE.pt"
)

reference = {}
with (BASE / "per_document_scores_PRIVATE.jsonl").open(
    encoding="utf-8"
) as f:
    for line in f:
        r = json.loads(line)
        key = (r["language"], r["sample_id"])
        assert key not in reference
        reference[key] = float(
            r["cross_entropy_nats_per_token"]
        )

assert len(reference) == 79

for lang, expected in (("hi", 35), ("pa", 44)):
    assert windows[lang].shape == (expected, 33)
    assert len(sample_ids[lang]) == expected

    for sample_id in sample_ids[lang]:
        assert (lang, sample_id) in reference

FULL = dict(
    threshold_mix=1.0,
    scale_strength=0.10,
    soft_fraction=0.0,
    temperature=0.05
)
OFF = dict(
    threshold_mix=0.0,
    scale_strength=0.0,
    soft_fraction=0.0,
    temperature=0.05
)

loader = import_py(REF, "sutradhar167_for201")

def score(model, tokens):
    device = next(model.parameters()).device
    seq = tokens.unsqueeze(0).to(device)
    x, y = seq[:, :-1], seq[:, 1:]

    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        assert tuple(logits.shape) == (1, 32, 32000)
        loss = F.cross_entropy(
            logits.float().reshape(-1, 32000),
            y.reshape(-1),
            reduction="mean"
        )

    value = float(loss.item())
    assert math.isfinite(value)
    return value

def evaluate(model, label):
    result = {}

    for lang in ("hi", "pa"):
        per_document = []

        for i, sample_id in enumerate(sample_ids[lang]):
            value = score(model, windows[lang][i])
            baseline = reference[(lang, sample_id)]

            per_document.append({
                "sample_id": sample_id,
                "ce": value,
                "difference_from_v6_full": value - baseline
            })

            if (i + 1) % 16 == 0 or i + 1 == len(sample_ids[lang]):
                print(
                    "PROGRESS", label, lang,
                    i + 1, "/", len(sample_ids[lang]),
                    flush=True
                )

        values = [r["ce"] for r in per_document]
        differences = [
            r["difference_from_v6_full"]
            for r in per_document
        ]

        result[lang] = {
            "documents": len(values),
            "mean_ce": statistics.mean(values),
            "perplexity": math.exp(statistics.mean(values)),
            "other_minus_v6_full_mean_ce": statistics.mean(
                differences
            ),
            "fraction_v6_full_lower_ce": (
                sum(x > 0 for x in differences) /
                len(differences)
            ),
            "per_document_PRIVATE": per_document
        }

        print(
            "MATCHED_RESULT", label, lang,
            "CE", round(result[lang]["mean_ce"], 6),
            "DELTA", round(
                result[lang]["other_minus_v6_full_mean_ce"], 6
            ),
            flush=True
        )

    return result

started = time.perf_counter()

print("LOADING_V6", flush=True)
model, _ = loader.load_checkpoint(
    V6, 77420, torch, Config,
    SutradharBitNet, configure_labs_pqh
)

# Reproduce Script 200 on one identical input.
assert configure_labs_pqh(model, **FULL) == 64
sample = score(model, windows["hi"][0])
expected = reference[("hi", sample_ids["hi"][0])]
difference = abs(sample - expected)

print("REFERENCE_CE_DIFFERENCE", difference, flush=True)
assert difference < 0.0005, (
    "SCORER_DOES_NOT_REPRODUCE_SCRIPT200"
)

print("EVALUATING_V6_NO_LABS", flush=True)
assert configure_labs_pqh(model, **OFF) == 64
v6_off = evaluate(model, "v6_no_labs")

del model
gc.collect()
torch.cuda.empty_cache()

print("LOADING_V4", flush=True)
model, _ = loader.load_checkpoint(
    V4, 72420, torch, Config,
    SutradharBitNet, configure_labs_pqh
)

assert configure_labs_pqh(model, **FULL) == 64

print("EVALUATING_V4_FULL_LABS", flush=True)
v4_full = evaluate(model, "v4_full_labs")

del model
gc.collect()
torch.cuda.empty_cache()

OUT.mkdir(parents=True, exist_ok=False)

private = {
    "v6_no_labs": v6_off,
    "v4_full_labs": v4_full
}

with (OUT / "paired_scores_PRIVATE.json").open(
    "x", encoding="utf-8"
) as f:
    json.dump(private, f, indent=2)

summary = {}
for label, data in private.items():
    summary[label] = {
        lang: {
            k: v for k, v in data[lang].items()
            if k != "per_document_PRIVATE"
        }
        for lang in ("hi", "pa")
    }

report = {
    "experiment": "SUTRADHAR_201",
    "created_utc": dt.datetime.now(
        dt.timezone.utc
    ).isoformat(),
    "reference": str(BASE / "report.json"),
    "reference_reproduction_difference": difference,
    "forward_precision": "BF16 autocast",
    "loss_precision": "FP32",
    "target_tokens_per_document": 32,
    "results": summary,
    "elapsed_seconds": round(time.perf_counter() - started, 2),
    "training_performed": False,
    "causal_training_ablation": False,
    "independent_holdout_proven": False,
    "limitations": [
        "V6 LABS-off changes inference settings only",
        "V4 and V6 have different training histories",
        "Short 32-token document prefixes",
        "Test provenance and semantic leakage unverified",
        "No external baseline evaluated"
    ]
}

(OUT / "report.json").write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8"
)

print("REPORT", OUT / "report.json")
print("SUTRADHAR_201_MATCHED_BASELINES_COMPLETE")
