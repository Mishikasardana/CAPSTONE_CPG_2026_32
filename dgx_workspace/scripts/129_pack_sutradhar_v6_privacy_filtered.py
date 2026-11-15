import json
import hashlib
import importlib.util
import os
from pathlib import Path

ROOT = Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
LANGS = ("hi", "pa", "en", "hinglish")
BLOCKS = 2048
SEED = 2026

SOURCES = {
    "hi": "data/corpus_v6_gov_mix_privacy_filtered_v2/hi/train.jsonl",
    "pa": "data/corpus_v4_experimental_v1/pa/train.jsonl",
    "en": "data/corpus_v4_experimental_v1/en/train.jsonl",
    "hinglish": "data/corpus_v4_experimental_v1/hinglish/train.jsonl",
}

DEST = ROOT / "packed/sutradhar_v6_gov_privacy_filtered_4x2048_v2"
CONTROL = ROOT / "packed/sutradhar_v4_experimental_4x2048_v1"
TOK = ROOT / "tokenizer/sutradhar_hf/tokenizer.json"
MIX_MANIFEST = ROOT / "data/corpus_v6_gov_mix_privacy_filtered_v2/manifest.json"
SCRIPT105 = ROOT / "scripts/105_build_corpus_v3_pilot.py"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def main():
    for path in (TOK, MIX_MANIFEST, SCRIPT105):
        require(path.is_file(), f"Missing: {path}")

    require(not DEST.exists(), f"STOP: destination exists: {DEST}")
    require(not Path(str(DEST) + ".building").exists(),
            "STOP: an unfinished cache directory exists")

    mix = json.loads(MIX_MANIFEST.read_text(encoding="utf-8"))
    require(mix["status"] == "V6_PRIVACY_FILTERED_PROVISIONAL_NOT_APPROVED",
            "Unexpected V6 status")
    require(mix["total_records"] == 256984,
            "V6 record count differs")
    require(mix["ready_for_training"] is False,
            "Unexpected V6 training approval status")

    control_manifest = json.loads(
        (CONTROL / "manifest.json").read_text(encoding="utf-8")
    )
    require(
        control_manifest["status"] ==
        "V4_MATCHED_EXPERIMENT_NOT_QA_OR_RIGHTS_APPROVED",
        "Unexpected V4 control status"
    )
    require(control_manifest["cache_shape"] == [8192, 1024],
            "V4 cache shape mismatch")
    require(control_manifest["seed"] == SEED,
            "V4 seed mismatch")
    require(
        sha256(CONTROL / "train_1024.bin") ==
        control_manifest["mixed_cache_sha256"],
        "V4 control cache checksum mismatch"
    )
    require(
        control_manifest["tokenizer_sha256"] == sha256(TOK),
        "Tokenizer differs from V4 control"
    )

    source_hashes = {}
    for lang in LANGS:
        path = ROOT / SOURCES[lang]
        require(path.is_file(), f"Missing: {path}")
        source_hashes[lang] = sha256(path)
        print("SOURCE_VERIFIED", lang, source_hashes[lang],
              flush=True)

    require(
        source_hashes["hi"] == mix["output_sha256"],
        "V6 Hindi source checksum mismatch"
    )

    for lang in ("pa", "en", "hinglish"):
        require(
            source_hashes[lang] ==
            control_manifest["streams"][lang]["source_sha256"],
            f"{lang} source differs from V4"
        )

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        str(TOK.parent), use_fast=True, local_files_only=True
    )
    require(
        len(tok) == 32000 and tok.bos_token_id == 0
        and tok.eos_token_id == 1 and tok.pad_token_id == 2,
        "Tokenizer special-token contract mismatch"
    )

    spec = importlib.util.spec_from_file_location(
        "sutradhar_105_v6", SCRIPT105
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    require(set(module.SOURCES) == set(LANGS),
            "Unexpected language set in Script 105")

    module.SOURCES = SOURCES
    print("BUILDING_V6_MATCHED_CACHE", flush=True)

    module.build(ROOT, DEST, BLOCKS, 1024, SEED, tok)

    manifest_path = DEST / "manifest.json"
    result = json.loads(manifest_path.read_text(encoding="utf-8"))

    require(result["cache_shape"] == [8192, 1024],
            "V6 cache shape mismatch")
    require(result["cache_dtype"] == "<u2",
            "V6 cache dtype mismatch")
    require(result["tokenizer_sha256"] == sha256(TOK),
            "V6 tokenizer hash mismatch")

    for lang in LANGS:
        require(
            result["streams"][lang]["source_sha256"] ==
            source_hashes[lang],
            f"{lang} source hash mismatch"
        )

    for lang in ("pa", "en", "hinglish"):
        require(
            result["streams"][lang]["stream_sha256"] ==
            control_manifest["streams"][lang]["stream_sha256"],
            f"{lang} stream is not identical to V4 control"
        )
        print("UNCHANGED_STREAM_VERIFIED", lang, flush=True)

    result.update({
        "status": "V6_GOV_PRIVACY_FILTERED_NOT_TRAINING_APPROVED",
        "corpus_comparison_arm": "v6_gov_privacy_filtered_vs_v4",
        "v6_hindi_manifest": str(MIX_MANIFEST),
        "v6_hindi_manifest_sha256": sha256(MIX_MANIFEST),
        "v4_control_cache_sha256":
            control_manifest["mixed_cache_sha256"],
        "source_rights_verified": False,
        "near_duplicate_clearance_verified": False,
        "full_human_quality_approval": False,
        "ready_for_training": False
    })

    temp = manifest_path.with_name("manifest.json.tmp")
    require(not temp.exists(), "Temporary manifest already exists")

    with temp.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    os.replace(temp, manifest_path)

    require(
        sha256(DEST / "train_1024.bin") ==
        result["mixed_cache_sha256"],
        "Final V6 cache checksum mismatch"
    )

    print("V6_CACHE", DEST / "train_1024.bin", flush=True)
    print("V6_CACHE_SHA256", result["mixed_cache_sha256"],
          flush=True)
    print("SUTRADHAR_V6_PRIVACY_FILTERED_CACHE_COMPLETE", flush=True)

if __name__ == "__main__":
    main()
