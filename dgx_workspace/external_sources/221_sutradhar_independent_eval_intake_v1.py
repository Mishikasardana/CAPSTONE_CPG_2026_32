#!/usr/bin/env python3
"""SUTRADHAR 221: independent Hindi/Punjabi evaluation intake, without scoring.

Operations: --self-test, --freeze, --validate /path/to/private_candidates.jsonl
Uses only the Python standard library. Does not access GPUs, model weights,
existing run outputs, or modify source data. Validation is STRUCTURAL ONLY:
no claim of training independence, rights clearance or decontamination.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sutradhar_221_independent_eval_protocol_v1"
PROTO_NAME = "frozen_protocol.json"
LANGS = ("hi", "pa")
GENRES = ("narrative", "informational", "instructional", "dialogue", "technical")
FIELDS = (
    "sample_id", "language", "genre", "text", "source_type", "source_reference",
    "source_document_id", "created_or_published_date", "license_or_permission",
    "rights_review", "privacy_review", "quality_review", "reviewer_id",
    "provenance_notes"
)
SOURCE_TYPES = ("original_human_authored", "licensed_public")
REVIEW_VALUES = ("pending", "approved", "rejected")


def jbytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def protocol():
    return {
        "id": "SUTRADHAR_INDEPENDENT_HI_PA_V1",
        "protocol_version": 1,
        "policy": "Freeze BEFORE model scoring. Do not select documents using model output.",
        "languages": list(LANGS),
        "genres": list(GENRES),
        "pilot_documents_per_language": 40,
        "confirmatory_documents_per_language": 200,
        "confirmatory_documents_per_genre_per_language": 40,
        "recommended_length_chars": [120, 1000],
        "comparison_models": ["SUTRADHAR_V6_77420_FROZEN", "Qwen2.5-1.5B_FROZEN"],
        "primary_metric": "full-document causal NLL in bits per original UTF-8 byte, with a documented start convention for each model",
        "uncertainty": "stratified paired document bootstrap, 20000 draws, fixed seed 2212026",
        "sampling": "predefined per-language, per-genre sample. Sample without model-score selection.",
        "source_policy": "Original human-authored or provenance-documented licensed public documents; do not assert independent solely because an item is recent.",
        "review_policy": "Manual source-rights, privacy, language quality and training-exposure adjudication are required. Automated intake cannot grant these approvals.",
        "source_type_values": list(SOURCE_TYPES),
        "review_values": list(REVIEW_VALUES),
        "required_candidate_fields": list(FIELDS),
        "raw_training_overlap": "pending separate exact-text, passage, near-duplicate and cache-token screening",
        "tokenizer_training_corpus": "unresolved; must be disclosed",
        "blinding": "Do not view new benchmark model scores before final candidate acceptance, exclusions, and frozen manifest.",
        "prohibited": ["current 79 evaluation documents", "training texts or paraphrases from known caches", "unverified copyright/permission", "model-generated text posing as human-authored evaluation"],
        "status": "PROTOCOL_ONLY_NOT_AN_INDEPENDENT_DATASET"
    }


def readme():
    return """# SUTRADHAR Script 221 — independent evaluation intake

This stage **does not supply evaluation data** and **does not compute BPB**.
It freezes a test design before scoring and checks provenance metadata of a
separately collected *private* candidate JSONL file.

## A recommended two-phase plan

1. Pilot: 40 original, human-reviewed Hindi documents and 40 Punjabi documents.
   Pilot is only for ingestion, length, tokenization and formatting QA; **do not
   use pilot model scores to select the final test set**.
2. Confirmatory: 200 Hindi + 200 Punjabi, stratified equally across narrative,
   informational, instructional, dialogue and technical genres (40 each).
   Sources must have documentary evidence of independence and use permissions.

## Required JSONL schema

Each line is one JSON object with these fields:

```
{
  "sample_id": "your-own-unique-id",
  "language": "hi",
  "genre": "narrative",
  "text": "YOUR OWN HUMAN-AUTHORED DOCUMENT TEXT",
  "source_type": "original_human_authored",
  "source_reference": "a private provenance record ID, or a verifiable public URL",
  "source_document_id": "unique underlying source-document ID",
  "created_or_published_date": "2026-11-01",
  "license_or_permission": "documented permission or license identifier",
  "rights_review": "pending",
  "privacy_review": "pending",
  "quality_review": "pending",
  "reviewer_id": "internal reviewer pseudonym",
  "provenance_notes": "how it was produced and why it could not appear in training"
}
```

Status values are `pending`, `approved`, `rejected`, with approvals requiring
actual human evidence. Do not mark approved just to pass validation. For new
human-authored documents, retain authorship/declaration and creation records.
Do not collect or export identifiable private material without clearance.

## Commands on DGX

```
cd /workspace/SUTRADHAR_1B_A100_PHASE1
.venv_sutradhar/bin/python external_sources/221_sutradhar_independent_eval_intake_v1.py --self-test
.venv_sutradhar/bin/python external_sources/221_sutradhar_independent_eval_intake_v1.py --freeze
.venv_sutradhar/bin/python external_sources/221_sutradhar_independent_eval_intake_v1.py --validate /path/to/private_candidate_docs.jsonl
```

`--validate` refuses to run until the protocol is frozen. It does not view
model scores, does not run overlap scans against training files, and DOES NOT
make an independent-data or license-clearance claim. Only hashes and metadata
are included in the private report, not input document text. Inspect flagged
items and complete a separate training-overlap screen before inference.

## Interpretation

No results from the existing 79-document evaluation are used to select data.
Previously reported 76-document BPB numbers remain *exploratory*, not the
confirmatory endpoint for this new dataset.
"""


def no_overwrite_bytes(path: Path, data: bytes):
    # x creates the file only when it is absent.
    with path.open("xb") as f:
        f.write(data)


def freeze():
    OUT.mkdir(parents=True, exist_ok=False)
    try:
        b = jbytes(protocol())
        no_overwrite_bytes(OUT / PROTO_NAME, b)
        no_overwrite_bytes(OUT / "README.md", readme().encode("utf-8"))
        no_overwrite_bytes(OUT / "candidate_template_PRIVATE.jsonl", b"")
    except BaseException:
        # Never remove an output directory: leave it for inspection if incomplete.
        raise
    print("SCRIPT221_FROZEN_PROTOCOL", OUT / PROTO_NAME)
    print("SCRIPT221_PROTOCOL_SHA256", sha(b))
    print("SCRIPT221_TEMPLATE", OUT / "candidate_template_PRIVATE.jsonl")
    print("SCRIPT221_NO_EVALUATION_DATA_COLLECTED_OR_SCORED True")
    print("SUTRADHAR_221_PROTOCOL_FROZEN")


def parse_date(s):
    try:
        return dt.date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


def lint_rows(path: Path):
    errors, warnings, hashes, ids, source_ids, candidates = [], [], set(), set(), set(), []
    counts = collections.Counter()
    genres = collections.Counter()
    review_totals = collections.Counter()
    seen = 0
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            seen += 1
            try:
                r = json.loads(line)
            except ValueError:
                errors.append(f"line {line_no}: invalid JSON")
                continue
            if not isinstance(r, dict):
                errors.append(f"line {line_no}: object required")
                continue
            missing = [k for k in FIELDS if k not in r]
            if missing:
                errors.append(f"line {line_no}: missing fields {missing}")
                continue
            if not all(isinstance(r[k], str) for k in FIELDS):
                errors.append(f"line {line_no}: all required values must be strings")
                continue
            sid = r["sample_id"].strip()
            lang = r["language"].strip()
            genre = r["genre"].strip()
            txt = r["text"]
            docid = r["source_document_id"].strip()
            if not sid or sid in ids:
                errors.append(f"line {line_no}: missing/duplicate sample_id")
            ids.add(sid)
            if not docid or docid in source_ids:
                errors.append(f"line {line_no}: missing/duplicate source_document_id")
            source_ids.add(docid)
            if lang not in LANGS:
                errors.append(f"line {line_no}: language must be one of {LANGS}")
            if genre not in GENRES:
                errors.append(f"line {line_no}: genre must be one of {GENRES}")
            if r["source_type"] not in SOURCE_TYPES:
                errors.append(f"line {line_no}: invalid source_type")
            if not parse_date(r["created_or_published_date"]):
                errors.append(f"line {line_no}: invalid source date (ISO YYYY-MM-DD required)")
            for k in ("source_reference", "license_or_permission", "reviewer_id", "provenance_notes"):
                if len(r[k].strip()) < 3:
                    errors.append(f"line {line_no}: missing/insufficient {k}")
            if len(normalized(txt)) < 30:
                errors.append(f"line {line_no}: too little document text")
            if not (120 <= len(txt) <= 1000):
                warnings.append(f"line {line_no}: outside recommended character range")
            normhash = sha(normalized(txt).encode("utf-8"))
            if normhash in hashes:
                errors.append(f"line {line_no}: duplicate normalized document text")
            hashes.add(normhash)
            for k in ("rights_review", "privacy_review", "quality_review"):
                if r[k] not in REVIEW_VALUES:
                    errors.append(f"line {line_no}: invalid {k}")
                review_totals[k + ":" + r[k]] += 1
            if lang in LANGS:
                counts[lang] += 1
            if lang in LANGS and genre in GENRES:
                genres[f"{lang}/{genre}"] += 1
            candidates.append({
                "sample_id": sid, "language": lang, "genre": genre,
                "text_sha256": sha(txt.encode("utf-8")),
                "normalized_text_sha256": normhash,
                "utf8_bytes": len(txt.encode("utf-8")),
                "characters": len(txt), "source_document_id": docid,
                "reviews": {k: r[k] for k in ("rights_review", "privacy_review", "quality_review")}
            })
    if seen == 0:
        errors.append("candidate input is empty")
    return {
        "candidate_count": seen,
        "language_counts": dict(counts), "genre_counts": dict(genres),
        "review_counts": dict(review_totals),
        "pilot_target_met_by_count_only": all(counts[l] >= 40 for l in LANGS),
        "confirmatory_target_met_by_count_only": all(genres[f"{l}/{g}"] >= 40 for l in LANGS for g in GENRES),
        "errors": errors[:200], "errors_total": len(errors),
        "warnings": warnings[:200], "warnings_total": len(warnings),
        "candidate_fingerprints_PRIVATE": candidates,
        "structural_check_pass": len(errors) == 0,
        "training_exposure_audit_completed": False,
        "source_permissions_independently_verified": False,
        "independence_approved": False,
        "model_scoring_performed": False,
    }


def validate(path: Path):
    pp = OUT / PROTO_NAME
    if not pp.is_file():
        raise FileNotFoundError("Freeze protocol first with --freeze; refusing unfrozen intake")
    frozen = json.loads(pp.read_text(encoding="utf-8"))
    if frozen != protocol():
        raise RuntimeError("Frozen protocol differs from expected v1; refusing validation")
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Candidate file not found or is symlink: {path}")
    if path.resolve().is_relative_to(OUT.resolve()):
        # Template is an intentional exception, but is empty and will fail validation.
        pass
    # The digest identifies precisely which candidate-file bytes were validated.
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    source_sha = h.hexdigest()
    report = lint_rows(path)
    report["input_path"] = str(path.resolve())
    report["input_sha256"] = source_sha
    report["protocol_sha256"] = sha(pp.read_bytes())
    report["status"] = "INTAKE_STRUCTURE_ONLY_NOT_INDEPENDENCE_CERTIFICATION"
    rpt = OUT / ("intake_" + source_sha[:16] + "_PRIVATE.json")
    no_overwrite_bytes(rpt, jbytes(report))
    print("SCRIPT221_INPUT_SHA256", source_sha)
    print("SCRIPT221_DOCUMENTS", report["candidate_count"], "LANGS", report["language_counts"])
    print("SCRIPT221_STRUCTURAL_PASS", report["structural_check_pass"], "ERRORS", report["errors_total"], "WARNINGS", report["warnings_total"])
    print("SCRIPT221_PILOT_COUNT_TARGET_MET", report["pilot_target_met_by_count_only"])
    print("SCRIPT221_CONFIRMATORY_COUNT_TARGET_MET", report["confirmatory_target_met_by_count_only"])
    print("SCRIPT221_INDEPENDENCE_APPROVED", False)
    print("REPORT", rpt)
    print("SUTRADHAR_221_INTAKE_VALIDATION_COMPLETE")


def self_test():
    assert protocol()["status"] == "PROTOCOL_ONLY_NOT_AN_INDEPENDENT_DATASET"
    assert normalized(" A   B  ") == "a b"
    assert parse_date("2026-11-01") is not None
    assert parse_date("2026-13-12") is None
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "synthetic.jsonl"
        sample = {k: "demo" for k in FIELDS}
        sample.update({
            "sample_id": "synthetic1", "source_document_id": "original1",
            "language": "hi", "genre": "narrative", "text": "एक साधारण परीक्षण वाक्य। " * 14,
            "source_type": "original_human_authored", "created_or_published_date": "2026-11-01",
            "rights_review": "pending", "privacy_review": "pending", "quality_review": "pending"
        })
        p.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
        result = lint_rows(p)
        assert result["structural_check_pass"] and result["candidate_count"] == 1, result
        assert not result["independence_approved"]
        p.write_text(p.read_text(encoding="utf-8") * 2, encoding="utf-8")
        assert lint_rows(p)["errors_total"] > 0
    print("SUTRADHAR_221_SYNTHETIC_SELF_TEST_PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--validate", type=Path, metavar="PRIVATE_JSONL")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.freeze:
        freeze()
    else:
        validate(args.validate)


if __name__ == "__main__":
    main()
