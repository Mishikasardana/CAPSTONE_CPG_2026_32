#!/usr/bin/env python3
"""SUTRADHAR 208 — read-only selected-document vs identified raw-source screen.

Does NOT prove lack of contamination: historical checkpoint inputs, token-cache
exposure, tokenizer training, paraphrases, and unexamined sources remain open.
Does NOT train, load checkpoints, modify sources, or require torch/GPU.
"""
from __future__ import annotations

from pathlib import Path
from collections import defaultdict
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import time

os.umask(0o077)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sutradhar_208_selected_source_overlap_v1"
CAND = ROOT / "runs/sutradhar_196_matched_benchmark_candidates_v1/matched_eval_candidates_PRIVATE.jsonl"
IDS = ROOT / "runs/sutradhar_197_hindi_punjabi_v6_benchmark_v1/scored_sample_ids_PRIVATE.json"
REF202 = ROOT / "runs/sutradhar_202_qwen_matched_bpb_v1/report.json"
V4M = ROOT / "packed/sutradhar_v4_experimental_4x2048_v1/manifest.json"
V6M = ROOT / "packed/sutradhar_v6_gov_privacy_filtered_4x2048_v2/manifest.json"
EVAL = ROOT / "data/eval_clean/test.jsonl"
HELD = ROOT / "data/balanced_ablation_heldout.jsonl"
LEGACY_TRAIN = ROOT / "data/balanced_ablation_train.jsonl"
NORMALIZATION = "' '.join(text.casefold().split())"
ANCHOR_CHARS = 96


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm(s: str) -> str:
    return " ".join(s.casefold().split())


def checked_source_path(value: str) -> Path:
    p = Path(value)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    if not p.is_relative_to(ROOT.resolve()):
        raise AssertionError("Manifest source escapes project root: " + str(p))
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def load_json(p: Path):
    if not p.is_file():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def build_selection() -> dict[str, dict]:
    r = load_json(REF202)
    assert r["experiment"] == "SUTRADHAR_202"
    assert sha256_file(CAND) == r["dataset_sha256"], "Script 202 candidate fingerprint changed"
    id_map = load_json(IDS)
    assert set(id_map) >= {"hi", "pa"}
    assert len(id_map["hi"]) == 35 and len(id_map["pa"]) == 44
    chosen = {k for lang in ("hi", "pa") for k in id_map[lang]}
    assert len(chosen) == 79, "Duplicate selected sample ID"

    rows = {}
    with CAND.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            obj = json.loads(line)
            sid = obj.get("sample_id")
            if sid not in chosen:
                continue
            assert sid not in rows, "Duplicate candidate sample ID"
            text = obj.get("text")
            assert isinstance(text, str) and text, f"Missing text at candidate row {line_number}"
            assert digest(norm(text)) == sid, "Candidate normalized hash mismatch"
            assert obj.get("language") in {"hi", "pa"}
            assert sid in id_map[obj["language"]], "Selected language mismatch"
            rows[sid] = {
                "language": obj["language"],
                "normalized_text": norm(text),
                "utf8_bytes": len(text.encode("utf-8")),
            }
    assert set(rows) == chosen, "Selected samples missing from candidates"
    assert sum(x["language"] == "hi" for x in rows.values()) == 35
    assert sum(x["language"] == "pa" for x in rows.values()) == 44
    for lang in ("hi", "pa"):
        expected_bytes = r["results"]["sutradhar_v6"][lang]["utf8_bytes"]
        actual_bytes = sum(x["utf8_bytes"] for x in rows.values() if x["language"] == lang)
        assert actual_bytes == expected_bytes, "Script 202 byte mismatch"
    return rows


def make_anchor_regex(rows: dict[str, dict]):
    anchor_to_ids: dict[str, set[str]] = defaultdict(set)
    for sid, row in rows.items():
        txt = row["normalized_text"]
        if len(txt) < ANCHOR_CHARS:
            continue
        # Center one 96-character excerpt in each half of the normalized text.
        centers = (len(txt) // 4, 3 * len(txt) // 4)
        for center in centers:
            start = min(max(0, center - ANCHOR_CHARS // 2), len(txt) - ANCHOR_CHARS)
            anchor_to_ids[txt[start:start + ANCHOR_CHARS]].add(sid)
    assert anchor_to_ids, "No sufficiently long excerpts to screen"
    # All alternatives are escaped literals. Longer ones first (all typically length 96).
    pattern = re.compile("|".join(re.escape(s) for s in sorted(anchor_to_ids, key=lambda s: (-len(s), s))))
    return pattern, anchor_to_ids


def expected_sources():
    manifests = {"v4": load_json(V4M), "v6": load_json(V6M)}
    assert set(manifests["v4"]["streams"]) == {"hi", "pa", "en", "hinglish"}
    assert set(manifests["v6"]["streams"]) == {"hi", "pa", "en", "hinglish"}
    source_info = {}
    for arm, manifest in manifests.items():
        for lang, stream in manifest["streams"].items():
            p = checked_source_path(stream["source_file"])
            rel = str(p.relative_to(ROOT))
            expected_sha = stream["source_sha256"]
            expected_count = stream["available_source_records"]
            if rel in source_info:
                prev = source_info[rel]
                assert prev["expected_sha256"] == expected_sha
                assert prev["expected_rows"] == expected_count
            else:
                source_info[rel] = {
                    "expected_sha256": expected_sha,
                    "expected_rows": expected_count,
                    "used_by": [],
                }
            source_info[rel]["used_by"].append(f"{arm}_{lang}")

    # Same streams in V4 and V6 should be verified at the manifest level.
    for lang in ("pa", "en", "hinglish"):
        a = manifests["v4"]["streams"][lang]
        b = manifests["v6"]["streams"][lang]
        assert a["stream_sha256"] == b["stream_sha256"], f"Unexpected {lang} stream change"
    assert (manifests["v4"]["streams"]["hi"]["stream_sha256"] !=
            manifests["v6"]["streams"]["hi"]["stream_sha256"]), "Hindi streams unexpectedly identical"

    assert len(source_info) == 5, f"Expected 5 distinct candidate raw sources, got {len(source_info)}"
    for name, p in (("evaluation_test", EVAL), ("heldout_parent", HELD), ("legacy_original_training_reference", LEGACY_TRAIN)):
        rel = str(checked_source_path(str(p)).relative_to(ROOT))
        assert rel not in source_info, "Unexpected overlap in source path categories"
        source_info[rel] = {
            "expected_sha256": None,
            "expected_rows": 74060 if name == "evaluation_test" else (163637 if name == "heldout_parent" else None),
            "used_by": [name],
        }
    return source_info


def scan(path: Path, expected_sha, expected_rows, ids, pattern, anchors):
    h = hashlib.sha256()
    exact = set()
    excerpt_hits = set()
    row_count = 0
    with path.open("rb") as f:
        for row_count, raw in enumerate(f, 1):
            h.update(raw)
            record = json.loads(raw)
            if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                raise ValueError(f"Unsupported JSONL row structure in {path} at row {row_count}: expected string text")
            txt = norm(record["text"])
            if not txt:
                continue
            current_id = digest(txt)
            if current_id in ids:
                exact.add(current_id)
            # A 96-char excerpt hit is a warning, NOT a complete near-duplicate test.
            for match in pattern.finditer(txt):
                excerpt_hits.update(anchors[match.group(0)])

    actual_sha = h.hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise AssertionError(f"Manifest source SHA-256 changed: {path}")
    if expected_rows is not None and row_count != expected_rows:
        raise AssertionError(f"Source row count differs from manifest: {path} ({row_count} vs {expected_rows})")
    return {
        "row_count": row_count,
        "source_sha256": actual_sha,
        "full_document_exact_selected_ids": sorted(exact),
        "selected_ids_with_96_character_excerpt_hit": sorted(excerpt_hits),
        "selected_ids_with_excerpt_hit_but_no_full_document_exact_match": sorted(excerpt_hits - exact),
    }


def main():
    assert not OUT.exists(), "OUTPUT_EXISTS: refusing overwrite " + str(OUT)
    required = (CAND, IDS, REF202, V4M, V6M, EVAL, HELD, LEGACY_TRAIN)
    for p in required:
        assert p.is_file(), f"MISSING {p}"
    begin = time.perf_counter()
    selection = build_selection()
    pattern, anchors = make_anchor_regex(selection)
    sources = expected_sources()
    print("SCRIPT208_SELECTED_DOCUMENTS", len(selection), "ANCHORS_96_CHAR", len(anchors), flush=True)
    print("SCRIPT208_DISTINCT_DATA_SOURCES", len(sources), "CACHE_SOURCE_FILES", 5, flush=True)
    print("SCREEN_DESCRIPTION", "exact normalized full-text hashes + two 96-character excerpts per eligible selected document", flush=True)

    output = {}
    for i, (rel, info) in enumerate(sorted(sources.items()), 1):
        print("SCANNING", i, "/", len(sources), rel, flush=True)
        details = scan(ROOT / rel, info["expected_sha256"], info["expected_rows"], set(selection), pattern, anchors)
        output[rel] = {**info, **details}
        print("SCREEN_RESULT", rel,
              "ROWS", details["row_count"],
              "EXACT_SELECTED", len(details["full_document_exact_selected_ids"]),
              "EXCERPT_SELECTED", len(details["selected_ids_with_96_character_excerpt_hit"]),
              "PARTIAL_ONLY", len(details["selected_ids_with_excerpt_hit_but_no_full_document_exact_match"]), flush=True)

    expected_eval = output[str(EVAL.relative_to(ROOT))]
    expected_held = output[str(HELD.relative_to(ROOT))]
    assert len(expected_eval["full_document_exact_selected_ids"]) == 79, "Selected documents not all in test source"
    assert len(expected_held["full_document_exact_selected_ids"]) == 79, "Selected documents not all in parent heldout source"
    print("TEST_AND_HELDOUT_PARENT_MEMBERSHIP", "PASS 79/79", flush=True)

    train_sources = [rel for rel, info in sources.items()
                     if "evaluation_test" not in info["used_by"] and "heldout_parent" not in info["used_by"]]
    any_exact = set()
    any_excerpt = set()
    for rel in train_sources:
        any_exact.update(output[rel]["full_document_exact_selected_ids"])
        any_excerpt.update(output[rel]["selected_ids_with_96_character_excerpt_hit"])
    print("RAW_TRAIN_REFERENCE_UNION", "FULL_DOCUMENT_EXACT", len(any_exact),
          "EXCERPT_HIT", len(any_excerpt),
          "EXCERPT_ONLY", len(any_excerpt - any_exact), flush=True)

    report = {
        "experiment": "SUTRADHAR_208",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": "Read-only raw-source screening for the 79 selected Script 202 documents",
        "selected_documents": {"all": 79, "hi": 35, "pa": 44},
        "normalization": NORMALIZATION,
        "excerpt_method": "two 96-character normalized-text substring anchors per selected document of sufficient length",
        "excerpt_eligible_documents": sum(len(r["normalized_text"]) >= ANCHOR_CHARS for r in selection.values()),
        "unique_excerpt_anchors": len(anchors),
        "raw_train_reference_union_exact_selected_ids": sorted(any_exact),
        "raw_train_reference_union_excerpt_selected_ids": sorted(any_excerpt),
        "sources": output,
        "seconds": round(time.perf_counter() - begin, 2),
        "claims_not_established": [
            "Not a proof of actual exposure through trained token caches; candidate raw sources include records never packed",
            "Not a complete lineage audit for the inherited 72,320-step base checkpoint",
            "Not a passage-complete, approximate-near-duplicate, or semantic overlap screen",
            "Only two selected 96-character excerpts per document are screened, so negative results cannot rule out shared other passages",
            "Does not establish tokenizer training provenance or Qwen training contamination status",
            "Does not clear source rights, privacy, or training approvals",
        ],
        "no_training_performed": True,
        "source_files_modified": False,
    }
    OUT.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (OUT / "report_PRIVATE.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("REPORT", OUT / "report_PRIVATE.json", flush=True)
    print("SUTRADHAR_208_SELECTED_SOURCE_SCREEN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
