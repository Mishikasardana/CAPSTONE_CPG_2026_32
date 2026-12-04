#!/usr/bin/env python3
# ==============================================================================
# SUTRADHAR AI -- Tokenizer Ablation Grid Runner (WSDM sprint)
# ==============================================================================
# Runs every cell in HANDBOOK.md's grid (A1-A6), each a ONE-VARIABLE-
# CHANGED comparison against a single REF (reference) configuration that
# represents the fixed, production-default tokenizer:
#   joiner_handling=preserve, stage2_split=False, vocab_size=32000,
#   stage1_ratio=0.70, unk_mode=byte_fallback, normalization=nfkc.
#   (unk_mode=byte_fallback is the default as of 21 Aug 2026, see
#   HANDBOOK.md, so REF now matches the tokenizer
#   that actually ships, and A5_unk is the ablation cell that reproduces
#   the original <unk>-based design for comparison.)
#
# Design choices, reasoned out:
#   - All 16 cells train on the same fixed-seed sample of combined_train
#     .jsonl and evaluate on the same fixed-seed sample of combined_heldout
#     .jsonl (preprocessing.py's canonical, tokenizer-training-untouched
#     split, built once by build_corpus_slices() and reused by every cell).
#     This is what is meant by "fixed seed, identical corpus slice,
#     identical held-out split across all cells" -- without it, a
#     difference between two cells could be explained by different data
#     rather than the one parameter that changed. Drawing train and
#     held-out from two ALREADY-DISJOINT source files (rather than
#     splitting one file here) additionally guarantees no ablation cell
#     ever trains on held-out text, matching Phase 5/8's own guarantee.
#   - The grid is not a full factorial across all six axes (that would be
#     2 x 2 x 4 x 5 x 2 x 6 = far more cells than a 2-3 day CPU sprint can
#     afford). Instead every axis is measured as a delta from REF, and REF
#     itself is counted once. This is the standard "one-variable-at-a-time"
#     ablation design and matches exactly what the results table asks each
#     axis to isolate.
#   - This script trains on a SUBSAMPLE of the full 36M-line corpus, not
#     the whole thing -- the original single full run already took ~10
#     hours (see hf_tokenizer.log timestamps), and this grid needs ~21
#     independent tokenizer trainings within the same 2-3 day window as
#     everything else. --train-lines/--heldout-lines control the subsample
#     size; scale them up only if wall-clock time allows (see HANDBOOK.md
#     Phase 5 for a timing budget worksheet).
#   - Every cell's tokenizer training goes through hf_tokenizer.run_pipeline()
#     -- the same code path used for the real production run -- so the
#     ablation grid is measuring the actual shipped pipeline, not a
#     reimplementation of it.
#   - No network access and no gated model download happen anywhere in this
#     script: fair-eval metrics are computed directly against each cell's
#     own standalone tokenizer .json via measure_fertility's adapters, not
#     against the Llama-hybrid reconstruction (which is constant across
#     cells and belongs in a separate, one-time headline run -- see
#     measure_fertility.py --hybrid).
#
# Usage:
#   python ablation_runner.py \
#       --train-corpus /path/to/combined_train.jsonl \
#       --heldout-corpus /path/to/combined_heldout.jsonl \
#       --output-dir ./ablation_runs --output-csv ./ablation_results.csv
# (combined_train.jsonl / combined_heldout.jsonl come from preprocessing.py's
#  split stage -- see HANDBOOK.md -- not the unsplit
#  combined_for_tokenizer.jsonl, which would let ablation cells train on text
#  that also appears in the held-out slice.)
#
# For the mandatory smoke test (see HANDBOOK.md), use tiny slices:
#   python ablation_runner.py --train-corpus ... --heldout-corpus ... \
#       --output-dir /tmp/ablation_smoke --output-csv /tmp/ablation_smoke.csv \
#       --train-lines 2000 --heldout-lines 500 --vocab-size 500
# ==============================================================================

import argparse
import csv
import logging
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hf_tokenizer as hft  # noqa: E402
import measure_fertility as mf  # noqa: E402

logger = logging.getLogger("ablation_runner")


# ==============================================================================
# FIXED CORPUS SLICES (built once, reused by every cell)
# ==============================================================================
# UPDATED DESIGN: this used to derive BOTH a training slice and a held-out
# slice from a single --corpus file passed in, via its own seeded sampling.
# Now that preprocessing.py carves out a canonical, tokenizer-training-
# untouched held-out split BEFORE the tokenizer ever trains (combined_train
# .jsonl / combined_heldout.jsonl -- see preprocessing.py's split_train_
# heldout(), matching FinalTraining_v5.py:210's historical test_size=0.05,
# seed=42), this script takes TWO separate inputs instead of one:
#   --train-corpus   expected: combined_train.jsonl (95% by default)
#   --heldout-corpus  expected: combined_heldout.jsonl (5% by default)
# and samples a training slice from the FIRST and an evaluation slice from
# the SECOND. This is a strictly stronger guarantee than the old design: no
# ablation cell (and, taken together with Phase 5's own training on
# combined_train.jsonl and Phase 8's own reading of combined_heldout.jsonl,
# NOTHING in this whole pipeline) ever trains a tokenizer on text that also
# appears in the canonical held-out slice. HANDBOOK.md states this
# explicitly: every ablation cell is evaluated on a sample of that same
# canonical held-out file, not a fresh split invented per-run.
def _sample_lines(source_path, out_path, n_lines, seed, label):
    """Deterministically samples up to `n_lines` non-empty, text-bearing
    lines out of `source_path` using a seeded shuffle over line indices
    (two passes over the file, O(1) extra memory beyond the sampled index
    set -- safe even on a 36M-line / 8.6GB file). If `n_lines` is None or
    >= the file's usable line count, the ENTIRE file is copied through
    unchanged (no point sampling a file you're using whole). Skips
    regeneration if `out_path` already exists.
    """
    if os.path.exists(out_path):
        logger.info(f"   {label} slice already exists -- reusing {out_path} as-is.")
        return out_path

    total = 0
    with open(source_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                total += 1

    if n_lines is None or n_lines >= total:
        logger.info(f"   {label}: using the entire file ({total:,} lines) -- no sampling needed -> {out_path}")
        with open(source_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
            for line in f_in:
                if line.strip():
                    f_out.write(line)
        return out_path

    rng = random.Random(seed)
    keep_indices = set(rng.sample(range(total), n_lines))

    idx = 0
    with open(source_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            if not line.strip():
                continue
            if idx in keep_indices:
                f_out.write(line)
            idx += 1

    logger.info(f"   {label}: sampled {n_lines:,} of {total:,} lines (seed={seed}) -> {out_path}")
    return out_path


def build_corpus_slices(train_corpus_path, heldout_corpus_path, workdir, train_lines, heldout_lines, seed):
    """Builds the two fixed slices every ablation cell shares: a training
    sample drawn from `train_corpus_path` (expected: combined_train.jsonl,
    i.e. the SAME file Phase 5's real tokenizer trains on) and an
    evaluation sample drawn from `heldout_corpus_path` (expected:
    combined_heldout.jsonl, the canonical held-out slice carved out by
    preprocessing.py BEFORE any tokenizer trained). These two source files
    are already guaranteed disjoint by preprocessing.py's split step, so
    unlike the old single-file design, no additional disjointness logic is
    needed here -- each slice is sampled independently from its own source.
    """
    logger.info(f"Building fixed corpus slices (seed={seed})...")
    train_path = _sample_lines(
        train_corpus_path, os.path.join(workdir, "ablation_train_slice.jsonl"), train_lines, seed, "Train"
    )
    heldout_path = _sample_lines(
        heldout_corpus_path, os.path.join(workdir, "ablation_heldout_slice.jsonl"), heldout_lines, seed, "Held-out"
    )
    return train_path, heldout_path


# ==============================================================================
# GRID DEFINITION
# ==============================================================================
def build_grid(vocab_size=32_000, stage1_ratio=0.70):
    ref = dict(
        cell_id="REF",
        axis="baseline",
        vocab_size=vocab_size,
        stage1_ratio=stage1_ratio,
        joiner_handling="preserve",
        stage2_split=False,
        unk_mode="byte_fallback",
        normalization="nfkc",
        # Stage-2 memory controls. These are not scientific axes: they exist
        # because Step 4 with stage2_split=False holds one entry per unique
        # window and was SIGKILLed twice against the node's 120 GiB cgroup cap.
        # They are recorded per cell so the CSV shows exactly what each
        # tokenizer was trained under.
        stage2_chunk_tokens=8,
        stage2_max_token_length=48,
        stage2_sample_frac=0.35,
        max_lines=None,
        # Measured on a 200k-line real slice, tokens/word: token_strings 12.3896,
        # decoded_spaced 3.6282, raw 1.5235. raw also yields the only honest
        # cross-word count (decoded_spaced inserts artificial intra-word spaces,
        # so its boundary-crossing merges are inflated). raw is therefore REF.
        stage2_input_mode="raw",
    )

    cells = [ref]

    # A1 -- joiner handling: preserved (=REF) vs deleted.
    cells.append({**ref, "cell_id": "A1_delete", "axis": "A1_joiner_handling", "joiner_handling": "delete"})

    # A2 -- Stage-2 split: False (=REF, cross-word superwords) vs True (legacy).
    cells.append({**ref, "cell_id": "A2_split_true", "axis": "A2_stage2_split", "stage2_split": True})

    # A3 -- vocab size sweep (32000 = REF already covers one point).
    for v in [8_000, 16_000, 48_000]:
        cells.append({**ref, "cell_id": f"A3_vocab_{v}", "axis": "A3_vocab_size", "vocab_size": v})

    # A4 -- Stage-1 ratio sweep (0.70 = REF already covers one point).
    # ratio=1.0 means "no Stage 2 at all" (handled specially in run_pipeline).
    # A4 -- Stage-1 ratio. important: in stage2_input_mode="raw" Stage 1's
    # vocabulary never reaches Stage 2 (Step 3 decodes back to plain text), so
    # this axis is INERT by construction. Rather than report four identical
    # tokenizers as a "flat trend", keep ONE cell as an explicit null check:
    # if its metrics match REF exactly, inertness is demonstrated rather than
    # assumed. Under the other input modes the axis is live and all points run.
    if ref["stage2_input_mode"] == "raw":
        cells.append({**ref, "cell_id": "A4_ratio_0.5_nullcheck", "axis": "A4_stage1_ratio",
                      "stage1_ratio": 0.5,
                      "note": "expected identical to REF; Stage 1 is bypassed when input_mode=raw"})
    else:
        for r in [0.5, 0.6, 0.8, 1.0]:
            cells.append({**ref, "cell_id": f"A4_ratio_{r}", "axis": "A4_stage1_ratio", "stage1_ratio": r})

    # A5 -- unk (the original design) vs byte-fallback (byte_fallback = REF, already covers one point).
    cells.append({**ref, "cell_id": "A5_unk", "axis": "A5_unk_mode", "unk_mode": "unk"})

    # A6 -- normalization x joiner-handling (nfkc x preserve = REF already covers one point).
    # nfkc x delete is ALSO already covered exactly by A1_delete (identical
    # params) -- rather than pay for training an identical tokenizer twice
    # (real corpus wall-clock, not toy-corpus wall-clock), that cell is
    # marked `alias_of` and run_grid() copies A1_delete's result instead of
    # retraining. Every other (norm, jh) combination is genuinely novel.
    for norm in ["nfkc", "nfc", "none"]:
        for jh in ["preserve", "delete"]:
            if norm == "nfkc" and jh == "preserve":
                continue  # == REF, already counted
            cell = {**ref, "cell_id": f"A6_{norm}_{jh}", "axis": "A6_normalization_x_joiner", "normalization": norm, "joiner_handling": jh}
            if norm == "nfkc" and jh == "delete":
                cell["alias_of"] = "A1_delete"  # == A1_delete, identical params
            cells.append(cell)

    # A7 -- does training Stage 2 on a hash-sampled 35% of the windows change
    # the learned vocabulary? REF samples 35% because 100% of the full corpus
    # exceeds the 120 GiB cgroup cap. A reviewer will reasonably ask whether
    # that sampling shaped the result, so this axis answers it directly.
    #
    # DESIGN: hold everything else fixed and vary only sample_frac, on a corpus
    # slice small enough that sample_frac=1.0 genuinely fits in memory. If the
    # two cells agree on fertility, BPC, cross-word-token count and round-trip
    # integrity, the sampling is shown to be immaterial, and that conclusion
    # transfers to the full-corpus REF. Comparing 35%-of-big against
    # 100%-of-small would confound sampling with corpus size and prove nothing.
    A7_LINES = 800_000
    for frac in (1.0, 0.35):
        cells.append({**ref,
                      "cell_id": f"A7_s2sample_{int(frac * 100):03d}",
                      "axis": "A7_stage2_sample_frac",
                      "stage2_sample_frac": frac,
                      "max_lines": A7_LINES})

    # A8 -- Stage-2 input representation. This is a genuine methods finding, not a
    # candidate search: how the intermediate is passed between stages swings
    # fertility by ~8x, and the worst mode emits MORE tokens than characters.
    # Run at reduced scale because these are documentation cells, not the shipped
    # tokenizer, and token_strings in particular is deliberately the known defect.
    A8_LINES = 200_000
    for mode in ("decoded_spaced", "token_strings"):
        cells.append({**ref,
                      "cell_id": f"A8_input_{mode}",
                      "axis": "A8_stage2_input_mode",
                      "stage2_input_mode": mode,
                      "max_lines": A8_LINES,
                      "note": "documents the input-representation effect; token_strings is the "
                              "double-ByteLevel-encoding defect reproduced on purpose"})
    cells.append({**ref, "cell_id": "A8_input_raw_200k", "axis": "A8_stage2_input_mode",
                  "max_lines": A8_LINES,
                  "note": "same 200k slice as the other A8 cells, so the comparison is like-for-like"})

    return ref, cells


def describe_diff(ref, cell):
    param_keys = ["vocab_size", "stage1_ratio", "joiner_handling", "stage2_split", "unk_mode",
                  "normalization", "stage2_sample_frac", "stage2_chunk_tokens",
                  "stage2_max_token_length", "max_lines", "stage2_input_mode"]
    diffs = [f"{k}: {ref[k]} -> {cell[k]}" for k in param_keys if ref.get(k) != cell.get(k)]
    return "; ".join(diffs) if diffs else "REF baseline -- all axes at the fixed production defaults"


# ==============================================================================
# PER-CELL METRICS
# ==============================================================================
_JOINER_HELDOUT_KEEP_FIELD = "text"


def evaluate_cell(cell_dir, cell_id, manifest, heldout_path):
    """Combines: (a) the structural + round-trip stats already computed by
    hf_tokenizer.run_pipeline() inside `manifest`, with (b) a fair fertility
    /BPC-proxy/bytes-per-token/unk-rate pass over the FIXED held-out RAW
    text slice, via measure_fertility's standalone (no-network) adapter.
    """
    stage2_model = manifest["paths"]["stage2_model"]
    structural = manifest["structural_stats"]

    adapter = mf.TokenizersJsonAdapter(stage2_model, unk_token="<unk>")
    records = list(mf.load_records(heldout_path, _JOINER_HELDOUT_KEEP_FIELD, limit=None))
    fair = mf.evaluate(adapter, records, _JOINER_HELDOUT_KEEP_FIELD, label=cell_id)

    return {
        "fertility_tokens_per_word": fair["fertility_tokens_per_word"],
        "bytes_per_token": fair["bytes_per_token"],
        "bits_per_char_token_entropy_proxy": fair["bits_per_char_token_entropy_proxy"],
        "unk_rate": fair["unk_rate"],
        "unk_count": fair["unk_count"],
        "heldout_tokens": fair["total_tokens"],
        "heldout_words": fair["total_words"],
        "vocab_size_actual": structural["vocab_size"],
        "is_byte_level_vocab": structural["is_byte_level_vocab"],
        "tokens_with_zwj": structural["tokens_with_zwj"],
        "tokens_with_zwnj": structural["tokens_with_zwnj"],
        "tokens_with_internal_space": structural["tokens_with_internal_space"],
        "merge_count": structural["merge_count"],
        "merges_crossing_word_boundary": structural["merges_crossing_word_boundary"],
        "round_trip_integrity_rate": manifest["round_trip_integrity_rate"],
        "round_trip_checked": manifest["round_trip_checked"],
        "round_trip_failures": len(manifest["round_trip_failures"]),
        "wall_clock_train_sec": manifest["total_sec"],
        # Summary scalars from structural_stats()'s richer, ADDITIVE fields
        # (token-length histogram / longest tokens / script-by-token --
        # the full detail lives in this cell's own <cell_id>_manifest.json,
        # already written by run_pipeline(); these are just enough to make
        # the CSV self-sufficient for a quick scan without opening every
        # cell's JSON). `.get()` with a default in case an OLD manifest
        # predating this instrumentation is ever re-read via --force off.
        "longest_token_chars": (structural.get("longest_tokens") or [{"length_chars": None}])[0]["length_chars"],
        "tokens_pure_devanagari": (structural.get("tokens_by_dominant_script") or {}).get("pure_devanagari"),
        "tokens_pure_gurmukhi": (structural.get("tokens_by_dominant_script") or {}).get("pure_gurmukhi"),
        "tokens_pure_latin": (structural.get("tokens_by_dominant_script") or {}).get("pure_latin"),
        "tokens_mixed_or_other": (structural.get("tokens_by_dominant_script") or {}).get("mixed_or_other"),
    }


# ==============================================================================
# ORCHESTRATOR
# ==============================================================================
CSV_FIELDNAMES = [
    "cell_id", "axis", "description",
    "vocab_size_requested", "stage1_ratio", "joiner_handling", "stage2_split", "unk_mode", "normalization",
    # Stage-2 controls. Not scientific axes (except where A7/A8 vary them); recorded
    # per cell so every tokenizer's training conditions are auditable from the CSV
    # alone, without cross-referencing the manifests.
    "stage2_input_mode", "stage2_chunk_tokens", "stage2_max_token_length",
    "stage2_sample_frac", "max_lines", "note",
    "vocab_size_actual", "is_byte_level_vocab",
    "fertility_tokens_per_word", "bytes_per_token", "bits_per_char_token_entropy_proxy",
    "unk_rate", "unk_count", "heldout_tokens", "heldout_words",
    "tokens_with_zwj", "tokens_with_zwnj", "tokens_with_internal_space",
    "merge_count", "merges_crossing_word_boundary",
    "round_trip_integrity_rate", "round_trip_checked", "round_trip_failures",
    "wall_clock_train_sec",
    "longest_token_chars", "tokens_pure_devanagari", "tokens_pure_gurmukhi",
    "tokens_pure_latin", "tokens_mixed_or_other",
]


def run_grid(train_path, heldout_path, output_dir, output_csv, vocab_size, stage1_ratio, only=None, force=False):
    ref, cells = build_grid(vocab_size=vocab_size, stage1_ratio=stage1_ratio)
    if only:
        wanted = set(only)
        cells = [c for c in cells if c["cell_id"] in wanted]
        missing = wanted - {c["cell_id"] for c in cells}
        if missing:
            logger.warning(f"--only referenced unknown cell id(s), ignored: {missing}")

    os.makedirs(output_dir, exist_ok=True)
    rows = []
    manifests_by_cell_id = {}

    logger.info(f"Running {len(cells)} ablation cell(s): {[c['cell_id'] for c in cells]}")

    for cell in cells:
        cell_id = cell["cell_id"]
        cell_dir = os.path.join(output_dir, cell_id)
        manifest_path = os.path.join(cell_dir, f"{cell_id}_manifest.json")

        logger.info("-" * 70)
        logger.info(f"Cell {cell_id} ({cell['axis']}) -- {describe_diff(ref, cell)}")

        alias_of = cell.get("alias_of")
        if alias_of is not None:
            # Identical params to an earlier cell (e.g. A6_nfkc_delete ==
            # A1_delete) -- reuse that cell's manifest instead of paying for
            # a second, wasted training run on the real corpus.
            if alias_of not in manifests_by_cell_id:
                logger.error(
                    f"   alias_of='{alias_of}' but that cell has not run yet in this invocation "
                    f"(likely used --only without including it). Skipping {cell_id}."
                )
                continue
            logger.info(f"   Identical params to '{alias_of}' -- reusing its result instead of retraining.")
            manifest = manifests_by_cell_id[alias_of]
        elif os.path.exists(manifest_path) and not force:
            logger.info(f"   Manifest already exists at {manifest_path} -- skipping retraining (use --force to redo).")
            import json

            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        else:
            t0 = time.perf_counter()
            manifest = hft.run_pipeline(
                input_jsonl=train_path,
                output_dir=cell_dir,
                tag=cell_id,
                vocab_size=cell["vocab_size"],
                stage1_ratio=cell["stage1_ratio"],
                joiner_handling=cell["joiner_handling"],
                stage2_split=cell["stage2_split"],
                unk_mode=cell["unk_mode"],
                normalization=cell["normalization"],
                stage2_chunk_tokens=cell.get("stage2_chunk_tokens", 8),
                stage2_max_token_length=cell.get("stage2_max_token_length"),
                stage2_sample_frac=cell.get("stage2_sample_frac"),
                max_lines=cell.get("max_lines"),
                stage2_input_mode=cell.get("stage2_input_mode", "raw"),
            )
            logger.info(f"   Trained in {time.perf_counter() - t0:.1f}s wall-clock")

        manifests_by_cell_id[cell_id] = manifest
        metrics = evaluate_cell(cell_dir, cell_id, manifest, heldout_path)

        row = {
            "cell_id": cell_id,
            "axis": cell["axis"],
            "description": describe_diff(ref, cell),
            "vocab_size_requested": cell["vocab_size"],
            "stage1_ratio": cell["stage1_ratio"],
            "joiner_handling": cell["joiner_handling"],
            "stage2_split": cell["stage2_split"],
            "unk_mode": cell["unk_mode"],
            "stage2_chunk_tokens": cell.get("stage2_chunk_tokens"),
            "stage2_max_token_length": cell.get("stage2_max_token_length"),
            "stage2_sample_frac": cell.get("stage2_sample_frac"),
            "max_lines": cell.get("max_lines"),
            "stage2_input_mode": cell.get("stage2_input_mode"),
            "note": cell.get("note", ""),
            "normalization": cell["normalization"],
            **metrics,
        }
        rows.append(row)

        # Write the CSV incrementally after every cell, so an interrupted
        # run leaves a usable partial table rather than nothing at all.
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

        # round_trip_integrity_rate is None (not 0.0) when every built-in
        # sample was OOV-skipped for this cell's vocab -- see
        # hf_tokenizer.round_trip_integrity()'s docstring. Format
        # defensively so an inconclusive cell doesn't crash the whole grid.
        rt_rate = metrics["round_trip_integrity_rate"]
        rt_str = f"{rt_rate*100:.1f}%" if rt_rate is not None else "N/A (OOV)"
        logger.info(
            f"   fertility={metrics['fertility_tokens_per_word']:.4f} | "
            f"BPC-proxy={metrics['bits_per_char_token_entropy_proxy']:.4f} | "
            f"unk_rate={metrics['unk_rate']*100:.2f}% | "
            f"cross_word_tokens={metrics['tokens_with_internal_space']} | "
            f"zwj_tokens={metrics['tokens_with_zwj']} | "
            f"round_trip={rt_str} | "
            f"wall_clock={metrics['wall_clock_train_sec']:.1f}s"
        )

    logger.info("-" * 70)
    logger.info(f"Wrote {len(rows)} row(s) -> {output_csv}")
    return rows


# ==============================================================================
# CLI
# ==============================================================================
def _build_arg_parser():
    p = argparse.ArgumentParser(description="Runs the HANDBOOK.md grid (A1-A6) and writes one tidy CSV.")
    p.add_argument("--train-corpus", required=True,
                    help="combined_train.jsonl from preprocessing.py's split stage (RAW, not pretokenized). "
                    "This must NOT be the unsplit combined_for_tokenizer.jsonl, or ablation cells train on "
                    "text that also appears in the held-out slice.")
    p.add_argument("--heldout-corpus", required=True,
                    help="combined_heldout.jsonl from preprocessing.py's split stage -- the canonical, "
                    "tokenizer-training-untouched held-out slice every cell evaluates against.")
    p.add_argument("--output-dir", required=True, help="Root directory for per-cell tokenizer artifacts and the fixed corpus slices")
    p.add_argument("--output-csv", required=True, help="Path to write the tidy ablation results CSV")
    p.add_argument("--vocab-size", type=int, default=32_000, help="REF vocab size (default 32000, the 'golden compromise')")
    p.add_argument("--stage1-ratio", type=float, default=0.70, help="REF Stage-1 ratio (default 0.70)")
    p.add_argument("--train-lines", type=int, default=300_000, help="Lines sampled for TRAINING each cell from --train-corpus (fixed across all cells)")
    p.add_argument("--heldout-lines", type=int, default=20_000,
                    help="Lines sampled for EVALUATING each cell from --heldout-corpus (fixed across all cells). "
                    "Pass a value >= the held-out corpus's line count (or omit sampling by setting this very "
                    "high) to evaluate on the ENTIRE canonical held-out slice instead of a sub-sample.")
    p.add_argument("--seed", type=int, default=42, help="Seed for the corpus-slice sampling (does not affect BPE training itself, which is deterministic given its input)")
    p.add_argument("--only", default=None, help="Comma-separated subset of cell_ids to run (for a partial run or a resume)")
    p.add_argument("--force", action="store_true", help="Retrain a cell even if its manifest already exists")
    p.add_argument("--log-file", default=None, help="Defaults to <output-dir>/ablation_runner.log")
    return p


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    log_file = args.log_file or os.path.join(args.output_dir, "ablation_runner.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )

    if os.path.abspath(args.train_corpus) == os.path.abspath(args.heldout_corpus):
        logger.error("--train-corpus and --heldout-corpus resolve to the SAME file -- refusing to run. "
                     "They must be preprocessing.py's separate combined_train.jsonl / combined_heldout.jsonl outputs.")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info("Ablation grid runner (WSDM sprint)")
    logger.info(f"  train_corpus   = {args.train_corpus}")
    logger.info(f"  heldout_corpus = {args.heldout_corpus}")
    logger.info(f"  output_dir     = {args.output_dir}")
    logger.info(f"  train_lines    = {args.train_lines:,}")
    logger.info(f"  heldout_lines  = {args.heldout_lines:,}")
    logger.info(f"  seed           = {args.seed}")
    logger.info("=" * 70)

    train_path, heldout_path = build_corpus_slices(
        args.train_corpus, args.heldout_corpus, args.output_dir, args.train_lines, args.heldout_lines, args.seed
    )

    only = [c.strip() for c in args.only.split(",")] if args.only else None
    run_grid(
        train_path, heldout_path, args.output_dir, args.output_csv,
        vocab_size=args.vocab_size, stage1_ratio=args.stage1_ratio, only=only, force=args.force,
    )

    logger.info("=" * 70)
    logger.info("ABLATION GRID COMPLETE")
    logger.info(f"   Results: {args.output_csv}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
