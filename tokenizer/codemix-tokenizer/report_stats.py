#!/usr/bin/env python3
# ==============================================================================
# SUTRADHAR AI -- Consolidated Stats Reporter (WSDM sprint, exhaustive-
# instrumentation pass, 21 Aug 2026)
# ==============================================================================
# Every other script in this pipeline (download_corpus.py, preprocessing.py,
# hf_tokenizer.py, ablation_runner.py, measure_fertility.py, train_small_lm.py)
# writes a JSON stats artifact next to its real output. This script is the one
# place that reads all of those back, producing one consolidated Markdown
# report and one consolidated CSV instead of a dozen scattered JSON files.
#
# THIS SCRIPT IS READ-only. It never writes into, modifies, or deletes any
# pipeline artifact -- it only reads the JSON/CSV files other scripts already
# produced and writes its own two NEW output files (--output-md/--output-csv).
# Losing or malforming ITS output would be a shame; it must never be able to
# damage the actual corpus/tokenizer/model artifacts it is reporting on, and
# it never touches them.
#
# ROBUSTNESS: a malformed, half-written, or missing JSON file (e.g. a stats
# file from a run that crashed mid-write, or a stage that simply has not run
# yet on this node) is skipped with a logged warning, never a crash -- this
# script has to work with a partially-finished sprint, not just a perfect
# end-to-end run.
#
# HOW FILES ARE FOUND AND CLASSIFIED: every *.json under each --search-dir
# (recursively) is classified by filename convention (see CATEGORY_BY_STEM
# below) -- these are exactly the filenames the other 6 scripts in this
# sprint write, by construction, so no guessing is involved. *.csv files are
# also picked up and classified by their header row, since ablation_runner.py
# and train_small_lm.py's own tidy CSVs are already the best, most reliable
# source for their respective grid tables (better than re-deriving a table
# from N per-cell JSON files when a single CSV already IS that table).
#
# Usage:
#   python report_stats.py \
#       --search-dir data/raw/logs \
#       --search-dir workdir/logs \
#       --search-dir tokenizer_out \
#       --search-dir ablation_runs \
#       --search-dir small_lm_out \
#       --output-md report.md --output-csv report.csv
#   # Or, more simply, one shared parent directory covering everything:
#   python report_stats.py --search-dir . --output-md report.md --output-csv report.csv
# ==============================================================================

import argparse
import csv
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_utils as stu  # noqa: E402  (shared, additive-only instrumentation helpers)

logger = logging.getLogger("report_stats")


# ==============================================================================
# DISCOVERY
# ==============================================================================
def _walk_files(search_dirs, suffix):
    seen = set()
    for root_dir in search_dirs:
        if not os.path.isdir(root_dir):
            logger.warning(f"--search-dir '{root_dir}' does not exist or is not a directory -- skipping.")
            continue
        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in filenames:
                if fn.endswith(suffix):
                    full = os.path.abspath(os.path.join(dirpath, fn))
                    if full not in seen:
                        seen.add(full)
                        yield full


CATEGORY_BY_STEM = {
    "download_stats": "download",
    "verify_stats": "download_verify",
    "hinglish_stats": "preprocessing_source",
    "phinglish_stats": "preprocessing_source",
    "hindi_stats": "preprocessing_source",
    "punjabi_stats": "preprocessing_source",
    "slang_stats": "preprocessing_source",
    "polysemy_stats": "preprocessing_source",
    "combine_stats": "preprocessing_combine",
    "split_stats": "preprocessing_split",
    "analyze_stats": "preprocessing_analyze",
    "fertility_stats": "fertility_eval",
}


def classify_json(path, data):
    """Filename-convention-based classification -- these are exactly the
    names the other scripts in this sprint write, by construction. A few
    categories are then REFINED using the loaded content, because the same
    filename SHAPE (`{tag}_manifest.json`) is written by both a standalone
    hf_tokenizer.py run and an ablation_runner.py cell -- run_pipeline() is
    literally the same function call in both cases, so the two are told
    apart by path shape (an ablation cell's manifest lives at
    `<output_dir>/<cell_id>/<cell_id>_manifest.json` -- its own directory
    name matches its own file stem) rather than by content.
    """
    stem = os.path.basename(path)
    if stem.endswith(".json"):
        stem = stem[:-5]

    if stem in CATEGORY_BY_STEM:
        return CATEGORY_BY_STEM[stem]
    if stem == "run_manifest":
        return "run_manifest"
    if stem.endswith("_small_lm_result"):
        return "small_lm_cell"
    if stem.endswith("_manifest"):
        parent_dir_name = os.path.basename(os.path.dirname(path))
        if parent_dir_name and stem.startswith(parent_dir_name):
            return "ablation_cell_manifest"
        return "tokenizer_training_manifest"
    return "other_json"


def classify_csv_header(fieldnames):
    fields = set(fieldnames or [])
    if "cell_id" in fields and "fertility_tokens_per_word" in fields:
        return "ablation_grid_csv"
    if "cell_tag" in fields and "bpc" in fields:
        return "small_lm_csv"
    if "label" in fields and "fertility_tokens_per_word" in fields:
        return "fertility_comparison_csv"
    return "other_csv"


# ==============================================================================
# SAFE, GENERIC FLATTENING -- for the consolidated CSV. Never crashes; large
# lists/dicts are summarized by length rather than inlined, so one runaway
# field (e.g. a training loss curve with tens of thousands of entries) can
# never blow up the consolidated CSV -- the full detail always still lives
# in the original per-stage JSON file, which this report always names.
# ==============================================================================
_MAX_INLINE_LIST_ITEMS = 15


def flatten(obj, prefix="", out=None):
    if out is None:
        out = {}
    try:
        if isinstance(obj, dict):
            for k, v in obj.items():
                flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
        elif isinstance(obj, list):
            if len(obj) == 0:
                out[prefix] = "[]"
            elif all(isinstance(x, (int, float, str, bool)) or x is None for x in obj) and len(obj) <= _MAX_INLINE_LIST_ITEMS:
                out[prefix] = "|".join(str(x) for x in obj)
            else:
                out[f"{prefix}_length"] = len(obj)
                out[f"{prefix}_note"] = "list too long/non-scalar to inline here -- see the source JSON directly"
        else:
            out[prefix] = obj
    except Exception as e:  # noqa: BLE001 -- a reporting bug must never crash the reporter
        out[prefix or "flatten_error"] = f"<flatten failed: {e}>"
    return out


def g(d, *path, default=None):
    """Safe nested .get() chain -- returns `default` on any missing key,
    wrong type, or exception, never raises."""
    cur = d
    try:
        for p in path:
            cur = cur[p]
        return cur if cur is not None else default
    except Exception:
        return default


def load_json_safe(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Could not read/parse JSON '{path}': {e} -- skipping.")
        return None


def load_csv_safe(path):
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            return reader.fieldnames, rows
    except Exception as e:
        logger.warning(f"Could not read/parse CSV '{path}': {e} -- skipping.")
        return None, []


# ==============================================================================
# MARKDOWN SECTIONS
# ==============================================================================
def _fmt(x, spec=None):
    if x is None:
        return "N/A"
    if spec:
        try:
            return format(x, spec)
        except Exception:
            return str(x)
    return str(x)


def _fmt_pct(x):
    if x is None:
        return "N/A"
    try:
        return f"{x*100:.2f}%"
    except Exception:
        return str(x)


def section_download(files):
    lines = ["## Download & Verify\n"]
    if not files:
        lines.append("_No download_stats.json / verify_stats.json found under the given --search-dir(s)._\n")
        return "\n".join(lines)
    for path, data in files:
        cat = classify_json(path, data)
        if cat == "download":
            lines.append(f"**{path}**\n")
            lines.append(f"- Wall-clock: {_fmt(g(data,'wall_clock_sec'), '.1f')} s")
            lines.append(f"- New bytes transferred this run: {_fmt(g(data,'total_new_bytes_this_run'))}")
            lines.append(f"- Throughput: {_fmt(g(data,'throughput_mb_per_sec'), '.1f')} MB/s")
            lines.append(f"- Xet dedup ratio: {_fmt(g(data,'xet_dedup_ratio'))} "
                         f"({g(data,'xet_dedup_note', default='')[:140]}...)")
            per_file = g(data, "per_file", default={})
            for f, pf in per_file.items():
                lines.append(f"  - `{f}`: +{_fmt(g(pf,'new_bytes_this_run'))} bytes this run "
                             f"(now {_fmt(g(pf,'bytes_after_this_run'))} / expected {_fmt(g(pf,'expected_bytes'))})")
            lines.append("")
        elif cat == "download_verify":
            lines.append(f"**{path}**\n")
            lines.append(f"- All files verified OK: {g(data, 'all_ok')}")
            lines.append(f"- Total on disk: {_fmt(g(data,'total_actual_bytes'))} bytes "
                         f"vs expected {_fmt(g(data,'total_expected_bytes'))} bytes")
            lines.append("")
    return "\n".join(lines)


def section_preprocessing(source_files, combine_files, split_files, analyze_files):
    lines = ["## Preprocessing\n"]

    lines.append("### Per-source ingestion\n")
    if source_files:
        lines.append("| source file | lines_written | lines_read | rejected_total | wall_clock_sec | lines_per_sec |")
        lines.append("|---|---|---|---|---|---|")
        for path, data in source_files:
            if data.get("skipped_entirely"):
                lines.append(f"| {os.path.basename(path)} | SKIPPED | - | - | - | - | ({data.get('reason')}) |")
                continue
            # NOTE: rejected.total defaults to 0, not N/A -- Accumulator only stores keys that were
            # actually incremented at least once, so its absence genuinely means "zero rejections
            # recorded for this run" rather than "this run didn't track rejections."
            lines.append(
                f"| {os.path.basename(path)} | {_fmt(g(data,'lines_written'))} | {_fmt(g(data,'lines_read'))} | "
                f"{_fmt(g(data,'rejected.total', default=0))} | {_fmt(g(data,'wall_clock_sec'),'.1f')} | "
                f"{_fmt(g(data,'lines_per_sec'),'.0f')} |"
            )
    else:
        lines.append("_No per-source stats (hinglish/phinglish/hindi/punjabi/slang/polysemy)_stats.json found._")
    lines.append("")

    lines.append("### Combine + dedup\n")
    for path, data in combine_files:
        lines.append(f"**{path}**\n")
        lines.append(f"- Lines seen / kept / duplicates removed: "
                     f"{_fmt(g(data,'lines_seen_total'))} / {_fmt(g(data,'lines_kept_total'))} / "
                     f"{_fmt(g(data,'duplicates_removed_total'))}")
        lines.append(f"- Overall dedup rate: {_fmt_pct(g(data,'overall_dedup_rate'))} "
                     "(high on Hindi shards is EXPECTED -- see download_stats.json's Xet dedup note: "
                     "IndicCorpV2's Hindi shards are known to overlap)")
        per_source = g(data, "per_source_contribution", default={})
        if per_source:
            lines.append("\n| source | lines_seen | unique_kept | dedup_rate |")
            lines.append("|---|---|---|---|")
            for src, s in per_source.items():
                lines.append(f"| {src} | {_fmt(g(s,'lines_seen'))} | {_fmt(g(s,'unique_kept'))} | "
                             f"{_fmt_pct(g(s,'dedup_rate'))} |")
        lines.append("")

    lines.append("### Train/held-out split\n")
    for path, data in split_files:
        lines.append(f"**{path}**\n")
        lines.append(f"- Train lines/chars: {_fmt(g(data,'train_lines'))} / {_fmt(g(data,'train_chars'))}")
        lines.append(f"- Held-out lines/chars: {_fmt(g(data,'heldout_lines'))} / {_fmt(g(data,'heldout_chars'))}")
        lines.append("")

    lines.append("### Corpus-level analysis (script distribution, joiners)\n")
    for path, data in analyze_files:
        lines.append(f"**{path}**\n")
        script = g(data, "script_distribution", default=None) or {k: v for k, v in data.items() if "devanagari" in str(k).lower() or "gurmukhi" in str(k).lower()}
        lines.append(f"- Raw fields available: {', '.join(sorted(data.keys()))}")
        lines.append("")

    return "\n".join(lines)


def section_tokenizer(files):
    lines = ["## Tokenizer training runs\n"]
    if not files:
        lines.append("_No `{tag}_manifest.json` tokenizer-training manifests found._\n")
        return "\n".join(lines)
    lines.append("| tag / file | vocab target -> actual | merges | train wall-clock (s) | "
                 "fertility (heldout) | BPC-proxy | unk_rate | round-trip | total training tokens |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for path, data in files:
        struct = g(data, "structural_stats", default={})
        heldout = g(data, "heldout_vocabulary_analysis", default={})
        token_count = g(data, "training_corpus_token_count", default={})
        tag = g(data, "config", "tag", default=os.path.basename(path))
        lines.append(
            f"| {tag} | {_fmt(g(data,'config','vocab_size'))} -> {_fmt(g(struct,'vocab_size'))} | "
            f"{_fmt(g(struct,'merge_count'))} | {_fmt(g(data,'total_sec'),'.1f')} | "
            f"{_fmt(g(heldout,'overall_fertility'))} | {_fmt(g(data,'bits_per_char_token_entropy_proxy'))} | "
            f"{_fmt_pct(g(heldout,'unk_rate'))} | {_fmt_pct(g(data,'round_trip_integrity_rate'))} | "
            f"{_fmt(g(token_count,'total_tokens'))} |"
        )
    lines.append("")
    lines.append("_Full per-tokenizer detail (longest tokens, Zipf curve, token-length histogram, "
                 "per-language fertility) lives in each `{tag}_manifest.json` file listed above -- "
                 "this table is the at-a-glance summary only._\n")
    return "\n".join(lines)


def section_ablation(csv_rows_by_file, manifest_files):
    lines = ["## Ablation grid\n"]
    grid_csvs = [(p, hdr, rows) for p, hdr, rows in csv_rows_by_file if classify_csv_header(hdr) == "ablation_grid_csv"]
    if grid_csvs:
        for path, hdr, rows in grid_csvs:
            lines.append(f"**{path}** ({len(rows)} cell(s))\n")
            lines.append("| cell_id | axis | vocab actual | fertility | BPC-proxy | unk_rate | round-trip | "
                         "cross-word tokens | zwj tokens | longest token (chars) | wall-clock (s) |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for r in rows:
                lines.append(
                    f"| {r.get('cell_id','')} | {r.get('axis','')} | {r.get('vocab_size_actual','')} | "
                    f"{r.get('fertility_tokens_per_word','')} | {r.get('bits_per_char_token_entropy_proxy','')} | "
                    f"{r.get('unk_rate','')} | {r.get('round_trip_integrity_rate','')} | "
                    f"{r.get('tokens_with_internal_space','')} | {r.get('tokens_with_zwj','')} | "
                    f"{r.get('longest_token_chars','')} | {r.get('wall_clock_train_sec','')} |"
                )
            lines.append("")
    else:
        lines.append(f"_No ablation grid CSV found (expected a CSV with a `cell_id` + "
                     f"`fertility_tokens_per_word` header, i.e. --output-csv from ablation_runner.py). "
                     f"{len(manifest_files)} individual ablation cell manifest(s) were found instead -- "
                     f"re-run ablation_runner.py to regenerate its consolidated CSV, or point --search-dir "
                     f"at wherever --output-csv was written._\n")
    return "\n".join(lines)


def section_small_lm(csv_rows_by_file, cell_files):
    lines = ["## Small-LM real BPC (GPU phase)\n"]
    lm_csvs = [(p, hdr, rows) for p, hdr, rows in csv_rows_by_file if classify_csv_header(hdr) == "small_lm_csv"]
    if lm_csvs:
        for path, hdr, rows in lm_csvs:
            lines.append(f"**{path}** ({len(rows)} cell(s))\n")
            lines.append("| cell_tag | vocab_size | n_params | tokens_trained | tokens/sec | "
                         "peak GPU mem (bytes) | mean train loss (nats) | val BPC |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for r in rows:
                lines.append(
                    f"| {r.get('cell_tag','')} | {r.get('vocab_size','')} | {r.get('n_params','')} | "
                    f"{r.get('tokens_trained','')} | {r.get('tokens_per_sec','')} | "
                    f"{r.get('peak_gpu_memory_bytes','')} | {r.get('mean_train_loss_nats','')} | "
                    f"{r.get('bpc','')} |"
                )
            lines.append("")
    elif cell_files:
        lines.append(f"_No consolidated small-LM CSV found; {len(cell_files)} individual "
                     f"`{{cell_tag}}_small_lm_result.json` file(s) were found instead -- see "
                     f"train_small_lm.py's --output-csv for the intended consolidated table._\n")
    else:
        lines.append("_No small-LM results found -- this is the GPU-bound phase and may simply not "
                     "have run yet on this node._\n")
    lines.append("_The FULL per-step loss curve for each cell lives in that cell's own "
                 "`{cell_tag}_small_lm_result.json` (`loss_curve` field) -- not reproduced in this table._\n")
    return "\n".join(lines)


def section_fertility(csv_rows_by_file, fertility_json_files):
    lines = ["## Fair cross-tokenizer fertility comparison (measure_fertility.py)\n"]
    fert_csvs = [(p, hdr, rows) for p, hdr, rows in csv_rows_by_file if classify_csv_header(hdr) == "fertility_comparison_csv"]
    if not fert_csvs and not fertility_json_files:
        lines.append("_No measure_fertility.py output found._\n")
        return "\n".join(lines)
    for path, hdr, rows in fert_csvs:
        lines.append(f"**{path}**\n")
        lines.append("| label | fertility | bytes/token | BPC-proxy | unk_rate | OOV proxy (single-char tok rate) | round-trip |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in rows:
            lines.append(
                f"| {r.get('label','')} | {r.get('fertility_tokens_per_word','')} | "
                f"{r.get('bytes_per_token','')} | {r.get('bits_per_char_token_entropy_proxy','')} | "
                f"{r.get('unk_rate','')} | {r.get('single_char_token_rate_oov_proxy','')} | "
                f"{r.get('roundtrip_rate','')} |"
            )
        lines.append("")
    return "\n".join(lines)


def section_provenance(run_manifest_files):
    lines = ["## Run provenance (every script's own run_manifest.json)\n"]
    if not run_manifest_files:
        lines.append("_No run_manifest.json files found._\n")
        return "\n".join(lines)
    lines.append("| script | hostname | started | wall_clock_sec | key library versions |")
    lines.append("|---|---|---|---|---|")
    for path, data in run_manifest_files:
        libs = g(data, "library_versions", default={})
        lib_str = ", ".join(f"{k}={v}" for k, v in libs.items() if k not in ("python", "python_executable") and v)
        lines.append(
            f"| {g(data,'script')} | {g(data,'hostname')} | {g(data,'started_at_iso')} | "
            f"{_fmt(g(data,'wall_clock_sec'),'.1f')} | {lib_str} |"
        )
    lines.append("")
    return "\n".join(lines)


# ==============================================================================
# ORCHESTRATOR
# ==============================================================================
def build_report(search_dirs):
    json_paths = list(_walk_files(search_dirs, ".json"))
    csv_paths = list(_walk_files(search_dirs, ".csv"))

    json_entries = []  # (path, data, category)
    for p in json_paths:
        data = load_json_safe(p)
        if data is None or not isinstance(data, dict):
            continue
        cat = classify_json(p, data)
        json_entries.append((p, data, cat))

    csv_entries = []  # (path, fieldnames, rows, category)
    for p in csv_paths:
        hdr, rows = load_csv_safe(p)
        if hdr is None:
            continue
        cat = classify_csv_header(hdr)
        csv_entries.append((p, hdr, rows, cat))

    by_cat = {}
    for p, data, cat in json_entries:
        by_cat.setdefault(cat, []).append((p, data))

    csv_rows_by_file = [(p, hdr, rows) for p, hdr, rows, _cat in csv_entries]

    md_parts = []
    md_parts.append(f"# Sutradhar WSDM Sprint -- Consolidated Stats Report\n")
    md_parts.append(f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}  \n"
                     f"Search dirs: {', '.join(search_dirs)}  \n"
                     f"JSON artifacts found: {len(json_entries)}  |  CSV artifacts found: {len(csv_entries)}\n")

    # Flagship numbers callout -- the exact things last run could not answer.
    md_parts.append("## Flagship numbers\n")
    flagship = []
    for p, data in by_cat.get("tokenizer_training_manifest", []) + by_cat.get("ablation_cell_manifest", []):
        tc = g(data, "training_corpus_token_count", default=None)
        if tc and g(tc, "total_tokens") is not None:
            tag = g(data, "config", "tag", default=os.path.basename(p))
            flagship.append(f"- **{tag}**: {g(tc,'total_tokens'):,} total tokens produced encoding the "
                            f"training corpus ({g(tc,'lines')} lines, {g(tc,'tokens_per_word')} tokens/word) "
                            f"-- file: `{p}`")
    if flagship:
        md_parts.append("\n".join(flagship) + "\n")
    else:
        md_parts.append("_No tokenizer manifest yet reports `training_corpus_token_count` -- run "
                        "hf_tokenizer.py with `--count-training-tokens` (on by default via the CLI) to "
                        "get this number.\n")
    for p, data in by_cat.get("preprocessing_combine", []):
        md_parts.append(f"- Overall corpus dedup rate: {_fmt_pct(g(data,'overall_dedup_rate'))} "
                        f"({_fmt(g(data,'lines_kept_total'))} unique lines kept of "
                        f"{_fmt(g(data,'lines_seen_total'))} seen) -- file: `{p}`")
    for p, data in by_cat.get("download", []):
        md_parts.append(f"- Download: {_fmt(g(data,'total_new_bytes_this_run'))} new bytes this run "
                        f"(Xet dedup ratio not exposed by any documented API -- see `{p}`'s "
                        f"`xet_dedup_note` for the manual workaround)")
    md_parts.append("")

    md_parts.append(section_download(by_cat.get("download", []) + by_cat.get("download_verify", [])))
    md_parts.append(section_preprocessing(
        by_cat.get("preprocessing_source", []), by_cat.get("preprocessing_combine", []),
        by_cat.get("preprocessing_split", []), by_cat.get("preprocessing_analyze", []),
    ))
    md_parts.append(section_tokenizer(by_cat.get("tokenizer_training_manifest", [])))
    md_parts.append(section_ablation(csv_rows_by_file, by_cat.get("ablation_cell_manifest", [])))
    md_parts.append(section_small_lm(csv_rows_by_file, by_cat.get("small_lm_cell", [])))
    md_parts.append(section_fertility(csv_rows_by_file, by_cat.get("fertility_eval", [])))
    md_parts.append(section_provenance(by_cat.get("run_manifest", [])))

    md_parts.append("## All JSON files found (index)\n")
    md_parts.append("| category | file |")
    md_parts.append("|---|---|")
    for p, data, cat in sorted(json_entries, key=lambda t: (t[2], t[0])):
        md_parts.append(f"| {cat} | `{p}` |")
    md_parts.append("")

    markdown = "\n".join(md_parts)

    # CSV: one row per JSON file, generic flattened columns (union across
    # all files) -- see flatten()'s docstring for why large fields are
    # summarized rather than inlined.
    all_rows = []
    all_keys = set()
    for p, data, cat in json_entries:
        flat = flatten(data)
        row = {"file": p, "category": cat}
        row.update(flat)
        all_rows.append(row)
        all_keys.update(row.keys())

    fieldnames = ["file", "category"] + sorted(k for k in all_keys if k not in ("file", "category"))

    return markdown, fieldnames, all_rows


def _build_arg_parser():
    p = argparse.ArgumentParser(
        description="Reads every JSON/CSV stats artifact this pipeline's other scripts produced and "
        "writes one consolidated Markdown report + one consolidated CSV. Read-only: never modifies any "
        "pipeline artifact."
    )
    p.add_argument("--search-dir", action="append", required=True, dest="search_dirs",
                    help="Repeatable. Root directory to search recursively for *.json/*.csv stats "
                    "artifacts. Pass one per stage's output location, or one shared parent directory.")
    p.add_argument("--output-md", required=True, help="Path to write the consolidated Markdown report.")
    p.add_argument("--output-csv", required=True, help="Path to write the consolidated flat CSV.")
    p.add_argument("--log-file", default=None)
    return p


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()] + ([logging.FileHandler(args.log_file)] if args.log_file else []),
    )

    logger.info("=" * 70)
    logger.info("Consolidated stats reporter")
    logger.info(f"  search_dirs = {args.search_dirs}")
    logger.info("=" * 70)

    markdown, fieldnames, rows = build_report(args.search_dirs)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_md)) or ".", exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.write(markdown)
    logger.info(f"Wrote Markdown report -> {args.output_md}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)) or ".", exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    logger.info(f"Wrote consolidated CSV -> {args.output_csv} ({len(rows)} row(s), {len(fieldnames)} column(s))")

    logger.info("=" * 70)
    logger.info("DONE.")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
