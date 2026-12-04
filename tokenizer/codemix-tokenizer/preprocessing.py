#!/usr/bin/env python3
# ==============================================================================
# SUTRADHAR AI, Data Preprocessing Pipeline (v3, WSDM Sprint)
# ==============================================================================
# Produces: combined_for_tokenizer.jsonl  ->  feeds into hf_tokenizer.py
#
# AUTHORITATIVE SOURCE OF TRUTH per project convention: this file, not
# DataPreprocessing.ipynb. The notebook's cells are not in execution order
# and several trailing cells were hit-and-trial that never ran for the real
# preprocessing (e.g. cells 44/47 used indic_vocab/roman_indic_vocab and both
# yielded 0 rows). Where the notebook and this file disagree, THIS FILE WINS.
# The cell -> function -> output-file mapping below was cross-checked against
# the notebook's actual (out-of-order) cell outputs, see
# Report/Research/WSDM_Tokenizer/EVIDENCE_INDEX.md §1 for the reproduction
# commands used to verify each mapping.
#
# What this file reproduces (notebook cell -> output file):
#   Cell 40  ->  hinglish_preprocessed.jsonl   (preprocess_hinglish on raw L3Cube)
#   Cell 34  ->  phinglish.jsonl               (Latin-ratio filter on hinglish)
#   Cell 19  ->  hindi_clean.jsonl             (streaming IndicCorpV2 Hindi)
#   Cell 20  ->  punjabi_clean.jsonl           (streaming IndicCorpV2 Punjabi)
#   Cell 29  ->  slang_multilingual.jsonl      (slang CSV)
#   Cell 33  ->  polysemy_hindi_wnli.jsonl     (IndicGLUE WNLI)
#   Cell 31  ->  combined_for_tokenizer.jsonl  (combine + dedup)
#
# NO CLEANING-LOGIC CHANGES were made for this sprint relative to the prior
# finalised preprocessing.py, the functions below (normalize_unicode,
# normalize_text_indic, detect_script, clean_text, valid_sentence,
# preprocess_hinglish) are byte-for-byte the same transforms as before. What
# changed for the sprint is purely operational:
#   - Hardcoded paths -> --input/--output-dir/--workdir style CLI arguments.
#   - --stages to run a subset (needed for the mandatory smoke test, see
#     HANDBOOK.md, since hindi/punjabi/polysemy need network access
#     to hub datasets and hinglish needs a git clone; a smoke test
#     should not depend on any of that. Real data acquisition, cache
#     redirection and disk preflight are HANDBOOK.md, run once
#     before the mandatory smoke test).
#   - --max-docs to cap how many raw documents each streaming/loaded source
#     reads, so the smoke test finishes in seconds instead of "many hours".
#   - Skip-if-exists per step is preserved (delete a file to re-run that
#     step); now checked against --workdir instead of the cwd.
#
# Run via tmux on the GPU node (this whole file is CPU/network-bound, no
# GPU is used or needed; see HANDBOOK.md for the CPU/GPU map):
#   tmux new -s preprocess
#   python preprocessing.py --workdir data
#   # Ctrl+B, D to detach
# ==============================================================================

import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
import unicodedata

import pandas as pd
from tqdm import tqdm
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_utils as stu  # noqa: E402  (see module docstring: shared, additive-only instrumentation helpers)

logger = logging.getLogger("preprocessing")

# ==============================================================================
# DEFAULT FILE NAMES (all resolved relative to --workdir unless an absolute
# override is given via the matching --*-path flag)
# ==============================================================================
DEFAULT_L3CUBE_REPO_DIR = "code-mixed-nlp"
L3CUBE_GIT_URL = "https://github.com/l3cube-pune/code-mixed-nlp.git"
DEFAULT_SLANG_CSV = "slang_dataset.csv"

HINGLISH_OUT = "hinglish_preprocessed.jsonl"
PHINGLISH_OUT = "phinglish.jsonl"
HINDI_OUT = "hindi_clean.jsonl"
PUNJABI_OUT = "punjabi_clean.jsonl"
SLANG_OUT = "slang_multilingual.jsonl"
POLYSEMY_OUT = "polysemy_hindi_wnli.jsonl"
COMBINED_OUT = "combined_for_tokenizer.jsonl"
COMBINED_TRAIN_OUT = "combined_train.jsonl"
COMBINED_HELDOUT_OUT = "combined_heldout.jsonl"

# Files -> language tags for final combine (matches notebook Cell 30)
FILES_TO_COMBINE = {
    HINDI_OUT: "hi",
    PUNJABI_OUT: "pa",
    HINGLISH_OUT: "hinglish",
    PHINGLISH_OUT: "phinglish",
    SLANG_OUT: "slang",
    POLYSEMY_OUT: "hindi",
}

# Historical constants from FinalTraining_v5.py:210 --
# `raw_dataset.train_test_split(test_size=0.05, seed=42)` -- reused
# deliberately (not just the same numbers, the same library call) so the
# held-out slice this file now carves out is genuinely comparable to that
# protocol. See split_train_heldout() below.
DEFAULT_HELDOUT_FRAC = 0.05
DEFAULT_HELDOUT_SEED = 42

ALL_STAGES = ["hinglish", "phinglish", "hindi", "punjabi", "slang", "polysemy", "combine", "split", "analyze"]


# ==============================================================================
# ATOMIC OUTPUT WRITES -- a real robustness gap found while writing the
# Data acquisition: every stage below is guarded by a
# skip-if-exists check that only tests `os.path.exists(out_path) and
# os.path.getsize(out_path) > 0`. The Hindi/Punjabi stages stream from the
# Hub for "many hours" (the code's own comment) -- if the process is killed
# or the connection drops partway through, the partially-written output
# file still exists with non-zero size, so a naive re-run would SILENTLY
# treat a TRUNCATED corpus as "already done" and skip it entirely, with no
# warning. Fixed by writing to a `<out_path>.part` temp file and renaming it
# to the real path only after the loop finishes without an exception. An
# interrupted run leaves `<out_path>.part` behind (inspectable, and ignored
# by every skip-if-exists check, which only ever looks at the final name),
# and a re-run correctly starts that stage over from scratch rather than
# silently accepting a truncated file as complete. See HANDBOOK.md data
# acquisition phase for the operational instructions this backs.
# ==============================================================================


@contextlib.contextmanager
def atomic_output(out_path):
    """`with atomic_output(path) as f:` writes to `path + ".part"` and
    renames it to `path` only if the `with` block exits without raising.
    On an exception (interrupted run, crash, Ctrl-C), the `.part` file is
    left on disk for inspection and `path` itself is never created --
    so this stage's own skip-if-exists check will correctly redo the work
    on the next invocation instead of trusting a truncated file.
    """
    tmp_path = out_path + ".part"
    f = open(tmp_path, "w", encoding="utf-8")
    try:
        yield f
        f.close()
        os.replace(tmp_path, out_path)  # atomic on the same filesystem
    except BaseException:
        f.close()
        logger.error(f"   Interrupted while writing {out_path} -- partial data left at {tmp_path} (NOT renamed to the final name, so a re-run will redo this stage rather than silently accepting a truncated file).")
        raise


# ==============================================================================
# PRODUCTION FUNCTIONS (unchanged transforms, see header note above)
# ==============================================================================


def normalize_unicode(text):
    """NFKC normalization. (Notebook Cell 2, used by Hindi/Punjabi/slang)"""
    return unicodedata.normalize("NFKC", text)


def normalize_text_indic(text):
    """
    Indic text cleaner: NFC + URL/email/repeated-punctuation removal.
    (Notebook Cell 12, defined but only used in counting cells.
     Upgraded here for future robustness over bare normalize_unicode.)
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"([।!?]){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_script(text):
    """Detect dominant script. (Notebook Cell 3)"""
    if re.search(r"[ऀ-ॿ]", text):
        return "hindi"
    elif re.search(r"[਀-੿]", text):
        return "punjabi"
    elif re.search(r"[a-zA-Z]", text):
        return "roman"
    return "other"


def clean_text(text):
    """
    General-purpose text cleaner for slang/mixed data. (Notebook Cell 4)
    .lower() REMOVED, Llama 3 is a cased model; lowercasing blurs
    semantic distinctions ("Apple" vs "apple"). The notebook's slang
    pipeline lowercased, but for future data this is harmful.
    """
    text = normalize_unicode(text)

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)

    script = detect_script(text)
    if script == "roman":
        text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    else:
        text = re.sub(r"[^\w\sऀ-ॿ਀-੿]", " ", text)

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def valid_sentence(text, _return_reason=False):
    """5-200 word gate. (Notebook Cell 5, used by Hindi/Punjabi writing)

    `_return_reason` is an ADDITIVE, backward-compatible extension for
    stats collection: with the default False, this returns exactly the
    same bool it always has (verified: every existing call site passes no
    second argument, so behaviour is byte-for-byte unchanged). With
    `_return_reason=True`, returns (bool, reason_or_None) instead, so
    callers that want a rejection-reason BREAKDOWN (not just an aggregate
    reject count) can get one without duplicating this gate's logic.
    """
    words = text.split()
    n = len(words)
    ok = 5 <= n <= 200
    if not _return_reason:
        return ok
    if ok:
        return True, None
    return False, ("too_short" if n < 5 else "too_long")


# Pre-compiled regexes for Hinglish cleaning
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>")


def preprocess_hinglish(text, _return_reason=False):
    """
    Light-touch Hinglish cleaner. (Notebook Cell 39, the ACTUAL production
    function that produced hinglish_preprocessed.jsonl in Cell 40.)
    Preserves case and code-mixing. Filters spam via word-ratio check.

    `_return_reason` is the same ADDITIVE, backward-compatible pattern as
    `valid_sentence()` above: default False preserves the exact original
    return contract (cleaned text or None); True returns
    (cleaned_text_or_None, reason_or_None) instead, for stats breakdowns.
    """
    if not isinstance(text, str):
        return (None, "not_a_string") if _return_reason else None

    text = unicodedata.normalize("NFKC", text)
    text = _URL_RE.sub("", text)
    text = _HTML_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) < 5:
        return (None, "too_short") if _return_reason else None

    # Repetition / spam filter
    words = text.split()
    if len(words) > 4:
        if len(set(words)) / len(words) < 0.3:
            return (None, "spam_repetition") if _return_reason else None

    return (text, None) if _return_reason else text


# ==============================================================================
# STEP 1: HINGLISH (L3Cube HingLID)
# Reproduces: Notebook Cell 7 (load) + Cell 40 (preprocess_hinglish -> write)
# ==============================================================================
def process_hinglish(out_path, l3cube_dir, max_docs=None, stats_dir=None):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        logger.info(f"Skipping Hinglish -- {out_path} already exists")
        return

    logger.info("Step 1: Processing Hinglish data...")
    t0 = time.perf_counter()

    if not os.path.isdir(l3cube_dir):
        logger.info("   Cloning L3Cube repository...")
        import subprocess

        subprocess.run(["git", "clone", L3CUBE_GIT_URL, l3cube_dir], check=True)

    sentences = []
    for split_file in ["train.txt", "validation.txt", "test.txt"]:
        path = os.path.join(l3cube_dir, "L3Cube-HingLID", split_file)
        if not os.path.exists(path):
            logger.warning(f"   Missing: {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                text = line.split("\t")[0]
                sentences.append(text)
                if max_docs is not None and len(sentences) >= max_docs:
                    break
        if max_docs is not None and len(sentences) >= max_docs:
            break

    logger.info(f"   Raw Hinglish sentences loaded: {len(sentences):,}")

    kept = 0
    acc = stu.Accumulator()
    acc.add("lines_read", len(sentences))
    with atomic_output(out_path) as fout:
        for text in sentences:
            acc.add("chars_in", len(text))
            cleaned, reason = preprocess_hinglish(text, _return_reason=True)
            if not cleaned:
                acc.add(f"rejected.{reason}")
                acc.add("rejected.total")
                continue
            fout.write(json.dumps({"text": cleaned, "lang": "hinglish", "source": "l3cube_hinglid"}, ensure_ascii=False) + "\n")
            kept += 1
            acc.add("chars_out", len(cleaned))
            acc.add("words_out", len(cleaned.split()))
            acc.merge_dict("script_out", stu.count_script_distribution(cleaned))
            acc.merge_dict("joiners_out", stu.count_joiners(cleaned))

    elapsed = time.perf_counter() - t0
    acc.add("lines_written", kept)
    logger.info(f"   Hinglish: {kept:,} sentences -> {out_path}")

    if stats_dir:
        stats = acc.to_dict()
        stats["wall_clock_sec"] = elapsed
        stats["lines_per_sec"] = stu.rate_per_sec(len(sentences), elapsed)
        stu.safe_write_json(os.path.join(stats_dir, "hinglish_stats.json"), stats)


# ==============================================================================
# STEP 1b: PHINGLISH (Latin-ratio filter on Hinglish)
# Reproduces: Notebook Cell 34, the only version that produced results (424K).
# (Cells 44 & 47 used indic_vocab / roman_indic_vocab but both yielded 0.)
# Keeps sentences where >=30% of characters are Latin (Roman-script Hinglish).
# ==============================================================================
_LATIN_RE = re.compile(r"[a-zA-Z]")


def process_phinglish(out_path, hinglish_path, stats_dir=None):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        logger.info(f"Skipping Phinglish -- {out_path} already exists")
        return

    if not os.path.exists(hinglish_path) or os.path.getsize(hinglish_path) == 0:
        logger.error(f"Cannot produce Phinglish -- {hinglish_path} missing (run the hinglish stage first)")
        return

    logger.info("Step 1b: Filtering Phinglish from Hinglish (Latin ratio >= 0.3)...")
    t0 = time.perf_counter()

    count = 0
    kept = 0
    acc = stu.Accumulator()

    with open(hinglish_path, encoding="utf-8") as fin, atomic_output(out_path) as fout:
        for line in fin:
            try:
                obj = json.loads(line)
                text = obj.get("text", "").strip()
                if not text:
                    acc.add("rejected.empty_text")
                    continue

                count += 1
                acc.add("chars_in", len(text))

                latin_chars = len(_LATIN_RE.findall(text))
                ratio = latin_chars / max(len(text), 1)

                if ratio < 0.3:
                    acc.add("rejected.latin_ratio_below_0.3")
                    continue

                fout.write(json.dumps({"text": text, "lang": "phinglish", "source": "l3cube_hinglish_filtered"}, ensure_ascii=False) + "\n")
                kept += 1
                acc.add("chars_out", len(text))
                acc.add("words_out", len(text.split()))

            except (json.JSONDecodeError, KeyError, ValueError):
                acc.add("rejected.parse_error")
                continue

    elapsed = time.perf_counter() - t0
    acc.add("lines_read", count)
    acc.add("lines_written", kept)
    acc.add("rejected.total", count - kept)
    logger.info(f"   Phinglish: {kept:,}/{count:,} sentences -> {out_path}")

    if stats_dir:
        stats = acc.to_dict()
        stats["wall_clock_sec"] = elapsed
        stats["lines_per_sec"] = stu.rate_per_sec(count, elapsed)
        stu.safe_write_json(os.path.join(stats_dir, "phinglish_stats.json"), stats)


# ==============================================================================
# INCIDENT, 21 Aug 2026 -- WHY THIS FILE NO LONGER STREAMS HINDI/PUNJABI BY
# DEFAULT. A real full run crashed at 2h39m24s, 141,801,327 docs into
# `hi-2.txt` (having already fully consumed `hi-1.txt`), with:
#
#   UnicodeDecodeError: 'utf-8' codec can't decode bytes in position 0-1:
#   unexpected end of data
#
# raised from inside `datasets`' text-builder streaming path
# (`_generate_tables` -> `f.read(chunksize)` -> strict utf-8 decode). Root
# cause: over a many-hour HTTP stream of an 83.32 GiB, multi-shard text
# file, a chunk boundary can land mid-multi-byte-character, or a range
# response can come back short. `read_with_retries` already retries
# HTTP-level failures, but a UnicodeDecodeError is not an HTTP failure --
# it propagates straight out and kills the iterator, and the iterator's
# internal state (exactly which byte offset it was decoding) is gone once
# that happens. No retry wrapper placed around the training loop can fix
# this, because there is nothing left to resume from at that layer.
#
# `atomic_output()`'s guarantee did exactly its job when this happened:
# the partial `hindi_clean.jsonl.part` was never renamed to
# `hindi_clean.jsonl`, so the crash left no silently-truncated corpus
# behind -- just an unmistakable `.part` file and a loud error. That is
# the intended failure mode, and this incident is the real-world
# validation that the design works as intended.
#
# THE fix: stop streaming Hindi/Punjabi entirely. Pre-download the raw
# shard files to local disk once (see `download_corpus.py`, which uses
# `huggingface_hub.snapshot_download`'s built-in, byte-level HTTP Range
# resume -- verified directly from the installed library's own source,
# not assumed: `file_download.py`'s `_download_to_tmp_and_move()` opens a
# `<blob>.incomplete` file in append-binary mode, reads
# `resume_size = f.tell()`, and requests `Range: bytes=<resume_size>-`,
# so simply re-running the download after an interruption continues
# exactly where it stopped). Once local, read each shard file directly
# with `errors="replace"` so a single malformed byte sequence anywhere in
# 83+ GiB degrades ONE line, not a multi-hour run. This is also strictly
# cheaper: the corpus is read many times over this sprint (this stage,
# the ablation grid re-derives its own slices, the small-LM phase), so
# paying the network cost once via a resumable download was always the
# better economics than re-streaming from the Hub on every pass -- see
# HANDBOOK.md's tradeoff table, which now reflects this as the
# DEFAULT rather than a hypothetical alternative.
#
# Streaming is KEPT as an explicit, clearly-discouraged fallback
# (`--allow-streaming`) for whoever genuinely cannot spare the ~83.32 GiB
# of local disk this sprint's node happens to have -- but it carries the
# exact failure mode above, unresolved, since it is inherent to streaming
# a dataset this large over a connection this long-lived, not a bug in
# this project's own code.
# ==============================================================================

# Relative paths as they appear inside the ai4bharat/IndicCorpV2 dataset
# repo, and as `huggingface_hub.snapshot_download(..., local_dir=...)`
# preserves them under --raw-dir (verified against the installed
# huggingface_hub 1.14.0's own docstring: "the file structure from the
# repo will be replicated" under local_dir). See download_corpus.py.
HINDI_SHARDS = ["data/hi-1.txt", "data/hi-2.txt", "data/hi-3.txt"]
PUNJABI_SHARDS = ["data/pa.txt"]


def _process_local_text_shards(out_path, raw_dir, shard_relpaths, lang_tag, max_docs=None, checkpoint_every=1_000_000):
    """Reads local, pre-downloaded raw text shard files line-by-line and
    writes the cleaned+validated JSONL this stage is responsible for.

    ROBUSTNESS (the actual fix for the incident above): each line is read
    as raw bytes and decoded with `errors="replace"`, so a malformed byte
    sequence anywhere in the file becomes a small number of U+FFFD
    replacement characters in ONE line instead of raising and killing the
    whole run. `replaced_lines` counts how many lines needed this, so the
    damage is visible and quantified in the log rather than silent.

    RESUMABLE AT LINE GRANULARITY, not just whole-file skip-if-exists: a
    small JSON checkpoint sidecar (`<out_path>.checkpoint.json`) records
    which shard and which line offset within it have already been
    consumed, flushed every `checkpoint_every` lines alongside a flush of
    the (still-partial) output file. On restart, if this checkpoint
    exists, processing resumes from exactly that point -- re-reading
    gigabytes of already-processed input is not necessary -- and the
    partial output already on disk is APPENDED to rather than restarted
    from scratch.

    THE atomic_output() GUARANTEE IS PRESERVED across this multi-run
    resumability: the FINAL filename (`out_path`) is only ever created by
    `os.replace()` once every shard has been fully consumed without
    error. Everything written along the way lives at `out_path + ".part"`,
    which no skip-if-exists check anywhere in this file ever treats as
    "done" -- the same property `atomic_output()` gives the simpler,
    non-resumable stages, achieved here across multiple invocations
    instead of within one.
    """
    part_path = out_path + ".part"
    checkpoint_path = out_path + ".checkpoint.json"

    start_shard_idx = 0
    start_line_offset = 0
    kept = 0
    skipped = 0
    replaced_lines = 0
    out_mode = "w"
    # `acc` accumulates the richer stats breakdown (rejection reasons,
    # script distribution, joiner counts, bytes) ADDITIVELY on top of the
    # original kept/skipped/replaced_lines counters above, which remain
    # the source of truth for control flow (resumability, the return
    # value) exactly as before. `acc`'s own counts are ALSO persisted in
    # the checkpoint (a new, backward-compatible key -- `.get()` with a
    # default handles resuming from a checkpoint written before this
    # instrumentation existed) so a resumed run's stats are correct
    # totals, not just the stats since the last resume.
    t0 = time.perf_counter()
    acc = stu.Accumulator()

    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        start_shard_idx = ckpt["shard_idx"]
        start_line_offset = ckpt["line_offset"]
        kept = ckpt["kept"]
        skipped = ckpt["skipped"]
        replaced_lines = ckpt["replaced_lines"]
        acc._counts = ckpt.get("acc", {})
        logger.info(f"   Resuming {lang_tag} from shard '{shard_relpaths[start_shard_idx]}', "
                    f"line {start_line_offset:,} (kept={kept:,}, skipped={skipped:,} so far).")
        out_mode = "a"

    try:
        with open(part_path, out_mode, encoding="utf-8") as f_out:
            for shard_idx in range(start_shard_idx, len(shard_relpaths)):
                shard_path = os.path.join(raw_dir, shard_relpaths[shard_idx])
                if not os.path.exists(shard_path):
                    logger.error(
                        f"Raw shard not found: {shard_path}. Run download_corpus.py first "
                        "(see HANDBOOK.md), or pass --allow-streaming to fall back to the "
                        "streaming path -- NOT RECOMMENDED, see this file's incident note above this function."
                    )
                    sys.exit(1)
                acc.add("shard_bytes." + shard_relpaths[shard_idx], stu.full_file_size(shard_path) or 0)

                line_offset = start_line_offset if shard_idx == start_shard_idx else 0
                reached_max_docs = False

                with open(shard_path, "rb") as f_in:
                    for i, raw_line in enumerate(f_in):
                        if i < line_offset:
                            continue
                        if max_docs is not None and kept >= max_docs:
                            reached_max_docs = True
                            break

                        acc.add("bytes_in", len(raw_line))
                        text = raw_line.decode("utf-8", errors="replace")
                        if "�" in text:
                            replaced_lines += 1
                            acc.add("malformed_bytes_replaced_lines")
                        acc.merge_dict("joiners_in", stu.count_joiners(text))
                        text = normalize_text_indic(text)

                        ok, reason = valid_sentence(text, _return_reason=True)
                        if not ok:
                            skipped += 1
                            acc.add(f"rejected.{reason}")
                            acc.add("rejected.total")
                        else:
                            f_out.write(json.dumps({"text": text, "lang": lang_tag}, ensure_ascii=False) + "\n")
                            kept += 1
                            acc.add("chars_out", len(text))
                            acc.add("words_out", len(text.split()))
                            acc.merge_dict("script_out", stu.count_script_distribution(text))
                            acc.merge_dict("joiners_out", stu.count_joiners(text))

                        if (i + 1) % checkpoint_every == 0:
                            f_out.flush()
                            with open(checkpoint_path, "w", encoding="utf-8") as cf:
                                json.dump(
                                    {"shard_idx": shard_idx, "line_offset": i + 1, "kept": kept,
                                     "skipped": skipped, "replaced_lines": replaced_lines, "acc": acc.to_dict()},
                                    cf,
                                )
                            logger.info(f"   {lang_tag} checkpoint: shard='{shard_relpaths[shard_idx]}' "
                                        f"line={i+1:,} kept={kept:,} skipped={skipped:,} replaced_lines={replaced_lines:,}")

                if reached_max_docs:
                    break
    except BaseException:
        logger.error(
            f"   Interrupted while processing {lang_tag} -- partial data left at {part_path}, resume "
            f"checkpoint at {checkpoint_path}. Re-run the EXACT SAME command to resume from where this "
            "stopped (not from scratch)."
        )
        raise

    os.replace(part_path, out_path)
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    if replaced_lines > 0:
        logger.warning(
            f"   {lang_tag}: {replaced_lines:,} line(s) contained a malformed byte sequence -- decoded "
            "with errors='replace' (U+FFFD substituted for the bad bytes) rather than losing the whole "
            "run. Quantified here so the damage is visible, not silent."
        )
    logger.info(f"   {lang_tag}: {kept:,} kept, {skipped:,} skipped -> {out_path}")

    elapsed = time.perf_counter() - t0
    acc.add("lines_read", kept + skipped)
    acc.add("lines_written", kept)
    acc.add("lines_skipped", skipped)
    stats = acc.to_dict()
    stats["wall_clock_sec"] = elapsed
    stats["lines_per_sec"] = stu.rate_per_sec(kept + skipped, elapsed)
    stats["_note"] = ("wall_clock_sec/lines_per_sec reflect only the portion of this run since the last "
                       "resume, if any -- other counters are cumulative across resumes via the checkpoint.")
    return kept, skipped, replaced_lines, stats


# ==============================================================================
# STEP 2: HINDI (IndicCorpV2 -- local pre-downloaded shards by default,
# streaming only as an explicit, discouraged fallback -- see incident note above)
# Reproduces: Notebook Cell 10 (load) + Cell 19 (normalize + validate + write)
# ==============================================================================
def process_hindi(out_path, max_docs=None, raw_dir=None, allow_streaming=False, stats_dir=None):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        logger.info(f"Skipping Hindi -- {out_path} already exists")
        return

    if raw_dir and all(os.path.exists(os.path.join(raw_dir, s)) for s in HINDI_SHARDS):
        logger.info(f"Step 2: Processing Hindi data (LOCAL pre-downloaded shards under {raw_dir})...")
        _kept, _skipped, _replaced, stats = _process_local_text_shards(out_path, raw_dir, HINDI_SHARDS, "hi", max_docs=max_docs)
        if stats_dir:
            stu.safe_write_json(os.path.join(stats_dir, "hindi_stats.json"), stats)
        return

    if not allow_streaming:
        logger.error(
            f"Local Hindi shards not found under --raw-dir ({raw_dir!r}). Run download_corpus.py first "
            "(see HANDBOOK.md), or pass --allow-streaming to fall back to the streaming path -- "
            "NOT RECOMMENDED: a real full run already crashed after 2h39m/141.8M docs with a "
            "UnicodeDecodeError inherent to streaming an 83+ GiB dataset over many hours (see this "
            "module's incident note above process_hindi() for the full writeup)."
        )
        sys.exit(1)

    logger.warning(
        "*** Falling back to STREAMING for Hindi. This is the fragile path that already crashed one "
        "real run after 2h39m with a UnicodeDecodeError -- prefer download_corpus.py + --raw-dir. ***"
    )
    _process_hindi_streaming(out_path, max_docs=max_docs, stats_dir=stats_dir)


def _process_hindi_streaming(out_path, max_docs=None, stats_dir=None):
    """The ORIGINAL streaming implementation, kept verbatim as the
    documented-fragile fallback path. See this module's incident note for
    exactly why this can crash on a multi-hour run and why that is not
    fixable with a retry wrapper around this loop.
    """
    logger.info("Step 2: Processing Hindi data (streaming -- expect many hours for the full corpus)...")
    t0 = time.perf_counter()

    hindi = load_dataset("ai4bharat/IndicCorpV2", "indiccorp_v2", split="hin_Deva", streaming=True)

    kept = 0
    skipped = 0
    acc = stu.Accumulator()

    with atomic_output(out_path) as f:
        for i, x in enumerate(tqdm(hindi, desc="Hindi", unit=" docs")):
            if max_docs is not None and i >= max_docs:
                break
            try:
                text = x["text"]
                if not isinstance(text, str):
                    acc.add("rejected.not_a_string")
                    continue
                text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
                acc.merge_dict("joiners_in", stu.count_joiners(text))
                text = normalize_text_indic(text)

                ok, reason = valid_sentence(text, _return_reason=True)
                if not ok:
                    skipped += 1
                    acc.add(f"rejected.{reason}")
                    continue

                f.write(json.dumps({"text": text, "lang": "hi"}, ensure_ascii=False) + "\n")
                kept += 1
                acc.add("chars_out", len(text))
                acc.add("words_out", len(text.split()))
                acc.merge_dict("script_out", stu.count_script_distribution(text))
                acc.merge_dict("joiners_out", stu.count_joiners(text))

                if kept % 1_000_000 == 0:
                    logger.info(f"   Hindi progress: {kept:,} kept, {skipped:,} skipped")

            except (json.JSONDecodeError, KeyError, ValueError, UnicodeError):
                skipped += 1
                acc.add("rejected.exception")
                continue

    elapsed = time.perf_counter() - t0
    acc.add("lines_read", kept + skipped)
    acc.add("lines_written", kept)
    acc.add("lines_skipped", skipped)
    logger.info(f"   Hindi: {kept:,} kept, {skipped:,} skipped -> {out_path}")

    if stats_dir:
        stats = acc.to_dict()
        stats["wall_clock_sec"] = elapsed
        stats["lines_per_sec"] = stu.rate_per_sec(kept + skipped, elapsed)
        stats["source"] = "streaming (fragile fallback path, see incident note)"
        stu.safe_write_json(os.path.join(stats_dir, "hindi_stats.json"), stats)


# ==============================================================================
# STEP 3: PUNJABI (IndicCorpV2 -- local pre-downloaded shard by default,
# streaming only as an explicit, discouraged fallback -- see incident note above)
# Reproduces: Notebook Cell 11 (load) + Cell 20 (normalize + validate + write)
# ==============================================================================
def process_punjabi(out_path, max_docs=None, raw_dir=None, allow_streaming=False, stats_dir=None):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        logger.info(f"Skipping Punjabi -- {out_path} already exists")
        return

    if raw_dir and all(os.path.exists(os.path.join(raw_dir, s)) for s in PUNJABI_SHARDS):
        logger.info(f"Step 3: Processing Punjabi data (LOCAL pre-downloaded shard under {raw_dir})...")
        _kept, _skipped, _replaced, stats = _process_local_text_shards(out_path, raw_dir, PUNJABI_SHARDS, "pa", max_docs=max_docs)
        if stats_dir:
            stu.safe_write_json(os.path.join(stats_dir, "punjabi_stats.json"), stats)
        return

    if not allow_streaming:
        logger.error(
            f"Local Punjabi shard not found under --raw-dir ({raw_dir!r}). Run download_corpus.py first "
            "(see HANDBOOK.md), or pass --allow-streaming to fall back to the streaming path -- "
            "NOT RECOMMENDED, see this module's incident note above process_hindi()."
        )
        sys.exit(1)

    logger.warning(
        "*** Falling back to STREAMING for Punjabi. This is the fragile path that already crashed a "
        "real Hindi run after 2h39m with a UnicodeDecodeError -- prefer download_corpus.py + --raw-dir. ***"
    )
    _process_punjabi_streaming(out_path, max_docs=max_docs, stats_dir=stats_dir)


def _process_punjabi_streaming(out_path, max_docs=None, stats_dir=None):
    """The ORIGINAL streaming implementation, kept verbatim as the
    documented-fragile fallback path -- see process_hindi()'s equivalent
    docstring and this module's incident note for why."""
    logger.info("Step 3: Processing Punjabi data (streaming -- expect many hours for the full corpus)...")
    t0 = time.perf_counter()

    punjabi = load_dataset("ai4bharat/IndicCorpV2", "indiccorp_v2", split="pan_Guru", streaming=True)

    kept = 0
    skipped = 0
    acc = stu.Accumulator()

    with atomic_output(out_path) as f:
        for i, x in enumerate(tqdm(punjabi, desc="Punjabi", unit=" docs")):
            if max_docs is not None and i >= max_docs:
                break
            try:
                text = x["text"]
                if not isinstance(text, str):
                    acc.add("rejected.not_a_string")
                    continue
                text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
                acc.merge_dict("joiners_in", stu.count_joiners(text))
                text = normalize_text_indic(text)

                ok, reason = valid_sentence(text, _return_reason=True)
                if not ok:
                    skipped += 1
                    acc.add(f"rejected.{reason}")
                    continue

                f.write(json.dumps({"text": text, "lang": "pa"}, ensure_ascii=False) + "\n")
                kept += 1
                acc.add("chars_out", len(text))
                acc.add("words_out", len(text.split()))
                acc.merge_dict("script_out", stu.count_script_distribution(text))
                acc.merge_dict("joiners_out", stu.count_joiners(text))

                if kept % 1_000_000 == 0:
                    logger.info(f"   Punjabi progress: {kept:,} kept, {skipped:,} skipped")

            except (json.JSONDecodeError, KeyError, ValueError, UnicodeError):
                skipped += 1
                acc.add("rejected.exception")
                continue

    elapsed = time.perf_counter() - t0
    acc.add("lines_read", kept + skipped)
    acc.add("lines_written", kept)
    acc.add("lines_skipped", skipped)
    logger.info(f"   Punjabi: {kept:,} kept, {skipped:,} skipped -> {out_path}")

    if stats_dir:
        stats = acc.to_dict()
        stats["wall_clock_sec"] = elapsed
        stats["lines_per_sec"] = stu.rate_per_sec(kept + skipped, elapsed)
        stats["source"] = "streaming (fragile fallback path, see incident note)"
        stu.safe_write_json(os.path.join(stats_dir, "punjabi_stats.json"), stats)


# ==============================================================================
# STEP 4: SLANG (from local CSV)
# Reproduces: Notebook Cells 25-29 (load CSV -> clean_text -> write JSONL)
#
# PROVENANCE (confirmed 21 Aug 2026 from the team's own output artifact
# `data/POC data/individual datas/sutradhar_part5_6_slang.jsonl`, whose
# records carry `"source": "kaggle_newton62_slang"`, e.g.
# {"text": "Vadhia", "tag": "slang_hindi", "source": "kaggle_newton62_slang"}):
# this file originates from a Kaggle dataset by user newton62. The specific
# URL slug on record 404s as of this writing -- search Kaggle for
# "newton62 slang" rather than trusting any hardcoded URL. See HANDBOOK.md
# Phase 2.5d for the full note, including why this source is OPTIONAL (81
# records / ~6 KB in the historical artifact -- negligible next to the
# ~83 GiB IndicCorpV2 sources; the pipeline runs fine without it).
# ==============================================================================
def process_slang(out_path, slang_csv, stats_dir=None):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        logger.info(f"Skipping Slang -- {out_path} already exists")
        return

    if not os.path.exists(slang_csv):
        logger.warning(
            f"*** {slang_csv} NOT FOUND -- skipping the slang stage entirely. *** "
            "This is a KNOWN, OPTIONAL gap, not a crash: the slang source is a tiny Kaggle CSV "
            "(newton62, ~81 records / ~6 KB in the historical artifact -- see HANDBOOK.md) "
            "that cannot move any headline fertility/compression number either way. The corpus will "
            "simply be built without a 'slang' language tag if this file never shows up -- that is a "
            "safe, deliberate default, not a silent data-quality problem, but it is being logged loudly "
            "here so it is a conscious choice rather than an unnoticed one."
        )
        if stats_dir:
            stu.safe_write_json(os.path.join(stats_dir, "slang_stats.json"),
                                 {"skipped_entirely": True, "reason": "slang_csv not found"})
        return

    logger.info("Step 4: Processing slang data...")
    t0 = time.perf_counter()

    lang_cols = {
        "en": "English Slang",
        "hi": "Hindi Translation",
        "pa": "Punjabi Translation",
        "hr": "Haryanvi Translation",
    }

    df = pd.read_csv(slang_csv)
    kept = 0
    acc = stu.Accumulator()

    with atomic_output(out_path) as f:
        for _, row in df.iterrows():
            for lang, col in lang_cols.items():
                if col not in df.columns:
                    continue
                text = row.get(col, "")
                if pd.isna(text) or not isinstance(text, str) or not text.strip():
                    acc.add("rejected.empty_or_nan")
                    continue

                acc.add("chars_in", len(text))
                cleaned = clean_text(text)
                if cleaned:
                    f.write(json.dumps({"text": cleaned, "lang": lang}, ensure_ascii=False) + "\n")
                    kept += 1
                    acc.add(f"kept_by_lang.{lang}")
                    acc.add("chars_out", len(cleaned))
                    acc.add("words_out", len(cleaned.split()))
                    acc.merge_dict("script_out", stu.count_script_distribution(cleaned))
                else:
                    acc.add("rejected.empty_after_cleaning")

    elapsed = time.perf_counter() - t0
    acc.add("entries_written", kept)
    logger.info(f"   Slang: {kept:,} entries -> {out_path}")

    if stats_dir:
        stats = acc.to_dict()
        stats["wall_clock_sec"] = elapsed
        stu.safe_write_json(os.path.join(stats_dir, "slang_stats.json"), stats)


# ==============================================================================
# STEP 5: POLYSEMY (IndicGLUE WNLI Hindi)
# Reproduces: Notebook Cell 33
# ==============================================================================
def process_polysemy(out_path, max_docs=None, stats_dir=None):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        logger.info(f"Skipping Polysemy -- {out_path} already exists")
        return

    logger.info("Step 5: Creating polysemy dataset from IndicGLUE WNLI...")
    t0 = time.perf_counter()

    dataset = load_dataset("ai4bharat/indic_glue", "wnli.hi", split="validation")

    cols = dataset.column_names
    key_pairs = [
        ("sentence1", "sentence2"),
        ("premise", "hypothesis"),
        ("sentence_A", "sentence_B"),
        ("text_a", "text_b"),
    ]
    key1, key2 = None, None
    for a, b in key_pairs:
        if a in cols and b in cols:
            key1, key2 = a, b
            break

    if key1 is None:
        logger.error(f"Could not find sentence columns in WNLI dataset. Columns: {cols}")
        return

    logger.info(f"   Using columns: {key1}, {key2}")

    kept = 0
    acc = stu.Accumulator()
    with atomic_output(out_path) as f:
        for i, item in enumerate(dataset):
            if max_docs is not None and i >= max_docs:
                break
            text = f"{item[key1]} {item[key2]}"
            f.write(json.dumps(
                {"text": text, "lang": "hi", "task": "polysemy_ambiguity_resolution", "source": "ai4bharat_indicglue_wnli"},
                ensure_ascii=False,
            ) + "\n")
            kept += 1
            acc.add("chars_out", len(text))
            acc.add("words_out", len(text.split()))
            acc.merge_dict("script_out", stu.count_script_distribution(text))
            acc.merge_dict("joiners_out", stu.count_joiners(text))

    elapsed = time.perf_counter() - t0
    acc.add("samples_written", kept)
    logger.info(f"   Polysemy: {kept:,} samples -> {out_path}")

    if stats_dir:
        stats = acc.to_dict()
        stats["wall_clock_sec"] = elapsed
        stats["columns_used"] = [key1, key2]
        stu.safe_write_json(os.path.join(stats_dir, "polysemy_stats.json"), stats)


# ==============================================================================
# STEP 6: COMBINE ALL + DEDUPLICATE
# Reproduces: Notebook Cells 30-31
# Hash-based dedup (16 bytes/entry) instead of in-memory string set, scales
# to 100GB+ without holding every raw string in RAM.
# ==============================================================================
def combine_all(workdir, out_path, files_to_combine, stats_dir=None):
    logger.info("Step 6: Combining all data with deduplication...")
    t0 = time.perf_counter()

    seen_hashes = set()
    total = 0
    kept = 0
    acc = stu.Accumulator()
    per_source = {}  # filename -> {"lines_seen": int, "unique_kept": int, "chars_kept": int}

    # combine_all() has no skip-if-exists check of its own (re-combining is
    # cheap and the CLI always re-runs it when requested), but atomic_output
    # is still used here so a downstream reader (Phase 5, or a human eyeing
    # timestamps) can never observe a partially-written combined_for_tokenizer.jsonl.
    with atomic_output(out_path) as out:
        for filename, lang_tag in files_to_combine.items():
            filepath = os.path.join(workdir, filename)
            if not os.path.exists(filepath):
                logger.warning(f"   Missing: {filepath} -- skipping")
                per_source[filename] = {"missing": True}
                continue

            file_kept = 0
            file_seen = 0
            file_chars = 0
            with open(filepath, encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        text = obj.get("text", "").strip()
                        if not text:
                            continue
                        total += 1
                        file_seen += 1

                        h = hashlib.md5(text.lower().encode("utf-8")).digest()
                        if h in seen_hashes:
                            acc.add("exact_duplicates_removed")
                            continue
                        seen_hashes.add(h)

                        out.write(json.dumps({"text": f"<{lang_tag}> {text}"}, ensure_ascii=False) + "\n")
                        kept += 1
                        file_kept += 1
                        file_chars += len(text)
                        acc.merge_dict("script_out", stu.count_script_distribution(text))
                        acc.merge_dict("joiners_out", stu.count_joiners(text))

                    except (json.JSONDecodeError, KeyError, ValueError):
                        acc.add("rejected.parse_error")
                        continue

            # PER-SOURCE CONTRIBUTION TO THE FINAL CORPUS -- directly answers
            # "which source supplied how many surviving lines" / "were the
            # extra Hindi shards redundant" (a source whose file_seen is high
            # but file_kept is low relative to it is heavily self- or cross-
            # duplicated with an earlier source in `files_to_combine`'s
            # iteration order).
            per_source[filename] = {
                "lang_tag": lang_tag, "lines_seen": file_seen, "unique_kept": file_kept, "chars_kept": file_chars,
                "dedup_rate": (1 - file_kept / file_seen) if file_seen else None,
            }
            logger.info(f"   {filepath}: {file_kept:,} unique lines added")

    elapsed = time.perf_counter() - t0
    logger.info(f"   Combined: {kept:,}/{total:,} unique lines -> {out_path}")
    logger.info(f"   Dedup removed: {total - kept:,} duplicates")
    del seen_hashes

    if stats_dir:
        stats = acc.to_dict()
        stats["lines_seen_total"] = total
        stats["lines_kept_total"] = kept
        stats["duplicates_removed_total"] = total - kept
        stats["overall_dedup_rate"] = (1 - kept / total) if total else None
        stats["per_source_contribution"] = per_source
        stats["wall_clock_sec"] = elapsed
        stats["lines_per_sec"] = stu.rate_per_sec(total, elapsed)
        stu.safe_write_json(os.path.join(stats_dir, "combine_stats.json"), stats)


# ==============================================================================
# STEP 7: TRAIN / HELD-OUT SPLIT (carved out BEFORE the tokenizer ever trains)
# ==============================================================================
# WHY THIS STAGE EXISTS: the original pipeline trained the tokenizer on the
# ENTIRE combined_for_tokenizer.jsonl, and only split into train/test
# DOWNSTREAM, inside FinalTraining_v5.py:210 --
#   raw_dataset.train_test_split(test_size=0.05, seed=42)
# -- i.e. AFTER the tokenizer had already seen every line during vocabulary
# construction. For a tokenizer paper this is the central methodological
# objection a WSDM reviewer will raise: any "held-out" fertility/BPC number
# measured on text the tokenizer's own vocabulary was fit on is not a fair
# held-out measurement at all.
#
# THE fix: this stage splits combined_for_tokenizer.jsonl into
# combined_train.jsonl (what the tokenizer in Phase 5 actually trains on)
# and combined_heldout.jsonl (what Phase 7's ablation grid and Phase 8's
# headline fertility comparison evaluate on) -- BEFORE hf_tokenizer.py ever
# runs. combined_for_tokenizer.jsonl itself is left untouched so nothing
# already verified about the full-corpus path breaks; this stage only ADDS
# the two split files alongside it.
#
# METHOD: uses `datasets.Dataset.train_test_split(test_size=..., seed=...)`
# -- the EXACT same library call FinalTraining_v5.py already used, not a
# reimplementation of a similar shuffle -- with the historical defaults
# test_size=0.05, seed=42 reused deliberately so the fraction/seed choice is
# directly comparable to that protocol.
# HONEST CAVEAT (do not oversell this): reusing the same test_size/seed does
# not guarantee the exact same rows are selected as the historical split did
# -- that split ran on a different Dataset object, loaded independently by
# FinalTraining_v5.py from its own DATA_PATH, after whatever processing
# happened between this file's combined_for_tokenizer.jsonl and that
# script's input. What IS guaranteed, from this corpus build onward: the
# tokenizer never sees combined_heldout.jsonl's contents during training,
# so Phase 7/8 evaluation against it is a genuine held-out measurement for
# the first time in this project's history.
# ==============================================================================
def split_train_heldout(combined_path, train_path, heldout_path, heldout_frac=DEFAULT_HELDOUT_FRAC, heldout_seed=DEFAULT_HELDOUT_SEED, stats_dir=None):
    if os.path.exists(train_path) and os.path.exists(heldout_path):
        logger.info(f"Skipping train/held-out split -- {train_path} and {heldout_path} already exist "
                    "(delete both together to force a re-split; never delete just one).")
        return

    if not os.path.exists(combined_path) or os.path.getsize(combined_path) == 0:
        logger.error(f"Cannot split -- {combined_path} missing or empty (run the 'combine' stage first)")
        return

    logger.info(f"Step 7: Splitting into train/held-out (test_size={heldout_frac}, seed={heldout_seed}, "
                "via datasets.Dataset.train_test_split -- same call FinalTraining_v5.py uses downstream)...")
    t0 = time.perf_counter()

    ds = load_dataset("json", data_files=combined_path, split="train")
    split = ds.train_test_split(test_size=heldout_frac, seed=heldout_seed)

    train_tmp = train_path + ".part"
    heldout_tmp = heldout_path + ".part"
    split["train"].to_json(train_tmp, force_ascii=False)
    split["test"].to_json(heldout_tmp, force_ascii=False)
    os.replace(train_tmp, train_path)
    os.replace(heldout_tmp, heldout_path)

    elapsed = time.perf_counter() - t0
    logger.info(f"   Train slice:    {len(split['train']):,} lines -> {train_path} "
                "(this is what hf_tokenizer.py / Phase 5 must train on)")
    logger.info(f"   Held-out slice: {len(split['test']):,} lines -> {heldout_path} "
                "(NEVER used for tokenizer training -- this is what Phase 7/8 evaluation must read)")

    if stats_dir:
        def _char_count(dataset):
            # One pass over the already in-memory/mmap'd Arrow dataset --
            # not a second read of the written .jsonl file -- so this stays
            # within the "no second pass over the corpus" constraint.
            return stu.safe_call(lambda: sum(len(t) for t in dataset["text"]), default=None, label="split char-count")

        stats = {
            "heldout_frac": heldout_frac,
            "heldout_seed": heldout_seed,
            "train_lines": len(split["train"]),
            "heldout_lines": len(split["test"]),
            "train_chars": _char_count(split["train"]),
            "heldout_chars": _char_count(split["test"]),
            "wall_clock_sec": elapsed,
        }
        stu.safe_write_json(os.path.join(stats_dir, "split_stats.json"), stats)


# ==============================================================================
# STEP 8: CORPUS STATISTICS
# Reproduces: Notebook Cell 32 (analyze_corpus)
# ==============================================================================
def analyze_corpus(combined_path, stats_dir=None):
    logger.info(f"Step 8: Analyzing {combined_path}...")
    t0 = time.perf_counter()

    total_chars = 0
    total_words = 0
    total_lines = 0
    unique_chars = set()
    acc = stu.Accumulator()

    with open(combined_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                text = json.loads(line)["text"]
                total_chars += len(text)
                total_words += len(text.split())
                total_lines += 1
                unique_chars.update(text)
                # Same existing pass -- adding script distribution and
                # ZWJ/ZWNJ totals here costs nothing beyond this loop,
                # which was already reading every line of the full corpus.
                acc.merge_dict("script", stu.count_script_distribution(text))
                acc.merge_dict("joiners", stu.count_joiners(text))
            except (json.JSONDecodeError, KeyError):
                continue

    elapsed = time.perf_counter() - t0
    corpus_mb = total_chars / (1024 * 1024)

    logger.info(f"   Lines:          {total_lines:,}")
    logger.info(f"   Total words:    {total_words:,}")
    logger.info(f"   Total chars:    {total_chars:,}")
    logger.info(f"   Size:           {corpus_mb:.2f} MB")
    logger.info(f"   Unique chars:   {len(unique_chars)}")
    logger.info(f"   Avg words/line: {total_words / max(total_lines, 1):.1f}")
    logger.info(f"   ZWJ occurrences:  {acc.get('joiners.zwj'):,}  |  ZWNJ occurrences: {acc.get('joiners.zwnj'):,}")

    result = {
        "lines": total_lines,
        "words": total_words,
        "chars": total_chars,
        "size_mb": corpus_mb,
        "unique_chars": len(unique_chars),
    }

    if stats_dir:
        stats = dict(result)
        stats.update(acc.to_dict())
        stats["wall_clock_sec"] = elapsed
        stats["lines_per_sec"] = stu.rate_per_sec(total_lines, elapsed)
        stu.safe_write_json(os.path.join(stats_dir, "analyze_stats.json"), stats)

    return result


# ==============================================================================
# CLI
# ==============================================================================
def _build_arg_parser():
    p = argparse.ArgumentParser(description="Sutradhar corpus builder (v3, WSDM sprint) -- CLI-parameterised, stage-selectable.")
    p.add_argument("--workdir", default=".", help="Directory for all intermediate and output files (default: cwd)")
    p.add_argument("--output", default=None, help=f"Path to the final combined jsonl (default: <workdir>/{COMBINED_OUT})")
    p.add_argument("--l3cube-dir", default=None, help=f"Path to the cloned L3Cube repo (default: <workdir>/{DEFAULT_L3CUBE_REPO_DIR})")
    p.add_argument("--slang-csv", default=None, help=f"Path to the slang CSV (default: <workdir>/{DEFAULT_SLANG_CSV})")
    p.add_argument(
        "--stages",
        default="all",
        help="Comma-separated subset of: " + ",".join(ALL_STAGES) + ". Default 'all'. "
        "For the mandatory smoke test (HANDBOOK.md), prefer stages that need no network/gated "
        "dataset access, e.g. --stages hinglish,phinglish,slang,combine,analyze (needs slang_dataset.csv locally).",
    )
    p.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Cap the number of raw documents read per streaming/loaded source (hindi, punjabi, hinglish, polysemy). "
        "Use for the smoke test; omit for the real full-corpus run.",
    )
    p.add_argument("--log-file", default=None, help="Defaults to <workdir>/preprocessing.log")
    p.add_argument(
        "--min-free-gb",
        type=float,
        default=50.0,
        help="Disk preflight: refuse to start unless this many GB are free on --workdir's filesystem "
        "(default 50 -- see HANDBOOK.md for how this number was derived; it is a conservative "
        "floor for the streaming stages' intermediate JSONL output PLUS the split stage's Arrow cache, "
        "NOT the raw upstream corpus (~83.3 GiB / ~89.5 GB for IndicCorpV2 Hindi+Punjabi alone -- same "
        "byte count, GiB vs GB), which streaming=True never writes to disk -- verified by execution. "
        "HANDBOOK.md recommends passing --min-free-gb 120 explicitly for the real full run, since the "
        "split stage roughly doubles the disk cost of the combine stage alone. "
        "Pass --min-free-gb 0 to disable this check entirely (e.g. for the tiny smoke test).",
    )
    p.add_argument(
        "--heldout-frac",
        type=float,
        default=DEFAULT_HELDOUT_FRAC,
        help=f"Fraction of combined_for_tokenizer.jsonl carved out as a genuine, tokenizer-training-untouched "
        f"held-out slice (default {DEFAULT_HELDOUT_FRAC}, matching FinalTraining_v5.py:210's historical "
        "train_test_split(test_size=0.05, seed=42) -- see split_train_heldout()'s docstring for the honest "
        "caveat on what 'matching' does and does not guarantee).",
    )
    p.add_argument(
        "--heldout-seed",
        type=int,
        default=DEFAULT_HELDOUT_SEED,
        help=f"Seed for the train/held-out split (default {DEFAULT_HELDOUT_SEED}, matching FinalTraining_v5.py:210).",
    )
    p.add_argument(
        "--no-split",
        action="store_true",
        help="Skip the train/held-out split stage entirely (keeps only combined_for_tokenizer.jsonl, the "
        "pre-split full-corpus behaviour). Do NOT use this for the real production run -- Phase 5's "
        "tokenizer must train on combined_train.jsonl, not the unsplit full corpus, or Phase 7/8's "
        "evaluation stops being a genuine held-out measurement again.",
    )
    p.add_argument(
        "--raw-dir",
        default=None,
        help="Directory holding pre-downloaded IndicCorpV2 shards (from download_corpus.py), expected to "
        "contain 'data/hi-1.txt', 'data/hi-2.txt', 'data/hi-3.txt', 'data/pa.txt'. Default: <workdir>/raw. "
        "If the relevant shards are found here, Hindi/Punjabi are processed from LOCAL files (the fix for "
        "a real UnicodeDecodeError crash that killed a streamed run at 2h39m -- see process_hindi()'s "
        "module-level incident note). If not found and --allow-streaming is not passed, the run stops "
        "with instructions to run download_corpus.py first, rather than silently falling back to the "
        "fragile streaming path.",
    )
    p.add_argument(
        "--allow-streaming",
        action="store_true",
        help="Permit falling back to load_dataset(..., streaming=True) for Hindi/Punjabi when local "
        "shards are not found under --raw-dir. NOT RECOMMENDED for the real full run -- this is the "
        "exact path that already crashed a real run after 2h39m/141.8M docs with a UnicodeDecodeError "
        "inherent to streaming an 83+ GiB dataset over many hours (see process_hindi()'s incident note). "
        "Off by default so that gap is a deliberate, visible choice, not an accidental one.",
    )
    return p


def _check_disk_space(workdir, min_free_gb):
    if min_free_gb <= 0:
        logger.info("Disk preflight skipped (--min-free-gb <= 0).")
        return
    os.makedirs(workdir, exist_ok=True)
    usage = shutil.disk_usage(workdir)
    free_gb = usage.free / 1e9
    logger.info(f"Disk preflight: {free_gb:.1f} GB free on the filesystem holding {os.path.abspath(workdir)} "
                f"(required: >= {min_free_gb:.1f} GB).")
    if free_gb < min_free_gb:
        logger.error(
            f"STOPPING: only {free_gb:.1f} GB free, need >= {min_free_gb:.1f} GB. "
            "See HANDBOOK.md data-acquisition phase for where the space goes and how to free some up "
            "(e.g. point --workdir at a bigger mount, or lower --min-free-gb only if you have deliberately "
            "reduced --max-docs / a subset of --stages and are certain the smaller run fits)."
        )
        sys.exit(1)


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)

    os.makedirs(args.workdir, exist_ok=True)
    log_file = args.log_file or os.path.join(args.workdir, "preprocessing.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )

    _check_disk_space(args.workdir, args.min_free_gb)

    stages = [s.strip() for s in args.stages.split(",")] if args.stages != "all" else ALL_STAGES
    unknown = set(stages) - set(ALL_STAGES)
    if unknown:
        logger.error(f"Unknown stage(s): {unknown}. Valid stages: {ALL_STAGES}")
        sys.exit(1)

    l3cube_dir = args.l3cube_dir or os.path.join(args.workdir, DEFAULT_L3CUBE_REPO_DIR)
    slang_csv = args.slang_csv or os.path.join(args.workdir, DEFAULT_SLANG_CSV)
    combined_path = args.output or os.path.join(args.workdir, COMBINED_OUT)
    train_path = os.path.join(args.workdir, COMBINED_TRAIN_OUT)
    heldout_path = os.path.join(args.workdir, COMBINED_HELDOUT_OUT)

    hinglish_path = os.path.join(args.workdir, HINGLISH_OUT)
    phinglish_path = os.path.join(args.workdir, PHINGLISH_OUT)
    hindi_path = os.path.join(args.workdir, HINDI_OUT)
    punjabi_path = os.path.join(args.workdir, PUNJABI_OUT)
    slang_path = os.path.join(args.workdir, SLANG_OUT)
    polysemy_path = os.path.join(args.workdir, POLYSEMY_OUT)
    raw_dir = args.raw_dir or os.path.join(args.workdir, "raw")
    stats_dir = os.path.join(args.workdir, "logs")
    os.makedirs(stats_dir, exist_ok=True)

    # RUN MANIFEST -- provenance for reproducibility, so a run's exact
    # configuration, environment and inputs stay reconstructable after the
    # fact, not just its outputs. Written in a try/finally below
    # so it captures whatever happened even if the run is interrupted.
    manifest = stu.start_run_manifest("preprocessing.py", args)

    logger.info("=" * 70)
    logger.info("SUTRADHAR AI -- Data Preprocessing Pipeline v3 (WSDM sprint)")
    logger.info(f"  workdir    = {args.workdir}")
    logger.info(f"  stages     = {stages}")
    logger.info(f"  max_docs   = {args.max_docs if args.max_docs is not None else 'ALL (full run)'}")
    logger.info(f"  raw_dir    = {raw_dir} (pre-downloaded Hindi/Punjabi shards expected here -- see download_corpus.py)")
    logger.info(f"  allow_streaming = {args.allow_streaming} "
                + ("<-- fragile fallback path enabled; see process_hindi()'s incident note" if args.allow_streaming else ""))
    logger.info(f"  stats_dir  = {stats_dir} (per-stage JSON stats + run_manifest.json land here)")
    logger.info("  Each step skips if its output file already exists. Delete a file to re-run that step.")
    logger.info("=" * 70)

    try:
        if "hinglish" in stages:
            process_hinglish(hinglish_path, l3cube_dir, max_docs=args.max_docs, stats_dir=stats_dir)
        if "phinglish" in stages:
            process_phinglish(phinglish_path, hinglish_path, stats_dir=stats_dir)
        if "hindi" in stages:
            process_hindi(hindi_path, max_docs=args.max_docs, raw_dir=raw_dir, allow_streaming=args.allow_streaming, stats_dir=stats_dir)
        if "punjabi" in stages:
            process_punjabi(punjabi_path, max_docs=args.max_docs, raw_dir=raw_dir, allow_streaming=args.allow_streaming, stats_dir=stats_dir)
        if "slang" in stages:
            process_slang(slang_path, slang_csv, stats_dir=stats_dir)
        if "polysemy" in stages:
            process_polysemy(polysemy_path, max_docs=args.max_docs, stats_dir=stats_dir)
        if "combine" in stages:
            combine_all(args.workdir, combined_path, FILES_TO_COMBINE, stats_dir=stats_dir)
        if "split" in stages:
            if args.no_split:
                logger.info("Skipping train/held-out split (--no-split passed) -- only combined_for_tokenizer.jsonl "
                             "will exist. Do not use this for the real production run (see --no-split's help).")
            elif os.path.exists(combined_path):
                split_train_heldout(combined_path, train_path, heldout_path, args.heldout_frac, args.heldout_seed, stats_dir=stats_dir)
            else:
                logger.warning(f"Skipping split -- {combined_path} does not exist (did the 'combine' stage run?)")
        if "analyze" in stages:
            if os.path.exists(combined_path):
                analyze_corpus(combined_path, stats_dir=stats_dir)
            else:
                logger.warning(f"Skipping analyze -- {combined_path} does not exist (did the 'combine' stage run?)")

        logger.info("=" * 70)
        logger.info("PREPROCESSING COMPLETE")
        logger.info(f"   Full corpus:     {combined_path}")
        if not args.no_split and "split" in stages:
            logger.info(f"   Train slice:     {train_path}  <- Phase 5 (hf_tokenizer.py) must train on THIS")
            logger.info(f"   Held-out slice:  {heldout_path}  <- Phase 7/8 evaluation must read THIS, never the train slice")
            logger.info("   Next step: python hf_tokenizer.py --input " + train_path + " --output-dir <dir> --tag <tag>")
        else:
            logger.info("   Next step: python hf_tokenizer.py --input <this output> --output-dir <dir> --tag <tag>")
        logger.info("=" * 70)
    finally:
        # always write the run manifest, success or failure/interruption --
        # a manifest showing exactly how far a run got before dying is
        # itself valuable provenance, not just a manifest for a clean run.
        def _hash_if_exists(path):
            return stu.sampled_file_hash(path) if path and os.path.exists(path) else None

        manifest = stu.finish_run_manifest(manifest, extra={
            "output_hashes": {
                name: _hash_if_exists(p) for name, p in {
                    "combined_for_tokenizer": combined_path, "combined_train": train_path,
                    "combined_heldout": heldout_path, "hinglish": hinglish_path, "phinglish": phinglish_path,
                    "hindi_clean": hindi_path, "punjabi_clean": punjabi_path, "slang": slang_path,
                    "polysemy": polysemy_path,
                }.items() if os.path.exists(p)
            },
            "raw_shard_hashes": {
                relpath: _hash_if_exists(os.path.join(raw_dir, relpath))
                for relpath in (HINDI_SHARDS + PUNJABI_SHARDS)
                if os.path.exists(os.path.join(raw_dir, relpath))
            },
        })
        stu.safe_write_json(os.path.join(stats_dir, "run_manifest.json"), manifest)


if __name__ == "__main__":
    main()
