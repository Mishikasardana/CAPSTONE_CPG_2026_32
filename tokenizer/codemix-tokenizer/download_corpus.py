#!/usr/bin/env python3
# ==============================================================================
# SUTRADHAR AI -- Pre-download IndicCorpV2 Hindi+Punjabi shards (WSDM sprint)
# ==============================================================================
# WHY THIS SCRIPT EXISTS (incident, 21 Aug 2026): a real full preprocessing
# run streamed Hindi via `load_dataset(..., streaming=True)` and crashed at
# 2h39m24s, 141,801,327 docs into `hi-2.txt` (having already fully consumed
# `hi-1.txt`), with:
#
#   UnicodeDecodeError: 'utf-8' codec can't decode bytes in position 0-1:
#   unexpected end of data
#
# raised from inside `datasets`' text-builder streaming path
# (`_generate_tables` -> `f.read(chunksize)` -> strict utf-8 decode).
# Root cause: over a many-hour HTTP stream of an 83.32 GiB, multi-shard
# text file, a chunk boundary can land mid-multi-byte-character, or a
# range response can come back short. `read_with_retries` already retries
# HTTP-level failures, but a UnicodeDecodeError is not an HTTP failure --
# it propagates straight out and kills the iterator, and there is nothing
# left to resume from at that layer once it does (the iterator's internal
# byte-offset state is gone). No retry wrapper around the consuming loop
# can fix this. See `preprocessing.py`'s module-level incident note above
# `process_hindi()` for the full writeup and `HANDBOOK.md` Phase 2.5a/4 for
# the operational instructions this script backs.
#
# `preprocessing.py`'s `atomic_output()` did exactly its job when this
# crash happened: the partial `hindi_clean.jsonl.part` was never renamed
# to the final name, so no silently-truncated corpus resulted -- just an
# unmistakable `.part` file and a loud error. That is a real, live
# validation that the atomic-write design works, not just a theoretical
# guarantee.
#
# THE fix: stop streaming Hindi/Punjabi. Download the raw shard files to
# local disk ONCE, with real resume support, then have `preprocessing.py`
# read them locally (see `process_hindi()`/`process_punjabi()` and their
# `--raw-dir`/`--allow-streaming` flags). This is also strictly cheaper:
# the corpus needs to be read many times over this sprint (this stage,
# the ablation grid, the small-LM phase), so paying the network cost once
# via a resumable download was always better economics than re-streaming
# from the Hub on every pass.
#
# RESUME, VERIFIED FROM THE INSTALLED LIBRARY'S OWN SOURCE (huggingface_hub
# 1.14.0 -- not assumed, not read from documentation alone): this script
# uses `huggingface_hub.snapshot_download(..., local_dir=...)`.
# `snapshot_download`'s signature was checked directly via
# `inspect.signature()` against the installed version before writing this
# script, and the actual resume mechanism was confirmed by reading
# `huggingface_hub/file_download.py`'s own source: `_download_to_tmp_and_
# move()` opens a `<blob>.incomplete` file in append-binary mode
# (`f = incomplete_path.open("ab")`), reads `resume_size = f.tell()`
# (bytes already on disk from a prior attempt), and sends an HTTP
# `Range: bytes=<resume_size>-` header to continue exactly where that
# attempt stopped. This means simply RE-RUNNING THIS SCRIPT with the same
# arguments after an interruption resumes automatically -- no custom
# resume/checkpoint logic is implemented in this file, because the
# underlying library already does it correctly, and reimplementing it
# would only risk doing it worse.
#
# A TOKEN IS NOW CONFIGURED on the node (the crashed run's log shows
# authenticated requests), so Hub rate limits are not the binding
# constraint here -- `huggingface_hub` picks up `huggingface-cli login`'s
# stored token (or `HF_TOKEN`) automatically; no extra auth flag is
# needed in this script.
#
# Usage:
#   python download_corpus.py --local-dir data/raw
#   # if interrupted (network blip, node reboot, Ctrl-C): just re-run the
#   # EXACT same command -- huggingface_hub resumes each partially
#   # downloaded file automatically, per the verified mechanism above.
# ==============================================================================

import argparse
import logging
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_utils as stu  # noqa: E402  (shared, additive-only instrumentation helpers)

logger = logging.getLogger("download_corpus")


class _LogCapture(logging.Handler):
    """Captures every log record emitted anywhere (any logger, any level)
    while attached -- used to best-effort scrape huggingface_hub/hf_xet's
    own progress/summary log lines during a download. The terminal shows a
    real 'X GB transferred / Y GB reconstructed'-style Xet dedup statistic
    for which this project has not found a documented
    Python API for (see download()'s docstring for the full caveat).
    This is deliberately best-effort: it may capture nothing useful if
    hf_xet reports its stats through a channel other than the logging
    module (e.g. a raw stdout progress bar, or purely inside its own
    compiled Rust extension with no Python-visible hook at all).
    """
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        try:
            self.records.append(self.format(record))
        except Exception:  # noqa: BLE001 -- a capture bug must never break the download
            pass

DEFAULT_REPO_ID = "ai4bharat/IndicCorpV2"
DEFAULT_REPO_TYPE = "dataset"

# Verified byte sizes (HF Hub file-tree API, live query, 21 Aug 2026 --
# see HANDBOOK.md for the exact reproduction command). Used only
# to VERIFY a completed download, never to decide when to stop retrying --
# huggingface_hub's own ETag/Content-Length checking is the source of
# truth for "is this file actually complete."
KNOWN_SIZES_BYTES = {
    "data/hi-1.txt": 26_661_096_882,
    "data/hi-2.txt": 26_661_096_882,
    "data/hi-3.txt": 26_661_096_882,
    "data/pa.txt": 9_480_517_356,
}
TOTAL_KNOWN_BYTES = sum(KNOWN_SIZES_BYTES.values())  # 89,463,808,002 bytes = 83.32 GiB = 89.46 GB

DEFAULT_FILES = list(KNOWN_SIZES_BYTES.keys())


def _check_disk_space(local_dir, min_free_gb):
    if min_free_gb <= 0:
        logger.info("Disk preflight skipped (--min-free-gb <= 0).")
        return
    os.makedirs(local_dir, exist_ok=True)
    usage = shutil.disk_usage(local_dir)
    free_gb = usage.free / 1e9
    logger.info(f"Disk preflight: {free_gb:.1f} GB free on {os.path.abspath(local_dir)} "
                f"(required: >= {min_free_gb:.1f} GB; the 4 files this script downloads by "
                f"default total {TOTAL_KNOWN_BYTES/1e9:.2f} GB / {TOTAL_KNOWN_BYTES/(1024**3):.2f} GiB).")
    if free_gb < min_free_gb:
        logger.error(f"STOPPING: only {free_gb:.1f} GB free, need >= {min_free_gb:.1f} GB.")
        sys.exit(1)


def download(repo_id, repo_type, local_dir, files, min_free_gb, stats_dir=None):
    """Unchanged call to `snapshot_download(...)` at its core (see the
    module docstring for why this exact call, and the verified resume
    mechanism) -- everything below is ADDITIVE instrumentation around it:
    per-file byte deltas (how many NEW bytes this invocation wrote, vs.
    the size already on disk from a prior attempt), wall-clock,
    throughput, and a best-effort capture of any Xet dedup summary
    huggingface_hub/hf_xet might log during the transfer.

    XET DEDUP RATIO -- WHAT WAS TRIED AND WHY IT IS BEST-EFFORT, NOT
    GUARANTEED: the terminal shows a real '27.5 GB transferred for
    62.8 GB reconstructed' statistic during a live download with hf_xet
    installed. Reading huggingface_hub 1.14.0's own source
    (file_download.py's `xet_get()`) shows the Python-visible progress
    callback (`progress_updater`) reports bytes toward the RECONSTRUCTED
    file size (the full file size, i.e. always sums to `expected_size`),
    not network-only bytes -- the chunk-cache-hit/dedup accounting happens
    inside the compiled `hf_xet` Rust extension and is not surfaced
    through that callback. No other documented Python API for this was
    found. This function therefore captures ALL log records emitted
    during the download (via `_LogCapture`, attached to the root logger)
    and scans them for a GB-style dedup summary as a best effort -- if
    hf_xet reports its stats through raw stdout/a progress bar instead of
    the logging module, or purely inside the Rust extension with no
    Python-visible hook, this will correctly find nothing, which is
    reported honestly as null/TODO rather than guessed.
    """
    from huggingface_hub import snapshot_download

    _check_disk_space(local_dir, min_free_gb)
    os.makedirs(local_dir, exist_ok=True)

    logger.info(f"Downloading {len(files)} file(s) from {repo_id} ({repo_type}) -> {local_dir}")
    logger.info("If this is a RETRY after an interruption: huggingface_hub resumes each "
                "partially-downloaded file automatically via HTTP Range requests -- verified from the "
                "library's own source (file_download.py's _download_to_tmp_and_move()), not assumed. "
                "Just let this run; no special resume flag is needed.")

    per_file_before = {}
    for f in files:
        local_path = os.path.join(local_dir, f)
        per_file_before[f] = os.path.getsize(local_path) if os.path.exists(local_path) else 0

    capture = _LogCapture()
    capture.setLevel(logging.DEBUG)
    root_logger = logging.getLogger()
    root_logger.addHandler(capture)

    t0 = time.perf_counter()
    try:
        result = snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            local_dir=local_dir,
            allow_patterns=files,
        )
    finally:
        root_logger.removeHandler(capture)
    elapsed = time.perf_counter() - t0

    logger.info(f"snapshot_download returned: {result}")

    per_file_stats = {}
    total_new_bytes = 0
    for f in files:
        local_path = os.path.join(local_dir, f)
        after = os.path.getsize(local_path) if os.path.exists(local_path) else 0
        before = per_file_before[f]
        new_bytes = max(0, after - before)
        total_new_bytes += new_bytes
        per_file_stats[f] = {
            "bytes_before_this_run": before, "bytes_after_this_run": after,
            "new_bytes_this_run": new_bytes, "expected_bytes": KNOWN_SIZES_BYTES.get(f),
        }

    # Best-effort Xet dedup scrape -- see the docstring above.
    dedup_candidate_lines = [
        line for line in capture.records
        if any(kw in line.lower() for kw in ("xet", "dedup", "transferred", "reconstructed"))
    ]

    stats = {
        "repo_id": repo_id, "repo_type": repo_type, "local_dir": local_dir, "files": files,
        "wall_clock_sec": elapsed,
        "total_new_bytes_this_run": total_new_bytes,
        "throughput_mb_per_sec": (total_new_bytes / 1e6 / elapsed) if elapsed > 0 else None,
        "per_file": per_file_stats,
        "xet_dedup_ratio": None,
        "xet_dedup_log_lines_captured": dedup_candidate_lines,
        "xet_dedup_note": (
            "TODO: no documented huggingface_hub 1.14.0 Python API exposes network-bytes-"
            "transferred vs bytes-reconstructed separately (verified by reading file_download.py's "
            "xet_get() source -- see this function's docstring). If your terminal shows a "
            "'X GB transferred / Y GB reconstructed'-style line (as it did once already: ~27.5 GB "
            "transferred for ~62.8 GB reconstructed), that came from hf_xet's own output, not this "
            "script -- capture it by saving your terminal output (e.g. `python download_corpus.py ... "
            "| tee download_terminal.log`) and record the ratio here manually, or check "
            "xet_dedup_log_lines_captured above in case the best-effort logging-based scrape caught it."
        ),
    }
    if stats_dir:
        stu.safe_write_json(os.path.join(stats_dir, "download_stats.json"), stats)

    throughput_str = f"{stats['throughput_mb_per_sec']:.1f} MB/s" if stats["throughput_mb_per_sec"] is not None else "N/A"
    logger.info(f"Download pass: {total_new_bytes:,} new bytes in {elapsed:.1f}s ({throughput_str})")
    return result


def verify(local_dir, files, stats_dir=None):
    logger.info("Verifying downloaded file sizes against known values (live-queried from the HF Hub "
                "tree API on 21 Aug 2026 -- see HANDBOOK.md)...")
    all_ok = True
    total_actual = 0
    per_file = {}
    for f in files:
        local_path = os.path.join(local_dir, f)
        expected = KNOWN_SIZES_BYTES.get(f)
        if not os.path.exists(local_path):
            logger.error(f"   MISSING: {local_path}")
            all_ok = False
            per_file[f] = {"exists": False, "expected_bytes": expected, "actual_bytes": None, "match": False}
            continue
        actual = os.path.getsize(local_path)
        total_actual += actual
        match = expected is None or actual == expected
        per_file[f] = {"exists": True, "expected_bytes": expected, "actual_bytes": actual, "match": match,
                        "sampled_hash": stu.sampled_file_hash(local_path)}
        if not match:
            logger.error(
                f"   SIZE MISMATCH: {local_path} -- expected {expected:,} bytes, got {actual:,} bytes. "
                "This usually means the download is still incomplete (an interrupted transfer, or "
                "the .incomplete blob not yet finalized) or the upstream file changed since 21 Aug 2026 "
                "-- re-run this script (same command) to resume/retry before assuming corruption."
            )
            all_ok = False
        else:
            logger.info(f"   OK: {local_path} ({actual:,} bytes)")

    logger.info(f"   Total on disk: {total_actual:,} bytes ({total_actual/1e9:.2f} GB / "
                f"{total_actual/(1024**3):.2f} GiB) vs expected {TOTAL_KNOWN_BYTES:,} bytes "
                f"({TOTAL_KNOWN_BYTES/1e9:.2f} GB / {TOTAL_KNOWN_BYTES/(1024**3):.2f} GiB)")

    if stats_dir:
        stu.safe_write_json(os.path.join(stats_dir, "verify_stats.json"), {
            "all_ok": all_ok, "total_actual_bytes": total_actual, "total_expected_bytes": TOTAL_KNOWN_BYTES,
            "per_file": per_file,
        })
    return all_ok


def _build_arg_parser():
    p = argparse.ArgumentParser(
        description="Pre-downloads IndicCorpV2 Hindi+Punjabi raw text shards to local disk with resumable "
        "downloads, replacing the streaming approach that crashed a real run (see module docstring)."
    )
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--repo-type", default=DEFAULT_REPO_TYPE)
    p.add_argument("--local-dir", required=True, help="e.g. data/raw -- preprocessing.py's --raw-dir should point here")
    p.add_argument("--files", default=",".join(DEFAULT_FILES),
                    help="Comma-separated repo-relative paths to download. Default: the 4 Hindi+Punjabi shards.")
    p.add_argument("--min-free-gb", type=float, default=90.0,
                    help="Disk preflight floor before starting (default 90, just above the "
                    f"~{TOTAL_KNOWN_BYTES/(1024**3):.1f} GiB these 4 files need).")
    p.add_argument("--verify-only", action="store_true", help="Skip downloading; just check existing local files against known sizes.")
    p.add_argument("--log-file", default=None)
    p.add_argument("--stats-dir", default=None,
                    help="Where per-run JSON stats + run_manifest.json land. Default: <local-dir>/logs "
                         "(ADDITIVE -- this and its outputs never change what gets downloaded).")
    return p


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)

    os.makedirs(args.local_dir, exist_ok=True)
    log_file = args.log_file or os.path.join(args.local_dir, "download_corpus.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )

    files = [f.strip() for f in args.files.split(",") if f.strip()]
    stats_dir = args.stats_dir or os.path.join(args.local_dir, "logs")
    os.makedirs(stats_dir, exist_ok=True)
    manifest = stu.start_run_manifest("download_corpus.py", args)

    logger.info("=" * 70)
    logger.info("IndicCorpV2 corpus pre-download")
    logger.info(f"  repo_id    = {args.repo_id} ({args.repo_type})")
    logger.info(f"  local_dir  = {args.local_dir}")
    logger.info(f"  files      = {files}")
    logger.info(f"  stats_dir  = {stats_dir}")
    logger.info("=" * 70)

    try:
        if not args.verify_only:
            download(args.repo_id, args.repo_type, args.local_dir, files, args.min_free_gb, stats_dir=stats_dir)

        ok = verify(args.local_dir, files, stats_dir=stats_dir)
        if not ok:
            logger.error("Verification FAILED -- see the SIZE MISMATCH/MISSING lines above. "
                          "Re-run this exact command to resume/retry (huggingface_hub will continue "
                          "any partial download, not restart it from scratch).")
            sys.exit(1)
    finally:
        manifest = stu.finish_run_manifest(manifest)
        stu.safe_write_json(os.path.join(stats_dir, "run_manifest.json"), manifest)

    logger.info("=" * 70)
    logger.info("ALL FILES VERIFIED OK.")
    logger.info(f"   Next step: python preprocessing.py --workdir <dir> --raw-dir {args.local_dir} ...")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
