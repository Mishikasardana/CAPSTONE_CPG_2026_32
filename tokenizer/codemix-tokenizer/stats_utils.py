#!/usr/bin/env python3
# ==============================================================================
# SUTRADHAR AI -- Shared instrumentation helpers (WSDM sprint)
# ==============================================================================
# Shared logging and statistics helpers. Every stage of the pipeline writes a
# manifest of its own input and output counts through these functions, so any
# figure reported downstream can be traced back to the run that produced it
# without rerunning anything.
#
# This module is purely additive. It does not gate, alter,
# or slow down (beyond negligible bookkeeping) anything the pipeline
# already does -- it exists so every other script can record numbers
# alongside its real work without reimplementing the same small set of
# helpers five slightly-different ways. Every write goes through
# `safe_write_json()`, which is designed to never raise: a telemetry bug
# must not be able to cost a multi-hour run the corpus it already produced.
#
# DESIGN PRINCIPLE: everything here is computed within a stage's existing
# single pass over its data, never by adding a second pass over an 89 GiB
# corpus. Where a genuinely new pass would be needed (e.g. counting total
# tokens produced by the FINAL trained tokenizer over the full training
# corpus), that is implemented as an explicit, separately-flagged,
# skippable step in the calling script -- never silently bundled in here.
# ==============================================================================

import hashlib
import json
import logging
import os
import platform
import sys
import time

logger = logging.getLogger("stats_utils")

ZWJ = "‍"
ZWNJ = "‌"


# ==============================================================================
# SAFE JSON write -- telemetry must never crash a real run
# ==============================================================================
def safe_write_json(path, data):
    """Writes `data` as JSON to `path`, atomically (temp file + rename, same
    convention as preprocessing.py's atomic_output()), and NEVER raises --
    any failure here is logged as a warning and swallowed. Losing a stats
    file is a shame; losing hours of real corpus-building work to a
    telemetry bug would be indefensible.
    """
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp_path, path)
        return True
    except Exception as e:  # noqa: BLE001 -- deliberately broad: telemetry must never propagate
        logger.warning(f"Failed to write stats JSON to {path}: {e} (continuing -- telemetry must never block real work)")
        return False


def safe_call(fn, *args, default=None, label="stats", **kwargs):
    """Runs `fn(*args, **kwargs)`, returning `default` and logging a
    warning instead of raising if it fails. Use this to wrap any NEW
    instrumentation call site that sits inside a hot loop or a stage's
    critical path, so a bug in a counter can never take down the stage
    that counter was added to observe.
    """
    try:
        return fn(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Stats helper '{label}' failed: {e} (continuing)")
        return default


# ==============================================================================
# PROVENANCE: cheap file hashing (never a full hash of an 89 GiB file)
# ==============================================================================
def sampled_file_hash(path, sample_bytes=1_000_000):
    """Cheap provenance fingerprint for large files. Deliberately NOT a
    full-file cryptographic hash -- md5/sha256 of an 89 GiB corpus is slow
    enough to not be worth doing routinely, and the design explicitly asks
    for size + a sampled hash instead, with the tradeoff stated (which
    this docstring is that statement): this hashes the file SIZE plus the
    first and last `sample_bytes` bytes. Two files with the same size and
    matching head/tail samples are extremely likely, but not certain, to
    be byte-identical -- good enough to catch a truncated download, a
    wrong file, or an accidental overwrite; not a substitute for a real
    hash if that level of certainty is ever needed.
    """
    try:
        size = os.path.getsize(path)
        h = hashlib.sha256()
        h.update(str(size).encode("utf-8"))
        with open(path, "rb") as f:
            head = f.read(sample_bytes)
            h.update(head)
            if size > sample_bytes:
                f.seek(max(0, size - sample_bytes))
                tail = f.read(sample_bytes)
                h.update(tail)
        return {
            "size_bytes": size,
            "sampled_sha256": h.hexdigest(),
            "sample_bytes": sample_bytes,
            "method": "size + sha256(first N bytes + last N bytes) -- NOT a full-file hash, see docstring",
        }
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not compute sampled hash for {path}: {e}")
        return {"size_bytes": None, "sampled_sha256": None, "error": str(e)}


def full_file_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return None


# ==============================================================================
# PROVENANCE: run manifest (library versions, host, CLI args, timestamps)
# ==============================================================================
def get_library_versions():
    """Best-effort version report for every library this pipeline touches
    anywhere. Libraries not installed in the CURRENT interpreter report
    None rather than raising -- e.g. torch/transformers are legitimately
    absent from a CPU-only preprocessing environment.
    """
    versions = {"python": sys.version, "python_executable": sys.executable}
    for lib in ("datasets", "tokenizers", "huggingface_hub", "torch", "transformers", "regex", "pandas", "numpy"):
        try:
            mod = __import__(lib)
            versions[lib] = getattr(mod, "__version__", "unknown (no __version__ attribute)")
        except ImportError:
            versions[lib] = None
    return versions


def start_run_manifest(script_name, args_namespace=None, extra=None):
    """Call at the very start of a script's main(). Returns a dict to be
    filled in further (timings, output hashes) and written via
    safe_write_json() once the run finishes -- see finish_run_manifest().
    """
    manifest = {
        "script": script_name,
        "started_at_unix": time.time(),
        "started_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "library_versions": get_library_versions(),
        "cli_args": vars(args_namespace) if args_namespace is not None else {},
    }
    if extra:
        manifest.update(extra)
    return manifest


def finish_run_manifest(manifest, extra=None):
    """Call once a script's real work is done (success OR failure -- wrap
    in try/finally at the call site so the manifest is written either
    way). Fills in wall-clock and end timestamp.
    """
    manifest["finished_at_unix"] = time.time()
    manifest["finished_at_iso"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest["wall_clock_sec"] = manifest["finished_at_unix"] - manifest["started_at_unix"]
    if extra:
        manifest.update(extra)
    return manifest


# ==============================================================================
# SCRIPT DISTRIBUTION AND JOINER COUNTS -- fast, regex-based (not a
# per-character Python loop, which would be a real cost over 89 GiB)
# ==============================================================================
# Deliberately using the stdlib `re` module with explicit Unicode code
# point RANGES (the exact same ranges preprocessing.py's own
# detect_script()/clean_text() already use), not the third-party `regex`
# module's \p{Script=...} property escapes -- this keeps preprocessing.py
# free of a new dependency purely for telemetry, consistent with its
# existing script-detection approach.
import re as _stdlib_re  # noqa: E402

_DEVANAGARI_RE = _stdlib_re.compile(r"[ऀ-ॿ]")
_GURMUKHI_RE = _stdlib_re.compile(r"[਀-੿]")
_LATIN_RE = _stdlib_re.compile(r"[a-zA-Z]")
_DIGIT_RE = _stdlib_re.compile(r"[0-9]")


def count_script_distribution(text):
    """Character-level script distribution for one string, via 4 compiled-
    regex `findall()` scans (fast, C-level) rather than a manual per-
    character Python loop (which would meaningfully add up over an 89 GiB
    corpus processed line-by-line). `other_incl_punct_space` is computed
    by subtraction (total length minus the four counted buckets) rather
    than a 5th regex pass.
    """
    total = len(text)
    devanagari = len(_DEVANAGARI_RE.findall(text))
    gurmukhi = len(_GURMUKHI_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    digit = len(_DIGIT_RE.findall(text))
    other = total - devanagari - gurmukhi - latin - digit
    return {
        "total_chars": total,
        "devanagari": devanagari,
        "gurmukhi": gurmukhi,
        "latin": latin,
        "digit": digit,
        "other_incl_punct_space": other,
    }


def count_joiners(text):
    """ZWJ (U+200D) / ZWNJ (U+200C) occurrence counts in one string --
    `str.count()` is a fast, C-level native string method."""
    return {"zwj": text.count(ZWJ), "zwnj": text.count(ZWNJ)}


# ==============================================================================
# ACCUMULATOR -- a small mutable counter bag so per-line stats-collection
# code doesn't scatter `d[k] = d.get(k, 0) + n` boilerplate through every
# processing loop in every stage
# ==============================================================================
class Accumulator:
    """Tiny flat counter bag. `.add(key, n)` increments; `.merge_dict(prefix,
    d)` folds a whole dict of sub-counts in under a namespaced prefix (e.g.
    `acc.merge_dict("script", count_script_distribution(text))` records
    `script.devanagari`, `script.gurmukhi`, etc.); `.to_dict()` returns the
    final flat dict, ready for `safe_write_json()`.
    """

    def __init__(self):
        self._counts = {}

    def add(self, key, n=1):
        self._counts[key] = self._counts.get(key, 0) + n

    def merge_dict(self, prefix, d):
        for k, v in d.items():
            self.add(f"{prefix}.{k}", v)

    def get(self, key, default=0):
        return self._counts.get(key, default)

    def to_dict(self):
        return dict(self._counts)


# ==============================================================================
# SMALL TIMING HELPER
# ==============================================================================
class WallClock:
    """`with WallClock() as wc: ...` then `wc.seconds` -- a named
    alternative to scattering `time.perf_counter()` pairs everywhere."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        self.seconds = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.seconds = time.perf_counter() - self._t0
        return False


def rate_per_sec(count, seconds):
    if not seconds or seconds <= 0:
        return None
    return count / seconds
