#!/usr/bin/env python3
"""
build_balanced_subset.py -- rebalance the already-cleaned per-source corpora into a
composition suitable for tokenizer training, then re-split train / held-out.

WHY THIS EXISTS
---------------
The full Phase 4 run produced 113,087,458 unique lines with this composition:

    Hindi      100,710,830   89.056%
    Punjabi     12,314,376   10.889%
    Hinglish        62,181    0.055%   <- the paper's actual subject
    Phinglish            0    0.000%   (a Latin-ratio filter OVER hinglish, so every
                                        line was already present; it contributes no
                                        new text by construction, not by accident)
    Polysemy            71    0.000%

Two problems with training a code-mixed tokenizer on that:

  1. BPE learns merges by frequency. At 0.055% the code-mixed text cannot influence
     the vocabulary, so the cross-word merges that `split=False` now permits would
     form over monolingual Hindi phrases instead of Hinglish ones.
  2. One tokenizer over the full corpus extrapolates to roughly 16 h from the
     February timings; a 16-cell ablation grid would take about 11 days.

This script fixes both at once. It reads the per-source `*_clean.jsonl` files that
Phase 4 already wrote, so nothing is re-cleaned and no source is re-downloaded.

HOW THE SAMPLING WORKS
----------------------
Hash-based, not "every Nth line". A line is kept when

    int(md5(text), 16) % 10**9 < keep_fraction * 10**9

which is deterministic, reproducible, independent of file order, and uniform. Taking
every Nth line would correlate with whatever ordering IndicCorpV2 shipped (often by
source domain), quietly biasing the sample. Hashing does not have that failure mode,
needs no memory, and runs in a single streaming pass.

Deduplication uses the same MD5-of-text rule Phase 4 used, so the output is
consistent with the pipeline it feeds.

ON UPSAMPLING THE CODE-MIXED TEXT
---------------------------------
Only 62,181 unique Hinglish lines survive dedup, out of 424,936 processed, because
L3Cube HingLID repeats heavily. Repetition raises their frequency weight, which is
what BPE responds to, and for tokenizer training there is no overfitting concern the
way there would be for model training.

But repetition interacts badly with `split=False`: if the same sentence appears many
times, BPE can learn the whole sentence as one token, which inflates fertility
without any real linguistic compression. So the default repeat factor is deliberately
modest (5), and the code-mixed share is raised mainly by *reducing Hindi* rather than
by multiplying a small set many times. `--report-longest` prints the longest lines
that survive so the degenerate-token risk stays visible.

Phinglish is skipped by default because it is a strict subset of Hinglish and
including it simply double-weights the Latin-heavy part of an already-upsampled set.
`--include-phinglish` is available if you want that emphasis deliberately.

USAGE
-----
    # default 'ablation' profile: small enough for a 16-cell grid
    python build_balanced_subset.py --datadir data

    # larger corpus for the single headline tokenizer
    python build_balanced_subset.py --datadir data \
        --profile headline --out-prefix balanced_headline

Outputs, written beside the inputs:
    <prefix>_combined.jsonl      full rebalanced corpus
    <prefix>_train.jsonl         95%, this is what hf_tokenizer.py trains on
    <prefix>_heldout.jsonl       5%, evaluation only, never seen in training
    <prefix>_stats.json          composition, ZWJ/ZWNJ counts, dedup, longest lines
"""

import argparse
import hashlib
import json
import logging
import os
import random
import sys

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler()])
log = logging.getLogger(__name__)

ZWJ, ZWNJ = "‍", "‌"
SCALE = 10 ** 9

# Profiles are line-count targets per source. Hinglish is never sampled down; it is
# already scarce, so it is taken whole and then repeated.
PROFILES = {
    # ~3.1M lines. One tokenizer in roughly 30 min, so a 16-cell grid is feasible.
    "ablation": {"hindi": 2_400_000, "punjabi": 600_000, "hinglish_repeat": 5},
    # ~10.3M lines. Closer to the original 36M run in vocabulary coverage.
    "headline": {"hindi": 8_000_000, "punjabi": 2_000_000, "hinglish_repeat": 5},
    # Everything, for reference. Not recommended inside a 2-3 day window.
    "full":     {"hindi": 0,         "punjabi": 0,         "hinglish_repeat": 5},
}

SOURCES = [
    ("hindi",     "hindi_clean.jsonl"),
    ("punjabi",   "punjabi_clean.jsonl"),
    ("hinglish",  "hinglish_preprocessed.jsonl"),
    ("phinglish", "phinglish.jsonl"),
    ("polysemy",  "polysemy_hindi_wnli.jsonl"),
]


def md5int(s):
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)


def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datadir", required=True,
                   help="directory holding the Phase 4 per-source *_clean.jsonl files")
    p.add_argument("--profile", default="ablation", choices=sorted(PROFILES),
                   help="line-count targets (default: ablation)")
    p.add_argument("--out-prefix", default=None,
                   help="output filename prefix (default: balanced_<profile>)")
    p.add_argument("--hindi-lines", type=int, default=None,
                   help="override the profile's Hindi target (0 = keep all)")
    p.add_argument("--punjabi-lines", type=int, default=None,
                   help="override the profile's Punjabi target (0 = keep all)")
    p.add_argument("--hinglish-repeat", type=int, default=None,
                   help="how many times to repeat each unique Hinglish line")
    p.add_argument("--include-phinglish", action="store_true",
                   help="also emit phinglish (a strict subset of hinglish; off by default)")
    p.add_argument("--heldout-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-longest", type=int, default=15,
                   help="log the N longest surviving lines (degenerate-merge canary)")
    args = p.parse_args()

    prof = dict(PROFILES[args.profile])
    if args.hindi_lines is not None:
        prof["hindi"] = args.hindi_lines
    if args.punjabi_lines is not None:
        prof["punjabi"] = args.punjabi_lines
    if args.hinglish_repeat is not None:
        prof["hinglish_repeat"] = args.hinglish_repeat
    prefix = args.out_prefix or f"balanced_{args.profile}"

    paths = {k: os.path.join(args.datadir, fn) for k, fn in SOURCES}
    missing = [k for k, v in paths.items() if not os.path.exists(v)]
    for k in missing:
        log.warning("source missing, will be skipped: %s (%s)", k, paths[k])
    if not os.path.exists(paths["hindi"]):
        sys.exit("FATAL: hindi_clean.jsonl not found. Run preprocessing.py (Phase 4) first.")

    log.info("=" * 70)
    log.info("Balanced subset builder | profile=%s", args.profile)
    log.info("  Hindi target   : %s", f"{prof['hindi']:,}" if prof["hindi"] else "ALL")
    log.info("  Punjabi target : %s", f"{prof['punjabi']:,}" if prof["punjabi"] else "ALL")
    log.info("  Hinglish       : all unique, repeated %dx", prof["hinglish_repeat"])
    log.info("  Phinglish      : %s", "included" if args.include_phinglish else "skipped (subset of hinglish)")
    log.info("=" * 70)

    # --- pass 1: how big is each source, so a keep-fraction can be computed --------
    avail = {}
    for key in ("hindi", "punjabi"):
        if os.path.exists(paths[key]):
            log.info("counting %s ...", os.path.basename(paths[key]))
            avail[key] = count_lines(paths[key])
            log.info("   %s lines", f"{avail[key]:,}")

    frac = {}
    for key in ("hindi", "punjabi"):
        target = prof[key]
        have = avail.get(key, 0)
        frac[key] = 1.0 if (not target or target >= have or not have) else target / have
        log.info("%-8s keep fraction: %.6f (%s of %s)", key, frac[key],
                 f"{int(frac[key]*have):,}", f"{have:,}")

    # --- pass 2: stream, sample, dedup, write ------------------------------------
    out_combined = os.path.join(args.datadir, f"{prefix}_combined.jsonl")
    seen = set()
    stats = {"profile": args.profile, "seed": args.seed, "per_source": {},
             "zwj": 0, "zwnj": 0, "dup_dropped": 0, "chars": 0, "words": 0}
    longest = []

    def emit(fout, text, lang, source):
        stats["zwj"] += text.count(ZWJ)
        stats["zwnj"] += text.count(ZWNJ)
        stats["chars"] += len(text)
        stats["words"] += len(text.split())
        fout.write(json.dumps({"text": text, "lang": lang, "source": source},
                              ensure_ascii=False) + "\n")
        if len(longest) < args.report_longest:
            longest.append(text)
        elif len(text) > len(min(longest, key=len)):
            longest[longest.index(min(longest, key=len))] = text

    order = ["hindi", "punjabi", "hinglish"]
    if args.include_phinglish:
        order.append("phinglish")
    order.append("polysemy")

    with open(out_combined, "w", encoding="utf-8") as fout:
        for key in order:
            path = paths.get(key)
            if not path or not os.path.exists(path):
                continue
            kept = dup = 0
            keep_f = frac.get(key, 1.0)
            thresh = int(keep_f * SCALE)
            log.info("streaming %s ...", os.path.basename(path))
            with open(path, "r", encoding="utf-8", errors="replace") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = (rec.get("text") or "").strip()
                    if not text:
                        continue
                    h = md5int(text)
                    if keep_f < 1.0 and (h % SCALE) >= thresh:
                        continue
                    if h in seen:
                        dup += 1
                        continue
                    seen.add(h)
                    reps = prof["hinglish_repeat"] if key in ("hinglish", "phinglish") else 1
                    for _ in range(reps):
                        emit(fout, text, rec.get("lang", key), rec.get("source", key))
                    kept += reps
            stats["per_source"][key] = {"emitted": kept, "duplicates_dropped": dup}
            stats["dup_dropped"] += dup
            log.info("   %-9s emitted %s lines (dropped %s duplicates)",
                     key, f"{kept:,}", f"{dup:,}")

    total = sum(v["emitted"] for v in stats["per_source"].values())
    stats["total_lines"] = total
    log.info("-" * 70)
    log.info("COMPOSITION of %s (%s lines)", os.path.basename(out_combined), f"{total:,}")
    for k, v in stats["per_source"].items():
        share = 100.0 * v["emitted"] / total if total else 0.0
        stats["per_source"][k]["share_pct"] = round(share, 4)
        log.info("   %-9s %13s  %7.3f%%", k, f"{v['emitted']:,}", share)
    cm = sum(stats["per_source"].get(k, {}).get("emitted", 0)
             for k in ("hinglish", "phinglish"))
    stats["code_mixed_share_pct"] = round(100.0 * cm / total, 4) if total else 0.0
    log.info("   code-mixed share: %.3f%%  (was 0.055%% in the full corpus)",
             stats["code_mixed_share_pct"])
    log.info("   ZWJ: %s   ZWNJ: %s", f"{stats['zwj']:,}", f"{stats['zwnj']:,}")
    log.info("   words: %s   chars: %s", f"{stats['words']:,}", f"{stats['chars']:,}")

    log.info("-" * 70)
    log.info("longest %d surviving lines (degenerate whole-sentence-merge canary):",
             len(longest))
    for t in sorted(longest, key=len, reverse=True):
        log.info("   [%5d chars] %s", len(t), t[:110])

    # --- split ------------------------------------------------------------------
    log.info("-" * 70)
    log.info("splitting train / held-out (frac=%.3f, seed=%d)", args.heldout_frac, args.seed)
    rnd = random.Random(args.seed)
    tr = os.path.join(args.datadir, f"{prefix}_train.jsonl")
    ho = os.path.join(args.datadir, f"{prefix}_heldout.jsonl")
    ntr = nho = 0
    with open(out_combined, "r", encoding="utf-8") as fin, \
         open(tr, "w", encoding="utf-8") as ftr, \
         open(ho, "w", encoding="utf-8") as fho:
        for line in fin:
            if rnd.random() < args.heldout_frac:
                fho.write(line); nho += 1
            else:
                ftr.write(line); ntr += 1
    stats["train_lines"], stats["heldout_lines"] = ntr, nho
    log.info("   train   : %13s -> %s", f"{ntr:,}", os.path.basename(tr))
    log.info("   held-out: %13s -> %s", f"{nho:,}", os.path.basename(ho))

    sp = os.path.join(args.datadir, f"{prefix}_stats.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    log.info("stats written to %s", os.path.basename(sp))
    log.info("=" * 70)
    log.info("NEXT: python hf_tokenizer.py --input %s --output-dir <dir> --tag <tag>", tr)
    log.info("      evaluation must read %s, never the train slice", os.path.basename(ho))
    log.info("=" * 70)


if __name__ == "__main__":
    main()
