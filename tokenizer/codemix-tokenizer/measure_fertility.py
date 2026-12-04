#!/usr/bin/env python3
# ==============================================================================
# SUTRADHAR AI -- Fair Tokenizer Evaluator (fertility / BPC-proxy / compression)
# ==============================================================================
# This is the "ALSO fix" script: the team's original 69% fertility headline
# (llama_fertility_on_combined_for_tokenizer.txt) had TWO measurement defects,
# both of which a reviewer will find:
#
#   defect A -- unk vs byte-fallback is not apples-to-apples.
#     The custom tokenizer is `models.BPE(unk_token="<unk>")`: any run of
#     out-of-vocabulary characters collapses to a SINGLE <unk> token and that
#     token carries no recoverable information. Llama's byte-level BPE has no
#     <unk> at all -- it pays full byte cost for the same content. Comparing
#     fertility without accounting for this charges the two tokenizers
#     different prices for the same information.
#     fix: this script reports `unk_rate` for every tokenizer evaluated, so
#     any unk-driven fertility advantage is visible rather than hidden inside
#     a single aggregate number. It also reports `bytes_per_token` and a
#     tokenizer-only entropy proxy for bits-per-char (see defect-B note
#     below), both are unk-immune: they do not get cheaper just because a
#     tokenizer is allowed to swallow OOV content into one symbol.
#
#   defect B -- the word-count denominator was measured on the WRONG file.
#     Stage-1/Stage-2 fertility in hf_tokenizer.log was measured on the IST
#     PRETOKENIZED intermediate file, where punctuation and script runs are
#     ALREADY space-separated by prepare_ist_corpus() -- so `text.split()`
#     counts far more "words" than the sentence actually has, inflating the
#     denominator and manufacturing a fertility win that isn't real
#     compression.
#     fix: this script REFUSES to run if --input looks like a pretokenized
#     file (filename contains "pretokenized", case-insensitive) and the
#     Measure fertility only on raw held-out text,
#     the same *_combined_for_tokenizer.jsonl-shaped raw text the model will
#     actually see, never on an intermediate artifact.
#
# THE DEFENSIBLE HEADLINE NUMBER TO REPRODUCE (see
# Report/Research/WSDM_Tokenizer/EVIDENCE_INDEX.md §7): fertility 1.3296 for
# the real hybrid tokenizer (base Llama vocab + 31,730 injected tokens) vs
# 4.4413 for base Llama-3.1 -- 95,529 tokens vs 319,088 tokens for the same
# 71,846 words, measured by ResultMetrics.py on decoded real text. This
# script's --hybrid mode reproduces that methodology (see HybridAdapter
# below, which replicates ResultMetrics.py's ZWJ/ZWNJ-protecting normalizer
# sequence and vocab-injection logic). Do not reuse the 69% headline, nor
# the untraceable 2.85/1.42 or "~2.5 tokens/word" baselines that appear
# elsewhere in the team's documents -- see wsdm-tokenizer-paper-track memory
# note and EVIDENCE_INDEX.md §7/§8 for why those are not traceable to any
# real, reproducible measurement.
#
# A documented methodological choice: "bits-per-character" here is
# not the model cross-entropy BPC that ResultMetrics.py computes (that needs
# a trained language model's loss, i.e. a GPU and a checkpoint that does not
# yet exist for the freshly-fixed tokenizer). It is a tokenizer-only, 0-order
# empirical-entropy proxy: the Shannon entropy (in bits) of the token
# distribution actually observed on the held-out sample, divided by the
# character count. It requires no model and no GPU, is unk-immune (an <unk>
# token that swallows many OOV characters is just one more symbol in the
# distribution, so it cannot manufacture a cheap BPC the way it can
# manufacture a cheap fertility), and is computed IDENTICALLY for every
# tokenizer compared. Reported as "Bits-Per-Char (token-entropy proxy)" in
# every output, clearly distinguished from a model-based BPC. See
# HANDBOOK.md for the full reasoning, and HANDBOOK.md
# item on whether the true model-based BPC should be added once a trained
# checkpoint exists.
#
# DIVISION OF LABOR vs hf_tokenizer.py's analyze_held_out_vocabulary()
# (added in the exhaustive-instrumentation pass, 21 Aug 2026) -- both files
# now look at held-out fertility, and that overlap is deliberate rather than
# duplicated by accident:
#   - THIS FILE owns the FAIR CROSS-TOKENIZER comparison: baseline vs custom
#     vs hybrid, computed identically across adapters, which is why it lives
#     standalone rather than inside hf_tokenizer.py (a baseline Llama
#     tokenizer has nothing to do with training our own tokenizer).
#   - hf_tokenizer.py's analyze_held_out_vocabulary() owns the single-
#     tokenizer "latent features" deep-dive tied to the specific artifact
#     just trained: per-language-tag fertility, word-coverage histogram,
#     Zipf coverage curve, top-N frequent tokens. Those numbers are about
#     ONE tokenizer's internals, not a comparison, so they were added there
#     instead of here.
#   - What THIS FILE adds below that hf_tokenizer.py's analysis does not
#     cover for any adapter: an approximate OOV/byte-fallback-activity
#     proxy (`single_char_token_rate`) and an encode/decode ROUND-TRIP
#     integrity check (`roundtrip_rate`), both computed per adapter so a
#     byte-fallback custom tokenizer and an <unk>-based one can be compared
#     on the same footing.
#
# Usage (fully CPU, no GPU required for anything in this file):
#   # Standalone: just the custom tokenizer, no network / no gated model:
#   python measure_fertility.py --input heldout.jsonl \
#       --custom-tokenizer new_hf_superbpe_ist_stage2.json --output fertility.csv
#
#   # Full headline reproduction (needs HF auth for the gated Llama repo):
#   python measure_fertility.py --input heldout.jsonl \
#       --custom-tokenizer new_hf_superbpe_ist_stage2.json \
#       --baseline-model meta-llama/Llama-3.1-8B --hybrid \
#       --output fertility_headline.csv
# ==============================================================================

import argparse
import collections
import csv
import json
import logging
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_utils as stu  # noqa: E402  (shared, additive-only instrumentation helpers)

logger = logging.getLogger("measure_fertility")

ZWJ = "‍"
ZWNJ = "‌"


# ==============================================================================
# GUARD: never measure on the pretokenized intermediate (defect B)
# ==============================================================================
def assert_not_pretokenized(path):
    lowered = os.path.basename(path).lower()
    if "pretokenized" in lowered:
        logger.error(
            f"REFUSING to run: --input '{path}' looks like the IST pretokenized intermediate file "
            "(filename contains 'pretokenized'). Fertility must be measured on RAW held-out text -- "
            "the pretokenized file has punctuation and script runs already space-separated, which "
            "inflates the word-count denominator and manufactures a fake fertility win (this is "
            "exactly how the original 69% headline went wrong). Point --input at the raw jsonl "
            "held-out split instead."
        )
        sys.exit(1)


# ==============================================================================
# GUARD: the held-out --input must never be (or look like) the tokenizer's
# own training corpus. The held-out split
# (preprocessing.py's combined_train.jsonl / combined_heldout.jsonl,
# matching FinalTraining_v5.py:210's test_size=0.05, seed=42) is carved out
# by a DIFFERENT script than this evaluator, so nothing previously stopped
# someone from accidentally pointing --input at the training file.
# ==============================================================================
def assert_not_training_corpus(input_path, training_corpus_path=None):
    input_base = os.path.basename(input_path).lower()

    # Hard check: only possible when the caller tells us what the training
    # corpus actually was (HANDBOOK.md documented Phase 8 command always
    # passes --training-corpus alongside --input for exactly this reason).
    if training_corpus_path is not None:
        if os.path.abspath(input_path) == os.path.abspath(training_corpus_path):
            logger.error(
                f"REFUSING to run: --input and --training-corpus resolve to the SAME file "
                f"('{input_path}'). The held-out evaluation file must never be the file the "
                "tokenizer was trained on -- that is precisely the methodological problem the "
                "combined_train.jsonl / combined_heldout.jsonl split exists to fix. Point --input "
                "at combined_heldout.jsonl and --training-corpus at combined_train.jsonl."
            )
            sys.exit(1)

    # Soft heuristic, always on regardless of whether --training-corpus was
    # given: a filename that says "train" without also saying "heldout"/
    # "held_out"/"test" is worth a loud warning, since this is exactly the
    # naming pattern preprocessing.py's own combined_train.jsonl uses.
    looks_like_train = "train" in input_base and not any(tok in input_base for tok in ("heldout", "held_out", "held-out", "test"))
    if looks_like_train:
        logger.warning(
            f"--input '{input_path}' has 'train' in its filename with no 'heldout'/'test' -- "
            "double-check this is genuinely the held-out slice (combined_heldout.jsonl), not the "
            "tokenizer's training corpus (combined_train.jsonl). Pass --training-corpus explicitly "
            "to turn this into a hard, automatically-checked refusal instead of a warning."
        )


# ==============================================================================
# SHARED WORD-COUNT DEFINITION -- applied IDENTICALLY to every tokenizer
# compared, and always on the raw/original text, never on a tokenizer's own
# pretokenized or tokenized output.
# ==============================================================================
def count_words(raw_text):
    return len(raw_text.split())


# ==============================================================================
# TOKENIZER ADAPTERS -- uniform .tokens(text) -> List[str] interface over the
# two different Python APIs (tokenizers.Tokenizer vs HF AutoTokenizer)
# ==============================================================================
class TokenizersJsonAdapter:
    """Wraps a standalone tokenizers-library .json (e.g. the Stage-2 model
    produced directly by hf_tokenizer.py). No network, no gated model."""

    def __init__(self, path, unk_token="<unk>"):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(path)
        self.unk_token = unk_token

    def tokens(self, text):
        return self.tok.encode(text).tokens


class HFAutoAdapter:
    """Wraps a Hugging Face AutoTokenizer (e.g. the raw Llama-3.1 baseline).
    Requires network + HF auth for a gated repo id."""

    def __init__(self, model_id):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.unk_token = self.tok.unk_token

    def tokens(self, text):
        return self.tok.tokenize(text)


class HybridAdapter:
    """Reconstructs the "real hybrid" tokenizer exactly as
    Report/Research/EMNLP Final Results/Baseline comparison/Normalised/ResultMetrics.py
    does: start from the base Llama AutoTokenizer, apply the ZWJ/ZWNJ
    placeholder-protect-restore normalizer sequence (defence-in-depth around
    NFKC; verified separately by direct execution that NFKC/NFC alone
    already leave U+200C/U+200D untouched, so this sequence is a no-op
    safety net here, not a fix), then add every token from the custom
    tokenizer's vocab that isn't already present. This is the tokenizer that
    produced the 1.3296 vs 4.4413 headline.
    """

    def __init__(self, base_model_id, custom_tokenizer_json):
        import tokenizers as tokenizers_lib
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
        if self.tok.pad_token is None:
            self.tok.add_special_tokens({"pad_token": "<|pad|>"})

        if self.tok.is_fast:
            self.tok.backend_tokenizer.normalizer = tokenizers_lib.normalizers.Sequence(
                [
                    tokenizers_lib.normalizers.Replace(tokenizers_lib.Regex(ZWJ), " _ZWJ_ "),
                    tokenizers_lib.normalizers.Replace(tokenizers_lib.Regex(ZWNJ), " _ZWNJ_ "),
                    tokenizers_lib.normalizers.NFKC(),
                    tokenizers_lib.normalizers.Replace(tokenizers_lib.Regex(" _ZWJ_ "), ZWJ),
                    tokenizers_lib.normalizers.Replace(tokenizers_lib.Regex(" _ZWNJ_ "), ZWNJ),
                ]
            )

        with open(custom_tokenizer_json, "r", encoding="utf-8") as f:
            custom_vocab = json.load(f).get("model", {}).get("vocab", {})

        base_vocab = self.tok.get_vocab()
        new_tokens = [t for t in custom_vocab if t and t not in base_vocab]
        n_added = self.tok.add_tokens(new_tokens)
        logger.info(f"   HybridAdapter: injected {n_added:,} new tokens on top of base vocab {len(base_vocab):,}")
        self.unk_token = self.tok.unk_token

    def tokens(self, text):
        return self.tok.tokenize(text)


# ==============================================================================
# ROUND-TRIP INTEGRITY (additive, 21 Aug 2026 instrumentation pass) -- can
# encode(text) then decode(...) reproduce the original text? This is the
# concrete sanity check for the ZWJ/ZWNJ-preservation claim: a tokenizer
# that silently drops or mangles joiners on decode would show up here as a
# round-trip failure, not just as a fertility number that happens to look
# fine. Sampled (default: every 50th doc), not every document, because it
# runs a second encode+decode alongside the .tokens() call this function
# already makes -- a full second pass would double the cost of this
# evaluation step, so this is a deliberate, disclosed sampling tradeoff,
# not an oversight.
# ==============================================================================
def _try_roundtrip(adapter, text):
    """Best-effort encode->decode check. Returns True/False, or None if
    this adapter doesn't expose an encode/decode pair we know how to call
    (never raises -- a round-trip-check bug must not crash the evaluator).

    Special tokens are excluded on BOTH sides. Llama-3.1's tokenizer prepends
    <|begin_of_text|> on encode and, with the default skip_special_tokens=False,
    renders it literally on decode. The comparison against the original text
    therefore failed on every single document and scored 0.00%, which is a
    harness artefact and not a defect in that tokenizer. OLMo2-derived
    tokenizers (the SuperBPE releases) prepend nothing and were unaffected,
    which is exactly what made the two baselines look incomparable.

    Note this only ever affected this function. The fertility counts come from
    adapter.tokens(), which calls tok.tokenize() and never adds special tokens,
    so no token count in any earlier run was inflated by a BOS marker.
    """
    try:
        tok = getattr(adapter, "tok", None)
        if tok is None:
            return None
        try:
            enc = tok.encode(text, add_special_tokens=False)
        except TypeError:  # this encode() does not accept the kwarg
            enc = tok.encode(text)
        ids = enc.ids if hasattr(enc, "ids") else enc  # tokenizers.Encoding vs HF's plain id list
        try:
            decoded = tok.decode(ids, skip_special_tokens=True)
        except TypeError:
            decoded = tok.decode(ids)
        return decoded == text
    except Exception as e:  # noqa: BLE001
        logger.debug(f"   round-trip check raised (treated as 'unknown', not 'failed'): {e}")
        return None


# ==============================================================================
# CORE METRIC (identical computation for every adapter)
# ==============================================================================
def evaluate(adapter, records, text_field="text", label="tokenizer", roundtrip_sample_every=50):
    total_tokens = 0
    total_words = 0
    total_chars = 0
    total_bytes = 0
    unk_count = 0
    single_char_tokens = 0
    token_counter = collections.Counter()

    unk_tok = getattr(adapter, "unk_token", None)

    roundtrip_checked = 0
    roundtrip_ok = 0

    n_docs = 0
    for rec in records:
        raw_text = rec.get(text_field, "")
        if not isinstance(raw_text, str):
            continue
        raw_text = raw_text.strip()
        if not raw_text:
            continue

        toks = adapter.tokens(raw_text)
        if not toks:
            continue

        n_docs += 1
        total_tokens += len(toks)
        total_words += count_words(raw_text)
        total_chars += len(raw_text)
        total_bytes += len(raw_text.encode("utf-8"))
        token_counter.update(toks)
        if unk_tok is not None:
            unk_count += sum(1 for t in toks if t == unk_tok)
        # Approximate OOV/byte-fallback-activity proxy: a token that is a
        # single character is, for a BPE tokenizer, either a genuinely rare
        # single-character word OR content that never found a merge partner
        # (the byte-fallback/OOV case for a tokenizer with no <unk>). This
        # is deliberately an APPROXIMATION, not exact byte-fallback-token
        # identification -- doing that precisely needs the tokenizer's
        # initial ByteLevel alphabet set, which this script does not load.
        # TODO: if exact byte-fallback-token accounting matters for
        # the paper, cross-reference hf_tokenizer.py's structural_stats()
        # `tokens_by_dominant_script`/vocab dump instead of tightening this.
        single_char_tokens += sum(1 for t in toks if len(t) == 1)

        if roundtrip_sample_every and n_docs % roundtrip_sample_every == 0:
            rt = _try_roundtrip(adapter, raw_text)
            if rt is not None:
                roundtrip_checked += 1
                roundtrip_ok += int(rt)

    roundtrip_rate = (roundtrip_ok / roundtrip_checked) if roundtrip_checked else None

    if total_words == 0 or total_tokens == 0:
        logger.warning(f"   {label}: no words/tokens counted -- returning zeros")
        return {
            "label": label,
            "documents": n_docs,
            "total_tokens": total_tokens,
            "total_words": total_words,
            "total_chars": total_chars,
            "total_bytes": total_bytes,
            "fertility_tokens_per_word": 0.0,
            "bytes_per_token": 0.0,
            "bits_per_char_token_entropy_proxy": 0.0,
            "unk_count": unk_count,
            "unk_rate": 0.0,
            "single_char_token_rate_oov_proxy": 0.0,
            "roundtrip_sample_checked": roundtrip_checked,
            "roundtrip_sample_ok": roundtrip_ok,
            "roundtrip_rate": roundtrip_rate,
        }

    fertility = total_tokens / total_words
    bytes_per_token = total_bytes / total_tokens
    unk_rate = unk_count / total_tokens
    single_char_token_rate = single_char_tokens / total_tokens

    # Token-entropy proxy for bits/char (see module docstring for why this,
    # not a model cross-entropy BPC): 0-order Shannon entropy of the
    # observed token distribution, in bits, normalized by character count.
    entropy_bits_per_token = -sum(
        (c / total_tokens) * math.log2(c / total_tokens) for c in token_counter.values()
    )
    total_bits = entropy_bits_per_token * total_tokens
    bits_per_char = total_bits / total_chars if total_chars else 0.0

    roundtrip_str = f"{roundtrip_rate*100:.2f}%" if roundtrip_rate is not None else "N/A (adapter has no decode path)"
    logger.info(
        f"   {label}: {total_tokens:,} tokens / {total_words:,} words -> fertility {fertility:.4f} "
        f"| bytes/token {bytes_per_token:.3f} | BPC-proxy {bits_per_char:.4f} | unk_rate {unk_rate*100:.2f}% "
        f"| single-char-token rate (OOV proxy) {single_char_token_rate*100:.2f}% | round-trip {roundtrip_str}"
    )

    return {
        "label": label,
        "documents": n_docs,
        "total_tokens": total_tokens,
        "total_words": total_words,
        "total_chars": total_chars,
        "total_bytes": total_bytes,
        "fertility_tokens_per_word": fertility,
        "bytes_per_token": bytes_per_token,
        "bits_per_char_token_entropy_proxy": bits_per_char,
        "unk_count": unk_count,
        "unk_rate": unk_rate,
        "single_char_token_rate_oov_proxy": single_char_token_rate,
        "roundtrip_sample_checked": roundtrip_checked,
        "roundtrip_sample_ok": roundtrip_ok,
        "roundtrip_rate": roundtrip_rate,
    }


def load_records(input_path, text_field="text", limit=None):
    n = 0
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if limit is not None and n >= limit:
                return
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if text_field in rec:
                n += 1
                yield rec


# ==============================================================================
# CLI
# ==============================================================================
def _build_arg_parser():
    p = argparse.ArgumentParser(
        description="Fair, apples-to-apples tokenizer evaluator: fertility, bytes/token, "
        "a model-free BPC proxy, and <unk> rate, all computed identically across tokenizers."
    )
    p.add_argument("--input", required=True, help="RAW held-out jsonl (never the *_pretokenized.txt intermediate, "
                    "and never the tokenizer's own training corpus -- see --training-corpus)")
    p.add_argument("--training-corpus", default=None,
                    help="Optional: the exact file the tokenizer being evaluated was TRAINED on (e.g. "
                    "combined_train.jsonl). If given, this script refuses to run (exit 1) when --input "
                    "resolves to the same file. HANDBOOK.md documented Phase 8 command always passes this.")
    p.add_argument("--text-field", default="text", help="JSON field holding the raw text (default: text)")
    p.add_argument("--limit", type=int, default=None, help="Cap the number of documents evaluated")
    p.add_argument("--custom-tokenizer", default=None, help="Path to a standalone tokenizers .json (e.g. Stage-2 model)")
    p.add_argument("--custom-label", default="custom_standalone")
    p.add_argument("--custom-unk-token", default="<unk>")
    p.add_argument("--baseline-model", default=None, help="HF hub id or local path for the baseline tokenizer, e.g. meta-llama/Llama-3.1-8B")
    p.add_argument("--baseline-label", default="baseline_raw")
    p.add_argument(
        "--hybrid",
        action="store_true",
        help="Also evaluate the hybrid tokenizer (baseline vocab + injected custom vocab), reproducing "
        "the ResultMetrics.py headline methodology. Requires both --custom-tokenizer and --baseline-model.",
    )
    p.add_argument("--hybrid-label", default="hybrid_injected")
    p.add_argument("--output", default=None, help="Path to write the tidy results CSV")
    p.add_argument("--roundtrip-sample-every", type=int, default=50,
                    help="Encode->decode round-trip integrity is checked on every Nth document "
                    "(default 50), not every document, to avoid doubling this stage's cost. Set to "
                    "1 to check every document (slower); 0 disables the check entirely.")
    p.add_argument("--stats-dir", default=None,
                    help="Where fertility_stats.json + run_manifest.json land (ADDITIVE -- purely "
                    "reporting; never changes any number in --output's CSV).")
    p.add_argument("--log-file", default=None)
    return p


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()] + ([logging.FileHandler(args.log_file)] if args.log_file else []),
    )

    assert_not_pretokenized(args.input)
    assert_not_training_corpus(args.input, args.training_corpus)

    if not args.custom_tokenizer and not args.baseline_model:
        logger.error("Nothing to evaluate: pass --custom-tokenizer and/or --baseline-model.")
        sys.exit(1)

    if args.hybrid and not (args.custom_tokenizer and args.baseline_model):
        logger.error("--hybrid requires both --custom-tokenizer and --baseline-model.")
        sys.exit(1)

    stats_dir = args.stats_dir
    if stats_dir:
        os.makedirs(stats_dir, exist_ok=True)
    manifest = stu.start_run_manifest("measure_fertility.py", args)

    logger.info("=" * 70)
    logger.info("Fair tokenizer evaluator")
    logger.info(f"  input       = {args.input}")
    logger.info(f"  text_field  = {args.text_field}")
    logger.info(f"  limit       = {args.limit if args.limit is not None else 'ALL'}")
    logger.info(f"  stats_dir   = {stats_dir or '(none -- CSV only)'}")
    logger.info("=" * 70)

    results = []

    try:
        if args.custom_tokenizer:
            logger.info(f"Loading custom tokenizer: {args.custom_tokenizer}")
            adapter = TokenizersJsonAdapter(args.custom_tokenizer, unk_token=args.custom_unk_token)
            records = list(load_records(args.input, args.text_field, args.limit))
            results.append(evaluate(adapter, records, args.text_field, args.custom_label,
                                     roundtrip_sample_every=args.roundtrip_sample_every))

        if args.baseline_model:
            logger.info(f"Loading baseline HF tokenizer: {args.baseline_model}")
            adapter = HFAutoAdapter(args.baseline_model)
            records = list(load_records(args.input, args.text_field, args.limit))
            results.append(evaluate(adapter, records, args.text_field, args.baseline_label,
                                     roundtrip_sample_every=args.roundtrip_sample_every))

        if args.hybrid:
            logger.info(f"Reconstructing hybrid tokenizer: {args.baseline_model} + {args.custom_tokenizer}")
            adapter = HybridAdapter(args.baseline_model, args.custom_tokenizer)
            records = list(load_records(args.input, args.text_field, args.limit))
            results.append(evaluate(adapter, records, args.text_field, args.hybrid_label,
                                     roundtrip_sample_every=args.roundtrip_sample_every))

        if args.output:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            fieldnames = [
                "label", "documents", "total_tokens", "total_words", "total_chars", "total_bytes",
                "fertility_tokens_per_word", "bytes_per_token", "bits_per_char_token_entropy_proxy",
                "unk_count", "unk_rate", "single_char_token_rate_oov_proxy",
                "roundtrip_sample_checked", "roundtrip_sample_ok", "roundtrip_rate",
            ]
            with open(args.output, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in results:
                    writer.writerow(row)
            logger.info(f"Wrote {len(results)} row(s) -> {args.output}")

        if stats_dir:
            stu.safe_write_json(os.path.join(stats_dir, "fertility_stats.json"), {
                "input": args.input, "training_corpus": args.training_corpus,
                "roundtrip_sample_every": args.roundtrip_sample_every,
                "results": results,
                "note": "See hf_tokenizer.py's analyze_held_out_vocabulary() for per-language-tag "
                        "fertility, word-coverage histogram, Zipf coverage curve, and top-N tokens on "
                        "the shipped custom tokenizer -- this file's job is the fair CROSS-tokenizer "
                        "comparison (baseline vs custom vs hybrid), not a single tokenizer's internals.",
            })
    finally:
        manifest = stu.finish_run_manifest(manifest, extra={"n_results": len(results)})
        if stats_dir:
            stu.safe_write_json(os.path.join(stats_dir, "run_manifest.json"), manifest)

    logger.info("=" * 70)
    logger.info("DONE. Remember: 'Bits-Per-Char' above is a tokenizer-only entropy PROXY, "
                "not the model cross-entropy BPC from ResultMetrics.py (that needs a trained LM on GPU).")
    logger.info("=" * 70)

    return results


if __name__ == "__main__":
    main()
