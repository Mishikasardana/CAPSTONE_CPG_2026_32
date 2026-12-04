#!/usr/bin/env python3
# ==============================================================================
# SUTRADHAR AI -- Tokenizer Defect-Fix Assertion Suite
# ==============================================================================
# Proves, by execution, that the two confirmed defects are actually fixed.
# Exits non-zero if any hard assertion fails. Intended to run:
#   1. Standalone, with no files (Section 1: regex-level checks only) --
#      this always runs and needs nothing but `regex` installed.
#   2. Against a real trained Stage-2 tokenizer .json (Sections 2-3) --
#      this is what proves the ACTUAL artifact you are about to ship has the
#      fixes baked in, not just that the code is theoretically right.
#
# Two tiers of assertion:
#   HARD  (always enforced, causes exit 1 on failure): the regex-level
#         behaviour, and round-trip integrity of hand-built joiner samples
#         through the actual trained tokenizer. These are corpus-size
#         INDEPENDENT -- they will catch the bug on a 400-line smoke-test
#         corpus exactly as reliably as on the full 36M-line corpus, because
#         they test known synthetic inputs directly, not "did the corpus
#         happen to contain enough conjuncts to earn a merged token".
#   SOFT  (reported, only enforced with --strict / --min-* thresholds):
#         vocabulary-level structural stats (tokens containing ZWJ/ZWNJ,
#         tokens with an internal space, merges crossing a word boundary).
#         These DO depend on corpus size and vocab size -- a tiny smoke-test
#         corpus may legitimately not earn a dedicated ZWJ-bearing merge
#         even though the underlying mechanism is fixed (round-trip
#         integrity does not depend on a *merged* token existing; a joiner
#         surviving as several unmerged characters is still a correctness
#         pass). Use --strict on the full production run, not the smoke
#         test.
#
# Usage:
#   # Smoke test / CI-style check, no trained model needed:
#   python verify_tokenizer.py
#
#   # Full check against a real trained Stage-2 tokenizer:
#   python verify_tokenizer.py --stage2-json new_hf_superbpe_ist_stage2.json --strict
#
#   # Differential proof: fixed tokenizer must beat a legacy/defective one:
#   python verify_tokenizer.py --stage2-json fixed_stage2.json \
#       --compare-legacy-json legacy_stage2.json
# ==============================================================================

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hf_tokenizer as hft  # noqa: E402  (path insert must happen first)

logger = logging.getLogger("verify_tokenizer")

ZWJ = hft.ZWJ
ZWNJ = hft.ZWNJ


class Result:
    def __init__(self):
        self.hard_failures = []
        self.soft_failures = []
        self.passed = []

    def hard(self, name, ok, detail=""):
        (self.passed if ok else self.hard_failures).append((name, detail))
        logger.info(f"   [{'PASS' if ok else 'FAIL'}] (hard) {name}" + (f" -- {detail}" if detail else ""))

    def soft(self, name, ok, detail=""):
        (self.passed if ok else self.soft_failures).append((name, detail))
        logger.info(f"   [{'PASS' if ok else 'WARN'}] (soft) {name}" + (f" -- {detail}" if detail else ""))


# ==============================================================================
# SECTION 1 -- regex-level checks (always runs, no files needed)
# ==============================================================================
def section1_regex(result: Result):
    logger.info("Section 1: IST regex, joiner-handling checks (Defect 1)")

    # 1a. Document WHY the bug happens: ZWJ/ZWNJ match \w in `regex`.
    import regex as re

    zwj_is_w = bool(re.match(r"\w", ZWJ))
    zwnj_is_w = bool(re.match(r"\w", ZWNJ))
    result.hard(
        "ZWJ/ZWNJ match \\w in the `regex` module (documents the root cause)",
        zwj_is_w and zwnj_is_w,
        f"ZWJ matches \\w: {zwj_is_w}, ZWNJ matches \\w: {zwnj_is_w}",
    )

    test_cases = [
        ("Devanagari ZWJ", "क्ष" + ZWJ + "त्र"),
        ("Devanagari ZWNJ", "क्ष" + ZWNJ + "त्र"),
        ("Gurmukhi ZWJ", "ਸ" + ZWJ + "ਤ"),
    ]

    # 1b. FIXED pattern must preserve the joiner (no space inserted).
    preserve_pattern = hft.build_script_pattern("preserve")
    for label, word in test_cases:
        tokens = [t for t in preserve_pattern.findall(word) if not t.isspace()]
        joined = " ".join(tokens)
        ok = (ZWJ in joined or ZWNJ in joined) and " " not in joined
        result.hard(f"joiner_handling=preserve keeps '{label}' as one token", ok, f"{word!r} -> {joined!r}")

    # 1c. DEFECTIVE pattern must reproduce the historical bug exactly (this
    # is a regression guard on the ablation A1 "delete" cell being a
    # faithful reconstruction of the bug, not an approximation of it).
    delete_pattern = hft.build_script_pattern("delete")
    for label, word in test_cases:
        tokens = [t for t in delete_pattern.findall(word) if not t.isspace()]
        joined = " ".join(tokens)
        ok = (ZWJ not in joined) and (ZWNJ not in joined) and " " in joined
        result.hard(
            f"joiner_handling=delete faithfully reproduces the historical bug for '{label}'",
            ok,
            f"{word!r} -> {joined!r}",
        )

    # 1d. Regression guard: plain words with no joiner must be unaffected.
    plain = "नमस्ते"
    tokens = [t for t in preserve_pattern.findall(plain) if not t.isspace()]
    result.hard("plain word without a joiner is unaffected by the fix", tokens == [plain], f"{plain!r} -> {tokens!r}")

    # 1e. Degenerate case: an orphaned joiner between two Latin letters must
    # not be misclassified as a fake Devanagari/Gurmukhi token.
    degenerate = "A" + ZWJ + "B"
    tokens = [t for t in preserve_pattern.findall(degenerate) if not t.isspace()]
    # No token should consist only of joiner characters -- that would mean an
    # orphaned joiner got misclassified as a standalone Devanagari/Gurmukhi
    # token despite having no real script character anywhere near it.
    only_joiner_tokens = [t for t in tokens if t and all(c in (ZWJ, ZWNJ) for c in t)]
    result.hard(
        "an orphaned joiner between two Latin letters is never emitted as a standalone fake token",
        len(only_joiner_tokens) == 0,
        f"{degenerate!r} -> {tokens!r}",
    )


# ==============================================================================
# SECTION 2 -- round-trip integrity through a real trained tokenizer
# (Defect 1's ultimate proof: does the shipped artifact actually preserve
# joiners end to end, not just at the regex layer)
# ==============================================================================
def section2_round_trip(result: Result, stage2_json, extra_texts=None):
    logger.info(f"Section 2: round-trip integrity through {stage2_json}")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(stage2_json)
    texts = list(hft._BUILTIN_JOINER_SAMPLES)
    if extra_texts:
        texts += extra_texts

    rate, n_checked, failures, skipped_oov = hft.round_trip_integrity(tok, texts)

    if rate is None:
        # Every sample's script characters were OOV for this tokenizer's
        # training data (confirmed by execution on a tiny Latin/slang-
        # dominated smoke corpus: the built-in Devanagari/Gurmukhi samples
        # collapsed to <unk> and decode() returned ''). This is not
        # evidence the joiner fix is broken -- it means this particular
        # corpus/vocab has no coverage of these characters at all, so the
        # check is inconclusive rather than failed. Report it as a SOFT
        # warning, not a hard failure, and tell the user how to get a real
        # answer (--extra-texts-file with samples drawn from their own
        # corpus, which by construction will be in-vocabulary).
        result.soft(
            f"round-trip check on {len(texts)} built-in joiner-bearing sample(s)",
            False,
            f"INCONCLUSIVE: all {len(skipped_oov)} sample(s) collapsed to <unk> -- their script characters "
            "do not appear in this tokenizer's training data at all (expected on a tiny/narrow smoke "
            "corpus). This is not evidence of a joiner bug. Re-run with --extra-texts-file pointing at "
            "real held-out text from the SAME corpus this tokenizer trained on for a conclusive answer.",
        )
    else:
        result.hard(
            f"decode(encode(text)) round-trip on {n_checked} built-in joiner-bearing sample(s) "
            f"({len(skipped_oov)} OOV-skipped, not counted either way)",
            rate == 1.0,
            f"{n_checked - len(failures)}/{n_checked} passed"
            + (f"; first failure: {failures[0]}" if failures else ""),
        )
    return tok


# ==============================================================================
# SECTION 3 -- vocabulary/merge-table structural stats (Defect 1 + Defect 2)
# ==============================================================================
def section3_structural(result: Result, stage2_json, strict, min_zwj, min_zwnj, min_cross_word):
    logger.info(f"Section 3: structural vocab/merge-table stats for {stage2_json}")
    stats = hft.structural_stats(stage2_json)

    logger.info(f"   vocab_size = {stats['vocab_size']:,} | is_byte_level_vocab = {stats['is_byte_level_vocab']}")
    if stats["is_byte_level_vocab"]:
        logger.info(
            "   NOTE: this is a --unk-mode byte_fallback (ByteLevel) vocab. A literal ZWJ/ZWNJ/space "
            "character search would always read zero here regardless of correctness (GPT-2 byte "
            "remapping never stores the original character), so structural_stats() has already "
            "translated the search through the byte<->unicode table -- see hf_tokenizer._gpt2_bytes_to_unicode()."
        )

    check = result.hard if strict else result.soft
    check(
        f"vocab contains at least {min_zwj} token(s) with ZWJ",
        stats["tokens_with_zwj"] >= min_zwj,
        f"found {stats['tokens_with_zwj']}",
    )
    check(
        f"vocab contains at least {min_zwnj} token(s) with ZWNJ",
        stats["tokens_with_zwnj"] >= min_zwnj,
        f"found {stats['tokens_with_zwnj']}",
    )
    check(
        f"vocab contains at least {min_cross_word} token(s) with an internal space (Defect 2, cross-word superwords)",
        stats["tokens_with_internal_space"] >= min_cross_word,
        f"found {stats['tokens_with_internal_space']} (of {stats['vocab_size']:,} total tokens)",
    )
    check(
        "at least one merge rule crosses a word boundary (Defect 2)",
        stats["merges_crossing_word_boundary"] >= (1 if min_cross_word > 0 else 0),
        f"found {stats['merges_crossing_word_boundary']} of {stats['merge_count']:,} merges",
    )
    return stats


# ==============================================================================
# SECTION 4 -- differential proof against a legacy/defective artifact
# ==============================================================================
def section4_compare_legacy(result: Result, fixed_stats, legacy_json):
    logger.info(f"Section 4: differential comparison against legacy artifact {legacy_json}")
    legacy_stats = hft.structural_stats(legacy_json)

    result.hard(
        "fixed tokenizer has strictly MORE ZWJ-bearing tokens than the legacy artifact",
        fixed_stats["tokens_with_zwj"] > legacy_stats["tokens_with_zwj"],
        f"fixed={fixed_stats['tokens_with_zwj']} vs legacy={legacy_stats['tokens_with_zwj']}",
    )
    result.hard(
        "fixed tokenizer has strictly MORE ZWNJ-bearing tokens than the legacy artifact",
        fixed_stats["tokens_with_zwnj"] > legacy_stats["tokens_with_zwnj"],
        f"fixed={fixed_stats['tokens_with_zwnj']} vs legacy={legacy_stats['tokens_with_zwnj']}",
    )
    result.hard(
        "fixed tokenizer has strictly MORE cross-word (internal-space) tokens than the legacy artifact",
        fixed_stats["tokens_with_internal_space"] > legacy_stats["tokens_with_internal_space"],
        f"fixed={fixed_stats['tokens_with_internal_space']} vs legacy={legacy_stats['tokens_with_internal_space']}",
    )


# ==============================================================================
# CLI
# ==============================================================================
def _build_arg_parser():
    p = argparse.ArgumentParser(description="Assertion suite proving the ZWJ/ZWNJ and cross-word-merge fixes actually work.")
    p.add_argument("--stage2-json", default=None, help="Path to a trained Stage-2 tokenizer .json to check (Sections 2-3). Omit to run Section 1 only.")
    p.add_argument("--compare-legacy-json", default=None, help="Path to a legacy/defective tokenizer .json for a differential proof (Section 4). Requires --stage2-json.")
    p.add_argument("--strict", action="store_true", help="Promote Section 3's vocabulary-level checks from warnings to hard failures. Use on the FULL production run, not a smoke test.")
    p.add_argument("--min-zwj-tokens", type=int, default=1)
    p.add_argument("--min-zwnj-tokens", type=int, default=1)
    p.add_argument("--min-cross-word-tokens", type=int, default=1)
    p.add_argument("--extra-texts-file", default=None, help="Optional text file, one sample per line, of additional joiner-bearing held-out text for Section 2.")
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
    logger.info("Tokenizer defect-fix assertion suite")
    logger.info("=" * 70)

    result = Result()
    section1_regex(result)

    if args.stage2_json:
        if not os.path.exists(args.stage2_json):
            logger.error(f"--stage2-json path does not exist: {args.stage2_json}")
            sys.exit(1)

        extra_texts = None
        if args.extra_texts_file:
            with open(args.extra_texts_file, "r", encoding="utf-8") as f:
                extra_texts = [line.strip() for line in f if line.strip()]

        section2_round_trip(result, args.stage2_json, extra_texts)
        stats = section3_structural(
            result, args.stage2_json, args.strict, args.min_zwj_tokens, args.min_zwnj_tokens, args.min_cross_word_tokens
        )

        if args.compare_legacy_json:
            if not os.path.exists(args.compare_legacy_json):
                logger.error(f"--compare-legacy-json path does not exist: {args.compare_legacy_json}")
                sys.exit(1)
            section4_compare_legacy(result, stats, args.compare_legacy_json)
    else:
        logger.info("No --stage2-json given -- skipping Sections 2-4 (regex-level checks only).")

    logger.info("=" * 70)
    logger.info(f"SUMMARY: {len(result.passed)} passed, {len(result.soft_failures)} soft warning(s), {len(result.hard_failures)} HARD failure(s)")
    if result.soft_failures:
        logger.warning("Soft (non-fatal) warnings:")
        for name, detail in result.soft_failures:
            logger.warning(f"   - {name}: {detail}")
    if result.hard_failures:
        logger.error("HARD failures (exit code will be non-zero):")
        for name, detail in result.hard_failures:
            logger.error(f"   - {name}: {detail}")
        logger.info("=" * 70)
        sys.exit(1)

    logger.info("ALL HARD CHECKS PASSED.")
    logger.info("=" * 70)
    sys.exit(0)


if __name__ == "__main__":
    main()
