#!/usr/bin/env python3
# ==============================================================================
# SUTRADHAR AI, SuperBPE-IST Tokenizer Training (v4, WSDM Sprint, defects fixed)
# ==============================================================================
# Produces: <output-dir>/<tag>_stage1.json, <output-dir>/<tag>_stage2.json
# Requires: combined_for_tokenizer.jsonl (from preprocessing.py)
#
# THIS FILE FIXES TWO CONFIRMED DEFECTS IN THE PRIOR PRODUCTION RUN
# (see Report/Research/WSDM_Tokenizer/TOKENIZER_DOSSIER.md F1/F6 and
#  memory note sutradhar-training-defects.md #3, #7b):
#
#   defect 1, ZWJ/ZWNJ silently deleted.
#     The old SCRIPT_PATTERN = r"(\p{Devanagari}+|\p{Gurmukhi}+|\p{Latin}+|
#     \p{Nd}+|[^\s\w]+)" never matches U+200D (ZWJ) or U+200C (ZWNJ), because
#     in the `regex` module both characters match `\w` (verified by execution:
#     regex.match(r'\w', '‍') -> True), so they fail every alternative,
#     `findall()` drops them, and `" ".join(tokens)` in prepare_ist_corpus()
#     replaces the dropped joiner with a space, splitting one conjunct word
#     into two ('क्ष‍त्र' -> 'क्ष त्र'). Confirmed: the 32k vocab this
#     produced contained 0 tokens with ZWJ and 0 with ZWNJ.
#     fix: --joiner-handling preserve (default) makes the joiner part of the
#     character class for its OWN script run: [\p{Devanagari}‌‍]+
#     and the Gurmukhi equivalent. Design choices, reasoned out and recorded:
#       - The run must START with a real script character (not a bare
#         joiner), so an orphaned ZWJ with no Devanagari/Gurmukhi context
#         (e.g. between two Latin letters) is never misclassified as a
#         Devanagari/Gurmukhi token, verified by execution this would
#         otherwise happen with a naive `[\p{Devanagari}‌‍]+`.
#       - Latin is left unchanged (no joiner binding). ZWJ/ZWNJ are
#         script-dependent conjunct-formation controls in Brahmic scripts;
#         they do not control ligature formation in the Latin text found in
#         this Hindi/Punjabi/Hinglish corpus, so binding them there would
#         just mask the same orphaned-joiner problem for the wrong script.
#       - A joiner sitting between a script run and a *different* script
#         (e.g. Devanagari + ZWJ + Latin) binds to the PRECEDING script run
#         and is dropped from consideration for the following one. This is
#         the natural reading of "the joiner belongs to the conjunct it was
#         written for" and keeps the regex a simple, auditable one-liner.
#     --joiner-handling delete reproduces the ORIGINAL defective pattern
#     verbatim. It exists only so ablation A1 can measure the negative
#     result against a real, faithful reconstruction of the bug, never use
#     it for a tokenizer you intend to ship.
#
#   defect 2, Stage 2 forms zero cross-word "superwords".
#     The old code used pre_tokenizers.Metaspace(replacement=" ",
#     prepend_scheme="always") and left `split` at its library default,
#     which is True. That hard-segments on the replacement space BEFORE BPE
#     ever runs, so no merge can cross a word boundary. Confirmed: of 32,000
#     tokens, 0 contained an internal space; of 30,067 merge rules, 0 had a
#     right-hand side beginning with a space. Stage 2 fertility (1.1509) was
#     even WORSE than Stage 1 (1.1249), Stage 2 bought nothing.
#     fix: --stage2-split (BooleanOptionalAction, default False i.e.
#     `--no-stage2-split`) passes split=False to Metaspace, which is verified
#     (by empirical training on a toy corpus, not just inspection) to let
#     merges cross word boundaries. `--stage2-split` (the flag WITHOUT the
#     `no-` prefix) reproduces the original defective behaviour for ablation
#     A2 only.
#
#   A further issue, found while verifying the above and easy to
#   reintroduce by accident:
#     tokenizers' Metaspace pre-tokenizer only ever replaces the literal
#     U+0020 space character, not all whitespace, despite its docstring.
#     `Tokenizer.train(files=[...])` feeds each line WITH its trailing '\n'
#     straight into the pre-tokenizer, so with split=False a token like
#     ' hoon\n' or even ' main hoon aur tu hai\n' (spanning multiple lines,
#     i.e. multiple sentences) can end up in the vocab, confirmed by
#     execution on a toy corpus. fix: this file always trains via
#     `train_from_iterator()` over lines that have been `.strip()`-ed of
#     their trailing newline (see `line_iterator()`), so no '\n' character
#     ever reaches the pre-tokenizer and cross-word merges can only span
#     words within one IST-tokenized sentence, never across sentences.
#
#   ALSO FIXED: no `decoder` was ever set to match the Stage-2 `Metaspace`
#   pre_tokenizer, so `tokenizer.decode()` just concatenated raw token
#   strings and produced doubled spaces (confirmed: 'main hoon' decoded back
#   as 'main  hoon'). This silently broke any round-trip integrity check.
#   fix: `tokenizer.decoder = decoders.Metaspace(...)` with matching args.
#
# ADDITIONAL KNOBS ADDED FOR THE ABLATION GRID (see HANDBOOK.md), most
# of these make an ablation axis a CLI flag instead of a hand-edited
# constant WITHOUT changing default/production behaviour. --unk-mode is the
# one exception: its default was deliberately changed (21 Aug 2026,
# see HANDBOOK.md for the full reasoning) from
# the original design's "unk" to "byte_fallback", so what ships now differs
# from what the historical artifact used:
#   --vocab-size          (A3: 8000 / 16000 / 32000 / 48000; default 32000)
#   --stage1-ratio         (A4: 0.5 / 0.6 / 0.7 / 0.8 / 1.0; default 0.70.
#                            1.0 means "no Stage 2", Stage 1 IS the final
#                            tokenizer, trained straight to --vocab-size)
#   --unk-mode {unk,byte_fallback}  (A5: DEFAULT CHANGED to "byte_fallback"
#                           , a GPT-2/Llama style byte-level BPE with NO
#                            <unk> token at all, every byte representable
#                            by construction (verified: encoding a
#                            character never seen in training produces no
#                            <unk>). "unk" (the original design) is kept as
#                            the A5 ablation cell so the paper can quantify
#                            the difference rather than just assert it.)
#   --normalization {nfkc,nfc,none}  (A6: default "nfkc", matches original.
#                            Verified by execution: NFC and NFKC both leave
#                            U+200C/U+200D untouched, so this axis is safe to
#                            cross with --joiner-handling.)
#   --max-lines            (smoke-test / ablation corpus-slice cap; caps how
#                            many lines of the INPUT jsonl are read in Step 1.
#                            Omit for the real full-corpus run.)
#
# Run via tmux on the GPU node (this stage is CPU/Rust-only, see HANDBOOK.md
# for which phases actually need the GPU; this one does not):
#   tmux new -s tokenizer
#   python hf_tokenizer.py --input ../combined_for_tokenizer.jsonl --output-dir . --tag sutradhar_v4
# ==============================================================================

import argparse
import json
import logging
import os
import shutil
import sys
import time

import regex as re
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_utils as stu  # noqa: E402  (shared, additive-only instrumentation helpers)

logger = logging.getLogger("hf_tokenizer")

ZWJ = "‍"
ZWNJ = "‌"
JOINERS = ZWJ + ZWNJ

DEFAULT_SPECIAL_TOKENS = ["<unk>", "<|begin_of_text|>", "<|end_of_text|>", "<|pad|>"]

# ==============================================================================
# SCRIPT-DETECTION REGEX, the site of Defect 1
# ==============================================================================

# The historical, DEFECTIVE pattern. Kept verbatim (not "equivalent", literally
# the same string that shipped) so ablation A1's "delete" cell is a faithful
# reconstruction of the bug, not an approximation of it.
_LEGACY_DEFECTIVE_PATTERN = r"(\p{Devanagari}+|\p{Gurmukhi}+|\p{Latin}+|\p{Nd}+|[^\s\w]+)"

# The fixed pattern. Joiners are folded into the character class of their own
# script run; see the fix comment at the top of this file for the reasoning.
_FIXED_PRESERVING_PATTERN = (
    r"(\p{Devanagari}[\p{Devanagari}" + JOINERS + r"]*"
    r"|\p{Gurmukhi}[\p{Gurmukhi}" + JOINERS + r"]*"
    r"|\p{Latin}+"
    r"|\p{Nd}+"
    r"|[^\s\w]+)"
)


def build_script_pattern(joiner_handling: str = "preserve") -> "re.Pattern":
    """Return the compiled IST script-detection regex.

    joiner_handling="preserve" (default, the FIX) keeps ZWJ/ZWNJ attached to
    their Devanagari/Gurmukhi run. joiner_handling="delete" reproduces the
    original defective pattern verbatim, for ablation A1 ONLY.
    """
    if joiner_handling == "preserve":
        pattern = _FIXED_PRESERVING_PATTERN
    elif joiner_handling == "delete":
        pattern = _LEGACY_DEFECTIVE_PATTERN
    else:
        raise ValueError(f"joiner_handling must be 'preserve' or 'delete', got {joiner_handling!r}")
    return re.compile(pattern, flags=re.UNICODE)


# ==============================================================================
# 1. Indic-Aware Sentence Splitter (unchanged from the original, not defective)
# ==============================================================================
def indic_sent_tokenize(text):
    """
    Split on Devanagari purna viram (।), question marks, exclamation marks,
    and full stops followed by whitespace.
    """
    sentences = re.split(r"(?<=[।?!\.])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


# ==============================================================================
# STEP 1: IST PRE-TOKENIZATION
# ==============================================================================
def prepare_ist_corpus(jsonl_path, out_path, joiner_handling="preserve", max_lines=None, skip_if_exists=True):
    """Reads {"text": ...} JSONL, sentence-splits, applies the IST script
    pattern, writes one space-joined "word list" per output line.

    Returns a stats dict (lines_in, lines_out, sentences skipped, and joiner
    counts on the OUTPUT so a caller can sanity-check the fix without a
    separate pass).

    CHECKPOINT/RESUME: if `skip_if_exists` (default True) and `out_path`
    already exists with non-zero size, this step is skipped and a cheap
    stats-only pass re-derives the joiner counts by scanning the existing
    OUTPUT file (fast: no regex, just substring counts) rather than
    reprocessing the raw input. `lines_in` is not recoverable without
    reprocessing and is reported as None in that case. Delete the output
    file to force a full re-run of this step.
    """
    logger.info(f"Step 1: IST Pre-tokenization (joiner_handling={joiner_handling})...")

    if skip_if_exists and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        logger.info(f"   Skipping -- {out_path} already exists (delete it to force a re-run of this step).")
        lines_out = 0
        zwj_out = 0
        zwnj_out = 0
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    lines_out += 1
                    zwj_out += line.count(ZWJ)
                    zwnj_out += line.count(ZWNJ)
        return {"lines_in": None, "lines_out": lines_out, "zwj_in_output": zwj_out, "zwnj_in_output": zwnj_out, "skipped": True}

    if not os.path.exists(jsonl_path):
        logger.error(f"Input not found: {jsonl_path}")
        sys.exit(1)

    pattern = build_script_pattern(joiner_handling)

    lines_in = 0
    lines_out = 0
    zwj_out = 0
    zwnj_out = 0

    with open(jsonl_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
        for i, line in enumerate(f_in):
            if max_lines is not None and lines_in >= max_lines:
                break
            try:
                data = json.loads(line)
                text = data.get("text", "").strip()
                if not text:
                    continue
                lines_in += 1

                sentences = indic_sent_tokenize(text)

                for sent in sentences:
                    tokens = [t for t in pattern.findall(sent) if not t.isspace()]
                    if tokens:
                        out_line = " ".join(tokens)
                        f_out.write(out_line + "\n")
                        lines_out += 1
                        zwj_out += out_line.count(ZWJ)
                        zwnj_out += out_line.count(ZWNJ)

            except json.JSONDecodeError:
                continue

    logger.info(f"   IST pre-tokenized: {lines_in:,} input lines -> {lines_out:,} sentences")
    logger.info(f"   ZWJ occurrences surviving into output: {zwj_out:,}")
    logger.info(f"   ZWNJ occurrences surviving into output: {zwnj_out:,}")
    return {
        "lines_in": lines_in,
        "lines_out": lines_out,
        "zwj_in_output": zwj_out,
        "zwnj_in_output": zwnj_out,
        "skipped": False,
    }


# ==============================================================================
# SHARED HELPERS
# ==============================================================================
def line_iterator(path, max_lines=None):
    """Yield stripped, non-empty lines from `path`.

    Deliberately used with `train_from_iterator()` instead of
    `Tokenizer.train(files=[path])`, see the trailing-newline note at the top
    of this file. Feeding `Tokenizer.train()` a raw file lets a trailing
    '\\n' (which Metaspace does NOT treat as whitespace, verified by
    execution) leak into merges, and, worse, with split=False lets merges
    span across separate lines/sentences. Stripping here means no '\\n'
    character ever reaches the pre-tokenizer, so a cross-word merge can only
    happen WITHIN one IST-tokenized sentence.
    """
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if max_lines is not None and n >= max_lines:
                return
            line = line.strip()
            if line:
                n += 1
                yield line


def jsonl_text_iterator(path, max_lines=None, field="text", lang_field="lang",
                        prefix_lang_tag=False):
    """Yield the TEXT of each {"text": ..., "lang": ...} record, not the raw line.

    WHY THIS EXISTS. Steps 5 and 6 used to be handed line_iterator(), which
    yields each line of the .jsonl verbatim. The lines look like

        {"text": "...", "lang": "hi", "source": "hindi"}

    so every count those steps produced included the JSON scaffolding: exactly
    5 extra whitespace-delimited "words" per line and about 29 extra tokens per
    line of braces, quotes and field names. That is why one and the same
    tokenizer reported tokens_per_word 1.6997 in the manifest while
    measure_fertility.py, which reads the "text" field properly, reported
    1.2226 on the same held-out file. Step 1 was always correct; it has parsed
    the JSON since the beginning. Only these two telemetry passes were wrong.

    Verified against balanced_ablation_stats.json: contaminated train words
    152,787,228 minus 5 per line over 3,109,124 lines leaves 137,241,608, and
    144,428,801 - 137,241,608 = 7,187,193, exactly the held-out word count
    measure_fertility.py independently reports.

    prefix_lang_tag exists because analyze_held_out_vocabulary() buckets
    per-language fertility with _LANG_TAG_RE, which expects a leading "<hi> ".
    A raw JSON line never starts with that, so fertility_by_language_tag came
    out as a single "untagged" bucket and per-language fertility was in effect
    never measured. Passing prefix_lang_tag=True restores it from the record's
    own lang field.
    """
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if max_lines is not None and n >= max_lines:
                return
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except (ValueError, TypeError):
                continue
            text = (rec.get(field) or "").strip()
            if not text:
                continue
            n += 1
            if prefix_lang_tag:
                lang = (rec.get(lang_field) or "unk").strip()
                yield f"<{lang}> {text}"
            else:
                yield text


def build_normalizer(mode: str):
    """mode in {"nfkc", "nfc", "none"}. Returns a tokenizers normalizer or
    None. Verified by execution: both NFC and NFKC leave U+200C (ZWNJ) and
    U+200D (ZWJ) untouched, so any of these three is safe to combine with
    --joiner-handling preserve.
    """
    if mode == "nfkc":
        return normalizers.NFKC()
    if mode == "nfc":
        return normalizers.NFC()
    if mode == "none":
        return None
    raise ValueError(f"normalization must be one of nfkc/nfc/none, got {mode!r}")


def _special_tokens_for(unk_mode):
    if unk_mode == "unk":
        return list(DEFAULT_SPECIAL_TOKENS)
    if unk_mode == "byte_fallback":
        # Byte-level BPE never needs <unk>: every byte is representable by
        # construction (verified: encoding a character absent from training
        # data produces no <unk>, only byte tokens).
        return [t for t in DEFAULT_SPECIAL_TOKENS if t != "<unk>"]
    raise ValueError(f"unk_mode must be 'unk' or 'byte_fallback', got {unk_mode!r}")


# ==============================================================================
# STEP 2: STAGE 1, Within-Word BPE
# ==============================================================================
def train_stage1_bpe(
    corpus_file,
    model_path,
    vocab_size=32_000,
    stage1_ratio=0.70,
    normalization="nfkc",
    unk_mode="byte_fallback",
    max_lines=None,
    skip_if_exists=True,
):
    vocab_target = vocab_size if stage1_ratio >= 1.0 else int(vocab_size * stage1_ratio)
    logger.info(
        f"Step 2: Stage 1 BPE (within-word), target vocab = {vocab_target:,} "
        f"(unk_mode={unk_mode}, normalization={normalization})"
    )

    # CHECKPOINT/RESUME: BPE training itself cannot be resumed mid-training
    # (the tokenizers library trains to completion in one call, with no
    # partial-save API) -- but if an earlier run already produced this exact
    # model file, there is no reason to burn CPU time training it again.
    if skip_if_exists and os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        logger.info(f"   Skipping -- {model_path} already exists (delete it to force a re-run of this step).")
        return Tokenizer.from_file(model_path)

    special_tokens = _special_tokens_for(unk_mode)

    if unk_mode == "unk":
        tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        initial_alphabet = None
    else:  # byte_fallback
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tokenizer.decoder = decoders.ByteLevel()
        initial_alphabet = pre_tokenizers.ByteLevel.alphabet()

    normalizer = build_normalizer(normalization)
    if normalizer is not None:
        tokenizer.normalizer = normalizer

    trainer_kwargs = dict(vocab_size=vocab_target, special_tokens=special_tokens, show_progress=True)
    if initial_alphabet is not None:
        trainer_kwargs["initial_alphabet"] = initial_alphabet
    trainer = trainers.BpeTrainer(**trainer_kwargs)

    tokenizer.train_from_iterator(line_iterator(corpus_file, max_lines), trainer)
    tokenizer.save(model_path)
    logger.info(f"   Stage 1 saved: {model_path}")
    return tokenizer


# ==============================================================================
# STEP 3: PREPARE STAGE 2 INPUT
# ==============================================================================
def prepare_stage2_input(stage1_model_path, corpus_file, out_file, max_lines=None,
                         skip_if_exists=True, chunk_tokens=8, input_mode="decoded_spaced"):
    """Re-encode the IST corpus with the Stage-1 model to produce Stage-2 input.

    MEMORY FIX (chunk_tokens): with stage2_split=False the Stage-2 pre-tokenizer
    does NOT segment on whitespace, so BPE treats each *line* of this file as a
    single "word". Writing one whole sentence per line therefore hands the
    trainer millions of very long, almost entirely unique symbol chains, and
    `tokenizers` holds all of them in memory at once. On a 3.1M-line corpus
    (8.09M sentences) that was killed by the OOM reaper partway through
    "Tokenize words".

    Emitting fixed windows of `chunk_tokens` Stage-1 tokens per line bounds the
    length of every "word" and, more importantly, makes them repeat: common
    phrases collapse to the same chunk, so the number of UNIQUE words the
    trainer must track drops sharply. Cross-word merges still form freely
    inside a window, which is all a superword needs (a superword spans a few
    words, never a whole sentence).

    chunk_tokens=0 restores the original one-sentence-per-line behaviour.

    input_mode -- WHAT text Stage 2 actually sees. This matters enormously and the
    original default was broken under byte-level encoding:

      "token_strings"  (the original) writes Stage-1's TOKEN STRINGS verbatim. Under
          unk_mode=byte_fallback those strings are already ByteLevel-remapped, e.g.
          'क' is stored as 'à¤ķ'. Stage 2 then applies ByteLevel remapping a SECOND
          time, so its vocabulary is built over doubly-remapped text. At encode time
          raw text is remapped only once, nothing matches, and the tokenizer collapses
          to near byte-per-token output. Measured consequence on the real corpus:
          2.2426 tokens/char, i.e. MORE tokens than characters, and 12.39 tokens/word.
          Kept selectable only so the defect can be reproduced as an ablation cell.

      "decoded_spaced" (new default) decodes each Stage-1 token back to real characters
          and joins them with a space, so Stage 2 sees genuine text while still seeing
          where Stage 1 placed its boundaries. Merges are learned over real characters,
          so they apply to raw text at encode time.

      "raw" decodes and concatenates, so Stage 2 sees the original text with no Stage-1
          boundary information. This is closest to how SuperBPE actually works (one
          tokenizer, whitespace splitting simply switched off) but discards Stage 1
          entirely.

    Which of the latter two is better is an empirical question on real data, not
    something to settle by argument. Measure both on a slice before committing.
    """
    logger.info(f"Step 3: Tokenizing corpus with Stage 1 for Stage 2 input "
                f"(input_mode={input_mode}"
                + (f", chunk_tokens={chunk_tokens})..." if chunk_tokens else ", whole sentences)..."))
    if input_mode == "token_strings":
        logger.warning("   input_mode=token_strings DOUBLE-ENCODES under byte_fallback "
                       "(measured 2.24 tokens/char on the real corpus). Use it only to "
                       "reproduce the defect deliberately.")

    if skip_if_exists and os.path.exists(out_file) and os.path.getsize(out_file) > 0:
        logger.info(f"   Skipping -- {out_file} already exists (delete it to force a re-run of this step).")
        with open(out_file, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    tokenizer = Tokenizer.from_file(stage1_model_path)

    n_written = 0
    n_sentences = 0
    with open(out_file, "w", encoding="utf-8") as f_out:
        for line in line_iterator(corpus_file, max_lines):
            output = tokenizer.encode(line)
            if input_mode == "token_strings":
                toks = output.tokens
            elif input_mode == "decoded_spaced":
                toks = [tokenizer.decode([i]) for i in output.ids]
            elif input_mode == "raw":
                dec = tokenizer.decode(output.ids)
                toks = dec.split() if dec else []
            else:
                raise ValueError(f"unknown input_mode {input_mode!r}")
            toks = [t for t in toks if t != ""]
            if not toks:
                continue
            n_sentences += 1
            if not chunk_tokens or chunk_tokens <= 0:
                f_out.write(" ".join(toks) + "\n")
                n_written += 1
            else:
                for i in range(0, len(toks), chunk_tokens):
                    f_out.write(" ".join(toks[i:i + chunk_tokens]) + "\n")
                    n_written += 1
    logger.info(f"   Stage 2 input written: {n_written:,} lines "
                f"from {n_sentences:,} sentences"
                + (f" (windows of {chunk_tokens} Stage-1 tokens)" if chunk_tokens else ""))
    return n_written


# ==============================================================================
# STEP 4: STAGE 2, Cross-Word BPE (Superwords)
# ==============================================================================
def _sampled_line_iterator(path, sample_frac=None, seed=42):
    """Yield lines from `path`, optionally keeping only a deterministic
    hash-selected fraction.

    WHY HASH AND NOT "first N lines": the Stage-2 input follows corpus order,
    which follows source order (all Hindi, then Punjabi, then Hinglish). Taking
    a prefix would train Stage 2 on Hindi alone. Hashing each line keeps the
    sample representative of the whole file, and is reproducible across runs.

    WHY SAMPLE AT ALL: the BPE trainer's peak memory scales with the number of
    UNIQUE "words" it must hold. With stage2_split=False each line is one word,
    so 60,671,974 windows meant 31,088,191 unique entries and the run was
    SIGKILLed at 99% against a 120 GiB cgroup cap. Merge statistics for a 32k
    vocabulary converge long before that many distinct windows are needed, so
    sampling costs almost nothing in merge quality and buys linear headroom.
    """
    import hashlib
    if not sample_frac or sample_frac >= 1.0:
        yield from line_iterator(path)
        return
    thresh = int(sample_frac * (10 ** 9))
    kept = seen = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            seen += 1
            h = int(hashlib.md5((str(seed) + line).encode("utf-8")).hexdigest(), 16)
            if (h % (10 ** 9)) < thresh:
                kept += 1
                yield line
    logger.info(f"   Stage-2 sampling: kept {kept:,} of {seen:,} lines "
                f"({100.0 * kept / max(seen, 1):.1f}%, sample_frac={sample_frac}, seed={seed})")


def train_stage2_bpe(
    stage2_input,
    model_path,
    vocab_size=32_000,
    stage2_split=False,
    normalization="nfkc",
    unk_mode="byte_fallback",
    skip_if_exists=True,
    max_token_length=None,
    sample_frac=None,
    sample_seed=42,
):
    logger.info(
        f"Step 4: Stage 2 BPE (cross-word superwords), target vocab = {vocab_size:,} "
        f"(stage2_split={stage2_split} -- False is the FIX that allows cross-word merges, "
        f"unk_mode={unk_mode}, normalization={normalization})"
    )

    if skip_if_exists and os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        logger.info(f"   Skipping -- {model_path} already exists (delete it to force a re-run of this step).")
        return Tokenizer.from_file(model_path)

    special_tokens = _special_tokens_for(unk_mode)

    if unk_mode == "unk":
        tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement=" ", prepend_scheme="always", split=stage2_split
        )
        # fix (bonus, found during verification): a decoder matching the
        # pre_tokenizer was never set, so decode() concatenated raw token
        # strings and produced doubled spaces (confirmed by execution).
        tokenizer.decoder = decoders.Metaspace(replacement=" ", prepend_scheme="always")
        initial_alphabet = None
    else:  # byte_fallback
        tokenizer = Tokenizer(models.BPE())
        # use_regex is the ByteLevel equivalent of Metaspace's `split`:
        # use_regex=True hard-segments on the GPT-2 whitespace regex before
        # BPE runs (matches the legacy split=True behaviour, no cross-word
        # merges possible); use_regex=False disables that segmentation, so
        # merges CAN cross word boundaries (the fix, matches split=False).
        # We simply reuse the stage2_split flag directly as use_regex.
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=stage2_split)
        tokenizer.decoder = decoders.ByteLevel()
        initial_alphabet = pre_tokenizers.ByteLevel.alphabet()

    normalizer = build_normalizer(normalization)
    if normalizer is not None:
        tokenizer.normalizer = normalizer

    trainer_kwargs = dict(vocab_size=vocab_size, special_tokens=special_tokens, show_progress=True)
    if initial_alphabet is not None:
        trainer_kwargs["initial_alphabet"] = initial_alphabet
    if max_token_length:
        # Hard ceiling on how long a learned token may get. Two jobs: it caps
        # the trainer's memory, and it prevents the degenerate
        # whole-sentence-as-one-token merges that stage2_split=False otherwise
        # permits on a repetitive corpus.
        trainer_kwargs["max_token_length"] = max_token_length
        logger.info(f"   max_token_length = {max_token_length} (caps merge length and memory)")
    trainer = trainers.BpeTrainer(**trainer_kwargs)

    if sample_frac and sample_frac < 1.0:
        logger.info(f"   sample_frac = {sample_frac} (hash-sampled subset of the Stage-2 input, "
                    f"to stay under the container memory cap)")
    tokenizer.train_from_iterator(
        _sampled_line_iterator(stage2_input, sample_frac, sample_seed), trainer)
    tokenizer.save(model_path)
    logger.info(f"   Stage 2 saved: {model_path}")
    return tokenizer


def _gpt2_bytes_to_unicode():
    """The standard GPT-2/RoBERTa byte<->unicode table. Verified by execution
    to match `tokenizers.pre_tokenizers.ByteLevel.alphabet()` exactly (same
    256-character set). Needed because a `--unk-mode byte_fallback` vocab
    NEVER contains a literal ZWJ/ZWNJ/space character, ByteLevel remaps
    every raw byte (including plain ASCII) into this alternate unicode range
    before it ever reaches the BPE model, so a naive substring search for
    U+200D/U+200C/U+0020 in the vocab will always report zero, REGARDLESS of
    whether joiners/cross-word merges are actually present. This is a
    measurement-domain issue, not evidence of a bug, verified directly:
    round_trip_integrity() on a byte_fallback tokenizer still reports
    genuine joiner preservation via real encode/decode, even though
    structural_stats()'s vocab search alone would misleadingly read as zero
    without this remapping.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = _gpt2_bytes_to_unicode()
_BYTE_MAPPED_ZWJ = "".join(_B2U[b] for b in ZWJ.encode("utf-8"))
_BYTE_MAPPED_ZWNJ = "".join(_B2U[b] for b in ZWNJ.encode("utf-8"))
_BYTE_MAPPED_SPACE = _B2U[0x20]  # 'Ġ'


# ==============================================================================
# STRUCTURAL SELF-CHECK (cheap, always available, full assertions live in
# verify_tokenizer.py; this is just what run_pipeline() logs at the end)
# ==============================================================================
def structural_stats(model_path):
    """Load a saved tokenizer .json and compute the structural facts that
    prove (or disprove) the two defect fixes, without needing any held-out
    text. Pure vocabulary/merge-table inspection.

    Automatically detects a ByteLevel (--unk-mode byte_fallback) pre_tokenizer
    from the saved JSON and searches for the byte-remapped representations of
    ZWJ/ZWNJ/space instead of the literal characters (see
    `_gpt2_bytes_to_unicode()` above for why this is necessary).
    """
    with open(model_path, "r", encoding="utf-8") as f:
        d = json.load(f)

    vocab = d.get("model", {}).get("vocab", {})
    merges_raw = d.get("model", {}).get("merges", [])
    pretok_type = (d.get("pre_tokenizer") or {}).get("type", "")
    is_byte_level = pretok_type == "ByteLevel"

    zwj_needle = _BYTE_MAPPED_ZWJ if is_byte_level else ZWJ
    zwnj_needle = _BYTE_MAPPED_ZWNJ if is_byte_level else ZWNJ
    space_needle = _BYTE_MAPPED_SPACE if is_byte_level else " "

    def merge_rhs(m):
        # merges are stored either as "a b" strings or [a, b] pairs
        # depending on tokenizers version.
        if isinstance(m, str):
            parts = m.split(" ", 1)
            return parts[1] if len(parts) == 2 else ""
        if isinstance(m, (list, tuple)) and len(m) == 2:
            return m[1]
        return ""

    n_tokens = len(vocab)
    n_zwj = sum(1 for t in vocab if zwj_needle in t)
    n_zwnj = sum(1 for t in vocab if zwnj_needle in t)
    n_starts_with_space = sum(1 for t in vocab if t.startswith(space_needle))
    n_internal_space = sum(1 for t in vocab if space_needle in t.lstrip(space_needle))
    n_merges = len(merges_raw)
    n_merges_cross_boundary = sum(1 for m in merges_raw if merge_rhs(m).startswith(space_needle))
    has_unk = "<unk>" in vocab

    # TOKEN-LENGTH HISTOGRAM AND LONGEST TOKENS -- a cheap, pure vocabulary-
    # level check (no encoding pass needed) that surfaces the "degenerate
    # whole-sentence token" risk flagged for --stage2-split=False: if
    # cross-word merging runs away, a handful of vocab entries can end up
    # spanning an entire sentence rather than a genuine "superword". This
    # makes that failure mode VISIBLE in the stats rather than requiring a
    # manual look at the vocab file.
    token_lengths = sorted(((len(t), t) for t in vocab), reverse=True)
    length_histogram = {}
    for length, _ in token_lengths:
        bucket = f"{length}" if length < 20 else "20+"
        length_histogram[bucket] = length_histogram.get(bucket, 0) + 1
    longest_tokens = [{"token": t, "length_chars": length} for length, t in token_lengths[:20]]

    # TOKENS BY DOMINANT SCRIPT -- pure-Devanagari / pure-Gurmukhi /
    # pure-Latin / mixed, using the same script-counting helper
    # preprocessing.py's telemetry uses (stats_utils), so results are
    # directly comparable across the two scripts' stats.
    pure_devanagari = pure_gurmukhi = pure_latin = mixed_or_other = 0
    for t in vocab:
        dist = stu.count_script_distribution(t)
        n_dev, n_gur, n_lat = dist["devanagari"], dist["gurmukhi"], dist["latin"]
        non_zero_scripts = sum(1 for x in (n_dev, n_gur, n_lat) if x > 0)
        if non_zero_scripts == 1 and n_dev > 0:
            pure_devanagari += 1
        elif non_zero_scripts == 1 and n_gur > 0:
            pure_gurmukhi += 1
        elif non_zero_scripts == 1 and n_lat > 0:
            pure_latin += 1
        else:
            mixed_or_other += 1

    return {
        "vocab_size": n_tokens,
        "is_byte_level_vocab": is_byte_level,
        "tokens_with_zwj": n_zwj,
        "tokens_with_zwnj": n_zwnj,
        "tokens_starting_with_space": n_starts_with_space,
        "tokens_with_internal_space": n_internal_space,
        "merge_count": n_merges,
        "merges_crossing_word_boundary": n_merges_cross_boundary,
        "has_unk_token": has_unk,
        "token_length_histogram_chars": length_histogram,
        "longest_tokens": longest_tokens,
        "tokens_by_dominant_script": {
            "pure_devanagari": pure_devanagari, "pure_gurmukhi": pure_gurmukhi,
            "pure_latin": pure_latin, "mixed_or_other": mixed_or_other,
        },
    }


# ==============================================================================
# TOTAL TOKEN COUNT ON THE TRAINING CORPUS. An explicit, separately timed,
# skippable step, not silently folded into
# training: encoding the whole training corpus with the FINAL tokenizer is
# a genuine additional pass over that corpus (BPE training itself does not
# expose a running token-count as a byproduct), so per the "no silent
# second pass" instrumentation rule, this is its own named function with
# its own wall-clock, controllable via --no-count-training-tokens.
# Encoding (Rust-backed) is dramatically faster than training itself, so
# this is expected to be a small addition to total wall-clock -- exact
# throughput on the real corpus is unmeasured; see HANDBOOK.md TODO.
# ==============================================================================
def count_training_tokens_over_corpus(tokenizer, corpus_file, max_lines=None):
    """Encodes every line of `corpus_file` with the already-trained
    `tokenizer` and returns total tokens/words/chars/lines.

    Iterates jsonl_text_iterator(), NOT line_iterator(). It used to use the
    latter, which yields raw .jsonl lines, so the JSON scaffolding was counted
    as corpus content and inflated every figure here by 5 words and about 29
    tokens per line. See jsonl_text_iterator's docstring for the full audit.
    """
    total_tokens = 0
    total_words = 0
    total_chars = 0
    total_lines = 0
    for line in jsonl_text_iterator(corpus_file, max_lines):
        total_lines += 1
        total_chars += len(line)
        total_words += len(line.split())
        total_tokens += len(tokenizer.encode(line).tokens)
    return {
        "lines": total_lines,
        "words": total_words,
        "chars": total_chars,
        "total_tokens": total_tokens,
        "tokens_per_word": (total_tokens / total_words) if total_words else None,
        "tokens_per_char": (total_tokens / total_chars) if total_chars else None,
    }


# ==============================================================================
# HELD-OUT VOCABULARY ANALYSIS. The per-run latent features:
# per-language fertility, vocabulary coverage (how many words need 1 vs 2
# vs 3+ tokens), a Zipf/coverage curve, top-N most frequent tokens, and
# OOV/unknown-byte rate. All computed from ONE pass over a bounded
# HELD-OUT sample (a few percent of the corpus, per Phase 4's split) --
# never the full training corpus, so this stays cheap regardless of full
# corpus size.
# ==============================================================================
_LANG_TAG_RE = re.compile(r"^<([a-zA-Z]+)>\s*")


def analyze_held_out_vocabulary(tokenizer, heldout_lines, top_n=50, unk_token="<unk>"):
    """`heldout_lines` is an iterable of raw text lines (e.g. from
    line_iterator() over combined_heldout.jsonl's decoded text, or any
    text source) -- each line may optionally start with a `<lang>` tag
    (combine_all()'s own convention), which is stripped and used to bucket
    per-language fertility.
    """
    token_freq = {}
    word_token_counts = []  # how many tokens each individual word turned into
    total_tokens = 0
    total_words = 0
    total_chars = 0
    unk_count = 0
    per_lang = {}  # lang -> {"tokens": int, "words": int}

    for line in heldout_lines:
        line = line.strip()
        if not line:
            continue
        lang_match = _LANG_TAG_RE.match(line)
        lang = lang_match.group(1) if lang_match else "untagged"
        text = line[lang_match.end():] if lang_match else line

        total_chars += len(text)
        words = text.split()
        total_words += len(words)

        enc_tokens = tokenizer.encode(text).tokens
        total_tokens += len(enc_tokens)
        unk_count += sum(1 for t in enc_tokens if t == unk_token)
        for t in enc_tokens:
            token_freq[t] = token_freq.get(t, 0) + 1

        lang_stats = per_lang.setdefault(lang, {"tokens": 0, "words": 0})
        lang_stats["tokens"] += len(enc_tokens)
        lang_stats["words"] += len(words)

        # Per-WORD token count, for the "how many words need 1 vs 2 vs 3+
        # tokens" coverage histogram -- encode each word individually.
        # This is an approximation (a word encoded in isolation can split
        # slightly differently than the same word encoded in context,
        # since BPE merges are context-sensitive at word boundaries for a
        # cross-word/superword-capable tokenizer) but is the standard,
        # cheap way this statistic is computed in tokenizer papers, and is
        # exact for any tokenizer where cross-word merging is disabled.
        for w in words:
            word_token_counts.append(len(tokenizer.encode(w).tokens))

    fertility_by_lang = {
        lang: (s["tokens"] / s["words"] if s["words"] else None) for lang, s in per_lang.items()
    }

    coverage_histogram = {"1_token": 0, "2_tokens": 0, "3_tokens": 0, "4plus_tokens": 0}
    for n in word_token_counts:
        if n <= 1:
            coverage_histogram["1_token"] += 1
        elif n == 2:
            coverage_histogram["2_tokens"] += 1
        elif n == 3:
            coverage_histogram["3_tokens"] += 1
        else:
            coverage_histogram["4plus_tokens"] += 1

    # ZIPF / COVERAGE CURVE: what fraction of held-out TOKEN OCCURRENCES
    # (not vocab entries) is covered by the top-K most frequent tokens
    # actually observed, at a handful of representative K values.
    sorted_freqs = sorted(token_freq.values(), reverse=True)
    cumulative = []
    running = 0
    for f in sorted_freqs:
        running += f
        cumulative.append(running)
    coverage_curve = {}
    for k in (10, 50, 100, 500, 1000, 5000):
        if k <= len(cumulative):
            coverage_curve[f"top_{k}"] = cumulative[k - 1] / total_tokens if total_tokens else None

    top_tokens = sorted(token_freq.items(), key=lambda kv: kv[1], reverse=True)[:top_n]

    return {
        "total_tokens": total_tokens,
        "total_words": total_words,
        "total_chars": total_chars,
        "fertility_overall": (total_tokens / total_words) if total_words else None,
        "unk_count": unk_count,
        "unk_rate": (unk_count / total_tokens) if total_tokens else None,
        "fertility_by_language_tag": fertility_by_lang,
        "word_coverage_histogram": coverage_histogram,
        "zipf_coverage_curve": coverage_curve,
        "top_n_frequent_tokens": [{"token": t, "count": c} for t, c in top_tokens],
        "distinct_tokens_observed": len(token_freq),
    }


# ==============================================================================
# ROUND-TRIP INTEGRITY (shared by verify_tokenizer.py and ablation_runner.py)
# ==============================================================================
_BUILTIN_JOINER_SAMPLES = [
    "क्ष" + ZWJ + "त्र",
    "क्ष" + ZWNJ + "त्र",
    "स" + ZWJ + "त्य",
    "ਸ" + ZWJ + "ਤ",
    "देश" + ZWJ + "प्रेम",
    "अर्ध" + ZWNJ + "चंद्र",
]


def round_trip_integrity(tokenizer, texts=None):
    """decode(encode(text)) == normalize(text) for each text. Returns
    (rate, n_checked, failures, skipped_oov) where failures is a list of
    (original, normalized_expected, got) for anything that didn't round-trip,
    and skipped_oov is a list of (original, expected, got, tokens) for
    samples that could not meaningfully test anything (see below). `rate`
    is `None` if every sample was skipped as OOV (nothing to measure), not
    0.0 -- 0.0 would falsely read as "the fix is broken" when the real
    story is "this corpus/vocab has no coverage of these characters at all".

    We compare against the NORMALIZED original (post the tokenizer's own
    normalizer, e.g. NFKC) rather than the raw original, because a
    normalizer is expected to change some characters (that is its job) -
    the integrity property we actually care about is "nothing is lost or
    corrupted beyond what normalization already changed", and specifically
    that ZWJ/ZWNJ survive.

    OOV HANDLING (found by execution while smoke-testing on a tiny,
    Latin/slang-dominated corpus): if a built-in sample's SCRIPT CHARACTERS
    (e.g. the Devanagari क/ष/त/र in the default samples) never appeared
    anywhere in this particular tokenizer's training data, `unk_mode="unk"`
    collapses the whole word to a run of `<unk>` tokens and `decode()` can
    return an empty string -- confirmed directly: a tiny smoke-corpus
    tokenizer produced `tokens=[' ', '<unk>', '<unk>', '<unk>', '<unk>',
    '<unk>', '<unk>', '<unk>']` and `decode() == ''` for
    'क्ष' + ZWJ + 'त्र'. That is an OUT-OF-VOCABULARY artifact of a narrow
    training corpus, NOT evidence the joiner-preservation fix is broken --
    counting it as a hard failure would be actively misleading on small/
    smoke-test corpora.

    CRITICAL SUBTLETY (also found by execution, and it would have silently
    defeated the whole point of this check if left as a naive "does <unk>
    appear anywhere" test): under `joiner_handling="delete"` (the LEGACY
    defective pattern), the training corpus never sees a ZWJ/ZWNJ character
    EITHER -- Defect 1 deletes it before the tokenizer ever trains. So a
    legacy/defective tokenizer ALSO produces `<unk>` for these samples, but
    for a completely different reason: the base script characters (क, ष,
    त, र) ARE in its vocabulary (deleting a joiner doesn't delete the
    surrounding script), only the JOINER ITSELF is unrepresentable -- which
    is exactly the failure this check exists to catch, not something to
    skip. Naively skipping every sample containing `<unk>` would have
    silently turned the legacy/defective regression-guard test (A1_delete)
    into a false "N/A, inconclusive" pass instead of the hard failure it
    must be -- confirmed by execution before this distinction was added.

    THE FIX: a sample is only OOV-skipped if encoding the SAME text WITH
    ITS JOINERS STRIPPED also produces `<unk>` -- i.e. the base script
    content itself has no vocabulary coverage, independent of the joiner.
    If the joiner-stripped text encodes cleanly but the joiner-bearing
    original doesn't round-trip, that is counted as a real failure.
    """
    if texts is None:
        texts = _BUILTIN_JOINER_SAMPLES

    failures = []
    skipped_oov = []
    n_checked = 0
    for text in texts:
        if not text:
            continue
        if tokenizer.normalizer is not None:
            expected = tokenizer.normalizer.normalize_str(text)
        else:
            expected = text
        enc = tokenizer.encode(text)
        got = tokenizer.decode(enc.ids)

        if "<unk>" in enc.tokens:
            joiner_stripped = text.replace(ZWJ, "").replace(ZWNJ, "")
            base_enc = tokenizer.encode(joiner_stripped)
            base_is_oov = "<unk>" in base_enc.tokens
            if base_is_oov:
                # The base script characters themselves have no vocabulary
                # coverage in this corpus -- genuinely inconclusive, not a
                # joiner-handling failure.
                skipped_oov.append((text, expected, got, enc.tokens))
                continue
            # Otherwise: the base characters ARE representable, so the
            # <unk> here is specifically about the joiner -- fall through
            # and count this as a real round-trip check below.

        n_checked += 1
        # Decoders commonly leave/strip a leading space; compare stripped.
        if got.strip() != expected.strip():
            failures.append((text, expected, got))

    rate = (n_checked - len(failures)) / n_checked if n_checked else None
    return rate, n_checked, failures, skipped_oov


# ==============================================================================
# ORCHESTRATOR, importable by ablation_runner.py, no side effects on import
# ==============================================================================
def run_pipeline(
    input_jsonl,
    output_dir,
    tag,
    vocab_size=32_000,
    stage1_ratio=0.70,
    joiner_handling="preserve",
    stage2_split=False,
    unk_mode="byte_fallback",
    normalization="nfkc",
    max_lines=None,
    skip_if_exists=True,
    count_training_tokens=False,
    heldout_path=None,
    stage2_chunk_tokens=8,
    stage2_max_token_length=None,
    stage2_sample_frac=None,
    stage2_input_mode="decoded_spaced",
):
    """Runs Steps 1-4 end to end and returns a manifest dict with every
    output path, per-step wall-clock seconds, and the structural stats of
    the final tokenizer. Used directly by both the CLI `main()` below and by
    ablation_runner.py (one call per grid cell).

    CHECKPOINT/RESUME: with `skip_if_exists=True` (the default), each of the
    four steps independently skips its own work if its OWN output file
    already exists (see the skip_if_exists docs on each step function). This
    means an interrupted run can simply be re-invoked with the same
    arguments: any step that already finished is skipped in seconds, and
    only the step that was interrupted (plus anything after it) actually
    re-runs. Pass `skip_if_exists=False` (CLI: `--no-skip-if-exists`) to
    force a full, from-scratch re-run.

    `count_training_tokens` (default False) runs an EXPLICIT extra pass
    over `input_jsonl`, encoding every line with the final trained
    tokenizer, to report how many tokens the corpus actually contains.
    Defaults to False specifically so `ablation_runner.py`'s 16-cell grid
    does not silently pay for this extra pass 16 times; the CLI `main()`
    below turns it on explicitly for the one-time real production run,
    where the cost is worth it and the number matters most.

    `heldout_path`, if given, runs `analyze_held_out_vocabulary()` against
    it (fertility-by-language, vocab coverage histogram, Zipf curve, top-N
    tokens, OOV rate) -- also opt-in, also because it is a genuine extra
    pass, over the much smaller held-out slice rather than the full corpus.
    """
    os.makedirs(output_dir, exist_ok=True)
    pretok_path = os.path.join(output_dir, f"{tag}_pretokenized.txt")
    stage1_path = os.path.join(output_dir, f"{tag}_stage1.json")
    stage2_input_path = os.path.join(output_dir, f"{tag}_stage2_input.txt")
    stage2_path = os.path.join(output_dir, f"{tag}_stage2.json")

    timings = {}

    t0 = time.perf_counter()
    ist_stats = prepare_ist_corpus(
        input_jsonl, pretok_path, joiner_handling=joiner_handling, max_lines=max_lines, skip_if_exists=skip_if_exists
    )
    timings["step1_ist_pretokenize_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    train_stage1_bpe(
        pretok_path,
        stage1_path,
        vocab_size=vocab_size,
        stage1_ratio=stage1_ratio,
        normalization=normalization,
        unk_mode=unk_mode,
        skip_if_exists=skip_if_exists,
    )
    timings["step2_stage1_train_sec"] = time.perf_counter() - t0

    if stage1_ratio >= 1.0:
        # A4's "no Stage 2" cell: Stage 1 alone, trained to the full target
        # vocab size, IS the final tokenizer. Copy rather than retrain so the
        # artifact is byte-identical to what train_stage1_bpe just produced.
        logger.info("   stage1_ratio >= 1.0 -> skipping Stage 2 entirely; Stage 1 is the final tokenizer.")
        if skip_if_exists and os.path.exists(stage2_path) and os.path.getsize(stage2_path) > 0:
            logger.info(f"   Skipping copy -- {stage2_path} already exists.")
        else:
            shutil.copyfile(stage1_path, stage2_path)
        timings["step3_stage2_input_sec"] = 0.0
        timings["step4_stage2_train_sec"] = 0.0
    else:
        t0 = time.perf_counter()
        prepare_stage2_input(stage1_path, pretok_path, stage2_input_path, max_lines=max_lines, skip_if_exists=skip_if_exists,
            chunk_tokens=stage2_chunk_tokens,
            input_mode=stage2_input_mode)
        timings["step3_stage2_input_sec"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        train_stage2_bpe(
            stage2_input_path,
            stage2_path,
            vocab_size=vocab_size,
            stage2_split=stage2_split,
            normalization=normalization,
            unk_mode=unk_mode,
            skip_if_exists=skip_if_exists,
            max_token_length=stage2_max_token_length,
            sample_frac=stage2_sample_frac,
        )
        timings["step4_stage2_train_sec"] = time.perf_counter() - t0

    stats = structural_stats(stage2_path)
    tok = Tokenizer.from_file(stage2_path)
    rt_rate, rt_n, rt_failures, rt_skipped_oov = round_trip_integrity(tok)

    # OPT-IN, EXPLICITLY TIMED EXTRA PASSES (see this function's own
    # docstring for why these default off / are separately controlled).
    token_count_stats = None
    if count_training_tokens:
        t0 = time.perf_counter()
        try:
            token_count_stats = count_training_tokens_over_corpus(tok, input_jsonl, max_lines)
            token_count_stats["wall_clock_sec"] = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001 -- telemetry must never crash the real pipeline
            logger.warning(f"count_training_tokens_over_corpus failed: {e} (continuing without it)")
            token_count_stats = {"error": str(e)}
        timings["step5_count_training_tokens_sec"] = time.perf_counter() - t0

    heldout_vocab_stats = None
    if heldout_path:
        t0 = time.perf_counter()
        try:
            heldout_vocab_stats = analyze_held_out_vocabulary(
                tok, jsonl_text_iterator(heldout_path, prefix_lang_tag=True))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"analyze_held_out_vocabulary failed: {e} (continuing without it)")
            heldout_vocab_stats = {"error": str(e)}
        timings["step6_heldout_vocab_analysis_sec"] = time.perf_counter() - t0

    manifest = {
        "tag": tag,
        "params": {
            "vocab_size": vocab_size,
            "stage1_ratio": stage1_ratio,
            "joiner_handling": joiner_handling,
            "stage2_split": stage2_split,
            "unk_mode": unk_mode,
            "normalization": normalization,
            "max_lines": max_lines,
        },
        "paths": {
            "pretokenized": pretok_path,
            "stage1_model": stage1_path,
            "stage2_input": stage2_input_path,
            "stage2_model": stage2_path,
        },
        "ist_stats": ist_stats,
        "structural_stats": stats,
        # round_trip_integrity_rate is None (not 0.0!) if every built-in
        # sample was OOV-skipped -- see round_trip_integrity()'s docstring.
        # None means "inconclusive on this corpus", not "failed".
        "round_trip_integrity_rate": rt_rate,
        "round_trip_checked": rt_n,
        "round_trip_failures": rt_failures,
        "round_trip_skipped_oov": rt_skipped_oov,
        "training_corpus_token_count": token_count_stats,
        "heldout_vocabulary_analysis": heldout_vocab_stats,
        "timings_sec": timings,
        "total_sec": sum(timings.values()),
    }

    manifest_path = os.path.join(output_dir, f"{tag}_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in manifest.items() if k not in ("round_trip_failures", "round_trip_skipped_oov")} |
                   {"round_trip_failures": [list(x) for x in manifest["round_trip_failures"]]} |
                   {"round_trip_skipped_oov": [list(x) for x in manifest["round_trip_skipped_oov"]]},
                   f, ensure_ascii=False, indent=2)
    manifest["manifest_path"] = manifest_path
    return manifest


# ==============================================================================
# CLI
# ==============================================================================
def _build_arg_parser():
    p = argparse.ArgumentParser(
        description="SuperBPE-IST tokenizer trainer (v4), ZWJ/ZWNJ preservation "
        "and Stage-2 cross-word merges fixed. See the module docstring header "
        "for the full defect writeup."
    )
    p.add_argument("--input", dest="input_jsonl", required=True, help="combined_for_tokenizer.jsonl (from preprocessing.py)")
    p.add_argument("--output-dir", default=".", help="Directory for all output artifacts")
    p.add_argument("--tag", default="new_hf_superbpe_ist", help="Filename prefix for all outputs (default matches the original MODEL_PREFIX)")
    p.add_argument("--vocab-size", type=int, default=32_000, help="A3 axis. Default 32000 ('golden compromise').")
    p.add_argument("--stage1-ratio", type=float, default=0.70, help="A4 axis. Fraction of vocab-size given to Stage 1. 1.0 = no Stage 2.")
    p.add_argument("--joiner-handling", choices=["preserve", "delete"], default="preserve",
                    help="A1 axis. 'preserve' is the FIX (default). 'delete' reproduces the original bug, do not ship a tokenizer built with it.")
    p.add_argument("--stage2-split", action=argparse.BooleanOptionalAction, default=False,
                    help="A2 axis. Default False (--no-stage2-split) is the FIX that enables cross-word superwords. "
                         "--stage2-split reproduces the original defective behaviour.")
    p.add_argument("--unk-mode", choices=["unk", "byte_fallback"], default="byte_fallback",
                    help="A5 axis. Default changed (21 Aug 2026) from the original 'unk' "
                         "to 'byte_fallback': a GPT-2/Llama-style byte-level BPE with no <unk> token at all. "
                         "Reasoning (see HANDBOOK.md): "
                         "<unk> destroys information (any OOV character collapses to one unrecoverable "
                         "token), which directly undercuts patent claim 1(ii)'s preservation requirement, and "
                         "it is not apples-to-apples with Llama-3.1's own byte-level BPE (no <unk>) -- the "
                         "single strongest reviewer objection to any compression comparison against it. "
                         "'unk' is kept as ablation cell A5 specifically so the paper can QUANTIFY the "
                         "difference (expect byte-fallback to show slightly worse raw fertility on rare "
                         "content -- that is the honest number, not a regression to hide).")
    p.add_argument("--normalization", choices=["nfkc", "nfc", "none"], default="nfkc",
                    help="A6 axis. Default 'nfkc' matches the original design.")
    p.add_argument("--stage2-chunk-tokens", type=int, default=8,
                    help="Stage-2 input window size in Stage-1 tokens. Bounds trainer memory and "
                         "keeps cross-word merges possible inside the window. 0 = one whole sentence "
                         "per line (the original behaviour, which OOM-killed on a 3.1M-line corpus).")
    p.add_argument("--stage2-input-mode", default="decoded_spaced",
                    choices=["decoded_spaced", "raw", "token_strings"],
                    help="What text Stage 2 trains on. 'token_strings' is the ORIGINAL and is "
                         "BROKEN under byte_fallback (double ByteLevel encoding -> 2.24 tokens/char). "
                         "Default 'decoded_spaced' feeds real characters while keeping Stage-1 "
                         "boundaries; 'raw' discards those boundaries.")
    p.add_argument("--stage2-sample-frac", type=float, default=None,
                    help="Train Stage 2 on a deterministic hash-sampled fraction of the Stage-2 input "
                         "(e.g. 0.35). Peak memory scales with the number of unique windows; a 32k "
                         "vocabulary's merges converge well before all of them are needed. Use this "
                         "when Step 4 is OOM-killed.")
    p.add_argument("--stage2-max-token-length", type=int, default=None,
                    help="Hard ceiling on learned token length in characters. Caps memory and blocks "
                         "degenerate whole-sentence merges. Try 32 if memory is tight.")
    p.add_argument("--max-lines", type=int, default=None,
                    help="Cap on input jsonl lines read in Step 1. Use for the mandatory smoke test "
                         "before a full run (see HANDBOOK.md). Omit for the real run.")
    p.add_argument("--skip-if-exists", action=argparse.BooleanOptionalAction, default=True,
                    help="Default True: each of the 4 steps skips itself if its own output file already "
                         "exists, so an interrupted run can be resumed by just re-running the same command. "
                         "Pass --no-skip-if-exists to force a full from-scratch re-run.")
    p.add_argument("--count-training-tokens", action=argparse.BooleanOptionalAction, default=True,
                    help="Default True for the CLI (the one-time real production run, where this number "
                         "matters most): runs one EXTRA pass encoding the full training corpus with the "
                         "final tokenizer to report total tokens processed -- the number this whole "
                         "instrumentation effort exists to never lose again. Pass "
                         "--no-count-training-tokens to skip it (run_pipeline()'s own default when called "
                         "as a library, e.g. from ablation_runner.py, IS False -- only this CLI flips it on).")
    p.add_argument("--heldout-input", default=None,
                    help="Optional path to a RAW held-out jsonl (e.g. combined_heldout.jsonl) -- if given, "
                         "runs the held-out vocabulary analysis (fertility-by-language, coverage histogram, "
                         "Zipf curve, top-N tokens, OOV rate) and folds it into the manifest. Omit to skip.")
    p.add_argument("--log-file", default=None, help="Defaults to <output-dir>/<tag>_hf_tokenizer.log")
    return p


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    log_file = args.log_file or os.path.join(args.output_dir, f"{args.tag}_hf_tokenizer.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )

    logger.info("=" * 70)
    logger.info("SuperBPE-IST Tokenizer Pipeline v4 (WSDM sprint, defects fixed)")
    logger.info(f"  input            = {args.input_jsonl}")
    logger.info(f"  output_dir       = {args.output_dir}")
    logger.info(f"  tag              = {args.tag}")
    logger.info(f"  vocab_size       = {args.vocab_size:,}")
    logger.info(f"  stage1_ratio     = {args.stage1_ratio}")
    logger.info(f"  joiner_handling  = {args.joiner_handling}"
                + ("  <-- WARNING: reproduces the original ZWJ/ZWNJ-deleting bug" if args.joiner_handling == "delete" else ""))
    logger.info(f"  stage2_split     = {args.stage2_split}"
                + ("  <-- WARNING: reproduces the original zero-cross-word bug" if args.stage2_split else ""))
    logger.info(f"  unk_mode         = {args.unk_mode}")
    logger.info(f"  normalization    = {args.normalization}")
    logger.info(f"  max_lines        = {args.max_lines if args.max_lines is not None else 'ALL (full run)'}")
    logger.info(f"  count_training_tokens = {args.count_training_tokens}")
    logger.info(f"  heldout_input    = {args.heldout_input or '(none -- held-out vocabulary analysis skipped)'}")
    logger.info("=" * 70)

    manifest = run_pipeline(
        input_jsonl=args.input_jsonl,
        output_dir=args.output_dir,
        tag=args.tag,
        vocab_size=args.vocab_size,
        stage1_ratio=args.stage1_ratio,
        joiner_handling=args.joiner_handling,
        stage2_split=args.stage2_split,
        stage2_chunk_tokens=args.stage2_chunk_tokens,
        stage2_max_token_length=args.stage2_max_token_length,
        stage2_sample_frac=args.stage2_sample_frac,
        stage2_input_mode=args.stage2_input_mode,
        unk_mode=args.unk_mode,
        normalization=args.normalization,
        max_lines=args.max_lines,
        skip_if_exists=args.skip_if_exists,
        count_training_tokens=args.count_training_tokens,
        heldout_path=args.heldout_input,
    )

    if manifest.get("training_corpus_token_count"):
        tc = manifest["training_corpus_token_count"]
        if "error" not in tc:
            logger.info("")
            logger.info("Training corpus token count:")
            logger.info(f"   lines={tc['lines']:,}  words={tc['words']:,}  chars={tc['chars']:,}  "
                        f"TOTAL TOKENS={tc['total_tokens']:,}")
            logger.info(f"   tokens/word={tc['tokens_per_word']:.4f}  tokens/char={tc['tokens_per_char']:.4f}  "
                        f"(pass computed in {tc.get('wall_clock_sec', 0):.1f}s)")

    if manifest.get("heldout_vocabulary_analysis"):
        hv = manifest["heldout_vocabulary_analysis"]
        if "error" not in hv:
            logger.info("")
            logger.info("Held-out vocabulary analysis (see the manifest JSON for the full breakdown):")
            logger.info(f"   fertility_overall={hv['fertility_overall']:.4f}  unk_rate={hv['unk_rate']*100:.2f}%")
            logger.info(f"   fertility_by_language_tag={hv['fertility_by_language_tag']}")
            logger.info(f"   word_coverage_histogram={hv['word_coverage_histogram']}")

    s = manifest["structural_stats"]
    logger.info("")
    logger.info("Structural self-check (see verify_tokenizer.py for the pass/fail assertion suite):")
    logger.info(f"   vocab_size                     = {s['vocab_size']:,}")
    logger.info(f"   tokens containing ZWJ           = {s['tokens_with_zwj']:,}")
    logger.info(f"   tokens containing ZWNJ          = {s['tokens_with_zwnj']:,}")
    logger.info(f"   tokens with an internal space   = {s['tokens_with_internal_space']:,} (cross-word superwords)")
    logger.info(f"   merges crossing word boundary   = {s['merges_crossing_word_boundary']:,} / {s['merge_count']:,}")
    if manifest["round_trip_integrity_rate"] is None:
        logger.info(
            f"   round-trip integrity (builtin)  = N/A -- all {len(manifest['round_trip_skipped_oov'])} built-in "
            "sample(s) collapsed to <unk> (their script characters do not appear anywhere in this training "
            "corpus/vocab -- this is an out-of-vocabulary artifact of a narrow corpus, NOT evidence the "
            "joiner fix is broken; see verify_tokenizer.py or pass --extra-texts-file with corpus-relevant samples)."
        )
    else:
        logger.info(f"   round-trip integrity (builtin)  = {manifest['round_trip_integrity_rate']*100:.1f}% "
                    f"({manifest['round_trip_checked'] - len(manifest['round_trip_failures'])}/{manifest['round_trip_checked']}"
                    f", {len(manifest['round_trip_skipped_oov'])} OOV-skipped)")
    logger.info(f"   total wall-clock                = {manifest['total_sec']:.1f}s")
    logger.info(f"   manifest written to             = {manifest['manifest_path']}")
    logger.info("")
    logger.info("NOTE: this script deliberately does NOT compute fertility/BPC/compression.")
    logger.info("      Run measure_fertility.py on RAW held-out text for those numbers -")
    logger.info("      never on the *_pretokenized.txt intermediate file (see HANDBOOK.md).")
    logger.info(f"   Copy {manifest['paths']['stage2_model']} to your training directory when ready.")
    logger.info("=" * 70)

    if manifest["round_trip_failures"] and args.joiner_handling == "preserve":
        logger.warning(
            f"{len(manifest['round_trip_failures'])} built-in joiner sample(s) failed round-trip "
            "even with joiner_handling=preserve. Run verify_tokenizer.py for details."
        )

    return manifest


if __name__ == "__main__":
    main()
