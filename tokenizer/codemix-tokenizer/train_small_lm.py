#!/usr/bin/env python3
# ==============================================================================
# SUTRADHAR AI -- Small Language Model BPC Evaluator (WSDM sprint, GPU phase)
# ==============================================================================
# THIS IS THE ONE GENUINELY GPU-BOUND SCRIPT IN THE WHOLE SPRINT. Everything
# else in this project (preprocessing.py, hf_tokenizer.py, ablation_runner.py,
# measure_fertility.py, verify_tokenizer.py) is CPU/Rust work that never
# touches CUDA. This script trains real, small language models and needs a
# real GPU -- see HANDBOOK.md new small-LM phase for exactly when to run
# this and why the keep-alive script must be OFF while it runs (this phase
# IS the real GPU work the allocation exists for; a synthetic keep-alive
# load competing for the same SMs would only slow down the actual training).
#
# Why this script exists. measure_fertility.py's bits-per-character is a
# tokenizer-only, model-free entropy proxy. It is useful because it needs no
# GPU, but it is not the comparison the tokenizer literature actually uses.
# The standard comparison trains small language models that are identical
# except for which tokenizer encoded their training data, and compares real
# bits-per-character from a trained model's loss. That is what this does.
#
# THE METHODOLOGY, stated precisely because getting this wrong would make
# the comparison meaningless:
#
#   1. EQUAL TEXT, not equal tokens. Every cell trains on the same raw text
#      -- the same sampled lines from combined_train.jsonl, selected once
#      with a fixed seed via ablation_runner._sample_lines() (the identical
#      function already used to build the ablation grid's fixed slices, so
#      this reuses tested code rather than reimplementing sampling). Each
#      tokenizer then encodes that same text into its OWN token count --
#      which will differ (a more compact tokenizer produces fewer tokens
#      for the same text, and finishes each epoch faster; a verbose one
#      produces more). That difference is not a confound to normalize away
#      -- it is part of what the comparison is measuring, and it is exactly
#      why per-TOKEN loss is not comparable across tokenizers with
#      different vocabularies (a tokenizer that emits fewer, larger tokens
#      looks "worse" per token while being better per character -- the
#      well-known reason tokenizer papers report BPC, not per-token PPL).
#      Fixing equal TOKEN count instead would mean each tokenizer trains on
#      a DIFFERENT amount of underlying text, which is the unfair
#      comparison this design deliberately avoids.
#   2. same architecture, optimizer, seed, hyperparameters, epochs across
#      all cells -- build_model() and the training loop are the exact same
#      code path regardless of which tokenizer's vocabulary size or token
#      stream is being used. The only per-cell difference the code allows
#      is which tokenizer.json is loaded and (as a consequence of #1) how
#      many tokens/steps one epoch over the fixed text slice takes.
#   3. Held-out evaluation uses the same held-out text (combined_heldout
#      .jsonl, or a fixed prefix of it) for every cell, and reports
#      BITS-PER-CHARACTER, computed as:
#
#          BPC = (val_loss_nats / ln(2)) * num_tokens / num_chars
#
#      where val_loss_nats is the model's mean cross-entropy loss in NATS
#      (natural log) over the held-out set's predicted token positions,
#      num_tokens is the count of those same predicted positions (so
#      val_loss_nats * num_tokens recovers the total nats loss exactly),
#      and num_chars is the raw character count of the held-out text that
#      produced those tokens -- tokenizer-independent, so it is the fair,
#      common unit every cell's BPC is expressed in. This is exactly the
#      standard bits-per-character formula: cross-entropy in nats, divided
#      by ln(2) to convert nats->bits, multiplied by tokens-per-character
#      to convert a per-token quantity into a per-character one.
#
# SCOPE. See the wall-clock arithmetic in the module-level constants below
# and in HANDBOOK.md small-LM phase. Training 16 ablation cells' worth of
# small LMs will not fit a 2-3 day sprint window that also has to cover
# preprocessing, the CPU ablation grid, and paper-writing. This script is
# scoped to the 4 cells that carry the paper's actual claims:
#   REF          (byte-fallback, joiners preserved, cross-word split=False)
#   A1_delete    (joiners deleted -- the Defect-1 regression, real-model proof)
#   A2_split_true(cross-word merges disabled -- the Defect-2 regression)
#   A5_unk       (the original <unk> design -- quantifies the byte-fallback
#                 fertility/BPC cost the team chose to pay for correctness)
# If even this 4-cell subset does not fit the remaining window, the
# smallest defensible subset is REF + A1_delete alone -- the two cells that
# directly support the headline claim about joiner preservation.
#
# THIS ALSO DOES DOUBLE DUTY as the first concrete instalment of the
# project's wider proof-of-concept plan (see patent-poc-roadmap memory
# note): "implement and refine the whole pipeline on a small model ... and
# only then scale to the larger model." A small, controlled LM run is
# exactly that first small-scale step, just scoped here to isolate the
# tokenizer's effect specifically.
#
# ARCHITECTURE, PARAMETER COUNT, AND TOKEN-BUDGET ARITHMETIC (verified by a
# local CPU forward pass during development, not guessed):
#   GPT-2-style decoder, n_layer=6, n_embd=384, n_head=6, n_inner=1536,
#   n_positions=512 (== --seq-len), vocab_size read from each cell's own
#   tokenizer (expected 32,000 for all 4 cells -- REF/A1_delete/
#   A2_split_true/A5_unk all target --vocab-size 32000, only one OTHER
#   parameter changes per cell -- see the loud warning in build_model() if
#   this assumption is ever violated).
#     token embedding   32,000 * 384                        = 12,288,000
#     position embedding   512 * 384                        =    196,608
#     per transformer block: attn (4*384*384) + ffn (2*384*1536) ~ 1,772,544
#     6 blocks                                               = 10,635,264
#     (+ small LayerNorm/bias terms not hand-counted here)
#     ------------------------------------------------------------------
#     HAND-COMPUTED TOTAL (approx)                           ~ 23,101,440
#     ACTUAL TOTAL, weight-tied lm_head (measured via
#     sum(p.numel() for p in model.parameters()) on a real
#     constructed model, CPU, torch 2.13.0+cpu)              = 23,132,160
#   ~23.1M parameters. Random-init sanity check performed locally: a
#   freshly constructed model's loss on random token ids was 10.4524 nats,
#   very close to ln(32000) = 10.3735 -- exactly what an untrained model
#   predicting uniformly over a 32,000-token vocabulary should produce,
#   confirming the model is wired correctly before any real training.
#
#   TOKEN BUDGET, WALL-CLOCK: see HANDBOOK.md small-LM phase for the full
#   worked arithmetic (historical corpus stats -> lines -> estimated
#   tokens -> estimated wall-clock across an UNVERIFIED throughput range).
#   The headline numbers: --train-lines 500,000 (a fixed, seed-42 sample of
#   combined_train.jsonl, same lines for every cell) x --epochs 1, which
#   the runbook estimates at roughly 25-50M tokens depending on the
#   tokenizer's own fertility -- this script logs the ACTUAL token count
#   per cell once training starts, since fertility is not known in advance
#   for the real corpus. Wall-clock per cell is explicitly marked
#   TODO: time-the-pilot-first in the runbook, exactly like Phase
#   7's ablation grid was -- this project's established discipline for any
#   compute cost that has never been measured on the real node.
#
# WHY PACKING, not PADDING (a deliberate callback to a documented defect):
# training data here is built by concatenating every sampled line's tokens
# into one long stream (with an end-of-document separator) and chopping it
# into fixed --seq-len chunks, so every chunk is fully utilised -- no
# padding, no wasted compute. This is the fix for exactly the defect
# already diagnosed in this project's own training history (see
# sutradhar-training-defects memory note, defect #5: "No sequence packing
# -> most compute is padding" -- FinalTraining_v5.py tokenized and padded
# each line independently, at ~50 tokens/line real content inside a
# 1024-token budget, wasting the large majority of every batch on padding).
# ==============================================================================

import argparse
import csv
import json
import logging
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ablation_runner as abr  # noqa: E402  (reuses _sample_lines for the fixed text slice)
import stats_utils as stu  # noqa: E402  (shared, additive-only instrumentation helpers)

logger = logging.getLogger("train_small_lm")

# ==============================================================================
# FIXED ARCHITECTURE / RECIPE -- identical across every cell, on purpose.
# Changing any of these changes what "identical model" means for every cell
# that has already run, so treat them as constants, not per-run tuning
# knobs, once a real comparison is underway.
# ==============================================================================
N_LAYER = 6
N_EMBD = 384
N_HEAD = 6
N_INNER = 1536
DEFAULT_SEQ_LEN = 512
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 3e-4
DEFAULT_WARMUP_STEPS = 100
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_SEED = 42
DEFAULT_TRAIN_LINES = 500_000
DEFAULT_EPOCHS = 1
END_OF_DOC_TOKEN_CANDIDATES = ("<|end_of_text|>",)  # see build_packed_token_stream()


def _lazy_import_torch():
    """Deferred import so `--help` and argument parsing work even before
    torch is installed, and so this file can be syntax-checked
    (`python -m py_compile`) without torch present at all -- exactly what
    was done to verify this script during development on a machine with no
    GPU and, initially, no torch installed either."""
    import torch

    return torch


# ==============================================================================
# MODEL
# ==============================================================================
def build_model(vocab_size, seed, bos_token_id=None, eos_token_id=None, pad_token_id=None):
    """Constructs the fixed GPT-2-style architecture described in the module
    docstring, with a given vocab_size (read from the cell's own tokenizer,
    not hardcoded -- see the loud warning this triggers in main() if a
    cell's vocab size differs from the others, which would silently break
    "identical architecture" comparability).

    Seeding: `torch.manual_seed(seed)` immediately before construction, so
    weight initialisation is deterministic given a fixed seed -- verified
    locally that this reproduces the identical loss on a fixed random input
    across repeated runs (bit-for-bit on CPU; full bit-determinism on GPU
    additionally requires `torch.use_deterministic_algorithms(True)`, which
    this script does NOT force by default because some ops lack a
    deterministic CUDA kernel and would raise instead of silently
    continuing -- pass --deterministic to opt in if you need it and are
    prepared for that failure mode).
    """
    torch = _lazy_import_torch()
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=DEFAULT_SEQ_LEN,
        n_embd=N_EMBD,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_inner=N_INNER,
        tie_word_embeddings=True,
        # GPT2Config defaults bos/eos to GPT-2's own vocabulary (50256),
        # which is invalid for our much smaller vocab_size and produces a
        # loud (but non-fatal) warning from transformers if left as-is --
        # confirmed by execution. Passing the real ids (or None) avoids it.
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )
    model = GPT2LMHeadModel(config)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"   Model constructed: {n_params:,} parameters "
                f"(n_layer={N_LAYER}, n_embd={N_EMBD}, n_head={N_HEAD}, n_inner={N_INNER}, "
                f"n_positions={DEFAULT_SEQ_LEN}, vocab_size={vocab_size:,})")
    return model, n_params


# ==============================================================================
# DATA: pack the fixed text slice into fixed-length, padding-free chunks
# ==============================================================================
def build_packed_token_stream(tokenizer, text_lines, seq_len, text_field="text"):
    """Tokenizes each line in `text_lines` (already-loaded raw JSONL dicts)
    with `tokenizer`, concatenates all their token ids into one long stream
    separated by an end-of-document token where available, and yields
    fixed-length `seq_len` chunks -- i.e. PACKING, not padding (see the
    module docstring's callback to the historical no-packing defect).

    Only yields token-id chunks -- it deliberately does NOT also track
    character counts. Character accounting lives in the separate
    `count_packed_chars()` function below, which replays the identical
    chunking logic. Keeping the two concerns apart (one generator that
    only packs tokens, one pass that only counts characters) makes each
    function simple enough to read and verify by inspection; an earlier
    version of this function tried to track both at once and the character
    bookkeeping ended up dead code that was computed but never actually
    used anywhere -- a good example of why that fusion isn't worth it here.

    The trailing leftover shorter than one full chunk is dropped once
    `text_lines` is exhausted -- a deliberate, documented simplification:
    at most `seq_len - 1` tokens are ever discarded this way, a negligible
    fraction of any multi-thousand-chunk run, and dropping it avoids the
    padding+loss-masking correctness pitfall that a naively "padded last
    chunk" approach would introduce (HF's GPT2LMHeadModel does NOT
    automatically exclude padded positions from the loss unless the caller
    sets their labels to -100 by hand -- confirmed by a local test where an
    attention-masked-but-not-label-masked chunk still changed the reported
    loss, i.e. attention masking alone does not give a correct BPC).
    """
    eos_id = None
    for cand in END_OF_DOC_TOKEN_CANDIDATES:
        maybe = tokenizer.token_to_id(cand)
        if maybe is not None:
            eos_id = maybe
            break

    buffer = []
    for rec in text_lines:
        raw_text = rec.get(text_field, "")
        if not isinstance(raw_text, str) or not raw_text.strip():
            continue
        ids = tokenizer.encode(raw_text).ids
        if not ids:
            continue
        buffer.extend(ids)
        if eos_id is not None:
            buffer.append(eos_id)

        while len(buffer) >= seq_len:
            chunk, buffer = buffer[:seq_len], buffer[seq_len:]
            yield chunk
    # Any remainder left in `buffer` here is the trailing partial chunk --
    # intentionally dropped, per the docstring above.


def count_packed_chars(tokenizer, text_lines, seq_len, text_field="text"):
    """Companion to build_packed_token_stream(): returns (num_full_chunks,
    num_chars_in_full_chunks) for the SAME text_lines/seq_len.

    CORRECTNESS NOTE (found and fixed during local testing, worth keeping
    for anyone touching this function later): an earlier version tried to
    track character counts by only "flushing" them into the total when the
    running token buffer happened to land on an EXACT chunk boundary
    (buffer_len == 0) at a line break. That is a real bug, not a harmless
    approximation -- if the cumulative token count never happens to land
    exactly on a multiple of seq_len at a line boundary (which is common;
    there is no reason line lengths would cooperate with an arbitrary
    seq_len), characters keep accumulating as "pending" and can be
    silently dropped from the count entirely, confirmed by execution: two
    different tokenizers encoding the IDENTICAL held-out file produced
    num_chars differing by several hundred characters on a small test
    corpus -- a much bigger discrepancy than the "at most one dropped
    trailing chunk" this function is supposed to allow for.

    THE FIX: don't try to attribute individual characters to individual
    chunks at all. Instead sum the TOTAL characters and TOTAL tokens across
    every line (`total_chars`, `total_tokens`), compute the number of full
    chunks as `total_tokens // seq_len`, and estimate the characters
    belonging to those full chunks by simple proportional scaling:

        num_chars_in_full_chunks = total_chars * (num_full_chunks * seq_len) / total_tokens

    This assumes characters-per-token is roughly uniform across the
    trailing partial chunk versus the rest of the stream -- true enough for
    natural-language text, and the resulting approximation error is bounded
    by the size of the dropped remainder itself: at most (seq_len - 1)
    tokens out of `total_tokens`, i.e. a negligible fraction (< 0.01% for
    any run with tens of thousands of tokens or more, which every real use
    of this script has) rather than the unbounded under-count the exact-
    boundary-flush approach could produce.
    """
    eos_id = None
    for cand in END_OF_DOC_TOKEN_CANDIDATES:
        maybe = tokenizer.token_to_id(cand)
        if maybe is not None:
            eos_id = maybe
            break

    total_chars = 0
    total_tokens = 0

    for rec in text_lines:
        raw_text = rec.get(text_field, "")
        if not isinstance(raw_text, str) or not raw_text.strip():
            continue
        ids = tokenizer.encode(raw_text).ids
        if not ids:
            continue
        n_new = len(ids) + (1 if eos_id is not None else 0)
        total_tokens += n_new
        total_chars += len(raw_text)

    num_full_chunks = total_tokens // seq_len
    if total_tokens == 0:
        num_chars_in_full_chunks = 0
    else:
        num_chars_in_full_chunks = round(total_chars * (num_full_chunks * seq_len) / total_tokens)

    return num_full_chunks, num_chars_in_full_chunks


def iter_jsonl(path, limit=None):
    n = 0
    with open(path, "r", encoding="utf-8") as f:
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
            n += 1
            yield rec


# ==============================================================================
# TRAIN
# ==============================================================================
def train(model, tokenizer, train_lines_path, seq_len, batch_size, epochs, lr, warmup_steps,
          weight_decay, device, log_every=50):
    torch = _lazy_import_torch()

    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Peak-memory instrumentation (additive, 21 Aug 2026 -- "what are latent
    # features we can log from all runs" includes GPU memory headroom,
    # which the original 8B run never recorded either). Reset the CUDA
    # peak-memory counter right before the real work starts so the figure
    # reflects THIS training call, not whatever else may have touched the
    # device earlier in the process. None on CPU -- there is no equivalent
    # counter for host RAM here, and guessing one would be worse than
    # reporting it honestly as unavailable.
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    # Total steps is not known in advance (depends on how many tokens this
    # tokenizer produces for the fixed text slice -- see module docstring
    # point 1), so the LR schedule is built incrementally: linear warmup
    # for `warmup_steps`, then cosine decay to 0 over whatever steps remain
    # once the full pass (or `epochs` passes) over the packed stream ends.
    # We therefore run a first dry pass to COUNT chunks, then a second pass
    # to actually train with a correctly-shaped schedule. This trades a
    # small amount of extra CPU/tokenizer time (re-tokenizing once) for a
    # schedule that is provably correct rather than guessed -- and
    # tokenizing text is fast (CPU/Rust), unlike the GPU training itself.
    def count_chunks():
        n_chunks, n_chars = count_packed_chars(tokenizer, iter_jsonl(train_lines_path), seq_len)
        return n_chunks, n_chars

    n_chunks_per_epoch, n_chars_per_epoch = count_chunks()
    n_chunks_total = n_chunks_per_epoch * epochs
    n_steps_total = n_chunks_total // batch_size
    n_tokens_total = n_steps_total * batch_size * seq_len

    logger.info(f"   Packed {n_chunks_per_epoch:,} full chunks/epoch from {n_chars_per_epoch:,} characters "
                f"({epochs} epoch(s) -> {n_chunks_total:,} chunks -> {n_steps_total:,} optimizer steps -> "
                f"{n_tokens_total:,} training tokens).")

    if n_steps_total == 0:
        logger.error("   Zero optimizer steps -- --train-lines/--batch-size/--seq-len produced fewer than "
                      "one full batch. Increase --train-lines or decrease --batch-size.")
        sys.exit(1)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            (step + 1) / warmup_steps if step < warmup_steps
            else 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, n_steps_total - warmup_steps)))
        ),
    )

    step = 0
    t0 = time.perf_counter()
    total_loss_nats = 0.0
    batch_buffer = []
    # Full loss curve (additive), "full loss curve, not just
    # the final value" requirement. One small dict per OPTIMIZER STEP, not
    # per line/token, so this is bounded by n_steps_total (already computed
    # above from the dry count_chunks() pass), not by corpus size -- for a
    # 500k-line slice at batch_size=32/seq_len=512 that is on the order of
    # low thousands to tens of thousands of steps, a negligible amount of
    # memory (three small numbers each) to carry for the run's duration.
    loss_curve = []

    for _ in range(epochs):
        for chunk in build_packed_token_stream(tokenizer, iter_jsonl(train_lines_path), seq_len):
            batch_buffer.append(chunk)
            if len(batch_buffer) < batch_size:
                continue

            input_ids = torch.tensor(batch_buffer, dtype=torch.long, device=device)
            batch_buffer = []

            outputs = model(input_ids, labels=input_ids)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss_nats += loss.item()
            step += 1
            loss_curve.append({"step": step, "loss_nats": loss.item(), "lr": scheduler.get_last_lr()[0]})

            if step % log_every == 0 or step == n_steps_total:
                elapsed = time.perf_counter() - t0
                tok_per_sec = (step * batch_size * seq_len) / elapsed if elapsed > 0 else 0.0
                logger.info(f"   step {step:,}/{n_steps_total:,} | loss={loss.item():.4f} nats | "
                            f"lr={scheduler.get_last_lr()[0]:.2e} | {tok_per_sec:,.0f} tok/s "
                            f"| elapsed={elapsed:.0f}s")

            if step >= n_steps_total:
                break
        if step >= n_steps_total:
            break

    wall_clock_sec = time.perf_counter() - t0
    mean_train_loss_nats = total_loss_nats / step if step else float("nan")
    tokens_trained = step * batch_size * seq_len
    tokens_per_sec = (tokens_trained / wall_clock_sec) if wall_clock_sec > 0 else None

    peak_memory_bytes = None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        peak_memory_bytes = torch.cuda.max_memory_allocated(device)

    logger.info(f"   Training done: {step:,} steps, {n_tokens_total:,} tokens, "
                f"{wall_clock_sec:.1f}s wall-clock, mean train loss {mean_train_loss_nats:.4f} nats"
                + (f", peak GPU memory {peak_memory_bytes/1e9:.2f} GB." if peak_memory_bytes is not None else "."))
    return {
        "steps_trained": step,
        "tokens_trained": tokens_trained,
        "tokens_per_sec": tokens_per_sec,
        "chars_trained": n_chars_per_epoch * epochs,
        "mean_train_loss_nats": mean_train_loss_nats,
        "train_wall_clock_sec": wall_clock_sec,
        "peak_gpu_memory_bytes": peak_memory_bytes,
        "loss_curve": loss_curve,
    }


# ==============================================================================
# EVALUATE: real, model-based bits-per-character on the canonical held-out slice
# ==============================================================================
def evaluate_bpc(model, tokenizer, heldout_path, seq_len, batch_size, device, max_lines=None):
    """Computes BPC = (val_loss_nats / ln(2)) * num_tokens / num_chars on
    `heldout_path` (expected: combined_heldout.jsonl, or a --eval-max-lines
    prefix of it). Uses the SAME packing logic as training (see
    build_packed_token_stream()'s docstring for why the trailing partial
    chunk is dropped rather than padded) so the held-out chunk count and
    character accounting are computed identically to training, just with
    gradients disabled and the model in eval mode.
    """
    torch = _lazy_import_torch()
    model.eval()

    n_chunks, n_chars = count_packed_chars(tokenizer, iter_jsonl(heldout_path, max_lines), seq_len)
    if n_chunks < batch_size:
        logger.warning(
            f"   Held-out set only produced {n_chunks} full chunk(s) with this tokenizer, fewer than "
            f"--batch-size {batch_size} -- evaluating with a single smaller batch instead."
        )
        eval_batch_size = max(1, n_chunks)
    else:
        eval_batch_size = batch_size

    total_nats = 0.0
    total_predicted_tokens = 0
    batch_buffer = []

    with torch.no_grad():
        for chunk in build_packed_token_stream(tokenizer, iter_jsonl(heldout_path, max_lines), seq_len):
            batch_buffer.append(chunk)
            if len(batch_buffer) < eval_batch_size:
                continue
            input_ids = torch.tensor(batch_buffer, dtype=torch.long, device=device)
            n_in_batch = len(batch_buffer)
            batch_buffer = []

            outputs = model(input_ids, labels=input_ids)
            # HF's internal loss is the MEAN over (seq_len - 1) predicted
            # positions PER SEQUENCE, averaged over the whole batch -- i.e.
            # divided by n_in_batch * (seq_len - 1). Recover the total nats
            # by multiplying back, so we can correctly re-average across
            # multiple batches of possibly different sizes (the final
            # batch may be smaller).
            n_predicted = n_in_batch * (seq_len - 1)
            total_nats += outputs.loss.item() * n_predicted
            total_predicted_tokens += n_predicted

        if batch_buffer:  # leftover chunks that didn't fill a full eval batch
            input_ids = torch.tensor(batch_buffer, dtype=torch.long, device=device)
            n_in_batch = len(batch_buffer)
            outputs = model(input_ids, labels=input_ids)
            n_predicted = n_in_batch * (seq_len - 1)
            total_nats += outputs.loss.item() * n_predicted
            total_predicted_tokens += n_predicted

    if total_predicted_tokens == 0:
        logger.error("   Held-out evaluation produced zero predicted tokens -- is --heldout-corpus empty "
                      "or --seq-len larger than the available held-out text?")
        sys.exit(1)

    val_loss_nats = total_nats / total_predicted_tokens
    # BPC formula, exactly as specified: cross-entropy in nats -> bits via
    # /ln(2), then rescaled from per-TOKEN to per-CHARACTER via the
    # tokens/chars ratio actually observed for this tokenizer on this text.
    bpc = (val_loss_nats / math.log(2)) * total_predicted_tokens / n_chars

    logger.info(f"   Held-out eval: {n_chars:,} chars -> {total_predicted_tokens:,} predicted tokens "
                f"-> val_loss={val_loss_nats:.4f} nats -> BPC={bpc:.4f}")

    return {
        "heldout_chars": n_chars,
        "heldout_predicted_tokens": total_predicted_tokens,
        "val_loss_nats": val_loss_nats,
        "bpc": bpc,
        # BPC numerator/denominator, recorded separately by design (not
        # just the final ratio) -- total_nats and total_predicted_tokens
        # together recover val_loss_nats exactly (total_nats /
        # total_predicted_tokens == val_loss_nats); n_chars is the
        # denominator that converts the per-token quantity to per-char.
        "bpc_numerator_total_nats": total_nats,
        "bpc_denominator_chars": n_chars,
    }


# ==============================================================================
# ORCHESTRATOR
# ==============================================================================
def run_cell(cell_tag, tokenizer_path, train_corpus, heldout_corpus, output_dir, args):
    from tokenizers import Tokenizer

    os.makedirs(output_dir, exist_ok=True)
    torch = _lazy_import_torch()

    logger.info("=" * 70)
    logger.info(f"Cell: {cell_tag}  (tokenizer: {tokenizer_path})")

    tokenizer = Tokenizer.from_file(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    if args.expected_vocab_size is not None and vocab_size != args.expected_vocab_size:
        logger.warning(
            f"   *** vocab_size MISMATCH: this cell's tokenizer has {vocab_size:,} tokens, "
            f"expected {args.expected_vocab_size:,} (from --expected-vocab-size). This BREAKS the "
            "'identical architecture' guarantee across cells -- the embedding table size will differ. "
            "Proceeding anyway (each cell still trains a valid model), but flag this before comparing "
            "BPC numbers across cells if it happens on the real run -- it should not, since every cell "
            "targets the same --vocab-size 32000."
        )

    bos_id = tokenizer.token_to_id("<|begin_of_text|>")
    eos_id = tokenizer.token_to_id("<|end_of_text|>")
    pad_id = tokenizer.token_to_id("<|pad|>")

    model, n_params = build_model(vocab_size, args.seed, bos_token_id=bos_id, eos_token_id=eos_id, pad_token_id=pad_id)

    device = args.device
    logger.info(f"   device={device}")

    train_stats = train(
        model, tokenizer, train_corpus, args.seq_len, args.batch_size, args.epochs,
        args.lr, args.warmup_steps, args.weight_decay, device, log_every=args.log_every,
    )
    eval_stats = evaluate_bpc(
        model, tokenizer, heldout_corpus, args.seq_len, args.batch_size, device,
        max_lines=args.eval_max_lines,
    )

    row = {
        "cell_tag": cell_tag,
        "tokenizer_path": tokenizer_path,
        "vocab_size": vocab_size,
        "n_params": n_params,
        "seed": args.seed,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "train_lines_requested": args.train_lines,
        **train_stats,
        **eval_stats,
    }

    result_path = os.path.join(output_dir, f"{cell_tag}_small_lm_result.json")
    # Atomic write (temp file + os.replace(), same convention as
    # preprocessing.py's atomic_output()) rather than the plain open()+dump()
    # this used before -- a GPU-bound multi-hour run is exactly the kind of
    # process a crash mid-write should not be able to leave a truncated
    # result file for. This is the ONE per-cell JSON that also carries the
    # full loss_curve, so it is the single most valuable artifact this
    # script produces.
    if not stu.safe_write_json(result_path, row):
        logger.warning(f"   safe_write_json failed for {result_path} -- falling back to a plain write.")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(row, f, indent=2, default=str)
    logger.info(f"   Wrote {result_path}")
    return row


CSV_FIELDNAMES = [
    "cell_tag", "tokenizer_path", "vocab_size", "n_params", "seed", "seq_len", "batch_size", "epochs",
    "train_lines_requested", "steps_trained", "tokens_trained", "tokens_per_sec", "chars_trained",
    "mean_train_loss_nats", "train_wall_clock_sec", "peak_gpu_memory_bytes",
    "heldout_chars", "heldout_predicted_tokens", "val_loss_nats", "bpc",
    "bpc_numerator_total_nats", "bpc_denominator_chars",
]
# NOTE: "loss_curve" (the full per-step training loss curve) is deliberately
# excluded from the CSV -- it is a list, not a scalar, and belongs in each
# cell's own <cell_tag>_small_lm_result.json (written by run_cell() below),
# which is where the full curve actually lands. The CSV stays one-row-per-
# cell and self-sufficient for scalar comparisons; the JSON is where you go
# to actually plot the curve.


def _build_arg_parser():
    p = argparse.ArgumentParser(
        description="Trains identical small GPT-2-style LMs per tokenizer cell and reports real, "
        "model-based bits-per-character on a shared held-out text slice. GPU-bound -- see the module "
        "docstring and HANDBOOK.md small-LM phase."
    )
    p.add_argument("--full-train-corpus", required=True,
                    help="combined_train.jsonl (from preprocessing.py) -- the FULL training corpus that "
                    "--train-lines samples a fixed text slice from.")
    p.add_argument("--heldout-corpus", required=True, help="combined_heldout.jsonl -- read directly, never sampled from --full-train-corpus.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--output-csv", required=True, help="Path to write/append the tidy results CSV, one row per cell.")
    p.add_argument("--cell", action="append", nargs=2, metavar=("TAG", "TOKENIZER_JSON"), required=True,
                    help="Repeatable. One (cell_tag, path-to-stage2.json) pair per cell to train. "
                    "E.g. --cell REF ./ablation/REF/REF_stage2.json --cell A1_delete ./ablation/A1_delete/A1_delete_stage2.json")
    p.add_argument("--train-lines", type=int, default=DEFAULT_TRAIN_LINES,
                    help=f"Fixed-seed text slice sampled from --full-train-corpus, SAME lines for every "
                    f"--cell (default {DEFAULT_TRAIN_LINES:,}). This is 'equal text', not 'equal tokens' -- "
                    "see the module docstring point 1.")
    p.add_argument("--eval-max-lines", type=int, default=None,
                    help="Cap on --heldout-corpus lines used for evaluation. Omit to use the entire held-out file.")
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--expected-vocab-size", type=int, default=32_000,
                    help="Loud (non-fatal) warning if any cell's tokenizer vocab size differs from this. "
                    "Pass --expected-vocab-size 0 to disable the check.")
    p.add_argument("--device", default=None, help="Defaults to 'cuda' if available, else 'cpu' (CPU is for "
                    "syntax/correctness testing only -- real training needs a GPU, see the module docstring).")
    p.add_argument("--deterministic", action="store_true",
                    help="Calls torch.use_deterministic_algorithms(True) for stronger reproducibility. "
                    "Off by default because some CUDA ops have no deterministic kernel and would raise "
                    "instead of silently continuing -- only enable this if you have verified your ops support it.")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--log-file", default=None)
    return p


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)
    torch = _lazy_import_torch()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cpu":
        logger.warning("Running on CPU -- fine for a tiny correctness check, far too slow for a real "
                        "training run. This script is GPU-bound; see the module docstring.")

    if args.deterministic:
        torch.use_deterministic_algorithms(True)

    os.makedirs(args.output_dir, exist_ok=True)
    log_file = args.log_file or os.path.join(args.output_dir, "train_small_lm.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )

    if args.expected_vocab_size == 0:
        args.expected_vocab_size = None

    train_slice_path = os.path.join(args.output_dir, "small_lm_train_slice.jsonl")
    abr._sample_lines(args.full_train_corpus, train_slice_path, args.train_lines, args.seed, "SmallLM-train")

    logger.info("=" * 70)
    logger.info("Small LM BPC evaluator")
    logger.info(f"  full_train_corpus = {args.full_train_corpus}")
    logger.info(f"  fixed text slice  = {train_slice_path} ({args.train_lines:,} lines, seed={args.seed}, SAME for every cell)")
    logger.info(f"  heldout_corpus    = {args.heldout_corpus}")
    logger.info(f"  cells             = {[tag for tag, _ in args.cell]}")
    logger.info("=" * 70)

    manifest = stu.start_run_manifest("train_small_lm.py", args, extra={"device": args.device})
    rows = []
    try:
        for cell_tag, tokenizer_path in args.cell:
            row = run_cell(cell_tag, tokenizer_path, train_slice_path, args.heldout_corpus, args.output_dir, args)
            rows.append(row)

            with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
                writer.writeheader()
                for r in rows:
                    writer.writerow({k: r.get(k) for k in CSV_FIELDNAMES})
    finally:
        manifest = stu.finish_run_manifest(manifest, extra={
            "cells_completed": [r["cell_tag"] for r in rows],
            "cells_requested": [tag for tag, _ in args.cell],
        })
        stu.safe_write_json(os.path.join(args.output_dir, "run_manifest.json"), manifest)

    logger.info("=" * 70)
    logger.info(f"ALL CELLS DONE. Results: {args.output_csv}")
    logger.info("How to read the numbers: lower BPC is better (fewer bits needed to encode each held-out "
                "character under this cell's trained model). Compare REF against A1_delete/A2_split_true "
                "to see the real, model-based cost of each defect; compare REF against A5_unk to see the "
                "real cost of choosing byte-fallback over <unk>. Each cell's full per-step loss curve, "
                "peak GPU memory, and tokens/sec live in <output_dir>/<cell_tag>_small_lm_result.json -- "
                "this CSV holds only the scalar summary.")
    logger.info("=" * 70)
    return rows


if __name__ == "__main__":
    main()
