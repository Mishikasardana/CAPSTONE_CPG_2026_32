import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)


# ============================================================
# PROJECT
# ============================================================

SEED = 20260930

CACHE = Path(
    "/root/sutradhar_data/"
    "SUTRADHAR_1B_NATIVE/cache_1b"
)

META_FILE = CACHE / "meta.json"

TOKENIZER_DIR = Path(
    "tokenizer/sutradhar_hf"
)

TOKENIZER_JSON = Path(
    "tokenizer/ref_stage2.json"
)

RUN_ROOT = Path(
    "/root/sutradhar_data/"
    "SUTRADHAR_1B_NATIVE/runs"
)

CHECKPOINT_ROOT = Path(
    "/root/sutradhar_data/"
    "SUTRADHAR_1B_NATIVE/checkpoints"
)


# ============================================================
# MODEL
# ============================================================

VOCAB_SIZE = 32000

HIDDEN_SIZE = 2048
NUM_LAYERS = 20
NUM_HEADS = 16
NUM_KV_HEADS = 8

INTERMEDIATE_SIZE = 5632

CONTEXT = 2048

BOS_ID = 0
EOS_ID = 1
PAD_ID = 2

EXPECTED_PARAMETERS = 1_009_338_368


# ============================================================
# TRAINING
# ============================================================

# 4 sequences at a time on GPU.
MICRO_BATCH = 4

# 8 microbatches => 32 sequences/update.
GRAD_ACCUM = 8

EFFECTIVE_BLOCKS = (
    MICRO_BATCH * GRAD_ACCUM
)

TOKENS_PER_FULL_STEP = (
    EFFECTIVE_BLOCKS * CONTEXT
)

PEAK_LR = 3e-4
MIN_LR_RATIO = 0.10

WARMUP_STEPS = 300

WEIGHT_DECAY = 0.10
MAX_GRAD_NORM = 1.0

BETAS = (0.9, 0.95)
EPS = 1e-8

SAVE_EVERY = 250
EVAL_EVERY = 1000
LOG_EVERY = 20

EVAL_BLOCKS_PER_LANG = 128
EVAL_MICRO_BATCH = 4


# ============================================================
# DATA
# ============================================================

LANGUAGES = [
    "hi",
    "pa",
    "eng",
    "hinglish",
]

TRAIN_FILES = {
    lang:
        CACHE / f"train_{lang}_2048.bin"
    for lang in LANGUAGES
}

VAL_FILES = {
    lang:
        CACHE / f"validation_{lang}_2048.bin"
    for lang in LANGUAGES
}


# ============================================================
# GENERATION PROBES
# ============================================================

PROBES = [
    "भारत की राजधानी",
    "ਪੰਜਾਬ ਵਿੱਚ ਅੱਜ",
    "Aaj university mein",
    "आज meeting ke baad",
    "The purpose of this experiment is",
]


# ============================================================
# ARGS
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--run-name",
        default="sutradhar_1b_native_1bt",
    )

    p.add_argument(
        "--resume",
        action="store_true",
    )

    p.add_argument(
        "--save-every",
        type=int,
        default=SAVE_EVERY,
    )

    p.add_argument(
        "--eval-every",
        type=int,
        default=EVAL_EVERY,
    )

    return p.parse_args()


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# BINARY CACHE
# ============================================================

def open_blocks(path):
    if not path.exists():
        raise FileNotFoundError(path)

    arr = np.memmap(
        path,
        dtype=np.uint16,
        mode="r",
    )

    if len(arr) % CONTEXT != 0:
        raise RuntimeError(
            f"{path}: token count "
            f"{len(arr)} not divisible "
            f"by context {CONTEXT}"
        )

    return arr.reshape(
        -1,
        CONTEXT,
    )


def load_data(meta):
    print("\n=== TRAINING CACHE ===")

    train = {}
    validation = {}

    expected_total_blocks = 0

    for lang in LANGUAGES:
        expected_blocks = int(
            meta["mixture"][lang][
                "blocks"
            ]
        )

        expected_tokens = int(
            meta["mixture"][lang][
                "tokens"
            ]
        )

        arr = open_blocks(
            TRAIN_FILES[lang]
        )

        if len(arr) != expected_blocks:
            raise RuntimeError(
                f"{lang}: expected "
                f"{expected_blocks} blocks, "
                f"found {len(arr)}"
            )

        if (
            len(arr) * CONTEXT
            != expected_tokens
        ):
            raise RuntimeError(
                f"{lang}: token-count "
                f"mismatch"
            )

        train[lang] = arr

        val = open_blocks(
            VAL_FILES[lang]
        )

        if (
            len(val)
            < EVAL_BLOCKS_PER_LANG
        ):
            raise RuntimeError(
                f"{lang}: validation only "
                f"{len(val)} blocks"
            )

        validation[lang] = val

        expected_total_blocks += (
            expected_blocks
        )

        print(
            f"{lang:10s}"
            f"train_blocks="
            f"{len(arr):,} "
            f"train_tokens="
            f"{len(arr)*CONTEXT:,} "
            f"val_blocks="
            f"{len(val):,}"
        )

    if (
        expected_total_blocks
        != int(meta["total_blocks"])
    ):
        raise RuntimeError(
            "meta total_blocks mismatch"
        )

    print(
        "\nTOTAL TRAIN BLOCKS:",
        f"{expected_total_blocks:,}",
    )

    print(
        "TOTAL TRAIN TOKENS:",
        f"{expected_total_blocks*CONTEXT:,}",
    )

    return (
        train,
        validation,
    )


# ============================================================
# GLOBAL BLOCK ADDRESSING
# ============================================================

def build_boundaries(train):
    boundaries = []
    start = 0

    for lang in LANGUAGES:
        stop = start + len(
            train[lang]
        )

        boundaries.append(
            (lang, start, stop)
        )

        start = stop

    return boundaries


def fetch_batch(
    train,
    boundaries,
    global_indices,
):
    blocks = []

    for g in global_indices:
        g = int(g)

        found = False

        for lang, start, stop in boundaries:
            if start <= g < stop:
                local = g - start

                blocks.append(
                    train[lang][local]
                )

                found = True
                break

        if not found:
            raise RuntimeError(
                f"Bad global block index {g}"
            )

    x = np.stack(
        blocks,
        axis=0,
    ).astype(
        np.int64,
        copy=False,
    )

    return torch.from_numpy(
        x
    ).to(
        device="cuda",
        non_blocking=True,
    )


# ============================================================
# MODEL
# ============================================================

def create_model():
    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,

        hidden_size=HIDDEN_SIZE,

        intermediate_size=(
            INTERMEDIATE_SIZE
        ),

        num_hidden_layers=NUM_LAYERS,

        num_attention_heads=(
            NUM_HEADS
        ),

        num_key_value_heads=(
            NUM_KV_HEADS
        ),

        max_position_embeddings=(
            CONTEXT
        ),

        hidden_act="silu",

        rms_norm_eps=1e-5,

        rope_theta=10000.0,

        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,

        initializer_range=0.02,

        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,

        tie_word_embeddings=True,

        use_cache=False,
    )

    model = LlamaForCausalLM(
        config
    )

    n_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    tied = (
        model.model.embed_tokens
        .weight.data_ptr()
        ==
        model.lm_head
        .weight.data_ptr()
    )

    print(
        "\n=== SUTRADHAR-1B ==="
    )

    print(
        "parameters:",
        f"{n_params:,}",
    )

    print(
        "trainable:",
        f"{trainable:,}",
    )

    print(
        "embedding/head tied:",
        tied,
    )

    print(
        "hidden size:",
        HIDDEN_SIZE,
    )

    print(
        "layers:",
        NUM_LAYERS,
    )

    print(
        "attention heads:",
        NUM_HEADS,
    )

    print(
        "KV heads:",
        NUM_KV_HEADS,
    )

    print(
        "FFN intermediate:",
        INTERMEDIATE_SIZE,
    )

    print(
        "context:",
        CONTEXT,
    )

    if n_params != EXPECTED_PARAMETERS:
        raise RuntimeError(
            "Unexpected parameter count: "
            f"{n_params:,}"
        )

    if not tied:
        raise RuntimeError(
            "Embedding/head are not tied"
        )

    # Keep master model parameters FP32.
    # Forward/backward uses BF16 autocast.
    model.to("cuda")

    model.config.use_cache = False

    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False
            }
        )

    except TypeError:
        model.gradient_checkpointing_enable()

    return model


# ============================================================
# LR SCHEDULE
# ============================================================

def make_scheduler(
    optimizer,
    total_steps,
):
    warmup = min(
        WARMUP_STEPS,
        max(1, total_steps - 1)
    )

    def fn(step):
        if step < warmup:
            return (
                step + 1
            ) / warmup

        progress = (
            step - warmup
        ) / max(
            1,
            total_steps - warmup
        )

        progress = min(
            1.0,
            max(0.0, progress)
        )

        cosine = (
            0.5
            * (
                1.0
                + math.cos(
                    math.pi
                    * progress
                )
            )
        )

        return (
            MIN_LR_RATIO
            + (
                1.0
                - MIN_LR_RATIO
            )
            * cosine
        )

    scheduler = (
        torch.optim.lr_scheduler
        .LambdaLR(
            optimizer,
            fn,
        )
    )

    print(
        "warmup steps:",
        warmup,
    )

    return scheduler


# ============================================================
# VALIDATION
# ============================================================

def fixed_validation_indices(
    validation,
):
    result = {}

    for i, lang in enumerate(
        LANGUAGES
    ):
        rng = np.random.default_rng(
            SEED + 1000 + i
        )

        result[lang] = (
            rng.permutation(
                len(validation[lang])
            )[
                :EVAL_BLOCKS_PER_LANG
            ]
        )

    return result


@torch.no_grad()
def evaluate(
    model,
    validation,
    val_indices,
):
    model.eval()

    per_language = {}

    for lang in LANGUAGES:
        indices = val_indices[lang]

        total_loss = 0.0
        total_sequences = 0

        for start in range(
            0,
            len(indices),
            EVAL_MICRO_BATCH,
        ):
            idx = indices[
                start:
                start + EVAL_MICRO_BATCH
            ]

            x = np.asarray(
                validation[lang][idx],
                dtype=np.int64,
            )

            batch = torch.from_numpy(
                x
            ).to(
                "cuda",
                non_blocking=True,
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                out = model(
                    input_ids=batch,
                    labels=batch,
                    use_cache=False,
                )

            n = batch.shape[0]

            total_loss += (
                float(
                    out.loss
                    .detach()
                    .float()
                    .cpu()
                )
                * n
            )

            total_sequences += n

        loss = (
            total_loss
            / total_sequences
        )

        per_language[lang] = loss

    # Exactly the same number of blocks
    # evaluated for every language.
    overall = sum(
        per_language.values()
    ) / len(LANGUAGES)

    model.train()

    return (
        overall,
        per_language,
    )


# ============================================================
# GENERATION
# ============================================================

@torch.no_grad()
def generation_probes(
    model,
    tokenizer,
):
    model.eval()

    print(
        "\n=== GENERATION PROBES ==="
    )

    for prompt in PROBES:
        ids = tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )

        ids = [
            BOS_ID,
            *ids,
        ]

        x = torch.tensor(
            [ids],
            dtype=torch.long,
            device="cuda",
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            y = model.generate(
                input_ids=x,

                max_new_tokens=64,

                do_sample=False,

                use_cache=True,

                eos_token_id=EOS_ID,

                pad_token_id=PAD_ID,
            )

        continuation = y[
            0,
            x.shape[1]:
        ]

        print(
            "\nPROMPT:",
            prompt,
        )

        print(
            "OUTPUT:",
            tokenizer.decode(
                continuation,
                skip_special_tokens=True,
            ),
        )

    model.train()


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    step,
    consumed_blocks,
    total_blocks,
    total_steps,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = Path(
        str(path) + ".tmp"
    )

    state = {
        "step":
            step,

        "consumed_blocks":
            consumed_blocks,

        "total_blocks":
            total_blocks,

        "total_steps":
            total_steps,

        "model":
            model.state_dict(),

        "optimizer":
            optimizer.state_dict(),

        "scheduler":
            scheduler.state_dict(),

        "python_rng":
            random.getstate(),

        "numpy_rng":
            np.random.get_state(),

        "torch_rng":
            torch.get_rng_state(),

        "cuda_rng":
            torch.cuda.get_rng_state_all(),

        "seed":
            SEED,
    }

    print(
        "\n[checkpoint] writing:",
        path,
    )

    torch.save(
        state,
        tmp,
    )

    os.replace(
        tmp,
        path,
    )

    print(
        "[checkpoint] complete "
        f"step={step:,} "
        f"blocks={consumed_blocks:,}"
    )


def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    total_blocks,
    total_steps,
):
    print(
        "\n[RESUME] loading:",
        path,
    )

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if (
        int(ckpt["total_blocks"])
        != total_blocks
    ):
        raise RuntimeError(
            "Checkpoint/data block "
            "count mismatch"
        )

    if (
        int(ckpt["total_steps"])
        != total_steps
    ):
        raise RuntimeError(
            "Checkpoint schedule mismatch"
        )

    model.load_state_dict(
        ckpt["model"]
    )

    optimizer.load_state_dict(
        ckpt["optimizer"]
    )

    scheduler.load_state_dict(
        ckpt["scheduler"]
    )

    random.setstate(
        ckpt["python_rng"]
    )

    np.random.set_state(
        ckpt["numpy_rng"]
    )

    torch.set_rng_state(
        ckpt["torch_rng"]
    )

    torch.cuda.set_rng_state_all(
        ckpt["cuda_rng"]
    )

    step = int(
        ckpt["step"]
    )

    consumed = int(
        ckpt["consumed_blocks"]
    )

    print(
        "[RESUME] step:",
        step,
    )

    print(
        "[RESUME] consumed blocks:",
        consumed,
    )

    return (
        step,
        consumed,
    )


# ============================================================
# EVALUATION REPORT
# ============================================================

def print_eval(
    prefix,
    overall,
    per_language,
):
    print(
        f"\n=== {prefix} ==="
    )

    print(
        "overall loss:",
        f"{overall:.6f}",
    )

    print(
        "overall PPL:",
        f"{math.exp(min(overall,20)):.3f}",
    )

    for lang in LANGUAGES:
        value = per_language[lang]

        print(
            f"{lang:10s}"
            f"loss={value:.6f} "
            f"ppl="
            f"{math.exp(min(value,20)):.3f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():
    a = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA required"
        )

    seed_everything(SEED)

    torch.set_float32_matmul_precision(
        "high"
    )

    print("=== DEVICE ===")

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

    print(
        "BF16 supported:",
        torch.cuda.is_bf16_supported(),
    )

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "BF16 required"
        )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    with open(
        META_FILE,
        encoding="utf-8",
    ) as f:
        meta = json.load(f)

    if (
        int(meta["total_tokens"])
        != 999_999_488
    ):
        raise RuntimeError(
            "Expected exactly "
            "999,999,488 training tokens"
        )

    if (
        int(meta["vocab_size"])
        != VOCAB_SIZE
    ):
        raise RuntimeError(
            "Metadata vocab mismatch"
        )

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    (
        train,
        validation,
    ) = load_data(meta)

    total_blocks = sum(
        len(train[x])
        for x in LANGUAGES
    )

    total_tokens = (
        total_blocks
        * CONTEXT
    )

    total_steps = math.ceil(
        total_blocks
        / EFFECTIVE_BLOCKS
    )

    print(
        "\n=== TRAINING PLAN ==="
    )

    print(
        "parameters:",
        f"{EXPECTED_PARAMETERS:,}",
    )

    print(
        "training blocks:",
        f"{total_blocks:,}",
    )

    print(
        "training tokens:",
        f"{total_tokens:,}",
    )

    print(
        "micro batch:",
        MICRO_BATCH,
    )

    print(
        "gradient accumulation:",
        GRAD_ACCUM,
    )

    print(
        "effective blocks/update:",
        EFFECTIVE_BLOCKS,
    )

    print(
        "tokens/full update:",
        f"{TOKENS_PER_FULL_STEP:,}",
    )

    print(
        "optimizer steps:",
        f"{total_steps:,}",
    )

    print(
        "peak LR:",
        PEAK_LR,
    )

    # --------------------------------------------------------
    # Deterministic global block order
    # --------------------------------------------------------

    rng = np.random.default_rng(
        SEED
    )

    order = rng.permutation(
        total_blocks
    )

    boundaries = build_boundaries(
        train
    )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = (
        PreTrainedTokenizerFast
        .from_pretrained(
            TOKENIZER_DIR
        )
    )

    if len(tokenizer) != VOCAB_SIZE:
        raise RuntimeError(
            "Tokenizer length mismatch"
        )

    if (
        tokenizer.bos_token_id != BOS_ID
        or tokenizer.eos_token_id
        != EOS_ID
        or tokenizer.pad_token_id
        != PAD_ID
    ):
        raise RuntimeError(
            "Tokenizer special-ID mismatch"
        )

    print(
        "\nTokenizer:",
        len(tokenizer),
        "tokens",
    )

    print(
        "BOS/EOS/PAD:",
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_model()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    try:
        optimizer = torch.optim.AdamW(
            model.parameters(),

            lr=PEAK_LR,

            betas=BETAS,

            eps=EPS,

            weight_decay=WEIGHT_DECAY,

            fused=True,
        )

        print(
            "optimizer: fused AdamW"
        )

    except Exception as e:
        print(
            "fused AdamW unavailable:",
            repr(e),
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),

            lr=PEAK_LR,

            betas=BETAS,

            eps=EPS,

            weight_decay=WEIGHT_DECAY,
        )

        print(
            "optimizer: standard AdamW"
        )

    scheduler = make_scheduler(
        optimizer,
        total_steps,
    )

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    run_dir = (
        RUN_ROOT
        / a.run_name
    )

    final_dir = (
        run_dir
        / "final_model"
    )

    checkpoint = (
        CHECKPOINT_ROOT
        / a.run_name
        / "latest.pt"
    )

    history_file = (
        run_dir
        / "eval_history.jsonl"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Prevent accidental overwrite.
    if (
        checkpoint.exists()
        and not a.resume
    ):
        raise RuntimeError(
            "\nA resumable checkpoint "
            "already exists:\n"
            f"{checkpoint}\n\n"
            "Use --resume instead of "
            "starting over."
        )

    if (
        a.resume
        and not checkpoint.exists()
    ):
        raise RuntimeError(
            "--resume requested but "
            "checkpoint does not exist"
        )

    # --------------------------------------------------------
    # Validation sample
    # --------------------------------------------------------

    val_indices = (
        fixed_validation_indices(
            validation
        )
    )

    # --------------------------------------------------------
    # Resume / fresh
    # --------------------------------------------------------

    step = 0
    consumed_blocks = 0

    if a.resume:
        (
            step,
            consumed_blocks,
        ) = load_checkpoint(
            checkpoint,
            model,
            optimizer,
            scheduler,
            total_blocks,
            total_steps,
        )

    else:
        print(
            "\n=== BASELINE VALIDATION ==="
        )

        overall, per_lang = (
            evaluate(
                model,
                validation,
                val_indices,
            )
        )

        print_eval(
            "BASELINE VALIDATION",
            overall,
            per_lang,
        )

        with open(
            history_file,
            "w",
            encoding="utf-8",
        ) as f:
            f.write(
                json.dumps({
                    "step": 0,
                    "tokens_seen": 0,
                    "overall_loss":
                        overall,
                    "per_language":
                        per_lang,
                })
                + "\n"
            )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print(
        "\n================================"
    )

    print(
        " ACTUAL SUTRADHAR-1B TRAINING"
    )

    print(
        "================================"
    )

    model.train()

    window_start_time = time.time()
    window_start_blocks = (
        consumed_blocks
    )

    while (
        consumed_blocks
        < total_blocks
    ):

        group_end = min(
            consumed_blocks
            + EFFECTIVE_BLOCKS,
            total_blocks,
        )

        group_indices = order[
            consumed_blocks:
            group_end
        ]

        group_size = len(
            group_indices
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        weighted_loss = 0.0

        for micro_start in range(
            0,
            group_size,
            MICRO_BATCH,
        ):
            micro_indices = (
                group_indices[
                    micro_start:
                    micro_start
                    + MICRO_BATCH
                ]
            )

            batch = fetch_batch(
                train,
                boundaries,
                micro_indices,
            )

            # Since all examples have exactly
            # 2048 tokens, sequence weighting
            # equals token weighting.
            micro_weight = (
                len(micro_indices)
                / group_size
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                out = model(
                    input_ids=batch,
                    labels=batch,
                    use_cache=False,
                )

                loss = out.loss

            (
                loss
                * micro_weight
            ).backward()

            weighted_loss += (
                float(
                    loss
                    .detach()
                    .float()
                    .cpu()
                )
                * micro_weight
            )

            del (
                out,
                loss,
                batch,
            )

        grad_norm = (
            torch.nn.utils
            .clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM,
            )
        )

        optimizer.step()
        scheduler.step()

        consumed_blocks = (
            group_end
        )

        step += 1

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        if (
            step == 1
            or step % LOG_EVERY == 0
            or consumed_blocks
            == total_blocks
        ):
            torch.cuda.synchronize()

            now = time.time()

            delta_blocks = (
                consumed_blocks
                - window_start_blocks
            )

            delta_tokens = (
                delta_blocks
                * CONTEXT
            )

            elapsed = max(
                1e-6,
                now
                - window_start_time
            )

            tok_per_sec = (
                delta_tokens
                / elapsed
            )

            progress = (
                consumed_blocks
                / total_blocks
                * 100
            )

            lrs = (
                scheduler
                .get_last_lr()
            )

            memory = (
                torch.cuda
                .max_memory_allocated()
                / 1024**3
            )

            print(
                f"step={step:,}/"
                f"{total_steps:,} "
                f"loss={weighted_loss:.4f} "
                f"grad={float(grad_norm):.4f} "
                f"lr={lrs[0]:.3e} "
                f"tokens="
                f"{consumed_blocks*CONTEXT:,}/"
                f"{total_tokens:,} "
                f"progress={progress:.2f}% "
                f"tok/s={tok_per_sec:,.0f} "
                f"max_mem={memory:.1f}GiB"
            )

            window_start_time = now
            window_start_blocks = (
                consumed_blocks
            )

        # ----------------------------------------------------
        # Checkpoint
        # ----------------------------------------------------

        if (
            a.save_every > 0
            and step
            % a.save_every == 0
        ):
            save_checkpoint(
                checkpoint,
                model,
                optimizer,
                scheduler,
                step,
                consumed_blocks,
                total_blocks,
                total_steps,
            )

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        if (
            a.eval_every > 0
            and step
            % a.eval_every == 0
            and consumed_blocks
            < total_blocks
        ):
            overall, per_lang = (
                evaluate(
                    model,
                    validation,
                    val_indices,
                )
            )

            print_eval(
                f"EVAL STEP {step}",
                overall,
                per_lang,
            )

            generation_probes(
                model,
                tokenizer,
            )

            with open(
                history_file,
                "a",
                encoding="utf-8",
            ) as f:
                f.write(
                    json.dumps({
                        "step":
                            step,

                        "tokens_seen":
                            consumed_blocks
                            * CONTEXT,

                        "overall_loss":
                            overall,

                        "per_language":
                            per_lang,
                    })
                    + "\n"
                )

    # --------------------------------------------------------
    # Final resumable state
    # --------------------------------------------------------

    save_checkpoint(
        checkpoint,
        model,
        optimizer,
        scheduler,
        step,
        consumed_blocks,
        total_blocks,
        total_steps,
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    overall, per_lang = (
        evaluate(
            model,
            validation,
            val_indices,
        )
    )

    print_eval(
        "FINAL VALIDATION",
        overall,
        per_lang,
    )

    generation_probes(
        model,
        tokenizer,
    )

    with open(
        history_file,
        "a",
        encoding="utf-8",
    ) as f:
        f.write(
            json.dumps({
                "step":
                    step,

                "tokens_seen":
                    consumed_blocks
                    * CONTEXT,

                "overall_loss":
                    overall,

                "per_language":
                    per_lang,

                "final":
                    True,
            })
            + "\n"
        )

    # --------------------------------------------------------
    # Save final model
    # --------------------------------------------------------

    if final_dir.exists():
        shutil.rmtree(
            final_dir
        )

    final_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_pretrained(
        final_dir,

        safe_serialization=True,

        max_shard_size="4GB",
    )

    tokenizer.save_pretrained(
        final_dir
        / "tokenizer"
    )

    metrics = {
        "model":
            "SUTRADHAR-1B-native",

        "parameters":
            EXPECTED_PARAMETERS,

        "vocab_size":
            VOCAB_SIZE,

        "hidden_size":
            HIDDEN_SIZE,

        "layers":
            NUM_LAYERS,

        "attention_heads":
            NUM_HEADS,

        "kv_heads":
            NUM_KV_HEADS,

        "intermediate_size":
            INTERMEDIATE_SIZE,

        "context":
            CONTEXT,

        "total_blocks":
            total_blocks,

        "training_tokens":
            total_tokens,

        "optimizer_steps":
            step,

        "micro_batch":
            MICRO_BATCH,

        "gradient_accumulation":
            GRAD_ACCUM,

        "peak_lr":
            PEAK_LR,

        "final_validation_loss":
            overall,

        "final_per_language":
            per_lang,

        "final_model":
            str(final_dir),

        "checkpoint":
            str(checkpoint),
    }

    with open(
        run_dir / "metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metrics,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        "\n================================"
    )

    print(
        " SUTRADHAR-1B PRETRAINING DONE"
    )

    print(
        "================================"
    )

    print(
        "tokens trained:",
        f"{total_tokens:,}",
    )

    print(
        "optimizer steps:",
        f"{step:,}",
    )

    print(
        "final model:",
        final_dir,
    )

    print(
        "checkpoint:",
        checkpoint,
    )

    print(
        "metrics:",
        run_dir
        / "metrics.json",
    )


if __name__ == "__main__":
    main()
