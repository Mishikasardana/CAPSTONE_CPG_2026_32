import argparse
import json
import math
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)


# ============================================================
# PATHS
# ============================================================

TRAIN_BIN = Path("native_smoke/train_512.bin")
VAL_BIN = Path("native_smoke/validation_512.bin")
META_FILE = Path("native_smoke/meta.json")

TOKENIZER_DIR = Path("tokenizer/sutradhar_hf")

RUNS_ROOT = Path("runs")
CHECKPOINT_ROOT = Path("/root/sutradhar_checkpoints")

# ============================================================
# NATIVE ARCHITECTURE
# ============================================================

VOCAB_SIZE = 32000

HIDDEN_SIZE = 768
NUM_LAYERS = 12
NUM_HEADS = 12
NUM_KV_HEADS = 4
INTERMEDIATE_SIZE = 2048

MAX_POSITION_EMBEDDINGS = 2048

BOS_ID = 0
EOS_ID = 1
PAD_ID = 2

BLOCK_SIZE = 512

# ============================================================
# TRAINING
# ============================================================

SEED = 20260930

MICRO_BATCH = 16
GRAD_ACCUM = 2
EFFECTIVE_BATCH = MICRO_BATCH * GRAD_ACCUM

LR = 3e-4
WEIGHT_DECAY = 0.1
MAX_GRAD_NORM = 1.0

WARMUP_STEPS = 20

PROBES = [
    "भारत की राजधानी",
    "ਪੰਜਾਬ ਵਿੱਚ ਅੱਜ",
    "Aaj university mein",
    "आज meeting ke baad",
    "The purpose of this experiment is",
]


def args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--run-name",
        default="native_100m_smoke",
    )

    p.add_argument(
        "--max-steps",
        type=int,
        default=120,
    )

    p.add_argument(
        "--save-every",
        type=int,
        default=40,
    )

    p.add_argument(
        "--eval-every",
        type=int,
        default=40,
    )

    p.add_argument(
        "--resume",
        action="store_true",
    )

    return p.parse_args()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_blocks(path):
    arr = np.memmap(
        path,
        dtype=np.uint16,
        mode="r",
    )

    if len(arr) % BLOCK_SIZE != 0:
        raise RuntimeError(
            f"{path}: token count not divisible "
            f"by {BLOCK_SIZE}"
        )

    return arr.reshape(
        -1,
        BLOCK_SIZE,
    )


def make_model():
    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,

        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,

        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,

        max_position_embeddings=(
            MAX_POSITION_EMBEDDINGS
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

        # Important: native input/output lexical
        # interface shares the same vocabulary matrix.
        tie_word_embeddings=True,

        use_cache=False,
    )

    model = LlamaForCausalLM(config)

    return model


def make_batch(blocks, indices):
    x = np.asarray(
        blocks[indices],
        dtype=np.int64,
    )

    return torch.from_numpy(x).to(
        "cuda",
        non_blocking=True,
    )


@torch.no_grad()
def evaluate(model, val_blocks):
    model.eval()

    total_nll = 0.0
    total_tokens = 0

    batch_size = 32

    for start in range(
        0,
        len(val_blocks),
        batch_size,
    ):
        stop = min(
            start + batch_size,
            len(val_blocks),
        )

        idx = np.arange(
            start,
            stop,
        )

        batch = make_batch(
            val_blocks,
            idx,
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

        predicted = (
            batch.shape[0]
            * (batch.shape[1] - 1)
        )

        total_nll += (
            float(
                out.loss
                .detach()
                .float()
                .cpu()
            )
            * predicted
        )

        total_tokens += predicted

    model.train()

    loss = (
        total_nll
        / total_tokens
    )

    return loss


@torch.no_grad()
def generate_probes(model, tok):
    model.eval()

    print("\n=== GENERATION PROBES ===")

    for prompt in PROBES:
        ids = tok.encode(
            prompt,
            add_special_tokens=False,
        )

        ids = (
            [BOS_ID]
            + ids
        )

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
                max_new_tokens=48,
                do_sample=False,
                use_cache=True,
                eos_token_id=EOS_ID,
                pad_token_id=PAD_ID,
            )

        continuation = y[
            0,
            x.shape[1]:
        ].tolist()

        print("\nPROMPT:", prompt)

        print(
            "OUTPUT:",
            tok.decode(
                continuation,
                skip_special_tokens=True,
            ),
        )

    model.train()


def make_scheduler(
    optimizer,
    max_steps,
):
    warmup = min(
        WARMUP_STEPS,
        max(1, max_steps // 4),
    )

    def schedule(step):
        if step < warmup:
            return (
                step + 1
            ) / warmup

        progress = (
            step - warmup
        ) / max(
            1,
            max_steps - warmup,
        )

        cosine = (
            0.5
            * (
                1.0
                + math.cos(
                    math.pi * progress
                )
            )
        )

        # Finish at 10% of peak LR.
        return (
            0.1
            + 0.9 * cosine
        )

    return (
        torch.optim.lr_scheduler
        .LambdaLR(
            optimizer,
            schedule,
        )
    )


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    step,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = Path(
        str(path) + ".tmp"
    )

    state = {
        "step": step,
        "model": model.state_dict(),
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
    }

    torch.save(
        state,
        temp,
    )

    os.replace(
        temp,
        path,
    )

    print(
        f"[checkpoint] step {step}: {path}"
    )


def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
):
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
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

    print(
        "[RESUME] step:",
        step,
    )

    return step


def main():
    a = args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA required."
        )

    seed_all(SEED)

    print("=== DEVICE ===")
    print(
        torch.cuda.get_device_name(0)
    )
    print(
        "BF16:",
        torch.cuda.is_bf16_supported()
    )

    # --------------------------------------------------------
    # Verify cache
    # --------------------------------------------------------

    with open(
        META_FILE,
        encoding="utf-8",
    ) as f:
        meta = json.load(f)

    print("\n=== CACHE ===")
    print(
        "train counts:",
        meta["train_counts"],
    )
    print(
        "validation counts:",
        meta["validation_counts"],
    )

    train_blocks = load_blocks(
        TRAIN_BIN
    )

    val_blocks = load_blocks(
        VAL_BIN
    )

    print(
        "train blocks:",
        len(train_blocks),
    )
    print(
        "validation blocks:",
        len(val_blocks),
    )

    full_steps = (
        len(train_blocks)
        // EFFECTIVE_BATCH
    )

    max_steps = min(
        a.max_steps,
        full_steps,
    )

    print(
        "effective batch:",
        EFFECTIVE_BATCH,
    )

    print(
        "tokens/optimizer-step:",
        EFFECTIVE_BATCH
        * BLOCK_SIZE,
    )

    print(
        "full one-pass steps:",
        full_steps,
    )

    print(
        "this run:",
        max_steps,
    )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tok = (
        PreTrainedTokenizerFast
        .from_pretrained(
            TOKENIZER_DIR
        )
    )

    print("\n=== TOKENIZER ===")
    print("length:", len(tok))
    print(
        "bos/eos/pad:",
        tok.bos_token_id,
        tok.eos_token_id,
        tok.pad_token_id,
    )

    if len(tok) != VOCAB_SIZE:
        raise RuntimeError(
            "Tokenizer vocab mismatch."
        )

    # --------------------------------------------------------
    # Fresh native model
    # --------------------------------------------------------

    print(
        "\n=== INITIALIZE NATIVE MODEL ==="
    )

    model = make_model()

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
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
        "parameters:",
        f"{total_params:,}",
    )

    print(
        "trainable:",
        f"{trainable_params:,}",
    )

    print(
        "embedding/head tied:",
        tied,
    )

    print(
        "hidden:",
        HIDDEN_SIZE,
    )
    print(
        "layers:",
        NUM_LAYERS,
    )
    print(
        "heads:",
        NUM_HEADS,
    )
    print(
        "kv heads:",
        NUM_KV_HEADS,
    )
    print(
        "intermediate:",
        INTERMEDIATE_SIZE,
    )

    # Around 100.1M expected.
    if not (
        95_000_000
        <= total_params
        <= 110_000_000
    ):
        raise RuntimeError(
            "Unexpected parameter count: "
            f"{total_params}"
        )

    # Keep FP32 master weights.
    # BF16 is used through autocast.
    model.to("cuda")
    model.config.use_cache = False

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = make_scheduler(
        optimizer,
        max_steps,
    )

    # --------------------------------------------------------
    # Deterministic block ordering
    # --------------------------------------------------------

    rng = np.random.default_rng(
        SEED
    )

    order = rng.permutation(
        len(train_blocks)
    )

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    run_dir = (
        RUNS_ROOT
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

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    step = 0

    if a.resume:
        if not checkpoint.exists():
            raise RuntimeError(
                f"No checkpoint: {checkpoint}"
            )

        step = load_checkpoint(
            checkpoint,
            model,
            optimizer,
            scheduler,
        )

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    if step == 0:
        print(
            "\n=== BASELINE VALIDATION ==="
        )

        baseline = evaluate(
            model,
            val_blocks,
        )

        print(
            "validation loss:",
            baseline,
        )

        print(
            "validation PPL:",
            math.exp(
                min(
                    baseline,
                    20.0,
                )
            ),
        )

        print(
            "random-uniform reference ln(V):",
            math.log(VOCAB_SIZE),
        )

        generate_probes(
            model,
            tok,
        )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\n=== TRAINING ===")

    model.train()

    while step < max_steps:

        optimizer.zero_grad(
            set_to_none=True
        )

        loss_sum = 0.0

        for accum in range(
            GRAD_ACCUM
        ):
            block_start = (
                step * EFFECTIVE_BATCH
                + accum * MICRO_BATCH
            )

            indices = order[
                block_start:
                block_start + MICRO_BATCH
            ]

            if len(indices) != MICRO_BATCH:
                raise RuntimeError(
                    "Short training batch."
                )

            batch = make_batch(
                train_blocks,
                indices,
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
                / GRAD_ACCUM
            ).backward()

            loss_sum += float(
                loss
                .detach()
                .float()
                .cpu()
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

        step += 1

        avg_loss = (
            loss_sum
            / GRAD_ACCUM
        )

        lr = (
            scheduler
            .get_last_lr()[0]
        )

        if (
            step == 1
            or step % 10 == 0
            or step == max_steps
        ):
            print(
                f"step={step}/{max_steps} "
                f"loss={avg_loss:.4f} "
                f"grad={float(grad_norm):.4f} "
                f"lr={lr:.3e}"
            )

        if (
            a.save_every > 0
            and step % a.save_every == 0
        ):
            save_checkpoint(
                checkpoint,
                model,
                optimizer,
                scheduler,
                step,
            )

        if (
            a.eval_every > 0
            and step % a.eval_every == 0
            and step < max_steps
        ):
            val = evaluate(
                model,
                val_blocks,
            )

            print(
                f"[eval step={step}] "
                f"val_loss={val:.6f} "
                f"ppl={math.exp(min(val,20)):.3f}"
            )

    # --------------------------------------------------------
    # End state
    # --------------------------------------------------------

    save_checkpoint(
        checkpoint,
        model,
        optimizer,
        scheduler,
        step,
    )

    print(
        "\n=== FINAL VALIDATION ==="
    )

    final_val = evaluate(
        model,
        val_blocks,
    )

    print(
        "validation loss:",
        final_val,
    )

    print(
        "validation PPL:",
        math.exp(
            min(
                final_val,
                20.0,
            )
        ),
    )

    generate_probes(
        model,
        tok,
    )

    # --------------------------------------------------------
    # Save model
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
    )

    tok.save_pretrained(
        final_dir / "tokenizer"
    )

    metrics = {
        "architecture":
            "SUTRADHAR-native-Llama-style",

        "parameters":
            total_params,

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

        "block_size":
            BLOCK_SIZE,

        "effective_batch":
            EFFECTIVE_BATCH,

        "max_steps":
            max_steps,

        "tokens_seen":
            max_steps
            * EFFECTIVE_BATCH
            * BLOCK_SIZE,

        "learning_rate":
            LR,

        "final_validation_loss":
            final_val,

        "final_validation_ppl":
            math.exp(
                min(
                    final_val,
                    20.0,
                )
            ),

        "checkpoint":
            str(checkpoint),

        "final_model":
            str(final_dir),
    }

    with open(
        run_dir / "metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metrics,
            f,
            indent=2,
        )

    print("\n=== COMPLETE ===")
    print(
        "model:",
        final_dir,
    )
    print(
        "metrics:",
        run_dir / "metrics.json",
    )
    print(
        "checkpoint:",
        checkpoint,
    )


if __name__ == "__main__":
    main()
