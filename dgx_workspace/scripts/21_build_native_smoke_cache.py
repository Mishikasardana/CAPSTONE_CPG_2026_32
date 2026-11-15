import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


# ============================================================
# VERIFIED INPUTS
# ============================================================

RAW_TRAIN = Path(
    "/workspace/Capstone/onboarding_2026-09-18/"
    "SUTRADHAR_GPU/restored/CAPSTONE/data/"
    "balanced_ablation_train.jsonl"
)

HINGLISH = Path(
    "phase1e/hinglish_clean_pool_refined.jsonl"
)

HI_PA_VALIDATION = Path(
    "data/eval_clean/validation_clean_v2.jsonl"
)

TOKENIZER_FILE = Path(
    "tokenizer/ref_stage2.json"
)

OUT_DIR = Path("native_smoke")

TRAIN_DOCS = OUT_DIR / "train_docs.jsonl"
VAL_DOCS = OUT_DIR / "validation_docs.jsonl"

TRAIN_BIN = OUT_DIR / "train_512.bin"
VAL_BIN = OUT_DIR / "validation_512.bin"

META_FILE = OUT_DIR / "meta.json"


EXPECTED_TRAIN_SHA = (
    "7d1a533c604cb6dfe6156c536ec74d9c"
    "397ad9d75de7ac0fd93d28db174781c9"
)

EXPECTED_TOKENIZER_SHA = (
    "3b7ba13f19653d1dd7b407f63169db20"
    "a18146fb0959268b5af487efe58cb952"
)

SEED = 20260930

TRAIN_PER_LANG = 17000
VAL_PER_LANG = 458

BLOCK_SIZE = 512

BOS_ID = 0
EOS_ID = 1
PAD_ID = 2

VOCAB_SIZE = 32000


# ============================================================
# HELPERS
# ============================================================

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def reservoir_sample_by_lang(
    path,
    target_langs,
    n_per_lang,
    seed,
):
    rng = random.Random(seed)

    reservoirs = {
        lang: []
        for lang in target_langs
    }

    seen = Counter()

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        for line_no, line in enumerate(f, 1):

            if not line.strip():
                continue

            x = json.loads(line)

            lang = str(
                x.get("lang", "")
            ).lower()

            if lang not in reservoirs:
                continue

            text = str(
                x.get("text", "")
            ).strip()

            if not text:
                continue

            seen[lang] += 1

            row = {
                "text": text,
                "lang": lang,
                "source": x.get(
                    "source",
                    ""
                ),
                "source_line": line_no,
            }

            bucket = reservoirs[lang]

            if len(bucket) < n_per_lang:
                bucket.append(row)

            else:
                j = rng.randrange(
                    seen[lang]
                )

                if j < n_per_lang:
                    bucket[j] = row

    for lang in target_langs:
        if len(
            reservoirs[lang]
        ) < n_per_lang:

            raise RuntimeError(
                f"{path}: wanted "
                f"{n_per_lang} {lang} rows, "
                f"found {len(reservoirs[lang])}"
            )

    return reservoirs, seen


def write_jsonl(path, rows):
    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        for x in rows:
            f.write(
                json.dumps(
                    x,
                    ensure_ascii=False,
                )
                + "\n"
            )


# ============================================================
# VERIFY INPUTS
# ============================================================

print("=== VERIFY INPUTS ===")

for p in [
    RAW_TRAIN,
    HINGLISH,
    HI_PA_VALIDATION,
    TOKENIZER_FILE,
]:
    if not p.exists():
        raise FileNotFoundError(p)

    print(
        p,
        f"{p.stat().st_size / 1024**2:.2f} MB",
    )


train_sha = sha256(RAW_TRAIN)
tok_sha = sha256(TOKENIZER_FILE)

print("\nraw train SHA256:")
print(train_sha)

print("\ntokenizer SHA256:")
print(tok_sha)

if train_sha != EXPECTED_TRAIN_SHA:
    raise RuntimeError(
        "Raw training dataset SHA256 mismatch."
    )

if tok_sha != EXPECTED_TOKENIZER_SHA:
    raise RuntimeError(
        "Tokenizer SHA256 mismatch."
    )

print("\n[OK] hashes verified")


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("\n=== TOKENIZER ===")

tok = Tokenizer.from_file(
    str(TOKENIZER_FILE)
)

if tok.get_vocab_size() != VOCAB_SIZE:
    raise RuntimeError(
        f"Expected vocab {VOCAB_SIZE}, "
        f"got {tok.get_vocab_size()}"
    )

print("vocab size:", tok.get_vocab_size())

print(
    "special IDs:",
    {
        "bos": BOS_ID,
        "eos": EOS_ID,
        "pad": PAD_ID,
    },
)

print(
    "special tokens:",
    {
        "bos": tok.id_to_token(BOS_ID),
        "eos": tok.id_to_token(EOS_ID),
        "pad": tok.id_to_token(PAD_ID),
    },
)


# ============================================================
# TRAIN: HINDI + PUNJABI
# ============================================================

print(
    "\n=== SAMPLE RAW HINDI + PUNJABI TRAIN ==="
)

train_native, raw_counts = (
    reservoir_sample_by_lang(
        RAW_TRAIN,
        {"hi", "pa"},
        TRAIN_PER_LANG,
        SEED,
    )
)

print(
    "raw source counts:",
    dict(raw_counts),
)

print(
    "selected hi:",
    len(train_native["hi"]),
)

print(
    "selected pa:",
    len(train_native["pa"]),
)


# ============================================================
# HINGLISH:
# 17,000 TRAIN + 458 VALIDATION
# ============================================================

print(
    "\n=== SPLIT CLEAN HINGLISH ==="
)

hinglish_rows = []

with open(
    HINGLISH,
    "r",
    encoding="utf-8",
) as f:

    for line in f:
        if not line.strip():
            continue

        x = json.loads(line)

        text = str(
            x.get("text", "")
        ).strip()

        if not text:
            continue

        hinglish_rows.append({
            "text": text,
            "lang": "hinglish",
            "source": x.get(
                "source",
                "l3cube_hingcorpus_train",
            ),
            "source_line": x.get(
                "source_line"
            ),
        })


required_hinglish = (
    TRAIN_PER_LANG
    + VAL_PER_LANG
)

if len(hinglish_rows) < required_hinglish:
    raise RuntimeError(
        f"Need {required_hinglish} "
        f"Hinglish rows, "
        f"found {len(hinglish_rows)}"
    )

hinglish_rng = random.Random(
    SEED + 1
)

hinglish_rng.shuffle(
    hinglish_rows
)

hinglish_train = (
    hinglish_rows[
        :TRAIN_PER_LANG
    ]
)

hinglish_val = (
    hinglish_rows[
        TRAIN_PER_LANG:
        TRAIN_PER_LANG + VAL_PER_LANG
    ]
)

print(
    "clean Hinglish available:",
    len(hinglish_rows),
)

print(
    "Hinglish train:",
    len(hinglish_train),
)

print(
    "Hinglish validation:",
    len(hinglish_val),
)


# ============================================================
# VALIDATION: HINDI + PUNJABI
# ============================================================

print(
    "\n=== SAMPLE CLEAN HI/PA VALIDATION ==="
)

val_native, val_source_counts = (
    reservoir_sample_by_lang(
        HI_PA_VALIDATION,
        {"hi", "pa"},
        VAL_PER_LANG,
        SEED + 2,
    )
)

print(
    "validation source counts:",
    dict(val_source_counts),
)

print(
    "validation hi:",
    len(val_native["hi"]),
)

print(
    "validation pa:",
    len(val_native["pa"]),
)


# ============================================================
# BUILD BALANCED DOCUMENT LISTS
# ============================================================

train_rows = (
    train_native["hi"]
    + train_native["pa"]
    + hinglish_train
)

val_rows = (
    val_native["hi"]
    + val_native["pa"]
    + hinglish_val
)

train_rng = random.Random(
    SEED + 3
)

val_rng = random.Random(
    SEED + 4
)

train_rng.shuffle(train_rows)
val_rng.shuffle(val_rows)


train_counts = Counter(
    x["lang"]
    for x in train_rows
)

val_counts = Counter(
    x["lang"]
    for x in val_rows
)

print("\n=== DOCUMENT SPLITS ===")

print(
    "train docs:",
    len(train_rows),
    dict(train_counts),
)

print(
    "validation docs:",
    len(val_rows),
    dict(val_counts),
)


OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

write_jsonl(
    TRAIN_DOCS,
    train_rows,
)

write_jsonl(
    VAL_DOCS,
    val_rows,
)


# ============================================================
# PACK WITH SUTRADHAR TOKENIZER
# ============================================================

def pack_documents(
    rows,
    output_path,
    label,
):
    buffer = []

    blocks = 0
    max_token_id = -1

    doc_token_lengths = []
    lang_token_totals = Counter()
    lang_doc_counts = Counter()

    with open(
        output_path,
        "wb",
    ) as out:

        for row in rows:
            text = row["text"]
            lang = row["lang"]

            # Explicitly disable tokenizer-added
            # special tokens. We add the canonical
            # SUTRADHAR BOS/EOS ourselves.
            ids = tok.encode(
                text,
                add_special_tokens=False,
            ).ids

            if ids:
                local_max = max(ids)

                if local_max >= VOCAB_SIZE:
                    raise RuntimeError(
                        f"Invalid token ID "
                        f"{local_max}"
                    )

                max_token_id = max(
                    max_token_id,
                    local_max,
                )

            document_ids = (
                [BOS_ID]
                + ids
                + [EOS_ID]
            )

            doc_token_lengths.append(
                len(document_ids)
            )

            lang_token_totals[
                lang
            ] += len(document_ids)

            lang_doc_counts[
                lang
            ] += 1

            buffer.extend(
                document_ids
            )

            while len(buffer) >= BLOCK_SIZE:

                block = np.asarray(
                    buffer[:BLOCK_SIZE],
                    dtype=np.uint16,
                )

                block.tofile(out)

                del buffer[:BLOCK_SIZE]

                blocks += 1

    dropped_tail = len(buffer)

    stats = {
        "label": label,
        "documents": len(rows),
        "blocks": blocks,
        "block_size": BLOCK_SIZE,
        "tokens_written": (
            blocks * BLOCK_SIZE
        ),
        "dropped_tail_tokens":
            dropped_tail,

        "max_token_id":
            max_token_id,

        "document_tokens": {
            "min":
                min(doc_token_lengths),

            "median":
                statistics.median(
                    doc_token_lengths
                ),

            "mean":
                statistics.mean(
                    doc_token_lengths
                ),

            "max":
                max(doc_token_lengths),
        },

        "language_document_counts":
            dict(lang_doc_counts),

        "language_token_totals":
            dict(lang_token_totals),
    }

    print(
        f"\n=== {label.upper()} PACK ==="
    )

    print(
        "documents:",
        stats["documents"],
    )

    print(
        "blocks:",
        stats["blocks"],
    )

    print(
        "tokens written:",
        stats["tokens_written"],
    )

    print(
        "dropped tail tokens:",
        dropped_tail,
    )

    print(
        "max token ID:",
        max_token_id,
    )

    print(
        "doc token length "
        "min/median/mean/max:",
        stats[
            "document_tokens"
        ]["min"],
        stats[
            "document_tokens"
        ]["median"],
        round(
            stats[
                "document_tokens"
            ]["mean"],
            3,
        ),
        stats[
            "document_tokens"
        ]["max"],
    )

    print(
        "language token totals:",
        dict(lang_token_totals),
    )

    return stats


train_stats = pack_documents(
    train_rows,
    TRAIN_BIN,
    "train",
)

val_stats = pack_documents(
    val_rows,
    VAL_BIN,
    "validation",
)


# ============================================================
# VERIFY BINARY FILE SHAPES
# ============================================================

print(
    "\n=== VERIFY PACKED FILES ==="
)

for path, stats in [
    (TRAIN_BIN, train_stats),
    (VAL_BIN, val_stats),
]:
    data = np.memmap(
        path,
        dtype=np.uint16,
        mode="r",
    )

    expected = (
        stats["blocks"]
        * BLOCK_SIZE
    )

    if len(data) != expected:
        raise RuntimeError(
            f"{path}: expected "
            f"{expected} tokens, "
            f"got {len(data)}"
        )

    if len(data) > 0:
        observed_max = int(
            data.max()
        )
    else:
        observed_max = -1

    print(
        path,
        "tokens=",
        len(data),
        "max_id=",
        observed_max,
    )

    if observed_max >= VOCAB_SIZE:
        raise RuntimeError(
            f"{path}: token ID "
            f"{observed_max} "
            f"outside vocab"
        )


# ============================================================
# SAVE METADATA
# ============================================================

meta = {
    "seed": SEED,

    "tokenizer": {
        "path":
            str(TOKENIZER_FILE),

        "sha256":
            tok_sha,

        "vocab_size":
            VOCAB_SIZE,

        "bos_id":
            BOS_ID,

        "eos_id":
            EOS_ID,

        "pad_id":
            PAD_ID,
    },

    "raw_train": {
        "path":
            str(RAW_TRAIN),

        "sha256":
            train_sha,
    },

    "hinglish_source":
        str(HINGLISH),

    "validation_source":
        str(HI_PA_VALIDATION),

    "train_per_language":
        TRAIN_PER_LANG,

    "validation_per_language":
        VAL_PER_LANG,

    "train_counts":
        dict(train_counts),

    "validation_counts":
        dict(val_counts),

    "train_pack":
        train_stats,

    "validation_pack":
        val_stats,

    "notes": [
        (
            "Old l3cube_hinglid "
            "single-word records excluded."
        ),
        (
            "Genuine sentence-level "
            "L3Cube HingCorpus used for "
            "Hinglish."
        ),
        (
            "No sealed test split used."
        ),
        (
            "SUTRADHAR tokenizer unchanged."
        ),
    ],
}

with open(
    META_FILE,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        meta,
        f,
        ensure_ascii=False,
        indent=2,
    )


print("\n=== COMPLETE ===")

print("train docs:", TRAIN_DOCS)
print("validation docs:", VAL_DOCS)

print("train bin:", TRAIN_BIN)
print("validation bin:", VAL_BIN)

print("metadata:", META_FILE)

print(
    "\n[OK] Native SUTRADHAR "
    "smoke cache ready."
)
