import hashlib
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


# ============================================================
# INPUTS
# ============================================================

RAW_TRAIN = Path(
    "/workspace/Capstone/onboarding_2026-09-18/"
    "SUTRADHAR_GPU/restored/CAPSTONE/data/"
    "balanced_ablation_train.jsonl"
)

HINGLISH_TRAIN = Path(
    "native_stage1/hinglish_refined_250k.jsonl"
)

HI_PA_VALIDATION = Path(
    "data/eval_clean/validation_clean_v2.jsonl"
)

HINGLISH_VALIDATION_RAW = Path(
    "/root/sutradhar_data/hingcorpus/extracted/"
    "R11_final_data/concatenated_validation.txt"
)

TOKENIZER_FILE = Path(
    "tokenizer/ref_stage2.json"
)


# ============================================================
# OUTPUTS
# ============================================================

OUT = Path("native_stage1/cache_50m")

TRAIN_DOCS = OUT / "train_docs.jsonl"
VAL_DOCS = OUT / "validation_docs.jsonl"

TRAIN_BIN = OUT / "train_512.bin"
VAL_BIN = OUT / "validation_512.bin"

META = OUT / "meta.json"


# ============================================================
# FIXED CONFIG
# ============================================================

SEED = 20260930

HI_TRAIN_DOCS = 341000
PA_TRAIN_DOCS = 213000

# Use the complete refined Hinglish pool.
HINGLISH_TRAIN_DOCS = 218351

VAL_PER_LANG = 5000

BLOCK_SIZE = 512

VOCAB_SIZE = 32000

BOS_ID = 0
EOS_ID = 1
PAD_ID = 2

EXPECTED_TRAIN_SHA = (
    "7d1a533c604cb6dfe6156c536ec74d9c"
    "397ad9d75de7ac0fd93d28db174781c9"
)

EXPECTED_TOKENIZER_SHA = (
    "3b7ba13f19653d1dd7b407f63169db20"
    "a18146fb0959268b5af487efe58cb952"
)


# ============================================================
# HINGLISH VALIDATION FILTER
# ============================================================

STRONG_HINDI = {
    "hai","hain","nahi","nhi","kya","mein","ko",
    "ka","ki","ke","aur","se","tha","thi",
    "yeh","woh","aap","tum","hum",
    "mera","meri","mujhe","tujhe","bhi","toh",
    "kaise","kyu","kyun","wala","wali","wale",
    "kar","karo","kr","karna","krna",
    "raha","rahi","rahe","gaya","gayi","gya",
    "acha","accha","bahut","bohot","sab","kuch",
    "phir","fir","mat","agar","lekin",
    "liye","bhai","yaar","apne","apni","apna",
    "dekho","dekh","bola","bolti",
    "abey","arre","arrey",
    "koun","kaun","hoga","hogi","honge",
    "chahiye","chiye","pasand","pyaar",
    "dimaag","khana","karega","karti","karta",
    "hota","hoti","hote","jao","jana","aaj","kal"
}

WORD_RE = re.compile(r"[A-Za-z]+")
URL_RE = re.compile(
    r"https?://|www\.|@\w+|[\w.-]+@[\w.-]+\.\w+",
    re.I
)


# ============================================================
# HELPERS
# ============================================================

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def normalize(text):
    return " ".join(
        text.lower().split()
    )


def reservoir_by_lang(
    path,
    targets,
    seed,
):
    rng = random.Random(seed)

    buckets = {
        lang: []
        for lang in targets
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

            if lang not in targets:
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
                "source": x.get("source", ""),
                "source_line": line_no,
            }

            wanted = targets[lang]
            bucket = buckets[lang]

            if len(bucket) < wanted:
                bucket.append(row)

            else:
                j = rng.randrange(
                    seen[lang]
                )

                if j < wanted:
                    bucket[j] = row

    for lang, wanted in targets.items():
        if len(buckets[lang]) != wanted:
            raise RuntimeError(
                f"{lang}: wanted {wanted}, "
                f"found {len(buckets[lang])}"
            )

    return buckets, seen


def valid_hinglish_validation(text):
    text = text.strip()

    if not text:
        return False

    words = text.split()

    if len(words) < 6 or len(words) > 80:
        return False

    if len(text) < 25 or len(text) > 600:
        return False

    if URL_RE.search(text):
        return False

    letters = [
        c for c in text
        if c.isalpha()
    ]

    if not letters:
        return False

    latin = sum(
        "a" <= c.lower() <= "z"
        for c in letters
    )

    if latin / len(letters) < 0.85:
        return False

    tokens = [
        x.lower()
        for x in WORD_RE.findall(text)
    ]

    markers = {
        x
        for x in tokens
        if x in STRONG_HINDI
    }

    if len(markers) < 2:
        return False

    return True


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
                    ensure_ascii=False
                )
                + "\n"
            )


# ============================================================
# VERIFY
# ============================================================

print("=== VERIFY INPUTS ===")

for p in [
    RAW_TRAIN,
    HINGLISH_TRAIN,
    HI_PA_VALIDATION,
    HINGLISH_VALIDATION_RAW,
    TOKENIZER_FILE,
]:
    if not p.exists():
        raise FileNotFoundError(p)

    print(
        p,
        f"{p.stat().st_size / 1024**2:.2f} MB"
    )


train_sha = sha256(RAW_TRAIN)
tok_sha = sha256(TOKENIZER_FILE)

print("\nraw train SHA256:")
print(train_sha)

print("\ntokenizer SHA256:")
print(tok_sha)

if train_sha != EXPECTED_TRAIN_SHA:
    raise RuntimeError(
        "Raw train SHA mismatch."
    )

if tok_sha != EXPECTED_TOKENIZER_SHA:
    raise RuntimeError(
        "Tokenizer SHA mismatch."
    )

print("[OK] hashes verified")


# ============================================================
# TOKENIZER
# ============================================================

tok = Tokenizer.from_file(
    str(TOKENIZER_FILE)
)

if tok.get_vocab_size() != VOCAB_SIZE:
    raise RuntimeError(
        "Tokenizer vocab mismatch."
    )

print("\n=== TOKENIZER ===")
print("vocab:", tok.get_vocab_size())
print(
    "specials:",
    {
        "bos": tok.id_to_token(BOS_ID),
        "eos": tok.id_to_token(EOS_ID),
        "pad": tok.id_to_token(PAD_ID),
    },
)


# ============================================================
# TRAIN HI / PA
# ============================================================

print("\n=== SAMPLE HI / PA TRAIN ===")

native, raw_counts = reservoir_by_lang(
    RAW_TRAIN,
    {
        "hi": HI_TRAIN_DOCS,
        "pa": PA_TRAIN_DOCS,
    },
    SEED,
)

print(
    "available:",
    dict(raw_counts)
)

print(
    "selected hi:",
    len(native["hi"])
)

print(
    "selected pa:",
    len(native["pa"])
)


# ============================================================
# TRAIN HINGLISH
# ============================================================

print("\n=== LOAD HINGLISH TRAIN ===")

hinglish = []
hinglish_norms = set()

with open(
    HINGLISH_TRAIN,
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

        norm = normalize(text)

        if norm in hinglish_norms:
            continue

        hinglish_norms.add(norm)

        hinglish.append({
            "text": text,
            "lang": "hinglish",
            "source": x.get(
                "source",
                "l3cube_hingcorpus_train"
            ),
            "source_line": x.get(
                "source_line"
            ),
        })


print(
    "refined Hinglish rows:",
    len(hinglish)
)

if len(hinglish) < HINGLISH_TRAIN_DOCS:
    raise RuntimeError(
        "Not enough refined Hinglish."
    )

# Deterministically use all expected rows.
rng = random.Random(SEED + 1)
rng.shuffle(hinglish)

hinglish = hinglish[
    :HINGLISH_TRAIN_DOCS
]

print(
    "selected Hinglish:",
    len(hinglish)
)


# ============================================================
# VALIDATION HI / PA
# ============================================================

print("\n=== BUILD HI / PA VALIDATION ===")

val_native, val_available = (
    reservoir_by_lang(
        HI_PA_VALIDATION,
        {
            "hi": VAL_PER_LANG,
            "pa": VAL_PER_LANG,
        },
        SEED + 2,
    )
)

print(
    "available:",
    dict(val_available)
)

print(
    "selected hi:",
    len(val_native["hi"])
)

print(
    "selected pa:",
    len(val_native["pa"])
)


# ============================================================
# VALIDATION HINGLISH
# ============================================================

print(
    "\n=== BUILD HINGLISH VALIDATION ==="
)

hinglish_val = []
val_seen = set()

with open(
    HINGLISH_VALIDATION_RAW,
    "r",
    encoding="utf-8",
    errors="replace",
) as f:

    for line_no, line in enumerate(f, 1):
        text = line.strip()

        if not valid_hinglish_validation(
            text
        ):
            continue

        norm = normalize(text)

        # Prevent exact normalized overlap
        # with training Hinglish.
        if norm in hinglish_norms:
            continue

        if norm in val_seen:
            continue

        val_seen.add(norm)

        hinglish_val.append({
            "text": text,
            "lang": "hinglish",
            "source":
                "l3cube_hingcorpus_validation",
            "source_line": line_no,
        })

        if len(
            hinglish_val
        ) >= VAL_PER_LANG:
            break


if len(hinglish_val) != VAL_PER_LANG:
    raise RuntimeError(
        f"Only found "
        f"{len(hinglish_val)} "
        f"clean Hinglish validation rows."
    )

print(
    "selected Hinglish:",
    len(hinglish_val)
)


# ============================================================
# COMBINE / SHUFFLE
# ============================================================

train_rows = (
    native["hi"]
    + native["pa"]
    + hinglish
)

val_rows = (
    val_native["hi"]
    + val_native["pa"]
    + hinglish_val
)

random.Random(
    SEED + 3
).shuffle(train_rows)

random.Random(
    SEED + 4
).shuffle(val_rows)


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
    "train:",
    len(train_rows),
    dict(train_counts)
)
print(
    "validation:",
    len(val_rows),
    dict(val_counts)
)


OUT.mkdir(
    parents=True,
    exist_ok=True
)

write_jsonl(
    TRAIN_DOCS,
    train_rows
)

write_jsonl(
    VAL_DOCS,
    val_rows
)


# ============================================================
# TOKENIZE + PACK
# ============================================================

def pack(rows, path, label):
    buffer = []

    blocks = 0
    dropped = 0
    max_id = -1

    language_tokens = Counter()
    language_docs = Counter()

    lengths = []

    BATCH_DOCS = 1024

    with open(path, "wb") as out:

        for start in range(
            0,
            len(rows),
            BATCH_DOCS,
        ):
            chunk = rows[
                start:start + BATCH_DOCS
            ]

            texts = [
                x["text"]
                for x in chunk
            ]

            encodings = tok.encode_batch(
                texts,
                add_special_tokens=False,
            )

            for row, enc in zip(
                chunk,
                encodings,
            ):
                ids = enc.ids

                if ids:
                    local_max = max(ids)

                    if local_max >= VOCAB_SIZE:
                        raise RuntimeError(
                            f"Invalid token ID: "
                            f"{local_max}"
                        )

                    max_id = max(
                        max_id,
                        local_max
                    )

                document = (
                    [BOS_ID]
                    + ids
                    + [EOS_ID]
                )

                lengths.append(
                    len(document)
                )

                language_tokens[
                    row["lang"]
                ] += len(document)

                language_docs[
                    row["lang"]
                ] += 1

                buffer.extend(document)

                while (
                    len(buffer)
                    >= BLOCK_SIZE
                ):
                    block = np.asarray(
                        buffer[:BLOCK_SIZE],
                        dtype=np.uint16,
                    )

                    block.tofile(out)

                    del buffer[
                        :BLOCK_SIZE
                    ]

                    blocks += 1

            if (
                start == 0
                or (start // BATCH_DOCS)
                % 100 == 0
            ):
                print(
                    f"[{label}] "
                    f"processed "
                    f"{min(start+BATCH_DOCS,len(rows))}"
                    f"/{len(rows)} docs"
                )

        dropped = len(buffer)

    stats = {
        "documents":
            len(rows),

        "blocks":
            blocks,

        "tokens_written":
            blocks * BLOCK_SIZE,

        "dropped_tail_tokens":
            dropped,

        "max_token_id":
            max_id,

        "language_documents":
            dict(language_docs),

        "language_tokens_before_tail_drop":
            dict(language_tokens),

        "document_length": {
            "min":
                min(lengths),

            "median":
                statistics.median(
                    lengths
                ),

            "mean":
                statistics.mean(
                    lengths
                ),

            "max":
                max(lengths),
        },
    }

    print(
        f"\n=== {label.upper()} PACK ==="
    )

    print(
        "documents:",
        stats["documents"]
    )

    print(
        "blocks:",
        stats["blocks"]
    )

    print(
        "tokens written:",
        stats["tokens_written"]
    )

    print(
        "dropped tail:",
        stats["dropped_tail_tokens"]
    )

    print(
        "max token ID:",
        stats["max_token_id"]
    )

    print(
        "language tokens:",
        stats[
            "language_tokens_before_tail_drop"
        ]
    )

    print(
        "doc len min/median/mean/max:",
        stats[
            "document_length"
        ]["min"],
        stats[
            "document_length"
        ]["median"],
        round(
            stats[
                "document_length"
            ]["mean"],
            3
        ),
        stats[
            "document_length"
        ]["max"],
    )

    return stats


train_stats = pack(
    train_rows,
    TRAIN_BIN,
    "train"
)

val_stats = pack(
    val_rows,
    VAL_BIN,
    "validation"
)


# ============================================================
# VERIFY BINARIES
# ============================================================

print("\n=== VERIFY PACKED FILES ===")

for path, stats in [
    (TRAIN_BIN, train_stats),
    (VAL_BIN, val_stats),
]:
    arr = np.memmap(
        path,
        dtype=np.uint16,
        mode="r"
    )

    expected = (
        stats["blocks"]
        * BLOCK_SIZE
    )

    if len(arr) != expected:
        raise RuntimeError(
            f"{path}: size mismatch"
        )

    observed_max = int(
        arr.max()
    )

    if observed_max >= VOCAB_SIZE:
        raise RuntimeError(
            f"{path}: invalid token ID"
        )

    print(
        path,
        "tokens=",
        len(arr),
        "max_id=",
        observed_max
    )


# ============================================================
# METADATA
# ============================================================

meta = {
    "purpose":
        "SUTRADHAR native 100M Stage-1 "
        "~50M token diagnostic",

    "seed":
        SEED,

    "block_size":
        BLOCK_SIZE,

    "tokenizer": {
        "path":
            str(TOKENIZER_FILE),

        "sha256":
            tok_sha,

        "vocab_size":
            VOCAB_SIZE,

        "bos":
            BOS_ID,

        "eos":
            EOS_ID,

        "pad":
            PAD_ID,
    },

    "raw_train": {
        "path":
            str(RAW_TRAIN),

        "sha256":
            train_sha,
    },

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
            "Hindi/Punjabi sampled from "
            "verified original corpus."
        ),
        (
            "Old single-word l3cube_hinglid "
            "records excluded."
        ),
        (
            "Hinglish uses refined genuine "
            "sentence-level HingCorpus."
        ),
        (
            "Hinglish validation is from the "
            "official separate HingCorpus "
            "validation split."
        ),
        (
            "No sealed final test data used."
        ),
        (
            "This is diagnostic mixture only; "
            "dedicated English data must be "
            "added before final 1B recipe."
        ),
    ],
}

with open(
    META,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        meta,
        f,
        ensure_ascii=False,
        indent=2
    )


print("\n=== COMPLETE ===")
print("train docs:", TRAIN_DOCS)
print("validation docs:", VAL_DOCS)
print("train bin:", TRAIN_BIN)
print("validation bin:", VAL_BIN)
print("metadata:", META)
print(
    "[OK] Native Stage-1 cache ready."
)
