import os

# Keep HF data/cache away from /workspace.
os.environ.setdefault(
    "HF_HOME",
    "/root/hf_cache_sutradhar"
)
os.environ.setdefault(
    "HF_DATASETS_CACHE",
    "/root/hf_cache_sutradhar/datasets"
)

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer


# ============================================================
# CONFIG
# ============================================================

SEED = 20260930

TOKENIZER_FILE = Path(
    "tokenizer/ref_stage2.json"
)

HI_PA_VAL = Path(
    "data/eval_clean/validation_clean_v2.jsonl"
)

HING_TRAIN = Path(
    "/root/sutradhar_data/hingcorpus/extracted/"
    "R11_final_data/"
    "concatenated_train_final_shuffled.txt"
)

HING_VAL = Path(
    "/root/sutradhar_data/hingcorpus/extracted/"
    "R11_final_data/"
    "concatenated_validation.txt"
)

OUT = Path(
    "/workspace/SUTRADHAR_1B_A100_PHASE1/"
    "native_stage1/cache_1b_fresh_h100"
)

BLOCK = 2048
VOCAB = 32000

BOS = 0
EOS = 1
PAD = 2

VAL_DOCS = 5000

# Exact allocation:
#
# 146484 + 122070 + 122070 + 97657
# = 488281 blocks
#
TARGET_BLOCKS = {
    "hi": 146484,
    "pa": 122070,
    "eng": 122070,
    "hinglish": 97657,
}

HF_LANG = {
    "hi": "hin",
    "pa": "pan",
    "eng": "eng",
}

EXPECTED_TOKENIZER_SHA = (
    "3b7ba13f19653d1dd7b407f63169db20"
    "a18146fb0959268b5af487efe58cb952"
)


# ============================================================
# HINGLISH FILTER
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
    "hota","hoti","hote","jao","jana",
    "aaj","kal"
}

WORD_RE = re.compile(r"[A-Za-z]+")
SPACE_RE = re.compile(r"\s+")


# ============================================================
# UTILS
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


def normalized(text):
    return SPACE_RE.sub(
        " ",
        text.strip().lower()
    )


def digest(text):
    return hashlib.blake2b(
        normalized(text).encode(
            "utf-8",
            errors="ignore"
        ),
        digest_size=16
    ).digest()


def script_ratio(text, lang):
    letters = [
        c for c in text
        if c.isalpha()
    ]

    if not letters:
        return 0.0

    if lang == "hi":
        n = sum(
            "\u0900" <= c <= "\u097f"
            for c in letters
        )

    elif lang == "pa":
        n = sum(
            "\u0a00" <= c <= "\u0a7f"
            for c in letters
        )

    elif lang == "eng":
        n = sum(
            ("a" <= c.lower() <= "z")
            for c in letters
        )

    else:
        raise ValueError(lang)

    return n / len(letters)


def valid_sangraha(text, lang):
    text = text.strip()

    if len(text) < 80:
        return False

    if lang == "eng":
        return (
            script_ratio(text, lang)
            >= 0.80
        )

    return (
        script_ratio(text, lang)
        >= 0.50
    )


def valid_hinglish(text):
    text = text.strip()

    if not text:
        return False

    words = text.split()

    if len(words) < 6:
        return False

    if len(words) > 100:
        return False

    if len(text) < 25:
        return False

    if len(text) > 800:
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

    marker_hits = sum(
        x in STRONG_HINDI
        for x in tokens
    )

    if (
        marker_hits
        / max(1, len(tokens))
        < 0.05
    ):
        return False

    return True


# ============================================================
# PACKER
# ============================================================

class Packer:

    def __init__(
        self,
        path,
        target_blocks=None,
    ):
        self.path = path
        self.target_blocks = target_blocks

        self.f = open(
            path,
            "wb"
        )

        self.buffer = []
        self.blocks = 0
        self.documents = 0
        self.raw_tokens = 0
        self.max_id = -1

    @property
    def done(self):
        return (
            self.target_blocks is not None
            and self.blocks
            >= self.target_blocks
        )

    def add(self, ids):
        if self.done:
            return

        if ids:
            m = max(ids)

            if m >= VOCAB:
                raise RuntimeError(
                    f"token ID outside vocab: {m}"
                )

            self.max_id = max(
                self.max_id,
                m
            )

        document = (
            [BOS]
            + ids
            + [EOS]
        )

        self.documents += 1
        self.raw_tokens += len(
            document
        )

        self.buffer.extend(
            document
        )

        while (
            len(self.buffer) >= BLOCK
            and not self.done
        ):
            arr = np.asarray(
                self.buffer[:BLOCK],
                dtype=np.uint16
            )

            arr.tofile(self.f)

            del self.buffer[:BLOCK]

            self.blocks += 1

    def close(self):
        self.f.flush()
        self.f.close()

    def stats(self):
        return {
            "documents":
                self.documents,

            "blocks":
                self.blocks,

            "packed_tokens":
                self.blocks * BLOCK,

            "raw_tokens":
                self.raw_tokens,

            "discarded_tail":
                len(self.buffer),

            "max_token_id":
                self.max_id,
        }


# ============================================================
# TOKENIZE BATCH
# ============================================================

tok = None


def feed_text_batch(
    packer,
    texts,
):
    if not texts:
        return

    enc = tok.encode_batch(
        texts,
        add_special_tokens=False,
    )

    for e in enc:
        if packer.done:
            break

        packer.add(
            e.ids
        )


# ============================================================
# LOCAL VALIDATION HI / PA
# ============================================================

def sample_local_validation(lang):
    rng = random.Random(
        SEED
        + (1 if lang == "hi" else 2)
    )

    reservoir = []
    seen = 0

    with open(
        HI_PA_VAL,
        encoding="utf-8"
    ) as f:

        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)

            if row.get("lang") != lang:
                continue

            text = str(
                row.get("text", "")
            ).strip()

            if not text:
                continue

            seen += 1

            if len(
                reservoir
            ) < VAL_DOCS:
                reservoir.append(text)

            else:
                j = rng.randrange(seen)

                if j < VAL_DOCS:
                    reservoir[j] = text

    if len(reservoir) != VAL_DOCS:
        raise RuntimeError(
            f"{lang}: validation "
            f"only {len(reservoir)}"
        )

    return reservoir


def pack_validation(
    lang,
    texts,
):
    path = OUT / (
        f"validation_{lang}_2048.bin"
    )

    p = Packer(path)

    for start in range(
        0,
        len(texts),
        128
    ):
        feed_text_batch(
            p,
            texts[start:start+128]
        )

    p.close()

    return p.stats()


# ============================================================
# SANGRAHA TRAIN
# ============================================================

def build_sangraha(lang):

    out_bin = OUT / (
        f"train_{lang}_2048.bin"
    )

    done_file = OUT / (
        f"train_{lang}.done.json"
    )

    if done_file.exists():
        print(
            f"[SKIP] {lang} already complete"
        )
        return

    if out_bin.exists():
        print(
            f"[restart] deleting partial "
            f"{out_bin}"
        )
        out_bin.unlink()

    target = TARGET_BLOCKS[lang]

    print(
        f"\n=== BUILD {lang.upper()} ==="
    )

    print(
        "target blocks:",
        target
    )

    print(
        "target tokens:",
        target * BLOCK
    )

    # hi/pa use the already-clean validation
    # set from the previous project split.
    val_texts = None
    val_hashes = set()

    if lang in {"hi", "pa"}:
        val_texts = (
            sample_local_validation(
                lang
            )
        )

        val_hashes = {
            digest(x)
            for x in val_texts
        }

        val_stats = (
            pack_validation(
                lang,
                val_texts
            )
        )

    else:
        val_stats = None

    p = Packer(
        out_bin,
        target_blocks=target
    )

    seen_hashes = set()

    english_val = []
    english_val_hashes = set()

    ds = load_dataset(
        "ai4bharat/sangraha",
        data_files={
            "train":
                f"verified/"
                f"{HF_LANG[lang]}/*.parquet"
        },
        split="train",
        streaming=True,
    )

    pending = []

    scanned = 0
    accepted = 0
    rejected = Counter()

    last_report = 0

    def flush():
        nonlocal pending

        feed_text_batch(
            p,
            pending
        )

        pending = []

    for row in ds:

        scanned += 1

        text = str(
            row.get("text", "")
        ).strip()

        if not valid_sangraha(
            text,
            lang
        ):
            rejected[
                "quality"
            ] += 1
            continue

        h = digest(text)

        if h in seen_hashes:
            rejected[
                "duplicate"
            ] += 1
            continue

        seen_hashes.add(h)

        # ------------------------------------
        # ENGLISH deterministic holdout
        # 5% hash partition.
        # ------------------------------------

        if lang == "eng":

            doc_id = str(
                row.get(
                    "doc_id",
                    ""
                )
            )

            hv = int(
                hashlib.sha1(
                    doc_id.encode(
                        "utf-8"
                    )
                ).hexdigest()[:8],
                16
            )

            if hv % 20 == 0:

                if (
                    len(english_val)
                    < VAL_DOCS
                    and h
                    not in english_val_hashes
                ):
                    english_val.append(
                        text
                    )

                    english_val_hashes.add(
                        h
                    )

                # All members of the holdout
                # partition remain excluded.
                continue

        # ------------------------------------
        # HI / PA exact validation overlap
        # ------------------------------------

        if h in val_hashes:
            rejected[
                "validation_overlap"
            ] += 1
            continue

        # If training target has not been
        # reached, accept it.
        if not p.done:
            pending.append(text)
            accepted += 1

            if len(pending) >= 64:
                flush()

        # For English we may need to continue
        # scanning after train completion until
        # 5k heldout documents are collected.
        if p.done:
            if (
                lang != "eng"
                or len(english_val)
                >= VAL_DOCS
            ):
                break

        if (
            p.blocks
            - last_report
            >= 5000
        ):
            last_report = p.blocks

            print(
                f"[{lang}] "
                f"blocks={p.blocks}/"
                f"{target} "
                f"tokens="
                f"{p.blocks*BLOCK:,} "
                f"docs={accepted:,} "
                f"scanned={scanned:,}"
            )

    flush()
    p.close()

    if p.blocks != target:
        raise RuntimeError(
            f"{lang}: only generated "
            f"{p.blocks}/{target} blocks"
        )

    if lang == "eng":
        if len(
            english_val
        ) != VAL_DOCS:
            raise RuntimeError(
                "English validation only "
                f"{len(english_val)} docs"
            )

        val_stats = (
            pack_validation(
                "eng",
                english_val
            )
        )

    result = {
        "language": lang,
        "source":
            "ai4bharat/sangraha "
            f"verified/{HF_LANG[lang]}",

        "target_blocks":
            target,

        "target_tokens":
            target * BLOCK,

        "scanned_rows":
            scanned,

        "accepted_train_docs":
            p.documents,

        "rejections":
            dict(rejected),

        "train":
            p.stats(),

        "validation":
            val_stats,
    }

    with open(
        done_file,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\n[OK] {lang} complete"
    )
    print(
        json.dumps(
            result,
            indent=2
        )
    )


# ============================================================
# HINGLISH VALIDATION
# ============================================================

def get_hinglish_validation():

    rows = []
    seen = set()

    with open(
        HING_VAL,
        encoding="utf-8",
        errors="replace"
    ) as f:

        for line in f:
            text = line.strip()

            if not valid_hinglish(
                text
            ):
                continue

            h = digest(text)

            if h in seen:
                continue

            seen.add(h)
            rows.append(text)

            if len(rows) >= VAL_DOCS:
                break

    if len(rows) != VAL_DOCS:
        raise RuntimeError(
            "Not enough clean "
            "Hinglish validation"
        )

    return rows


# ============================================================
# HINGLISH TRAIN
# ============================================================

def build_hinglish():

    lang = "hinglish"

    out_bin = OUT / (
        "train_hinglish_2048.bin"
    )

    done_file = OUT / (
        "train_hinglish.done.json"
    )

    if done_file.exists():
        print(
            "[SKIP] hinglish already complete"
        )
        return

    if out_bin.exists():
        print(
            "[restart] deleting partial "
            "Hinglish binary"
        )
        out_bin.unlink()

    target = TARGET_BLOCKS[
        lang
    ]

    print(
        "\n=== BUILD HINGLISH ==="
    )
    print(
        "target blocks:",
        target
    )
    print(
        "target tokens:",
        target * BLOCK
    )

    val_texts = (
        get_hinglish_validation()
    )

    val_hashes = {
        digest(x)
        for x in val_texts
    }

    val_stats = (
        pack_validation(
            "hinglish",
            val_texts
        )
    )

    p = Packer(
        out_bin,
        target_blocks=target
    )

    seen = set()
    pending = []

    scanned = 0
    accepted = 0

    rejected = Counter()
    last_report = 0

    def flush():
        nonlocal pending

        feed_text_batch(
            p,
            pending
        )

        pending = []

    with open(
        HING_TRAIN,
        encoding="utf-8",
        errors="replace"
    ) as f:

        for line in f:

            scanned += 1

            text = line.strip()

            if not valid_hinglish(
                text
            ):
                rejected[
                    "quality"
                ] += 1
                continue

            h = digest(text)

            if h in seen:
                rejected[
                    "duplicate"
                ] += 1
                continue

            seen.add(h)

            if h in val_hashes:
                rejected[
                    "validation_overlap"
                ] += 1
                continue

            pending.append(text)
            accepted += 1

            if len(pending) >= 64:
                flush()

            if p.done:
                break

            if (
                p.blocks
                - last_report
                >= 5000
            ):
                last_report = p.blocks

                print(
                    "[hinglish] "
                    f"blocks={p.blocks}/"
                    f"{target} "
                    f"tokens="
                    f"{p.blocks*BLOCK:,} "
                    f"docs={accepted:,} "
                    f"scanned={scanned:,}"
                )

    flush()
    p.close()

    if p.blocks != target:
        raise RuntimeError(
            "Hinglish corpus exhausted "
            f"at {p.blocks}/{target}"
        )

    result = {
        "language":
            "hinglish",

        "source":
            str(HING_TRAIN),

        "target_blocks":
            target,

        "target_tokens":
            target * BLOCK,

        "scanned_rows":
            scanned,

        "accepted_train_docs":
            p.documents,

        "rejections":
            dict(rejected),

        "train":
            p.stats(),

        "validation":
            val_stats,
    }

    with open(
        done_file,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        "\n[OK] Hinglish complete"
    )

    print(
        json.dumps(
            result,
            indent=2
        )
    )


# ============================================================
# FINALIZE
# ============================================================

def finalize():

    results = {}

    for lang in [
        "hi",
        "pa",
        "eng",
        "hinglish",
    ]:

        p = OUT / (
            f"train_{lang}.done.json"
        )

        if not p.exists():
            raise RuntimeError(
                f"Missing completed "
                f"language: {lang}"
            )

        with open(
            p,
            encoding="utf-8"
        ) as f:
            results[lang] = (
                json.load(f)
            )

    total_blocks = sum(
        x["train"]["blocks"]
        for x in results.values()
    )

    total_tokens = (
        total_blocks
        * BLOCK
    )

    expected_blocks = sum(
        TARGET_BLOCKS.values()
    )

    if total_blocks != expected_blocks:
        raise RuntimeError(
            "Final block-count mismatch"
        )

    meta = {
        "name":
            "SUTRADHAR-1B native "
            "pretraining cache",

        "seed":
            SEED,

        "vocab_size":
            VOCAB,

        "block_size":
            BLOCK,

        "tokenizer":
            str(TOKENIZER_FILE),

        "tokenizer_sha256":
            sha256(
                TOKENIZER_FILE
            ),

        "special_ids": {
            "bos": BOS,
            "eos": EOS,
            "pad": PAD,
        },

        "mixture": {
            lang: {
                "blocks":
                    TARGET_BLOCKS[
                        lang
                    ],

                "tokens":
                    TARGET_BLOCKS[
                        lang
                    ] * BLOCK,

                "fraction":
                    (
                        TARGET_BLOCKS[
                            lang
                        ]
                        / expected_blocks
                    ),
            }

            for lang
            in TARGET_BLOCKS
        },

        "total_blocks":
            total_blocks,

        "total_tokens":
            total_tokens,

        "languages":
            results,

        "notes": [
            (
                "English/Hindi/Punjabi "
                "use verified Sangraha."
            ),
            (
                "Hinglish uses official "
                "L3Cube HingCorpus train."
            ),
            (
                "English validation uses "
                "deterministic held-out "
                "document IDs."
            ),
            (
                "Hindi/Punjabi validation "
                "uses validation_clean_v2."
            ),
            (
                "Hinglish validation uses "
                "the official separate "
                "HingCorpus validation."
            ),
            (
                "Tokenizer is unchanged "
                "SUTRADHAR 32k BPE."
            ),
        ],
    }

    meta_path = OUT / "meta.json"

    with open(
        meta_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            meta,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(
        "\n=============================="
    )
    print(
        " SUTRADHAR-1B CACHE COMPLETE"
    )
    print(
        "=============================="
    )

    for lang in TARGET_BLOCKS:
        print(
            f"{lang:10s}",
            f"{TARGET_BLOCKS[lang]*BLOCK:,}",
            "tokens"
        )

    print(
        "\nTOTAL BLOCKS:",
        total_blocks
    )

    print(
        "TOTAL TOKENS:",
        f"{total_tokens:,}"
    )

    print(
        "META:",
        meta_path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    global tok

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lang",
        choices=[
            "hi",
            "pa",
            "eng",
            "hinglish",
            "all",
        ],
        default="all",
    )

    a = parser.parse_args()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    tok_sha = sha256(
        TOKENIZER_FILE
    )

    if (
        tok_sha
        != EXPECTED_TOKENIZER_SHA
    ):
        raise RuntimeError(
            "Tokenizer hash mismatch"
        )

    tok = Tokenizer.from_file(
        str(TOKENIZER_FILE)
    )

    if (
        tok.get_vocab_size()
        != VOCAB
    ):
        raise RuntimeError(
            "Tokenizer vocab mismatch"
        )

    print(
        "Tokenizer SHA256:",
        tok_sha
    )

    print(
        "Vocab:",
        tok.get_vocab_size()
    )

    langs = (
        [
            "hi",
            "pa",
            "eng",
            "hinglish",
        ]
        if a.lang == "all"
        else [a.lang]
    )

    for lang in langs:

        if lang == "hinglish":
            build_hinglish()
        else:
            build_sangraha(
                lang
            )

    if a.lang == "all":
        finalize()


if __name__ == "__main__":
    main()
