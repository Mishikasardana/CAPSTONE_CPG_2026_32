import json
import random
import hashlib
from array import array
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
OUT = ROOT / "packed/multilingual_v1"
OUT.mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained(
    str(ROOT / "tokenizer/sutradhar_hf"),
    local_files_only=True,
    use_fast=True
)

assert len(tok) == 32000
assert tok.eos_token_id == 1

# 16,000 blocks of 1,024 tokens = 16.384M positions.
BLOCK = 1024
BLOCK_TARGETS = {
    "hi": 4000,
    "pa": 4000,
    "hinglish": 4800,
    "en": 3200
}
TARGETS = {
    k: v * BLOCK for k, v in BLOCK_TARGETS.items()
}

source_paths = {
    "original": ROOT / "data/balanced_ablation_train.jsonl",
    "hinglish": ROOT / "data/hindenglish_pilot_v1/train.jsonl",
    "en": ROOT / "data/english_pilot_v1/train.jsonl",
}

for p in source_paths.values():
    assert p.is_file(), f"Missing: {p}"

rng = random.Random(2026)

# Reservoir sample the original Hindi and Punjabi records.
# Neither held-out nor test data is read here.
reservoirs = {"hi": [], "pa": []}
seen = {"hi": 0, "pa": 0}
capacity = 120000

print("Sampling original Hindi/Punjabi training records...",
      flush=True)

with source_paths["original"].open(
    "r", encoding="utf-8"
) as f:
    for line in f:
        obj = json.loads(line)
        lang = obj.get("lang")

        if lang not in reservoirs:
            continue

        text = obj.get("text", "")
        if not isinstance(text, str):
            continue

        if len(text.strip()) < 40:
            continue

        seen[lang] += 1
        pool = reservoirs[lang]

        if len(pool) < capacity:
            pool.append(text)
        else:
            j = rng.randrange(seen[lang])
            if j < capacity:
                pool[j] = text

for lang, pool in reservoirs.items():
    rng.shuffle(pool)
    print(lang, "sampled records:", len(pool), flush=True)


def load_pilot(path):
    texts = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)

    rng.shuffle(texts)
    return texts


sources = {
    "hi": reservoirs["hi"],
    "pa": reservoirs["pa"],
    "hinglish": load_pilot(source_paths["hinglish"]),
    "en": load_pilot(source_paths["en"])
}

del reservoirs

manifest = {
    "description": "SUTRADHAR balanced multilingual CPT pilot",
    "tokenizer": "Original SUTRADHAR 32K",
    "eos_id": 1,
    "sequence_length": BLOCK,
    "seed": 2026,
    "sources": {k: str(v) for k, v in source_paths.items()},
    "streams": {},
    "warning": (
        "Pilot only: near-duplicate and complete source-level "
        "contamination checks remain outstanding."
    )
}


def build_stream(lang, texts):
    target = TARGETS[lang]
    buf = array("H")
    used_records = 0

    print(
        f"Encoding {lang}; target positions={target:,}",
        flush=True
    )

    for start in range(0, len(texts), 256):
        batch = texts[start:start + 256]

        encoded = tok(
            batch,
            add_special_tokens=False
        )["input_ids"]

        for ids in encoded:
            if not ids:
                continue

            assert all(0 <= x < 32000 for x in ids)

            # Preserve original document-boundary convention.
            sequence = ids + [1]

            remaining = target - len(buf)
            if remaining <= 0:
                break

            buf.extend(sequence[:remaining])
            used_records += 1

        if len(buf) >= target:
            break

    if len(buf) != target:
        raise RuntimeError(
            f"{lang}: only {len(buf):,} tokens; "
            f"need {target:,}. No mixed cache created."
        )

    path = OUT / f"{lang}_1024.bin"

    arr = np.frombuffer(buf, dtype=np.uint16)
    arr.tofile(path)

    assert path.stat().st_size == target * 2

    eos_count = int(np.count_nonzero(arr == 1))

    manifest["streams"][lang] = {
        "path": str(path),
        "token_positions": target,
        "blocks": BLOCK_TARGETS[lang],
        "records_used": used_records,
        "eos_count": eos_count,
        "sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    }

    print(
        f"{lang}: {target:,} positions, "
        f"{used_records:,} records, "
        f"{eos_count:,} EOS tokens",
        flush=True
    )


for lang in ("hi", "pa", "hinglish", "en"):
    build_stream(lang, sources[lang])
    del sources[lang]


# Shuffle complete 1,024-token blocks across language streams.
labels = []
for lang, n in BLOCK_TARGETS.items():
    labels.extend([lang] * n)

np_rng = np.random.default_rng(2026)
np_rng.shuffle(labels)

streams = {
    lang: np.memmap(
        OUT / f"{lang}_1024.bin",
        dtype=np.uint16,
        mode="r",
        shape=(BLOCK_TARGETS[lang], BLOCK)
    )
    for lang in BLOCK_TARGETS
}

# Shuffle blocks within each language independently too.
orders = {
    lang: np_rng.permutation(BLOCK_TARGETS[lang])
    for lang in BLOCK_TARGETS
}
positions = {lang: 0 for lang in BLOCK_TARGETS}

total_blocks = len(labels)
output = OUT / "train_1024.bin"

mixed = np.memmap(
    output,
    dtype=np.uint16,
    mode="w+",
    shape=(total_blocks, BLOCK)
)

for i, lang in enumerate(labels):
    source_row = int(orders[lang][positions[lang]])
    mixed[i] = streams[lang][source_row]
    positions[lang] += 1

mixed.flush()
del mixed

expected_bytes = total_blocks * BLOCK * 2
assert output.stat().st_size == expected_bytes

manifest["total_blocks"] = total_blocks
manifest["total_token_positions"] = total_blocks * BLOCK
manifest["language_token_shares"] = {
    k: BLOCK_TARGETS[k] / total_blocks
    for k in BLOCK_TARGETS
}
manifest["mixed_cache_path"] = str(output)
manifest["mixed_cache_sha256"] = hashlib.sha256(
    output.read_bytes()
).hexdigest()

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("\n=== MULTILINGUAL CACHE COMPLETE ===")
print("Output:", output)
print("Blocks:", total_blocks)
print("Token positions:", total_blocks * BLOCK)
print("Shares:", manifest["language_token_shares"])
print("Original 26K checkpoint unchanged")
print("MULTILINGUAL_CACHE_BUILD_COMPLETE")
