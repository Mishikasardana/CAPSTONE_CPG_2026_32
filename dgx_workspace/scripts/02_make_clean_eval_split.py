import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--heldout", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--validation_fraction", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).digest()

print("Building exact-text hash set from training corpus...")
train_hashes = set()
train_records = 0
with open(args.train, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        obj = json.loads(line)
        text = obj.get("text")
        if isinstance(text, str):
            train_hashes.add(text_hash(text))
            train_records += 1
        if train_records % 250000 == 0:
            print(f"  train records: {train_records:,}")

groups = defaultdict(list)
heldout_records = overlap = duplicate_heldout = 0
seen_heldout = set()

with open(args.heldout, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        obj = json.loads(line)
        text = obj.get("text")
        if not isinstance(text, str) or not text:
            continue
        heldout_records += 1
        h = text_hash(text)
        if h in train_hashes:
            overlap += 1
            continue
        if h in seen_heldout:
            duplicate_heldout += 1
            continue
        seen_heldout.add(h)
        key = (str(obj.get("lang","UNKNOWN")), str(obj.get("source","UNKNOWN")))
        groups[key].append(obj)

rng = random.Random(args.seed)
val, test = [], []
for key, rows in sorted(groups.items()):
    rng.shuffle(rows)
    n_val = round(len(rows) * args.validation_fraction)
    val.extend(rows[:n_val])
    test.extend(rows[n_val:])

rng.shuffle(val)
rng.shuffle(test)

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

write_jsonl(out/"validation.jsonl", val)
write_jsonl(out/"test.jsonl", test)

meta = {
    "seed": args.seed,
    "validation_fraction": args.validation_fraction,
    "train_records_scanned": train_records,
    "heldout_records_scanned": heldout_records,
    "exact_train_overlap_removed": overlap,
    "heldout_duplicates_removed": duplicate_heldout,
    "validation_records": len(val),
    "test_records": len(test),
    "strata": {f"{k[0]}|{k[1]}": len(v) for k,v in groups.items()},
}
(out/"split_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(json.dumps(meta, indent=2))
print("[OK] Clean validation/test split written.")
