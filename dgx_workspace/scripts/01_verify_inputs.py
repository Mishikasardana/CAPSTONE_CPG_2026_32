import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path.cwd()
paths = [
    ROOT/"data"/"balanced_ablation_train.jsonl",
    ROOT/"data"/"balanced_ablation_heldout.jsonl",
    ROOT/"tokenizer"/"ref_stage2.json",
]
for p in paths:
    if not p.exists():
        raise SystemExit(f"Missing required file: {p}")

def sha256(path, block=8*1024*1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(block)
            if not b: break
            h.update(b)
    return h.hexdigest()

tok = Tokenizer.from_file(str(paths[2]))
vocab = tok.get_vocab()
ids = sorted(vocab.values())
if len(vocab) != 32000 or ids != list(range(32000)):
    raise SystemExit("Tokenizer vocabulary must be exactly IDs 0..31999.")

for text in ["यह हिंदी है।", "ਇਹ ਪੰਜਾਬੀ ਹੈ।", "Aaj class online hai.", "क्\u200dष", "क्\u200cष"]:
    enc = tok.encode(text)
    dec = tok.decode(enc.ids)
    if dec != text:
        raise SystemExit(f"Round-trip failed: {text!r} -> {dec!r}")

manifest = {
    p.as_posix(): {"size": p.stat().st_size, "sha256": sha256(p)}
    for p in paths
}
Path("manifests").mkdir(exist_ok=True)
Path("manifests/input_hashes.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))
print("[OK] Required inputs and tokenizer invariants verified.")
