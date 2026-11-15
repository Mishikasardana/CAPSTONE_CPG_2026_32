import argparse
import hashlib
import json
from array import array
from pathlib import Path

from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--seq_len", type=int, default=1024)
ap.add_argument("--eos_id", type=int, default=1)
args = ap.parse_args()

inp = Path(args.input)
tok_path = Path(args.tokenizer)
out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)

def sha256(path, block=8*1024*1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b=f.read(block)
            if not b: break
            h.update(b)
    return h.hexdigest()

tok = Tokenizer.from_file(str(tok_path))
if tok.get_vocab_size() != 32000:
    raise SystemExit("Expected a 32,000-token tokenizer.")

buffer = []
records = total_tokens = written_tokens = sequences = 0

# uint16 is safe because IDs are < 65536.
with out.open("wb") as fout, inp.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        obj = json.loads(line)
        text = obj.get("text")
        if not isinstance(text, str) or not text:
            continue
        ids = tok.encode(text).ids
        if any(i < 0 or i >= 32000 for i in ids):
            raise RuntimeError("Out-of-range token ID encountered.")
        buffer.extend(ids)
        buffer.append(args.eos_id)
        records += 1
        total_tokens += len(ids) + 1

        n_full = len(buffer) // args.seq_len
        if n_full:
            n = n_full * args.seq_len
            chunk = array("H", buffer[:n])
            chunk.tofile(fout)
            del buffer[:n]
            written_tokens += n
            sequences += n_full

        if records % 100000 == 0:
            print(f"records={records:,} total_tokens={total_tokens:,} sequences={sequences:,}")

meta = {
    "input": str(inp),
    "input_sha256": sha256(inp),
    "tokenizer": str(tok_path),
    "tokenizer_sha256": sha256(tok_path),
    "seq_len": args.seq_len,
    "dtype": "uint16",
    "records": records,
    "total_tokens_including_eos": total_tokens,
    "written_tokens": written_tokens,
    "dropped_tail_tokens": len(buffer),
    "num_sequences": sequences,
}
Path(str(out)+".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(json.dumps(meta, indent=2))
print("[OK] Packed dataset written.")
