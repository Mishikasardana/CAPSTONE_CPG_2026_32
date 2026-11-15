import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

ap = argparse.ArgumentParser()
ap.add_argument("--base_model", default="meta-llama/Llama-3.2-1B")
ap.add_argument("--sutradhar_tokenizer", required=True)
ap.add_argument("--output", required=True)
args = ap.parse_args()

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)

print(f"Loading base model: {args.base_model}")
base_tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
sut_tok = PreTrainedTokenizerFast.from_pretrained(args.sutradhar_tokenizer)

if len(sut_tok) != 32000:
    raise SystemExit(f"Expected SUTRADHAR vocab 32000, got {len(sut_tok)}")
if (sut_tok.bos_token_id, sut_tok.eos_token_id, sut_tok.pad_token_id) != (0,1,2):
    raise SystemExit("Expected SUTRADHAR BOS/EOS/PAD IDs 0/1/2.")

model = AutoModelForCausalLM.from_pretrained(
    args.base_model,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)

old_emb = model.get_input_embeddings().weight.detach().clone()
old_out_mod = model.get_output_embeddings()
old_out = old_out_mod.weight.detach().clone() if old_out_mod is not None else None
old_vocab_size, hidden = old_emb.shape

print(f"Base vocab={old_vocab_size:,} hidden={hidden:,}; replacement vocab=32,000")

base_vocab = base_tok.get_vocab()
stats = {"special":0, "exact_string":0, "decomposed":0, "fallback":0}
mapping = []

# Decode each new token to text; exact token-string matches are copied directly when possible.
backend = sut_tok.backend_tokenizer
fallback_emb = old_emb.mean(dim=0)
fallback_out = old_out.mean(dim=0) if old_out is not None else None

new_emb = torch.empty((len(sut_tok), hidden), dtype=old_emb.dtype, device=old_emb.device)
new_out = None
if old_out is not None:
    new_out = torch.empty((len(sut_tok), old_out.shape[1]), dtype=old_out.dtype, device=old_out.device)

for i in range(len(sut_tok)):
    if i == sut_tok.bos_token_id and base_tok.bos_token_id is not None:
        base_ids = [base_tok.bos_token_id]
        method = "special"
    elif i == sut_tok.eos_token_id and base_tok.eos_token_id is not None:
        base_ids = [base_tok.eos_token_id]
        method = "special"
    elif i == sut_tok.pad_token_id:
        # PAD is masked in labels; zero is intentionally neutral.
        new_emb[i].zero_()
        if new_out is not None:
            new_out[i].zero_()
        stats["special"] += 1
        mapping.append({"new_id": i, "method":"special_pad_zero", "base_ids":[]})
        continue
    else:
        raw_token = backend.id_to_token(i)
        if raw_token in base_vocab:
            base_ids = [base_vocab[raw_token]]
            method = "exact_string"
        else:
            text = sut_tok.decode([i], skip_special_tokens=False)
            if text and "\ufffd" not in text:
                base_ids = base_tok.encode(text, add_special_tokens=False)
            else:
                base_ids = []
            if base_ids:
                method = "decomposed"
            else:
                method = "fallback"

    if base_ids:
        idx = torch.tensor(base_ids, dtype=torch.long, device=old_emb.device)
        new_emb[i] = old_emb.index_select(0, idx).mean(dim=0)
        if new_out is not None:
            new_out[i] = old_out.index_select(0, idx).mean(dim=0)
    else:
        new_emb[i] = fallback_emb
        if new_out is not None:
            new_out[i] = fallback_out

    stats[method] = stats.get(method, 0) + 1
    mapping.append({"new_id": i, "method": method, "base_ids": base_ids[:64]})

# Resize then overwrite the resized rows.
model.resize_token_embeddings(len(sut_tok))
with torch.no_grad():
    model.get_input_embeddings().weight.copy_(new_emb.to(model.get_input_embeddings().weight.device))
    if model.get_output_embeddings() is not None:
        # If tied, tie_weights() below will re-share the input matrix.
        if getattr(model.config, "tie_word_embeddings", False):
            model.tie_weights()
        elif new_out is not None:
            model.get_output_embeddings().weight.copy_(new_out.to(model.get_output_embeddings().weight.device))

model.config.vocab_size = len(sut_tok)
model.config.bos_token_id = 0
model.config.eos_token_id = 1
model.config.pad_token_id = 2

# Structural invariants.
assert model.get_input_embeddings().weight.shape[0] == 32000
assert model.get_output_embeddings().weight.shape[0] == 32000

print("Initialization stats:", json.dumps(stats, indent=2))
(out/"token_mapping_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
(out/"token_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")

model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
sut_tok.save_pretrained(out/"tokenizer")

print(f"[OK] Prepared model saved to {out}")
