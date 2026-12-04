#!/usr/bin/env python3
"""Per-script fertility, the disaggregation the paper's headline table needs.

The draft reports Devanagari / Gurmukhi / Romanised fertility separately. The
pipeline could not produce that: analyze_held_out_vocabulary() buckets by a
"<lang>" tag that raw JSONL lines never carry, so fertility_by_language_tag
came out as one "untagged" bucket.

Two distinct metrics, and they must not be mixed in one table:

  PER-WORD    each word encoded on its own. This is what the per-script
              literature reports, because a token spanning two words has no
              single script to be attributed to.
  IN-CONTEXT  the whole line encoded at once, so cross-word merges apply.
              This is the headline number (1.2226) and it CANNOT be
              disaggregated by script without an attribution rule.

A word is labelled by whichever script contributes the most characters.
"""
import argparse, json, collections


def script_of(ch):
    o = ord(ch)
    if 0x0900 <= o <= 0x097F: return "devanagari"
    if 0x0A00 <= o <= 0x0A7F: return "gurmukhi"
    if (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A) or (0xC0 <= o <= 0x24F): return "latin"
    if 0x30 <= o <= 0x39: return "digit"
    return None


def label(word):
    c = collections.Counter(s for s in (script_of(ch) for ch in word) if s)
    return c.most_common(1)[0][0] if c else "other"


def load(tokenizer_json=None, hf_model=None):
    """Uniform .tokens(text) over either a local tokenizer.json or a Hub repo id.

    Both paths deliberately exclude special tokens. An HF tokenizer that
    prepends a beginning-of-text marker would otherwise add one token to every
    line and one to every word, which shifts per-word fertility by a lot.
    """
    if hf_model:
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(hf_model, use_fast=True)
        return lambda text: t.tokenize(text)
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tokenizer_json)
    return lambda text: t.encode(text, add_special_tokens=False).tokens


def run(tok, path, field="text", limit=None):
    words = collections.Counter()
    toks = collections.Counter()
    ctx_tokens = ctx_words = lines = 0
    cache = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if limit and lines >= limit: break
            line = line.strip()
            if not line: continue
            try: text = json.loads(line).get(field, "")
            except Exception: continue
            if not text: continue
            lines += 1
            ws = text.split()
            ctx_words += len(ws)
            ctx_tokens += len(tok(text))
            for w in ws:
                if w in cache:
                    lab, n = cache[w]
                else:
                    lab, n = label(w), len(tok(w))
                    if len(cache) < 3_000_000: cache[w] = (lab, n)
                words[lab] += 1
                toks[lab] += n
            if lines % 50000 == 0:
                print(f"  ... {lines:,} lines", flush=True)
    return {
        "lines": lines,
        "in_context": {"tokens": ctx_tokens, "words": ctx_words,
                       "tokens_per_word": ctx_tokens / ctx_words if ctx_words else None},
        "per_word_by_script": {
            k: {"words": words[k], "tokens": toks[k],
                "tokens_per_word": toks[k] / words[k] if words[k] else None}
            for k in sorted(words, key=lambda x: -words[x])},
        "per_word_overall": {
            "words": sum(words.values()), "tokens": sum(toks.values()),
            "tokens_per_word": sum(toks.values()) / sum(words.values()) if words else None},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", help="path to a tokenizer.json")
    p.add_argument("--hf-model", help="Hugging Face repo id, e.g. meta-llama/Llama-3.1-8B")
    p.add_argument("--label", required=True)
    p.add_argument("--input", required=True); p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    if not (a.tokenizer or a.hf_model):
        p.error("give either --tokenizer or --hf-model")
    tok = load(a.tokenizer, a.hf_model)
    r = run(tok, a.input, limit=a.limit)
    r["label"] = a.label; r["tokenizer"] = a.tokenizer or a.hf_model
    json.dump(r, open(a.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps(r, indent=2))
