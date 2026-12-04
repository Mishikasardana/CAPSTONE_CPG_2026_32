#!/usr/bin/env python3
"""Corrected corpus token accounting.

WHY THIS EXISTS
---------------
hf_tokenizer.py's step 5 calls count_training_tokens_over_corpus(tok, input_jsonl)
and its step 6 feeds analyze_held_out_vocabulary() the same kind of file. Both then
iterate the file with line_iterator(), which yields each line of the .jsonl VERBATIM.
The lines look like

    {"text": "...", "lang": "hi", "source": "hindi"}

so every reported count includes the JSON scaffolding: 5 extra whitespace-delimited
"words" per line and roughly 29 extra tokens per line of braces, quotes and field
names. That is why the same tokenizer reports fertility 1.6997 in the manifest and
1.2226 in measure_fertility.py, which reads the "text" field properly.

This script parses the JSON and counts only the text.
"""
import argparse, json, sys, collections
from tokenizers import Tokenizer


def count(tok, path, field="text", histogram=True):
    n_lines = n_words = n_chars = n_tokens = 0
    n_bad = 0
    hist = collections.Counter()
    distinct = set()
    fh = sys.stdin if path == "-" else open(path, "r", encoding="utf-8", errors="replace")
    with fh as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                text = json.loads(line).get(field, "")
            except Exception:
                n_bad += 1
                continue
            if not text:
                continue
            n_lines += 1
            n_chars += len(text)
            words = text.split()
            n_words += len(words)
            ids = tok.encode(text).ids
            n_tokens += len(ids)
            distinct.update(ids)
            if histogram:
                # per-word token cost, the honest version of
                # word_coverage_histogram
                for w in words:
                    k = len(tok.encode(w).ids)
                    hist["1" if k == 1 else "2" if k == 2 else "3" if k == 3 else "4+"] += 1
            if n_lines % 250000 == 0:
                print(f"    ... {n_lines:,} lines, {n_tokens:,} tokens", flush=True)
    return {
        "lines": n_lines, "unparseable_lines": n_bad,
        "words": n_words, "chars": n_chars, "tokens": n_tokens,
        "tokens_per_word": n_tokens / n_words if n_words else None,
        "tokens_per_char": n_tokens / n_chars if n_chars else None,
        "distinct_tokens_observed": len(distinct),
        "word_coverage_histogram": dict(hist),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--no-histogram", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tok = Tokenizer.from_file(a.tokenizer)
    print(f"[{a.label}] {a.tokenizer}\n[{a.label}] over {a.input}", flush=True)
    r = count(tok, a.input, histogram=not a.no_histogram)
    r["label"], r["tokenizer"], r["input"] = a.label, a.tokenizer, a.input
    r["vocab_size"] = tok.get_vocab_size()
    r["vocab_utilisation"] = r["distinct_tokens_observed"] / r["vocab_size"]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2)
    print(json.dumps({k: v for k, v in r.items() if k != "word_coverage_histogram"}, indent=2))
    print("histogram:", r["word_coverage_histogram"])
