# Handbook

Design notes and operating requirements. README.md covers how to run things; this covers why the
pipeline is shaped the way it is, and what breaks if you change it.

## 1. What the tokenizer does

Two ideas, applied in order.

**Script-aware pre-tokenization.** Text is split into runs of a single script before BPE ever sees
it, so a merge can never straddle Devanagari and Latin. The pattern is:

```
(\p{Devanagari}[\p{Devanagari}<joiners>]*
|\p{Gurmukhi}[\p{Gurmukhi}<joiners>]*
|\p{Latin}+|\p{Nd}+|[^\s\w]+)
```

where `<joiners>` is U+200D (ZWJ) and U+200C (ZWNJ).

The joiner clause is not cosmetic. ZWJ and ZWNJ are Unicode category `Cf`, and the `regex` module
matches them with `\w`. A pattern written as `\p{Devanagari}+` therefore drops them at the class
boundary, silently deleting an orthographically meaningful character from conjunct forms. Writing
the class as "one Devanagari character followed by any number of Devanagari characters or joiners"
keeps them attached to the cluster they belong to.

**BPE without whitespace pre-splitting.** The pre-tokenizer is `Metaspace(replacement=" ",
split=False)`. With `split=True`, which is the library default, no merge can cross a chunk
boundary, so the tokenizer can never learn a unit spanning two words. Turning it off is what lets
frequent multi-word sequences become single tokens.

This one flag is the result. With it off, held-out fertility is 1.2226 tokens per word. With it on,
everything else identical, 3.3308. The vocabulary contains 13,517 tokens with an internal space and
2,526 of 31,741 merges cross a word boundary; with splitting on, both counts are zero.

## 2. Configuration that matters

| Flag | Default | Effect if changed |
|---|---|---|
| `--stage2-split` | `false` | The result. `true` costs a factor of 2.7 in fertility |
| `--stage2-input-mode` | `raw` | The second most important. See section 3 |
| `--joiner-handling` | `preserve` | `delete` removes all joiner-bearing tokens and is 0.4% worse, so preservation is free |
| `--vocab-size` | 32000 | 8k is 31% worse, 16k is 14% worse, 48k is 6.6% better |
| `--unk-mode` | `byte_fallback` | `unk` is 1.6% better on fertility and destroys 0.01% of input. Not worth it |
| `--normalization` | `nfkc` | No measurable effect on compression. Affects round-trip, see section 5 |
| `--stage2-sample-frac` | 0.35 | Memory control. Costs 0.08% fertility |
| `--stage2-chunk-tokens` | 8 | Memory control. See section 4 |
| `--stage2-max-token-length` | 48 | Memory control, caps learned token length |

## 3. Stage 2 input representation

`--stage2-input-mode` decides what the second BPE pass trains on, and it swings the result more
than anything except the split flag.

| Mode | Fertility | What it trains on |
|---|---|---|
| `raw` | 1.2226 | the corpus text |
| `decoded_spaced` | 3.3344 | the first pass output, decoded back to text |
| `token_strings` | 13.0079 | the first pass token strings |

`token_strings` is the pathological case: the first pass emits byte-level tokens, which are already
a remapping of UTF-8 bytes to printable characters, and passing those through a second byte-level
pass remaps them again. One Devanagari character costs three symbols after the first remapping and
nine after the second, so the tokenizer emits more tokens than the input has characters.

`decoded_spaced` is subtler and worth understanding before anyone tries to revive it. Decoding
inserts space markers that were not in the source, so learned tokens fill up with doubled spaces.
The consequence is measurable: encoding words in isolation costs 2.9281 tokens per word, while
encoding running text costs 3.3344. Context makes it worse, which is the opposite of what a
cross-word tokenizer is for. It also leaves 91% of its vocabulary unused, reaching only 2,794
distinct tokens out of 32,000 on held-out text against 30,887 for `raw`.

A consequence of `raw` mode worth stating plainly: the first BPE pass has no causal effect on the
final tokenizer. Halving its vocabulary allocation changes no downstream statistic at all, not
fertility, not the merge count, not the joiner token count. If you are reasoning about this
pipeline as a two-stage system, do not. In the shipped configuration it is a single BPE pass over
raw text, with a script-aware pre-tokenizer in front.

## 4. Memory

This is the constraint that shapes the implementation, and the most likely thing to bite you.

BPE trainer memory scales with the **number of distinct entries** it is given, not their total
size. Feeding it whole sentences with `split=False` produced 7.6 million distinct entries and was
killed by the kernel. Chunking into windows of 8 tokens produced 31.1 million distinct entries,
which is worse, because chunking multiplies the number of distinct strings even as it shortens
them. The subsample is what makes it fit.

Check the container limit, not the host:

```bash
cat /sys/fs/cgroup/memory.max            # cgroup v2
cat /sys/fs/cgroup/memory/memory.limit_in_bytes   # cgroup v1
```

`free` reports the host and will tell you there are terabytes available inside a container capped
at a hundred gigabytes. On the machine this was developed against, the cap was 120 GiB while `free`
reported 2 TB.

If the trainer is killed with no Python traceback, that is the kernel, not a bug. Lower
`--stage2-sample-frac` first, then `--stage2-max-token-length`.

`run_sprint.sh --parallel` runs two trainings concurrently and can exceed the cap and lose both.
The default is serial for that reason.

## 5. Round-trip integrity

The tokenizer round-trips held-out text at 99.42%, and at 100.00% against NFKC-normalised input.
Every deviation is exactly NFKC(input): the normaliser is applied by construction, and NFKC maps
compatibility characters such as U+2026 HORIZONTAL ELLIPSIS to `.`. No Devanagari, Gurmukhi, ZWJ or
ZWNJ character is affected.

If byte-exact round-tripping on raw input matters more to you than unifying compatibility
characters, `--normalization nfc` costs 0.0001 tokens per word, which is nothing. It requires
retraining.

Two cautions when measuring this yourself. Exclude special tokens on both sides: an HF tokenizer
that prepends a beginning-of-text marker on encode and renders it literally on decode will score
0% on every document, which looks like catastrophic loss and is a harness artifact. And note that
`verify_tokenizer.py`'s built-in probe checks a handful of strings, so it is a smoke test rather
than evidence; use `measure_fertility.py`, which samples real held-out documents.

## 6. Measurement pitfalls

Every one of these produced a wrong number at some point during development.

**Parse the JSON.** Corpus files are JSONL, one `{"text": ..., "lang": ..., "source": ...}` record
per line. Counting words or tokens over the raw lines includes the field names and punctuation,
which adds exactly 5 words and about 29.5 tokens per line. On a 3.1 million line corpus that
inflated the token count by 91.6 million, and reported fertility as 1.6983 instead of 1.2233.

**Distinguish in-context from per-word fertility.** Encoding a whole line at once allows cross-word
merges and gives 1.2226. Encoding each word separately gives 1.6385. The gap is the cross-word
benefit, 25.4%, and it is the point of the design. Per-script figures can only be reported per
word, because a token spanning two words has no single script. Do not put the two metrics in one
column.

**Compare on identical text.** Fertility is only meaningful between tokenizers reading the same
held-out set. A baseline measured on a different sample is not a baseline.

**Watch the corpus scale.** Fertility improves substantially with training data: the same
configuration gives 2.4447 on a 200,000 line slice and 1.2226 on the full 3.1 million. Numbers from
the ablation grid, which uses a 300,000 line slice, are not comparable to full-corpus numbers.

**Ignore `tokens_by_dominant_script` in the manifests.** The vocabulary is byte level, so the
classifier sees remapped bytes and reports zero Devanagari tokens regardless of the truth.

## 7. System requirements

CPU only. No accelerator is used anywhere in the tokenizer pipeline; `train_small_lm.py` is the
only script that will use a GPU if one is present.

| Resource | Full corpus | Ablation grid |
|---|---|---|
| Memory | 120 GiB is sufficient with the default subsample | same |
| Disk, corpora | roughly 300 GB for raw and intermediates | reuses the same |
| Disk, per tokenizer run | about 3.4 GB, mostly two intermediate text files | about 300 MB per cell |
| Wall clock | about 31 minutes | about 31 minutes for 17 cells |
| Cores | single-threaded apart from the Rust BPE trainer, which uses all of them | same |

The two large per-run files, `*_pretokenized.txt` and `*_stage2_input.txt`, are trainer scratch.
They are regenerable from the corpus and the configuration, and are safe to delete once a run has
finished. The tokenizer itself is about 5 MB.

## 8. Provenance

Every stage writes a manifest next to its output recording input counts, output counts, parameters
and timings. `report_stats.py` collates them. The intent is that any number in a paper can be
traced back to the manifest of the run that produced it, without rerunning anything.
