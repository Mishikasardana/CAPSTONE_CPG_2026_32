# codemix-tokenizer

A tokenizer for Hindi, Punjabi and code-mixed Hindi/English text. It combines a script-aware
pre-tokenizer with byte-level BPE trained with whitespace pre-splitting disabled, so single tokens
can span word boundaries.

On a held-out set of 163,637 documents (7,187,193 words) it encodes running text at 1.2226 tokens
per whitespace-delimited word, against 3.6932 for the Llama-3.1 tokenizer on the same text.

## Install

Python 3.10 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`measure_fertility.py` additionally needs `transformers` if you compare against a tokenizer hosted
on the Hugging Face Hub. Everything else runs on the four pinned packages.

## Pipeline

Four stages. Each writes its own log and a JSON manifest of counts, and each is resumable.

### 1. Fetch the raw corpora

```bash
python download_corpus.py --repo-id <dataset> --local-dir data/raw --stats-dir stats
python download_corpus.py --local-dir data/raw --verify-only
```

Downloads before reading rather than streaming. Streaming a multi-gigabyte text dataset fails on a
chunk boundary that lands mid-character; a local read with `errors="replace"` does not.

### 2. Clean and split

```bash
python preprocessing.py --raw-dir data/raw --output data --workdir data \
  --heldout-frac 0.05 --heldout-seed 42 --log-file logs/preprocessing.log
```

Runs the per-source cleaners, deduplicates, and splits train and held-out. `--stages` runs a
subset. `--min-free-gb` aborts before filling the disk rather than after.

### 3. Build a balanced subset

```bash
python build_balanced_subset.py --datadir data --profile ablation \
  --out-prefix data/balanced_ablation --seed 42
```

Raw web corpora are heavily skewed toward Hindi. This downsamples it and holds the source mix
fixed so results are comparable across runs. `--profile headline` is the larger mix. Selection is
by hash of the document text, not by position, because the source files are ordered by language.

### 4. Train the tokenizer

```bash
python hf_tokenizer.py \
  --input data/balanced_ablation_train.jsonl \
  --output-dir tok_raw_full --tag ref \
  --stage2-input-mode raw \
  --stage2-chunk-tokens 8 \
  --stage2-max-token-length 48 \
  --stage2-sample-frac 0.35 \
  --count-training-tokens \
  --heldout-input data/balanced_ablation_heldout.jsonl \
  --log-file logs/train.log
```

Writes `tok_raw_full/ref_stage2.json`, which is the tokenizer, plus a manifest of structural
statistics. Roughly 30 minutes on the full corpus, CPU only.

The flags that matter are documented in HANDBOOK.md. The short version: `--stage2-input-mode raw`
and the default `--stage2-split false` are what produce the result; the other three exist to keep
peak memory bounded.

## Evaluation

```bash
# fertility and compression against a baseline, on held-out text
python measure_fertility.py \
  --input data/balanced_ablation_heldout.jsonl \
  --custom-tokenizer tok_raw_full/ref_stage2.json --custom-label ours \
  --baseline-model meta-llama/Llama-3.1-8B --baseline-label llama31 \
  --output stats/fertility.csv --stats-dir stats

# per-script and per-word breakdown
python per_script_fertility.py --tokenizer tok_raw_full/ref_stage2.json \
  --label ours --input data/balanced_ablation_heldout.jsonl \
  --out stats/per_script_ours.json

# corpus token accounting
python recount_tokens.py --tokenizer tok_raw_full/ref_stage2.json \
  --label train --input data/balanced_ablation_train.jsonl \
  --no-histogram --out stats/train_tokens.json

# structural invariants, exits non-zero on failure
python verify_tokenizer.py --stage2-json tok_raw_full/ref_stage2.json --strict
```

Measure fertility on raw held-out text only. Never on the `*_pretokenized.txt` intermediate: it
has already been through the pre-tokenizer, so it reports a number that no downstream consumer
will ever see.

## Ablations

```bash
python ablation_runner.py \
  --train-corpus data/balanced_ablation_train.jsonl \
  --heldout-corpus data/balanced_ablation_heldout.jsonl \
  --output-dir ablation_runs --output-csv ablation_results.csv \
  --log-file logs/ablation.log
```

Trains one tokenizer per configuration and writes a row per cell. `--only` runs named cells.
Configurations whose parameters are identical to an earlier cell reuse its result instead of
retraining.

## Everything at once

```bash
./run_sprint.sh              # serial, the safe default
./run_sprint.sh --parallel   # concurrent, see the memory note in HANDBOOK.md
```

## Consolidated report

```bash
python report_stats.py --search-dir . --output-md REPORT.md --output-csv REPORT.csv
```

Walks the tree for manifests and stats files and collates them. Use the Markdown output. The CSV
unions every key from every JSON file it finds and is unwieldy on a large tree.

## Layout

| File | Purpose |
|---|---|
| `download_corpus.py` | fetch and verify raw corpora |
| `preprocessing.py` | clean, deduplicate, split |
| `build_balanced_subset.py` | build a fixed source mix |
| `hf_tokenizer.py` | train the tokenizer |
| `ablation_runner.py` | train the ablation grid |
| `measure_fertility.py` | fertility and compression against a baseline |
| `per_script_fertility.py` | per-script and per-word breakdown |
| `recount_tokens.py` | corpus token accounting |
| `verify_tokenizer.py` | structural invariant checks |
| `train_small_lm.py` | small language model for intrinsic comparison |
| `report_stats.py` | collate manifests into one report |
| `stats_utils.py` | shared logging and stats helpers |
| `run_sprint.sh` | driver for the full sequence |
