# SUTRADHAR tokenizer (32,000 tokens)

This folder holds the code that built the SUTRADHAR tokenizer and the measurement behind its headline result.

| Path | What it is |
|---|---|
| `codemix-tokenizer/` | Tokenizer pipeline: corpus download, cleaning, balanced subset, BPE training (`hf_tokenizer.py`), fertility measurement, the tokenizer ablation grid (`ablation_runner.py`, `train_small_lm.py`) and the sprint driver `run_sprint.sh`. Snapshot of commit `c1cd638`. |
| `results/fertility_vs_llama_fixed.csv` | Fertility of our tokenizer against the Llama-3.1-8B tokenizer on the same held-out text |
| `results/fertility_vs_llama_fixed.txt` | The log of that run (22 Aug 2026), renamed from `.log` so the repository ignore rules keep it |

## How the reference tokenizer was made

Built on 22 August 2026 with `run_sprint.sh` phase 1:

```bash
python hf_tokenizer.py --tag ref --stage2-input-mode raw --stage2-chunk-tokens 8 \
  --stage2-max-token-length 48 --stage2-sample-frac 0.35
```

| Item | Value |
|---|---|
| Vocabulary | 32,000; NFKC normalisation; zero-width joiners preserved; byte fallback (no unknown token) |
| Training text | 3,109,124 lines: Hindi 72.45%, Punjabi 18.05%, Hinglish 9.50% (Hinglish repeated 5 times, seed 42) |
| Sources | Hindi and Punjabi from AI4Bharat IndicCorpV2; Hinglish from L3Cube Hinglish data |
| Held-out text | 163,637 documents, 7,187,193 words |

## Result

| Tokenizer | Tokens per word | Bytes per token |
|---|---|---|
| SUTRADHAR (`ref_stage2.json`) | 1.2226 | 10.66 |
| Llama-3.1-8B | 3.6932 | 3.53 |

That is 66.90% fewer tokens for the same text. The weak spot is romanised (Latin-script) Hindi and Punjabi, where our tokenizer needs more tokens per word than Llama's.

## Link to the trained model

The tokenizer used by every SUTRADHAR checkpoint is `tokenizer/ref_stage2.json` on the DGX. Its MD5 is `5f403d7bc6e11b524cba6302c675059c`, the same as the `ref_stage2.json` produced by this pipeline on 22 August (checked 4 December 2026). Older `*_manifest.json` files report a fertility of 1.6983 because of a JSON-parsing bug in the counter; 1.2226 is the corrected value.

The tokenizer files themselves, the corpora and the intermediate token files are not in this repository.
