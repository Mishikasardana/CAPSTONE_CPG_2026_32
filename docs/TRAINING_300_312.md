# Continued pretraining, SFT and benchmarks (scripts 300 to 312)

This page covers the work after the V6 checkpoint: continued pretraining (CPT), two rounds of supervised fine-tuning (SFT) and a standard benchmark evaluation against public models. Every number below was read from the run folders on the DGX (`/workspace/SUTRADHAR_1B_A100_PHASE1/`). Checkpoints and data are not in this repository.

## Lineage

| Stage | Absolute steps | Data | Script |
|---|---|---|---|
| V3 to V6 pretraining | 0 to 77,420 | team corpora v3 to v6, 1,024 tokens per step | 111 to 133 |
| Continued pretraining | 77,420 to 101,420 | 6,291,456,000 tokens drawn from a 13,527,145,609-token mixture | `300_sutradhar_cpt.py` |
| SFT round 1 | 101,420 to 106,392 | 159,128 packed rows, 112,372,878 supervised tokens | `303_build_sft_data.py`, `304_sutradhar_sft.py` |
| SFT round 2 (final model) | 106,392 to 106,683 | 6,271 packed rows, 3,741,301 supervised tokens | `309_build_sft_v2.py`, `310_sutradhar_sft_v2.py` |

Model: 1,038,845,952 parameters, 16 layers, width 2048, vocabulary 32,000 (see `tokenizer/`), context 1,024 tokens. All 64 linear projections are native ternary BitLinear layers with LABS asymmetric scaling, unchanged from V6 (`src/sutradhar/`).

## Continued pretraining (run 300)

| Item | Value |
|---|---|
| Dates | 29 Nov 2026 13:53 UTC to 2 Dec 2026 10:57 UTC |
| Steps and batch | 24,000 steps x 262,144 tokens (16 x 1,024 x 16 accumulation) |
| Learning rate | warmup to 3e-4 over 1,000 steps, flat, then linear decay to 3e-5 over the last 20% |
| Optimiser | AdamW (0.9, 0.95), weight decay 0.1, clip 1.0, seed 2026, bf16, gradient checkpointing, torch.compile for the training forward |
| Mixture | Hindi 42%, Punjabi 22%, English 18%, Hinglish 17%, code-mixed 1% |
| Sources | AI4Bharat IndicCorpV2 (Hindi, Punjabi), AI4Bharat Sangraha verified Punjabi, Wikipedia 20231101.en, L3Cube-HingCorpus (non-commercial licence), AI4Bharat IndicCMix |
| Held out | last 2M tokens of each source's last shard, plus all of the HingCorpus validation split |
| Result | held-out mean cross-entropy 3.5284 to 2.2635, no loss spikes |
| Hardware | NVIDIA H100 80GB, MIG slice 3g.40gb; torch 2.6.0+cu124, numpy 1.26.4, tokenizers 0.23.2 |

Operating guide: [CPT_300_RUNBOOK.md](CPT_300_RUNBOOK.md).

## SFT round 1 (run 304)

| Item | Value |
|---|---|
| Training | 4,972 steps (2 epochs), LR 1e-4 cosine to 1e-5 with 100 warmup steps, 64 rows of 1,025 tokens per step |
| Format | `### User:` / `### Assistant:`, loss only on the answer and its end token |
| Sources | AI4Bharat IndicAlign, CohereLabs Aya, smol-smoltalk (50,000 English), Dolly Hinglish, Alpaca Punjabi, 6,000 romanised Punjabi rows from IndicAlign's transliterated columns (downloaded by `301_sft_download.sh`) |
| Result | SFT validation loss 2.3100 to 1.6076; pretraining held-out cross-entropy rose from 2.2665 to 2.6867 |

## SFT round 2 (run 310, final model)

| Item | Value |
|---|---|
| Training | 291 steps (3 epochs), LR 3e-5 cosine to 3e-6 with 20 warmup steps |
| Data | 8,000 English-Hindi and 8,000 English-Punjabi pairs from AI4Bharat Samanantar, with every pair that shares an 8-word span with a FLORES passage removed (192,593 spans banned); 1,200 synthetic Hinglish and 800 synthetic romanised Punjabi conversations; 2,600 replay rows from round 1 |
| Result | validation loss 1.8567 to 1.5895 (step 50) to 1.6922 (final). The final step was kept because translation improved most |

## Benchmarks (script 305)

All models were scored by `305_eval.py` with the same zero-shot log-likelihood method. Bits per byte is measured on the 488 FLORES passages behind Belebele, so it does not depend on each model's tokenizer.

Bits per byte (lower is better):

| Model | Size | Hindi | Punjabi | English |
|---|---|---|---|---|
| SUTRADHAR V6 (step 77,420) | 1.04B ternary | 0.635 | 0.684 | 1.769 |
| SUTRADHAR after CPT (step 101,420) | 1.04B ternary | 0.502 | 0.534 | 1.198 |
| SUTRADHAR final (step 106,683) | 1.04B ternary | 0.558 | 0.598 | 1.368 |
| Qwen2.5-0.5B | 0.49B | 0.793 | 1.211 | 0.902 |
| SmolLM2-360M | 0.36B | 0.886 | 1.340 | 0.855 |
| Pythia-1B (300B tokens) | 1.01B | 0.776 | 1.064 | 0.890 |
| TriLM-1.1B (ternary, 300B tokens) | 1.15B ternary | 0.947 | 1.466 | 0.889 |
| Sarvam-1 (Indic-focused) | 2.53B | 0.452 | 0.597 | 0.832 |

Readings:

- After CPT, SUTRADHAR has the lowest Hindi and Punjabi bits per byte of the public models up to 1.2B in this comparison. Sarvam-1, about 2.5 times larger, is better on Hindi.
- English is the weakest area: bits per byte 1.198 after CPT against 0.83 to 0.90, and ARC-Easy 33.9 to 34.5 against 50 to 67 for the public models.
- On IndicSentiment, IndicCOPA and IndicXNLI (Hindi) the SFT model is at or above the sub-1.2B public models; Sarvam-1 is far ahead on all of them. Belebele is near chance for every small model, ours included.
- Translation (chrF++, 50 FLORES passages): 1.2 / 1.1 / 3.2 / 1.2 after round 1, 8.8 / 6.9 / 14.8 / 17.9 after round 2 (en-hi, en-pa, hi-en, pa-en). Qwen2.5-0.5B-Instruct scores 11.3 / 5.6 / 29.0 / 22.1.
- Not checked: whether FLORES passages appear in any model's pretraining data, ours included.

## Scripts

| Script | Purpose |
|---|---|
| `300_sutradhar_cpt.py` | CPT trainer: `preflight`, `benchmark`, `train` (auto-resume, rollback, `--set`), `status` |
| `301_sft_download.sh` | download the round-1 instruction datasets |
| `303_build_sft_data.py` | build packed, loss-masked round-1 rows |
| `304_sutradhar_sft.py` | SFT round 1, reusing the CPT trainer's model build and evaluation |
| `305_eval.py` | benchmark harness for SUTRADHAR and Hugging Face models; `--score-generations` scores translations |
| `305_eval_download.sh` | download Belebele, IndicXNLI, IndicCOPA, IndicSentiment, ARC-Easy |
| `306_models_download.sh`, `306b_models_download.sh` | download the comparison models |
| `307_run_evals.sh`, `308_rerun_evals.sh` | run all benchmarks, skipping finished ones |
| `309_build_sft_v2.py` | build the round-2 set with the FLORES 8-gram filter |
| `310_sutradhar_sft_v2.py` | SFT round 2 |
| `311_eval_sft_v2.sh`, `312_eval_sft_v2.sh` | benchmarks on the round-2 checkpoints |

SHA-256 of each file as copied from the DGX: [manifests/release_300_312_source_sha256.json](manifests/release_300_312_source_sha256.json).

## Not yet done

- Continue CPT from step 101,420 over the remaining 7.2B tokens of the mixture.
- Pack the final model with the 155b packer; the existing packed file was made from V6.
