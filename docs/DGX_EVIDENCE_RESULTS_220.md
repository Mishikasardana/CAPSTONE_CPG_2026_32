# DGX report-based aggregate evidence — 15 November 2026

The measurements below were extracted from **97 DGX JSON reports** in the user-supplied Step 220 review archive (original source path preserved in the coverage index). This is **documentary report extraction**, not an independent rerun or a publication-quality external audit.

Source scope: [`metrics/report_coverage.csv`](metrics/report_coverage.csv) lists all 97 redacted reports and their hashes; [`metrics/numerical_scalar_index.csv`](metrics/numerical_scalar_index.csv) holds numeric scalar fields extracted from the reports, without arrays, generated text or raw private records. Redacted full JSON reports remain outside Git pending human confidentiality and source-rights review.

## 1. Original 1B training checkpoint metrics

| Measure | Reported value |
|---|---:|
| Train loss | 5.806902 |
| Validation loss | 5.464577 |
| Validation per-token perplexity | 236.175978 |
| Test loss | 5.460761 |
| Test per-token perplexity | 235.276306 |
| Recorded epoch | 0.098111 |

**Interpretation:** A historical training checkpoint/snapshot, **not evidence that a complete epoch finished** or that this experiment alone demonstrates downstream conversational quality. Source: `runs/sutradhar_1b_h100_full_cpt_v1/final_metrics.json`.

## 2. V3 versus V4 paired 100-step pilot

| Language | Baseline CE | V3-control CE | V4-experimental CE | V4 − V3 CE |
|---|---:|---:|---:|---:|
| hi | 3.940678 | 3.939572 | 3.940827 | 0.001255 |
| pa | 3.737353 | 3.738771 | 3.736966 | -0.001805 |
| en | 2.306862 | 2.310525 | 2.308991 | -0.001533 |
| hinglish | 2.576005 | 2.575268 | 2.577237 | 0.001969 |

**Interpretation:** 100-step exploratory pilot; very small mixed-direction differences; no statistically established improvement and no complete source-rights QA confirmation. Source: `runs/sutradhar_120_compare_v3_v4_100step_v1/report.json`.

## 3. V6 BF16 matched GPU validation (historical report)

| Language | Target tokens | Cross entropy (nats/token) | Perplexity |
|---|---:|---:|---:|
| hi | 1120 | 4.086559 | 59.5347 |
| pa | 1408 | 4.020867 | 55.7494 |

**Limitations from source report:** provenance not independently established; whole-document exact-overlap screening only; short 32-token scoring; no architecture-controlled causal training ablation. Source: `runs/sutradhar_200_v6_bf16_matched_gpu_v1/report.json`.

## 4. Matched-text BPB comparison against Qwen2.5-1.5B base

**Metric:** bits per UTF-8 byte (BPB; lower is better on this selected set), with model-specific tokenization. This is separate from the SUTRADHAR-versus-Qwen2.5 generation comparison in section 7 and is not a general model superiority claim.

| Language | SUTRADHAR V6 BPB | Qwen2.5-1.5B BPB | Relative reduction on this set | Paired bootstrap 95% interval |
|---|---:|---:|---:|---|
| Hindi | 0.5030 | 0.7338 | 31.46% | 27.30%–35.41% |
| Punjabi | 0.5954 | 1.0667 | 44.18% | 40.27%–47.73% |
| Combined stratified | 0.5531 | 0.9144 | 39.51% | 36.60%–42.28% |

Bootstrap replicates: **20,000**. The original report cautions that test provenance, possible overlap, independence and comparability of training histories remain unresolved. The interval describes sampling variability in the selected documents, not training uncertainty. Sources: `runs/sutradhar_202_qwen_matched_bpb_v1/report.json` and `runs/sutradhar_203_paired_stat_validation_v1/report.json`.

## 5. Six-category provisional V3/V4/V6 BPB selection

| Category | V3 BPB | V4 BPB | V6 BPB | Qwen2.5-1.5B BPB | Best among candidates |
|---|---:|---:|---:|---:|---|
| hi | 0.6372 | 0.6373 | 0.6328 | 0.7961 | sutradhar_v6 |
| pa | 0.6550 | 0.6572 | 0.6503 | 1.1634 | sutradhar_v6 |
| en | 2.0501 | 2.0490 | 2.0324 | 1.0657 | qwen_2_5_1_5b |
| hinglish | 2.2790 | 2.2652 | 2.2599 | 2.3177 | sutradhar_v6 |
| roman_hi | 2.4469 | 2.4421 | 2.4391 | 2.5125 | sutradhar_v6 |
| roman_pa | 3.2307 | 3.2324 | 3.2166 | 3.1672 | qwen_2_5_1_5b |

V6 achieved the lowest BPB **among the three SUTRADHAR checkpoints for all six categories**. It did **not** beat the external model in every category. The report marks checkpoint choice **provisional**, with no independent standardized benchmark, no human ratings and no controlled training-history comparison. Source: `runs/sutradhar_271_v3_v4_v6_checkpoint_selection_gpu_v1/report.json`.

## 6. Packed storage and exception-ablation cautions

- Original reported packed storage: **947,830,441 B** versus **4,155,433,884 B** source, or **77.19% smaller**. The report describes sparse exact FP32 STE exceptions and decompression, not an efficient native packed GEMM. Source: `runs/sutradhar_155b_lossless_ternary_storage_v1/report.json`.
- Step 272 records `reference_fidelity_pass=false` and maximum packed reconstruction minus full-checkpoint BPB difference of **0.015181**. Consequently, **do not claim universal exact fidelity for this later BF16 comparison**. Source: `runs/sutradhar_272_packed_exception_impact_gpu_v1/report.json`.

## 7. Quality-review evidence

- DGX Step 269: `human_ratings_collected=false`; this is a blinded collection template and generation packet, **not a completed independent human study**.
- Windows Step 215: model-assisted comparison of **SUTRADHAR GGUF Q4_K_M versus Qwen2.5-1.5B-Instruct Q4_K_M** on 12 prompts. SUTRADHAR was preferred on 9, Qwen2.5 on 1, with 2 ties. The supplied report identifies SUTRADHAR as the generation backend; this is not human-blind or generalizable quality evidence.

## 8. Independent Windows CPU findings

- Windows full-row MKL versus Windows streaming dense reference: **8/8 exact-logit cases**; Windows dense versus DGX reference: **0/8 strict**. These are **distinct** evidence scopes.
- Group-4 ternary LUT: **3/3 isolated arithmetic**; **0/2 full-model strict logit**. The latter is a negative result.
- SUTRADHAR local demo smoke test: **3/3 EN/HI/PA requests**, 94 memory samples, peak summed working sets **3,232,878,592 B**. This is a process-group measurement, not isolated model memory.

## 9. What has not been established

No independent human-blind multilingual quality result; no final model-complete native ternary LUT/T-MAC equivalence; no universal DGX/Windows bitwise parity; no dataset redistribution rights based solely on this report import; no complete benchmark reproduction in this repository without the authorized original model and datasets. Many experimental scripts use historical paths and dependencies.

**Do not interpret the scalar index as a benchmark leaderboard:** it contains diverse experiments, different precision and sampling conventions, and sometimes exploratory/failed branches. Use original methodological descriptions and limitations before citing any value.
