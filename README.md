# SUTRADHAR
### Multilingual ternary-LLM research · training history · CPU inference · reproducibility record

**Research artifact snapshot — 15 November 2026 (Step 221 evidence integration)** · Target repository: `Mishikasardana/ICDE_2027_LLM` · **Private-source review required**

> SUTRADHAR investigates a ~1.039B-parameter ternary BitLinear language model, an original 32k-token tokenizer, multilingual and code-mixed training, compressed weight representation and CPU inference. This repository includes historical **research source code and documented experimental outcomes**. It intentionally **does not include checkpoints, datasets or private raw evaluations**. This edition includes extracted aggregate results from **97 redacted DGX result reports**, as well as earlier verified Windows console outputs. Imported reports were inspected, not independently re-executed.

The SUTRADHAR-branded chat UI uses **Qwen3.5-4B Q4_K_M GGUF** through llama.cpp. The UI displays results for the trained SUTRADHAR checkpoint from a separate CPU smoke test. [Demo implementation](demo/demo_server.py)

## Start here

| Read | Why |
|---|---|
| [Research methodology and ablation design](docs/DGX_TRAINING_METHODOLOGY.md) | Baselines; original 1B training; V3/V4/V5/V6 pilots; GPU controls and source-rights checks |
| [Results at a glance](docs/RESULTS_AT_A_GLANCE.md) | All major numeric results, evidence basis, and acceptance caveats |
| **[DGX experimental numerical evidence](docs/DGX_EVIDENCE_RESULTS_220.md)** | **97 report coverage, historical 1B metrics, V3/V4, V6, BPB, bootstrap, checkpoint selection, caveats** |
| [Machine-readable scalar evidence index](docs/metrics/numerical_scalar_index.csv) | Extracted numeric fields from the 97 redacted reports; text and arrays omitted |
| [Chronological experiment registry](docs/EXPERIMENT_REGISTRY.md) | Step numbers and positive/negative findings |
| [85-file DGX source catalog](docs/DGX_SCRIPT_CATALOG.md) | Direct links to original source files by workstream |
| [Full numerical limits](docs/VERIFIED_LIMITATIONS.md) | Actual equivalence boundaries; no direct-packed/T-MAC overclaim |
| [Runbook](RUNBOOK.md) | Environments, historical file layout, bounded verification, safe Git publication |
| [Report coverage and remaining gaps](docs/RESULT_REPORTS_PENDING.md) | Imported 97 review reports; original unredacted materials intentionally excluded |
| [Confidentiality and rights](docs/SAFETY_AND_PUBLICATION.md) | Private-repo controls, omissions and scientific caveats |

## Project architecture

```text
                           ORIGINAL SUTRADHAR RESEARCH
training / multilingual cache / tokenizer-v3 candidates / V3–V6 ablations
                                      │
                           original 32k-token tokenizer
                                      │
                         trained ~1.039B ternary BitLinear
                                      │
                       lossless packed ternary weight storage
                                      │
          ┌───────────────────────────┼────────────────────────────┐
   direct-packed C++            MKL dense reconstruction       group-4 LUT study
   64/64 matrix PASS            DGX tile: 8/8 PASS             isolated: 3/3 PASS
   full-model: FAIL             Windows full-row: 8/8 PASS    full-model: 0/2
          │                            │                            │
      research path              diagnostic CPU oracle         unvalidated candidate

                       SEPARATE CONVERSATIONAL SHOWCASE
         browser UI (SUTRADHAR branding) → local API → llama.cpp → Qwen3.5 GGUF
```

## Verified/reported headline results

| Area | Result | Do not infer |
|---|---|---|
| Packed checkpoint storage | **947,830,441 bytes** packed vs **4,155,433,884 bytes** FP32, **77.19% reduction** | Training improvement or faster inference |
| Compiled direct-packed full matrices | **64/64 PASS** | Full-model numerical parity |
| Direct-packed full-model original logits | **0/8 strict**, 7/8 greedy | Equivalent model outputs |
| DGX compiled 64-row tiled MKL | **8/8 strict PASS** | Direct-packed or T-MAC execution |
| Windows full-row MKL vs Windows dense | **8/8 strict PASS**, 0.0 reported max error | Same exact logits across operating systems |
| Windows dense vs DGX dense | **0/8 strict**, 6/8 greedy | Portable bit-identical arithmetic |
| Experimental ternary group-4 LUT | **3/3 isolated PASS**, **0/2 full-model strict** | Validated T-MAC integration |
| Windows compiled packed-storage MKL smoke | **64 layers**, 2 generated token IDs; **~873 MiB** peak working set | Interactive sustained performance or full-row numerical equivalence |
| [Windows CPU chat demo](#windows-cpu-chat-demo-results) | **3/3 HTTP 200** in the live smoke test. Model-assisted benchmark scores were **111/144** for Qwen3.5-4B and **47/144** for Qwen2.5-1.5B-Instruct. | Three live requests and 12 paired benchmark prompts |

The EOS/BOS/PAD token mapping **1/0/2** passed on Windows and the original tokenizer has 32,000 IDs; full encode/decode round-trip remains unverified. See [Results](docs/RESULTS_AT_A_GLANCE.md) for context and source type.

### Windows CPU chat demo results

The demo ran on an Intel Core i5-12450H Windows laptop with approximately 7.67 GiB of usable RAM. The comparison benchmark and the live UI smoke test used different decoding settings. [Reproduction details](docs/REPRODUCIBILITY_DETAILS.md)

#### Paired generation benchmark (Steps 205 and 215)

Both models answered the same 12 prompts, two each in English, Hindi (Devanagari), Punjabi (Gurmukhi), Hinglish, Romanized Hindi and Romanized Punjabi. Each run used 8 CPU threads, a 2,048-token context, temperature 0, seed 2052026 and a 160-token output limit. [Benchmark script](experiments/conversation/205_compare_qwen_windows.py)

| Measure | Qwen3.5-4B Q4_K_M | Qwen2.5-1.5B-Instruct Q4_K_M |
|---|---:|---:|
| Correctness (out of 48) | 33 | 13 |
| Language adherence (out of 48) | 46 | 23 |
| Helpfulness (out of 48) | 32 | 11 |
| **Total rubric score (out of 144)** | **111** | **47** |
| Preferred responses | 9/12 | 1/12 |
| Mean response time | 22.46 s | 6.58 s |
| Mean per-prompt generation rate | 4.17 tokens/s | 17.74 tokens/s |
| Responses that hit the token limit | 5/12 | 5/12 |

The single model-assisted review recorded two ties. The human-rating sheet was blank. Both models missed the Romanized Punjabi subtraction prompt, and the Qwen3.5 English discount answer was cut off before giving the complete amount. The score differences describe this 12-prompt set. [Per-prompt scores](docs/tables/quality_scores_model_assisted_215.csv)

#### Live browser smoke test (Step 214b)

The live UI used Qwen3.5-4B with temperature 0.3, top-p 0.9 and an output limit of 192 tokens. Three consecutive requests returned HTTP 200 and non-empty replies. [Demo launcher](demo/206_launch_demo.ps1) · [Gateway settings](demo/demo_server.py)

| Request | HTTP status | Wall time |
|---|---:|---:|
| English, RAM vs. SSD | 200 | 23.51 s |
| Hindi, mango subtraction | 200 | 9.07 s |
| Punjabi, book subtraction | 200 | 14.82 s |

Across 94 samples taken every 0.5 seconds, the UI and chat-service processes reached **3.01 GiB peak summed working sets** and **2.21 GiB peak summed private bytes**. Summed working sets can count shared pages more than once. The first trial returned HTTP 502 for Punjabi. The repeat passed after changes to process discovery and memory sampling, and the cause of the original 502 remained undetermined. [Stability and memory test](experiments/windows/214_demo_stability.py)

### Additional DGX report-derived evidence (Step 220)

| Evaluation | Source-supported value | Interpretation |
|---|---|---|
| Historical 1B H100 snapshot | Validation loss **5.4646**, test loss **5.4608**, recorded epoch **0.0981** | Training snapshot, **not** proof of a completed epoch |
| V3/V4 100-step pilot | Hindi V4 − V3 CE **+0.001255**, Punjabi **−0.001805** | Mixed tiny differences, exploratory only |
| V6 matched BF16 evaluation | Hindi CE **4.0866**, Punjabi CE **4.0209** | Selected windows; overlap/provenance limits |
| Matched-text SUTRADHAR V6 vs Qwen2.5-1.5B base | Hindi BPB **0.5030 vs 0.7338**, Punjabi **0.5954 vs 1.0667** | Selected research texts, not a general superiority claim |
| Paired document bootstrap | Combined relative BPB reduction **39.51%** (95% interval **36.60–42.28%**) | Sampling CI on selected data; no training-causal inference |
| V3/V4/V6 checkpoint selection | V6 lowest BPB of SUTRADHAR variants in **6/6 categories** | Provisional checkpoint selection; no human-rating result |
| Step 272 packed exception counterfactual | `reference_fidelity_pass=false` | Limits exact reconstruction claims in that GPU evaluation |

See **[DGX Evidence & Results](docs/DGX_EVIDENCE_RESULTS_220.md)** for exact methods, detailed per-language tables, source filenames and limitations.

### Multilingual research and ablations

Historical code includes baseline dataset verification and early LLaMA-family training; native ternary BitLinear training/checkpointing; teacher–student CE controls; original tokenizer and balanced tokenizer candidates; V3/V4 matched continuation; EOS and generation probes; length-matched V5 sampling; V6 privacy/governance candidate variants; matched GPU BF16, BPB and bootstrap evaluations; newer synthetic distillation, checkpoint selection and multilingual quality-packet scripts. **85 selected DGX Python scripts were imported byte-for-byte with SHA-256 verification**, beyond the earlier 20 DGX numerical sources and Windows code. The exact files and their purposes appear in the [script catalog](docs/DGX_SCRIPT_CATALOG.md).

From earlier run history: a protected checkpoint at **step 72,320** seeded the paired **100-step V3/V4** pilot; the reported Hindi CE contrast V4 − V3 was **+0.001255** (a tiny pilot difference, not a significant general gain). V5 packing produced **8,192 × 1,024 = 8,388,608** token positions but remained a candidate with unresolved QA/rights status. These observations do not establish universal performance improvements. **97 redacted DGX numerical reports have since been received.** The [evidence tables](docs/DGX_EVIDENCE_RESULTS_220.md) and [scalar index](docs/metrics/numerical_scalar_index.csv) provide their usable aggregate results, while keeping private content out of Git.

## Repository structure

```text
README.md / RUNBOOK.md              overview and reproduction entry points
src/sutradhar/                     original model / LABS-PQH source snapshots
src/inference/ / src/kernels/       CPU execution and experimental kernels
experiments/dgx/                   selected CPU/logit diagnostics imported earlier
experiments/windows/               Windows local parity, LUT and demo tests
experiments/conversation/          Qwen GGUF local A/B benchmark scripts
dgx_workspace/scripts/             48 historical training and multilingual sources
dgx_workspace/external_sources/    37 benchmark and provenance source files
demo/                              Qwen-backed demo UI and launcher
docs/                              results, 97-report scalar index, limitations, script catalog, manifests
scripts/dgx/ / scripts/windows/    collectors, metadata-only inventory, safe Git review
```

**Do not run the research scripts in place without reviewing their assumptions.** Many retain original absolute DGX paths, require CUDA, data rights, Python packages or checkpoints not in this repo. They are provided as an auditable historical source archive, not a turnkey model-training distribution.

## Reproduction quick start

1. Read [`RUNBOOK.md`](RUNBOOK.md) and select one clearly bounded experiment. The Windows target was an Intel Core i5-12450H with ~7.67 GiB usable RAM, Python 3.11.9, PyTorch 2.4.1+cpu, MSVC 2022 and Intel MKL.
2. Obtain the original checkpoint and tokenizer **only from an authorized channel**. Compressed checkpoint SHA-256: `8cedeff3e84d52c0c6528740c69a621f352001aefc7e9df461490a002cd59b8a` (file deliberately excluded).
3. Inspect and adapt historical paths; use the installed system's MKL/compiler. The `experiments/windows/210_*` source defines a Windows **local** numerical oracle; it does not guarantee Linux/Windows identity.
4. For CPU browser conversation, separately install and license Qwen3.5 GGUF and llama.cpp. The branded UI runs those weights, **not the original ternary model**.
5. If conducting full training or GPU benchmarking, consult the exact `dgx_workspace/` originals, preserve seed/config/data/checkpoint hashes, and secure data rights. No model, optimizer or corpus is supplied here; extracted aggregate report metrics are available, but do not independently reproduce the experiments.

## Evidence, reproducibility and limits

We preserve **both successes and failures**. The source snapshot does not establish generalizable T-MAC, 8-GB end-to-end user conversation using original SUTRADHAR weights, strict cross-platform equivalence, or all-language quality. It also does not independently verify training-data redistribution rights or independently reproduce every historical GPU report. See [DGX evidence tables](docs/DGX_EVIDENCE_RESULTS_220.md), the [limitations](docs/VERIFIED_LIMITATIONS.md) and the [report coverage notes](docs/RESULT_REPORTS_PENDING.md).

A private GitHub development repository is not necessarily an anonymous/open reviewer artifact for ICDE submissions; any publication release requires separate licensing, confidentiality and current venue-guideline review. No license is granted by this package.

## Provenance and safe collaboration

- Imports: DGX 217 (20 selected sources) + DGX 218 (85 selected scripts), original code preserved; Step 220 (97 redacted JSON reports) represented by aggregate tables and numeric-only scalar index. Manifests contain SHA-256 and relative path details.
- Security: no checkpoints, `.gguf`, large datasets, private generation records, credentials or raw output logs. Automated static checks are supplementary, not proof of complete clearance.
- Review [publication checklist](docs/SAFETY_AND_PUBLICATION.md) and use [`scripts/windows/221_stage_private_repo_branch.ps1`](scripts/windows/221_stage_private_repo_branch.ps1) to create a **new branch** on the existing target repo. It stops for review and requires explicit approvals before commit/push. **This artifact has not been pushed to GitHub.**
