# SUTRADHAR

### Multilingual ternary language-model research for a capstone project

SUTRADHAR is a research project on a roughly 1.039-billion-parameter multilingual language model with ternary BitLinear components, compact checkpoint storage, and CPU inference. This repository is a curated research archive containing model and kernel source, historical training and evaluation scripts, selected results, and reproducibility documentation.

> This source snapshot is not a ready-to-train release. Checkpoints, training corpora, token caches, private evaluation examples, and many original run reports are excluded. Results below are reported with the scope and caveats recorded in the accompanying evidence.

## Overview

The project studies whether ternary-weight language-model components and compact checkpoint storage can support multilingual language modeling and practical CPU inference. Its research includes data and tokenizer preparation, model-training variants, held-out language-model evaluation, packed-weight experiments, and numerical comparisons between CPU implementations and local dense references.

Evaluation categories in the archived reports include English, Hindi, Punjabi, Hinglish, Romanized Hindi, and Romanized Punjabi. Coverage varies across experiments. The project history contains multiple training and checkpoint lineages, so results from different variants should not be presented as one uninterrupted training run.

## Objectives

- Document the design and training history of the multilingual SUTRADHAR model.
- Study multilingual data preparation, tokenizer choices, and model variants.
- Measure ternary checkpoint storage and investigate CPU inference kernels.
- Evaluate language-model loss and numerical behavior using bounded comparisons.
- Preserve negative and inconclusive findings with successful results.

## Model

Project records describe SUTRADHAR as approximately 1.039 billion parameters and use an original 32,000-token vocabulary. The original checkpoint is excluded from this repository. The checked-in model source is a configuration snapshot, and the exact configuration should be checked against the script and checkpoint for each experiment.

The BitLinear implementation quantizes weights to ternary values −1, 0, and +1 using an absolute-mean scale and a straight-through estimator. Its activation path uses per-token 8-bit fake quantization. The tokenizer mapping verified in the recorded Windows and DGX checks is BOS 0, EOS 1, and PAD 2. A full tokenizer encode/decode behavioral round trip remains unverified.

The packed-storage work encodes ternary values compactly and stores sparse exact-value corrections. The compiled MKL CPU diagnostic reconstructs temporary floating-point rows or tiles for matrix operations. These tests do not establish native packed ternary matrix multiplication or a validated T-MAC implementation.

## Methodology

### Data and tokenizer preparation

Historical scripts cover input and source checks, evaluation-split preparation, token-cache construction, multilingual and code-mixed data candidates, tokenizer experiments, and overlap or provenance audits. The original 32,000-token vocabulary is the recorded reference tokenizer. Candidate data and tokenizers remain experimental unless a report identifies them as the evaluated configuration.

Training data, token caches, private evaluation passages, and tokenizer binaries are not included. Source code alone cannot reconstruct every historical split or establish redistribution rights.

### Training and ablations

The archive contains early baseline work, ternary model training and export code, teacher–student and cross-entropy controls, and later V3–V6 multilingual variants. These represent separate experiment lineages. The V3/V4 paired pilot used 100 training steps per arm and produced small mixed-direction differences. It does not establish a general training improvement.

Some historical data candidates were marked as awaiting quality or rights approval, or as not approved for training. Check source-status notes and authorization requirements before reusing a workstream. The archive includes 85 selected DGX training, multilingual, benchmark, and provenance scripts whose hashes were verified during import. Script inclusion does not show that a run completed or passed.

### Evaluation

Recorded language-model metrics include cross-entropy, perplexity, and bits per UTF-8 byte (BPB). BPB comparisons use model-specific tokenization on selected matched text. Lower BPB describes only the tested set and does not establish general model superiority.

Some paired comparisons use 20,000 document-bootstrap replicates. The resulting interval describes sampling variation in the selected documents, not variation across training runs. Data provenance, possible overlap, comparable training histories, and independent evaluation remain limitations.

### CPU inference and numerical checks

CPU studies compare matrix-level outputs, full-model last-token logits, greedy token agreement, and memory use against dense references. DGX and Windows results are reported against local references on each platform. A pass against one local reference does not establish cross-platform bitwise equivalence.

The direct-packed and group-4 lookup-table implementations retain failed full-model parity results. The compiled tiled and full-row MKL paths use temporary floating-point reconstruction for arithmetic, so their results must not be attributed to a native packed ternary kernel.

## Selected results

These values come from supplied execution logs and report-derived summaries. They were not rerun while preparing this README.

| Experiment | Reported result | Scope and limitation |
|---|---|---|
| Original 1B training snapshot | Train loss 5.806902, validation loss 5.464577, test loss 5.460761; recorded epoch 0.098111 | Historical snapshot, not a completed epoch or conversational-quality result |
| V3/V4 paired pilot | 100 steps per arm; V4 minus V3 cross-entropy +0.001255 for Hindi and −0.001805 for Punjabi | Exploratory, small, mixed-direction differences |
| V6 matched BPB comparison | SUTRADHAR V6 vs Qwen2.5-1.5B base: Hindi 0.5030 vs 0.7338; Punjabi 0.5954 vs 1.0667 | Selected-text comparison with unresolved provenance, overlap, and training-history comparability |
| Paired BPB bootstrap | Combined relative BPB reduction 39.51%, reported 95% interval 36.60%–42.28% | 20,000 document-bootstrap replicates; interval is not training uncertainty |
| V3/V4/V6 checkpoint selection | V6 had the lowest BPB among those SUTRADHAR variants in six of six categories | Provisional selection; Qwen2.5 scored lower BPB in English and Roman Punjabi |
| Packed checkpoint storage | 947,830,441 bytes vs 4,155,433,884 bytes for the reported FP32 source, a 77.19% reduction | Storage result, not a speed or energy measurement |
| Direct-packed CPU implementation | 64/64 matrix checks passed; 0/8 strict full-model comparisons passed, with 7/8 greedy agreement | Matrix-level checks did not establish full-model equivalence |
| Compiled tiled MKL on DGX | 8/8 strict comparisons passed against the DGX-local dense reference | Temporary decoded floating-point tiles |
| Windows full-row MKL | 8/8 strict comparisons passed against the Windows-local dense reference, with zero reported maximum logit error | Full-row diagnostic path; not cross-platform parity |
| Windows vs DGX dense reference | 0/8 strict comparisons passed, with two greedy mismatches | Cross-platform exact arithmetic was not established |
| Experimental group-4 lookup table | 3/3 isolated arithmetic tests passed; 0/2 full-model strict comparisons passed | Experimental result, not validated T-MAC |

The full report-based tables are in [DGX evidence and results](docs/DGX_EVIDENCE_RESULTS_220.md). CPU implementation results and evidence grades are summarized in [results at a glance](docs/RESULTS_AT_A_GLANCE.md) and [verified limitations](docs/VERIFIED_LIMITATIONS.md).

## SUTRADHAR and Qwen2.5 generation comparison

The supplied generation report covers 12 prompts, with two prompts in each of six language or script groups: English, Hindi (Devanagari), Punjabi (Gurmukhi), Hinglish, Romanized Hindi, and Romanized Punjabi. Per your clarification, the report's “selected backend” is SUTRADHAR and its “reference backend” is Qwen2.5-1.5B-Instruct. Both were run as CPU-only GGUF Q4_K_M models through llama.cpp with temperature 0, seed 2052026, a 160-token output limit, 8 threads, 2,048-token context, and thinking disabled.

| Measure | SUTRADHAR | Qwen2.5-1.5B-Instruct |
|---|---:|---:|
| Aggregate rubric score | 111/144 | 47/144 |
| Correctness | 33/48 | 13/48 |
| Language adherence | 46/48 | 23/48 |
| Helpfulness | 32/48 | 11/48 |
| Model-assisted preference | 9/12 prompts | 1/12 prompts |
| Ties |  | 2/12 prompts |
| Mean response latency | 22.46 s | 6.58 s |
| Mean per-prompt generation throughput | 4.17 tokens/s | 17.74 tokens/s |
| Outputs reaching the 160-token limit | 5/12 | 5/12 |

The report's preference totals are 9 SUTRADHAR wins, 1 Qwen2.5 win, and 2 ties. The reported rubric scores are aggregated across all 12 prompts. These results describe this prompt set and configuration; they do not establish broad multilingual quality or general model superiority. The report records both systems failing the Roman Punjabi subtraction prompt.

**Evaluation limitation:** rubric scoring and preference were produced by a model-assisted review. The blind human score sheet in the report is blank, so there are no independent human ratings. The report labels the systems only as “selected backend” and “reference backend”; the SUTRADHAR/Qwen2.5 attribution above follows your clarification. These are generation results, separate from the selected-text language-model BPB comparison reported above.
## Repository layout

| Path | Contents |
|---|---|
| src/sutradhar | Model and quantization source snapshots |
| src/inference | CPU inference diagnostics and smoke-test implementations |
| src/kernels | C++ packed-storage, MKL, and experimental lookup-table kernels |
| dgx_workspace/scripts | Historical training, preprocessing, and evaluation scripts |
| dgx_workspace/external_sources | Imported GPU evaluation, provenance, and audit scripts |
| experiments/dgx | Selected numerical diagnostics and reference scripts |
| experiments/windows | Windows parity, tokenizer, lookup-table, and stability experiments |
| experiments/conversation | Archived conversation experiment source; see the quality report for the supplied comparison's model attribution |
| docs | Methodology, results, limitations, report coverage, and source manifests |
| scripts | Collection, inventory, validation, and Windows staging utilities |

## Reproducing an experiment

Start with [RUNBOOK.md](RUNBOOK.md) and select a bounded experiment from the [experiment registry](docs/EXPERIMENT_REGISTRY.md). Read its source, expected inputs, environment assumptions, acceptance criteria, and evidence report before running it.

There is no single command that reproduces the full project. Historical scripts may use absolute paths and require CUDA hardware, compiler or MKL installations, checkpoints, datasets, or Python packages that are not supplied or pinned here. Previously reported Windows CPU tests used Python 3.11.9, PyTorch 2.4.1+cpu, Visual Studio 2022 Build Tools, Intel MKL, and an Intel Core i5-12450H laptop with about 7.67 GiB usable RAM. DGX training and evaluation used a separate Linux/CUDA environment. These are reported historical environments, not a guarantee that the current checkout runs unchanged.

The reported packed checkpoint SHA-256 is 8cedeff3e84d52c0c6528740c69a621f352001aefc7e9df461490a002cd59b8a. The checkpoint is not included. For a new experiment, record the exact script revision, checkpoint and tokenizer identifiers, data-split hashes, seeds, software and hardware versions, output location, and acceptance criteria. Keep private data and large model artifacts outside Git.

## Reproducibility limits

- This repository is a source and evidence archive, not a turnkey training package.
- The 97 DGX numerical reports were summarized into aggregate evidence. The raw reports are excluded, and report extraction is not an independent audit.
- The 12-prompt SUTRADHAR/Qwen2.5 generation comparison was model-assisted. Its report has no human ratings, and its selected/reference labels are attributed according to the project clarification. The archived conversation script retains legacy model defaults and is not the source or rerun protocol for these scores.
- Tokenizer special-token IDs are recorded, but behavioral encode/decode testing remains incomplete.
- Exact DGX/Windows parity was not achieved. Full-model parity also failed for the direct-packed and lookup-table paths.
- Data provenance, possible evaluation overlap, complete seed/configuration lineage, and redistribution rights require review beyond the included source.

See [training methodology](docs/DGX_TRAINING_METHODOLOGY.md), [multilingual quality notes](docs/MULTILINGUAL_QUALITY.md), [technical reproducibility details](docs/REPRODUCIBILITY_DETAILS.md), [report coverage](docs/RESULT_REPORTS_PENDING.md), and [publication controls](docs/SAFETY_AND_PUBLICATION.md) for details.

## Data, privacy, and licensing

Checkpoints, corpora, token caches, private evaluation prompts, raw generations, and credentials are excluded. This repository snapshot does not grant permission to redistribute model weights, datasets, or third-party materials. No open-source license is granted by the repository. Review source and data rights, confidentiality requirements, and capstone or publication rules before distributing it outside the project.


## Continued pretraining, SFT and benchmarks (scripts 300 to 312)

After V6, the model was continued for 24,000 steps on 6.29B tokens (step 101,420), then given two rounds of supervised fine-tuning (final model at step 106,683) and scored against public models with one benchmark script. The trainers, data builders, benchmark harness and results are described in [training after V6](docs/TRAINING_300_312.md), with the CPT operating guide in [CPT runbook](docs/CPT_300_RUNBOOK.md). The code that built the 32,000-token tokenizer and its fertility result are in [tokenizer](tokenizer/README.md).
