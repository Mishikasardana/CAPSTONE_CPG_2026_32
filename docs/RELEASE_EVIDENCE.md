# SUTRADHAR — Capstone verification and release status

**Evidence cutoff:** 15 November 2026. **Status:** working Windows CPU prototype and conversational demo; not a claim that all research goals are complete. This status summary is based on reported execution logs; attached runtime artifacts and private datasets were not independently rerun for this document.

## Components and attribution

- **SUTRADHAR** is the original ~1.039B-parameter multilingual model, trained ternary BitLinear architecture, original tokenizer and packed-weight CPU-inference research system.
- The supplied generation report identifies **SUTRADHAR GGUF Q4_K_M as the CPU-only llama.cpp backend** and **Qwen2.5-1.5B-Instruct Q4_K_M as the comparator**. The 12-prompt scores are model-assisted and should not be described as human-blind or general superiority evidence.
- The validated CPU **packed-storage compiled MKL** implementation temporarily reconstructs FP32 row tiles/matrices for arithmetic. This is not the direct-packed native kernel, nor T-MAC.

## Completed / observed tests

| Test | Observation | Interpretation |
|---|---|---|
| Checkpoint integrity | SHA-256 matches DGX and Windows: `8cedeff3e84d52c0c6528740c69a621f352001aefc7e9df461490a002cd59b8a` | Transfer verified |
| Packed storage | 947,830,441 bytes vs 4,155,433,884 original checkpoint bytes (77.19% reduction) | Compressed artifact size verified |
| Direct-packed C++ full-matrix tests | 64/64 pass | Kernel arithmetic valid at tested tolerances |
| Direct-packed autonomous full-model parity | 0/8 strict passes; 7/8 greedy predictions agree (DGX, Step 191) | Strict full-model parity **not achieved** in this mode |
| DGX compiled MKL row-tiled autonomous comparison | 8/8 pass, zero reported last-token logit error (Step 200) | Same-DGX equivalence for tested inputs |
| Windows compiled tiled-MKL inference | PASS, 64 packed-storage layers, 2 tokens generated; 915,582,976-byte peak process working set (Step 203) | Working standalone Windows CPU inference; not an equivalence proof |
| Windows full-row compiled MKL versus **Windows dense reference** | 8/8 pass, zero reported last-token logit error (Step 211) | Same-Windows numerical parity under original tolerances, full-row temporary decoding |
| Windows dense reference versus DGX dense reference | 0/8 strict passes; greedy predictions mismatch cases 4 and 5 (Step 211) | Cross-platform numerical parity **not** established |
| Original tokenizer ID verification | 32,000 IDs; BOS=0, EOS=1, PAD=2 (DGX + Windows, Steps 208c/208) | Serialized mappings verified; tokenizer behavioral round-trip not tested |
| EOS-aware native/compiled generation | PASS for configured EOS=1 when emitted (Steps 193/201) | EOS stopping observed; generation quality not established |
| Ternary group-4 lookup-table kernel | 3/3 isolated synthetic arithmetic cases PASS (Windows, Step 212) | Isolated arithmetic validation only |
| Experimental LUT full-model versus Windows dense | 0/2 strict passes (Step 213) | Full-model LUT equivalence **failed**; not a validated T-MAC implementation |
| SUTRADHAR GGUF on Windows | 12/12 prompts generated, zero execution errors, 4.17 generated tok/s mean (Step 205) | Reported conversational backend; quality scores are model-assisted, not human-blind |
| SUTRADHAR-branded live UI, English/Hindi/Punjabi | 3/3 HTTP 200 and valid replies (Step 214b) | Short functional stability check PASS |
| Live-demo process memory | 94 samples, peak summed working sets 3,232,878,592 bytes (3.01 GiB), peak summed private bytes 2,372,894,720 bytes (~2.21 GiB) | SUTRADHAR + UI process group; not model-only memory. Summed working sets can double-count shared physical pages |

## Remaining or explicitly unproven claims

1. **Human-blinded multilingual quality assessment:** The available 12-prompt SUTRADHAR-versus-Qwen2.5 comparison is model-assisted, not independent human scoring. Do not claim human ratings or statistically established model superiority.
2. **Tokenizer behavioral round-trip:** Serialized special IDs are checked, but encode/decode behavior with a compatible runtime has not been validated in the recent Windows test.
3. **Full-model LUT/T-MAC optimization:** The candidate LUT kernel failed full-model parity. It has not been validated as an inference replacement or performance improvement, and is not the official T-MAC library.
4. **Cross-platform FP32 reproducibility:** Windows and DGX dense references differ. Do not claim bit-identical logits across CPU environments.
5. **Deployment scope:** The supplied generation report identifies SUTRADHAR as the conversation backend and Qwen2.5 as the comparator. Combined RAM numbers describe the UI + backend process group and are not model-only memory.
6. **8B-scale experiments / broader language evaluation:** Not completed by these CPU deployment tests.
7. **Release readiness:** Source provenance, licensing, patent-disclosure considerations, code review, and private repository push remain outstanding.

## Private repository checklist

Stage whitelisted research `.py`, `.cpp`, `.ps1`, and documentation only. The browser UI source is not part of this checkout. Include the corrected Step 210/212/213/214 source files and preserve failed reports in documentation. Review code for tokens, credentials, internal addresses and confidential patent materials before committing. Do **not** include trained checkpoints, GGUF weights, full datasets, raw conversation logs, model-key mappings or private scores. Keep the repository private unless release rights are explicitly approved. Do not assert that a repository has been created or pushed until confirmed.

## Suggested release wording

> SUTRADHAR demonstrates a multilingual ternary-weight research model, losslessly packed storage, and CPU inference on a Windows laptop. In the supplied 12-prompt CPU generation comparison, SUTRADHAR is the llama.cpp backend and Qwen2.5-1.5B-Instruct is the comparator; model-assisted scoring preferred SUTRADHAR on 9 prompts, Qwen2.5 on 1, with 2 ties. Experimental direct-packed and lookup-table kernels retain their reported correctness limitations; no T-MAC full-model equivalence is claimed.
