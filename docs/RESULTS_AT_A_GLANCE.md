# Results at a glance — evidence grades

> Results in this table reflect **previously supplied console output and project reports**. The uploaded Step 218 archive contains source code rather than raw result artifacts. No experiments were re-executed during repository preparation.

**Evidence grades:** `reported execution` = result transcribed from a supplied execution log; `code inspected` = source was hash-checked/syntax-checked, without execution; `not verified` = quantitative run report unavailable.

| Track | Recorded outcome | Evidence status | Interpretation |
|---|---|---|---|
| Trained original 1.039B checkpoint | ~1.039B-parameter ternary BitLinear model | Recorded project history and architecture code | Model architecture/configuration exists; checkpoint weights intentionally excluded |
| Training continuation state | Step 72,320 protected source checkpoint; Step 77,420 inference-only export referenced | DGX history and source constants, not checkpoint inspect here | Do not infer epochs or quality gains from step number |
| V3 vs V4 matched 100-step pilot | Completed 100 steps per arm; Hindi V4-V3 CE +0.001255 (sample reported) | Previously supplied DGX console output | Small pilot; no statistically established general advantage |
| V5 length-matched packing | 8192 blocks × 1024 positions = 8,388,608 token positions | Previously supplied Step 125 pack output | Candidate; explicitly not QA/rights approved in historical report |
| Lossless ternary storage | 947,830,441 bytes packed versus 4,155,433,884 bytes FP32; 77.19% reduction | Step 155b artifact size and SHA log | File size only, not speed/energy improvement |
| C++ direct-packed matrix comparison | 64/64 passed | Step 185 DGX execution logs | Independent matrix outputs; not end-to-end logits |
| Direct-packed full model | 0/8 strict, 7/8 greedy | Step 191 numerical comparison logs | Failed strict equivalence |
| DGX tiled MKL full model | 8/8 strict | Step 200 DGX reference comparison | Transient decoded FP32 tiles; not T-MAC |
| DGX MKL EOS runtime | EOS ID 1; 11.69s one forward; ~1.05 GiB peak RSS | Step 201 output | One short run; not steady-state throughput |
| Windows tiled MKL smoke | 64 layers; IDs [1117,590]; 915,582,976-byte peak working set | Step 203 Windows output | Runs but not strict same-Windows dense equivalence |
| Windows full-row MKL local parity | 8/8 strict, 0.0 reported max absolute error | Step 211 user console logs | Temporary full-weight matrices; not efficient packed arithmetic |
| Windows vs DGX dense | 0/8 strict, 6/8 greedy agreement | Step 211 user console logs | Cross-platform exact logits not established |
| Experimental LUT arithmetic | 3/3 isolated | Step 212 Windows output | Not official T-MAC |
| Experimental LUT full model | 0/2 strict, greedy 2/2 | Step 213 Windows output | Candidate failed strict acceptance |
| Qwen3.5 conversational benchmark | 12 prompts; mean 22.46s and 4.17 tok/s | Step 205 Windows results (separate Qwen GGUF) | Not original SUTRADHAR weights |
| Qwen2.5 conversational comparator | 12 prompts; mean 6.58s and 17.74 tok/s | Step 205 Windows results (separate Qwen GGUF) | Model size and capacity differ |
| Model-assisted conversational quality | Qwen3.5 wins 9/12, Qwen2.5 wins 1/12, ties 2 | Step 215 scoring protocol | Not human blind evaluation |
| Demo health and memory | 3/3 EN/HI/PA HTTP 200; 3,232,878,592-byte summed peak working sets | Step 214b Windows test, 94 samples | Qwen+UI; shared pages may double count |
| Later GPU comparative/ablation results | Not supplied as raw numerical reports | Step 218 source scripts only | No invented values; awaiting saved metric reports |

## What not to claim

- **T-MAC:** The locally written LUT prototype is **not the official T-MAC library** and failed both full-model comparisons.
- **Model attribution:** Qwen3.5 generates the branded browser demo responses. Those samples are not evidence that original SUTRADHAR generates fluent multilingual dialogue.
- **Quality generalization:** The twelve-prompt model-assisted quality comparison is not independent human blind scoring or a standardized benchmark.
- **Cross-platform equivalence:** Exact DGX↔Windows logits failed the strict acceptance test, including two different greedy predictions.
- **Training results:** Possession of the 85 run scripts does not prove that every ablation completed or passed QA.
