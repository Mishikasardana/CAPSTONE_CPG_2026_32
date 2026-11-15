# Technical reproducibility details

## Machine and software constraints (reported from prior test outputs)

- DGX Linux training/evaluation environment; historical compiled tiled MKL and EOS experiments ran there. DGX hardware/software specifics are not exhaustively attached in this snapshot.
- Windows CPU target: Intel Core i5-12450H laptop, **7.67 GiB usable RAM**, Python 3.11.9 venv, PyTorch 2.4.1+cpu, MSVC VS2022 Build Tools and Intel MKL; reported from the user's environment.
- Original vocabulary: 32,000; BOS 0, EOS 1, PAD 2. The special token mapping test passed. Encode/decode behavior is a separate, incomplete requirement.
- Packed checkpoint SHA-256: `8cedeff3e84d52c0c6528740c69a621f352001aefc7e9df461490a002cd59b8a`; size 947,830,441 bytes. **Not included.**

## Numerical parity tests

- Reference: Windows dense streaming PyTorch test (`experiments/windows/210_windows_fullrow_vs_dense.py`).
- Full-row MKL: reconstructed complete FP32 rows from packed representation on demand; eight of eight candidate-vs-local-reference last-token logit checks passed, with exactly zero reported difference.
- DGX tiled MKL (64-row): eight of eight exact comparisons passed against DGX-local reference.
- Cross-OS comparison: Windows dense vs DGX dense failed all eight strict tests; two case-level argmax mismatches; do not call cross-platform exact reproducibility established.
- Experimental group-4 ternary LUT: three isolated arithmetic tests passed with errors around `3e-8` to `5e-7`, but full-model windows-local logits failed both tested cases (maximum abs errors approximately 0.1467 and 0.1897). An isolated algebra test does not confer end-to-end model equivalence.

## Conversational demo (a distinct model)

- Uses llama.cpp and **Qwen3.5-4B Q4_K_M** (not SUTRADHAR trained weights). Qwen2.5-1.5B-Instruct Q4_K_M was the comparator.
- Existing matched prompt benchmark: 12 prompts, 2 per language/style group (English, Hindi, Punjabi, Hinglish, Roman Hindi, Roman Punjabi); temperature 0, seed 2052026, context 2048, maximum generation 160 tokens, 8 threads. Source: uploaded `raw_results.json` and `experiments/conversation/205_compare_qwen_windows.py`.
- Twelve responses per model yielded measured averages of 22.46 s / 4.17 generated tokens per second for Qwen3.5 versus 6.58 s / 17.74 tokens per second for Qwen2.5 in the historical matched run. Quality scoring was model-assisted, not human blinded. Several completions hit the token limit.
- Stability: 3/3 (EN, HI, PA) HTTP 200 after fixing the port-detection script; measured 94 samples at 0.5 s, 3,232,878,592 bytes peak *sum* working sets for Qwen + UI. This is not physical system RSS or a simultaneous SUTRADHAR+Qwen claim.

## What is supplied

Source code and narrative evidence, **not a fully turnkey replicated benchmark**. Historical numbered scripts have absolute experiment-path assumptions, dependencies that are not fully pinned, and missing model/data assets. Compile/run only after adapting and verifying the original environment. Do not silently replace original evaluation models with the conversational demo's Qwen engine.
