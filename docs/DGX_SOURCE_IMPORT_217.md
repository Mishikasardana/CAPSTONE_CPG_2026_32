# DGX source import audit — Step 217 ZIP

**Imported:** 15 November 2026 from user-provided `sutradhar_dgx_sources_review_217.zip`.

The archive contains **20 source files** (`scripts/*.py`, `external_sources/*.py` and C++), plus `SOURCE_MANIFEST.json`. The file inventory and SHA-256 hashes are preserved unchanged in [`manifests/dgx_source_manifest_217.json`](manifests/dgx_source_manifest_217.json). The collector reported two nonexistent allowlist paths, which were **naming mistakes**, not known missing experiments. The actual Step 188 and 189 diagnostic source files were recovered separately from earlier assistant-provided script packages; their provenance is **historical local packages**, not the newly uploaded DGX ZIP.

## Results of cross-package hash comparison

| Comparison with Step 217 repository | Number of files | Treatment |
|---|---:|---|
| Byte-for-byte duplicate | 14 | Existing source retained; manifest records DGX filename and hash |
| New and previously absent | 5 | Imported under `experiments/dgx/` with original filename |
| Same basename, differing source | 1 | Preserve original DGX file in `experiments/dgx/original_sources/`, keep Windows export-aware variant in `src/kernels/` |

**Five added GPU scripts:** Steps **190** (forced reference quantized inputs), **194** (FP32 accumulation ablation), **196** (first boundary precision), **197** (MKL tiled oracle), and **201** (compiled MKL EOS benchmark).

The sole divergent C++ file is `packed_mkl_tiled_cpu.cpp`: the Windows variant adds a `SUTRADHAR_EXPORT` macro and `__declspec(dllexport)` for `_WIN32`; the numeric kernel body is otherwise identical in the supplied sources. No original files were altered in this import.

## What is *not* in the uploaded DGX ZIP

The manifest lists **248 other source-code candidates by filename and byte size only**. Their contents were *not* supplied and are *not* claimed to be reviewed, runnable, licensed or integrated. They include essential `scripts/27_train_sutradhar_1b.py`, `scripts/36_train_sutradhar_bitnet_1b.py`, `scripts/111_continue_sutradhar_v3_long_5000step.py`, the V4/V5/V6 matched training chain, baseline comparisons, data-rights checks and later GPU ablations.

`scripts/dgx/218_collect_training_and_bench_sources.py` requests a curated subset of these scripts without copying tensors, corpora, raw logs or credentials. Before any Git upload, an authorized project owner must inspect every selected source for confidentiality, hard-coded paths, credentials, external dataset licensing and patent disclosure restrictions.

**A filename inventory is not an experiment result.** This import does not establish historical numerical outcomes that lack supporting logs or output files.
