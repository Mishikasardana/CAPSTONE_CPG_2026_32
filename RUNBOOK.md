# SUTRADHAR reproduction and private-repository runbook

## 1. Scope

This is a source-only snapshot with historically numbered scripts. **It is not a ready-to-train clone.** Read [`README.md`](README.md), [`docs/RESULTS_AT_A_GLANCE.md`](docs/RESULTS_AT_A_GLANCE.md), [`docs/DGX_TRAINING_METHODOLOGY.md`](docs/DGX_TRAINING_METHODOLOGY.md) and [`docs/SAFETY_AND_PUBLICATION.md`](docs/SAFETY_AND_PUBLICATION.md) before executing experiments.

### Original environments (reported from user outputs)

- Windows CPU: `D:\SUTRADHAR_1B_CPU`, Python 3.11.9 in `.venv`, torch 2.4.1+cpu, Intel i5-12450H, VS2022 Build Tools, Intel MKL, ~7.67 GiB usable RAM.
- DGX CUDA source environment: `/workspace/SUTRADHAR_1B_A100_PHASE1`; original `scripts/` and `external_sources/` directory assumptions appear in raw code. Original training uses checkpoints/caches absent here.

## 2. Source organization

- `dgx_workspace/scripts/` and `dgx_workspace/external_sources/`: **85 SHA-verified, byte-preserved DGX scripts** for training, multilingual ablations, matched benchmarks and provenance/privacy.
- `experiments/dgx/`: selected older numerical diagnostic/CPU reference scripts from the first source archive.
- `experiments/windows/`: original Windows parity, tokenizer, group-4 LUT and stability scripts.
- `src/`: model/packed inference/kernel source snapshots. Some C++ requires MKL include/lib configuration.
- `experiments/conversation/`: archived conversation experiment source. The supplied quality report attributes its generation comparison to SUTRADHAR versus Qwen2.5; the checked-in script has legacy model defaults and is not a reproduction of those reported scores.

## 3. Asset requirements

Do not put model checkpoints/data inside Git. The original packed artifact is 947,830,441 bytes with SHA-256 `8cedeff3e84d52c0c6528740c69a621f352001aefc7e9df461490a002cd59b8a`. Original tokenizer mapping: vocabulary 32,000; BOS 0, EOS 1, PAD 2. Other checkpoint/data paths must be resolved from their corresponding source files with permission.

## 4. Numerical verification limits

- DGX compiled 64-row MKL 8/8 strict matches **DGX local** dense reference. Windows full-row MKL 8/8 strict matches **Windows local** dense reference.
- Do **not** use DGX golden logits as proof of Windows parity: cross-platform comparison failed 0/8, including greedy mismatch in two cases.
- The Windows group-4 LUT DLL passed isolated tests 3/3, but full-model strict numerical parity failed 0/2. Keep the successful MKL oracle separate from the experimental LUT.
- The supplied generation report identifies SUTRADHAR as the llama.cpp backend and Qwen2.5 as the comparator. The demo UI source and launchers have been removed. Keep these generation results separate from training and BPB measurements.

## 5. Inspect remaining DGX report files without copying sensitive data

If you need raw GPU numerical evidence to strengthen the README, upload `scripts/dgx/219_inventory_result_reports.py` to the DGX `external_sources/` folder, then run:

```bash
cd /workspace/SUTRADHAR_1B_A100_PHASE1
python external_sources/219_inventory_result_reports.py \
  --root /workspace/SUTRADHAR_1B_A100_PHASE1 \
  --out /workspace/SUTRADHAR_1B_A100_PHASE1/sutradhar_report_inventory_219.json
```

The resulting JSON holds relative filenames, sizes and SHA-256 hashes **only**, not report content. Inspect its listed filenames before sending for another curated report selection. Do not automatically commit or archive all of `runs/`.

## 6. Stage a new **private** Git branch (Windows)

1. Extract the release ZIP into `D:\SUTRADHAR_1B_CPU`, yielding `D:\SUTRADHAR_1B_CPU\SUTRADHAR_GITHUB_RELEASE_219\repo`.
2. Review the source, passwords/secrets/patent limitations and all Markdown evidence statements; verify target repo privacy.
3. Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File "D:\SUTRADHAR_1B_CPU\SUTRADHAR_GITHUB_RELEASE_219\repo\scripts\windows\219_stage_private_repo_branch.ps1"
```

4. It clones the existing repository if needed, creates a **new branch**, copies the curated files, refuses unexpected large/binary tracked assets, shows a staged diff summary and asks for `COMMIT` and `PUSH` confirmations. **It does not force-push or change the remote default branch.**
5. Open a pull request and inspect all source and docs before merging into main. If the remote is not private, do **not** publish this snapshot.

Note: The GitHub repository contents and privacy state could not be verified from this generation environment. The included script does not claim a remote upload occurred.
