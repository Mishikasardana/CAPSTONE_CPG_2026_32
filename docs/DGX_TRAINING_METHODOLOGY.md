# Methodology — original model, training and evaluation tracks

The archive records **multiple distinct experimental lineages**, not one continuous, interchangeable training run. Use the original scripts in `dgx_workspace/` and the recorded checks below; do not infer a run completed from a script's filename.

## 1. Original baseline and ternary 1B model

- `scripts/01`–`05`: input checks, a clean evaluation split, dataset packer, an early LLaMA-family model build/training baseline. These are distinct from the ternary model.
- `scripts/21`, `22`, `24`, `26`, `27`, `28`: native smoke and 1B token-cache/train lifecycle, including checkpointing/resume logic in the source. These scripts require original model/data/checkpoints; none are committed.
- `scripts/33`, `34`, `36`, `37`: ternary BitNet model architecture, training/export variants. The model definition snapshot also appears in `src/sutradhar/`.
- `scripts/42`–`44`: teacher–student CE/KD pilots and a control arm. A completed script or a smoke pilot must not be described as a demonstrated large-scale distillation gain.

## 2. Multilingual, tokenizer and packing ablations

- `scripts/54`–`95`: multilingual cache construction, candidate tokenizer, LABS/PQH and model pilots. The **original 32,000-token tokenizer** remains the frozen deployment reference; candidate tokenizers are not automatically adopted.
- `scripts/100`–`111`: Hinglish/corpus-v3 candidate preparation and continued V3 training from prior checkpointed runs.
- `scripts/117`–`123`: matched V3/V4 100-step pilot, CE comparison, EOS probes, V3 continuation. Script 119 declares `SEED=2026`, `BASE_STEP=72320`, `STEPS=100`, `SEQ=256`, `ACCUM=4`, and `LR=1e-6` for its paired arms; confirm related config from source before reuse.
- `scripts/124`–`126`: V5 length ablation preparation, length-matched token cache and 100-step pilot. Previously reported packed shape: 8,192 blocks × 1,024 positions = 8,388,608 total positions. **This was marked a candidate not cleared for QA/rights** in contemporaneous outputs.
- `scripts/127`–`133`: V6 governance/privacy variants, matched pilots and provisional continuation. Read each source's source-status constant, input hashes and authorizations. Several files explicitly mark data *not training approved*; preserve that boundary even for internal artifact review.

## 3. GPU evaluations and competing baselines

- `external_sources/147`–`203`: checkpoint/inference export, extended validation, V4/V6 paired comparisons, strict passage matching, variable-length evaluation, BF16 controls, BPB, bootstrap and internal/Qwen comparison methodology.
- `external_sources/237`, `253`, `sutradhar_255`–`272`: GPU runtime soak, multilingual generation, matched baselines, forced choice, synthetic train/distill/precision ablations, checkpoint selection and packed-weight exception impact.
- The import includes **26 benchmark/evaluation scripts but not their raw report JSON, model outputs, scores or sample-level data**. Repository tables therefore include only numbers independently available from prior supplied user console logs.
- The DGX evaluation against a separately downloaded **Qwen2.5 base** is a BPB evaluation, distinct from the Windows SUTRADHAR-versus-Qwen2.5 GGUF generation assessment. Do not merge their metrics or evaluation labels.

## 4. Rights and contamination checks

- `external_sources/164`–`221` include exact overlap, train/eval leakage probes, cache and tokenizer provenance checks, independent-evaluation intake and related audits.
- These are **code paths for checks**, not clearance certificates. User has reported rights documentation complete, but redistribution authorization of code/weights/datasets must be reviewed independently before publication.
- No private generated examples, prompts, evaluation windows, training corpora, model weights or raw result logs are in this source snapshot.

## 5. CPU deployment and numerical acceptance

- Original model + packed ternary storage, direct-packed C++, tiled-MKL and full-row MKL numerical-oracle paths are documented in `docs/RESULTS_AT_A_GLANCE.md`.
- Step 212's group-4 LUT passed isolated arithmetic tests but Step 213 full-model logits failed, so this source is explicitly **experimental** and not an official T-MAC system.
- Windows laptop deployment and the former browser demonstration are separate from DGX training. The supplied conversation report identifies SUTRADHAR as the generation backend and Qwen2.5 as its comparator.

## Reproducibility requirements and missing raw evidence

A full paper-quality reproduction would need original licensed model/data/tokenizer assets, manifest hashes, exact hardware/compiler/MKL/PyTorch versions, checkpoint lineage, seeds for each arm, every evaluation input-set checksum, run logs, metrics and quality judgments. These are not all present. See `docs/RESULT_REPORTS_PENDING.md` and `docs/DGX_SCRIPT_CATALOG.md`.
