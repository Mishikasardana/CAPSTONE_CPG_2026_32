# Training reproducibility — resolved source gaps versus remaining data gaps

## Resolved as of Step 219

The uploaded DGX Step 218 source ZIP contains **85/85 selected Python files** with zero missing, all SHA-256-checked. This includes the original 1B training/cache scripts (`scripts/26`, `27`, `36`), V3–V6 multilingual train/pack series, GPU evaluations and 11 provenance/privacy scripts. They are preserved under [`dgx_workspace/`](../dgx_workspace/) without altering their original content. See the [`catalog`](DGX_SCRIPT_CATALOG.md) and [source manifest](manifests/dgx_training_source_manifest_218.json).

## Still missing

Original checkpoint assets and licensed data, full seed/config lineage for all runs, aggregate numerical result reports from the DGX trials, checkpoint/environment fingerprints in some older phases, independent blind human ratings, rights publication approvals and demonstrated full-model direct-packed/LUT equivalence. Saved scripts alone cannot fill these gaps.

The snapshot is a traceable **historical code archive**, not an end-to-end reproducibility kit. Do not launch legacy training blindly: its scripts carry original absolute paths and may require an A100/CUDA environment, training data and private checkpoints. See [`RESULT_REPORTS_PENDING.md`](RESULT_REPORTS_PENDING.md).
