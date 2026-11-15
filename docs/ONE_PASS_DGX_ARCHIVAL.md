# Optional one-pass DGX source and report archival

**No additional DGX transfer is required for the current Step 221 source/results GitHub draft.** The Step 217, 218 and 220 archives already supplied the selected 105 DGX source files and 97 redacted report reviews.

If a future audit needs a broader local backup, `scripts/dgx/221_collect_once_repository_sources_and_metrics.py` can collect small source/configuration/document/report **candidates** in one run, outside the project tree:

```bash
cd /workspace/SUTRADHAR_1B_A100_PHASE1
python external_sources/221_collect_once_repository_sources_and_metrics.py \
  --root /workspace/SUTRADHAR_1B_A100_PHASE1 \
  --out /workspace/sutradhar_one_pass_review_221.zip
```

This broader archive is **for private human review**, not a Git release, and may include unpublished text, prompts, licensing-sensitive files or proprietary logic despite filename/size filters. It intentionally **excludes** checkpoints, model tensors, corpora, tokenizer folders, secrets and large assets. Audit its manifest and content before uploading anywhere. Scientific fidelity requires retaining original file hashes.
