#!/usr/bin/env bash
# After the first runner ends and models are re-downloaded, rerun 307 (it skips finished results).
cd /workspace/SUTRADHAR_1B_A100_PHASE1/scripts
until grep -q ALL_EVALS_DONE ../runs/eval_307b.log; do sleep 60; done
until grep -q MODELS_DONE ../hf_models/download_b.log; do sleep 60; done
# Pythia checkpoints share one tokenizer; the step3000 revision ships without it.
for f in tokenizer.json tokenizer_config.json special_tokens_map.json; do
  [ -s ../hf_models/pythia-1b-step3000/$f ] || cp ../hf_models/pythia-1b-final/$f ../hf_models/pythia-1b-step3000/ 2>/dev/null
done
cp ../hf_models/download_b.log ../hf_models/download.log
bash ./307_run_evals.sh
