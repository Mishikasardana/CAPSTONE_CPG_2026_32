#!/usr/bin/env bash
# Run every benchmark: SUTRADHAR V6 and CPT now, public models once downloaded, SFT once training completes.
cd /workspace/SUTRADHAR_1B_A100_PHASE1/scripts
E=../.venv_eval/bin/python; S=../.venv_sutradhar/bin/python; R=../runs/sutradhar_305_eval
run() { local name=$1; shift
  if [ -s "$R/$name.json" ] && grep -q '"total_seconds"' "$R/$name.json"; then echo "skip $name"; return; fi
  echo "=== $name $(date -u +%H:%M)"; "$@" --name "$name" 2>&1 | grep -v -i -E 'warn|^\s*$' | tail -n 12; }
run sutradhar_v6  $S -W ignore 305_eval.py --model sutradhar:runs/sutradhar_133_v6_provisional_5000step_v1/checkpoint_step_77420.pt
run sutradhar_cpt $S -W ignore 305_eval.py --model sutradhar:runs/sutradhar_300_cpt_v1/checkpoint_step_101420.pt
until grep -q MODELS_DONE ../hf_models/download.log && grep -q EVAL_VENV_OK ../data/eval_raw/venv_install.log; do sleep 60; done
for m in pythia-1b-step3000 SmolLM2-360M SmolLM2-360M-Instruct Qwen2.5-0.5B Qwen2.5-0.5B-Instruct TriLM-1.1B pythia-1b-final sarvam-1; do
  run "$m" $E -W ignore 305_eval.py --model "hf:../hf_models/$m"
done
until grep -q '"state": "complete"' ../runs/sutradhar_304_sft_v1/status.json 2>/dev/null; do sleep 120; done
run sutradhar_sft $S -W ignore 305_eval.py --model sutradhar:runs/sutradhar_304_sft_v1/latest.pt
$E 305_eval.py --score-generations 2>&1 | tail -n 20
echo ALL_EVALS_DONE $(date -u)
