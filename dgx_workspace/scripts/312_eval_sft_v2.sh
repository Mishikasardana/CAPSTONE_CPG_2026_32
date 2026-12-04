#!/usr/bin/env bash
# Benchmarks for SFT round 2: best-validation weights (step 50) and final weights (step 291), in parallel.
cd /workspace/SUTRADHAR_1B_A100_PHASE1/scripts
S=../.venv_sutradhar/bin/python; E=../.venv_eval/bin/python
B=bpb,belebele,indiccopa,indicxnli,indicsentiment,arc_easy
echo "start $(date -u)"
$S -W ignore 305_eval.py --model sutradhar:runs/sutradhar_310_sft_v2/best_val_weights.pt --name sutradhar_sft_v2_s50 --tasks $B > ../runs/eval_312_s50_bench.log 2>&1 &
$S -W ignore 305_eval.py --model sutradhar:runs/sutradhar_310_sft_v2/best_val_weights.pt --name sutradhar_sft_v2_s50_tr --tasks translation > ../runs/eval_312_s50_tr.log 2>&1 &
$S -W ignore 305_eval.py --model sutradhar:runs/sutradhar_310_sft_v2/latest.pt --name sutradhar_sft_v2_final --tasks $B > ../runs/eval_312_final_bench.log 2>&1 &
$S -W ignore 305_eval.py --model sutradhar:runs/sutradhar_310_sft_v2/latest.pt --name sutradhar_sft_v2_final_tr --tasks translation > ../runs/eval_312_final_tr.log 2>&1 &
wait
$E 305_eval.py --score-generations 2>&1 | grep sft_v2
echo ALL_312_DONE $(date -u)
