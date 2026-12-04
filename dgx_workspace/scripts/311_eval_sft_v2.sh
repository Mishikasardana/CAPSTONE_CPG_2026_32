#!/usr/bin/env bash
# After round-2 SFT completes: benchmarks and translation in parallel, then chrF++/BLEU scoring.
cd /workspace/SUTRADHAR_1B_A100_PHASE1/scripts
S=../.venv_sutradhar/bin/python; E=../.venv_eval/bin/python; M=sutradhar:runs/sutradhar_310_sft_v2/latest.pt
until grep -q '"state": "complete"' ../runs/sutradhar_310_sft_v2/status.json 2>/dev/null; do sleep 60; done
echo "start $(date -u)"
$S -W ignore 305_eval.py --model $M --name sutradhar_sft_v2 --tasks bpb,belebele,indiccopa,indicxnli,indicsentiment,arc_easy > ../runs/eval_311_bench.log 2>&1 &
$S -W ignore 305_eval.py --model $M --name sutradhar_sft_v2_tr --tasks translation > ../runs/eval_311_tr.log 2>&1 &
wait
$E 305_eval.py --score-generations 2>&1 | grep sft_v2
echo ALL_311_DONE $(date -u)
