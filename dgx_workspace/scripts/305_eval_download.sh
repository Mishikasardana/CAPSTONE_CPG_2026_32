#!/usr/bin/env bash
# Download benchmark files (parquet) for the 305 evaluation. Logs to eval_raw/download.log
set -u
OUT=/workspace/SUTRADHAR_1B_A100_PHASE1/data/eval_raw; mkdir -p "$OUT"; cd "$OUT"
list() { curl -4 -sL "https://huggingface.co/api/datasets/$1" | python3 -c 'import json,sys;print("\n".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"]))'; }
get() { mkdir -p "$(dirname "$1/$2")"; [ -s "$1/$2" ] && return; curl -4 -sfL --retry 3 -o "$1/$2.part" "https://huggingface.co/datasets/$1/resolve/main/$2" && mv "$1/$2.part" "$1/$2" && echo "ok $1/$2" || echo "FAIL $1/$2"; }
for f in $(list facebook/belebele | grep -E '(hin_Deva|pan_Guru|eng_Latn|hin_Latn)'); do get facebook/belebele "$f"; done
for f in $(list Divyanshu/indicxnli | grep -E '(^|/)(hi|pa)[/._-]' ); do get Divyanshu/indicxnli "$f"; done
for f in $(list ai4bharat/IndicCOPA | grep -E -i '(hi|pa)' | grep -v -i readme); do get ai4bharat/IndicCOPA "$f"; done
for f in $(list ai4bharat/IndicSentiment | grep -E -i '(hi|pa)' | grep -v -i readme); do get ai4bharat/IndicSentiment "$f"; done
for f in $(list allenai/ai2_arc | grep -E 'ARC-Easy/test'); do get allenai/ai2_arc "$f"; done
echo FILES; find "$OUT" -type f | sed "s|$OUT/||" | sort
echo EVAL_DOWNLOAD_DONE
