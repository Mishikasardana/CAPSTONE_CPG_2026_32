#!/usr/bin/env bash
# Download candidate SFT datasets (raw parquet) for SUTRADHAR SFT. Logs to download.log.
set -u
OUT=/workspace/SUTRADHAR_1B_A100_PHASE1/data/sft_raw
mkdir -p "$OUT"; cd "$OUT"
get() { # repo file
  mkdir -p "$(dirname "$1/$2")"
  if [ -s "$1/$2" ]; then echo "have $1/$2"; return; fi
  curl -4 -sfL --retry 3 --retry-delay 5 -o "$1/$2.part" "https://huggingface.co/datasets/$1/resolve/main/$2" && mv "$1/$2.part" "$1/$2" && echo "ok $1/$2 $(du -h "$1/$2" | cut -f1)" || echo "FAIL $1/$2"
}
get CohereLabs/aya_dataset data/train-00000-of-00001.parquet
get CohereLabs/aya_dataset data/test-00000-of-00001.parquet
for i in 0 1 2 3; do get HuggingFaceTB/smol-smoltalk data/train-0000$i-of-00004.parquet; done
get aaditya/databricks-dolly-15k-Hinglish-Codemix data/train-00000-of-00001.parquet
get japneets/Alpaca_instruction_fine_tune_Punjabi data/train-00000-of-00001-36e42f3416810abb.parquet
for f in $(curl -4 -sL https://huggingface.co/api/datasets/ai4bharat/indic-align | python3 -c 'import json,sys;print("\n".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"] if s["rfilename"].endswith(".parquet") and "indowordnet" not in s["rfilename"] and "wiki_chat" not in s["rfilename"]))'); do get ai4bharat/indic-align "$f"; done
echo DOWNLOAD_DONE
du -sh "$OUT"
