#!/usr/bin/env bash
# Download comparison models over IPv4 into hf_models/<name>
set -u
OUT=/workspace/SUTRADHAR_1B_A100_PHASE1/hf_models; mkdir -p "$OUT"
dl() { # name repo rev
  local name=$1 repo=$2 rev=$3 d="$OUT/$1"; mkdir -p "$d"
  for f in $(curl -4 -sL "https://huggingface.co/api/models/$repo/revision/$rev" | python3 -c 'import json,sys;print("\n".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"]))' | grep -v -E '^(onnx/|runs/|\.gitattributes|README|LICENSE)|\.(onnx|gguf|msgpack|h5|ot)$'); do
    [ -s "$d/$f" ] && continue; mkdir -p "$(dirname "$d/$f")"
    curl -4 -sfL --retry 3 -o "$d/$f.part" "https://huggingface.co/$repo/resolve/$rev/$f" && mv "$d/$f.part" "$d/$f" || echo "FAIL $name $f"
  done
  echo "ok $name $(du -sh "$d" | cut -f1)"
}
dl pythia-1b-step3000 EleutherAI/pythia-1b step3000
dl Qwen2.5-0.5B Qwen/Qwen2.5-0.5B main
dl Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct main
dl SmolLM2-360M HuggingFaceTB/SmolLM2-360M main
dl SmolLM2-360M-Instruct HuggingFaceTB/SmolLM2-360M-Instruct main
dl TriLM-1.1B SpectraSuite/TriLM_1.1B_Unpacked main
dl pythia-1b-final EleutherAI/pythia-1b main
dl sarvam-1 sarvamai/sarvam-1 main
echo MODELS_DONE
