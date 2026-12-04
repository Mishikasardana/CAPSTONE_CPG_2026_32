#!/usr/bin/env bash
# Re-download comparison models over IPv4: only config, tokenizer and weight files.
set -u
OUT=/workspace/SUTRADHAR_1B_A100_PHASE1/hf_models; mkdir -p "$OUT"
dl() { # name repo rev
  local name=$1 repo=$2 rev=$3 d="$OUT/$1" files=""; mkdir -p "$d"
  for t in 1 2 3 4 5; do
    files=$(curl -4 -sL -m 60 "https://huggingface.co/api/models/$repo/revision/$rev" | python3 -c 'import json,sys
s=[x["rfilename"] for x in json.load(sys.stdin)["siblings"]]
keep=[f for f in s if "/" not in f and (f.endswith((".json",".txt",".model",".safetensors")) or f.startswith("tokenizer") or f=="pytorch_model.bin")]
if any(f.endswith(".safetensors") for f in keep): keep=[f for f in keep if not f.endswith(".bin")]
print("\n".join(keep))' 2>/dev/null) && [ -n "$files" ] && break
    echo "retry list $name $t"; sleep 30
  done
  [ -z "$files" ] && { echo "FAILLIST $name"; return; }
  for f in $files; do
    [ -s "$d/$f" ] && continue
    curl -4 -sfL --retry 5 --retry-delay 10 -o "$d/$f.part" "https://huggingface.co/$repo/resolve/$rev/$f" && mv "$d/$f.part" "$d/$f" || echo "FAIL $name $f"
  done
  echo "ok $name $(du -sh "$d" | cut -f1)"
}
for name in Qwen2.5-0.5B:Qwen/Qwen2.5-0.5B:main Qwen2.5-0.5B-Instruct:Qwen/Qwen2.5-0.5B-Instruct:main SmolLM2-360M:HuggingFaceTB/SmolLM2-360M:main SmolLM2-360M-Instruct:HuggingFaceTB/SmolLM2-360M-Instruct:main TriLM-1.1B:SpectraSuite/TriLM_1.1B_Unpacked:main pythia-1b-final:EleutherAI/pythia-1b:main sarvam-1:sarvamai/sarvam-1:main; do
  IFS=: read n r v <<<"$name"; dl "$n" "$r" "$v"
done
echo MODELS_DONE
