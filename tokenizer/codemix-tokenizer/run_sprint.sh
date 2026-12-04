#!/usr/bin/env bash
# =============================================================================
# run_sprint.sh -- pipelined WSDM sprint driver
#
# ORDER OF WORK, and why:
#
#   PHASE 1 (foreground, blocking)  full-corpus tokenizer in `raw` mode.
#       This is the measured winner and the candidate that everything else
#       depends on, so nothing else starts until it is on disk. Measured on a
#       200k slice, tokens/word: raw 1.5235, decoded_spaced 3.6282,
#       token_strings 12.3896 (the last emits MORE tokens than characters).
#
#   >>> a ten-line DONE banner prints here so you can see it from across the room
#
#   PHASE 2 (background, nohup)     full-corpus tokenizer in `decoded_spaced`.
#       Kept only as the two-stage comparison for the paper. It is NOT a
#       candidate: 1.22x compression against Llama versus raw's 2.90x.
#
#   PHASE 3 (foreground, parallel with Phase 2)   ablation grid on the winner.
#
# Every phase writes its own directory and its own log. Nothing shares a log.
#
# MEMORY WARNING, read before using --parallel:
#   The container is capped at 120 GiB (cgroup, NOT the 2 TB that `free`
#   reports). Stage-2 BPE holds one entry per unique window and has already
#   been OOM-killed twice on this node. Phase 2 and Phase 3 both train
#   tokenizers, so running them together can exceed the cap and lose BOTH.
#   The default here is --serial for that reason. Use --parallel only if you
#   accept that risk, and watch RSS while it runs.
#
# Usage:
#   ./run_sprint.sh                 # serial, safe (default)
#   ./run_sprint.sh --parallel      # Phase 2 in background during Phase 3
#   ./run_sprint.sh --skip-phase1   # Phase 1 already done, resume from Phase 2
# =============================================================================
set -uo pipefail

WORK="${WORK:-$(pwd)}"
DATA="${DATA:-$WORK/data}"
TRAIN="$DATA/balanced_ablation_train.jsonl"
HELDOUT="$DATA/balanced_ablation_heldout.jsonl"
LOGS="$WORK/logs"

MODE="serial"
SKIP_PHASE1=0
for arg in "$@"; do
  case "$arg" in
    --parallel)    MODE="parallel" ;;
    --serial)      MODE="serial" ;;
    --skip-phase1) SKIP_PHASE1=1 ;;
    *) echo "unknown argument: $arg"; exit 2 ;;
  esac
done

mkdir -p "$LOGS"
# NOTE: hf_tokenizer.py has no --stats-dir; it writes <tag>_manifest.json into its
# own --output-dir. report_stats.py finds every manifest by walking --search-dir,
# so no central stats directory needs to exist.

banner_done() {
  local msg="$1"
  cat <<'EOF'

################################################################################
##                                                                            ##
##    ########     ####     ##    ##   ########                               ##
##    ##     ##   ##  ##    ###   ##   ##                                     ##
##    ##     ##  ##    ##   ####  ##   ##                                     ##
##    ##     ##  ##    ##   ## ## ##   ######                                 ##
##    ##     ##  ##    ##   ##  ####   ##                                     ##
##    ##     ##   ##  ##    ##   ###   ##                                     ##
##    ########     ####     ##    ##   ########                               ##
##                                                                            ##
################################################################################
EOF
  echo "##  $msg"
  echo "################################################################################"
  echo
}

banner_fail() {
  cat <<'EOF'

################################################################################
##    ########    ####    ####  ##       ########  ########                   ##
##    ##        ##    ##   ##   ##       ##        ##     ##                  ##
##    ######    ########   ##   ##       ######    ##     ##                  ##
##    ##        ##    ##   ##   ##       ##        ##     ##                  ##
##    ##        ##    ##  ####  #######  ########  ########                   ##
################################################################################
EOF
  echo "##  $1"
  echo "################################################################################"
  echo
  exit 1
}

show_limits() {
  local lim="unknown"
  [ -r /sys/fs/cgroup/memory.max ] && lim=$(cat /sys/fs/cgroup/memory.max)
  [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ] && lim=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
  echo "--------------------------------------------------------------------------"
  echo "  cgroup memory limit : $lim bytes"
  if [ "$lim" != "unknown" ] && [ "$lim" != "max" ]; then
    echo "                        ~$((lim / 1073741824)) GiB   (ignore \`free\`, it shows the host)"
    echo "  RSS kill threshold  : $((lim / 1024)) KB"
  fi
  echo "  disk free on \$WORK   : $(df -h "$WORK" | awk 'NR==2{print $4}')"
  echo "--------------------------------------------------------------------------"
}

for f in "$TRAIN" "$HELDOUT"; do
  [ -s "$f" ] || banner_fail "missing required input: $f   (run build_balanced_subset.py first)"
done

echo "=========================================================================="
echo " WSDM sprint driver     started $(date '+%Y-%m-%d %H:%M:%S')"
echo "   work    = $WORK"
echo "   train   = $TRAIN"
echo "   heldout = $HELDOUT"
echo "   mode    = $MODE"
echo "=========================================================================="
show_limits

# -----------------------------------------------------------------------------
# PHASE 1 -- the winner, full corpus, blocking
# -----------------------------------------------------------------------------
P1_DIR="$WORK/tok_raw_full"
P1_LOG="$LOGS/phase1_raw_full.log"

if [ "$SKIP_PHASE1" -eq 1 ]; then
  echo ">>> PHASE 1 skipped by request; expecting $P1_DIR/ref_stage2.json to exist"
  [ -s "$P1_DIR/ref_stage2.json" ] || banner_fail "--skip-phase1 given but $P1_DIR/ref_stage2.json is absent"
else
  echo ">>> PHASE 1  raw mode, FULL corpus  ->  $P1_DIR"
  echo "    log: $P1_LOG"
  START=$(date +%s)
  python hf_tokenizer.py \
      --input "$TRAIN" \
      --output-dir "$P1_DIR" \
      --tag ref \
      --stage2-input-mode raw \
      --stage2-chunk-tokens 8 \
      --stage2-max-token-length 48 \
      --stage2-sample-frac 0.35 \
      --count-training-tokens \
      --heldout-input "$HELDOUT" \
      >>"$P1_LOG" 2>&1
  RC=$?
  ELAPSED=$(( $(date +%s) - START ))
  [ $RC -eq 0 ] || banner_fail "PHASE 1 exited $RC after ${ELAPSED}s. Tail of $P1_LOG:
$(tail -n 25 "$P1_LOG")"
  [ -s "$P1_DIR/ref_stage2.json" ] || banner_fail "PHASE 1 returned 0 but produced no ref_stage2.json"

  banner_done "PHASE 1 COMPLETE in ${ELAPSED}s  ->  $P1_DIR/ref_stage2.json"
  echo "Headline numbers from the run:"
  grep -E "tokens/word=|internal space|crossing word|round-trip|TOTAL TOKENS" "$P1_LOG" | tail -6 | sed 's/^/    /'
  echo
fi

# -----------------------------------------------------------------------------
# PHASE 2 -- the two-stage comparison, full corpus
# -----------------------------------------------------------------------------
P2_DIR="$WORK/tok_decoded_spaced_full"
P2_LOG="$LOGS/phase2_decoded_spaced_full.log"
P2_PID=""

start_phase2() {
  echo ">>> PHASE 2  decoded_spaced mode, FULL corpus  ->  $P2_DIR"
  echo "    log: $P2_LOG"
  nohup python hf_tokenizer.py \
      --input "$TRAIN" \
      --output-dir "$P2_DIR" \
      --tag twostage \
      --stage2-input-mode decoded_spaced \
      --stage2-chunk-tokens 8 \
      --stage2-max-token-length 48 \
      --stage2-sample-frac 0.20 \
      --count-training-tokens \
      --heldout-input "$HELDOUT" \
      >>"$P2_LOG" 2>&1 &
  P2_PID=$!
  echo "$P2_PID" > "$WORK/phase2.pid"
  echo "    running in background as PID $P2_PID  (sample_frac lowered to 0.20 for headroom)"
  echo "    watch:  tail -f $P2_LOG"
  echo "    stop :  kill \$(cat $WORK/phase2.pid)"
  echo
}

# -----------------------------------------------------------------------------
# PHASE 3 -- ablation grid on the winner
# -----------------------------------------------------------------------------
P3_DIR="$WORK/ablation_runs"
P3_CSV="$WORK/ablation_results.csv"
P3_LOG="$LOGS/phase3_ablation.log"

run_phase3() {
  echo ">>> PHASE 3  ablation grid (REF = raw, the Phase 1 configuration)"
  echo "    log: $P3_LOG    csv: $P3_CSV"
  START=$(date +%s)
  python ablation_runner.py \
      --train-corpus "$TRAIN" \
      --heldout-corpus "$HELDOUT" \
      --output-dir "$P3_DIR" \
      --output-csv "$P3_CSV" \
      --log-file "$P3_LOG" \
      >>"$P3_LOG" 2>&1
  RC=$?
  ELAPSED=$(( $(date +%s) - START ))
  if [ $RC -eq 0 ]; then
    banner_done "PHASE 3 ABLATION GRID COMPLETE in ${ELAPSED}s  ->  $P3_CSV"
  else
    echo "!!! PHASE 3 exited $RC after ${ELAPSED}s. Tail of $P3_LOG:"
    tail -n 25 "$P3_LOG" | sed 's/^/    /'
  fi
}

if [ "$MODE" = "parallel" ]; then
  echo "### running PHASE 2 and PHASE 3 CONCURRENTLY."
  echo "### Both train tokenizers. Against a 120 GiB cap this can lose both."
  echo "### Watch RSS:  watch -n 30 'ps -o rss=,etime=,cmd= -C python --sort=-rss | head -4'"
  echo
  start_phase2
  run_phase3
  echo ">>> PHASE 3 finished. PHASE 2 status:"
  if kill -0 "$P2_PID" 2>/dev/null; then
    echo "    still running as PID $P2_PID   (tail -f $P2_LOG)"
  else
    wait "$P2_PID"; RC2=$?
    [ $RC2 -eq 0 ] && banner_done "PHASE 2 ALSO COMPLETE  ->  $P2_DIR" \
                   || echo "    PHASE 2 exited $RC2 -- see $P2_LOG"
  fi
else
  run_phase3
  echo ">>> starting PHASE 2 now that the grid is done (serial mode)"
  start_phase2
  echo ">>> PHASE 2 left running in the background. This script is finished."
fi

echo "=========================================================================="
echo " artifacts"
echo "   winner tokenizer : $P1_DIR/ref_stage2.json"
echo "   two-stage compare: $P2_DIR/twostage_stage2.json  (when Phase 2 finishes)"
echo "   ablation csv     : $P3_CSV"
echo "   logs             : $LOGS/"
echo "   manifests        : <each output dir>/<tag>_manifest.json"
echo " next: python report_stats.py --search-dir $WORK \\"
echo "         --output-md $WORK/SPRINT_REPORT.md --output-csv $WORK/SPRINT_REPORT.csv"
echo "=========================================================================="
