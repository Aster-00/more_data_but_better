#!/usr/bin/env bash
# EESA steering pilots, second round (2026-12-04), after queue_steer_eesa_pilot.sh and the second-model review
# of the run list (docs/decisions.md D-041):
#   1. SVGP-EESA   with-label vector pilot: prompt names the class + vector, candidate layers of the first
#                  Method 1 screen, alpha 0.1 / 0.2 / 0.4. Sets the alpha of the SVG sets (the trained condition).
#   2. SNG00b-EESA second neuron test on new requests (234 per setting): base, LAPE x2, random x2, AP median,
#                  LAPE x2 on NEU requests only, LAPE x2 + suppress others, LAPE x2 on the first 500 neurons.
#   3. Method 1 second screen (no label), candidate layers only: Fanar and Aya at alpha 0.3, Qwen3 at 0.4,
#                  and 0.8 (the strength NEU needed in the calibration) for Fanar and Aya.
# 156 texts per vector cell. Restartable: every step skips texts that exist. GPU rest: 1 h after 20 h.
# Log: results/sentiment/steering/queue_steer_eesa_pilot2.log; console logs in results/sentiment/steering/logs/.
set -u
cd /f/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=F:/Thesis/models HF_HOME=F:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
LOG=results/sentiment/steering/queue_steer_eesa_pilot2.log
LOGS=results/sentiment/steering/logs
C=configs/sentiment/steering
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

REST=results/sentiment/steering/queue_steer_eesa_2.last_rest     # epoch seconds of the last rest (or of the chain's start)
[ -f "$REST" ] || date +%s > "$REST"
rest_if_due() {
  local last now
  last=$(cat "$REST"); now=$(date +%s)
  if [ $((now - last)) -ge 72000 ]; then
    say "GPU rest: 1 h (20 h since $(date -d @"$last" '+%F %T'))"; sleep 3600
    date +%s > "$REST"; say "GPU rest over"
  fi
}
gpu_free() {
  rest_if_due
  sleep 15
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}
step() {
  local run=$1 donefile=$2; shift 2
  [ -f "$donefile" ] && { say "$run: done, skipping"; return 0; }
  gpu_free
  say "$run: start"
  if "$@" >> "$LOGS/$run.console.log" 2>&1; then say "$run: done"; return 0; fi
  say "FAILED $run ($(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; return 1
}
# sweep <step name> <config> <alpha> <done file> <layers for generate> <layers for kl>: generate, KL, score.
sweep() {
  local run=$1 c=$2 a=$3 donefile=$4 gl=$5 kl=$6
  step "$run" "$donefile" bash -c "$PY -m src.sentiment.steering.layer_sweep --config $c --step generate --layers $gl --alpha $a && $PY -m src.sentiment.steering.layer_sweep --config $c --step kl --layers $kl --alpha $a && $PY -m src.sentiment.steering.layer_sweep --config $c --step score --layers $kl --alpha $a && touch $donefile"
}
# The unsteered baseline is the same for every alpha of a config: copy it from the alpha 0.1 folder.
copy_base() {
  local d=$1 a=$2
  [ -f "${d}_alpha$a/texts.jsonl" ] && return 0
  mkdir -p "${d}_alpha$a"; grep '"layer": 0,' "${d}_alpha0.1/texts.jsonl" > "${d}_alpha$a/texts.jsonl"
}

say "EESA steering pilots 2: queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"

# 1. With-label vector pilot.
for g in fanar qwen3 aya; do
  c=$C/svgp_eesa_$g.json; d=data/steering/svgp_eesa_$g
  layers=$($PY -c "import json;print(*json.load(open('$c',encoding='utf-8'))['layers'])")
  for a in 0.1 0.2 0.4; do
    [ "$a" != 0.1 ] && copy_base "$d" "$a"
    sweep "svgp_eesa_${g}_a$a" "$c" "$a" "${d}_alpha$a/pilot_done" "$layers" "$layers" || exit 1
  done
done

# 2. Second neuron test.
for g in fanar qwen3 aya; do
  c=$C/sng00b_eesa_$g.json; d=data/steering/sng00b_eesa_$g
  step "sng00b_eesa_$g" "$d/summary.json" bash -c "$PY -m src.sentiment.steering.neuron_sweep --config $c --step generate && $PY -m src.sentiment.steering.neuron_sweep --config $c --step score" || exit 1
done

# 3. Second no-label screen on candidate layers (KL also for the calibration layer already in the folder).
copy_base data/steering/svm1_eesa_fanar 0.3; copy_base data/steering/svm1_eesa_aya 0.3
sweep svm1_eesa_fanar_screen2_a0.3 $C/svm1_eesa_fanar.json 0.3 data/steering/svm1_eesa_fanar_alpha0.3/screen2_done "22 23 25 27" "22 23 25 27" || exit 1
sweep svm1_eesa_aya_screen2_a0.3   $C/svm1_eesa_aya.json   0.3 data/steering/svm1_eesa_aya_alpha0.3/screen2_done   "17 19 20"    "17 19 20"    || exit 1
sweep svm1_eesa_qwen3_screen2_a0.4 $C/svm1_eesa_qwen3.json 0.4 data/steering/svm1_eesa_qwen3_alpha0.4/screen2_done "23 26 28"    "18 23 26 28" || exit 1
sweep svm1_eesa_fanar_screen2_a0.8 $C/svm1_eesa_fanar.json 0.8 data/steering/svm1_eesa_fanar_alpha0.8/screen2_done "25 27"       "21 25 27"    || exit 1
sweep svm1_eesa_aya_screen2_a0.8   $C/svm1_eesa_aya.json   0.8 data/steering/svm1_eesa_aya_alpha0.8/screen2_done   "19 20"       "16 19 20"    || exit 1
say "DONE EESA steering pilots 2"
