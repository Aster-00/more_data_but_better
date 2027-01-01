#!/usr/bin/env bash
# Steering pilots on MADAR with 2,000 real texts (D-049). Order per generator (Aya, Fanar, Qwen3):
#   1. dvm1  Method 1, no region in the prompt: alpha calibration on a middle layer (0.1 / 0.2 / 0.4 / 0.8),
#            then every layer below 0.8 of depth at the smallest passing alpha (200 texts per layer).
#   2. dvgp  with-label pilot: the prompt names the region + vector, best 3 layers x alpha 0.1 / 0.2 / 0.4
#            (500 texts per cell).
#   3. dng00 neuron pilot: base, LAPE x2 / x4, random x2, AP median, LAPE x2 + other regions suppressed (500 each).
# Then the choices by the rules of src/sentiment/steering/pick_dialect.py. No set is generated or trained on here.
# Restartable: finished steps and existing texts are skipped. GPU rest: 1 h after 20 h.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
LOG=results/dialect/queue_steer_madar2k_pilot.log
LOGS=results/dialect/logs
C=configs/dialect/steering
S=data/steering
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
REST=results/dialect/queue_steer_madar2k.last_rest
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
  local i free
  rest_if_due
  sleep 10
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}
step() {   # step name, done file, command...
  local run=$1 donefile=$2 attempt; shift 2
  [ -f "$donefile" ] && return 0
  for attempt in 1 2; do
    gpu_free; say "$run: start"
    if "$@" >> "$LOGS/$run.console.log" 2>&1; then say "$run: done"; return 0; fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 60
  done
  say "STOP: FAILED $run"; exit 1
}
sweep() {  # step name, config, alpha, done file, layers
  local L="$PY -m src.sentiment.steering.layer_sweep --config $2 --alpha $3 --layers $5"
  step "$1" "$4" bash -c "$L --step generate && $L --step kl && $L --step score && touch $4"
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
declare -A MID=([fanar]=21 [qwen3]=18 [aya]=16) TOP=([fanar]=33 [qwen3]=28 [aya]=25)
for g in aya fanar qwen3; do
  # 1. Method 1: calibration, then the layer screen
  c=$C/dvm1_madar2k_$g.json; d=$S/dvm1_madar2k_$g
  for a in 0.1 0.2 0.4 0.8; do
    # The unsteered baseline is the same for every alpha.
    if [ "$a" != 0.1 ] && [ ! -f "${d}_alpha$a/texts.jsonl" ]; then
      mkdir -p "${d}_alpha$a"; grep '"layer": 0,' "${d}_alpha0.1/texts.jsonl" > "${d}_alpha$a/texts.jsonl"
    fi
    sweep "dvm1_madar2k_${g}_calib_a$a" "$c" "$a" "${d}_alpha$a/calib_done" "${MID[$g]}"
  done
  a=$($PY -m src.sentiment.steering.pick_alpha --config "$c" | tr -d '\r')
  [ -n "$a" ] || { a=0.4; say "NOTE $g: no calibration alpha passed, screen at 0.4"; }
  say "$g: screen alpha $a"
  sweep "dvm1_madar2k_${g}_screen" "$c" "$a" "$S/dvm1_madar2k_${g}_screen_done" "$(seq -s ' ' 1 "${TOP[$g]}")"
  layers=$($PY -m src.sentiment.steering.pick_dialect --stage layers --generator "$g" --alpha "$a" | tr -d '\r')
  [ -n "$layers" ] || { say "STOP: no layer chosen for $g"; exit 1; }
  say "$g: pilot layers $layers"
  # 2. With-label vector pilot
  c=$C/dvgp_madar2k_$g.json; d=$S/dvgp_madar2k_$g
  for a in 0.1 0.2 0.4; do
    if [ "$a" != 0.1 ] && [ ! -f "${d}_alpha$a/texts.jsonl" ]; then
      mkdir -p "${d}_alpha$a"; grep '"layer": 0,' "${d}_alpha0.1/texts.jsonl" > "${d}_alpha$a/texts.jsonl"
    fi
    sweep "dvgp_madar2k_${g}_a$a" "$c" "$a" "${d}_alpha$a/pilot_done" "$layers"
  done
  say "$g: vector choice $($PY -m src.sentiment.steering.pick_dialect --stage vector --generator "$g" | cut -c1-200)"
  # 3. Neuron pilot
  c=$C/dng00_madar2k_$g.json
  step "dng00_madar2k_$g" "$S/dng00_madar2k_$g/summary.json" bash -c \
    "$PY -m src.sentiment.steering.neuron_sweep --config $c --step generate && $PY -m src.sentiment.steering.neuron_sweep --config $c --step score"
done
say "neuron choice $($PY -m src.sentiment.steering.pick_dialect --stage neuron | cut -c1-300)"
say "DONE MADAR 2k steering pilots"
