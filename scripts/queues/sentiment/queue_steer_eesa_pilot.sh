#!/usr/bin/env bash
# EESA steering pilots (docs/sentiment/neuron-chron.md run on EESA, 2026-12-03), after queue_sv01_eesa.sh:
#   1. SNG00-EESA  small neuron-steering test per generator (LAPE x2/4/6/8, AP median, random control)
#   2. Method 1 alpha calibration per generator (middle layer, alpha 0.1 / 0.2 / 0.4 / 0.8)
#   3. Method 1 layer screen per generator: every layer below 0.8 of depth at the alpha the rule picks,
#      then the KL check on neutral prompts and the scoring. Skipped for a generator with no passing alpha.
# 156 texts per setting. Restartable: every step skips texts that exist. GPU rest: 1 h after 20 h.
# Log: results/sentiment/steering/queue_steer_eesa_pilot.log; console logs in results/sentiment/steering/logs/.
set -u
cd /f/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=F:/Thesis/models HF_HOME=F:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
LOG=results/sentiment/steering/queue_steer_eesa_pilot.log
LOGS=results/sentiment/steering/logs
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

REST=results/sentiment/steering/queue_steer_eesa_pilot.last_rest     # epoch seconds of the last rest (or of the queue's start)
[ -f "$REST" ] || date +%s > "$REST"
rest_if_due() {
  local last now
  last=$(cat "$REST"); now=$(date +%s)
  if [ $((now - last)) -ge 72000 ]; then
    say "GPU rest: 1 h (20 h since $(date -d @"$last" '+%F %T'))"; sleep 3600
    date +%s > "$REST"; say "GPU rest over"
  fi
}
# Wait (up to 60 min) while another process holds the GPU.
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
# step <run name> <done file> <command...>: one logged step, skipped when its done file exists.
step() {
  local run=$1 donefile=$2; shift 2
  [ -f "$donefile" ] && { say "$run: done, skipping"; return 0; }
  gpu_free
  say "$run: start"
  if "$@" >> "$LOGS/$run.console.log" 2>&1; then say "$run: done"; return 0; fi
  say "FAILED $run ($(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; return 1
}

say "EESA steering pilots: queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
GENS="fanar qwen3 aya"

# 1. Neuron test.
for g in $GENS; do
  c=configs/sentiment/steering/sng00_eesa_$g.json; d=data/steering/sng00_eesa_$g
  step "sng00_eesa_$g" "$d/summary.json" bash -c "$PY -m src.sentiment.steering.neuron_sweep --config $c --step generate && $PY -m src.sentiment.steering.neuron_sweep --config $c --step score" || exit 1
done

# 2. Method 1 alpha calibration on the middle layer.
for g in $GENS; do
  c=configs/sentiment/steering/svm1_eesa_$g.json; d=data/steering/svm1_eesa_$g
  mid=$($PY -c "import json;print(json.load(open('$c',encoding='utf-8'))['calibration']['layer'])")
  for a in 0.1 0.2 0.4 0.8; do
    # The unsteered baseline is the same for every alpha: copy it from the first folder.
    if [ "$a" != 0.1 ] && [ ! -f "${d}_alpha$a/texts.jsonl" ]; then
      mkdir -p "${d}_alpha$a"; grep '"layer": 0,' "${d}_alpha0.1/texts.jsonl" > "${d}_alpha$a/texts.jsonl"
    fi
    step "svm1_eesa_${g}_calib_a$a" "${d}_alpha$a/summary.json" bash -c "$PY -m src.sentiment.steering.layer_sweep --config $c --step generate --layers $mid --alpha $a && $PY -m src.sentiment.steering.layer_sweep --config $c --step score --layers $mid --alpha $a" || exit 1
  done
  alpha=$($PY -m src.sentiment.steering.pick_alpha --config "$c")
  say "svm1_eesa_$g: calibration alpha = ${alpha:-none passes}"
done

# 3. Method 1 layer screen at the chosen alpha.
for g in $GENS; do
  c=configs/sentiment/steering/svm1_eesa_$g.json; d=data/steering/svm1_eesa_$g
  alpha=$($PY -c "import json;a=json.load(open('${d}_calibration.json',encoding='utf-8'))['chosen_alpha'];print('' if a is None else f'{a:g}')")
  [ -z "$alpha" ] && { say "svm1_eesa_${g}_screen: STOP for this generator, no alpha passed the calibration rule"; continue; }
  step "svm1_eesa_${g}_screen" "${d}_alpha$alpha/screen_done" bash -c "$PY -m src.sentiment.steering.layer_sweep --config $c --step generate --alpha $alpha && $PY -m src.sentiment.steering.layer_sweep --config $c --step kl --alpha $alpha && $PY -m src.sentiment.steering.layer_sweep --config $c --step score --alpha $alpha && touch ${d}_alpha$alpha/screen_done" || exit 1
done
say "DONE EESA steering pilots"
