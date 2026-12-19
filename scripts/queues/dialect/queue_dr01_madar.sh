#!/usr/bin/env bash
# MADAR MA1 (D-043, 2026-12-14), first queue of the DI plan:
#   1. DV01 reading pass: Fanar, Qwen3 and Aya read MA1 train (vectors, neuron statistics with
#      per-text means), then the CPU steps (Method 2 layer choice, neuron lists, held-out check,
#      dialect map).
#   2. DR01 real only: 7 BERTs x seeds 42/43/44 (3 epochs, sr01_eesa_tl recipe).
#   3. DR01 real only: 5 LLM classifiers x seeds 42/43/44 (SR01-EESA recipes).
# Seed order: all models at one seed before the next, so a partial queue still has matched seeds.
# D: is nearly full: every run folder and every steering folder is a junction to E:.
# GPU rest: 1 h after every 20 h. Restartable: finished steps and runs are skipped, LLM runs resume
# from their checkpoint; one retry on failure. Uses D: and E: directly (no subst mappings).
# Log: results/dialect/queue_dr01_madar.log.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
LOG=results/dialect/queue_dr01_madar.log
CON=results/dialect/steering/queue_dv01_madar.console.log
CLASSES="EGY GLF IRQ LEV MGH"
mkdir -p "$LOGS" results/dialect/steering
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

REST=results/dialect/queue_dr01_madar.last_rest     # epoch seconds of the last rest (or of the queue start)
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
  sleep 20
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}

# Make <code>/$1 a junction to E:\Thesis\$2 (unless it already exists).
junction() {
  [ -e "$1" ] && return 0
  mkdir -p "/e/Thesis/$2" "$(dirname "$1")"
  cmd //c mklink //J "$(cygpath -w "/d/Thesis/code/$1")" "$(cygpath -w "/e/Thesis/$2")" > /dev/null \
    || { say "STOP: junction for $1 failed"; exit 1; }
}

train_one() {   # module, config tag, seed
  local module=$1 tag=$2 seed=$3 run=dr01_madar_${2}_seed${3}
  [ -f "$RUNS/$run/train_log.json" ] && { say "$run: done, skipping"; return; }
  junction "$RUNS/$run" "results/dialect/runs/$run"
  for attempt in 1 2; do
    gpu_free
    [ -f "$RUNS/$run/checkpoint.pt" ] && say "$run: resuming from checkpoint" || say "$run: start"
    if $PY -m "$module" --config "configs/dialect/dr01_madar_$tag.json" --seed "$seed" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 120
  done
  say "FAILED $run (rerun the queue to resume)"
}

say "MADAR queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"

# 1. Reading pass
for g in fanar qwen3 aya; do
  cfg=configs/dialect/steering/dv01_madar_$g.json
  junction "data/steering/dv01_madar_$g" "steering/dv01_madar_$g"
  junction "data/steering/dv01_madar_${g}_neurons_pertext" "steering/dv01_madar_${g}_neurons_pertext"
  if [ -f data/steering/dv01_madar_$g/meta.json ]; then say "dv01_madar_$g: vectors already done, skipped"; else
    gpu_free; say "dv01_madar_$g: start"
    $PY -m src.sentiment.steering.extract --config "$cfg" --check-hooks >> "$CON" 2>&1 \
      && say "dv01_madar_$g: vectors done" || { say "FAILED dv01_madar_$g vectors"; exit 1; }
  fi
  if [ -f "data/steering/dv01_madar_${g}_neurons_pertext/meta.json" ]; then say "dv01_madar_$g: neurons already done, skipped"; else
    gpu_free; say "dv01_madar_$g: neurons start"
    $PY -m src.sentiment.steering.activations_real --config "$cfg" --check-hooks --per-text >> "$CON" 2>&1 \
      && say "dv01_madar_$g: done" || { say "FAILED dv01_madar_$g neurons"; exit 1; }
  fi
done
say "dv01_madar_analysis: start"
for g in fanar qwen3 aya; do
  cfg=configs/dialect/steering/dv01_madar_$g.json
  [ -f results/dialect/steering/dv01_madar_$g/metrics.json ] || { $PY -m src.sentiment.steering.analyze_real --config "$cfg" --compare none >> "$CON" 2>&1 \
    && say "$g: Method 2 layer analysis done" || { say "FAILED $g layer analysis"; exit 1; }; }
  [ -f data/steering/dv01_madar_${g}_neurons_pertext/neurons.json ] || { $PY -m src.sentiment.steering.select_neurons --generator "$g" --run "dv01_madar_$g" --classes $CLASSES --varieties all >> "$CON" 2>&1 \
    && say "$g: neuron lists done" || { say "FAILED $g neuron lists"; exit 1; }; }
done
$PY -m src.sentiment.steering.analyze_neurons_real --generators fanar qwen3 aya --folder "dv01_madar_{g}_neurons_pertext" \
  --classes $CLASSES --varieties all --report-root results/dialect/steering >> "$CON" 2>&1 \
  && say "held-out neuron check done" || say "FAILED held-out neuron check (queue continues)"
for g in fanar qwen3 aya; do
  $PY -m src.sentiment.steering.analyze_dialect_map --config configs/dialect/steering/dv01_madar_$g.json >> "$CON" 2>&1 \
    && say "$g: dialect map done" || say "FAILED $g dialect map (queue continues)"
done
say "dv01_madar_analysis: done"

# 2. Real only, BERTs; 3. real only, LLM classifiers
for seed in 42 43 44; do
  for tag in marbertv2 arabertv02_twitter marbert camelbert_mix camelbert_da arbert arbertv2; do
    train_one src.sentiment.train_classifier "$tag" "$seed"
  done
done
for seed in 42 43 44; do
  for tag in qwen3 aya jais2 fanar falcon_h1; do
    train_one src.sentiment.train_lora_classifier "$tag" "$seed"
  done
done
say "DONE MADAR queue (DV01, DR01)"
