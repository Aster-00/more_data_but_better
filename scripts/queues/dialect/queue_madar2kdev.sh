#!/usr/bin/env bash
# MADAR MA1 with 2,000 real training texts, epoch by dev macro F1 (D-045; Ammar, 2026-12-23: "dont use the
# training loss, use the dev score and for MADAR that means macro F1"; 2k runs only). Replaces queue_madar2k.sh,
# which used the training-loss rule and was stopped after 125 BERT runs (kept, registry runs_madar2k_trainloss.json).
# Same steps and order as queue_madar2k.sh, with the dr0X_madar2kdev_* configs and run folders; the quality rows
# and the DV01-2k scans do not depend on the epoch rule and keep their madar2k names (finished ones are skipped).
# GPU rest clock carried over from queue_madar2k.sh (results/dialect/queue_madar2k.last_rest).
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
LOG=results/dialect/queue_madar2kdev.log
GENS="qwen3 aya fanar"
BERTS="marbertv2 arabertv02_twitter marbert camelbert_mix camelbert_da arbert arbertv2"
LLMS="qwen3 aya jais2 fanar falcon_h1"
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

REST=results/dialect/queue_madar2k.last_rest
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
  sleep "${1:-20}"
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}
disk_ok() {   # stop before C: runs out (a BERT run writes about 0.65 GB)
  local free
  free=$(df -BG --output=avail /c | tail -1 | tr -dc '0-9')
  [ "$free" -ge 20 ] || { say "STOP: only ${free} GB free on C:"; exit 1; }
}
junction() {
  [ -e "$1" ] && return 0
  mkdir -p "/c/Thesis/$2" "$(dirname "$1")"
  cmd //c mklink //J "$(cygpath -w "/d/Thesis/code/$1")" "$(cygpath -w "/c/Thesis/$2")" > /dev/null \
    || { say "STOP: junction for $1 failed"; exit 1; }
}
run_one() {   # module, config name, run name, extra args...
  local module=$1 cfg=$2 run=$3 attempt; shift 3
  [ -f "$RUNS/$run/train_log.json" ] && return
  disk_ok
  junction "$RUNS/$run" "results/dialect/runs/$run"
  for attempt in 1 2; do
    gpu_free
    [ -f "$RUNS/$run/checkpoint.pt" ] && say "$run: resuming from checkpoint" || say "$run: start"
    if $PY -m "$module" --config "configs/dialect/$cfg.json" "$@" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1) | $(grep -h '^TEST' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 120
  done
  say "FAILED $run (rerun the queue to resume)"
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
[ -f data/processed/dialect/madar_train_2000.jsonl ] || { say "STOP: madar_train_2000.jsonl missing"; exit 1; }

# 0. Quality rows of the subsets
for sgp in dg01 dg02 dg03 dg03r; do
  [ -f results/quality/dialect/${sgp}_madar2k_quality_n720.json ] && continue
  gpu_free 60; say "quality_${sgp}_madar2k: start"
  $PY -m src.quality.measure_dialect_sets --set ${sgp}_madar2k --filter-set ${sgp}_madar \
    --real data/processed/dialect/madar_train_2000.jsonl --n 720 > "$LOGS/dq_${sgp}_madar2k.console.log" 2>&1 \
    || { say "STOP: quality ${sgp}_madar2k failed; no set is trained on without its quality rows"; exit 1; }
  say "quality_${sgp}_madar2k: done"
done

# 1. BERTs
for seed in 42 43 44; do
  for t in $BERTS; do
    run_one src.sentiment.train_classifier "dr01_madar2kdev_$t" "dr01_madar2kdev_${t}_seed${seed}" --seed "$seed"
    for g in $GENS; do
      for dr in dr02 dr04 dr05 dr06; do
        run_one src.sentiment.train_classifier "${dr}_madar2kdev_${t}_$g" "${dr}_madar2kdev_${t}_${g}_seed${seed}" --seed "$seed"
      done
    done
  done
done
say "BERTs done"
$PY -m src.evaluation.summarize_dialect_runs --registry configs/dialect/runs_madar2kdev.json >> "$LOG" 2>&1

# 1b. DV01-2k steering scans
CON=results/dialect/steering/queue_dv01_madar2k.console.log
CLASSES="EGY GLF IRQ LEV MGH"
mkdir -p results/dialect/steering
for g in fanar qwen3 aya; do
  cfg=configs/dialect/steering/dv01_madar2k_$g.json
  junction "data/steering/dv01_madar2k_$g" "steering/dv01_madar2k_$g"
  junction "data/steering/dv01_madar2k_${g}_neurons_pertext" "steering/dv01_madar2k_${g}_neurons_pertext"
  if [ ! -f data/steering/dv01_madar2k_$g/meta.json ]; then
    disk_ok; gpu_free; say "dv01_madar2k_$g: start"
    $PY -m src.sentiment.steering.extract --config "$cfg" --check-hooks >> "$CON" 2>&1 \
      && say "dv01_madar2k_$g: vectors done" || { say "STOP: FAILED dv01_madar2k_$g vectors"; exit 1; }
  fi
  if [ ! -f "data/steering/dv01_madar2k_${g}_neurons_pertext/meta.json" ]; then
    disk_ok; gpu_free; say "dv01_madar2k_$g: neurons start"
    $PY -m src.sentiment.steering.activations_real --config "$cfg" --check-hooks --per-text >> "$CON" 2>&1 \
      && say "dv01_madar2k_$g: done" || { say "STOP: FAILED dv01_madar2k_$g neurons"; exit 1; }
  fi
done
[ -f results/dialect/steering/dv01_madar2k_aya_map/metrics.json ] || say "dv01_madar2k_analysis: start"
for g in fanar qwen3 aya; do
  cfg=configs/dialect/steering/dv01_madar2k_$g.json
  if [ ! -f results/dialect/steering/dv01_madar2k_$g/metrics.json ]; then
    say "dv01_madar2k_$g: Method 2 layer analysis start"
    $PY -m src.sentiment.steering.analyze_real --config "$cfg" --compare none >> "$CON" 2>&1 \
      && say "dv01_madar2k_$g: Method 2 layer analysis done" || { say "STOP: FAILED dv01_madar2k_$g layer analysis"; exit 1; }
  fi
  if [ ! -f data/steering/dv01_madar2k_${g}_neurons_pertext/neurons.json ]; then
    say "dv01_madar2k_$g: neuron lists start"
    $PY -m src.sentiment.steering.select_neurons --generator "$g" --run "dv01_madar2k_$g" --classes $CLASSES --varieties all >> "$CON" 2>&1 \
      && say "dv01_madar2k_$g: neuron lists done" || { say "STOP: FAILED dv01_madar2k_$g neuron lists"; exit 1; }
  fi
done
if [ ! -f results/dialect/steering/dv01_madar2k_aya_neurons_pertext/report.md ]; then
  $PY -m src.sentiment.steering.analyze_neurons_real --generators fanar qwen3 aya --folder "dv01_madar2k_{g}_neurons_pertext" \
    --classes $CLASSES --varieties all --report-root results/dialect/steering >> "$CON" 2>&1 \
    && say "dv01_madar2k: held-out neuron check done" || say "FAILED dv01_madar2k held-out neuron check (queue continues)"
fi
for g in fanar qwen3 aya; do
  [ -f results/dialect/steering/dv01_madar2k_${g}_map/metrics.json ] && continue
  $PY -m src.sentiment.steering.analyze_dialect_map --config configs/dialect/steering/dv01_madar2k_$g.json >> "$CON" 2>&1 \
    && say "dv01_madar2k_$g: dialect map done" || say "FAILED dv01_madar2k_$g dialect map (queue continues)"
done
say "dv01_madar2k_analysis: done"

# 2. LLM classifiers
for seed in 42 43 44; do
  for t in $LLMS; do
    run_one src.sentiment.train_lora_classifier "dr01_madar2kdev_$t" "dr01_madar2kdev_${t}_seed${seed}" --seed "$seed"
  done
done
for t in $LLMS; do
  for g in $GENS; do
    [ "$g" = "$t" ] && continue
    run_one src.sentiment.train_lora_classifier "dr04_madar2kdev_${t}_$g" "dr04_madar2kdev_${t}_${g}_seed42"
    run_one src.sentiment.train_lora_classifier "dr02_madar2kdev_${t}_$g" "dr02_madar2kdev_${t}_${g}_seed42"
  done
done

# 3. Summary
$PY -m src.evaluation.summarize_dialect_runs --registry configs/dialect/runs_madar2kdev.json >> "$LOG" 2>&1 \
  && say "summary: docs/tables/madar2k_summary.md" || say "FAILED summary"
say "DONE MADAR 2k dev queue (DR01-2k to DR06-2k, epoch by dev macro F1)"
