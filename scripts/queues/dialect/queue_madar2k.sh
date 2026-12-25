#!/usr/bin/env bash
# MADAR MA1 with 2,000 real training texts (D-045; Ammar, 2026-12-23: "do all, run the bert first then LLM"):
# DR01-2k, DR02-2k, DR04-2k, DR05-2k, DR06-2k = DR01-DR06 with only the real training data changed to the
# balanced 2,000-text subset data/processed/dialect/madar_train_2000.jsonl, and the generated sets cut to a
# stratified 25% (Ammar, 2026-12-23: "use your usual ratio of 0.54"): DG01 / DG02 1,080 texts (0.54 x real),
# DG03 / DG03-random 720 texts = 360 whole pairs (0.36 x real); data/synthetic/dialect/*_madar2k_*.selected.jsonl.
#   0. Quality rows of the 12 subsets (src.quality.measure_dialect_sets, n = 720); no set is trained on without them.
#   1. BERTs: 7 BERTs x seeds 42/43/44; per BERT and seed: real only, then + each generator's DG01, DG02,
#      DG03, DG03-random set (273 runs).
#   1b. DV01-2k (Ammar, 2026-12-23: before the LLMs): the vector and neuron steering scans (DV01 reading pass,
#      Method 2 layer analysis, LAPE / AP neuron lists, held-out check, dialect map) of Qwen3, Aya and Fanar on
#      the 2,000 texts; configs configs/dialect/steering/dv01_madar2k_<g>.json; files on C:.
#   2. LLM classifiers: real only 5 LLMs x seeds 42/43/44, then + DG02 / DG01 seed 42, never on the
#      classifier's own generator's set (39 runs).
#   3. The summary docs/tables/madar2k_summary.{csv,md}.
# Run folders are junctions to C:\Thesis (D: is full, E: has too little room for 273 BERT models).
# GPU rest: 1 h after every 20 h, own clock (GPU idle since 2026-12-19). Restartable: finished runs are skipped.
# Log: results/dialect/queue_madar2k.log.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
LOG=results/dialect/queue_madar2k.log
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
    run_one src.sentiment.train_classifier "dr01_madar2k_$t" "dr01_madar2k_${t}_seed${seed}" --seed "$seed"
    for g in $GENS; do
      for dr in dr02 dr04 dr05 dr06; do
        run_one src.sentiment.train_classifier "${dr}_madar2k_${t}_$g" "${dr}_madar2k_${t}_${g}_seed${seed}" --seed "$seed"
      done
    done
  done
done
say "BERTs done"
$PY -m src.evaluation.summarize_dialect_runs --registry configs/dialect/runs_madar2k.json >> "$LOG" 2>&1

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
    run_one src.sentiment.train_lora_classifier "dr01_madar2k_$t" "dr01_madar2k_${t}_seed${seed}" --seed "$seed"
  done
done
for t in $LLMS; do
  for g in $GENS; do
    [ "$g" = "$t" ] && continue
    run_one src.sentiment.train_lora_classifier "dr04_madar2k_${t}_$g" "dr04_madar2k_${t}_${g}_seed42"
    run_one src.sentiment.train_lora_classifier "dr02_madar2k_${t}_$g" "dr02_madar2k_${t}_${g}_seed42"
  done
done

# 3. Summary
$PY -m src.evaluation.summarize_dialect_runs --registry configs/dialect/runs_madar2k.json >> "$LOG" 2>&1 \
  && say "summary: docs/tables/madar2k_summary.md" || say "FAILED summary"
say "DONE MADAR 2k queue (DR01-2k to DR06-2k)"
