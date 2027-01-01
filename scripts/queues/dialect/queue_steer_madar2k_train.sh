#!/usr/bin/env bash
# Steered MADAR sets at 2,000 real texts and their BERT runs (D-049, stage B; Ammar, 2026-12-30: train all six).
#   1. Generate DVG01-2k (vector) and DNG01-2k (LAPE neurons x2) for Aya, Fanar, Qwen3: 281 requests per region,
#      filter, keep 216 per region (1,080); top up to 375, 500, 700 per region when a region is short.
#   2. Quality rows of both sets. No set is trained on without them.
#   3. DR07-2k (real + DVG01-2k) and DR08-2k (real + DNG01-2k): 7 BERTs x 3 generators x seeds 42/43/44.
#   4. docs/tables/madar2k_steering_summary.{csv,md}
# Run folders are junctions to E: (C: and D: are nearly full). Restartable: finished steps are skipped.
# GPU rest: 1 h after 20 h; the clock carries over from queue_steer_madar2k_pilot.sh.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
SYN=data/synthetic/dialect
LOG=results/dialect/queue_steer_madar2k_train.log
GENS="aya fanar qwen3"
BERTS="marbertv2 arabertv02_twitter marbert camelbert_mix camelbert_da arbert arbertv2"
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
disk_ok() {
  local e d
  e=$(df -BG --output=avail /e | tail -1 | tr -dc '0-9'); d=$(df -BM --output=avail /d | tail -1 | tr -dc '0-9')
  [ "$e" -ge 20 ] || { say "STOP: only ${e} GB free on E:"; exit 1; }
  [ "$d" -ge 1000 ] || { say "STOP: only ${d} MB free on D:"; exit 1; }
}
junction() {
  [ -e "$1" ] && return 0
  mkdir -p "/e/Thesis/$2" "$(dirname "$1")"
  cmd //c mklink //J "$(cygpath -w "/d/Thesis/code/$1")" "$(cygpath -w "/e/Thesis/$2")" > /dev/null \
    || { say "STOP: junction for $1 failed"; exit 1; }
}
run_one() {   # config name, run name, seed
  local cfg=$1 run=$2 seed=$3 attempt
  [ -f "$RUNS/$run/train_log.json" ] && return
  disk_ok
  junction "$RUNS/$run" "results/dialect/runs/$run"
  for attempt in 1 2; do
    gpu_free; say "$run: start"
    if $PY -m src.sentiment.train_classifier --config "configs/dialect/$cfg.json" --seed "$seed" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1) | $(grep -h '^TEST' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 60
  done
  say "FAILED $run (rerun the queue to resume)"
}
make_set() {   # set name
  local s=$1 target want n attempt last=""
  [ -f "$SYN/$s.selected.jsonl" ] && return 0
  say "gen_$s: start"
  for target in 281 375 500 700; do
    want=$((target * 5))
    for attempt in 1 2; do
      n=$( [ -f "$SYN/$s.jsonl" ] && wc -l < "$SYN/$s.jsonl" || echo 0 )
      [ "$n" -ge "$want" ] && break
      gpu_free
      $PY -m src.sentiment.generate --config "configs/dialect/generation/$s.json" --per-cell "$target" >> "$LOGS/gen_$s.console.log" 2>&1 \
        || { say "gen_$s: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/gen_$s.console.log" | tail -1))"; sleep 60; }
    done
    n=$( [ -f "$SYN/$s.jsonl" ] && wc -l < "$SYN/$s.jsonl" || echo 0 )
    [ "$n" -ge "$want" ] || { say "STOP: FAILED gen_$s, only $n of $want texts"; exit 1; }
    $PY -m src.filtering.filter_synthetic --data "$SYN/$s.jsonl" --config configs/filtering/dialect_madar.json \
      > "$LOGS/${s}_filter.console.log" 2>&1 || { say "STOP: FAILED filter $s"; exit 1; }
    $PY -m src.sentiment.select_synthetic --data "$SYN/$s.filtered.jsonl" --per-cell 216 \
      --test data/processed/dialect/madar_test.jsonl > "$LOGS/${s}_select.console.log" 2>&1 || { say "STOP: FAILED selection $s"; exit 1; }
    last=$(tail -1 "$LOGS/${s}_select.console.log")
    say "$s ($target per region): $last"
    if grep -q "shortfall none" "$LOGS/${s}_select.console.log"; then say "gen_$s: done"; return 0; fi
    mv "$SYN/$s.selected.jsonl" "$SYN/$s.selected.jsonl.incomplete"
  done
  say "STOP: FAILED gen_$s, fewer than 216 usable texts in a region"; exit 1
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
# 1. Generation
for tag in dvg01 dng01; do for g in $GENS; do make_set "${tag}_madar2k_$g"; done; done
# 2. Quality rows
for tag in dvg01 dng01; do
  [ -f results/quality/dialect/${tag}_madar2k_quality_n720.json ] && continue
  gpu_free; say "quality_${tag}_madar2k: start"
  $PY -m src.quality.measure_dialect_sets --set ${tag}_madar2k --real data/processed/dialect/madar_train_2000.jsonl --n 720 \
    > "$LOGS/quality_${tag}_madar2k.console.log" 2>&1 || { say "STOP: FAILED quality ${tag}_madar2k; no set is trained on without its quality rows"; exit 1; }
  say "quality_${tag}_madar2k: done"
done
# 3. Training
for seed in 42 43 44; do
  for t in $BERTS; do
    for g in $GENS; do
      for dr in dr07 dr08; do run_one "${dr}_madar2kdev_${t}_$g" "${dr}_madar2kdev_${t}_${g}_seed$seed" "$seed"; done
    done
  done
done
# 4. Summary
$PY -m src.evaluation.summarize_dialect_runs --registry configs/dialect/runs_madar2k_steer.json >> "$LOG" 2>&1 \
  && say "summary: docs/tables/madar2k_steering_summary.md" || say "FAILED summary"
say "DONE MADAR 2k steered sets (DVG01-2k, DNG01-2k, DR07-2k, DR08-2k)"
