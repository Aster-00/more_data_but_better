#!/usr/bin/env bash
# The BERT part of queue_dr01_madar.sh, started by hand on 2026-12-14 23:35 while that queue's CPU-only
# analysis step (about 4 h) leaves the GPU idle. Same configs, run names, junctions and log; the main
# queue later finds these runs finished and skips them. Must end before the main queue reaches its
# BERT section (it takes about 50 min; the analysis step needs about 3 more hours).
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
LOG=results/dialect/queue_dr01_madar.log
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
say "BERT runs started in parallel with the analysis step (queue_dr01_madar_berts_now.sh, pid $$)"
for seed in 42 43 44; do
  for tag in marbertv2 arabertv02_twitter marbert camelbert_mix camelbert_da arbert arbertv2; do
    run=dr01_madar_${tag}_seed${seed}
    [ -f "$RUNS/$run/train_log.json" ] && continue
    grep -q "DONE\|dv01_madar_analysis: done" "$LOG" && { say "STOP parallel BERT runs: the main queue has reached its BERT section"; exit 0; }
    if [ ! -e "$RUNS/$run" ]; then
      mkdir -p "/e/Thesis/results/dialect/runs/$run"
      cmd //c mklink //J "$(cygpath -w "/d/Thesis/code/$RUNS/$run")" "$(cygpath -w "/e/Thesis/results/dialect/runs/$run")" > /dev/null || { say "STOP: junction for $run failed"; exit 1; }
    fi
    say "$run: start"
    if $PY -m src.sentiment.train_classifier --config "configs/dialect/dr01_madar_$tag.json" --seed "$seed" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1)"
    else say "FAILED $run"; fi
  done
done
say "parallel BERT runs finished"
