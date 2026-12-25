#!/usr/bin/env bash
# ArSarcasm-v2 with 2,001 real training texts (D-046; Ammar, 2026-12-25): SR01-2k, SR02-2k, SR04-2k, SR06-2k (SR05-2k postponed).
# Quality rows of the synthetic subsets, then 210 BERT runs, then the tables and the chron section, then
# 39 LLM runs, then the tables and the chron section again (LLM rows below the BERT rows).
# Restartable: finished runs are skipped, LLM runs resume from their checkpoint.
# Weights go to C: while it has 40 GB free, then to E: (junctions in results/sentiment/runs; D: is full).
# Log: results/sentiment/queue_ar2k.log
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/sentiment/runs
LOGS=results/sentiment/logs
LOG=results/sentiment/queue_ar2k.log
REG=configs/sentiment/runs_ar2k.json
REAL=data/processed/sentiment/arsarcasm_v2_train2k.jsonl
GENS="qwen3 aya fanar"
BERTS="marbertv2 arabertv02_twitter marbert camelbert_mix camelbert_da arbert arbertv2"
LLMS="qwen3 aya jais2 fanar falcon_h1"
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

REST=results/sentiment/queue_ar2k.last_rest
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
  sleep "${1:-15}"
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc '0-9'; }
place() {   # junction for a new run folder: C: first, then E:
  local run=$1 drive
  [ -e "$RUNS/$run" ] && return 0
  if [ "$(free_gb /c)" -ge 40 ]; then drive=c
  elif [ "$(free_gb /e)" -ge 20 ]; then drive=e
  else say "STOP: C: and E: are nearly full"; exit 1; fi
  mkdir -p "/$drive/Thesis/results/sentiment/runs_ar2k/$run"
  cmd //c mklink //J "$(cygpath -w "/d/Thesis/code/$RUNS/$run")" "$(cygpath -w "/$drive/Thesis/results/sentiment/runs_ar2k/$run")" \
    > /dev/null || { say "STOP: junction for $run failed"; exit 1; }
}
run_one() {   # module, config name, seed
  local module=$1 cfg=$2 seed=$3 run=${2}_seed$3 attempt
  [ -f "$RUNS/$run/train_log.json" ] && return
  [ "$(free_gb /d)" -ge 2 ] || { say "STOP: less than 2 GB free on D:"; exit 1; }
  place "$run"
  for attempt in 1 2; do
    gpu_free
    [ -f "$RUNS/$run/checkpoint.pt" ] && say "$run: resuming from checkpoint" || say "$run: start"
    if $PY -m "$module" --config "configs/sentiment/$cfg.json" --seed "$seed" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1) | $(grep -h '^TEST' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 60
  done
  say "FAILED $run (rerun the queue to resume)"
}
tables() {
  $PY -m src.evaluation.summarize_dialect_runs --registry "$REG" >> "$LOG" 2>&1 \
    && say "$1: tables and chron section written" || say "FAILED $1 tables"
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
[ -f "$REAL" ] || { say "STOP: $REAL missing"; exit 1; }
# Drive letters used by older run folders and scripts (lost at every reboot).
[ -d /f/Thesis ] || { cmd //c "subst F: D:\\" && say "subst F: = D: restored"; }
[ -d /g/Thesis ] || { cmd //c "subst G: E:\\" && say "subst G: = E: restored"; }

# 0. Quality rows of the subsets (no set is trained on without them)
for s in sg01 sg02 sg03r; do
  [ -f "results/quality/sentiment/${s}_ar2k_quality.json" ] && continue
  gpu_free; say "quality_${s}_ar2k: start"
  $PY -m src.sentiment.measure_quality --set "${s}_ar2k" --filter-set "$s" --real "$REAL" --n 1080 \
    > "$LOGS/sq_${s}_ar2k.console.log" 2>&1 || { say "STOP: quality ${s}_ar2k failed"; exit 1; }
  say "quality_${s}_ar2k: done"
done

# 1. BERTs
for seed in 42 43 44; do
  for t in $BERTS; do
    run_one src.sentiment.train_classifier "sr01_ar2k_$t" "$seed"
    for g in $GENS; do
      for sr in sr02 sr04 sr06; do run_one src.sentiment.train_classifier "${sr}_ar2k_${t}_$g" "$seed"; done
    done
  done
done
say "BERTs done"
tables "BERTs"

# 2. LLM classifiers
for seed in 42 43 44; do
  for t in $LLMS; do run_one src.sentiment.train_lora_classifier "sr01_ar2k_$t" "$seed"; done
done
for t in $LLMS; do
  for g in $GENS; do
    [ "$g" = "$t" ] && continue
    for sr in sr02 sr04; do run_one src.sentiment.train_lora_classifier "${sr}_ar2k_${t}_$g" 42; done
  done
done
tables "LLMs"
say "DONE ArSarcasm-v2 2k queue"
