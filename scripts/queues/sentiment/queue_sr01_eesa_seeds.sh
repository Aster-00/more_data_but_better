#!/usr/bin/env bash
# SR01-EESA (EESA real only, registry run SR03-EESA): seeds 43 and 44 for the 5 LLM classifiers
# (Qwen3, Aya, Jais-2, Fanar, Falcon-H1; Ammar, 2026-12-01). Seed 42 exists (queue_sr04_eesa.sh).
# Same configs as seed 42 (configs/sentiment/sr01_eesa_<llm>.json), only --seed changes.
# Starts after queue_sr01_seeds_rest.sh (ArSarcasm-v2 SR01 seeds) has ended: both need the whole GPU.
# Order: seed 43 for all five, then seed 44, so a partial queue still has matched seeds.
# Restartable: finished runs are skipped, unfinished runs resume from their checkpoint; one retry on failure.
# Log: results/sentiment/queue_sr01_eesa_seeds.log.
set -u
cd /f/Thesis/code
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=F:/Thesis/models HF_HOME=F:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/sentiment/runs
LOGS=results/sentiment/logs
LOG=results/sentiment/queue_sr01_eesa_seeds.log
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# Wait (up to 30 h) until the ArSarcasm-v2 SR01 seeds queue has written its DONE line.
wait_other_queue() {
  local i
  for i in $(seq 1 360); do
    grep -q "DONE SR01 seeds 43/44" results/sentiment/queue_sr01.log && return 0
    [ "$i" = 1 ] && say "waiting for queue_sr01_seeds_rest.sh to finish"
    sleep 300
  done
  say "STOP: queue_sr01_seeds_rest.sh not finished after 30 h"; exit 1
}

# GPU rest: 1 h once 20 h of GPU work have passed since the last rest. The clock starts with the
# ArSarcasm-v2 SR01 seeds queue (its "queue start" line), which runs straight into this one.
REST=results/sentiment/queue_sr01_eesa_seeds.last_rest     # epoch seconds of the last rest (or of the chain's start)
if [ ! -f "$REST" ]; then
  start=$(grep "SR01 seeds 43/44 for Qwen3, Fanar, Falcon-H1: queue start" results/sentiment/queue_sr01.log | head -1 | sed -n 's/^\[\([^]]*\)\].*/\1/p')
  date -d "${start:-now}" +%s > "$REST"
fi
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
  sleep 30
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}

llm_one() {
  local tag=$1 seed=$2 run=sr01_eesa_${1}_seed${2}
  [ -f "$RUNS/$run/train_log.json" ] && { say "$run: done, skipping"; return; }
  for attempt in 1 2; do
    gpu_free
    [ -f "$RUNS/$run/checkpoint.pt" ] && say "$run: resuming from checkpoint" || say "$run: start"
    if $PY -m src.sentiment.train_lora_classifier --config "configs/sentiment/sr01_eesa_$tag.json" --seed "$seed" \
        >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 120
  done
  say "FAILED $run (rerun the queue to resume)"
}

say "SR01-EESA LLM seeds 43/44: queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
wait_other_queue
for seed in 43 44; do
  for tag in qwen3 aya jais2 fanar falcon_h1; do llm_one "$tag" "$seed"; done
done
say "DONE SR01-EESA LLM seeds 43/44"
