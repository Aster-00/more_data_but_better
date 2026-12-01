#!/usr/bin/env bash
# SR01 (ArSarcasm-v2, real only): seeds 43 and 44 for the three LLMs that have seed 42 only
# (Qwen3, Fanar, Falcon-H1; Ammar, 2026-12-01). Jais-2 and Aya already have 3 seeds (queue_sr01_seeds.sh).
# Same configs as seed 42 (configs/sentiment/sr01_<llm>.json), only --seed changes.
# Order: seed 43 for all three, then seed 44, so a partial queue still has matched seeds.
# Restartable: finished runs are skipped, unfinished runs resume from their checkpoint; one retry on failure.
# Logged to results/sentiment/queue_sr01.log (same log as the other SR01 queues).
set -u
cd /f/Thesis/code
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=F:/Thesis/models HF_HOME=F:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/sentiment/runs
LOGS=results/sentiment/logs
LOG=results/sentiment/queue_sr01.log
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# Wait (up to 60 min) while another process holds the GPU.
gpu_free() {
  sleep 30
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}

llm_one() {
  local tag=$1 seed=$2 run=sr01_${1}_seed${2}
  [ -f "$RUNS/$run/train_log.json" ] && { say "$run: done, skipping"; return; }
  for attempt in 1 2; do
    gpu_free
    [ -f "$RUNS/$run/checkpoint.pt" ] && say "$run: resuming from checkpoint" || say "$run: start"
    if $PY -m src.sentiment.train_lora_classifier --config "configs/sentiment/sr01_$tag.json" --seed "$seed" \
        >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 120
  done
  say "FAILED $run (rerun the queue to resume)"
}

say "SR01 seeds 43/44 for Qwen3, Fanar, Falcon-H1: queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
for seed in 43 44; do
  for tag in qwen3 fanar falcon_h1; do llm_one "$tag" "$seed"; done
done
say "DONE SR01 seeds 43/44 (Qwen3, Fanar, Falcon-H1)"
