#!/usr/bin/env bash
# MADAR MA1 (D-043), third queue; starts when queue_dg_madar.sh has ended (Ammar, 2026-12-14:
# "include the LLMs in the queue"). LLM classifiers on real + synthetic set, as SR02/SR04-EESA:
#   DR02 (real + DG01 open set) and DR04 (real + DG02 few-shot set); 5 LLMs x the 3 generators' sets,
#   seed 42, never on the classifier's own generator's set: 12 runs each, 24 in all.
# Order: DR04 and DR02 alternate per (classifier, set), so a partial queue has matched pairs.
# A set without quality rows is not trained on. Run folders are junctions to E:. GPU rest: 1 h after
# every 20 h (clock shared with the earlier MADAR queues). Restartable; LLM runs resume from checkpoint.
# Log: results/dialect/queue_dr0204_llm_madar.log.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
LOG=results/dialect/queue_dr0204_llm_madar.log
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

REST=results/dialect/queue_dr01_madar.last_rest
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
  rest_if_due
  sleep 30
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}
junction() {
  [ -e "$1" ] && return 0
  mkdir -p "/e/Thesis/$2" "$(dirname "$1")"
  cmd //c mklink //J "$(cygpath -w "/d/Thesis/code/$1")" "$(cygpath -w "/e/Thesis/$2")" > /dev/null \
    || { say "STOP: junction for $1 failed"; exit 1; }
}
llm_one() {   # dr tag, set tag, classifier, generator
  local run=${1}_madar_${3}_${4}_seed42
  [ -f "$RUNS/$run/train_log.json" ] && { say "$run: done, skipping"; return; }
  [ -f "results/quality/dialect/${2}_madar_quality.json" ] && [ -f "data/synthetic/dialect/${2}_madar_${4}.selected.jsonl" ] \
    || { say "SKIP $run: set ${2}_madar_${4} has no selected file or no quality rows"; return; }
  junction "$RUNS/$run" "results/dialect/runs/$run"
  for attempt in 1 2; do
    gpu_free
    [ -f "$RUNS/$run/checkpoint.pt" ] && say "$run: resuming from checkpoint" || say "$run: start"
    if $PY -m src.sentiment.train_lora_classifier --config "configs/dialect/${1}_madar_${3}_${4}.json" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 120
  done
  say "FAILED $run (rerun the queue to resume)"
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
for i in $(seq 1 720); do
  grep -q "DONE MADAR queue 2" results/dialect/queue_dg_madar.log 2>/dev/null && break
  [ "$i" = 1 ] && say "waiting for queue_dg_madar.sh to finish"
  [ "$i" = 720 ] && { say "STOP: queue_dg_madar.sh not finished after 60 h"; exit 1; }
  sleep 300
done
for t in qwen3 aya jais2 fanar falcon_h1; do
  for g in qwen3 aya fanar; do
    [ "$g" = "$t" ] && continue
    llm_one dr04 dg02 "$t" "$g"
    llm_one dr02 dg01 "$t" "$g"
  done
done
say "DONE MADAR queue 3 (DR02 / DR04 LLM classifiers)"
