#!/usr/bin/env bash
# LLM classifiers on the steered MADAR sets at 2,000 real texts (D-049; Ammar, 2027-01-01: "queue the LLMs").
#   DR07-2k (real + DVG01-2k, vector) and DR08-2k (real + DNG01-2k, neurons): Qwen3, Aya, Jais-2, Fanar, Falcon-H1,
#   seed 42 only, never on the classifier's own generator's set = 24 runs. Recipe of the DR02-2k LLM runs.
# Run folders are junctions to E:. Restartable: finished runs are skipped, a stopped run resumes from its checkpoint.
# GPU rest: 1 h after 20 h; clock shared with the other steering queues.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
LOG=results/dialect/queue_steer_madar2k_llm.log
GENS="aya fanar qwen3"
LLMS="qwen3 aya jais2 fanar falcon_h1"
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
    gpu_free
    [ -f "$RUNS/$run/checkpoint.pt" ] && say "$run: resuming from checkpoint" || say "$run: start"
    if $PY -m src.sentiment.train_lora_classifier --config "configs/dialect/$cfg.json" --seed "$seed" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1) | $(grep -h '^TEST' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 60
  done
  say "FAILED $run (rerun the queue to resume)"
}
say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
# One GPU: wait until the ArSarcasm LLM queue of the same day has ended (finished, stopped or killed).
OTHER=results/sentiment/queue_steer_ar2k_llm.log
other_alive() {
  local pid
  pid=$(grep 'queue start' "$OTHER" 2>/dev/null | tail -1 | sed -E 's/.*pid ([0-9]+).*/\1/')
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}
if other_alive; then
  say "waiting for queue_steer_ar2k_llm.sh to end"
  while other_alive; do sleep 60; done
  say "queue_steer_ar2k_llm.sh has ended: $(tail -1 "$OTHER")"
  o=$(cat results/sentiment/queue_steer_ar2k_llm.last_rest 2>/dev/null || echo 0)
  [ "$o" -gt "$(cat "$REST")" ] && echo "$o" > "$REST"   # a rest taken by that queue counts here too
fi
for t in $LLMS; do
  for g in $GENS; do
    [ "$g" = "$t" ] && continue
    for dr in dr07 dr08; do run_one "${dr}_madar2kdev_${t}_$g" "${dr}_madar2kdev_${t}_${g}_seed42" 42; done
  done
done
$PY -m src.evaluation.summarize_dialect_runs --registry configs/dialect/runs_madar2k_steer.json >> "$LOG" 2>&1 \
  && say "summary: docs/tables/madar2k_steering_summary.md" || say "FAILED summary"
say "DONE LLM classifiers on the steered MADAR 2k sets (DR07-2k, DR08-2k)"
