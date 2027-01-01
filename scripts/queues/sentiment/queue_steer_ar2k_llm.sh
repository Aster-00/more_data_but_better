#!/usr/bin/env bash
# LLM classifiers on the steered ArSarcasm 2k sets (D-050; Ammar, 2027-01-01: "queue the LLMs").
#   SR15-2k (real + SVG02-2k) and SR17-2k (real + SNG01-2k): 5 LLMs x generators, never on their own
#   generator's set, seed 42 = 24 QLoRA runs, SR02-2k recipe. Then the steering summary is written again.
# Run folders are plain folders on D: (about 0.2 GB each). Restartable: finished runs are skipped,
# an interrupted run resumes from its checkpoint.
# GPU rest: 1 h after 20 h. Own clock, started at the queue start: the GPU had been idle since 01:12 that day.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/sentiment/runs
LOGS=results/sentiment/logs
LOG=results/sentiment/queue_steer_ar2k_llm.log
GENS="qwen3 aya fanar"
LLMS="qwen3 aya jais2 fanar falcon_h1"
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
REST=results/sentiment/queue_steer_ar2k_llm.last_rest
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
  sleep 15
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}
run_one() {   # config name
  local cfg=$1 run=${1}_seed42 attempt d
  [ -f "$RUNS/$run/train_log.json" ] && return
  d=$(df -BG --output=avail /d | tail -1 | tr -dc '0-9')
  [ "$d" -ge 5 ] || { say "STOP: only ${d} GB free on D:"; exit 1; }
  for attempt in 1 2; do
    gpu_free
    [ -f "$RUNS/$run/checkpoint.pt" ] && say "$run: resuming from checkpoint" || say "$run: start"
    if $PY -m src.sentiment.train_lora_classifier --config "configs/sentiment/$cfg.json" --seed 42 >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1) | $(grep -h '^TEST' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 60
  done
  say "FAILED $run (rerun the queue to resume)"
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
[ -d /f/Thesis ] || { cmd //c "subst F: D:\\" && say "subst F: = D: restored"; }
[ -d /g/Thesis ] || { cmd //c "subst G: E:\\" && say "subst G: = E: restored"; }
for tag in svg02 sng01; do
  [ -f "results/quality/sentiment/${tag}_ar2k_quality.json" ] || { say "STOP: no quality rows for ${tag}_ar2k"; exit 1; }
done
for t in $LLMS; do
  for g in $GENS; do
    [ "$g" = "$t" ] && continue
    for sr in sr15 sr17; do run_one "${sr}_ar2k_${t}_$g"; done
  done
done
$PY -m src.evaluation.summarize_dialect_runs --registry configs/sentiment/runs_ar2k_steer.json >> "$LOG" 2>&1 \
  && say "summary: docs/sentiment/tables/arsarcasm2k_steering_summary.md" || say "FAILED summary"
say "DONE ArSarcasm 2k steered sets, LLM classifiers"
