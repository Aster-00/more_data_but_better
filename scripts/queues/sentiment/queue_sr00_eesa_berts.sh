#!/usr/bin/env bash
# SR00-EnPrompt / SR00-ArPrompt for the 7 BERTs: zero-shot EESA sentiment, no training (Ammar 2026-12-01).
# Cloze prompt scored with the pre-trained masked-word head (src/sentiment/zero_shot_bert.py), dev + test.
# Runs on CPU (configs: "device": "cpu"), so it does not wait for the GPU; deterministic, one run per model.
# Smoke tests (30 texts, _limit30 folders) were run by hand before this queue.
# Restartable: finished runs are skipped; a folder without train_log.json (aborted) is moved to runs/_aborted/
# (no model is stored in it, only partial predictions). Log: results/sentiment/queue_sr00_eesa.log.
set -u
cd /f/Thesis/code
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=F:/Thesis/models HF_HOME=F:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/sentiment/runs
LOGS=results/sentiment/logs
LOG=results/sentiment/queue_sr00_eesa.log
BERTS="marbert marbertv2 arabertv02_twitter arbert arbertv2 camelbert_mix camelbert_da"
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

run_one() {
  local cfg=$1 run=${1}_seed42
  [ -f "$RUNS/$run/train_log.json" ] && return 0
  if [ -d "$RUNS/$run" ]; then
    mkdir -p "$RUNS/_aborted"; mv "$RUNS/$run" "$RUNS/_aborted/${run}_$(date +%Y%m%d%H%M%S)"
    say "NOTE $run: aborted folder moved to $RUNS/_aborted/"
  fi
  say "$run: start"
  if $PY -m src.sentiment.zero_shot_bert --config "configs/sentiment/$cfg.json" > "$LOGS/$run.console.log" 2>&1; then
    say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1 | sed 's/  (best epoch.*//')"
    say "$run: $(grep -h '^TEST' "$LOGS/$run.console.log" | tail -1 | sed 's/  (best epoch.*//')"
    return 0
  fi
  say "FAILED $run (see $LOGS/$run.console.log)"; return 1
}

say "BERT queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
for b in $BERTS; do
  for p in en ar; do run_one "sr00${p}_eesa_$b"; done
done
say "ALL DONE (BERTs)"
