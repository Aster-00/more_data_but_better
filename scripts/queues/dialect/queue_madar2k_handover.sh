#!/usr/bin/env bash
# One-off (2026-12-23): the running copy of queue_madar2k.sh (pid given as $1) was started before the
# DV01-2k scans were added. Wait for its "BERTs done" line, stop it in the pause before its first LLM run
# (summary + 20 s sleep), then restart queue_madar2k.sh (new text): finished runs are skipped, so it goes
# on with the scans and then the LLMs. Stops nothing else.
set -u
cd /d/Thesis/code || exit 1
OLD=$1
LOG=results/dialect/queue_madar2k.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
until grep -q "BERTs done" "$LOG"; do
  ps -p "$OLD" > /dev/null || { say "handover: old queue $OLD ended before BERTs done; restarting"; break; }
  sleep 2
done
if ps -p "$OLD" > /dev/null; then
  if grep -q "dr01_madar2k_qwen3_seed42: start" "$LOG"; then say "STOP handover: an LLM run already started; old queue left running"; exit 1; fi
  kill "$OLD"   # bash acts on it once its foreground child (sleep or the summary) ends, so end that child too
  for c in $(ps -ef | awk -v p="$OLD" '$3 == p {print $2}'); do kill "$c" 2>/dev/null; done
  for i in $(seq 1 30); do ps -p "$OLD" > /dev/null || break; sleep 2; done
  ps -p "$OLD" > /dev/null && { say "STOP handover: old queue $OLD did not stop"; exit 1; }
  say "handover: old queue (pid $OLD) stopped after the BERTs; restarting with the DV01-2k scans"
fi
bash scripts/queues/dialect/queue_madar2k.sh >> results/dialect/queue_madar2k.stdout.log 2>&1
