#!/usr/bin/env bash
# Uses the GPU while queue_dr01_madar.sh is in its CPU-only analysis step (2026-12-15, about 00:40 to 02:15):
#   1. the 24-request smoke tests of the six DG01 / DG02 generation configs (first check of the new
#      dialect prompts and of the generation speed on MADAR),
#   2. the DR00 zero-shot runs (prompt v2), which queue_dg_madar.sh then finds finished and skips.
# Same configs, run names, files and junctions as queue_dg_madar.sh. Starts nothing new once the main
# queue's analysis step has ended or after 02:15, so it cannot hold the GPU when the LLM runs start.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
SYN=data/synthetic/dialect
LOG=results/dialect/queue_dg_madar.log
mkdir -p "$LOGS" "$SYN"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
may_start() {
  grep -q "dv01_madar_analysis: done" results/dialect/queue_dr01_madar.log && { say "idle-GPU helper: main queue needs the GPU, stopping"; exit 0; }
  [ "$(date +%s)" -ge "$(date -d '2026-12-15 02:15' +%s)" ] && { say "idle-GPU helper: 02:15 reached, stopping"; exit 0; }
  sleep 45
}
say "idle-GPU helper start (queue_madar_idle_gpu.sh, pid $$)"
for sgp in dg01 dg02; do
  for g in qwen3 aya fanar; do
    sg=${sgp}_madar_$g
    [ -f "$SYN/${sg}_limit24.jsonl" ] && continue
    may_start; say "$sg: smoke test (24 requests)"
    $PY -m src.sentiment.generate --config "configs/dialect/generation/$sg.json" --limit 24 > "$LOGS/${sg}_limit24.console.log" 2>&1 \
      && say "$sg: smoke test $(grep -c '"parse_ok": true' "$SYN/${sg}_limit24.jsonl")/24 parsed, $(grep -o '"texts_per_second": [0-9.]*' "$SYN/${sg}_limit24.meta.json")" \
      || say "$sg: smoke test FAILED-SMOKE ($(grep -hE 'Error' "$LOGS/${sg}_limit24.console.log" | tail -1))"
  done
done
for t in qwen3 aya jais2 fanar falcon_h1; do
  run=dr00en_madar_${t}_seed42
  [ -f "$RUNS/$run/train_log.json" ] && continue
  may_start
  if [ ! -e "$RUNS/$run" ]; then
    mkdir -p "/e/Thesis/results/dialect/runs/$run"
    cmd //c mklink //J "$(cygpath -w "/d/Thesis/code/$RUNS/$run")" "$(cygpath -w "/e/Thesis/results/dialect/runs/$run")" > /dev/null || { say "junction for $run failed"; exit 1; }
  fi
  say "$run: start"
  $PY -m src.sentiment.zero_shot --config "configs/dialect/dr00en_madar_$t.json" >> "$LOGS/$run.console.log" 2>&1 \
    && say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1)" || say "$run: failed in the idle-GPU helper (queue 2 will retry)"
done
say "idle-GPU helper finished"
