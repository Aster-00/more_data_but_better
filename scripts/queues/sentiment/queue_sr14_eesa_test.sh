#!/usr/bin/env bash
# SR14 test runs: one test run per (retriever, LLM), with the k chosen on dev (D-039).
# Run after queue_sr14_eesa.sh (the dev sweep) has finished.
# Usage: bash scripts/queues/sentiment/queue_sr14_eesa_test.sh
#   k rule: highest dev micro F1 over k = 4, 8, 16; ties -> higher dev macro F1, then the smaller k.
#   A (retriever, LLM) whose dev sweep is incomplete is skipped (no test run without all three k).
# Restartable: a finished test folder (train_log.json) is skipped; an aborted one is moved to
# runs/_aborted/ and rerun. Log: results/sentiment/queue_sr14_eesa_test.log.
set -u
cd /f/Thesis/code
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=F:/Thesis/models HF_HOME=F:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/sentiment/runs
LOGS=results/sentiment/logs
LOG=results/sentiment/queue_sr14_eesa_test.log
MODELS="qwen3 aya jais2 fanar falcon_h1"
RETRIEVERS="openai_numpy bm25 e5_numpy e5_faiss"
KS="4 8 16"
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# Wait (up to 3 h) for 6,500 MiB of free GPU memory.
wait_gpu() {
  local i free
  for i in $(seq 1 36); do
    sleep 30   # Windows frees a model's memory late
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6500 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 270
  done
  say "STOP: GPU busy for 3 h"; exit 1
}

# Print "k micro macro" of the best dev k, or nothing if a dev run is missing.
choose_k() {
  $PY - "$RUNS" "$1" $KS <<'EOF'
import json, sys
from pathlib import Path
runs, prefix, ks = Path(sys.argv[1]), sys.argv[2], [int(k) for k in sys.argv[3:]]
rows = []
for k in ks:
    f = runs / f"{prefix}_k{k}_dev" / "train_log.json"
    if not f.exists():
        sys.exit(0)
    dev = json.loads(f.read_text(encoding="utf-8"))["dev"]
    rows.append((-dev["accuracy"], -dev["macro"]["f1"], k))
acc, macro, k = min(rows)
print(k, f"{-acc:.2f}", f"{-macro:.2f}")
EOF
}

run_one() {
  local prefix=$1 k acc macro d
  read -r k acc macro < <(choose_k "$prefix")
  if [ -z "${k:-}" ]; then say "SKIP $prefix: dev sweep incomplete"; return 1; fi
  d="$RUNS/${prefix}_k${k}_test"
  [ -f "$d/train_log.json" ] && return 0
  if [ -d "$d" ]; then
    mkdir -p "$RUNS/_aborted"; mv "$d" "$RUNS/_aborted/${prefix}_k${k}_test_$(date +%Y%m%d%H%M%S)"
    say "NOTE ${prefix}_k${k}_test: aborted folder moved to $RUNS/_aborted/"
  fi
  wait_gpu
  say "$prefix: start test, k = $k (dev micro F1 $acc, macro F1 $macro)"
  if $PY -m src.sentiment.rag_few_shot --config "configs/sentiment/$prefix.json" --split test --ks "$k" \
      >> "$LOGS/$prefix.test.console.log" 2>&1; then
    grep -h '^TEST k=' "$LOGS/$prefix.test.console.log" | tail -n 1 | while read -r l; do say "$prefix: $l"; done
    return 0
  fi
  say "FAILED $prefix (see $LOGS/$prefix.test.console.log)"; return 1
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
for r in $RETRIEVERS; do
  for m in $MODELS; do run_one "sr14_eesa_${r}_${m}"; done
done
say "ALL DONE"
