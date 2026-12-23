#!/usr/bin/env bash
# MADAR MA1 (D-043), fourth queue (Ammar, 2026-12-19: "do these"):
#   1. DR00-ArPrompt: zero-shot dialect classification with the Arabic prompt, 5 LLMs.
#   2. DG03 (minimal pairs for the four region pairs DR01 confuses most on dev) and DG03-random (control,
#      all region pairs) per generator (Qwen3, Aya, Fanar): smoke test of 24 requests, generate
#      1.4 x 1,440 pair requests, filter (configs/filtering/dialect_madar_pairs.json), select the complete
#      pairs of the plan (1,440 pairs = 2,880 texts = 0.36 x MA1 train); top up to 2.0 x, then 2.8 x if short.
#   3. Quality rows per set (src.quality.measure_dialect_sets) and universal topic spread. No set is
#      trained on without them. A generator is trained on only if both its DG03 and DG03-random set are complete.
#   4. DR05 (real + DG03) and DR06 (real + DG03-random): 7 BERTs x generators x seeds 42/43/44, 3 epochs.
# Run folders are junctions to E:. GPU rest: 1 h after every 20 h; own clock (the GPU was idle for
# 16 h before this queue). Restartable: finished steps and runs are skipped.
# Log: results/dialect/queue_dg03_madar.log.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
SYN=data/synthetic/dialect
LOG=results/dialect/queue_dg03_madar.log
GENS="qwen3 aya fanar"
BERTS="marbertv2 arabertv02_twitter marbert camelbert_mix camelbert_da arbert arbertv2"
mkdir -p "$LOGS" "$SYN" results/quality/dialect
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

REST=results/dialect/queue_dg03_madar.last_rest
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
  sleep "${1:-20}"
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
run_one() {   # module, config name, run name, extra args...
  local module=$1 cfg=$2 run=$3 attempt; shift 3
  [ -f "$RUNS/$run/train_log.json" ] && return
  junction "$RUNS/$run" "results/dialect/runs/$run"
  for attempt in 1 2; do
    gpu_free; say "$run: start"
    if $PY -m "$module" --config "configs/dialect/$cfg.json" "$@" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1) | $(grep -h '^TEST' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 120
  done
  say "FAILED $run (rerun the queue to resume)"
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"

# 1. Zero-shot, Arabic prompt
for t in qwen3 aya jais2 fanar falcon_h1; do
  run_one src.sentiment.zero_shot "dr00ar_madar_$t" "dr00ar_madar_${t}_seed42"
done

# 2. Pair generation, filter, selection
declare -A READY
for g in $GENS; do
  for sgp in dg03 dg03r; do
    sg=${sgp}_madar_$g
    cfg=configs/dialect/generation/$sg.json
    [ "$sgp" = dg03 ] && plan=prompts/dialect/pairs_plan_targeted_v1.json || plan=prompts/dialect/pairs_plan_random_v1.json
    if [ ! -f "$SYN/${sg}_limit24.jsonl" ]; then
      gpu_free 60; say "$sg: smoke test (24 requests)"
      $PY -m src.sentiment.generate_pairs --config "$cfg" --limit 24 > "$LOGS/${sg}_limit24.console.log" 2>&1 \
        || { say "SKIP $sg: smoke test failed (see $LOGS/${sg}_limit24.console.log)"; continue; }
    fi
    parsed=$(grep -c '"parse_ok": true' "$SYN/${sg}_limit24.jsonl" 2>/dev/null); parsed=${parsed:-0}
    say "$sg: smoke test $parsed/48 sides parsed"
    if [ "$parsed" -eq 0 ]; then say "SKIP $sg: no smoke-test output parsed"; continue; fi
    ok=0
    for scale in 1.4 2.0 2.8; do
      want=$($PY -m src.sentiment.generate_pairs --config "$cfg" --scale $scale --dry-run 2>/dev/null | sed -n 's/^plan: \([0-9]*\) pair.*/\1/p'); want=$((want * 2))
      for attempt in 1 2; do
        n=$( [ -f "$SYN/$sg.jsonl" ] && wc -l < "$SYN/$sg.jsonl" || echo 0 )
        [ "$n" -ge "$want" ] && break
        gpu_free 60; say "gen_$sg: start ($n/$want records done, scale $scale, attempt $attempt)"
        $PY -m src.sentiment.generate_pairs --config "$cfg" --scale $scale >> "$LOGS/$sg.console.log" 2>&1 \
          || { say "$sg: generation exited with an error ($(grep -hE 'Error' "$LOGS/$sg.console.log" | tail -1))"; sleep 120; }
      done
      n=$( [ -f "$SYN/$sg.jsonl" ] && wc -l < "$SYN/$sg.jsonl" || echo 0 )
      if [ "$n" -lt "$want" ]; then say "$sg: only $n/$want records generated"; break; fi
      $PY -m src.filtering.filter_synthetic --data "$SYN/$sg.jsonl" --config configs/filtering/dialect_madar_pairs.json \
        > "$LOGS/${sg}_filter.console.log" 2>&1 || { say "$sg: filter failed"; break; }
      $PY -m src.sentiment.select_pairs --data "$SYN/$sg.filtered.jsonl" --plan "$plan" \
        --test data/processed/dialect/madar_test.jsonl > "$LOGS/${sg}_select.console.log" 2>&1 || { say "$sg: selection failed"; break; }
      say "$sg (scale $scale): $(tail -1 "$LOGS/${sg}_select.console.log")"
      if grep -q "shortfall none" "$LOGS/${sg}_select.console.log"; then ok=1; break; fi
    done
    if [ "$ok" -eq 1 ]; then READY[$sg]=1; say "gen_$sg: done"; else
      # An incomplete selection must not be trained on: it is kept under another name (nothing is deleted).
      mv "$SYN/$sg.selected.jsonl" "$SYN/$sg.selected.incomplete_$(date +%s).jsonl" 2>/dev/null
      say "SKIP $sg: could not reach 1,440 complete pairs (selection kept as .incomplete)"; fi
  done
done

# 3. Quality rows, over the generators with both sets complete
HAVE=""
for g in $GENS; do [ -n "${READY[dg03_madar_$g]:-}" ] && [ -n "${READY[dg03r_madar_$g]:-}" ] && HAVE="$HAVE $g"; done
[ -n "$HAVE" ] || { say "STOP: no generator has both pair sets complete"; exit 1; }
say "generators with both sets:$HAVE"
for sgp in dg03 dg03r; do
  if [ ! -f results/quality/dialect/${sgp}_madar_quality.json ]; then
    gpu_free 60; say "quality_${sgp}_madar: start"
    $PY -m src.quality.measure_dialect_sets --set ${sgp}_madar --generators $HAVE > "$LOGS/dq_${sgp}_madar.console.log" 2>&1 \
      || { say "STOP: quality ${sgp}_madar failed; no set is trained on without its quality rows"; exit 1; }
    say "quality_${sgp}_madar: done"
  fi
  if [ ! -f results/quality/dialect/universal_topics_${sgp}_madar.json ]; then
    gpu_free 60
    sets="real_madar=data/processed/dialect/madar_train.jsonl"
    for g in $HAVE; do sets="$sets ${sgp}_madar_$g=$SYN/${sgp}_madar_$g.selected.jsonl"; done
    $PY -m src.quality.topic_spread --names configs/quality/topic_names_universal_clean_k50.json --sets $sets \
      --out results/quality/dialect/universal_topics_${sgp}_madar > "$LOGS/dq_topics_${sgp}_madar.console.log" 2>&1 \
      && say "topic spread ${sgp}_madar done" || say "FAILED topic spread ${sgp}_madar (queue continues)"
  fi
done

# 4. Training: real + set, matched (DR05 then DR06 for the same BERT, generator and seed)
for seed in 42 43 44; do
  for t in $BERTS; do
    for g in $HAVE; do
      run_one src.sentiment.train_classifier "dr05_madar_${t}_$g" "dr05_madar_${t}_${g}_seed${seed}" --seed "$seed"
      run_one src.sentiment.train_classifier "dr06_madar_${t}_$g" "dr06_madar_${t}_${g}_seed${seed}" --seed "$seed"
    done
  done
done
say "DONE MADAR queue 4 (DR00-Ar, DG03, DG03-random, DR05, DR06)"
