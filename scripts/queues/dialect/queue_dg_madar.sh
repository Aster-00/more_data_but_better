#!/usr/bin/env bash
# MADAR MA1 (D-043), second queue of the DI plan; starts when queue_dr01_madar.sh has ended.
#   1. DR00: zero-shot dialect classification, 5 LLMs, prompt v2 (one-letter answers; approved 2026-12-14)
#   2. DG01 (open zero-shot) and DG02 (few-shot, 5 random train sentences) per generator (Qwen3, Aya, Fanar):
#      smoke test of 24 requests, generate 1,124 per region, filter (configs/filtering/dialect_madar.json),
#      select 864 per region (4,320 = 0.54 x MA1 train); top up to 1,500, then 2,000 per region if short.
#      Prompts open_madar_v1 / fewshot_madar_v1 approved by Ammar 2026-12-14.
#   3. Quality rows per set (src.quality.measure_dialect_sets) and universal topic spread. No set is
#      trained on without them.
#   4. DR02 (real + DG01) and DR04 (real + DG02): 7 BERTs x 3 generators x seeds 42/43/44, 3 epochs.
# Run folders are junctions to E: (D: is nearly full). GPU rest: 1 h after every 20 h; the clock
# carries over from queue_dr01_madar.sh. Restartable: finished steps and runs are skipped.
# Log: results/dialect/queue_dg_madar.log.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/dialect/runs
LOGS=results/dialect/logs
SYN=data/synthetic/dialect
LOG=results/dialect/queue_dg_madar.log
GENS="qwen3 aya fanar"
BERTS="marbertv2 arabertv02_twitter marbert camelbert_mix camelbert_da arbert arbertv2"
mkdir -p "$LOGS" "$SYN" results/quality/dialect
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
  local module=$1 cfg=$2 run=$3; shift 3
  [ -f "$RUNS/$run/train_log.json" ] && return
  junction "$RUNS/$run" "results/dialect/runs/$run"
  for attempt in 1 2; do
    gpu_free; say "$run: start"
    if $PY -m "$module" --config "configs/dialect/$cfg.json" "$@" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 120
  done
  say "FAILED $run (rerun the queue to resume)"
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
for i in $(seq 1 480); do
  grep -q "DONE MADAR queue" results/dialect/queue_dr01_madar.log 2>/dev/null && break
  [ "$i" = 1 ] && say "waiting for queue_dr01_madar.sh to finish"
  [ "$i" = 480 ] && { say "STOP: queue_dr01_madar.sh not finished after 40 h"; exit 1; }
  sleep 300
done

# 1. Zero-shot
for t in qwen3 aya jais2 fanar falcon_h1; do
  run_one src.sentiment.zero_shot "dr00en_madar_$t" "dr00en_madar_${t}_seed42"
done

# 2. Generation, filter, selection
declare -A READY
for sgp in dg01 dg02; do
  for g in $GENS; do
    sg=${sgp}_madar_$g
    cfg=configs/dialect/generation/$sg.json
    if [ ! -f "$SYN/${sg}_limit24.jsonl" ]; then
      gpu_free 60; say "$sg: smoke test (24 requests)"
      if ! $PY -m src.sentiment.generate --config "$cfg" --limit 24 > "$LOGS/${sg}_limit24.console.log" 2>&1; then
        say "$sg: smoke test failed, retrying in 2 min ($(grep -hE 'Error' "$LOGS/${sg}_limit24.console.log" | tail -1))"; sleep 120
        $PY -m src.sentiment.generate --config "$cfg" --limit 24 > "$LOGS/${sg}_limit24.console.log" 2>&1 \
          || { say "SKIP $sg: smoke test failed twice (see $LOGS/${sg}_limit24.console.log)"; continue; }
      fi
    fi
    parsed=$(grep -c '"parse_ok": true' "$SYN/${sg}_limit24.jsonl" 2>/dev/null); parsed=${parsed:-0}
    say "$sg: smoke test $parsed/24 parsed"
    if [ "$parsed" -eq 0 ]; then say "SKIP $sg: no smoke-test output parsed"; continue; fi
    ok=0
    for target in 1124 1500 2000; do
      want=$((target * 5))
      for attempt in 1 2; do
        n=$( [ -f "$SYN/$sg.jsonl" ] && wc -l < "$SYN/$sg.jsonl" || echo 0 )
        [ "$n" -ge "$want" ] && break
        gpu_free 60; say "gen_$sg: start ($n/$want done, attempt $attempt)"
        $PY -m src.sentiment.generate --config "$cfg" --per-cell $target >> "$LOGS/$sg.console.log" 2>&1 \
          || { say "$sg: generation exited with an error ($(grep -hE 'Error' "$LOGS/$sg.console.log" | tail -1))"; sleep 120; }
      done
      n=$( [ -f "$SYN/$sg.jsonl" ] && wc -l < "$SYN/$sg.jsonl" || echo 0 )
      if [ "$n" -lt "$want" ]; then say "$sg: only $n/$want generated"; break; fi
      if [ ! -f "$SYN/$sg.selected.jsonl" ] || [ "$SYN/$sg.jsonl" -nt "$SYN/$sg.selected.jsonl" ]; then
        $PY -m src.filtering.filter_synthetic --data "$SYN/$sg.jsonl" --config configs/filtering/dialect_madar.json \
          > "$LOGS/${sg}_filter.console.log" 2>&1 || { say "$sg: filter failed"; break; }
        $PY -m src.sentiment.select_synthetic --data "$SYN/$sg.filtered.jsonl" --per-cell 864 \
          --test data/processed/dialect/madar_test.jsonl > "$LOGS/${sg}_select.console.log" 2>&1 || { say "$sg: selection failed"; break; }
        say "$sg ($target per region): $(tail -1 "$LOGS/${sg}_select.console.log")"
      fi
      if grep -q "shortfall none" "$LOGS/${sg}_select.console.log"; then ok=1; break; fi
    done
    if [ "$ok" -eq 1 ]; then READY[$sg]=1; say "gen_$sg: done"; else
      rm -f "$SYN/$sg.selected.jsonl.incomplete"; mv "$SYN/$sg.selected.jsonl" "$SYN/$sg.selected.jsonl.incomplete" 2>/dev/null
      say "SKIP $sg: could not reach 864 per region (selection kept as .incomplete)"; fi
  done
done

# 3. Quality rows (need all three sets of a kind)
declare -A QOK
for sgp in dg01 dg02; do
  all=1; for g in $GENS; do [ -n "${READY[${sgp}_madar_$g]:-}" ] || all=0; done
  if [ "$all" -eq 0 ]; then say "SKIP quality and training for $sgp: a set is incomplete"; continue; fi
  if [ ! -f results/quality/dialect/${sgp}_madar_quality.json ]; then
    gpu_free 60; say "quality_${sgp}_madar: start"
    $PY -m src.quality.measure_dialect_sets --set ${sgp}_madar > "$LOGS/dq_${sgp}_madar.console.log" 2>&1 \
      || { say "FAILED quality ${sgp}_madar (no training on this set)"; continue; }
    say "quality_${sgp}_madar: done"
  fi
  if [ ! -f results/quality/dialect/universal_topics_${sgp}_madar.json ]; then
    gpu_free 60
    sets="real_madar=data/processed/dialect/madar_train.jsonl"
    for g in $GENS; do sets="$sets ${sgp}_madar_$g=$SYN/${sgp}_madar_$g.selected.jsonl"; done
    $PY -m src.quality.topic_spread --names configs/quality/topic_names_universal_clean_k50.json --sets $sets \
      --out results/quality/dialect/universal_topics_${sgp}_madar > "$LOGS/dq_topics_${sgp}_madar.console.log" 2>&1 \
      && say "topic spread ${sgp}_madar done" || say "FAILED topic spread ${sgp}_madar (queue continues)"
  fi
  QOK[$sgp]=1
done

# 4. Training: real + set
for seed in 42 43 44; do
  for t in $BERTS; do
    for g in $GENS; do
      [ -n "${QOK[dg01]:-}" ] && run_one src.sentiment.train_classifier "dr02_madar_${t}_$g" "dr02_madar_${t}_${g}_seed${seed}" --seed "$seed"
      [ -n "${QOK[dg02]:-}" ] && run_one src.sentiment.train_classifier "dr04_madar_${t}_$g" "dr04_madar_${t}_${g}_seed${seed}" --seed "$seed"
    done
  done
done
say "DONE MADAR queue 2 (DR00, DG01, DG02, DR02, DR04)"
