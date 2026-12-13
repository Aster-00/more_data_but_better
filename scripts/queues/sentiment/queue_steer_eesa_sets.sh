#!/usr/bin/env bash
# EESA steered sets and their BERT runs (D-041, 2026-12-04), after queue_steer_eesa_pilot2.sh.
# Usage: bash queue_steer_eesa_sets.sh [set:run:generators ...]
#   default: svg02_eesa:sr15_eesa:fanar,qwen3,aya  sng02_eesa:sr18_eesa:fanar,qwen3,aya
#            sng01_eesa:sr17_eesa:fanar,qwen3,aya  svg03_eesa:sr16_eesa:qwen3  sng06_eesa:sr19_eesa:qwen3
# Per set, per generator (as queue_sg01_eesa.sh, so a set differs from SG01-EESA only by the steering):
#   0. smoke test, 24 requests (separate _limit24 file)
#   1. generate 572 requests per class (resumable), 2. filter (configs/filtering/sentiment_eesa.json),
#   3. select 440 per class = 1,320; overlap with EESA test reported only. Top up to 800, then 1,100 if a class is short.
# Then, when all generators of the set are complete:
#   4. quality rows (measure_quality), universal topic spread, CMI per text; before any training
#   5. training: 7 BERTs x generators x seeds 42/43/44, 8 epochs, epoch by training loss (SR05-EASA recipe),
#      one run at a time; run folders are directory junctions to drive G: (F: is full)
# Restartable: finished steps and runs are skipped; an aborted run folder is reported and left untouched.
# GPU rest: 1 h after 20 h (clock shared with queue_steer_eesa_pilot2.sh).
# Log: results/sentiment/queue_steer_eesa_sets.log; console output in results/sentiment/logs/.
set -u
cd /f/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=F:/Thesis/models HF_HOME=F:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/sentiment/runs
LOGS=results/sentiment/logs
SYN=data/synthetic/sentiment
QDIR=results/quality/sentiment
LOG=results/sentiment/queue_steer_eesa_sets.log
SPECS="${*:-svg02_eesa:sr15_eesa:fanar,qwen3,aya sng02_eesa:sr18_eesa:fanar,qwen3,aya sng01_eesa:sr17_eesa:fanar,qwen3,aya svg03_eesa:sr16_eesa:qwen3 sng06_eesa:sr19_eesa:qwen3}"
BERTS="marbertv2 marbert arabertv02_twitter arbert arbertv2 camelbert_mix camelbert_da"
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

REST=results/sentiment/steering/queue_steer_eesa_2.last_rest     # epoch seconds of the last rest (or of the chain's start)
[ -f "$REST" ] || date +%s > "$REST"
rest_if_due() {
  local last now
  last=$(cat "$REST"); now=$(date +%s)
  if [ $((now - last)) -ge 72000 ]; then
    say "GPU rest: 1 h (20 h since $(date -d @"$last" '+%F %T'))"; sleep 3600
    date +%s > "$REST"; say "GPU rest over"
  fi
}
# Wait (up to 60 min) until $1 MiB of GPU memory are free; pause $2 s first (Windows frees a model's memory late).
gpu_free() {
  local i free
  rest_if_due
  sleep "${2:-0}"
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge "$1" ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}

# One training run. The folder is a directory junction to drive G: (F: is full), so every path stays the same.
run_one() {
  local cfg=$1 seed=$2 run=${1}_seed$2 free_g
  [ -f "$RUNS/$run/train_log.json" ] && return 0
  [ -d "$RUNS/$run" ] && { say "NOTE $run: aborted folder found, left untouched"; return 0; }
  free_g=$(df -BG --output=avail /g | tail -1 | tr -dc '0-9')
  [ "$free_g" -ge 5 ] || { say "STOP: less than 5 GB free on G:"; exit 1; }
  mkdir -p "/g/Thesis/results/sentiment/runs/$run"
  cmd //c mklink //J "$(cygpath -w "/f/Thesis/code/$RUNS/$run")" "$(cygpath -w "/g/Thesis/results/sentiment/runs/$run")" > /dev/null \
    || { say "STOP: could not link $run to G:"; exit 1; }
  gpu_free 2500 0
  say "$run: start"
  if $PY -m src.sentiment.train_classifier --config "configs/sentiment/$cfg.json" --seed "$seed" > "$LOGS/$run.console.log" 2>&1; then
    say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1) (best epoch $(sed -n 's/.*"best_epoch": \([0-9]*\).*/\1/p' "$RUNS/$run/train_log.json" | head -1))"
  else say "FAILED $run (see $LOGS/$run.console.log)"; fi
}

say "EESA steered sets: queue start (pid $$), sets: $SPECS, git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
for spec in $SPECS; do
  set=${spec%%:*}; rest=${spec#*:}; sr=${rest%%:*}; GENS=$(echo "${rest#*:}" | tr ',' ' ')
  n_gens=$(echo $GENS | wc -w); READY=""
  for g in $GENS; do
    sg=${set}_$g
    cfg=configs/sentiment/generation/$sg.json
    if [ -f "$SYN/$sg.selected.jsonl" ] && grep -q "shortfall none" "$LOGS/${sg}_select.console.log" 2>/dev/null; then
      say "gen_$sg: done, skipping"; READY="$READY $g"; continue
    fi
    say "gen_$sg: start"
    # 0. Smoke test (kept apart from the full set).
    if [ ! -f "$SYN/${sg}_limit24.jsonl" ]; then
      gpu_free 6000 60
      if ! $PY -m src.sentiment.generate --config "$cfg" --limit 24 > "$LOGS/${sg}_limit24.console.log" 2>&1; then
        say "$sg: smoke test failed, retrying in 2 min ($(grep -hE 'Error' "$LOGS/${sg}_limit24.console.log" | tail -1))"; sleep 120
        $PY -m src.sentiment.generate --config "$cfg" --limit 24 > "$LOGS/${sg}_limit24.console.log" 2>&1 \
          || { say "FAILED gen_$sg: smoke test failed twice (see $LOGS/${sg}_limit24.console.log)"; continue; }
      fi
    fi
    parsed=$(grep -c '"parse_ok": true' "$SYN/${sg}_limit24.jsonl" 2>/dev/null); parsed=${parsed:-0}
    say "$sg: smoke test $parsed/24 parsed"
    [ "$parsed" -eq 0 ] && { say "FAILED gen_$sg: no smoke-test output parsed"; continue; }
    # 1-3. Generate, filter, select 440 per class; top up if a class is short.
    ok=0
    for target in 572 800 1100; do
      want=$((target * 3))
      for attempt in 1 2; do
        n=$( [ -f "$SYN/$sg.jsonl" ] && wc -l < "$SYN/$sg.jsonl" || echo 0 )
        [ "$n" -ge "$want" ] && break
        gpu_free 6000 60; say "$sg: generating ($n/$want done, attempt $attempt)"
        $PY -m src.sentiment.generate --config "$cfg" --per-cell $target >> "$LOGS/$sg.console.log" 2>&1 \
          || { say "$sg: generation exited with an error ($(grep -hE 'Error' "$LOGS/$sg.console.log" | tail -1))"; sleep 120; }
      done
      n=$( [ -f "$SYN/$sg.jsonl" ] && wc -l < "$SYN/$sg.jsonl" || echo 0 )
      [ "$n" -lt "$want" ] && { say "$sg: only $n/$want generated"; break; }
      if [ ! -f "$SYN/$sg.selected.jsonl" ] || [ "$SYN/$sg.jsonl" -nt "$SYN/$sg.selected.jsonl" ]; then
        $PY -m src.filtering.filter_synthetic --data "$SYN/$sg.jsonl" --config configs/filtering/sentiment_eesa.json \
          > "$LOGS/${sg}_filter.console.log" 2>&1 || { say "$sg: filter failed"; break; }
        $PY -m src.sentiment.select_synthetic --data "$SYN/$sg.filtered.jsonl" --per-cell 440 \
          --test data/processed/sentiment/eesa_test.jsonl > "$LOGS/${sg}_select.console.log" 2>&1 || { say "$sg: selection failed"; break; }
        say "$sg ($target per class): $(tail -1 "$LOGS/${sg}_select.console.log")"
      fi
      grep -q "shortfall none" "$LOGS/${sg}_select.console.log" && { ok=1; break; }
    done
    if [ "$ok" -eq 1 ]; then READY="$READY $g"; say "gen_$sg: done"; else say "FAILED gen_$sg: could not reach 440 per class"; fi
  done
  if [ "$(echo $READY | wc -w)" -ne "$n_gens" ]; then
    say "NOTE: $set has only [$READY ] complete; its quality rows and training are skipped, the queue goes on"; continue
  fi

  # 4. Quality rows, universal topic spread and CMI, before any training.
  if [ ! -f "$QDIR/${set}_quality_step_done" ]; then
    say "quality_$set: start"
    if [ ! -f "$QDIR/${set}_quality.json" ]; then
      gpu_free 6000 60
      $PY -m src.sentiment.measure_quality --set $set > "$LOGS/sq_$set.console.log" 2>&1 \
        || { say "FAILED quality_$set (see $LOGS/sq_$set.console.log); no training on $set"; continue; }
    fi
    sets="real_eesa=data/processed/sentiment/eesa_train.jsonl"
    for g in $GENS; do sets="$sets ${set}_$g=$SYN/${set}_$g.selected.jsonl"; done
    if [ ! -f "$QDIR/universal_topics_$set.json" ]; then
      gpu_free 6000 60
      $PY -m src.quality.topic_spread --names configs/quality/topic_names_universal_clean_k50.json --sets $sets \
        --out "$QDIR/universal_topics_$set" > "$LOGS/sq_topics_$set.console.log" 2>&1 || say "NOTE: topic spread $set failed"
    fi
    if [ ! -f "$QDIR/cmi_$set.json" ]; then
      $PY -m src.sentiment.cmi --sets $sets --out "$QDIR/cmi_$set" > "$LOGS/cmi_$set.console.log" 2>&1 \
        && while read -r line; do say "CMI $line"; done < "$LOGS/cmi_$set.console.log" || say "NOTE: CMI $set failed"
    fi
    $PY -m src.sentiment.summarize_quality > /dev/null 2>&1
    touch "$QDIR/${set}_quality_step_done"; say "quality_$set: done"
  fi

  # 5. Training, interleaved (seed -> BERT -> generator) so a partial queue still has matched runs.
  say "${sr}: $((21 * n_gens)) runs, 8 epochs, one at a time"
  gpu_free 6000 60
  for seed in 42 43 44; do for b in $BERTS; do for g in $GENS; do
    run_one "${sr}_${b}_$g" $seed < /dev/null
  done; done; done
  done_n=$(for seed in 42 43 44; do for b in $BERTS; do for g in $GENS; do
    [ -f "$RUNS/${sr}_${b}_${g}_seed$seed/train_log.json" ] && echo x; done; done; done | wc -l)
  $PY -m src.sentiment.summarize_runs > /dev/null 2>&1
  say "SET DONE $set ($done_n/$((21 * n_gens)) runs of $sr finished)"
done
say "ALL DONE EESA steered sets"
