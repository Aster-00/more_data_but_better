#!/usr/bin/env bash
# Steered ArSarcasm 2k sets and their BERT runs (D-050, stage B). NOT to be started before Ammar has seen the pilots.
#   1. Generate SVG02-2k (vector) and SNG01-2k (neurons) for Aya, Fanar, Qwen3 from the configs written by
#      pick_ar2k --stage configs: 117 requests per variety x sentiment cell, filter, keep 90 (1,080 texts);
#      top up to 156, 208, 292 per cell when a cell is short.
#   2. Quality rows of both sets. No set is trained on without them.
#   3. SR15-2k (real + SVG02-2k) and SR17-2k (real + SNG01-2k): 7 BERTs x 3 generators x seeds 42/43/44.
#   4. docs/sentiment/tables/arsarcasm2k_steering_summary.{csv,md}
# Run folders are plain folders on D: (space freed on 2026-12-30, D-051). Restartable: finished steps are skipped.
# GPU rest: 1 h after 20 h; the clock carries over from the pilot queue.
set -u
cd /d/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=D:/Thesis/models HF_HOME=D:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
RUNS=results/sentiment/runs
LOGS=results/sentiment/logs
SYN=data/synthetic/sentiment
LOG=results/sentiment/queue_steer_ar2k_train.log
GENS="aya fanar qwen3"
BERTS="marbertv2 arabertv02_twitter marbert camelbert_mix camelbert_da arbert arbertv2"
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
  local d
  d=$(df -BG --output=avail /d | tail -1 | tr -dc '0-9')
  [ "$d" -ge 5 ] || { say "STOP: only ${d} GB free on D:"; exit 1; }
}
run_one() {   # config name, run name, seed
  local cfg=$1 run=$2 seed=$3 attempt
  [ -f "$RUNS/$run/train_log.json" ] && return
  disk_ok
  for attempt in 1 2; do
    gpu_free; say "$run: start"
    if $PY -m src.sentiment.train_classifier --config "configs/sentiment/$cfg.json" --seed "$seed" >> "$LOGS/$run.console.log" 2>&1; then
      say "$run: $(grep -h '^DEV' "$LOGS/$run.console.log" | tail -1) | $(grep -h '^TEST' "$LOGS/$run.console.log" | tail -1)"; return
    fi
    say "$run: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/$run.console.log" | tail -1))"; sleep 60
  done
  say "FAILED $run (rerun the queue to resume)"
}
make_set() {   # set name
  local s=$1 target want n attempt last=""
  [ -f "$SYN/$s.selected.jsonl" ] && return 0
  say "gen_$s: start"
  for target in 117 156 208 292; do
    want=$((target * 12))
    for attempt in 1 2; do
      n=$( [ -f "$SYN/$s.jsonl" ] && wc -l < "$SYN/$s.jsonl" || echo 0 )
      [ "$n" -ge "$want" ] && break
      gpu_free
      $PY -m src.sentiment.generate --config "configs/sentiment/generation/$s.json" --per-cell "$target" >> "$LOGS/gen_$s.console.log" 2>&1 \
        || { say "gen_$s: failed (attempt $attempt; $(grep -hE 'Error' "$LOGS/gen_$s.console.log" | tail -1))"; sleep 60; }
    done
    n=$( [ -f "$SYN/$s.jsonl" ] && wc -l < "$SYN/$s.jsonl" || echo 0 )
    [ "$n" -ge "$want" ] || { say "STOP: FAILED gen_$s, only $n of $want texts"; exit 1; }
    $PY -m src.filtering.filter_synthetic --data "$SYN/$s.jsonl" --config configs/filtering/sentiment.json \
      > "$LOGS/${s}_filter.console.log" 2>&1 || { say "STOP: FAILED filter $s"; exit 1; }
    $PY -m src.sentiment.select_synthetic --data "$SYN/$s.filtered.jsonl" --per-cell 90 > "$LOGS/${s}_select.console.log" 2>&1 || { say "STOP: FAILED selection $s"; exit 1; }
    last=$(tail -1 "$LOGS/${s}_select.console.log")
    say "$s ($target per cell): $last"
    if grep -q "shortfall none" "$LOGS/${s}_select.console.log"; then say "gen_$s: done"; return 0; fi
    mv "$SYN/$s.selected.jsonl" "$SYN/$s.selected.jsonl.incomplete"
  done
  say "STOP: FAILED gen_$s, fewer than 90 usable texts in a cell"; exit 1
}

say "queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
[ -d /f/Thesis ] || { cmd //c "subst F: D:\\" && say "subst F: = D: restored"; }
[ -d /g/Thesis ] || { cmd //c "subst G: E:\\" && say "subst G: = E: restored"; }
for tag in svg02 sng01; do for g in $GENS; do
  [ -f "configs/sentiment/generation/${tag}_ar2k_$g.json" ] || { say "STOP: no generation config ${tag}_ar2k_$g (pick_ar2k --stage configs)"; exit 1; }
done; done
# Space for every run that is still to come (about 0.56 GB each) plus a 6 GB reserve.
todo=0
for seed in 42 43 44; do for t in $BERTS; do for g in $GENS; do for sr in sr15 sr17; do
  [ -f "$RUNS/${sr}_ar2k_${t}_${g}_seed$seed/train_log.json" ] || todo=$((todo + 1))
done; done; done; done
need=$((todo * 56 / 100 + 6)); have=$(df -BG --output=avail /d | tail -1 | tr -dc '0-9')
[ "$have" -ge "$need" ] || { say "STOP: $todo runs need ${need} GB free on D:, only ${have} GB there"; exit 1; }
# 1. Generation
for tag in svg02 sng01; do for g in $GENS; do make_set "${tag}_ar2k_$g"; done; done
# 2. Quality rows
for tag in svg02 sng01; do
  [ -f results/quality/sentiment/${tag}_ar2k_quality.json ] && continue
  gpu_free; say "quality_${tag}_ar2k: start"
  $PY -m src.sentiment.measure_quality --set ${tag}_ar2k --real data/processed/sentiment/arsarcasm_v2_train2k.jsonl --n 1080 \
    > "$LOGS/quality_${tag}_ar2k.console.log" 2>&1 || { say "STOP: FAILED quality ${tag}_ar2k; no set is trained on without its quality rows"; exit 1; }
  say "quality_${tag}_ar2k: done"
done
# 3. Training
for seed in 42 43 44; do
  for t in $BERTS; do
    for g in $GENS; do
      for sr in sr15 sr17; do run_one "${sr}_ar2k_${t}_$g" "${sr}_ar2k_${t}_${g}_seed$seed" "$seed"; done
    done
  done
done
# 4. Summary
$PY -m src.evaluation.summarize_dialect_runs --registry configs/sentiment/runs_ar2k_steer.json >> "$LOG" 2>&1 \
  && say "summary: docs/sentiment/tables/arsarcasm2k_steering_summary.md" || say "FAILED summary"
say "DONE ArSarcasm 2k steered sets (SVG02-2k, SNG01-2k, SR15-2k, SR17-2k)"
