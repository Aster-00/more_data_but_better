#!/usr/bin/env bash
# SV01-EESA queue (docs/sentiment/neuron-chron.md run on EESA, 2026-12-03): the three generators read
# EESA train (2,463 comments): class vectors (extract), neuron statistics with the per-comment means
# (activations_real --per-text), then the CPU steps: Method 2 layer choice (analyze_real), held-out
# neuron check (analyze_neurons_real) and the LAPE / AP / random neuron lists (select_neurons).
# The per-comment neuron files (about 3 GB per generator) are stored on E: through a junction,
# because D: is nearly full. Restartable: finished steps are skipped.
# Log: results/sentiment/steering/queue_sv01_eesa.log.
set -u
cd /f/Thesis/code || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_CACHE=F:/Thesis/models HF_HOME=F:/Thesis/hf_home HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
LOG=results/sentiment/steering/queue_sv01_eesa.log
CON=results/sentiment/steering/queue_sv01_eesa.console.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# Wait (up to 60 min) while another process holds the GPU.
gpu_free() {
  for i in $(seq 1 12); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6000 ] && return 0
    say "waiting: only ${free} MiB GPU memory free"; sleep 300
  done
  say "STOP: GPU busy for 60 min"; exit 1
}

say "SV01-EESA: queue start (pid $$), git $(git rev-parse --short HEAD), uncommitted files: $(git status --porcelain | wc -l)"
for g in fanar qwen3 aya; do
  cfg=configs/sentiment/steering/sv01_eesa_$g.json
  nd=data/steering/sv01_eesa_${g}_neurons_pertext
  if [ ! -e "$nd" ]; then
    mkdir -p "/g/Thesis/steering/sv01_eesa_${g}_neurons_pertext"
    cmd //c mklink //J "data\steering\sv01_eesa_${g}_neurons_pertext" "E:\Thesis\steering\sv01_eesa_${g}_neurons_pertext" >> "$CON" 2>&1 \
      || { say "STOP: junction for $nd failed"; exit 1; }
  fi
  if [ -f data/steering/sv01_eesa_$g/meta.json ]; then say "$g: vectors already done, skipped"; else
    gpu_free; say "$g: vectors start"
    $PY -m src.sentiment.steering.extract --config "$cfg" --check-hooks >> "$CON" 2>&1 \
      && say "$g: vectors done" || { say "FAILED $g vectors"; exit 1; }
  fi
  if [ -f "$nd/meta.json" ]; then say "$g: neurons already done, skipped"; else
    gpu_free; say "$g: neurons start"
    $PY -m src.sentiment.steering.activations_real --config "$cfg" --check-hooks --per-text >> "$CON" 2>&1 \
      && say "$g: neurons done" || { say "FAILED $g neurons"; exit 1; }
  fi
done
for g in fanar qwen3 aya; do
  cfg=configs/sentiment/steering/sv01_eesa_$g.json
  [ -f results/sentiment/steering/sv01_eesa_$g/metrics.json ] || { $PY -m src.sentiment.steering.analyze_real --config "$cfg" --compare none >> "$CON" 2>&1 \
    && say "$g: Method 2 layer analysis done" || { say "FAILED $g layer analysis"; exit 1; }; }
  [ -f data/steering/sv01_eesa_${g}_neurons_pertext/neurons.json ] || { $PY -m src.sentiment.steering.select_neurons --generator "$g" --run "sv01_eesa_$g" >> "$CON" 2>&1 \
    && say "$g: neuron lists done" || { say "FAILED $g neuron lists"; exit 1; }; }
done
$PY -m src.sentiment.steering.analyze_neurons_real --generators fanar qwen3 aya --folder "sv01_eesa_{g}_neurons_pertext" >> "$CON" 2>&1 \
  && say "held-out neuron check done" || { say "FAILED held-out neuron check"; exit 1; }
say "DONE SV01-EESA"
