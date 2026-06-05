#!/usr/bin/env bash
set -euo pipefail

cd /workspace/learnable-order-inverse-folding

OUT=results/rcsb100_5090_screen
mkdir -p "$OUT/logs"

GPUCSV="$OUT/gpu_monitor.csv"
(
  while true; do
    date +%s | tr -d '\n'
    echo -n ','
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits
    sleep 2
  done
) > "$GPUCSV" &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

START=$(date +%s)
.venv/bin/python scripts/run_real_proteinmpnn_experiment.py \
  --targets experiments/rcsb100_targets.csv \
  --out "$OUT" \
  --cma-generations 20 \
  --loarm-epochs 20 \
  --loarm-samples-per-target 2 \
  --num-samples 4 \
  --sample-top-k-orders 5 \
  --temperature 0.1 \
  --seed 23 \
  --loarm-device cpu \
  --skip-render | tee "$OUT/logs/run.log"
END=$(date +%s)
echo "wall_seconds=$((END - START))" | tee "$OUT/logs/wall_time.txt"
