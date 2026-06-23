#!/usr/bin/env bash
set -euo pipefail

cd /workspace/learnable-order-inverse-folding

OUT_ROOT="${1:-results/runpod_diffusion_order_policy_gnn_full}"
mkdir -p "${OUT_ROOT}"

setsid nvidia-smi \
  --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
  --format=csv,noheader,nounits \
  -l 10 \
  > "${OUT_ROOT}/gpu_timeseries_live.csv" 2>&1 < /dev/null &
echo "$!" > "${OUT_ROOT}/gpu_monitor.pid"

setsid bash scripts/run_diffusion_order_policy_gnn_full.sh "${OUT_ROOT}" \
  > "${OUT_ROOT}/run.log" 2>&1 < /dev/null &
echo "$!" > "${OUT_ROOT}/run.pid"

echo "started GNN full runner pid=$(cat "${OUT_ROOT}/run.pid") gpu_monitor_pid=$(cat "${OUT_ROOT}/gpu_monitor.pid")"
