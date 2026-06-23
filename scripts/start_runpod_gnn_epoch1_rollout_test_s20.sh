#!/usr/bin/env bash
set -euo pipefail

cd /workspace/learnable-order-inverse-folding

OUT="results/runpod_diffusion_order_policy_gnn_epoch1_rollout_test_s20"
POLICY="results/runpod_diffusion_order_policy_gnn_full/gnn_l2_h64_a2_lam05/train/policy_epoch_1.pt"

rm -rf "${OUT}"
mkdir -p "${OUT}"

setsid nvidia-smi \
  --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
  --format=csv,noheader,nounits \
  -l 10 \
  > "${OUT}/gpu_timeseries_live.csv" 2>&1 < /dev/null &
echo "$!" > "${OUT}/gpu_monitor.pid"

setsid .venv/bin/python scripts/eval_diffusion_order_policy_rollout.py \
  --targets experiments/cath43_targets.csv \
  --policy "${POLICY}" \
  --out "${OUT}" \
  --split test \
  --steps 20 \
  --batch-size 16 \
  --entry-cache-dir cache/pmpnndiff_entries_grid3 \
  --pmpnndiff-path external/pmpnndiff \
  --device cuda \
  > "${OUT}/run.log" 2>&1 < /dev/null &
echo "$!" > "${OUT}/run.pid"

echo "started GNN epoch1 test/20 rollout pid=$(cat "${OUT}/run.pid") gpu_monitor_pid=$(cat "${OUT}/gpu_monitor.pid")"
