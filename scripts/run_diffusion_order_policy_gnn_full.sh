#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${1:-results/runpod_diffusion_order_policy_gnn_full}"
TARGETS="${TARGETS:-experiments/cath43_targets.csv}"
ENTRY_CACHE_DIR="${ENTRY_CACHE_DIR:-cache/pmpnndiff_entries_grid3}"
PMPNNDIFF_PATH="${PMPNNDIFF_PATH:-external/pmpnndiff}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-16}"
EPOCHS="${EPOCHS:-8}"
STEPS="${STEPS:-20}"
EVAL_STEPS="${EVAL_STEPS:-20}"

mkdir -p "${OUT_ROOT}"

RUN_DIR="${OUT_ROOT}/gnn_l2_h64_a2_lam05"
mkdir -p "${RUN_DIR}"

echo "=== training GNN order policy: layers=2 hidden=64 alpha=2 lambda=0.5 no hard-disagreement ==="
PYTHONUNBUFFERED=1 .venv/bin/python scripts/train_diffusion_order_policy.py \
  --targets "${TARGETS}" \
  --out "${RUN_DIR}/train" \
  --steps "${STEPS}" \
  --eval-steps "${EVAL_STEPS}" \
  --batch-size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --lr 3e-4 \
  --weight-decay 1e-4 \
  --policy-type gnn \
  --hidden-dim 64 \
  --gnn-layers 2 \
  --dropout 0.1 \
  --feature-set dynamic \
  --loss-type listwise \
  --score-mode residual \
  --residual-lambda 0.5 \
  --listwise-tau 0.5 \
  --correctness-alpha 2.0 \
  --rank-beta 0.3 \
  --rank-pairs 16 \
  --disagree-beta 0.0 \
  --delta-l2 0.0 \
  --eval-splits none \
  --entry-cache-dir "${ENTRY_CACHE_DIR}" \
  --pmpnndiff-path "${PMPNNDIFF_PATH}" \
  --device "${DEVICE}" 2>&1 | tee "${RUN_DIR}/train.log"

for epoch in $(seq 1 "${EPOCHS}"); do
  echo "=== offline postmortem GNN epoch=${epoch} ==="
  PYTHONUNBUFFERED=1 .venv/bin/python scripts/diagnose_diffusion_order_policy.py \
    --targets "${TARGETS}" \
    --policy "${RUN_DIR}/train/policy_epoch_${epoch}.pt" \
    --out "${RUN_DIR}/postmortem_epoch_${epoch}" \
    --splits val,test \
    --steps "${EVAL_STEPS}" \
    --batch-size "${BATCH_SIZE}" \
    --entry-cache-dir "${ENTRY_CACHE_DIR}" \
    --pmpnndiff-path "${PMPNNDIFF_PATH}" \
    --device "${DEVICE}" 2>&1 | tee "${RUN_DIR}/postmortem_epoch_${epoch}.log"
done

echo "GNN full run complete: ${OUT_ROOT}"
