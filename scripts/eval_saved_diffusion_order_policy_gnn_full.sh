#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${1:-results/runpod_diffusion_order_policy_gnn_full}"
RUN_NAME="${RUN_NAME:-gnn_l2_h64_a2_lam05}"
TARGETS="${TARGETS:-experiments/cath43_targets.csv}"
ENTRY_CACHE_DIR="${ENTRY_CACHE_DIR:-cache/pmpnndiff_entries_grid3}"
PMPNNDIFF_PATH="${PMPNNDIFF_PATH:-external/pmpnndiff}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-16}"
EVAL_STEPS="${EVAL_STEPS:-20}"
EPOCHS="${EPOCHS:-1 2 3 4 5}"

RUN_DIR="${OUT_ROOT}/${RUN_NAME}"

for epoch in ${EPOCHS}; do
  policy="${RUN_DIR}/train/policy_epoch_${epoch}.pt"
  if [[ ! -f "${policy}" ]]; then
    echo "missing checkpoint: ${policy}" >&2
    exit 1
  fi
  echo "=== offline postmortem ${RUN_NAME} epoch=${epoch} ==="
  PYTHONUNBUFFERED=1 .venv/bin/python scripts/diagnose_diffusion_order_policy.py \
    --targets "${TARGETS}" \
    --policy "${policy}" \
    --out "${RUN_DIR}/postmortem_epoch_${epoch}" \
    --splits val,test \
    --steps "${EVAL_STEPS}" \
    --batch-size "${BATCH_SIZE}" \
    --entry-cache-dir "${ENTRY_CACHE_DIR}" \
    --pmpnndiff-path "${PMPNNDIFF_PATH}" \
    --device "${DEVICE}" 2>&1 | tee "${RUN_DIR}/postmortem_epoch_${epoch}.log"
done

echo "GNN saved-checkpoint evaluation complete: ${OUT_ROOT}/${RUN_NAME}"
