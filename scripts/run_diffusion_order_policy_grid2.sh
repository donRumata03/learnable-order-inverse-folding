#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${1:-results/runpod_diffusion_order_policy_grid2_correction}"
TARGETS="${TARGETS:-experiments/cath43_targets.csv}"
ENTRY_CACHE_DIR="${ENTRY_CACHE_DIR:-cache/pmpnndiff_entries_grid3}"
PMPNNDIFF_PATH="${PMPNNDIFF_PATH:-external/pmpnndiff}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-16}"
EPOCHS="${EPOCHS:-3}"
STEPS="${STEPS:-20}"
EVAL_STEPS="${EVAL_STEPS:-5,10,20}"
RESIDUAL_LAMBDA="${RESIDUAL_LAMBDA:-1.0}"
LISTWISE_TAU="${LISTWISE_TAU:-0.5}"
RANK_BETA="${RANK_BETA:-0.3}"
RANK_PAIRS="${RANK_PAIRS:-16}"
DELTA_L2="${DELTA_L2:-0.001}"

mkdir -p "${OUT_ROOT}"

run_one() {
  local name="$1"
  local correctness_alpha="$2"
  local disagree_beta="$3"
  local run_dir="${OUT_ROOT}/${name}"

  mkdir -p "${run_dir}"
  echo "=== ${name}: alpha=${correctness_alpha} disagree_beta=${disagree_beta} lambda=${RESIDUAL_LAMBDA} ==="

  PYTHONPATH=. python scripts/train_diffusion_order_policy.py \
    --targets "${TARGETS}" \
    --out "${run_dir}/train" \
    --steps "${STEPS}" \
    --eval-steps "${EVAL_STEPS}" \
    --batch-size "${BATCH_SIZE}" \
    --epochs "${EPOCHS}" \
    --feature-set dynamic \
    --loss-type listwise \
    --score-mode residual \
    --residual-lambda "${RESIDUAL_LAMBDA}" \
    --listwise-tau "${LISTWISE_TAU}" \
    --correctness-alpha "${correctness_alpha}" \
    --rank-beta "${RANK_BETA}" \
    --rank-pairs "${RANK_PAIRS}" \
    --disagree-beta "${disagree_beta}" \
    --delta-l2 "${DELTA_L2}" \
    --eval-splits none \
    --entry-cache-dir "${ENTRY_CACHE_DIR}" \
    --pmpnndiff-path "${PMPNNDIFF_PATH}" \
    --device "${DEVICE}" 2>&1 | tee "${run_dir}/train.log"

  for epoch in $(seq 1 "${EPOCHS}"); do
    PYTHONPATH=. python scripts/diagnose_diffusion_order_policy.py \
      --targets "${TARGETS}" \
      --policy "${run_dir}/train/policy_epoch_${epoch}.pt" \
      --out "${run_dir}/postmortem_epoch_${epoch}" \
      --splits val,test \
      --steps "${EVAL_STEPS}" \
      --batch-size "${BATCH_SIZE}" \
      --entry-cache-dir "${ENTRY_CACHE_DIR}" \
      --pmpnndiff-path "${PMPNNDIFF_PATH}" \
      --device "${DEVICE}" 2>&1 | tee "${run_dir}/postmortem_epoch_${epoch}.log"
  done
}

run_one "C0_old_objective_lambda1" "2.0" "0.0"
run_one "C1_correctness_alpha4" "4.0" "0.0"
run_one "C2_disagreement_alpha2" "2.0" "1.0"
run_one "C3_correctness_alpha4_disagreement" "4.0" "1.0"

echo "Grid 2 complete: ${OUT_ROOT}"
