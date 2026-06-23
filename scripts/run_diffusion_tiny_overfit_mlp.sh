#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${1:-results/runpod_diffusion_tiny_overfit_mlp}"
TARGETS="${TARGETS:-experiments/cath43_targets.csv}"
ENTRY_CACHE_DIR="${ENTRY_CACHE_DIR:-cache/pmpnndiff_tiny_overfit_entries}"
PMPNNDIFF_PATH="${PMPNNDIFF_PATH:-external/pmpnndiff}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EPOCHS="${EPOCHS:-30}"
STEPS="${STEPS:-20}"
DIAG_EPOCHS="${DIAG_EPOCHS:-1,5,10,20,30}"
MAX_TRAIN_TARGETS="${MAX_TRAIN_TARGETS:-100}"
MAX_EVAL_TARGETS="${MAX_EVAL_TARGETS:-100}"

mkdir -p "${OUT_ROOT}"

run_one() {
  local name="$1"
  local hidden_dim="$2"
  local mlp_layers="$3"
  local correctness_alpha="$4"
  local residual_lambda="$5"
  local run_dir="${OUT_ROOT}/${name}"

  mkdir -p "${run_dir}"
  echo "=== ${name}: hidden=${hidden_dim} layers=${mlp_layers} alpha=${correctness_alpha} lambda=${residual_lambda} ==="

  PYTHONUNBUFFERED=1 .venv/bin/python scripts/train_diffusion_order_policy.py \
    --targets "${TARGETS}" \
    --out "${run_dir}/train" \
    --steps "${STEPS}" \
    --eval-steps "${STEPS}" \
    --batch-size "${BATCH_SIZE}" \
    --epochs "${EPOCHS}" \
    --lr 3e-4 \
    --weight-decay 0.0 \
    --hidden-dim "${hidden_dim}" \
    --mlp-layers "${mlp_layers}" \
    --dropout 0.0 \
    --feature-set dynamic \
    --loss-type listwise \
    --score-mode residual \
    --residual-lambda "${residual_lambda}" \
    --listwise-tau 0.5 \
    --correctness-alpha "${correctness_alpha}" \
    --rank-beta 0.3 \
    --rank-pairs 16 \
    --disagree-beta 0.0 \
    --delta-l2 0.0 \
    --max-train-targets "${MAX_TRAIN_TARGETS}" \
    --eval-splits none \
    --entry-cache-dir "${ENTRY_CACHE_DIR}" \
    --pmpnndiff-path "${PMPNNDIFF_PATH}" \
    --device "${DEVICE}" 2>&1 | tee "${run_dir}/train.log"

  IFS=',' read -ra epochs <<< "${DIAG_EPOCHS}"
  for epoch in "${epochs[@]}"; do
    echo "=== postmortem ${name} epoch=${epoch} ==="
    PYTHONUNBUFFERED=1 .venv/bin/python scripts/diagnose_diffusion_order_policy.py \
      --targets "${TARGETS}" \
      --policy "${run_dir}/train/policy_epoch_${epoch}.pt" \
      --out "${run_dir}/postmortem_epoch_${epoch}" \
      --splits train,val \
      --steps "${STEPS}" \
      --batch-size "${BATCH_SIZE}" \
      --max-targets-per-split "${MAX_EVAL_TARGETS}" \
      --entry-cache-dir "${ENTRY_CACHE_DIR}" \
      --pmpnndiff-path "${PMPNNDIFF_PATH}" \
      --device "${DEVICE}" 2>&1 | tee "${run_dir}/postmortem_epoch_${epoch}.log"
  done
}

run_one "mlp_current_h128_l2_a2_lam05" "128" "2" "2.0" "0.5"
run_one "mlp_big_h512_l3_a2_lam05" "512" "3" "2.0" "0.5"
run_one "mlp_big_h512_l3_a4_lam05" "512" "3" "4.0" "0.5"

echo "Tiny-overfit MLP runs complete: ${OUT_ROOT}"
