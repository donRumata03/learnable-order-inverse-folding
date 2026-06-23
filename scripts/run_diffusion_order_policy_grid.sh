#!/usr/bin/env bash
set -euo pipefail

cd /workspace/learnable-order-inverse-folding

BASE_OUT="${1:-results/runpod_diffusion_order_policy_grid3}"
TARGETS="${TARGETS:-experiments/cath43_targets.csv}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-16}"
EPOCHS="${EPOCHS:-3}"
ENTRY_CACHE_DIR="${ENTRY_CACHE_DIR:-cache/pmpnndiff_entries}"

mkdir -p "$BASE_OUT"

run_one() {
  local name="$1"
  local feature_set="$2"
  local loss_type="$3"
  local score_mode="$4"
  local out="$BASE_OUT/$name"
  mkdir -p "$out"
  echo "=== training $name feature_set=$feature_set loss_type=$loss_type score_mode=$score_mode ==="
  PYTHONUNBUFFERED=1 .venv/bin/python scripts/train_diffusion_order_policy.py \
    --targets "$TARGETS" \
    --out "$out/train" \
    --steps 20 \
    --eval-steps 5,10,20 \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --lr 3e-4 \
    --weight-decay 1e-4 \
    --hidden-dim 128 \
    --feature-set "$feature_set" \
    --loss-type "$loss_type" \
    --score-mode "$score_mode" \
    --residual-lambda 0.3 \
    --listwise-tau 0.5 \
    --correctness-alpha 2.0 \
    --rank-beta 0.3 \
    --rank-pairs 16 \
    --eval-splits none \
    --entry-cache-dir "$ENTRY_CACHE_DIR" \
    --device "$DEVICE" \
    2>&1 | tee "$out/train.log"

  for epoch in $(seq 1 "$EPOCHS"); do
    echo "=== offline postmortem $name epoch=$epoch ==="
    PYTHONUNBUFFERED=1 .venv/bin/python scripts/diagnose_diffusion_order_policy.py \
      --targets "$TARGETS" \
      --policy "$out/train/policy_epoch_${epoch}.pt" \
      --out "$out/postmortem_epoch_${epoch}" \
      --splits val,test \
      --steps 5,10,20 \
      --batch-size "$BATCH_SIZE" \
      --paired-dir results/runpod_diffusion_order_policy_full \
      --entry-cache-dir "$ENTRY_CACHE_DIR" \
      --device "$DEVICE" \
      2>&1 | tee "$out/postmortem_epoch_${epoch}.log"
  done
}

run_one "A_listwise_static" "static" "listwise" "residual"
run_one "B_bce_dynamic" "dynamic" "bce" "residual"
run_one "C_listwise_dynamic" "dynamic" "listwise" "residual"

echo "Grid complete: $BASE_OUT"
