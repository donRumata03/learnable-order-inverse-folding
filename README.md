# Learnable Order Inverse Folding MVP

This repo contains a small experimental harness for testing decoding-order effects in single-state ProteinMPNN inverse folding.

Implemented scope:

- Hand-crafted residue decoding orders.
- Weighted greedy orders with CMA-ES-compatible search.
- LO-ARM-lite order policy with frozen ProteinMPNN boundary and mock scorer support.
- Cached target features from PDB C-alpha coordinates.
- Cheap sequence and order diagnostics.
- Optional stubs for ESMFold/structure metrics.

Out of scope for this MVP: multistate design, DynamicMPNN, occupancy oracles, and ProteinMPNN fine-tuning.

## Setup

Minimal install for tests:

```bash
pip install numpy pytest
```

Useful extras:

```bash
pip install biopython cmaes torch
```

DSSP/RSA extraction will try Biopython DSSP first, then MDTraj if installed, then fall back to coil secondary structure and RSA=0.5 with a warning.

## ProteinMPNN Integration

The repository does not vendor ProteinMPNN. To use real sampling, patch your local ProteinMPNN `sample()` method with one optional argument:

```python
decoding_order_override=None
```

At the point where ProteinMPNN creates its random decoding order, use the override when present and keep the default path unchanged. The adapter expects either:

- `model.sample(..., decoding_order_override=order)`, or
- `model.sample_with_order(batch, order, ...)`.

Teacher-forced native scoring expects either:

- `model.score_native_with_order(batch, native_seq, order, ...)`, or
- lower-level `init_decode_state()` and `decode_step_logits()` hooks.

If these hooks are missing, the adapter raises a clear `BackendUnavailable` error. The dry-run scripts use mock samplers/scorers so the harness can be tested without weights.

## LO-ARM Reference

The LO-ARM-lite implementation follows the paper-level design of a state-dependent order policy `pi_phi(i | B_t, X)` trained over sequential orders. A current public search found the ICML/OpenReview/arXiv descriptions, but no clearly linked official code repository. If an official repo becomes available, the `order_learning/orders/loarm_policy.py` module is the intended place to align architecture and training details.

## Example Data

Toy data is included:

```bash
python -m order_learning.features.cache_features \
  --targets data/targets_example.csv \
  --split debug \
  --out cache/features
```

## Experiments

Run hand-crafted orders in mock mode:

```bash
python scripts/run_heuristics.py \
  --targets data/targets_example.csv \
  --split debug \
  --orders proteinmpnn_random,easy_first,degree_first,core_first,frontier_core,manual_mixed \
  --num-samples 4 \
  --temperature 0.1 \
  --features-cache cache/features \
  --out results/heuristics_debug \
  --mock
```

Run CMA-ES/search over weighted greedy orders with the mock scorer:

```bash
python scripts/run_cmaes.py \
  --targets data/targets_example.csv \
  --split val \
  --features-cache cache/features \
  --generations 5 \
  --seed 0 \
  --out results/cmaes \
  --mock-scorer
```

Train LO-ARM-lite with the mock scorer:

```bash
python scripts/train_loarm.py \
  --targets data/targets_example.csv \
  --train-split train \
  --val-split val \
  --features-cache cache/features \
  --epochs 2 \
  --samples-per-target 2 \
  --out results/loarm
```

Run the bundled real ProteinMPNN experiment after cloning the official repo into
`external/ProteinMPNN`:

```bash
python scripts/run_real_proteinmpnn_experiment.py \
  --out results/real_proteinmpnn_full \
  --cma-generations 20 \
  --loarm-epochs 80 \
  --loarm-samples-per-target 2 \
  --num-samples 4 \
  --temperature 0.1 \
  --seed 17
```

This uses the patched local `external/ProteinMPNN/protein_mpnn_utils.py`
`sample(..., decoding_order_override=...)` and the official
`vanilla_model_weights/v_48_020.pt` checkpoint.

Aggregate saved samples:

```bash
python scripts/evaluate_samples.py \
  --samples results/heuristics_debug/samples.csv \
  --out results/heuristics_debug/aggregate.csv
```

## Outputs

Generated rows include enough metadata for grouping and replay:

- `target_id`
- `order_name`
- `seed`
- `temperature`
- `sample_id`
- `sequence`
- cheap sequence metrics

Orders and diagnostics are saved separately in `orders.csv`, and sequences are also written as FASTA.
