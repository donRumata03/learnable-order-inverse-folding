# Diffusion Order-Learning Experiment Report

Date: 2026-06-23.

Repository: `C:\dev\proteins\learnable-order-inverse-folding`.

Scope: this report summarizes the pmpnndiff/diffusion branch experiments run in
this workspace, from reproduction and no-learning baselines through learned MLP
and GNN order policies. Older ProteinMPNN/CMA/LO-ARM experiments are referenced
only as background because the active line here is masked-diffusion order
learning.

## Executive Summary

The central question was whether a learned residue reveal/order policy can beat
plain pmpnndiff `pmax` ordering in final sequence recovery.

Main findings:

- There is real oracle order headroom. Oracle-order rollout, where native CE is
  used only to choose positions and pmpnndiff argmax still chooses amino acids,
  improves final recovery by about `+0.02` to `+0.03`.
- Simple confidence-only/scalar policies do not capture that headroom.
- Dynamic pmpnndiff features and listwise ranking are necessary but not
  sufficient. They give small offline gains, mostly washed out in rollout.
- Hard pmax-disagreement loss moves rankings away from pmax, but in an unsafe
  direction.
- Tiny-overfit showed the objective/features can memorize a safe order on 100
  train proteins. The problem is not representability in principle; it is
  generalization / inductive bias.
- A minimal GNN order head over the existing `E_idx` neighbor graph is the first
  learned head that is safe-positive on full val/test offline metrics.
- GNN rollout gains are statistically detectable on validation but practically
  tiny, and test rollout is near-zero positive / unresolved.

Current best learned rollout result:

| policy | split | steps | pmax recovery | learned recovery | delta recovery | oracle-order delta |
|---|---|---:|---:|---:|---:|---:|
| GNN epoch 1 | val | 20 | 0.5448 | 0.5456 | +0.0008 | +0.0258 |
| GNN epoch 1 | test | 20 | 0.5014 | 0.5015 | +0.0001 | +0.0289 |

Validation paired bootstrap for GNN epoch 1, val/20:

| metric | value |
|---|---:|
| mean target-level delta | +0.000763 |
| 95% bootstrap CI | [+0.000169, +0.001357] |
| paired sign-flip p-value, two-sided | 0.012160 |
| wins / ties / losses | 554 / 460 / 515 |

Interpretation: statistically detectable but practically tiny on validation;
test is not strong enough to claim a meaningful rollout improvement. The honest
claim is that the graph head found a micro-positive signal, not a useful final
method yet.

## Dataset And Hardware

Dataset:

| split | targets |
|---|---:|
| train | 16,699 |
| val | 1,529 |
| test | 1,882 |

Dataset source: CATH 4.3 exported from ProteinInvBench into
`experiments/cath43_targets.csv` and `experiments/cath43_pdbs`.

Hardware used:

- Local early work: RTX 3060 Ti, 8 GiB.
- Main training/profiling: RunPod NVIDIA RTX PRO 6000 Blackwell Server Edition,
  97,887 MiB.

Code paths added/used:

- `order_learning/diffusion/`
- `order_learning/scripts/run_diffusion_nonlearning.py`
- `order_learning/scripts/run_diffusion_oracle_diagnostics.py`
- `order_learning/scripts/run_diffusion_oracle_order_rollout.py`
- `order_learning/scripts/profile_batched_diffusion_pipeline.py`
- `order_learning/scripts/train_diffusion_order_policy.py`
- `order_learning/scripts/diagnose_diffusion_order_policy.py`
- `order_learning/scripts/eval_diffusion_order_policy_rollout.py`
- `order_learning/scripts/sweep_diffusion_order_policy_inference.py`

Verification status:

- Local `py_compile` passed after the current GNN changes.
- `python -m pytest -q tests` passed after the GNN implementation was added:
  `17 passed, 6 warnings`.

## Stage 0: pmpnndiff Reproduction

Goal: verify upstream pmpnndiff could run locally before building order
experiments.

Setup:

- Upstream repo cloned under `external/pmpnndiff`.
- Weights present:
  - `external/pmpnndiff/weights/pmpnn_arm.pt`
  - `external/pmpnndiff/weights/pmpnn_diff.ckpt`
- Dependency fixes:
  - `pytorch_lightning`
  - `torchtyping`
  - `huggingface-hub<1.0`
- Patch:
  - `patches/pmpnndiff_purity_sample_axis.patch`

Reason for patch: upstream `purity_sample` sampled over the residue axis and
returned `[B, 20]`, which later failed when indexed by residue positions.

Reproduction smoke:

```bash
python scripts/run_pmpnndiff_repro_smoke.py \
  --target-id 132l_A \
  --out results/pmpnndiff_repro_smoke \
  --device cuda \
  --stride 20 \
  --max-sample-ratio-per-step 0.20 \
  --prior-weight 2.0
```

Observed:

| target | length | sampler | accuracy | seconds |
|---|---:|---|---:|---:|
| `132l_A` | 129 | `purity_sample` | 0.7132 | 0.2994 |

Conclusion: pmpnndiff was usable as a frozen denoiser backend.

## Stage 1: No-Learning Diffusion Baselines

Goal: benchmark hand-written reveal orders before learning.

Implemented samplers:

- `random`
- `purity`
- `pmax`
- `margin`
- `entropy_low`
- `p2_pmax_stored_remask`
- `p2_pmax_block_probe`

Runner modes:

- `--mock`
- `--denoiser proteinmpnn_fixed`
- `--denoiser pmpnndiff`

The meaningful runs used `--denoiser pmpnndiff`.

### Debug Smoke

Artifact:

- `results/diffusion_nonlearning_pmpnndiff_smoke/report.md`

Observed on 3-target debug subset:

| sampler | steps | test recovery | val recovery | train recovery |
|---|---:|---:|---:|---:|
| `pmax` | 5 | 0.5582 | 0.5169 | 0.6024 |
| `pmax` | 10 | 0.5548 | 0.5281 | 0.6024 |
| `margin` | 5 | 0.5445 | 0.5506 | 0.5933 |
| `entropy_low` | 5 | 0.5479 | 0.5393 | 0.6208 |
| `p2_pmax_stored_remask` | 5 | 0.5582 | 0.5169 | 0.6024 |
| `random` | 5 | 0.5274 | 0.5393 | 0.5887 |

### CATH50 Real-Scale No-Learning

Artifacts:

- `results/diffusion_nonlearning_pmpnndiff_cath50_real_scale_report.md`
- `results/diffusion_nonlearning_pmpnndiff_cath50_s5_s10/analysis_report.md`
- `results/diffusion_nonlearning_pmpnndiff_cath50_s20/analysis_report.md`

Scope:

- 50 targets per CATH split.
- 2 samples per target.
- 7 samplers.
- Steps 5, 10, 20.
- 6,300 sample rows.
- 73,500 trajectory rows.

Local RTX 3060 Ti runtime:

| run | wall time | end GPU | end memory | end power |
|---|---:|---:|---:|---:|
| steps 5,10 | 165.15s | 67% | 1563 / 8192 MiB | 166.44 W |
| steps 20 | 198.80s | 68% | 1578 / 8192 MiB | 162.53 W |

Held-out test recovery:

| sampler | steps 5 | steps 10 | steps 20 |
|---|---:|---:|---:|
| `pmax` | 0.4583 | 0.4562 | 0.4564 |
| `margin` | 0.4512 | 0.4581 | 0.4572 |
| `purity` | 0.4531 | 0.4555 | 0.4571 |
| `p2_pmax_stored_remask` | 0.4569 | 0.4564 | 0.4553 |
| `p2_pmax_block_probe` | 0.4576 | 0.4559 | 0.4557 |
| `entropy_low` | 0.4576 | 0.4549 | 0.4547 |
| `random` | 0.4511 | 0.4504 | 0.4536 |

Conclusion:

- `pmax` is the best default no-learning policy.
- `margin` can slightly beat pmax on test at 10/20 steps, but not robustly on
  validation.
- Remasking variants did not improve held-out recovery over `pmax`.

## Stage 2: Oracle Diagnostics

Goal: check whether better ordering is actually useful before training a policy.

### Oracle Add-Order Diagnostics

Artifact:

- `results/diffusion_oracle_diagnostics_val200/report.md`

Scope:

- 200 validation targets.
- Frozen pmpnndiff denoiser.
- pmax rollout states.
- Steps 5, 10, 20.

Oracle add-order gap on pmax rollout states:

| steps | states | pmax correct | oracle correct | delta correct | delta native NLL |
|---:|---:|---:|---:|---:|---:|
| 5 | 1000 | 0.5352 | 0.6903 | +0.1552 | +0.4166 |
| 10 | 2000 | 0.5350 | 0.7633 | +0.2284 | +0.5652 |
| 20 | 4000 | 0.5339 | 0.8269 | +0.2930 | +0.6693 |

Pmax-failure prediction:

| score | eval AUC |
|---|---:|
| `log_pmax` | 0.7788 |
| scalar classifier | 0.7795 |

Optimistic oracle remask/refill upper bound:

| steps | replacement success | immediate recovery delta |
|---:|---:|---:|
| 5 | 0.3423 | +0.0156 |
| 10 | 0.2922 | +0.0134 |
| 20 | 0.2890 | +0.0131 |

Conclusion:

- Oracle order labels contain strong local signal.
- Scalar confidence features alone are basically pmax.
- Learned remasking was not the best next first move.

### Oracle-Order Full Rollout

Artifact:

- `results/diffusion_oracle_order_rollout_val200/report.md`

Definition:

- Oracle sees native CE only to choose positions.
- Tokens are still pmpnndiff argmax predictions.

Final generated recovery:

| steps | pmax recovery | oracle-order recovery | delta | oracle win fraction |
|---:|---:|---:|---:|---:|
| 5 | 0.5331 | 0.5523 | +0.0191 | 0.7850 |
| 10 | 0.5327 | 0.5544 | +0.0216 | 0.7750 |
| 20 | 0.5314 | 0.5561 | +0.0246 | 0.8350 |

Conclusion:

- Order matters for final recovery.
- The learnable-order branch is scientifically justified.
- The target headroom is roughly `+0.02` to `+0.03` recovery.

## Stage 3: Profiling And Batching

Goal: make full-scale runs feasible.

### Local Single-Target Profile

Artifact:

- `results/diffusion_pipeline_profile_val50/report.md`

Phase profile:

| phase | wall % | CPU % | mean wall |
|---|---:|---:|---:|
| `denoiser_predict_proba` | 59.9 | 70.3 | 3.64 ms/call |
| `backend_load` | 31.2 | 19.1 | 7.20 s once |
| `target_make_denoiser_encode` | 3.9 | 5.2 | 18.07 ms/target |
| `policy_numpy_update` | 2.7 | 3.4 | 0.18 ms/call |
| `target_featurize_pdb` | 1.7 | 1.1 | 7.99 ms/target |

Steady state excluding model load: about `0.324s/target`.

Conclusion:

- The bottleneck was denoiser forward/synchronization, not Python top-k.
- A stronger GPU alone would not help enough without batching.

### Local Batched Prototype

Artifact:

- `results/diffusion_batched_profile_val50/report.md`

Batch sweep on RTX 3060 Ti:

| batch size | seconds / target | targets / s |
|---:|---:|---:|
| 1 | 0.3188 | 3.14 |
| 2 | 0.2238 | 4.47 |
| 4 | 0.1968 | 5.08 |
| 8 | 0.1776 | 5.63 |
| 16 | 0.1788 | 5.59 |
| 32 | 0.2243 | 4.46 |

Conclusion: batching gives about `1.8x` on local GPU; length buckets matter.

### RunPod Batched Profile

Artifacts:

- `results/runpod_batched_profile_summary.md`
- `results/runpod_batched_profile_val50/report.md`
- `results/runpod_batched_profile_val200/report.md`

RunPod batch sweep, 200 validation targets:

| batch size | seconds / target | targets / s |
|---:|---:|---:|
| 8 | 0.0364 | 27.46 |
| 16 | 0.0323 | 30.96 |
| 32 | 0.0327 | 30.61 |

Conclusion:

- Best pod strategy is `B=16`, with `B=32` essentially tied.
- Full CATH pmax-vs-oracle rollout estimate: about `10.8 min` rollout compute
  only, about `31.9 min` including PDB parsing from `/workspace`.
- Avoid naive extraction of many small PDB files for production; cache/packing is
  important.

## Stage 4: First Full Learned MLP Policy

Goal: train a first learned order policy on full CATH train.

Artifact:

- `results/runpod_diffusion_order_policy_full/report.md`

Model:

- Per-residue MLP.
- Static pmpnndiff encoder/backbone state.
- Frozen pmpnndiff denoiser.
- Oracle order labels on pmax rollout states.
- Tokens remain pmpnndiff argmax.

Run scope:

| item | value |
|---|---:|
| train targets | 16,699 |
| val targets | 1,529 |
| test targets | 1,882 |
| batch size | 16 |
| epochs | 3 |
| total wall time | 1783.5 s / 29.7 min |

Training loss:

| epoch | loss | positive fraction | examples |
|---:|---:|---:|---:|
| 1 | 0.672816 | 0.0949 | 37,562,394 |
| 2 | 0.649494 | 0.0949 | 37,562,394 |
| 3 | 0.643506 | 0.0949 | 37,562,394 |

Final rollout recovery:

| split | steps | pmax | learned | learned delta | oracle-order | oracle delta |
|---|---:|---:|---:|---:|---:|---:|
| val | 5 | 0.5474 | 0.5472 | -0.0001 | 0.5668 | +0.0195 |
| val | 10 | 0.5458 | 0.5456 | -0.0002 | 0.5694 | +0.0236 |
| val | 20 | 0.5448 | 0.5450 | +0.0002 | 0.5706 | +0.0258 |
| test | 5 | 0.5040 | 0.5040 | -0.0000 | 0.5262 | +0.0222 |
| test | 10 | 0.5022 | 0.5024 | +0.0002 | 0.5286 | +0.0265 |
| test | 20 | 0.5014 | 0.5013 | -0.0001 | 0.5303 | +0.0289 |

Conclusion:

- Loss decreases, but final recovery is flat.
- The simple static MLP did not extract oracle-order headroom.

## Stage 5: Offline Postmortem Of First MLP

Artifact:

- `results/runpod_diffusion_order_policy_postmortem/report.md`

Question: did the policy fail during rollout due to distribution shift, or did
it already fail on the same pmax states?

Offline ranking at 20 steps:

| split | learned oracle recall | pmax oracle recall | learned correct | pmax correct | corr(learned, logpmax) |
|---|---:|---:|---:|---:|---:|
| val | 0.5930 | 0.6502 | 0.5537 | 0.5583 | 0.8730 |
| test | 0.5842 | 0.6378 | 0.5437 | 0.5485 | 0.8585 |

Conclusion:

- The learned policy failed before rollout.
- It did not beat pmax on oracle top-k recall or selected correctness.
- It selected a pmax-like but worse ranking.

## Stage 6: Cached 3-Run Grid

Goal: test dynamic features and listwise ranking.

Artifact:

- `results/runpod_diffusion_order_policy_grid3_cached/analysis_report.md`

Runs:

| run | features | loss | score |
|---|---|---|---|
| A_listwise_static | scalar + static encoder state | listwise + pairwise | residual over `log_pmax` |
| B_bce_dynamic | scalar + static + logits20 + decoder hidden | BCE | residual over `log_pmax` |
| C_listwise_dynamic | scalar + static + logits20 + decoder hidden | listwise + pairwise | residual over `log_pmax` |

Runtime:

| metric | value |
|---|---:|
| wall time | 92.75 min |
| GPU util mean / max | 43.19% / 88.00% |
| memory max | 93,463 MiB |
| train cache size | 482 MiB |

Best offline result: C_listwise_dynamic, epoch 3, 20 steps.

| split | delta oracle recall | delta selected correct | delta selected CE |
|---|---:|---:|---:|
| val | +0.0022 | +0.0022 | -0.0140 |
| test | +0.0018 | +0.0015 | -0.0139 |

Decision:

- Did not pass launch gate (`+0.005` oracle recall or `+0.003` selected
  correct).
- BCE dynamic collapsed to pmax.
- Listwise dynamic was the best MLP direction but too weak.

### Grid 3 Calibration Rollout

Artifact:

- `results/runpod_diffusion_order_policy_grid3_c_epoch3_rollout_calibration.md`

| split | steps | learned recovery delta | oracle recovery delta |
|---|---:|---:|---:|
| val | 5 | +0.0002 | +0.0195 |
| val | 10 | -0.0002 | +0.0236 |
| val | 20 | +0.0003 | +0.0258 |
| test | 5 | +0.0003 | +0.0222 |
| test | 10 | +0.0002 | +0.0265 |
| test | 20 | +0.0002 | +0.0289 |

Conclusion: small offline selected-correct gains mostly wash out in rollout.

## Stage 7: Correction-Focused Grid 2

Goal: force the policy to correct pmax instead of copying it.

Artifact:

- `results/runpod_diffusion_order_policy_grid2_correction/analysis_report.md`

Runs:

| run | change |
|---|---|
| C0 | old dynamic/listwise objective, alpha 2, lambda 1.0 |
| C1 | stronger correctness utility, alpha 4, lambda 1.0 |
| C2 | pmax/oracle hard-disagreement loss |
| C3 | alpha 4 + hard-disagreement |

Main result:

- C0/C1 improved selected correctness, but lost about `0.04` oracle recall.
- C2/C3 moved away from pmax but selected worse residues.
- No run was safe.

Representative C1 full postmortem at 20 steps:

| split | delta selected correct | delta oracle recall |
|---|---:|---:|
| train | +0.0049 | -0.0427 |
| val | +0.0036 | -0.0436 |

Conclusion:

- Not classic train/validation overfit.
- The unsafe tradeoff appears on train too.
- The objective/inductive bias was wrong, not merely insufficient data.

### C1 Short Rollout

Artifact:

- `results/runpod_diffusion_order_policy_grid2_c1_epoch3_rollout_s20_calibration.md`

| split | learned recovery delta | oracle recovery delta |
|---|---:|---:|
| val | +0.0005 | +0.0258 |
| test | +0.0003 | +0.0289 |

Conclusion: positive but still tiny relative to oracle-order headroom.

### Constrained Inference Sweep

Artifact:

- `results/runpod_diffusion_order_policy_inference_sweep_c0_c1_s20_report.md`

Variants:

- soft blend with pmax,
- pmax candidate pool,
- rank clamp.

Conclusion:

- No constrained variant passed the safe gate.
- Even soft blend alpha 0.1 lost about `0.018-0.019` oracle recall for only
  about `+0.001` selected correctness.
- Pmax-constrained inference did not rescue C0/C1 scores.

## Stage 8: Tiny-Overfit Diagnostics

Goal: test whether the policy can overfit a small set safely.

Artifact:

- `results/runpod_diffusion_tiny_overfit_mlp/analysis_report.md`

Setup:

- Train tiny: first 100 CATH train targets.
- Overfit metrics: same train100 targets.
- Sanity eval: separate val100.
- Steps: 20.
- Epochs: 30.
- Dynamic features.
- Correctness-aware listwise utility.
- No hard-disagreement.

Runs:

| run | hidden | layers | alpha | lambda |
|---|---:|---:|---:|---:|
| `mlp_current_h128_l2_a2_lam05` | 128 | 2 | 2 | 0.5 |
| `mlp_big_h512_l3_a2_lam05` | 512 | 3 | 2 | 0.5 |
| `mlp_big_h512_l3_a4_lam05` | 512 | 3 | 4 | 0.5 |

Best train-overfit rows:

| run | epoch | train dCorrect | train dOracleRecall | val dCorrect | val dOracleRecall |
|---|---:|---:|---:|---:|---:|
| current MLP | 30 | +0.1169 | +0.0802 | -0.0076 | -0.0334 |
| big alpha2 | 30 | +0.1065 | +0.0653 | -0.0083 | -0.0308 |
| big alpha4 | 30 | +0.1064 | +0.0697 | -0.0070 | -0.0255 |

Conclusion:

- This is not an inability-to-fit problem.
- Dynamic features + correctness-aware listwise objective can memorize a safe
  order on 100 proteins.
- The problem is generalization / sample efficiency / inductive bias.
- This justified trying a graph head.

## Stage 9: Full-Train GNN Order Head

Goal: test whether contact-neighborhood inductive bias improves generalization.

Artifacts:

- `results/runpod_diffusion_order_policy_gnn_full/analysis_report.md`
- `results/runpod_diffusion_order_policy_gnn_full/gnn_epoch_metrics.csv`

Model:

- Dynamic pmpnndiff features.
- Existing pmpnndiff/ProteinMPNN `E_idx` neighbor graph.
- 2 message-passing layers.
- Hidden dim 64.
- Dropout 0.1.
- Listwise loss.
- No hard-disagreement.
- Score: `log_pmax + 0.5 * tanh(GNN(features, E_idx))`.

Training:

| epoch | train loss | seconds |
|---:|---:|---:|
| 1 | 4.142141 | 478.4 |
| 2 | 4.133617 | 458.6 |
| 3 | 4.131249 | 480.7 |
| 4 | 4.129545 | 479.9 |
| 5 | 4.128021 | 480.2 |

Run was stopped after epoch 5 at user request. Epoch 6 started but no checkpoint
was written.

Offline val/test at 20 steps:

| epoch | val dCorrect | val dOracleRecall | test dCorrect | test dOracleRecall |
|---:|---:|---:|---:|---:|
| 1 | +0.0016 | +0.0030 | +0.0013 | +0.0024 |
| 2 | +0.0019 | +0.0023 | +0.0017 | +0.0016 |
| 3 | +0.0020 | +0.0017 | +0.0017 | +0.0006 |
| 4 | +0.0023 | +0.0022 | +0.0017 | +0.0008 |
| 5 | +0.0023 | +0.0023 | +0.0022 | +0.0016 |

Conclusion:

- First learned head that is safe-positive on full val and full test offline
  metrics across epochs.
- Still below stronger rollout-launch gate:
  - selected correct `+0.003`,
  - oracle recall `+0.005`.

### GNN Rollout Calibration

Artifacts:

- `results/runpod_diffusion_order_policy_gnn_epoch1_rollout_val_s20/analysis_report.md`
- `results/runpod_diffusion_order_policy_gnn_epoch1_rollout_test_s20/analysis_report.md`
- `results/runpod_diffusion_order_policy_gnn_epoch5_rollout_val_s20/analysis_report.md`

Rollout recovery:

| checkpoint | split | steps | pmax recovery | learned recovery | delta recovery | oracle-order delta |
|---|---|---:|---:|---:|---:|---:|
| epoch 1 | val | 20 | 0.5448 | 0.5456 | +0.0008 | +0.0258 |
| epoch 5 | val | 20 | 0.5448 | 0.5453 | +0.0005 | +0.0258 |
| epoch 1 | test | 20 | 0.5014 | 0.5015 | +0.0001 | +0.0289 |

Native NLL deltas:

| checkpoint | split | delta native NLL |
|---|---|---:|
| epoch 1 | val | +0.0015 |
| epoch 5 | val | +0.0013 |
| epoch 1 | test | +0.0007 |

Val epoch 1 paired bootstrap:

| metric | value |
|---|---:|
| targets | 1,529 |
| mean target-level delta | +0.000763 |
| 95% bootstrap CI | [+0.000169, +0.001357] |
| paired sign-flip p-value, two-sided | 0.012160 |
| paired sign-flip p-value, greater | 0.006035 |
| wins / ties / losses | 554 / 460 / 515 |

Decision:

- Val/20: statistically detectable but practically tiny.
- Test/20: technically positive but near zero (`+0.00009`), so unresolved.
- Do not claim a meaningful final test rollout gain.
- Do claim a safe-positive graph-policy signal that survives validation rollout
  at micro scale.

## Cross-Experiment Comparison

### Oracle Headroom Versus Learned Recovery

| method | split | steps | learned delta recovery | oracle-order delta |
|---|---|---:|---:|---:|
| first static MLP | val | 20 | +0.0002 | +0.0258 |
| grid3 C dynamic listwise | val | 20 | +0.0003 | +0.0258 |
| grid2 C1 alpha4 | val | 20 | +0.0005 | +0.0258 |
| GNN epoch 5 | val | 20 | +0.0005 | +0.0258 |
| GNN epoch 1 | val | 20 | +0.0008 | +0.0258 |
| GNN epoch 1 | test | 20 | +0.0001 | +0.0289 |

The learned methods consistently capture only a tiny fraction of oracle-order
headroom.

### Offline Metrics Versus Rollout

| method | offline status | rollout status |
|---|---|---|
| static MLP | worse than pmax offline | flat rollout |
| grid3 dynamic listwise | small safe-ish offline gain | tiny rollout gain |
| grid2 correction | selected-correct gain but unsafe oracle recall | tiny rollout gain for C1 |
| tiny MLP overfit | large safe train gain, failed val100 | no rollout |
| GNN | safe-positive full val/test offline | tiny val gain, test unresolved |

Conclusion: offline selected-correct gain is useful but not sufficient. Oracle
recall, early stopping, and direct rollout calibration all matter.

## What Can Be Claimed

Supported claims:

- Oracle order has large final-recovery headroom.
- pmax is a very strong no-learning baseline.
- Scalar confidence-only features are not enough.
- Dynamic listwise objectives improve offline selected CE and selected
  correctness, but usually translate into tiny rollout gains.
- Hard-disagreement training is unsafe in the current form.
- Tiny-overfit proves the signal is representable.
- GNN contact-neighborhood inductive bias improves offline generalization.
- GNN epoch 1 val/20 rollout is statistically detectable but practically tiny.

Unsupported or overstrong claims:

- Do not claim the learned policy materially improves inverse folding quality.
- Do not claim a meaningful held-out test rollout improvement from GNN.
- Do not claim the oracle gap is solved.
- Do not claim longer MLP training is likely to fix the problem; evidence points
  to objective/inductive-bias and rollout conversion.

## Current Best Scientific Interpretation

The project has narrowed the failure mode substantially.

The problem is not that ordering is irrelevant. Oracle-order rollout improves
recovery by `+0.02` to `+0.03`.

The problem is not that local labels are impossible to fit. Tiny-overfit shows
MLPs can memorize safe order on train100.

The problem is that generalizable learned policies only pick up a very small
and fragile part of the order signal. The GNN head is the best evidence so far
that graph/contact inductive bias helps, but it remains far below practical
significance.

The most accurate current one-line conclusion:

> We found a statistically detectable graph-policy ordering signal on
> validation, but the final recovery gain is microscopic and does not yet
> generalize into a meaningful test rollout improvement.

## Recommended Next Experiments

Recommended only if continuing the learned-order branch:

1. Small GNN grid around the successful config:
   - `lambda`: 0.3, 0.5, 0.7, 1.0
   - `alpha`: 2, 4
   - hidden: 64, 96
   - dropout: 0.0, 0.1, 0.2
   - select by a combined safe score using oracle recall and selected correct.
2. Evaluate offline every epoch and stop early. Epoch 1 had better rollout than
   epoch 5 despite lower selected-correct, so do not select by selected-correct
   alone.
3. Run rollout calibration only for checkpoints that are safe-positive offline
   and either:
   - improve oracle recall meaningfully, or
   - pass selected-correct threshold without oracle-recall loss.
4. If a GNN config cannot exceed about `+0.001` to `+0.002` rollout recovery on
   both val and test, write the branch up as a negative-but-informative result.

Do not spend compute on:

- more hard-disagreement loss in the current form,
- bigger per-residue MLPs without graph bias,
- full rollout grids before offline gates pass.

## Artifact Index

Core reports:

- `results/diffusion_nonlearning_pmpnndiff_cath50_real_scale_report.md`
- `results/diffusion_oracle_diagnostics_val200/report.md`
- `results/diffusion_oracle_order_rollout_val200/report.md`
- `results/diffusion_pipeline_profile_val50/report.md`
- `results/runpod_batched_profile_summary.md`
- `results/runpod_diffusion_order_policy_full/report.md`
- `results/runpod_diffusion_order_policy_postmortem/report.md`
- `results/runpod_diffusion_order_policy_grid3_cached/analysis_report.md`
- `results/runpod_diffusion_order_policy_grid3_c_epoch3_rollout_calibration.md`
- `results/runpod_diffusion_order_policy_grid2_correction/analysis_report.md`
- `results/runpod_diffusion_order_policy_grid2_c1_epoch3_rollout_s20_calibration.md`
- `results/runpod_diffusion_order_policy_grid2_train_postmortem_s20/analysis_report.md`
- `results/runpod_diffusion_order_policy_inference_sweep_c0_c1_s20_report.md`
- `results/runpod_diffusion_tiny_overfit_mlp/analysis_report.md`
- `results/runpod_diffusion_order_policy_gnn_full/analysis_report.md`
- `results/runpod_diffusion_order_policy_gnn_epoch1_rollout_val_s20/analysis_report.md`
- `results/runpod_diffusion_order_policy_gnn_epoch1_rollout_val_s20/paired_bootstrap_val_s20.md`
- `results/runpod_diffusion_order_policy_gnn_epoch1_rollout_test_s20/analysis_report.md`
- `results/runpod_diffusion_order_policy_gnn_epoch5_rollout_val_s20/analysis_report.md`

Important scripts:

- `scripts/run_diffusion_nonlearning.py`
- `scripts/run_diffusion_oracle_diagnostics.py`
- `scripts/run_diffusion_oracle_order_rollout.py`
- `scripts/profile_batched_diffusion_pipeline.py`
- `scripts/train_diffusion_order_policy.py`
- `scripts/diagnose_diffusion_order_policy.py`
- `scripts/eval_diffusion_order_policy_rollout.py`
- `scripts/sweep_diffusion_order_policy_inference.py`
- `scripts/run_diffusion_order_policy_grid.sh`
- `scripts/run_diffusion_order_policy_grid2.sh`
- `scripts/run_diffusion_tiny_overfit_mlp.sh`
- `scripts/run_diffusion_order_policy_gnn_full.sh`
- `scripts/eval_saved_diffusion_order_policy_gnn_full.sh`

## Final Status

The diffusion learned-order branch is not a practical win yet.

It is, however, now well characterized:

- oracle headroom exists;
- no-learning pmax is strong;
- MLPs either copy pmax or overfit/learn unsafe corrections;
- GNN improves offline generalization and produces a tiny statistically
  detectable validation rollout gain;
- test rollout remains effectively unresolved.

The next decision is strategic: either run a very small targeted GNN grid to see
whether the micro-signal can be amplified, or stop and write this as a careful
negative result with a small positive graph-policy diagnostic.
