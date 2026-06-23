# Learnable Order Inverse Folding

This repository is an experimental harness for testing whether residue decoding
order matters in single-state ProteinMPNN inverse folding.

The implementation keeps ProteinMPNN frozen. It adds adapters and scripts for:

- hand-crafted residue decoding orders;
- weighted greedy orders and CMA-ES search over order features;
- LO-ARM-lite order policies;
- cached PDB/CATH/RCSB features;
- real ProteinMPNN teacher-forced native NLL scoring with decoding-order override;
- cheap sequence/order diagnostics and optional structure-evaluation stubs.

Out of scope here: multistate design, DynamicMPNN, occupancy oracles, and
ProteinMPNN fine-tuning.

## Diffusion Track Progress

`DIFFUSION_EXPERIMENT_PLAN.md` is now being executed as a pmpnndiff-centered
track. The previous ProteinMPNN order-learning results are kept as context
below, but the active next work is:

1. reproduce upstream pmpnndiff purity sampling;
2. run no-learning masked-diffusion order baselines;
3. add P2-style remasking before any learned policy head.

For the full chronological report of the diffusion experiments, including
learned MLP/GNN runs, rollout calibration, bootstrap statistics, and current
claims/limitations, start here:

- `results/diffusion_experiment_full_report.md`

### Reproduction Smoke

The upstream pmpnndiff repo was cloned locally under the ignored path:

```text
external/pmpnndiff
```

Pretrained upstream weights are present there:

```text
external/pmpnndiff/weights/pmpnn_arm.pt
external/pmpnndiff/weights/pmpnn_diff.ckpt
```

Two dependency fixes were needed for the local Python environment:

- `pytorch_lightning`
- `torchtyping`
- `huggingface-hub<1.0`

The cloned upstream `purity_sample` implementation also needed an axis fix:

```text
patches/pmpnndiff_purity_sample_axis.patch
```

Without that patch, `Categorical` samples over the residue axis and returns a
`[B, 20]` tensor, which later fails when indexed by residue positions.

Reproduce the current one-target smoke:

```bash
python scripts/run_pmpnndiff_repro_smoke.py \
  --target-id 132l_A \
  --out results/pmpnndiff_repro_smoke \
  --device cuda \
  --stride 20 \
  --max-sample-ratio-per-step 0.20 \
  --prior-weight 2.0
```

Observed local CUDA smoke on `132l_A`:

| target | length | sampler | accuracy | seconds |
|---|---:|---|---:|---:|
| `132l_A` | 129 | `purity_sample` | 0.7132 | 0.2994 |

The smoke writes:

- `results/pmpnndiff_repro_smoke/input.jsonl`
- `results/pmpnndiff_repro_smoke/summary_cuda.json`

### Non-Learning Baselines

Stage 1 mechanics are implemented in:

- `order_learning/diffusion/non_learning.py`
- `order_learning/scripts/run_diffusion_nonlearning.py`
- `scripts/run_diffusion_nonlearning.py`

Available samplers:

- `random`
- `purity`
- `pmax`
- `margin`
- `entropy_low`
- `p2_pmax_stored_remask`
- `p2_pmax_block_probe`

The non-learning runner has three modes:

- `--mock`: synthetic native-biased probabilities for fast plumbing tests.
- `--denoiser proteinmpnn_fixed`: fixed ProteinMPNN backbone-only probabilities
  from the existing frozen ProteinMPNN backend.
- `--denoiser pmpnndiff`: upstream pmpnndiff masked-state logits at every
  sampler step.

The active Stage 1 smoke now uses true pmpnndiff masked-state logits. The fixed
ProteinMPNN probability mode remains useful only as a cheap scaffold/debug path.

Run the current pmpnndiff-backed CUDA smoke:

```bash
python scripts/run_diffusion_nonlearning.py \
  --targets experiments/cath43_debug_targets.csv \
  --out results/diffusion_nonlearning_pmpnndiff_smoke \
  --denoiser pmpnndiff \
  --max-per-split 1 \
  --samplers random,purity,pmax,margin,entropy_low,p2_pmax_stored_remask \
  --steps 5,10 \
  --samples-per-target 2 \
  --seed 32 \
  --device cuda \
  --purity-prior-weight 2.0
```

This writes:

- `sample_metrics.csv`
- `trajectory.csv`
- `summary.json`
- `gpu_utilization.json`
- `report.md`

GPU snapshot for that run on the local RTX 3060 Ti:

| point | GPU util | mem util | memory | power |
|---|---:|---:|---:|---:|
| start | 10% | 6% | 1035 / 8192 MiB | 19.43 W |
| end | 30% | 15% | 1393 / 8192 MiB | 117.23 W |

The stored-remask sampler did fire in the smoke, for example `12as_A` at
5 steps remasked 3 positions on step 2 and 6 positions on step 3.

Observed pmpnndiff smoke highlights on the 3-target debug subset:

| sampler | steps | test recovery | val recovery | train recovery |
|---|---:|---:|---:|---:|
| `pmax` | 5 | 0.5582 | 0.5169 | 0.6024 |
| `pmax` | 10 | 0.5548 | 0.5281 | 0.6024 |
| `margin` | 5 | 0.5445 | 0.5506 | 0.5933 |
| `entropy_low` | 5 | 0.5479 | 0.5393 | 0.6208 |
| `p2_pmax_stored_remask` | 5 | 0.5582 | 0.5169 | 0.6024 |
| `random` | 5 | 0.5274 | 0.5393 | 0.5887 |

### CATH50 Real-Scale No-Learning Result

The first real-scale no-learning run uses true pmpnndiff masked-state logits on
50 targets per CATH split, with 2 samples per target, all seven samplers, and
5/10/20 denoising steps. It produced 6,300 sample rows and 73,500 trajectory
rows.

Run artifacts:

- `results/diffusion_nonlearning_pmpnndiff_cath50_real_scale_report.md`
- `results/diffusion_nonlearning_pmpnndiff_cath50_s5_s10/analysis_report.md`
- `results/diffusion_nonlearning_pmpnndiff_cath50_s20/analysis_report.md`

Commands:

```bash
python scripts/run_diffusion_nonlearning.py \
  --targets experiments/cath43_targets.csv \
  --out results/diffusion_nonlearning_pmpnndiff_cath50_s5_s10 \
  --denoiser pmpnndiff \
  --max-per-split 50 \
  --samplers random,purity,pmax,margin,entropy_low,p2_pmax_stored_remask,p2_pmax_block_probe \
  --steps 5,10 \
  --samples-per-target 2 \
  --seed 41 \
  --device cuda \
  --purity-prior-weight 2.0 \
  --block-probe-multiplier 4

python scripts/run_diffusion_nonlearning.py \
  --targets experiments/cath43_targets.csv \
  --out results/diffusion_nonlearning_pmpnndiff_cath50_s20 \
  --denoiser pmpnndiff \
  --max-per-split 50 \
  --samplers random,purity,pmax,margin,entropy_low,p2_pmax_stored_remask,p2_pmax_block_probe \
  --steps 20 \
  --samples-per-target 2 \
  --seed 42 \
  --device cuda \
  --purity-prior-weight 2.0 \
  --block-probe-multiplier 4
```

GPU/runtime on the local RTX 3060 Ti:

| run | wall time | start GPU | end GPU | end memory | end power |
|---|---:|---:|---:|---:|---:|
| steps 5,10 | 165.15s | 10% | 67% | 1563 / 8192 MiB | 166.44 W |
| steps 20 | 198.80s | 11% | 68% | 1578 / 8192 MiB | 162.53 W |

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

Interpretation: `pmax` is still the best default no-learning policy because it
is strongest on validation at 10 and 20 steps and competitive on test. `margin`
slightly beats `pmax` on test at 10 and 20 steps, but has weaker validation.
Both remasking variants preferentially select wrong residues, so the diagnostic
signal exists, but neither improves final held-out recovery over plain `pmax`
yet.

### Oracle Diagnostics Before Learning

The first Stage A diagnostics from the follow-up plan were run on 200 validation
targets with the frozen pmpnndiff denoiser, pmax rollouts, and steps 5/10/20.

Run artifact:

- `results/diffusion_oracle_diagnostics_val200/report.md`

Command:

```bash
python scripts/run_diffusion_oracle_diagnostics.py \
  --targets experiments/cath43_targets.csv \
  --out results/diffusion_oracle_diagnostics_val200 \
  --split val \
  --max-targets 200 \
  --steps 5,10,20 \
  --device cuda \
  --remask-fraction 0.05 \
  --classifier-epochs 250 \
  --seed 43
```

GPU/runtime on the local RTX 3060 Ti:

| wall time | start GPU | end GPU | end memory | end power |
|---:|---:|---:|---:|---:|
| 70.88s | 9% | 7% | 1669 / 8192 MiB | 20.78 W |

Oracle add-order gap on pmax rollout states:

| steps | states | pmax correct | oracle correct | delta correct | delta native NLL |
|---:|---:|---:|---:|---:|---:|
| 5 | 1000 | 0.5352 | 0.6903 | +0.1552 | +0.4166 |
| 10 | 2000 | 0.5350 | 0.7633 | +0.2284 | +0.5652 |
| 20 | 4000 | 0.5339 | 0.8269 | +0.2930 | +0.6693 |

Pmax-failure prediction on a target-held-out split:

| score | eval AUC |
|---|---:|
| `log_pmax` | 0.7788 |
| scalar classifier (`log_pmax`, margin, entropy, step fraction, masked fraction) | 0.7795 |

Optimistic oracle remask/refill upper bound:

| steps | replacement success | immediate recovery delta |
|---:|---:|---:|
| 5 | 0.3423 | +0.0156 |
| 10 | 0.2922 | +0.0134 |
| 20 | 0.2890 | +0.0131 |

Interpretation: there is real add-order headroom if a policy can see more than
scalar confidence, but scalar confidence features alone are basically pmax.
Oracle remask/refill has a positive but small immediate upper bound, and the
replacement success rate is low enough that learned remasking is not the next
best first move.

The follow-up cheating oracle-order rollout checks whether this local oracle
gap becomes final sequence recovery. In this run the oracle can use native CE
only to choose positions; tokens are still denoiser argmax predictions.

Run artifact:

- `results/diffusion_oracle_order_rollout_val200/report.md`

Command:

```bash
python scripts/run_diffusion_oracle_order_rollout.py \
  --targets experiments/cath43_targets.csv \
  --out results/diffusion_oracle_order_rollout_val200 \
  --split val \
  --max-targets 200 \
  --steps 5,10,20 \
  --device cuda
```

Final generated recovery:

| steps | pmax recovery | oracle-order recovery | delta | oracle win fraction |
|---:|---:|---:|---:|---:|
| 5 | 0.5331 | 0.5523 | +0.0191 | 0.7850 |
| 10 | 0.5327 | 0.5544 | +0.0216 | 0.7750 |
| 20 | 0.5314 | 0.5561 | +0.0246 | 0.8350 |

This passes the proposed +0.02 threshold at 10 and 20 steps and is just below
it at 5 steps. The add-order branch is therefore worth a small residual learned
policy attempt, but the earlier scalar AUC result says the useful signal needs
to come from graph features or pmpnndiff hidden states rather than another
confidence-only MLP.

Before moving to larger hardware, the current single-target pmpnndiff pipeline
was profiled locally.

Run artifact:

- `results/diffusion_pipeline_profile_val50/report.md`

Command:

```bash
python scripts/profile_diffusion_pipeline.py \
  --targets experiments/cath43_targets.csv \
  --out results/diffusion_pipeline_profile_val50 \
  --split val \
  --max-targets 50 \
  --steps 5,10,20 \
  --device cuda
```

Phase profile:

| phase | wall % | CPU % | mean wall |
|---|---:|---:|---:|
| `denoiser_predict_proba` | 59.9 | 70.3 | 3.64 ms/call |
| `backend_load` | 31.2 | 19.1 | 7.20 s once |
| `target_make_denoiser_encode` | 3.9 | 5.2 | 18.07 ms/target |
| `policy_numpy_update` | 2.7 | 3.4 | 0.18 ms/call |
| `target_featurize_pdb` | 1.7 | 1.1 | 7.99 ms/target |

Steady-state time, excluding one-time model load, is about `0.324s/target`.
The 200-target oracle-order run independently measured `0.329s/target`
excluding backend load. Estimated local runtime for the same pmax-vs-oracle
rollout over the full CATH manifest is therefore about `1.8-2.0h` on the RTX
3060 Ti. The current bottleneck is pmpnndiff predict/forward synchronization,
not CPU-side top-k or logging; moving to A100 before batching is unlikely to
give a large speedup for this exact loop.

The first batched prototype keeps rollout state and policy scores on GPU and
batches length-sorted proteins through pmpnndiff:

- `order_learning/scripts/profile_batched_diffusion_pipeline.py`
- `scripts/profile_batched_diffusion_pipeline.py`
- `results/diffusion_batched_profile_val50/report.md`

Command:

```bash
python scripts/profile_batched_diffusion_pipeline.py \
  --targets experiments/cath43_targets.csv \
  --out results/diffusion_batched_profile_val50 \
  --split val \
  --max-targets 50 \
  --steps 5,10,20 \
  --batch-sizes 1,2,4,8,16,32 \
  --device cuda
```

Batch sweep on the local RTX 3060 Ti:

| batch size | seconds / target | targets / s |
|---:|---:|---:|
| 1 | 0.3188 | 3.14 |
| 2 | 0.2238 | 4.47 |
| 4 | 0.1968 | 5.08 |
| 8 | 0.1776 | 5.63 |
| 16 | 0.1788 | 5.59 |
| 32 | 0.2243 | 4.46 |

This is the rewrite path that can benefit from a stronger GPU. The best local
batch, `B=8`, is about `1.8x` faster than the single-target steady-state
profile. It implies roughly `1.0h` for the same pmax-vs-oracle rollout over the
full CATH manifest. `B=32` is already slower, and a separate `B=64` probe on the
8GB card was stopped after more than 180s at roughly `7964 / 8192 MiB`, so batch
size must be tuned with length buckets rather than simply maximized.

The same batched prototype was then profiled on a RunPod RTX PRO 6000 Blackwell
pod using `/workspace` network storage:

- `results/runpod_batched_profile_summary.md`
- `results/runpod_batched_profile_val50/report.md`
- `results/runpod_batched_profile_val200/report.md`

The full local transfer to `/workspace/runpod_diffusion_profile.tar.gz`
completed and validated, but full extraction of all small PDB files to network
storage was slow. The pod setup therefore used selective extraction: code,
patched pmpnndiff, manifests, and the first 200 validation PDBs.

RunPod batch sweep, 200 validation targets:

| batch size | seconds / target | targets / s |
|---:|---:|---:|
| 8 | 0.0364 | 27.46 |
| 16 | 0.0323 | 30.96 |
| 32 | 0.0327 | 30.61 |

Best pod strategy is `B=16` with `B=32` essentially tied. The estimated full
CATH pmax-vs-oracle rollout is about `10.8 min` for rollout compute only and
about `31.9 min` including PDB parsing from `/workspace`, assuming the PDB files
are already present. Avoid naive full extraction of 20k small PDB files for
production; use shards or a packed/cache format.

### First Full Diffusion Order-Policy Training

The first actual learned diffusion order-policy run trained a small per-residue
MLP on the full CATH train split, using frozen pmpnndiff logits plus static
backbone encoder states. Supervision is oracle order on pmax rollout states:
native CE chooses which masked positions should be revealed, but generated
tokens remain pmpnndiff argmax tokens.

Run artifacts:

- `results/runpod_diffusion_order_policy_full/report.md`
- `results/runpod_diffusion_order_policy_full/summary.json`
- `results/runpod_diffusion_order_policy_full/train_log.csv`
- `results/runpod_diffusion_order_policy_full/gpu_timeseries_live.csv`

Command shape:

```bash
python scripts/train_diffusion_order_policy.py \
  --targets experiments/cath43_targets.csv \
  --out results/runpod_diffusion_order_policy_full \
  --steps 20 \
  --eval-steps 5,10,20 \
  --batch-size 16 \
  --epochs 3 \
  --lr 3e-4 \
  --weight-decay 1e-4 \
  --hidden-dim 128 \
  --eval-splits val,test \
  --device cuda
```

Run scope and runtime on the RunPod RTX PRO 6000 Blackwell pod:

| item | value |
|---|---:|
| train targets | 16,699 |
| val targets | 1,529 |
| test targets | 1,882 |
| batch size | 16 |
| epochs | 3 |
| total wall time | 1783.5 s / 29.7 min |
| static train featurization | 780.5 s |
| epoch 1 / 2 / 3 | 220.4 s / 217.4 s / 217.4 s |
| live GPU util, sampled mean / max | 38.8% / 95% |
| live GPU memory, sampled mean / max | 19.2 GiB / 68.5 GiB |
| live GPU power, sampled mean / max | 207 W / 413 W |

Training loss decreased, so the head did learn the oracle-order labels:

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

Interpretation: full-scale oracle-order headroom is real, around +0.02 to
+0.03 recovery, but this simple pmax-path supervised MLP does not capture it in
final generated recovery. The learned policy improves native NLL slightly, but
recovery is essentially unchanged. The next diffusion learning attempt should
use cached dynamic states and either on-policy or mixed pmax/learned rollout
states, not just another confidence-scalar MLP.

### Offline Postmortem Of The Learned Policy

The current policy was diagnosed without retraining by replaying pmax rollout
states and comparing learned, pmax, and oracle top-k selections on the same
masked states.

Run artifacts:

- `results/runpod_diffusion_order_policy_postmortem/report.md`
- `results/runpod_diffusion_order_policy_postmortem/summary.json`
- `results/runpod_diffusion_order_policy_postmortem/state_metrics.csv`

Command shape:

```bash
python scripts/diagnose_diffusion_order_policy.py \
  --targets experiments/cath43_targets.csv \
  --policy results/runpod_diffusion_order_policy_full/policy.pt \
  --out results/runpod_diffusion_order_policy_postmortem \
  --splits val,test \
  --steps 5,10,20 \
  --batch-size 16 \
  --paired-dir results/runpod_diffusion_order_policy_full \
  --device cuda
```

Runtime on the RunPod RTX PRO 6000 Blackwell pod: `215.0s`.

Offline ranking diagnostics:

| split | steps | learned-oracle recall | pmax-oracle recall | learned-pmax overlap | learned CE | pmax CE | learned correct | pmax correct | corr(learned, logpmax) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 5 | 0.7762 | 0.7882 | 0.9366 | 1.4136 | 1.4097 | 0.5580 | 0.5604 | 0.8923 |
| val | 10 | 0.6813 | 0.7066 | 0.8689 | 1.4195 | 1.4185 | 0.5557 | 0.5592 | 0.8738 |
| val | 20 | 0.5930 | 0.6502 | 0.7525 | 1.4145 | 1.4238 | 0.5537 | 0.5583 | 0.8730 |
| test | 5 | 0.7656 | 0.7776 | 0.9340 | 1.4442 | 1.4404 | 0.5484 | 0.5507 | 0.8770 |
| test | 10 | 0.6723 | 0.6954 | 0.8653 | 1.4510 | 1.4507 | 0.5459 | 0.5491 | 0.8594 |
| test | 20 | 0.5842 | 0.6378 | 0.7470 | 1.4447 | 1.4567 | 0.5437 | 0.5485 | 0.8585 |

Verdict: the learned policy fails before rollout. It does not beat pmax on
oracle top-k recall or selected argmax correctness on the same pmax states, and
its selected set strongly overlaps pmax. The nearly flat rollout is therefore
not mainly covariate shift; this head learned a pmax-like ranking. The next
experiment should start with logits/listwise ranking and dynamic decoder hidden
states, gated by offline top-k/selected-CE diagnostics before any full rollout.

### Cached 3-Run Grid

The proposed 3-run grid was launched on the RunPod RTX PRO 6000 Blackwell pod
with split-level entry caching:

- `scripts/run_diffusion_order_policy_grid.sh`
- `results/diffusion_order_policy_grid3_plan.md`
- `results/runpod_diffusion_order_policy_grid3_cached/analysis_report.md`

It ran:

| run | features | loss | score |
|---|---|---|---|
| A | static/scalar | listwise + pairwise ranking | residual over `log_pmax` |
| B | logits20 + dynamic decoder hidden | BCE | residual over `log_pmax` |
| C | logits20 + dynamic decoder hidden | listwise + pairwise ranking | residual over `log_pmax` |

The trainer now supports:

- `--feature-set static|dynamic`
- `--loss-type bce|listwise`
- `--score-mode direct|residual`

Dynamic features use the final per-residue decoder hidden state from the frozen
pmpnndiff denoiser after the current masked/generated state `x_t` has passed
through `W_s` and the decoder. The runner saves `policy_epoch_N.pt` and runs
offline postmortem after every epoch.

Actual sequential runtime on the RTX PRO 6000 Blackwell pod:

- wall time from GPU monitor: `92.75 min`;
- max sampled GPU utilization: `88%`;
- max sampled GPU memory: `93,463 MiB`;
- train cache write: `847.42s` for `16,699` train targets;
- cache size on pod: `482 MiB` train, `38 MiB` val, `42 MiB` test.

Best offline gate result was `C_listwise_dynamic`, epoch 3, 20 steps:

| split | delta oracle-topK recall | delta selected correct | delta selected CE |
|---|---:|---:|---:|
| val | +0.0022 | +0.0022 | -0.0140 |
| test | +0.0018 | +0.0015 | -0.0139 |

No run passed the offline launch gate (`+0.005` oracle-topK recall or `+0.003`
selected-native-correct over pmax), so no new full rollout was launched. BCE
with dynamic features collapsed to pmax ranking; listwise ranking helped, but
the learned score remained mostly a pmax perturbation.

A single calibration rollout was then run for the best checkpoint,
`C_listwise_dynamic` epoch 3:

- `results/runpod_diffusion_order_policy_grid3_c_epoch3_rollout_calibration.md`

Calibration result:

| split | steps | learned recovery delta | oracle recovery delta |
|---|---:|---:|---:|
| val | 5 | +0.0002 | +0.0195 |
| val | 10 | -0.0002 | +0.0236 |
| val | 20 | +0.0003 | +0.0258 |
| test | 5 | +0.0003 | +0.0222 |
| test | 10 | +0.0002 | +0.0265 |
| test | 20 | +0.0002 | +0.0289 |

The offline `+0.0015` to `+0.0022` selected-correct gain mostly washes out in
rollout, producing only about `+0.0002` to `+0.0003` final recovery. The oracle
order gap remains large, so order is still useful; this learned head is just
not extracting enough of it.

### Correction-Focused Grid 2

The next grid tested a more correction-focused dynamic listwise objective:

- `results/runpod_diffusion_order_policy_grid2_correction/analysis_report.md`
- `scripts/run_diffusion_order_policy_grid2.sh`

It fixed dynamic features and listwise ranking, increased residual freedom to
`lambda=1.0`, and compared:

| run | change |
|---|---|
| C0 | old dynamic/listwise objective, `alpha=2`, `lambda=1.0` |
| C1 | stronger correctness utility, `alpha=4`, `lambda=1.0` |
| C2 | hard pmax/oracle disagreement loss |
| C3 | stronger correctness utility + hard disagreement |

Result: C0/C1 passed the old selected-correct threshold at val/20
(`+0.0031` to `+0.0036`), but only by losing about `0.04` oracle-topK recall.
C2/C3 successfully moved away from pmax, dropping 20-step pmax overlap to about
`0.60-0.62` and score correlation to about `0.80-0.83`, but selected-correct
became worse than pmax. No rollout was launched.

Conclusion: the head can move away from pmax, but the current hard-disagreement
objective moves it in an unsafe direction. The next gate should require both
selected-correct improvement and bounded oracle-recall loss.

A short follow-up rollout was run for `C1_correctness_alpha4` epoch 3 at
`steps=20` only:

- `results/runpod_diffusion_order_policy_grid2_c1_epoch3_rollout_s20_calibration.md`

| split | learned recovery delta | oracle recovery delta |
|---|---:|---:|
| val | +0.0005 | +0.0258 |
| test | +0.0003 | +0.0289 |

This is positive, but still tiny relative to oracle-order headroom.

A full-train 20-step postmortem was then run to check whether Grid 2 looks like
classic high-capacity overfit:

- `results/runpod_diffusion_order_policy_grid2_train_postmortem_s20/analysis_report.md`

Result: train shows the same unsafe tradeoff as val/test. For C1, train has
`+0.0049` selected-correct but `-0.0427` oracle recall; val has `+0.0036` and
`-0.0436`. This argues against "train solved, validation failed" overfit and
points back to objective/inductive-bias rather than raw capacity.

Constrained inference was then tested on C0/C1 epoch 3:

- `results/runpod_diffusion_order_policy_inference_sweep_c0_c1_s20_report.md`

Soft blending, pmax candidate-pool selection, and rank-clamp selection were run
offline at `steps=20` on val/test. No variant passed the safe gate
(`delta selected correct > 0` and `delta oracle recall >= -0.005`). Even the
least damaging positive blend (`alpha=0.1`) still lost about `0.018-0.019`
oracle recall for only about `+0.001` selected-correct. Pmax-constrained
inference does not rescue the current C0/C1 scores.

### Tiny-Overfit Diffusion Policy Check

The tiny-overfit diagnostic checks whether the current local objective/features
can fit a safe order on a tiny training set before spending time on larger
architectures.

Run artifacts:

- `results/runpod_diffusion_tiny_overfit_mlp/analysis_report.md`
- `results/runpod_diffusion_tiny_overfit_mlp/tiny_overfit_summary.csv`
- `scripts/run_diffusion_tiny_overfit_mlp.sh`

It trained three dynamic/listwise residual MLPs on the first 100 CATH train
targets for 30 epochs and diagnosed pmax-state ranking at `steps=20` on those
same train100 targets plus a separate val100 sanity set:

| run | train dCorrect | train dOracleRecall | val dCorrect | val dOracleRecall |
|---|---:|---:|---:|---:|
| `mlp_current_h128_l2_a2_lam05`, epoch 30 | +0.1169 | +0.0802 | -0.0076 | -0.0334 |
| `mlp_big_h512_l3_a2_lam05`, epoch 30 | +0.1065 | +0.0653 | -0.0083 | -0.0308 |
| `mlp_big_h512_l3_a4_lam05`, epoch 30 | +0.1064 | +0.0697 | -0.0070 | -0.0255 |

Conclusion: this is not an inability-to-fit problem. The current dynamic
features plus correctness-aware listwise objective can memorize a safe order on
100 train proteins. No checkpoint passed the val100 sanity gate, so the next
attempt should improve inductive bias or regularization, for example a small
contact-graph/GNN policy selected by val-safe score, rather than launching
rollout from the overfit checkpoints.

### Full-Train GNN Order Head

A minimal GNN order head was added on top of the existing dynamic pmpnndiff
features. It uses the existing pmpnndiff/ProteinMPNN `E_idx` neighbor graph,
two message-passing layers, hidden dim 64, dropout 0.1, listwise loss, no
hard-disagreement term, and residual score
`log_pmax + 0.5 * tanh(GNN(features, E_idx))`.

Run artifacts:

- `results/runpod_diffusion_order_policy_gnn_full/analysis_report.md`
- `results/runpod_diffusion_order_policy_gnn_full/gnn_epoch_metrics.csv`
- `scripts/run_diffusion_order_policy_gnn_full.sh`
- `scripts/eval_saved_diffusion_order_policy_gnn_full.sh`

The full train run used all 16,699 CATH train targets and was stopped after the
fifth completed epoch. Offline pmax-state diagnostics were run on full val/test
at `steps=20`.

| epoch | val dCorrect | val dOracleRecall | test dCorrect | test dOracleRecall |
|---:|---:|---:|---:|---:|
| 1 | +0.0016 | +0.0030 | +0.0013 | +0.0024 |
| 2 | +0.0019 | +0.0023 | +0.0017 | +0.0016 |
| 3 | +0.0020 | +0.0017 | +0.0017 | +0.0006 |
| 4 | +0.0023 | +0.0022 | +0.0017 | +0.0008 |
| 5 | +0.0023 | +0.0023 | +0.0022 | +0.0016 |

Interpretation: this is the first learned head in the diffusion branch that is
safe-positive on both full val and full test across epochs: selected correctness
and oracle-topK recall both beat pmax. The effect is still below the older
rollout launch gate (`+0.003` selected-correct or `+0.005` oracle-recall), so
the default next step is a small GNN grid around this configuration rather than
a full rollout.

A calibration rollout was nevertheless run on full validation at `steps=20`.
Epoch 1 was also checked because it had the best offline oracle-recall gain,
while epoch 5 had the best offline selected-correct gain:

- `results/runpod_diffusion_order_policy_gnn_epoch1_rollout_val_s20/analysis_report.md`
- `results/runpod_diffusion_order_policy_gnn_epoch5_rollout_val_s20/analysis_report.md`

| checkpoint | split | steps | pmax recovery | learned recovery | learned delta | oracle-order delta |
|---|---|---:|---:|---:|---:|---:|
| epoch 1 | val | 20 | 0.5448 | 0.5456 | +0.0008 | +0.0258 |
| epoch 5 | val | 20 | 0.5448 | 0.5453 | +0.0005 | +0.0258 |
| epoch 1 | test | 20 | 0.5014 | 0.5015 | +0.0001 | +0.0289 |

The offline GNN gain therefore survives rollout, but only as a very small
`+0.00045` to `+0.00076` validation recovery delta. Epoch 1 is better by final
validation recovery despite epoch 5 being slightly better by offline
selected-correct, so early stopping by oracle-recall or direct rollout
calibration may matter. On test, epoch 1 is only `+0.00009`, so the test result
is near-zero positive / unresolved rather than a meaningful learned rollout
gain. The oracle-order gap remains much larger, so this is directionally useful
but not yet a strong learned-order method.

Paired target-level bootstrap for epoch 1 val/20:

- mean delta: `+0.000763`;
- 95% bootstrap CI: `[+0.000169, +0.001357]`;
- paired sign-flip p-value: `0.01216` two-sided;
- wins / ties / losses: `554 / 460 / 515`.

Interpretation: statistically detectable but practically tiny on validation;
test is not strong enough to sell as a rollout improvement.

## Current Scientific State

The latest data summary is in:

- `results/data_method_comparison_report.md`
- `results/cath43_dssp_reassessment/report.md`
- `results/cath43_real_cmaes_dssp_50_g12/diagnostics.md`
- `results/rcsb450_local_report.md`

Main current conclusion:

1. Decoding order matters versus random.
2. The strongest CATH DSSP baselines are simple ProteinMPNN-confidence orders:
   `pmax_first`, `easy_first`, and `margin_first`.
3. CMA-ES improves over random but does not yet beat those simple baselines on
   held-out CATH.
4. LO-ARM-lite has mostly been run as imitation/distillation. Small real
   REINFORCE probes were run on RCSB450, but they did not show a statistically
   supported improvement over `easy_first`.
5. The next useful experiment is a larger train/validation-selected run, not
   another tiny architecture variant.

Latest CATH DSSP test NLLs, lower is better:

| method | test native NLL |
|---|---:|
| `pmax_first` | 1.8374 |
| `easy_first` | 1.8380 |
| `margin_first` | 1.8382 |
| `cma_dssp_50_g12` | 1.8399 |
| `proteinmpnn_random` | 1.8421 |
| `hard_first` | 1.8507 |
| `surface_first` | 1.8581 |

The CATH DSSP comparison used 200 train, 200 val, and 200 test targets. The
full local CATH manifest has 16,699 train, 1,529 val, and 1,882 test targets.

## Setup

Minimal test setup:

```bash
pip install -r requirements.txt
```

The current `requirements.txt` contains:

- `numpy<2`
- `pytest`
- `biopython`
- `cmaes`
- `torch`
- `mdtraj`
- `pytorch_lightning`
- `torchtyping`
- `huggingface-hub<1.0`

Run tests:

```bash
python -m pytest -q tests
```

## DSSP / RSA

Feature extraction uses secondary structure and RSA when available.

Resolution order:

1. Biopython DSSP using `mkdssp` or `dssp` on PATH.
2. Local Windows wrapper: `tools/mkdssp.bat`.
3. MDTraj fallback if installed.
4. Coil secondary structure and RSA=0.5 fallback with a warning.

On this machine, DSSP was installed through a local micromamba env and exposed
through:

```text
tools/mkdssp.bat
```

Quick check:

```bash
tools/mkdssp.bat --version
```

Expected: `mkdssp version 4.6.1` or similar.

Biopython may warn that generated PDB files are not mmCIF and that `TER`
records were ignored. That warning has been observed while DSSP still returns
valid SS/RSA features.

## ProteinMPNN Integration

The repo expects the official ProteinMPNN checkout under:

```text
external/ProteinMPNN
```

Default weights path:

```text
external/ProteinMPNN/vanilla_model_weights/v_48_020.pt
```

The local harness uses `order_learning/proteinmpnn_adapter/real_backend.py` to
load the frozen model and perform teacher-forced native scoring for explicit
decoding orders. Sampling/scoring code assumes the local ProteinMPNN checkout
has the small decoding-order override patch.

The required ProteinMPNN patch is intentionally minimal: when ProteinMPNN
constructs its random decoding order, allow an optional
`decoding_order_override` to be used instead. Default behavior should remain
unchanged when the override is absent.

## CATH 4.3 Dataset

The RL-DIF-100K AlphaFold ID manifest was checked but was not found in the
public repo, releases, or arXiv source. The current larger clean benchmark is
CATH 4.3 from ProteinInvBench.

Download and unpack:

```bash
mkdir -p external/proteininvbench_dataset
curl -L -o external/proteininvbench_dataset/data.tar.gz \
  https://github.com/A4Bio/ProteinInvBench/releases/download/dataset_release/data.tar.gz
tar -xf external/proteininvbench_dataset/data.tar.gz -C external/proteininvbench_dataset
```

Convert to this repo's target CSV and generated single-chain PDBs:

```bash
python scripts/prepare_cath_targets.py \
  --chain-set external/proteininvbench_dataset/data/cath4.3/chain_set.jsonl \
  --splits external/proteininvbench_dataset/data/cath4.3/chain_set_splits.json \
  --out-targets experiments/cath43_targets.csv \
  --pdb-dir experiments/cath43_pdbs \
  --min-length 20
```

Observed exported counts:

| split | targets |
|---|---:|
| train | 16,699 |
| val | 1,529 |
| test | 1,882 |

Small smoke conversion:

```bash
python scripts/prepare_cath_targets.py \
  --chain-set external/proteininvbench_dataset/data/cath4.3/chain_set.jsonl \
  --splits external/proteininvbench_dataset/data/cath4.3/chain_set_splits.json \
  --out-targets experiments/cath43_debug_targets.csv \
  --pdb-dir experiments/cath43_debug_pdbs \
  --max-per-split 3 \
  --min-length 20
```

## Important Scripts

### Real order evaluation

Evaluate hand-crafted and weighted orders with real ProteinMPNN teacher-forced
native NLL:

```bash
python scripts/eval_real_orders.py \
  --targets experiments/cath43_targets.csv \
  --out results/cath43_real_orders_dssp_200 \
  --orders proteinmpnn_random,seq_N_to_C,seq_C_to_N,easy_first,hard_first,pmax_first,margin_first,degree_first,core_first,surface_first,ss_structured_first,frontier_degree,frontier_core,manual_mixed \
  --max-per-split 200 \
  --seed 11 \
  --device cuda
```

### Real CMA-ES

Relearn weighted greedy order weights:

```bash
python scripts/run_real_cmaes.py \
  --targets experiments/cath43_targets.csv \
  --out results/cath43_real_cmaes_dssp_50_g12 \
  --objective-split train \
  --generations 12 \
  --population-size 8 \
  --max-per-split 50 \
  --skip-trial-split-eval \
  --seed 11 \
  --l2 0.002 \
  --device cuda
```

This run trained on only 50 train targets and should not be considered a final
CMA result.

### Real LO-ARM-lite

Fast imitation/distillation run:

```bash
python scripts/run_real_loarm_fast.py \
  --targets experiments/cath43_targets.csv \
  --out results/cath43_real_loarm_cma_h16_enc_200 \
  --teacher cma \
  --teacher-weights results/cath43_real_cmaes_50_g12/best_weights.json \
  --epochs 120 \
  --hidden-dim 16 \
  --use-mpnn-encoder-features \
  --mpnn-encoder-dims 8 \
  --max-per-split 200 \
  --device cuda \
  --loarm-device cpu
```

Important: the CATH LO-ARM run above used `reinforce_epochs=0`, so it was
imitation only. Some RCSB450 runs used `--reinforce-epochs 3`; those were real
reward-learning probes but were small and did not improve over the simple
confidence baselines.

### Mock / synthetic smoke tests

These do not require ProteinMPNN weights:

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

## Existing Result Directories

Key local artifacts:

- `results/data_method_comparison_report.md` - compact current data/method report.
- `results/cath43_dssp_reassessment/` - latest CATH DSSP comparison and plots.
- `results/cath43_real_orders_dssp_200/` - 15-order CATH DSSP scoring run.
- `results/cath43_real_cmaes_dssp_50_g12/` - relearned CMA weights and diagnostics.
- `results/cath43_real_loarm_cma_h16_enc_200/` - CATH LO-ARM imitation run.
- `results/rcsb450_local_report.md` - RCSB450 robustness and LO-ARM probes.

Most result directories are intentionally ignored by git. Treat them as local
artifacts unless explicitly publishing a result bundle.

## What A New Agent Should Do Next

Recommended next experiment:

1. Use the existing CATH target manifest and DSSP/ProteinMPNN setup.
2. Train CMA on substantially more train targets, for example 500-2000, with
   validation-based model selection.
3. Compare selected CMA against `pmax_first`, `easy_first`, and `margin_first`
   on the fixed 200-target or larger held-out val/test subsets.
4. Only if CMA beats the simple baselines on validation, distill it into
   LO-ARM-lite.
5. Run real LO-ARM reward learning only after imitation gives a validation
   advantage. Otherwise REINFORCE mostly adds cost and variance.

Suggested larger CMA shape:

```bash
python scripts/run_real_cmaes.py \
  --targets experiments/cath43_targets.csv \
  --out results/cath43_real_cmaes_dssp_500_g20 \
  --objective-split train \
  --generations 20 \
  --population-size 8 \
  --max-per-split 500 \
  --skip-trial-split-eval \
  --seed 12 \
  --l2 0.002 \
  --device cuda
```

Before spending time on a full LO-ARM RL run, verify that the teacher actually
beats `pmax_first` or `easy_first` on validation with paired statistics.

## Notes On Metrics

The main current real comparisons are teacher-forced native NLL comparisons.
They are not sampled-sequence generation metrics. Sequence recovery, diversity,
and fold metrics require running sampling/evaluation scripts separately.

Saved rows generally include:

- `target_id`
- `split`
- `order_name`
- `native_nll` for scoring runs
- `seed`, `temperature`, `sample_id`, and `sequence` for sampling runs
