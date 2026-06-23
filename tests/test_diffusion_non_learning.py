import numpy as np

from order_learning.diffusion import DiffusionRunConfig, FixedProbabilityDenoiser, run_diffusion_sample
from order_learning.scripts.run_diffusion_oracle_diagnostics import _auc, _topk
from order_learning.scripts.run_diffusion_oracle_order_rollout import run_order_rollout


def native_biased_probs(seq):
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    lookup = {aa: idx for idx, aa in enumerate(alphabet)}
    probs = np.full((len(seq), len(alphabet)), 0.01, dtype=np.float32)
    for i, aa in enumerate(seq):
        probs[i, lookup[aa]] = 0.81
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def test_pmax_diffusion_recovers_native_biased_sequence():
    seq = "ACDEFG"
    denoiser = FixedProbabilityDenoiser(native_biased_probs(seq))
    result = run_diffusion_sample(denoiser, seq, DiffusionRunConfig(sampler="pmax", steps=3), seed=0)
    assert result["sequence"] == seq
    assert result["recovery"] == 1.0
    assert result["model_calls"] == 4


def test_random_diffusion_fills_designable_positions_once():
    seq = "ACDEFG"
    denoiser = FixedProbabilityDenoiser(native_biased_probs(seq))
    design_mask = np.asarray([True, False, True, True, False, True])
    result = run_diffusion_sample(
        denoiser,
        seq,
        DiffusionRunConfig(sampler="random", steps=2),
        seed=7,
        design_mask=design_mask,
    )
    assert len(result["sequence"]) == len(seq)
    assert result["trajectory"][-1]["actual_unmasked"] == int(design_mask.sum())


def test_stored_remask_logs_remasked_positions():
    seq = "ACDEFGHIK"
    denoiser = FixedProbabilityDenoiser(native_biased_probs(seq))
    result = run_diffusion_sample(
        denoiser,
        seq,
        DiffusionRunConfig(
            sampler="p2_pmax_stored_remask",
            steps=5,
            remask_fraction=0.5,
            remask_until=1.0,
        ),
        seed=0,
    )
    remasked = [row["remasked_count"] for row in result["trajectory"]]
    assert max(remasked) > 0
    assert result["trajectory"][-1]["actual_unmasked"] == len(seq)


def test_block_probe_remask_uses_extra_model_calls():
    seq = "ACDEFGHIK"
    denoiser = FixedProbabilityDenoiser(native_biased_probs(seq))
    result = run_diffusion_sample(
        denoiser,
        seq,
        DiffusionRunConfig(
            sampler="p2_pmax_block_probe",
            steps=5,
            remask_fraction=0.5,
            remask_until=1.0,
            block_probe_multiplier=2,
        ),
        seed=0,
    )
    remasked = [row["remasked_count"] for row in result["trajectory"]]
    assert max(remasked) > 0
    assert result["model_calls"] > 6
    assert result["trajectory"][-1]["actual_unmasked"] == len(seq)


def test_oracle_diagnostic_auc_and_topk_helpers():
    y_true = np.asarray([0, 0, 1, 1])
    scores = np.asarray([0.1, 0.2, 0.8, 0.9])
    assert _auc(y_true, scores) == 1.0

    indices = np.asarray([2, 5, 7])
    full_scores = np.zeros(10, dtype=np.float32)
    full_scores[indices] = np.asarray([0.4, 0.9, 0.1], dtype=np.float32)
    picked = _topk(indices, full_scores, 2, descending=True)
    np.testing.assert_array_equal(picked, np.asarray([5, 2]))


class ContextSensitiveToyDenoiser:
    def predict_proba(self, current_tokens, *, step=None, total_steps=None):
        del step, total_steps
        probs = np.full((2, 20), 0.01, dtype=np.float32)
        if current_tokens[1] == 1:
            probs[0, 0] = 0.9
        else:
            probs[0, 2] = 0.9
        probs[1, 1] = 0.55
        probs /= probs.sum(axis=1, keepdims=True)
        return probs


def test_oracle_order_rollout_changes_only_order_not_tokens():
    native_tokens = np.asarray([0, 1], dtype=np.int64)
    denoiser = ContextSensitiveToyDenoiser()
    pmax = run_order_rollout(denoiser, native_tokens, steps=2, policy="pmax")
    oracle = run_order_rollout(denoiser, native_tokens, steps=2, policy="oracle_native_ce")

    assert pmax["recovery"] == 0.5
    assert oracle["recovery"] == 1.0
