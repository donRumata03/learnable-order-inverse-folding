"""Non-learning masked-diffusion samplers.

This module implements the Stage 1 mechanics from DIFFUSION_EXPERIMENT_PLAN:
confidence/order baselines and P2-style stored-confidence remasking.  The
denoiser interface is intentionally small so the same sampler can run with a
true pmpnndiff model later; the first local runner uses fixed ProteinMPNN
backbone-only probabilities as a cheap frozen-denoiser proxy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
MASK_TOKEN = -1


class Denoiser(Protocol):
    def predict_proba(self, current_tokens: np.ndarray, *, step: int | None = None, total_steps: int | None = None) -> np.ndarray:
        """Return per-position amino-acid probabilities with shape [L, 20]."""


@dataclass(frozen=True)
class FixedProbabilityDenoiser:
    """Denoiser adapter for cached backbone-only probabilities."""

    probs: np.ndarray

    def __post_init__(self) -> None:
        probs = _normalize_probs(self.probs)
        object.__setattr__(self, "probs", probs)

    def predict_proba(
        self,
        current_tokens: np.ndarray,
        *,
        step: int | None = None,
        total_steps: int | None = None,
    ) -> np.ndarray:
        del current_tokens, step, total_steps
        return self.probs


@dataclass(frozen=True)
class DiffusionRunConfig:
    sampler: str
    steps: int
    sample_tokens: bool = False
    temperature: float = 1.0
    remask_fraction: float = 0.0
    remask_until: float = 0.7
    age_penalty: float = 0.0
    purity_prior_weight: float = 2.0
    block_probe_multiplier: int = 4


def run_diffusion_sample(
    denoiser: Denoiser,
    native_seq: str,
    config: DiffusionRunConfig,
    seed: int = 0,
    design_mask: np.ndarray | None = None,
) -> dict:
    """Run one masked-diffusion trajectory and return metrics plus logs."""

    if config.steps <= 0:
        raise ValueError("steps must be positive")
    if config.sampler not in {
        "random",
        "purity",
        "pmax",
        "margin",
        "entropy_low",
        "p2_pmax_stored_remask",
        "p2_pmax_block_probe",
    }:
        raise ValueError(f"Unknown non-learning sampler {config.sampler!r}")

    rng = np.random.default_rng(seed)
    native_tokens = _seq_to_tokens(native_seq)
    length = len(native_tokens)
    design = _design_mask(length, design_mask)
    current = np.full(length, MASK_TOKEN, dtype=np.int64)
    unmasked = ~design.copy()
    current[~design] = native_tokens[~design]
    generation_logp = np.full(length, -np.inf, dtype=np.float32)
    generation_step = np.full(length, -1, dtype=np.int64)
    trajectory = []
    model_calls = 0

    for step in range(1, config.steps + 1):
        probs = denoiser.predict_proba(current, step=step, total_steps=config.steps)
        model_calls += 1
        probs = _normalize_probs(probs)
        sample_probs = _sampling_probs(probs, config)
        candidate = _candidate_tokens(sample_probs, rng, config.sample_tokens, config.temperature)
        score = _position_scores(probs, config.sampler, rng)

        target_unmasked = int(np.floor(design.sum() * step / config.steps))
        if step == config.steps:
            target_unmasked = int(design.sum())

        remasked = np.zeros(length, dtype=bool)
        if config.sampler == "p2_pmax_stored_remask" and step < config.steps:
            remasked = _choose_remask(unmasked, design, generation_logp, generation_step, step, config)
        elif config.sampler == "p2_pmax_block_probe" and step < config.steps:
            remasked, extra_calls = _choose_block_probe_remask(
                denoiser,
                current,
                unmasked,
                design,
                generation_logp,
                generation_step,
                step,
                config,
            )
            model_calls += extra_calls
        remasked_design = remasked & design
        wrong_remasked = current[remasked_design] != native_tokens[remasked_design]

        keep = unmasked & ~remasked & design
        add_count = max(0, target_unmasked - int(keep.sum()))
        eligible_add = design & ~keep
        added = _choose_add(eligible_add, score, add_count, config.sampler, probs, rng)

        current[remasked & design] = MASK_TOKEN
        current[added] = candidate[added]
        unmasked = (~design) | keep | added

        if np.any(added):
            generation_logp[added] = np.log(np.take_along_axis(probs, current[:, None], axis=1)[:, 0][added] + 1e-8)
            generation_step[added] = step

        unmasked_design = unmasked & design
        wrong_unmasked = current[unmasked_design] != native_tokens[unmasked_design]
        trajectory.append(
            {
                "step": step,
                "target_unmasked": target_unmasked,
                "actual_unmasked": int(unmasked_design.sum()),
                "added_count": int(added.sum()),
                "remasked_count": int(remasked_design.sum()),
                "wrong_rate_unmasked": _safe_mean(wrong_unmasked),
                "remasked_wrong_rate": _safe_mean(wrong_remasked),
                "model_calls": model_calls,
            }
        )

    final_seq = _tokens_to_seq(current, native_tokens)
    final_design = design
    recovery = float(np.mean(current[final_design] == native_tokens[final_design])) if np.any(final_design) else 0.0
    final_probs = _normalize_probs(denoiser.predict_proba(current, step=config.steps, total_steps=config.steps))
    model_calls += 1
    native_prob = final_probs[np.arange(length), native_tokens]
    native_nll = float(np.mean(-np.log(native_prob[final_design] + 1e-8))) if np.any(final_design) else float("nan")
    sampled_prob = final_probs[np.arange(length), np.clip(current, 0, len(AA_ALPHABET) - 1)]
    sampled_nll = float(np.mean(-np.log(sampled_prob[final_design] + 1e-8))) if np.any(final_design) else float("nan")

    return {
        "sequence": final_seq,
        "recovery": recovery,
        "native_nll": native_nll,
        "sampled_nll": sampled_nll,
        "model_calls": model_calls,
        "trajectory": trajectory,
    }


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim != 2 or probs.shape[1] < len(AA_ALPHABET):
        raise ValueError("probs must have shape [L, >=20]")
    probs = probs[:, : len(AA_ALPHABET)]
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = np.maximum(probs, 1e-8)
    return probs / probs.sum(axis=1, keepdims=True).clip(min=1e-8)


def _position_scores(probs: np.ndarray, sampler: str, rng: np.random.Generator) -> np.ndarray:
    if sampler == "random":
        return rng.random(probs.shape[0], dtype=np.float32)
    sorted_probs = np.sort(probs, axis=1)
    pmax = sorted_probs[:, -1]
    if sampler in {"purity", "pmax", "p2_pmax_stored_remask", "p2_pmax_block_probe"}:
        return np.log(pmax + 1e-8).astype(np.float32)
    if sampler == "margin":
        return (np.log(sorted_probs[:, -1] + 1e-8) - np.log(sorted_probs[:, -2] + 1e-8)).astype(np.float32)
    if sampler == "entropy_low":
        entropy = -np.sum(probs * np.log(probs + 1e-8), axis=1)
        return (-entropy).astype(np.float32)
    raise ValueError(sampler)


def _sampling_probs(probs: np.ndarray, config: DiffusionRunConfig) -> np.ndarray:
    if config.sampler != "purity" or config.purity_prior_weight == 0:
        return probs
    pmax = probs.max(axis=1)
    normalized = pmax / np.maximum(pmax.max(), 1e-8)
    scale = 1.0 + normalized[:, None] * float(config.purity_prior_weight)
    logits = np.log(probs + 1e-8) * scale
    adjusted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return adjusted / adjusted.sum(axis=1, keepdims=True).clip(min=1e-8)


def _candidate_tokens(
    probs: np.ndarray,
    rng: np.random.Generator,
    sample_tokens: bool,
    temperature: float,
) -> np.ndarray:
    if not sample_tokens:
        return np.argmax(probs, axis=1).astype(np.int64)
    logits = np.log(probs + 1e-8) / max(float(temperature), 1e-6)
    tempered = np.exp(logits - logits.max(axis=1, keepdims=True))
    tempered = tempered / tempered.sum(axis=1, keepdims=True).clip(min=1e-8)
    return np.asarray([rng.choice(probs.shape[1], p=row) for row in tempered], dtype=np.int64)


def _choose_add(
    eligible: np.ndarray,
    score: np.ndarray,
    count: int,
    sampler: str,
    probs: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    chosen = np.zeros_like(eligible, dtype=bool)
    indices = np.flatnonzero(eligible)
    if count <= 0 or len(indices) == 0:
        return chosen
    count = min(count, len(indices))
    if sampler == "purity":
        pmax = probs[indices].max(axis=1)
        weights = pmax / pmax.sum().clip(min=1e-8)
        picked = rng.choice(indices, size=count, replace=False, p=weights)
    elif sampler == "random":
        picked = rng.choice(indices, size=count, replace=False)
    else:
        order = np.lexsort((indices, -score[indices]))
        picked = indices[order[:count]]
    chosen[picked] = True
    return chosen


def _choose_remask(
    unmasked: np.ndarray,
    design: np.ndarray,
    generation_logp: np.ndarray,
    generation_step: np.ndarray,
    step: int,
    config: DiffusionRunConfig,
) -> np.ndarray:
    candidates = np.flatnonzero(unmasked & design)
    remasked = np.zeros_like(unmasked, dtype=bool)
    if len(candidates) == 0:
        return remasked
    if (step / config.steps) > config.remask_until:
        return remasked
    count = int(np.floor(config.remask_fraction * len(candidates)))
    if count <= 0:
        return remasked
    keep_score = generation_logp[candidates].copy()
    if config.age_penalty:
        keep_score -= float(config.age_penalty) * np.maximum(0, step - generation_step[candidates])
    order = np.lexsort((candidates, keep_score))
    remasked[candidates[order[:count]]] = True
    return remasked


def _choose_block_probe_remask(
    denoiser: Denoiser,
    current: np.ndarray,
    unmasked: np.ndarray,
    design: np.ndarray,
    generation_logp: np.ndarray,
    generation_step: np.ndarray,
    step: int,
    config: DiffusionRunConfig,
) -> tuple[np.ndarray, int]:
    candidates = np.flatnonzero(unmasked & design)
    remasked = np.zeros_like(unmasked, dtype=bool)
    if len(candidates) == 0 or (step / config.steps) > config.remask_until:
        return remasked, 0
    remask_count = int(np.floor(config.remask_fraction * len(candidates)))
    if remask_count <= 0:
        return remasked, 0

    stored_score = generation_logp[candidates].copy()
    if config.age_penalty:
        stored_score -= float(config.age_penalty) * np.maximum(0, step - generation_step[candidates])
    stored_order = np.lexsort((candidates, stored_score))
    probe_count = min(len(candidates), max(remask_count, remask_count * max(1, int(config.block_probe_multiplier))))
    probe_indices = candidates[stored_order[:probe_count]]

    probe_current = current.copy()
    probe_current[probe_indices] = MASK_TOKEN
    probe_probs = _normalize_probs(denoiser.predict_proba(probe_current, step=step, total_steps=config.steps))
    current_tokens = np.clip(current[probe_indices], 0, len(AA_ALPHABET) - 1)
    keep_score = np.log(probe_probs[probe_indices, current_tokens] + 1e-8)
    probe_order = np.lexsort((probe_indices, keep_score))
    remasked[probe_indices[probe_order[:remask_count]]] = True
    return remasked, 1


def _seq_to_tokens(seq: str) -> np.ndarray:
    lookup = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}
    try:
        return np.asarray([lookup[aa] for aa in seq], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Unsupported amino acid {exc.args[0]!r} in sequence") from exc


def _tokens_to_seq(tokens: np.ndarray, native_tokens: np.ndarray) -> str:
    chars = []
    for token, native in zip(tokens, native_tokens):
        idx = int(native if token == MASK_TOKEN else token)
        chars.append(AA_ALPHABET[idx])
    return "".join(chars)


def _design_mask(length: int, design_mask: np.ndarray | None) -> np.ndarray:
    if design_mask is None:
        return np.ones(length, dtype=bool)
    design = np.asarray(design_mask, dtype=bool)
    if design.shape != (length,):
        raise ValueError(f"design_mask must have shape [{length}], got {design.shape}")
    return design


def _safe_mean(values: np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    return float(np.mean(values))
