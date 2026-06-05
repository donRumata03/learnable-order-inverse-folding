"""Teacher-forced native scoring adapter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .order_override import BackendUnavailable, normalize_order, proteinmpnn_patch_note


AA_TO_INDEX = {aa: idx for idx, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}


def score_native_with_order(model, batch, native_seq: str, order, **kwargs) -> dict:
    """Score a native sequence under a supplied teacher-forced order.

    The real backend can expose either:
    - ``score_native_with_order(batch, native_seq, order, **kwargs)``, or
    - ``init_decode_state`` and ``decode_step_logits`` hooks for step-wise
      teacher forcing.
    """

    order = normalize_order(order, length=len(native_seq), design_mask=kwargs.pop("design_mask", None))
    if hasattr(model, "score_native_with_order"):
        return model.score_native_with_order(batch, native_seq, order, **kwargs)
    if hasattr(model, "init_decode_state") and hasattr(model, "decode_step_logits"):
        return _score_stepwise_backend(model, batch, native_seq, order, **kwargs)
    raise BackendUnavailable(
        "ProteinMPNN teacher-forced order scoring is not exposed by this backend. "
        + proteinmpnn_patch_note()
    )


def _score_stepwise_backend(model, batch, native_seq: str, order: np.ndarray, **kwargs) -> dict:
    state = model.init_decode_state(batch, **kwargs)
    per_residue = np.full(len(native_seq), np.nan, dtype=np.float32)
    generated = {}
    for position in order:
        logits = model.decode_step_logits(state, int(position), generated, **kwargs)
        if hasattr(logits, "detach"):
            import torch

            log_probs = torch.log_softmax(logits, dim=-1).detach().cpu().numpy()
        else:
            logits = np.asarray(logits, dtype=np.float32)
            shifted = logits - np.max(logits)
            probs = np.exp(shifted) / np.exp(shifted).sum()
            log_probs = np.log(np.maximum(probs, 1e-8))
        aa_idx = AA_TO_INDEX[native_seq[int(position)]]
        per_residue[int(position)] = -float(log_probs[aa_idx])
        generated[int(position)] = native_seq[int(position)]
        if hasattr(model, "update_decode_state"):
            state = model.update_decode_state(state, int(position), aa_idx, **kwargs)
    return {"mean_nll": float(np.nanmean(per_residue)), "per_residue_nll": per_residue}


@dataclass
class MockFeatureNativeScorer:
    """Feature-based native NLL surrogate for dry-run CMA/LO-ARM loops."""

    frontier_bonus: float = 0.35

    def score_native_with_order(self, batch, native_seq: str, order, **kwargs) -> dict:
        features = batch.get("features", batch)
        length = len(native_seq)
        order = normalize_order(order, length=length, design_mask=kwargs.get("design_mask"))
        entropy = np.asarray(features.get("entropy", np.zeros(length)), dtype=np.float32)
        degree = np.asarray(features.get("contact_degree", np.zeros(length)), dtype=np.float32)
        degree = degree / max(float(degree.max()), 1.0)
        selected = np.zeros(length, dtype=bool)
        contact_adj = np.asarray(features.get("contact_adj", np.zeros((length, length))), dtype=np.float32)
        per_residue = np.zeros(length, dtype=np.float32)
        for step, idx in enumerate(order):
            frontier = contact_adj[int(idx), selected].sum() / max(contact_adj[int(idx)].sum(), 1.0)
            per_residue[int(idx)] = 1.0 + entropy[int(idx)] - 0.1 * degree[int(idx)] - self.frontier_bonus * frontier
            selected[int(idx)] = True
        return {"mean_nll": float(np.nanmean(per_residue)), "per_residue_nll": per_residue}
