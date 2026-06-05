"""Small helpers for decoding-order overrides.

Real ProteinMPNN integration should add one optional argument to the original
sample method:

    decoding_order_override=None

At the point where ProteinMPNN currently constructs ``decoding_order`` from
random noise and masks, replace it with the normalized override when provided.
The default path should be untouched.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np


class BackendUnavailable(RuntimeError):
    """Raised when a real ProteinMPNN backend does not expose the requested hook."""


def normalize_order(order, length: int | None = None, design_mask=None) -> np.ndarray:
    order = np.asarray(order, dtype=np.int64)
    if order.ndim != 1:
        raise ValueError("order must be a one-dimensional array of residue indices")
    if length is not None:
        if np.any(order < 0) or np.any(order >= length):
            raise ValueError(f"order contains indices outside [0, {length})")
        expected = set(np.flatnonzero(np.ones(length, dtype=bool) if design_mask is None else np.asarray(design_mask, dtype=bool)))
        seen = set(int(i) for i in order)
        if seen != expected:
            missing = sorted(expected - seen)
            extra = sorted(seen - expected)
            raise ValueError(f"order does not match designable residues; missing={missing}, extra={extra}")
    if len(np.unique(order)) != len(order):
        raise ValueError("order contains duplicate residue indices")
    return order


def backend_accepts_order_override(model: Any) -> bool:
    if not hasattr(model, "sample"):
        return False
    try:
        signature = inspect.signature(model.sample)
    except (TypeError, ValueError):
        return False
    return "decoding_order_override" in signature.parameters


def proteinmpnn_patch_note() -> str:
    return (
        "Patch ProteinMPNN.sample with optional decoding_order_override. "
        "When provided, validate it and assign decoding_order from the override "
        "instead of argsort(random_noise * chain_mask). The same order must be "
        "used in the autoregressive loop. Teacher-forced scoring additionally "
        "needs a step-wise decode/logit hook or a score_native_with_order method."
    )
