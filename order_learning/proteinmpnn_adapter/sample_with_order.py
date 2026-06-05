"""Sampling adapter for ProteinMPNN with explicit residue orders."""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np

from .order_override import BackendUnavailable, backend_accepts_order_override, normalize_order


AA_ALPHABET = np.asarray(list("ACDEFGHIKLMNPQRSTVWY"))


def sample_with_order(
    model,
    batch,
    order,
    temperature: float = 0.1,
    num_samples: int = 1,
    **kwargs,
):
    length = _infer_length(batch, order)
    order = normalize_order(order, length=length, design_mask=kwargs.pop("design_mask", None))
    if hasattr(model, "sample_with_order"):
        return model.sample_with_order(batch, order, temperature=temperature, num_samples=num_samples, **kwargs)
    if backend_accepts_order_override(model):
        signature = inspect.signature(model.sample)
        call_kwargs = dict(kwargs)
        if "temperature" in signature.parameters:
            call_kwargs["temperature"] = temperature
        if "num_samples" in signature.parameters:
            call_kwargs["num_samples"] = num_samples
        call_kwargs["decoding_order_override"] = order
        return model.sample(batch, **call_kwargs)
    raise BackendUnavailable(
        "ProteinMPNN backend does not expose sample(..., decoding_order_override=...). "
        "Patch sample() or provide model.sample_with_order()."
    )


@dataclass
class MockProteinMPNNSampler:
    """Small deterministic sampler for dry-runs.

    It does not emulate ProteinMPNN probabilities. It only creates repeatable
    sequence records so the harness, metrics, and output plumbing can be tested.
    """

    mutation_rate: float = 0.1
    alphabet: str = "ACDEFGHIKLMNPQRSTVWY"

    def sample_with_order(self, batch, order, temperature: float = 0.1, num_samples: int = 1, seed: int = 0, **kwargs):
        native = batch.get("native_seq") or batch.get("sequence")
        if native is None:
            native = "A" * len(order)
        rng = np.random.default_rng(seed)
        sequences = []
        alphabet = np.asarray(list(self.alphabet))
        rate = min(1.0, max(0.0, self.mutation_rate + float(temperature) * 0.1))
        for _ in range(num_samples):
            chars = list(native)
            for idx in order:
                if rng.random() < rate:
                    chars[int(idx)] = str(rng.choice(alphabet))
            sequences.append("".join(chars))
        return {"sequences": sequences, "order": np.asarray(order, dtype=np.int64)}


def _infer_length(batch, order) -> int:
    if isinstance(batch, dict):
        for key in ("native_seq", "sequence"):
            if key in batch and batch[key] is not None:
                return len(batch[key])
        for key in ("coords_ca", "X"):
            if key in batch and batch[key] is not None:
                return int(len(batch[key]))
    return int(np.max(order) + 1) if len(order) else 0
