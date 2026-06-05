"""ProteinMPNN probability feature hooks.

The MVP only requires inference-time, backbone-only probabilities. Real
ProteinMPNN integrations can provide an unconditional probability matrix with
shape [L, 20]. Native-conditioned conditional probabilities should not be used
as order-policy features.
"""

from __future__ import annotations

import numpy as np


def neutral_backbone_probs(length: int, alphabet_size: int = 20) -> np.ndarray:
    probs = np.full((length, alphabet_size), 1.0 / alphabet_size, dtype=np.float32)
    return probs


def extract_backbone_only_probs(model, batch) -> np.ndarray:
    """Return ProteinMPNN backbone-only probabilities if the backend exposes them."""

    if hasattr(model, "backbone_only_probs"):
        probs = model.backbone_only_probs(batch)
        if hasattr(probs, "detach"):
            probs = probs.detach().cpu().numpy()
        return np.asarray(probs, dtype=np.float32)
    raise NotImplementedError(
        "ProteinMPNN backbone-only probability extraction is not exposed by this backend. "
        "Provide model.backbone_only_probs(batch) or cache neutral/mock probabilities."
    )
