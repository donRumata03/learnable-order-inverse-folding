"""Weighted greedy order construction."""

from __future__ import annotations

import numpy as np


FEATURE_NAMES = [
    "neg_entropy",
    "pmax",
    "margin",
    "contact_degree",
    "weighted_degree",
    "burial",
    "ss_H",
    "ss_E",
    "ss_C",
    "frontier_count",
    "frontier_frac",
    "neg_min_dist_to_generated",
    "terminal_dist",
]

CONTINUOUS_FEATURES = {
    "neg_entropy",
    "pmax",
    "margin",
    "contact_degree",
    "weighted_degree",
    "burial",
    "frontier_count",
    "frontier_frac",
    "neg_min_dist_to_generated",
    "terminal_dist",
}


def designable_mask(length: int, design_mask: np.ndarray | None = None) -> np.ndarray:
    if design_mask is None:
        return np.ones(length, dtype=bool)
    mask = np.asarray(design_mask, dtype=bool)
    if mask.shape != (length,):
        raise ValueError(f"design_mask must have shape [{length}], got {mask.shape}")
    return mask


def zscore(values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    out = np.zeros_like(values, dtype=np.float32)
    valid = np.isfinite(values)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if not np.any(valid):
        return out
    mean = float(values[valid].mean())
    std = float(values[valid].std())
    if std < 1e-8:
        return out
    out[valid] = (values[valid] - mean) / std
    out[~valid] = 0.0
    return out


def dynamic_values(features: dict, selected_mask: np.ndarray) -> dict[str, np.ndarray]:
    length = len(selected_mask)
    contact_adj = np.asarray(features.get("contact_adj", np.zeros((length, length))), dtype=np.float32)
    contact_degree = np.asarray(features.get("contact_degree", contact_adj.sum(axis=1)), dtype=np.float32)
    frontier_count = contact_adj @ selected_mask.astype(np.float32)
    frontier_frac = frontier_count / np.maximum(contact_degree, 1.0)
    coords = features.get("coords_ca")
    if coords is not None and np.any(selected_mask):
        coords = np.asarray(coords, dtype=np.float32)
        generated = coords[selected_mask]
        dist = np.sqrt(((coords[:, None, :] - generated[None, :, :]) ** 2).sum(axis=-1))
        min_dist = dist.min(axis=1).astype(np.float32)
    else:
        min_dist = np.zeros(length, dtype=np.float32)
    return {
        "frontier_count": frontier_count.astype(np.float32),
        "frontier_frac": frontier_frac.astype(np.float32),
        "neg_min_dist_to_generated": (-min_dist).astype(np.float32),
    }


def feature_matrix(
    features: dict,
    selected_mask: np.ndarray,
    design_mask: np.ndarray | None = None,
    normalize: bool = True,
) -> np.ndarray:
    length = len(selected_mask)
    mask = designable_mask(length, design_mask)
    ss3 = np.asarray(features.get("ss3", np.column_stack([np.zeros(length), np.zeros(length), np.ones(length)])))
    raw = {
        "neg_entropy": -np.asarray(features.get("entropy", np.zeros(length)), dtype=np.float32),
        "pmax": np.asarray(features.get("pmax", np.ones(length)), dtype=np.float32),
        "margin": np.asarray(features.get("margin", np.ones(length)), dtype=np.float32),
        "contact_degree": np.asarray(features.get("contact_degree", np.zeros(length)), dtype=np.float32),
        "weighted_degree": np.asarray(features.get("weighted_degree", np.zeros(length)), dtype=np.float32),
        "burial": np.asarray(features.get("burial", np.full(length, 0.5)), dtype=np.float32),
        "ss_H": ss3[:, 0].astype(np.float32),
        "ss_E": ss3[:, 1].astype(np.float32),
        "ss_C": ss3[:, 2].astype(np.float32),
        "terminal_dist": np.asarray(features.get("terminal_dist", np.zeros(length)), dtype=np.float32),
    }
    raw.update(dynamic_values(features, selected_mask))
    columns = []
    for name in FEATURE_NAMES:
        values = raw[name]
        if normalize and name in CONTINUOUS_FEATURES:
            values = zscore(values, mask=mask)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        columns.append(values.astype(np.float32))
    return np.column_stack(columns).astype(np.float32)


def weighted_greedy_order(
    features: dict,
    weights: np.ndarray,
    design_mask: np.ndarray | None = None,
    seed: int = 0,
    normalize: bool = True,
) -> np.ndarray:
    if isinstance(features, WeightedGreedyCache):
        return weighted_greedy_order_cached(features, weights)
    del seed
    length = _feature_length(features)
    mask = designable_mask(length, design_mask)
    weights = np.asarray(weights, dtype=np.float32)
    if weights.shape != (len(FEATURE_NAMES),):
        raise ValueError(f"weights must have shape [{len(FEATURE_NAMES)}], got {weights.shape}")
    selected = np.zeros(length, dtype=bool)
    order: list[int] = []
    for _ in range(int(mask.sum())):
        fm = feature_matrix(features, selected, design_mask=mask, normalize=normalize)
        scores = fm @ weights
        scores[~mask | selected] = -np.inf
        # Stable deterministic tie-break by lower residue index.
        idx = int(np.lexsort((np.arange(length), -scores))[0])
        selected[idx] = True
        order.append(idx)
    return np.asarray(order, dtype=np.int64)


class WeightedGreedyCache:
    """NumPy feature cache for repeated weighted-greedy order searches."""

    def __init__(self, features: dict, design_mask: np.ndarray | None = None, normalize: bool = True):
        length = _feature_length(features)
        self.length = length
        self.mask = designable_mask(length, design_mask)
        self.normalize = normalize
        self.contact_adj = np.asarray(features.get("contact_adj", np.zeros((length, length))), dtype=np.float32)
        self.contact_degree_raw = np.asarray(features.get("contact_degree", self.contact_adj.sum(axis=1)), dtype=np.float32)
        coords = np.asarray(features.get("coords_ca", np.zeros((length, 3))), dtype=np.float32)
        diff = coords[:, None, :] - coords[None, :, :]
        self.dist_ca = np.sqrt(np.sum(diff * diff, axis=-1)).astype(np.float32)
        self.static_matrix = self._build_static_matrix(features)

    def _build_static_matrix(self, features: dict) -> np.ndarray:
        length = self.length
        ss3 = np.asarray(features.get("ss3", np.column_stack([np.zeros(length), np.zeros(length), np.ones(length)])))
        raw = {
            "neg_entropy": -np.asarray(features.get("entropy", np.zeros(length)), dtype=np.float32),
            "pmax": np.asarray(features.get("pmax", np.ones(length)), dtype=np.float32),
            "margin": np.asarray(features.get("margin", np.ones(length)), dtype=np.float32),
            "contact_degree": np.asarray(features.get("contact_degree", np.zeros(length)), dtype=np.float32),
            "weighted_degree": np.asarray(features.get("weighted_degree", np.zeros(length)), dtype=np.float32),
            "burial": np.asarray(features.get("burial", np.full(length, 0.5)), dtype=np.float32),
            "ss_H": ss3[:, 0].astype(np.float32),
            "ss_E": ss3[:, 1].astype(np.float32),
            "ss_C": ss3[:, 2].astype(np.float32),
            "terminal_dist": np.asarray(features.get("terminal_dist", np.zeros(length)), dtype=np.float32),
        }
        matrix = np.zeros((length, len(FEATURE_NAMES)), dtype=np.float32)
        for name, values in raw.items():
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
            if self.normalize and name in CONTINUOUS_FEATURES:
                values = zscore(values, mask=self.mask)
            matrix[:, FEATURE_NAMES.index(name)] = values.astype(np.float32)
        return matrix

    def matrix_from_dynamic(self, frontier_count: np.ndarray, neg_min_dist: np.ndarray) -> np.ndarray:
        matrix = self.static_matrix.copy()
        frontier_frac = frontier_count / np.maximum(self.contact_degree_raw, 1.0)
        if self.normalize:
            frontier_count = zscore(frontier_count, mask=self.mask)
            frontier_frac = zscore(frontier_frac, mask=self.mask)
            neg_min_dist = zscore(neg_min_dist, mask=self.mask)
        matrix[:, FEATURE_NAMES.index("frontier_count")] = np.nan_to_num(frontier_count, nan=0.0)
        matrix[:, FEATURE_NAMES.index("frontier_frac")] = np.nan_to_num(frontier_frac, nan=0.0)
        matrix[:, FEATURE_NAMES.index("neg_min_dist_to_generated")] = np.nan_to_num(neg_min_dist, nan=0.0)
        return matrix


def weighted_greedy_order_cached(cache: WeightedGreedyCache, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float32)
    if weights.shape != (len(FEATURE_NAMES),):
        raise ValueError(f"weights must have shape [{len(FEATURE_NAMES)}], got {weights.shape}")
    selected = np.zeros(cache.length, dtype=bool)
    frontier_count = np.zeros(cache.length, dtype=np.float32)
    min_dist = np.full(cache.length, np.inf, dtype=np.float32)
    neg_min_dist = np.zeros(cache.length, dtype=np.float32)
    order: list[int] = []
    for _ in range(int(cache.mask.sum())):
        fm = cache.matrix_from_dynamic(frontier_count, neg_min_dist)
        scores = fm @ weights
        scores[~cache.mask | selected] = -np.inf
        idx = int(np.lexsort((np.arange(cache.length), -scores))[0])
        selected[idx] = True
        frontier_count = frontier_count + cache.contact_adj[:, idx]
        min_dist = np.minimum(min_dist, cache.dist_ca[:, idx])
        neg_min_dist = -min_dist
        order.append(idx)
    return np.asarray(order, dtype=np.int64)


def _feature_length(features: dict) -> int:
    for key in ("coords_ca", "contact_degree", "entropy", "rsa", "burial", "terminal_dist", "ss3"):
        if key in features:
            return int(len(features[key]))
    raise ValueError("Cannot infer target length from features")
