"""Hand-crafted decoding-order heuristics."""

from __future__ import annotations

import numpy as np

from .weighted_greedy import designable_mask, dynamic_values, weighted_greedy_order, zscore


ORDER_NAMES = [
    "proteinmpnn_random",
    "seq_N_to_C",
    "seq_C_to_N",
    "easy_first",
    "hard_first",
    "pmax_first",
    "margin_first",
    "degree_first",
    "core_first",
    "surface_first",
    "ss_structured_first",
    "frontier_degree",
    "frontier_core",
    "manual_mixed",
]


def make_order(
    name: str,
    features: dict,
    contact_graph: np.ndarray | None = None,
    design_mask: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    length = _feature_length(features)
    if contact_graph is not None:
        features = dict(features)
        features["contact_adj"] = np.asarray(contact_graph, dtype=np.float32)
    mask = designable_mask(length, design_mask)
    indices = np.flatnonzero(mask)
    rng = np.random.default_rng(seed)

    if name == "proteinmpnn_random":
        order = indices.copy()
        rng.shuffle(order)
        return order.astype(np.int64)
    if name == "seq_N_to_C":
        return indices.astype(np.int64)
    if name == "seq_C_to_N":
        return indices[::-1].astype(np.int64)
    if name == "easy_first":
        return _sort_by(features, mask, "entropy", descending=False)
    if name == "hard_first":
        return _sort_by(features, mask, "entropy", descending=True)
    if name == "pmax_first":
        return _sort_by(features, mask, "pmax", descending=True)
    if name == "margin_first":
        return _sort_by(features, mask, "margin", descending=True)
    if name == "degree_first":
        return _sort_by(features, mask, "contact_degree", descending=True)
    if name == "core_first":
        return _sort_by(features, mask, "burial", descending=True)
    if name == "surface_first":
        return _sort_by(features, mask, "burial", descending=False)
    if name == "ss_structured_first":
        return _ss_structured_first(features, mask)
    if name == "frontier_degree":
        return _frontier_greedy(features, mask, mode="degree")
    if name == "frontier_core":
        return _frontier_greedy(features, mask, mode="core")
    if name == "manual_mixed":
        weights = np.asarray([0.5, 0.0, 0.0, 1.0, 0.0, 1.0, 0.2, 0.2, 0.0, 0.0, 0.5, 0.0, 0.0])
        return weighted_greedy_order(features, weights, design_mask=mask, seed=seed, normalize=True)
    raise ValueError(f"Unknown order heuristic {name!r}. Available: {', '.join(ORDER_NAMES)}")


def _sort_by(features: dict, mask: np.ndarray, key: str, descending: bool) -> np.ndarray:
    length = len(mask)
    values = np.asarray(features.get(key, np.zeros(length)), dtype=np.float32)
    values = np.nan_to_num(values, nan=-np.inf if descending else np.inf)
    score = -values if descending else values
    order = np.lexsort((np.arange(length), score))
    return order[mask[order]].astype(np.int64)


def _ss_structured_first(features: dict, mask: np.ndarray) -> np.ndarray:
    length = len(mask)
    ss3 = np.asarray(features.get("ss3", np.column_stack([np.zeros(length), np.zeros(length), np.ones(length)])))
    structured = (ss3[:, 0] + ss3[:, 1]) > 0.5
    burial = np.asarray(features.get("burial", np.zeros(length)), dtype=np.float32)
    degree = np.asarray(features.get("contact_degree", np.zeros(length)), dtype=np.float32)
    order = np.lexsort((np.arange(length), -degree, -burial, -structured.astype(np.float32)))
    return order[mask[order]].astype(np.int64)


def _frontier_greedy(features: dict, mask: np.ndarray, mode: str) -> np.ndarray:
    length = len(mask)
    selected = np.zeros(length, dtype=bool)
    order: list[int] = []
    degree = zscore(np.asarray(features.get("contact_degree", np.zeros(length)), dtype=np.float32), mask=mask)
    burial = zscore(np.asarray(features.get("burial", np.zeros(length)), dtype=np.float32), mask=mask)
    for step in range(int(mask.sum())):
        dyn = dynamic_values(features, selected)
        frontier = zscore(dyn["frontier_frac"], mask=mask)
        if mode == "degree":
            scores = degree + 0.75 * frontier
        elif mode == "core":
            scores = burial + 0.75 * frontier
        else:
            raise ValueError(mode)
        if step == 0:
            scores = degree if mode == "degree" else burial
        scores[~mask | selected] = -np.inf
        idx = int(np.lexsort((np.arange(length), -scores))[0])
        selected[idx] = True
        order.append(idx)
    return np.asarray(order, dtype=np.int64)


def _feature_length(features: dict) -> int:
    for key in ("coords_ca", "contact_degree", "entropy", "rsa", "burial", "terminal_dist", "ss3"):
        if key in features:
            return int(len(features[key]))
    raise ValueError("Cannot infer target length from features")
