"""Cheap sequence and order metrics."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def sequence_recovery(native_seq: str, designed_seq: str, mask: np.ndarray | None = None) -> float:
    if len(native_seq) != len(designed_seq):
        raise ValueError("Sequences must have the same length")
    valid = np.ones(len(native_seq), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not np.any(valid):
        return float("nan")
    matches = np.fromiter((a == b for a, b in zip(native_seq, designed_seq)), dtype=bool, count=len(native_seq))
    return float(matches[valid].mean())


def recovery_by_regions(native_seq: str, designed_seq: str, features: dict) -> dict[str, float]:
    length = len(native_seq)
    rsa = np.asarray(features.get("rsa", np.full(length, 0.5)), dtype=np.float32)
    ss3 = np.asarray(features.get("ss3", np.column_stack([np.zeros(length), np.zeros(length), np.ones(length)])))
    degree = np.asarray(features.get("contact_degree", np.zeros(length)), dtype=np.float32)
    threshold = np.quantile(degree, 0.75) if length else 0.0
    return {
        "recovery": sequence_recovery(native_seq, designed_seq),
        "recovery_core": sequence_recovery(native_seq, designed_seq, rsa < 0.2),
        "recovery_surface": sequence_recovery(native_seq, designed_seq, rsa > 0.5),
        "recovery_H": sequence_recovery(native_seq, designed_seq, ss3[:, 0] > 0.5),
        "recovery_E": sequence_recovery(native_seq, designed_seq, ss3[:, 1] > 0.5),
        "recovery_C": sequence_recovery(native_seq, designed_seq, ss3[:, 2] > 0.5),
        "recovery_high_degree": sequence_recovery(native_seq, designed_seq, degree >= threshold),
    }


def pairwise_hamming(sequences: list[str]) -> float:
    if len(sequences) < 2:
        return 0.0
    lengths = {len(seq) for seq in sequences}
    if len(lengths) != 1:
        raise ValueError("All sequences must have the same length")
    dists = []
    for i in range(len(sequences)):
        for j in range(i + 1, len(sequences)):
            dists.append(1.0 - sequence_recovery(sequences[i], sequences[j]))
    return float(np.mean(dists))


def unique_fraction(sequences: list[str]) -> float:
    if not sequences:
        return 0.0
    return float(len(set(sequences)) / len(sequences))


def amino_acid_composition_kl(sequences: list[str], reference_seq: str | None = None) -> float:
    if not sequences:
        return 0.0
    generated = Counter("".join(sequences))
    total_gen = sum(generated.values())
    if reference_seq:
        reference = Counter(reference_seq)
    else:
        reference = Counter({aa: 1 for aa in AA_ALPHABET})
    total_ref = sum(reference.values())
    kl = 0.0
    for aa in AA_ALPHABET:
        p = (generated.get(aa, 0) + 1e-6) / (total_gen + 1e-6 * len(AA_ALPHABET))
        q = (reference.get(aa, 0) + 1e-6) / (total_ref + 1e-6 * len(AA_ALPHABET))
        kl += p * math.log(p / q)
    return float(kl)


def group_sequence_metrics(sequences: list[str], native_seq: str | None = None) -> dict[str, float]:
    return {
        "mean_pairwise_hamming": pairwise_hamming(sequences),
        "unique_sequence_fraction": unique_fraction(sequences),
        "aa_composition_kl": amino_acid_composition_kl(sequences, native_seq),
    }


def order_diagnostics(order: np.ndarray, features: dict) -> dict[str, float]:
    order = np.asarray(order, dtype=np.int64)
    length = _feature_length(features)
    rank = np.full(length, np.nan, dtype=np.float32)
    rank[order] = np.arange(len(order), dtype=np.float32)
    rsa = np.asarray(features.get("rsa", np.full(length, 0.5)), dtype=np.float32)
    degree = np.asarray(features.get("contact_degree", np.zeros(length)), dtype=np.float32)
    entropy = np.asarray(features.get("entropy", np.zeros(length)), dtype=np.float32)
    ss3 = np.asarray(features.get("ss3", np.column_stack([np.zeros(length), np.zeros(length), np.ones(length)])))
    degree_threshold = np.quantile(degree, 0.75) if length else 0.0
    return {
        "mean_rank_core": _masked_mean(rank, rsa < 0.2),
        "mean_rank_high_degree": _masked_mean(rank, degree >= degree_threshold),
        "mean_rank_H": _masked_mean(rank, ss3[:, 0] > 0.5),
        "mean_rank_E": _masked_mean(rank, ss3[:, 1] > 0.5),
        "mean_rank_C": _masked_mean(rank, ss3[:, 2] > 0.5),
        "spearman_rank_rsa": spearman(rank, rsa),
        "spearman_rank_contact_degree": spearman(rank, degree),
        "spearman_rank_entropy": spearman(rank, entropy),
        "frontier_connectivity_auc": frontier_connectivity_auc(order, features),
    }


def frontier_connectivity_auc(order: np.ndarray, features: dict) -> float:
    contact_adj = np.asarray(features.get("contact_adj", np.zeros((_feature_length(features), _feature_length(features)))))
    selected = np.zeros(contact_adj.shape[0], dtype=bool)
    values = []
    for idx in np.asarray(order, dtype=np.int64):
        values.append(float(contact_adj[idx, selected].sum()))
        selected[idx] = True
    return float(np.mean(values)) if values else 0.0


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float("nan")
    xr = _rankdata(x[valid])
    yr = _rankdata(y[valid])
    if xr.std() < 1e-12 or yr.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
    if not np.any(valid):
        return float("nan")
    return float(np.mean(values[valid]))


def _feature_length(features: dict) -> int:
    for key in ("coords_ca", "contact_degree", "entropy", "rsa", "burial", "terminal_dist", "ss3"):
        if key in features:
            return int(len(features[key]))
    raise ValueError("Cannot infer target length from features")
