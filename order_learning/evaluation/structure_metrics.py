"""Optional structure metrics."""

from __future__ import annotations

import numpy as np

from order_learning.features.extract_static_features import parse_ca_coordinates


def ca_rmsd(pdb_a: str, pdb_b: str, chain_id: str | None = None) -> float:
    coords_a = parse_ca_coordinates(pdb_a, chain_id).coords_ca
    coords_b = parse_ca_coordinates(pdb_b, chain_id).coords_ca
    if coords_a.shape != coords_b.shape:
        raise ValueError(f"Coordinate shapes differ: {coords_a.shape} vs {coords_b.shape}")
    centered_a = coords_a - coords_a.mean(axis=0, keepdims=True)
    centered_b = coords_b - coords_b.mean(axis=0, keepdims=True)
    cov = centered_a.T @ centered_b
    u, _, vh = np.linalg.svd(cov)
    rot = u @ vh
    aligned = centered_a @ rot
    return float(np.sqrt(np.mean(np.sum((aligned - centered_b) ** 2, axis=1))))


def mean_plddt_from_bfactors(pdb_path: str) -> float:
    values = []
    with open(pdb_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(("ATOM  ", "HETATM")):
                try:
                    values.append(float(line[60:66]))
                except ValueError:
                    pass
    return float(np.mean(values)) if values else float("nan")
