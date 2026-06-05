"""Create a synthetic cached benchmark for dry-run order experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from order_learning.features.extract_static_features import compute_contact_features


AA = np.asarray(list("ACDEFGHIKLMNPQRSTVWY"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-targets", default="experiments/synthetic_targets.csv")
    parser.add_argument("--features-cache", default="cache/synthetic_features")
    parser.add_argument("--pdb-dir", default="experiments/synthetic_pdbs")
    parser.add_argument("--num-targets", type=int, default=24)
    parser.add_argument("--min-length", type=int, default=28)
    parser.add_argument("--max-length", type=int, default=72)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    target_path = Path(args.out_targets)
    cache_dir = Path(args.features_cache)
    pdb_dir = Path(args.pdb_dir)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for target_idx in range(args.num_targets):
        length = int(rng.integers(args.min_length, args.max_length + 1))
        target_id = f"synthetic_{target_idx:03d}"
        split = _split_for_index(target_idx, args.num_targets)
        coords = _make_compact_trace(length, rng)
        native_seq = "".join(rng.choice(AA, size=length).tolist())
        features = _make_features(coords, rng)
        np.savez_compressed(cache_dir / f"{target_id}.npz", **features)
        metadata = {
            "target_id": target_id,
            "pdb_path": str(pdb_dir / f"{target_id}.pdb"),
            "chain_id": "A",
            "native_seq": native_seq,
            "split": split,
            "synthetic": True,
        }
        with (cache_dir / f"{target_id}.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        _write_pdb(pdb_dir / f"{target_id}.pdb", coords, native_seq)
        rows.append(metadata)

    with target_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["target_id", "pdb_path", "chain_id", "native_seq", "split"])
        writer.writeheader()
        writer.writerows({k: row[k] for k in writer.fieldnames} for row in rows)
    print(f"Wrote {len(rows)} synthetic targets to {target_path}")
    print(f"Wrote cached features to {cache_dir}")


def _split_for_index(index: int, total: int) -> str:
    train_cut = int(total * 0.5)
    val_cut = int(total * 0.8)
    if index < train_cut:
        return "train"
    if index < val_cut:
        return "val"
    return "debug"


def _make_compact_trace(length: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(length, dtype=np.float32)
    radius = rng.uniform(4.0, 7.5)
    pitch = rng.uniform(1.2, 2.2)
    wobble = rng.normal(0.0, 0.35, size=(length, 3)).astype(np.float32)
    coords = np.column_stack(
        [
            radius * np.cos(t * 0.75),
            radius * np.sin(t * 0.75),
            pitch * t / 3.0,
        ]
    ).astype(np.float32)
    bend = np.column_stack([np.zeros(length), 0.08 * t, 2.5 * np.sin(t / 9.0)]).astype(np.float32)
    return coords + bend + wobble


def _make_features(coords: np.ndarray, rng: np.random.Generator) -> dict:
    length = len(coords)
    contacts = compute_contact_features(coords, contact_threshold=8.0)
    center_dist = np.linalg.norm(coords - coords.mean(axis=0, keepdims=True), axis=1)
    center_norm = (center_dist - center_dist.min()) / max(float(center_dist.ptp()), 1e-6)
    rsa = np.clip(0.15 + 0.8 * center_norm + rng.normal(0.0, 0.08, size=length), 0.02, 0.98).astype(np.float32)
    burial = (1.0 - rsa).astype(np.float32)
    ss_labels = _synthetic_ss_labels(length, rng)
    ss3 = np.zeros((length, 3), dtype=np.float32)
    ss3[np.arange(length), ss_labels] = 1.0
    degree_norm = contacts["contact_degree"] / max(float(contacts["contact_degree"].max()), 1.0)
    entropy = np.clip(1.8 - 0.65 * burial - 0.35 * degree_norm + rng.normal(0.0, 0.15, size=length), 0.15, 2.9)
    pmax = np.clip(0.25 + 0.45 * (1.0 - entropy / 2.9), 0.05, 0.95).astype(np.float32)
    margin = np.clip(0.05 + 0.55 * pmax + rng.normal(0.0, 0.04, size=length), 0.01, 0.9).astype(np.float32)
    terminal_dist = (np.minimum(np.arange(length), length - 1 - np.arange(length)) / max(length, 1)).astype(np.float32)
    static_features = np.column_stack(
        [
            contacts["contact_degree"],
            contacts["weighted_degree"],
            contacts["knn_mean_dist"],
            rsa,
            burial,
            ss3,
            terminal_dist,
            entropy.astype(np.float32),
            pmax,
            margin,
        ]
    ).astype(np.float32)
    return {
        "coords_ca": coords.astype(np.float32),
        "contact_adj": contacts["contact_adj"],
        "edge_index": contacts["edge_index"],
        "dist_ca": contacts["dist_ca"],
        "contact_degree": contacts["contact_degree"],
        "weighted_degree": contacts["weighted_degree"],
        "knn_mean_dist": contacts["knn_mean_dist"],
        "rsa": rsa,
        "burial": burial,
        "ss3": ss3,
        "terminal_dist": terminal_dist,
        "entropy": entropy.astype(np.float32),
        "pmax": pmax,
        "margin": margin,
        "static_features": static_features,
        "static_feature_names": np.asarray(
            [
                "contact_degree",
                "weighted_degree",
                "knn_mean_dist",
                "rsa",
                "burial",
                "ss_H",
                "ss_E",
                "ss_C",
                "terminal_dist",
                "entropy",
                "pmax",
                "margin",
            ]
        ),
    }


def _synthetic_ss_labels(length: int, rng: np.random.Generator) -> np.ndarray:
    labels = np.empty(length, dtype=np.int64)
    pos = 0
    while pos < length:
        block = int(rng.integers(4, 11))
        label = int(rng.choice([0, 1, 2], p=[0.45, 0.25, 0.30]))
        labels[pos : min(length, pos + block)] = label
        pos += block
    return labels


def _write_pdb(path: Path, coords: np.ndarray, sequence: str) -> None:
    aa1_to_aa3 = {
        "A": "ALA",
        "C": "CYS",
        "D": "ASP",
        "E": "GLU",
        "F": "PHE",
        "G": "GLY",
        "H": "HIS",
        "I": "ILE",
        "K": "LYS",
        "L": "LEU",
        "M": "MET",
        "N": "ASN",
        "P": "PRO",
        "Q": "GLN",
        "R": "ARG",
        "S": "SER",
        "T": "THR",
        "V": "VAL",
        "W": "TRP",
        "Y": "TYR",
    }
    lines = []
    for idx, (coord, aa) in enumerate(zip(coords, sequence), start=1):
        x, y, z = coord
        lines.append(
            f"ATOM  {idx:5d}  CA  {aa1_to_aa3[aa]} A{idx:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00           C"
        )
    lines.extend(["TER", "END"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
