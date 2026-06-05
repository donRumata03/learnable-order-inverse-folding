"""Feature cache CLI and helpers."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .extract_static_features import build_target_features


def read_targets(path: str | Path, split: str | None = None) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if split:
        rows = [row for row in rows if row.get("split") == split]
    required = {"target_id", "pdb_path", "chain_id", "native_seq", "split"}
    missing = required - set(rows[0].keys()) if rows else set()
    if missing:
        raise ValueError(f"Targets CSV missing columns: {sorted(missing)}")
    return rows


def target_cache_path(cache_dir: str | Path, target_id: str) -> Path:
    return Path(cache_dir) / f"{target_id}.npz"


def cache_target(
    target: dict[str, str],
    cache_dir: str | Path,
    contact_threshold: float = 8.0,
    overwrite: bool = False,
) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_cache_path(cache_dir, target["target_id"])
    if out_path.exists() and not overwrite:
        return out_path
    features = build_target_features(
        target["pdb_path"],
        target.get("chain_id") or None,
        target.get("native_seq") or None,
        contact_threshold=contact_threshold,
    )
    arrays = {k: v for k, v in features.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(out_path, **arrays)
    metadata = {
        "target_id": target["target_id"],
        "pdb_path": target["pdb_path"],
        "chain_id": target.get("chain_id", ""),
        "native_seq": str(features["native_seq"]),
        "split": target.get("split", ""),
        "contact_threshold": contact_threshold,
    }
    with out_path.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return out_path


def cache_targets(
    targets: Iterable[dict[str, str]],
    cache_dir: str | Path,
    contact_threshold: float = 8.0,
    overwrite: bool = False,
) -> list[Path]:
    return [cache_target(t, cache_dir, contact_threshold=contact_threshold, overwrite=overwrite) for t in targets]


def load_cached_features(cache_dir: str | Path, target_id: str) -> dict[str, np.ndarray | str]:
    path = target_cache_path(cache_dir, target_id)
    if not path.exists():
        raise FileNotFoundError(f"No cached features found for {target_id}: {path}")
    data = np.load(path, allow_pickle=False)
    features: dict[str, np.ndarray | str] = {key: data[key] for key in data.files}
    metadata_path = path.with_suffix(".json")
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        features.update(metadata)
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache order-learning target features.")
    parser.add_argument("--targets", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--out", required=True, dest="cache_dir")
    parser.add_argument("--contact-threshold", type=float, default=8.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows = read_targets(args.targets, split=args.split)
    paths = cache_targets(
        rows,
        args.cache_dir,
        contact_threshold=args.contact_threshold,
        overwrite=args.overwrite,
    )
    print(f"Cached {len(paths)} target(s) in {args.cache_dir}")


if __name__ == "__main__":
    main()
