"""Run hand-crafted order heuristics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from order_learning.evaluation.cheap_metrics import order_diagnostics, recovery_by_regions
from order_learning.features.cache_features import cache_target, load_cached_features, read_targets
from order_learning.orders.heuristics import ORDER_NAMES, make_order
from order_learning.proteinmpnn_adapter import BackendUnavailable, MockProteinMPNNSampler, sample_with_order


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--split", default="debug")
    parser.add_argument("--orders", default=",".join(ORDER_NAMES))
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--features-cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--contact-threshold", type=float, default=8.0)
    parser.add_argument("--mock", action="store_true", help="Use mock sampler instead of ProteinMPNN backend.")
    args = parser.parse_args()

    rows = read_targets(args.targets, split=args.split)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    order_names = [name.strip() for name in args.orders.split(",") if name.strip()]
    sampler = MockProteinMPNNSampler()

    sample_rows = []
    order_rows = []
    fasta_lines = []
    for target in rows:
        cache_target(target, args.features_cache, contact_threshold=args.contact_threshold, overwrite=False)
        features = load_cached_features(args.features_cache, target["target_id"])
        native_seq = str(features.get("native_seq", target["native_seq"]))
        batch = {"native_seq": native_seq, "features": features}
        for order_name in order_names:
            order = make_order(order_name, features, seed=args.seed)
            diagnostics = order_diagnostics(order, features)
            order_rows.append({"target_id": target["target_id"], "order_name": order_name, "order": " ".join(map(str, order)), **diagnostics})
            try:
                result = sample_with_order(
                    sampler,
                    batch,
                    order,
                    temperature=args.temperature,
                    num_samples=args.num_samples,
                    seed=args.seed,
                )
            except BackendUnavailable as exc:
                raise SystemExit(str(exc))
            for sample_id, sequence in enumerate(result["sequences"]):
                metrics = recovery_by_regions(native_seq, sequence, features)
                row = {
                    "target_id": target["target_id"],
                    "order_name": order_name,
                    "seed": args.seed,
                    "temperature": args.temperature,
                    "sample_id": sample_id,
                    "sequence": sequence,
                    "native_seq": native_seq,
                    **metrics,
                }
                sample_rows.append(row)
                fasta_lines.extend([f">{target['target_id']}|{order_name}|seed={args.seed}|sample={sample_id}", sequence])

    _write_csv(out_dir / "samples.csv", sample_rows)
    _write_csv(out_dir / "orders.csv", order_rows)
    with (out_dir / "samples.fasta").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(fasta_lines) + ("\n" if fasta_lines else ""))
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)
    print(f"Wrote {len(sample_rows)} samples to {out_dir}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
