"""Aggregate cheap metrics for generated samples."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from order_learning.evaluation.aggregate import aggregate_samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--prepare-fasta", action="store_true")
    args = parser.parse_args()

    rows = aggregate_samples(args.samples)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["target_id", "order_name", "mean_pairwise_hamming", "unique_sequence_fraction", "aa_composition_kl"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote aggregate metrics to {out}")


if __name__ == "__main__":
    main()
