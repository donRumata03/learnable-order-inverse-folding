"""Aggregate saved sample CSVs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .cheap_metrics import group_sequence_metrics


def aggregate_samples(samples_csv: str | Path) -> list[dict]:
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    natives: dict[tuple[str, str], str] = {}
    with Path(samples_csv).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["target_id"], row["order_name"])
            groups[key].append(row["sequence"])
            if row.get("native_seq"):
                natives[key] = row["native_seq"]
    rows = []
    for (target_id, order_name), sequences in sorted(groups.items()):
        metrics = group_sequence_metrics(sequences, natives.get((target_id, order_name)))
        rows.append({"target_id": target_id, "order_name": order_name, **metrics})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = aggregate_samples(args.samples)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["target_id", "order_name", "mean_pairwise_hamming", "unique_sequence_fraction", "aa_composition_kl"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
