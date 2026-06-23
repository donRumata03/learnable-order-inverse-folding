"""Paired statistical comparisons for order-learning NLL results."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs=3, action="append", metavar=("METHOD", "CSV", "ORDER"), required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = {method: _load_method(Path(path), order, args.split) for method, path, order in args.input}
    if args.baseline not in methods:
        raise SystemExit(f"Baseline {args.baseline!r} is not among input methods: {sorted(methods)}")

    baseline = methods[args.baseline]
    rows = []
    paired_rows = []
    for method, values in methods.items():
        common = sorted(set(baseline) & set(values))
        if method == args.baseline:
            rows.append(
                {
                    "method": method,
                    "split": args.split,
                    "n": len(values),
                    "mean_nll": _mean(values.values()),
                    "paired_n": len(common),
                    "mean_improvement_vs_baseline": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                    "sign_flip_p": 1.0,
                    "wins": 0,
                    "losses": 0,
                    "ties": len(common),
                }
            )
            continue
        baseline_values = np.asarray([baseline[target_id] for target_id in common], dtype=np.float64)
        method_values = np.asarray([values[target_id] for target_id in common], dtype=np.float64)
        improvement = baseline_values - method_values
        ci_low, ci_high = _bootstrap_ci(improvement, args.bootstrap, args.seed)
        p_value = _paired_sign_flip_p(improvement, seed=args.seed)
        rows.append(
            {
                "method": method,
                "split": args.split,
                "n": len(values),
                "mean_nll": _mean(values.values()),
                "paired_n": len(common),
                "mean_improvement_vs_baseline": float(np.mean(improvement)) if len(improvement) else float("nan"),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "sign_flip_p": p_value,
                "wins": int(np.sum(improvement > 0)),
                "losses": int(np.sum(improvement < 0)),
                "ties": int(np.sum(improvement == 0)),
            }
        )
        for target_id, base_value, method_value, diff in zip(common, baseline_values, method_values, improvement):
            paired_rows.append(
                {
                    "target_id": target_id,
                    "split": args.split,
                    "baseline": args.baseline,
                    "method": method,
                    "baseline_nll": float(base_value),
                    "method_nll": float(method_value),
                    "improvement": float(diff),
                }
            )

    _write_csv(out_dir / "paired_stats.csv", rows)
    _write_csv(out_dir / "paired_differences.csv", paired_rows)
    (out_dir / "paired_stats.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _write_report(out_dir / "report.md", args.baseline, args.split, rows)
    print(json.dumps(rows, indent=2))


def _load_method(path: Path, order_name: str, split: str) -> dict[str, float]:
    values: dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") != split:
                continue
            if row.get("order_name") != order_name:
                continue
            values[row["target_id"]] = float(row["native_nll"])
    return values


def _mean(values) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def _bootstrap_ci(values: np.ndarray, count: int, seed: int) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(count, dtype=np.float64)
    for idx in range(count):
        sample = rng.choice(values, size=len(values), replace=True)
        means[idx] = float(np.mean(sample))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _paired_sign_flip_p(values: np.ndarray, seed: int = 0, max_exact_n: int = 20, samples: int = 200000) -> float:
    values = values[np.isfinite(values)]
    values = values[values != 0]
    n = len(values)
    if n == 0:
        return 1.0
    observed = abs(float(np.mean(values)))
    if n <= max_exact_n:
        extreme = 0
        total = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            total += 1
            stat = abs(float(np.mean(values * np.asarray(signs))))
            if stat >= observed - 1e-12:
                extreme += 1
        return float(extreme / total)
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(samples):
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=n)
        stat = abs(float(np.mean(values * signs)))
        if stat >= observed - 1e-12:
            extreme += 1
    return float((extreme + 1) / (samples + 1))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, baseline: str, split: str, rows: list[dict]) -> None:
    lines = [
        "# Paired Order-Learning Statistics",
        "",
        f"Split: `{split}`",
        f"Baseline: `{baseline}`",
        "",
        "| method | n | mean NLL | mean improvement | 95% bootstrap CI | sign-flip p | wins/losses/ties |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {method} | {paired_n} | {mean_nll:.6f} | {mean_improvement_vs_baseline:.6f} | "
            "[{ci_low:.6f}, {ci_high:.6f}] | {sign_flip_p:.4g} | {wins}/{losses}/{ties} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
