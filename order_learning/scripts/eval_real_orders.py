"""Score specified decoding orders on real ProteinMPNN targets."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from order_learning.orders.heuristics import make_order
from order_learning.orders.weighted_greedy import FEATURE_NAMES, WeightedGreedyCache, weighted_greedy_order
from order_learning.proteinmpnn_adapter.real_backend import RealProteinMPNNBackend
from order_learning.scripts.run_real_loarm_fast import _limit_per_split
from order_learning.scripts.run_real_proteinmpnn_experiment import _complete_decoding_order, _load_or_default_targets, _prepare_targets


def main() -> None:
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--orders", required=True, help="Comma-separated names: heuristic names or cma:<json_path>.")
    parser.add_argument("--repo-path", default="external/ProteinMPNN")
    parser.add_argument("--weights-path", default="external/ProteinMPNN/vanilla_model_weights/v_48_020.pt")
    parser.add_argument("--max-per-split", type=int, default=0)
    parser.add_argument("--limit-targets", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ca-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "features").mkdir(parents=True, exist_ok=True)
    backend = RealProteinMPNNBackend(args.repo_path, args.weights_path, device=args.device, ca_only=args.ca_only)
    rows = _load_or_default_targets(args.targets)
    if args.max_per_split > 0:
        rows = _limit_per_split(rows, args.max_per_split)
    if args.limit_targets > 0:
        rows = rows[: args.limit_targets]
    targets = _prepare_targets(rows, backend, out_dir / "features", out_dir / "real_targets.csv")
    order_specs = [_parse_order_spec(spec.strip()) for spec in args.orders.split(",") if spec.strip()]
    score_rows = []
    for target in targets:
        for order_name, order_fn in order_specs:
            design_order = order_fn(target, args.seed)
            order = _complete_decoding_order(design_order, target["design_mask"])
            scored = backend.score_native_with_order({"mpnn_target": target["mpnn_target"]}, target["native_seq"], order)
            score_rows.append(
                {
                    "target_id": target["target_id"],
                    "split": target["split"],
                    "order_name": order_name,
                    "native_nll": scored["mean_nll"],
                }
            )
    _write_csv(out_dir / "order_scores.csv", score_rows)
    summary = _summary(score_rows)
    (out_dir / "summary.json").write_text(
        json.dumps({"summary": summary, "total_s": time.perf_counter() - start}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"summary": summary, "total_s": time.perf_counter() - start}, indent=2))


def _parse_order_spec(spec: str):
    if spec.startswith("cma:"):
        path = spec.split(":", 1)[1]
        weights = _load_weights(path)
        name = f"cma_{Path(path).parent.name}"

        def order_fn(target: dict, seed: int) -> np.ndarray:
            del seed
            if "_weighted_greedy_cache" not in target:
                target["_weighted_greedy_cache"] = WeightedGreedyCache(target["features"], target["design_mask"])
            return weighted_greedy_order(target["_weighted_greedy_cache"], weights)

        return name, order_fn

    def heuristic_fn(target: dict, seed: int) -> np.ndarray:
        return make_order(spec, target["features"], design_mask=target["design_mask"], seed=seed)

    return spec, heuristic_fn


def _load_weights(path: str) -> np.ndarray:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "best_by_train" in payload:
        weights = payload["best_by_train"]["weights"]
    else:
        weights = payload["weights"]
    return np.asarray([float(weights[name]) for name in FEATURE_NAMES], dtype=np.float32)


def _summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        grouped.setdefault(str(row["order_name"]), {}).setdefault(str(row["split"]), []).append(float(row["native_nll"]))
    return {
        order_name: {split: float(np.mean(values)) for split, values in sorted(split_values.items())}
        for order_name, split_values in sorted(grouped.items())
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
