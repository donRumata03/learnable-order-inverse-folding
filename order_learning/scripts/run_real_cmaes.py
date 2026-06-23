"""Run robust CMA-ES for real ProteinMPNN order weights.

This runner is intentionally separate from the full experiment so CMA can be
rerun without paying sampling or LO-ARM costs.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from order_learning.orders.cmaes_search import run_cmaes_search
from order_learning.orders.weighted_greedy import FEATURE_NAMES, WeightedGreedyCache, weighted_greedy_order
from order_learning.features.extract_static_features import build_target_features
from order_learning.proteinmpnn_adapter.real_backend import RealProteinMPNNBackend
from order_learning.scripts.run_real_proteinmpnn_experiment import (
    _complete_decoding_order,
    _features_from_mpnn_target,
    _load_or_default_targets,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo-path", default="external/ProteinMPNN")
    parser.add_argument("--weights-path", default="external/ProteinMPNN/vanilla_model_weights/v_48_020.pt")
    parser.add_argument("--objective-split", default="train")
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--max-per-split", type=int, default=0)
    parser.add_argument("--skip-trial-split-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--l2", type=float, default=0.002)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ca-only", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = RealProteinMPNNBackend(args.repo_path, args.weights_path, device=args.device, ca_only=args.ca_only)
    rows = _load_or_default_targets(args.targets)
    if args.max_per_split > 0:
        rows = _limit_per_split(rows, args.max_per_split)
    targets = _prepare_targets(rows, backend)
    objective_targets = [t for t in targets if t["split"] == args.objective_split]
    if not objective_targets:
        raise SystemExit(f"No targets found for objective split {args.objective_split!r}")

    eval_splits = sorted({t["split"] for t in targets})
    split_targets = {split: [t for t in targets if t["split"] == split] for split in eval_splits}

    def raw_score(target, order) -> float:
        full_order = _complete_decoding_order(order, target["design_mask"])
        return backend.score_native_with_order({"mpnn_target": target["mpnn_target"]}, target["native_seq"], full_order)[
            "mean_nll"
        ]

    def objective(target, order) -> float:
        return raw_score(target, order)

    result = run_cmaes_search(
        objective_targets,
        objective,
        generations=args.generations,
        population_size=args.population_size,
        seed=args.seed,
        weight_penalty_fn=lambda weights: args.l2 * float(np.dot(weights, weights)),
    )

    trial_rows = []
    best_by_train = None
    best_by_val = None
    if args.skip_trial_split_eval:
        best_by_train = _eval_weight_row(
            {"generation": -1, "member": -1, "objective": result.best_objective, **dict(zip(FEATURE_NAMES, result.best_weights))},
            args.l2,
            split_targets,
            raw_score,
        )
        trial_rows = result.trials
    else:
        # Re-evaluate every trial with regularized objective and all splits.
        # This costs more but makes overfit visible and keeps model selection explicit.
        for row in result.trials:
            eval_row = _eval_weight_row(row, args.l2, split_targets, raw_score)
            trial_rows.append(eval_row)
            if best_by_train is None or eval_row.get("train_objective", float("inf")) < best_by_train.get(
                "train_objective", float("inf")
            ):
                best_by_train = eval_row
            if "val_objective" in eval_row and (
                best_by_val is None or eval_row["val_objective"] < best_by_val["val_objective"]
            ):
                best_by_val = eval_row

    _write_csv(out_dir / "trials_with_splits.csv", trial_rows)
    best_payload = {
        "objective_split": args.objective_split,
        "optimizer": result.optimizer_name,
        "generations": args.generations,
        "population_size": args.population_size,
        "l2": args.l2,
        "feature_names": FEATURE_NAMES,
        "best_by_train": _best_payload(best_by_train),
        "best_by_val": _best_payload(best_by_val),
        "timing_seconds": time.perf_counter() - start,
        "device": str(backend.device),
        "num_targets": {split: len(items) for split, items in split_targets.items()},
    }
    with (out_dir / "best_weights.json").open("w", encoding="utf-8") as handle:
        json.dump(best_payload, handle, indent=2)
    print(json.dumps(best_payload, indent=2))


def _prepare_targets(rows: list[dict], backend: RealProteinMPNNBackend) -> list[dict]:
    targets = []
    for row in rows:
        target_id = row["target_id"]
        chain_id = row.get("chain_id") or "A"
        try:
            mpnn_target = backend.featurize_pdb(target_id, row["pdb_path"], chain_id)
            probs = backend.unconditional_probs(mpnn_target)
        except Exception as exc:
            print(f"Skipping {target_id}: {exc}")
            continue
        try:
            features = build_target_features(
                row["pdb_path"],
                chain_id,
                mpnn_target.native_seq,
                mpnn_probs=probs,
            )
        except Exception as exc:
            print(f"{target_id}: static PDB feature extraction failed ({exc}); using ProteinMPNN-coordinate fallback")
            features = _features_from_mpnn_target(mpnn_target, probs)
        design_mask = (
            (mpnn_target.mask * mpnn_target.chain_M * mpnn_target.chain_M_pos)[0, : len(mpnn_target.native_seq)]
            .detach()
            .cpu()
            .numpy()
            > 0.5
        )
        targets.append(
            {
                "target_id": target_id,
                "split": row.get("split", "train"),
                "native_seq": mpnn_target.native_seq,
                "features": features,
                "design_mask": design_mask,
                "mpnn_target": mpnn_target,
                "_weighted_greedy_cache": WeightedGreedyCache(features, design_mask),
            }
        )
    return targets


def _limit_per_split(rows: list[dict], max_per_split: int) -> list[dict]:
    counts: dict[str, int] = {}
    selected = []
    for row in rows:
        split = row.get("split", "train")
        count = counts.get(split, 0)
        if count >= max_per_split:
            continue
        selected.append(row)
        counts[split] = count + 1
    return selected


def _eval_weight_row(row: dict, l2: float, split_targets: dict[str, list[dict]], raw_score_fn) -> dict:
    weights = np.asarray([float(row[name]) for name in FEATURE_NAMES], dtype=np.float32)
    eval_row = dict(row)
    eval_row["l2_penalty"] = float(l2 * np.dot(weights, weights))
    for split, items in split_targets.items():
        eval_row[f"{split}_nll"] = _mean_score(items, weights, raw_score_fn)
        eval_row[f"{split}_objective"] = eval_row[f"{split}_nll"] + eval_row["l2_penalty"]
    return eval_row


def _mean_score(targets: list[dict], weights: np.ndarray, raw_score_fn) -> float:
    if not targets:
        return float("nan")
    values = []
    for target in targets:
        order = weighted_greedy_order(target["_weighted_greedy_cache"], weights)
        values.append(float(raw_score_fn(target, order)))
    return float(np.mean(values))


def _best_payload(row: dict | None) -> dict | None:
    if row is None:
        return None
    return {
        "generation": int(row["generation"]),
        "member": int(row["member"]),
        "objective": float(row["objective"]),
        "l2_penalty": float(row["l2_penalty"]),
        **{k: float(v) for k, v in row.items() if k.endswith("_nll") or k.endswith("_objective")},
        "weights": {name: float(row[name]) for name in FEATURE_NAMES},
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
