"""Run CMA-ES over weighted greedy heuristic weights."""

from __future__ import annotations

import argparse
from pathlib import Path

from order_learning.features.cache_features import cache_target, load_cached_features, read_targets
from order_learning.orders.cmaes_search import run_cmaes_search, save_cma_results
from order_learning.proteinmpnn_adapter import MockFeatureNativeScorer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--features-cache", required=True)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--contact-threshold", type=float, default=8.0)
    parser.add_argument("--mock-scorer", action="store_true", help="Use feature-based mock scorer.")
    args = parser.parse_args()

    rows = read_targets(args.targets, split=args.split)
    targets = []
    for row in rows:
        cache_target(row, args.features_cache, contact_threshold=args.contact_threshold, overwrite=False)
        features = load_cached_features(args.features_cache, row["target_id"])
        targets.append({"target_id": row["target_id"], "native_seq": row["native_seq"], "features": features})

    scorer = MockFeatureNativeScorer()

    def score_fn(target, order):
        return scorer.score_native_with_order(target, target["native_seq"], order)["mean_nll"]

    result = run_cmaes_search(
        targets,
        score_fn,
        generations=args.generations,
        population_size=args.population_size,
        seed=args.seed,
    )
    save_cma_results(result, args.out)
    print(f"Best objective {result.best_objective:.4f}; wrote results to {Path(args.out)}")


if __name__ == "__main__":
    main()
