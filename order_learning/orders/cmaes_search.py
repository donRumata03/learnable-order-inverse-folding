"""CMA-ES search over weighted greedy order features."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .weighted_greedy import FEATURE_NAMES, WeightedGreedyCache, weighted_greedy_order


ScoreFn = Callable[[dict, np.ndarray], float]
PenaltyFn = Callable[[np.ndarray], float]


@dataclass
class CMAResult:
    best_weights: np.ndarray
    best_objective: float
    trials: list[dict]
    optimizer_name: str


def run_cmaes_search(
    targets: list[dict],
    score_fn: ScoreFn,
    generations: int = 30,
    population_size: int | None = None,
    seed: int = 0,
    sigma: float = 1.0,
    weight_penalty_fn: PenaltyFn | None = None,
) -> CMAResult:
    dim = len(FEATURE_NAMES)
    rng = np.random.default_rng(seed)
    trials: list[dict] = []
    best_weights = np.zeros(dim, dtype=np.float32)
    best_obj = float("inf")

    try:
        from cmaes import CMA

        optimizer_name = "cmaes"
        optimizer = CMA(mean=np.zeros(dim), sigma=sigma, population_size=population_size, seed=seed)
        for generation in range(generations):
            solutions = []
            for member in range(optimizer.population_size):
                weights = optimizer.ask()
                objective = _objective(targets, weights, score_fn, seed=seed, weight_penalty_fn=weight_penalty_fn)
                solutions.append((weights, objective))
                trials.append(_trial_row(generation, member, weights, objective))
                if objective < best_obj:
                    best_obj = objective
                    best_weights = np.asarray(weights, dtype=np.float32)
            optimizer.tell(solutions)
    except Exception:
        optimizer_name = "fallback_es"
        pop = population_size or max(4, 4 + int(3 * np.log(dim)))
        mean = np.zeros(dim, dtype=np.float32)
        scale = float(sigma)
        for generation in range(generations):
            for member in range(pop):
                weights = mean + rng.normal(0.0, scale, size=dim)
                objective = _objective(targets, weights, score_fn, seed=seed, weight_penalty_fn=weight_penalty_fn)
                trials.append(_trial_row(generation, member, weights, objective))
                if objective < best_obj:
                    best_obj = objective
                    best_weights = np.asarray(weights, dtype=np.float32)
            scale *= 0.9
            mean = best_weights.copy()

    return CMAResult(best_weights=best_weights, best_objective=best_obj, trials=trials, optimizer_name=optimizer_name)


def _objective(
    targets: list[dict],
    weights: np.ndarray,
    score_fn: ScoreFn,
    seed: int,
    weight_penalty_fn: PenaltyFn | None = None,
) -> float:
    scores = []
    for target in targets:
        if "_weighted_greedy_cache" not in target:
            target["_weighted_greedy_cache"] = WeightedGreedyCache(target["features"], target.get("design_mask"))
        order = weighted_greedy_order(target["_weighted_greedy_cache"], weights, seed=seed)
        scores.append(float(score_fn(target, order)))
    objective = float(np.mean(scores)) if scores else float("inf")
    if weight_penalty_fn is not None:
        objective += float(weight_penalty_fn(weights))
    return objective


def _trial_row(generation: int, member: int, weights: np.ndarray, objective: float) -> dict:
    row = {"generation": generation, "member": member, "objective": float(objective)}
    row.update({name: float(value) for name, value in zip(FEATURE_NAMES, weights)})
    return row


def save_cma_results(result: CMAResult, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "trials.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["generation", "member", "objective", *FEATURE_NAMES])
        writer.writeheader()
        writer.writerows(result.trials)
    with (out_dir / "best_weights.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "objective": result.best_objective,
                "optimizer": result.optimizer_name,
                "feature_names": FEATURE_NAMES,
                "weights": {name: float(value) for name, value in zip(FEATURE_NAMES, result.best_weights)},
            },
            handle,
            indent=2,
        )
