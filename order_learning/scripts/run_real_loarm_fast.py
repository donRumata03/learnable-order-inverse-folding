"""Fast order-only LO-ARM-lite distillation for real ProteinMPNN targets."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from order_learning.orders.heuristics import make_order
from order_learning.orders.weighted_greedy import FEATURE_NAMES
from order_learning.orders.loarm_policy import OrderPolicy, TrainConfig, sample_order, train_imitation, train_reinforce
from order_learning.orders.weighted_greedy import WeightedGreedyCache, weighted_greedy_order
from order_learning.proteinmpnn_adapter.real_backend import RealProteinMPNNBackend
from order_learning.scripts.run_real_proteinmpnn_experiment import (
    _complete_decoding_order,
    _load_or_default_targets,
    _prepare_targets,
)


def main() -> None:
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo-path", default="external/ProteinMPNN")
    parser.add_argument("--weights-path", default="external/ProteinMPNN/vanilla_model_weights/v_48_020.pt")
    parser.add_argument("--teacher", choices=["cma", "heuristic"], default="cma")
    parser.add_argument("--teacher-weights", default=None)
    parser.add_argument("--teacher-heuristic", default="easy_first")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=0)
    parser.add_argument("--use-mpnn-encoder-features", action="store_true")
    parser.add_argument("--mpnn-encoder-dims", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--reinforce-epochs", type=int, default=0)
    parser.add_argument("--reinforce-samples-per-target", type=int, default=2)
    parser.add_argument("--reinforce-lr", type=float, default=1e-3)
    parser.add_argument("--reinforce-entropy-coef", type=float, default=0.01)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--limit-targets", type=int, default=0)
    parser.add_argument("--max-per-split", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--loarm-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--ca-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    phase = time.perf_counter()
    backend = RealProteinMPNNBackend(args.repo_path, args.weights_path, device=args.device, ca_only=args.ca_only)
    timings["load_backend_s"] = time.perf_counter() - phase

    phase = time.perf_counter()
    target_rows = _load_or_default_targets(args.targets)
    if args.max_per_split > 0:
        target_rows = _limit_per_split(target_rows, args.max_per_split)
    if args.limit_targets > 0:
        target_rows = target_rows[: args.limit_targets]
    targets = _prepare_targets(target_rows, backend, cache_dir, out_dir / "real_targets.csv")
    extra_dim = 0
    if args.use_mpnn_encoder_features:
        phase_extra = time.perf_counter()
        extra_dim = _add_mpnn_encoder_features(targets, backend, args.mpnn_encoder_dims)
        timings["mpnn_encoder_features_s"] = time.perf_counter() - phase_extra
    timings["prepare_targets_s"] = time.perf_counter() - phase
    train_targets = [target for target in targets if target["split"] == args.train_split]
    if not train_targets:
        raise SystemExit(f"No targets found for train split {args.train_split!r}")

    teacher_weights = _load_teacher_weights(args.teacher_weights) if args.teacher == "cma" else None

    def teacher_order(target: dict) -> np.ndarray:
        if args.teacher == "heuristic":
            return make_order(args.teacher_heuristic, target["features"], design_mask=target["design_mask"])
        if "_weighted_greedy_cache" not in target:
            target["_weighted_greedy_cache"] = WeightedGreedyCache(target["features"], target["design_mask"])
        return weighted_greedy_order(target["_weighted_greedy_cache"], teacher_weights)

    phase = time.perf_counter()
    teacher_eval = _score_orders(targets, backend, teacher_order, "teacher")
    timings["teacher_eval_s"] = time.perf_counter() - phase
    _write_csv(out_dir / "teacher_eval.csv", teacher_eval)

    policy = OrderPolicy(input_dim=len(FEATURE_NAMES) + extra_dim, hidden_dim=args.hidden_dim)
    config = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        grad_clip=args.grad_clip,
        device=args.loarm_device,
        cache_features=True,
    )
    phase = time.perf_counter()
    history = train_imitation(policy, train_targets, teacher_order, config, out_dir=out_dir / "loarm")
    timings["loarm_train_s"] = time.perf_counter() - phase
    _write_csv(out_dir / "loarm" / "history.csv", history)

    if args.reinforce_epochs > 0:
        phase = time.perf_counter()
        reinforce_config = TrainConfig(
            epochs=args.reinforce_epochs,
            samples_per_target=args.reinforce_samples_per_target,
            entropy_coef=args.reinforce_entropy_coef,
            lr=args.reinforce_lr,
            grad_clip=args.grad_clip,
            device=args.loarm_device,
            cache_features=True,
        )
        reinforce_history = train_reinforce(
            policy,
            train_targets,
            lambda target, order: backend.score_native_with_order(
                {"mpnn_target": target["mpnn_target"]},
                target["native_seq"],
                _complete_decoding_order(order, target["design_mask"]),
            )["mean_nll"],
            reinforce_config,
            out_dir=out_dir / "loarm_reinforce",
        )
        timings["loarm_reinforce_s"] = time.perf_counter() - phase
        _write_csv(out_dir / "loarm_reinforce" / "history.csv", reinforce_history)

    phase = time.perf_counter()
    loarm_eval = _score_policy(targets, backend, policy)
    timings["loarm_eval_s"] = time.perf_counter() - phase
    _write_csv(out_dir / "loarm_eval.csv", loarm_eval)

    timings["total_s"] = time.perf_counter() - start
    with (out_dir / "timings.json").open("w", encoding="utf-8") as handle:
        json.dump(timings, handle, indent=2)
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                **vars(args),
                "device": str(backend.device),
                "num_targets": len(targets),
                "num_train_targets": len(train_targets),
            },
            handle,
            indent=2,
        )
    print(json.dumps({"timings": timings, "summary": _summary(teacher_eval, loarm_eval)}, indent=2))


def _load_teacher_weights(path: str | None) -> np.ndarray:
    if not path:
        raise SystemExit("--teacher-weights is required when --teacher cma")
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "best_by_train" in payload:
        weights = payload["best_by_train"]["weights"]
    elif "weights" in payload:
        weights = payload["weights"]
    else:
        raise ValueError(f"Cannot find weights in {path}")
    return np.asarray([float(weights[name]) for name in FEATURE_NAMES], dtype=np.float32)


def _add_mpnn_encoder_features(targets: list[dict], backend: RealProteinMPNNBackend, encoder_dims: int) -> int:
    kept = max(0, int(encoder_dims))
    for target in targets:
        h = backend.encoder_embeddings(target["mpnn_target"])
        h = np.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
        columns = [np.linalg.norm(h, axis=1, keepdims=True).astype(np.float32)]
        if kept > 0:
            columns.append(h[:, :kept].astype(np.float32))
        target["features"]["policy_extra_features"] = np.concatenate(columns, axis=1)
    return 1 + kept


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


def _score_orders(targets: list[dict], backend: RealProteinMPNNBackend, order_fn, order_name: str) -> list[dict]:
    rows = []
    for target in targets:
        order = _complete_decoding_order(order_fn(target), target["design_mask"])
        scored = backend.score_native_with_order({"mpnn_target": target["mpnn_target"]}, target["native_seq"], order)
        rows.append(
            {
                "target_id": target["target_id"],
                "split": target["split"],
                "order_name": order_name,
                "native_nll": scored["mean_nll"],
            }
        )
    return rows


def _score_policy(targets: list[dict], backend: RealProteinMPNNBackend, policy: OrderPolicy) -> list[dict]:
    rows = []
    for target in targets:
        policy_features = target.get("_loarm_cached_features")
        if policy_features is None:
            from order_learning.orders.loarm_policy import CachedOrderFeatures

            policy_features = CachedOrderFeatures(target["features"], target["design_mask"], device=next(policy.parameters()).device)
            target["_loarm_cached_features"] = policy_features
        design_order, _logp, _entropy = sample_order(policy, policy_features, greedy=True)
        order = _complete_decoding_order(design_order, target["design_mask"])
        scored = backend.score_native_with_order({"mpnn_target": target["mpnn_target"]}, target["native_seq"], order)
        rows.append(
            {
                "target_id": target["target_id"],
                "split": target["split"],
                "order_name": "loarm_fast_greedy",
                "native_nll": scored["mean_nll"],
            }
        )
    return rows


def _summary(teacher_eval: list[dict], loarm_eval: list[dict]) -> dict[str, dict[str, float]]:
    return {"teacher": _mean_by_split(teacher_eval), "loarm": _mean_by_split(loarm_eval)}


def _mean_by_split(rows: list[dict]) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["split"]), []).append(float(row["native_nll"]))
    return {split: float(np.mean(values)) for split, values in sorted(grouped.items())}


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
