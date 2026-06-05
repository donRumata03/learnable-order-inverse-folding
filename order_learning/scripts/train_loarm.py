"""Train LO-ARM-lite order policy."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from order_learning.features.cache_features import cache_target, load_cached_features, read_targets
from order_learning.orders.loarm_policy import OrderPolicy, TrainConfig, train_reinforce
from order_learning.proteinmpnn_adapter import MockFeatureNativeScorer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--features-cache", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--samples-per-target", type=int, default=2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", required=True)
    parser.add_argument("--contact-threshold", type=float, default=8.0)
    args = parser.parse_args()

    train_rows = read_targets(args.targets, split=args.train_split)
    targets = []
    for row in train_rows:
        cache_target(row, args.features_cache, contact_threshold=args.contact_threshold, overwrite=False)
        features = load_cached_features(args.features_cache, row["target_id"])
        targets.append({"target_id": row["target_id"], "native_seq": row["native_seq"], "features": features})

    policy = OrderPolicy()
    scorer = MockFeatureNativeScorer()

    def score_fn(target, order):
        return scorer.score_native_with_order(target, target["native_seq"], order)["mean_nll"]

    config = TrainConfig(epochs=args.epochs, samples_per_target=args.samples_per_target, entropy_coef=args.entropy_coef, lr=args.lr)
    history = train_reinforce(policy, targets, score_fn, config, out_dir=args.out)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "loss", "reward"])
        writer.writeheader()
        writer.writerows(history)
    print(f"Wrote LO-ARM-lite checkpoint and history to {out_dir}")


if __name__ == "__main__":
    main()
