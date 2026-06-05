"""Render dry-run experiment plots and a compact Markdown report."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from order_learning.features.cache_features import load_cached_features, read_targets
from order_learning.proteinmpnn_adapter import MockFeatureNativeScorer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--features-cache", required=True)
    parser.add_argument("--heuristics-dir", required=True)
    parser.add_argument("--cmaes-dir", required=True)
    parser.add_argument("--loarm-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    out_dir = Path(args.out)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = {row["target_id"]: row for row in read_targets(args.targets)}
    heuristic_scores = _score_heuristic_orders(Path(args.heuristics_dir), args.features_cache, targets)
    sample_metrics = pd.read_csv(Path(args.heuristics_dir) / "samples.csv")
    cma_trials = pd.read_csv(Path(args.cmaes_dir) / "trials.csv")
    loarm_history = pd.read_csv(Path(args.loarm_dir) / "history.csv")

    _plot_heuristic_nll(heuristic_scores, fig_dir / "heuristic_mock_nll.png", plt)
    _plot_recovery(sample_metrics, fig_dir / "sample_recovery.png", plt)
    _plot_order_diagnostics(heuristic_scores, fig_dir / "order_diagnostics.png", plt)
    _plot_cma(cma_trials, fig_dir / "cmaes_objective.png", fig_dir / "cmaes_best_weights.png", plt)
    _plot_loarm(loarm_history, fig_dir / "loarm_training.png", plt)

    heuristic_scores.to_csv(out_dir / "heuristic_order_scores.csv", index=False)
    _write_report(out_dir / "report.md", heuristic_scores, sample_metrics, cma_trials, loarm_history)
    print(f"Wrote report to {out_dir / 'report.md'}")


def _score_heuristic_orders(heuristics_dir: Path, features_cache: str, targets: dict[str, dict[str, str]]) -> pd.DataFrame:
    orders = pd.read_csv(heuristics_dir / "orders.csv")
    scorer = MockFeatureNativeScorer()
    rows = []
    for row in orders.to_dict("records"):
        target_id = row["target_id"]
        features = load_cached_features(features_cache, target_id)
        native_seq = str(features.get("native_seq", targets[target_id]["native_seq"]))
        order = np.asarray([int(x) for x in str(row["order"]).split()], dtype=np.int64)
        scored = scorer.score_native_with_order({"features": features}, native_seq, order)
        rows.append({**row, "mock_teacher_forced_nll": scored["mean_nll"], "length": len(native_seq)})
    return pd.DataFrame(rows)


def _plot_heuristic_nll(df: pd.DataFrame, path: Path, plt) -> None:
    summary = (
        df.groupby("order_name")["mock_teacher_forced_nll"]
        .agg(["mean", "std"])
        .sort_values("mean", ascending=True)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#3B6EA8" if i == 0 else "#7A8899" for i in range(len(summary))]
    ax.bar(summary["order_name"], summary["mean"], yerr=summary["std"].fillna(0.0), color=colors)
    ax.set_ylabel("Mock teacher-forced native NLL")
    ax.set_xlabel("Order heuristic")
    ax.set_title("Order quality under mock scorer")
    ax.tick_params(axis="x", rotation=40)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_recovery(samples: pd.DataFrame, path: Path, plt) -> None:
    cols = ["recovery", "recovery_core", "recovery_surface", "recovery_high_degree"]
    rows = []
    for order_name, group in samples.groupby("order_name"):
        for col in cols:
            rows.append({"order_name": order_name, "metric": col, "value": group[col].mean()})
    df = pd.DataFrame(rows)
    pivot = df.pivot(index="order_name", columns="metric", values="value").sort_values("recovery", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(pivot))
    width = 0.2
    palette = ["#3B6EA8", "#D88C48", "#4F8F68", "#8A6BBE"]
    for i, col in enumerate(cols):
        ax.bar(x + (i - 1.5) * width, pivot[col], width=width, label=col.replace("recovery_", ""), color=palette[i])
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=40, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recovery")
    ax.set_title("Mock sample recovery by region")
    ax.legend(frameon=False, ncols=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_order_diagnostics(df: pd.DataFrame, path: Path, plt) -> None:
    summary = df.groupby("order_name")[["mean_rank_core", "mean_rank_high_degree", "frontier_connectivity_auc"]].mean()
    summary = summary.sort_values("frontier_connectivity_auc", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    metrics = [
        ("mean_rank_core", "Mean core rank"),
        ("mean_rank_high_degree", "Mean high-degree rank"),
        ("frontier_connectivity_auc", "Frontier connectivity"),
    ]
    colors = ["#3B6EA8", "#D88C48", "#4F8F68"]
    for ax, (metric, title), color in zip(axes, metrics, colors):
        ax.bar(summary.index, summary[metric], color=color)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_cma(trials: pd.DataFrame, curve_path: Path, weights_path: Path, plt) -> None:
    by_gen = trials.groupby("generation")["objective"].agg(["min", "mean"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(by_gen["generation"], by_gen["min"], marker="o", label="best in generation", color="#3B6EA8")
    ax.plot(by_gen["generation"], by_gen["mean"], marker="o", label="population mean", color="#D88C48")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Mock validation objective")
    ax.set_title("CMA-ES objective trace")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(curve_path, dpi=180)
    plt.close(fig)

    weight_cols = [c for c in trials.columns if c not in {"generation", "member", "objective"}]
    best = trials.sort_values("objective", ascending=True).iloc[0]
    weights = best[weight_cols].sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(weights.index, weights.values, color=["#B54E4E" if v < 0 else "#3B6EA8" for v in weights.values])
    ax.axvline(0.0, color="#333333", linewidth=0.8)
    ax.set_title("Best CMA-ES weights")
    ax.set_xlabel("Weight")
    fig.tight_layout()
    fig.savefig(weights_path, dpi=180)
    plt.close(fig)


def _plot_loarm(history: pd.DataFrame, path: Path, plt) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(history["epoch"], history["loss"], marker="o", color="#3B6EA8", label="loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Policy loss", color="#3B6EA8")
    ax1.tick_params(axis="y", labelcolor="#3B6EA8")
    ax2 = ax1.twinx()
    ax2.plot(history["epoch"], history["reward"], marker="o", color="#D88C48", label="reward")
    ax2.set_ylabel("Mock reward", color="#D88C48")
    ax2.tick_params(axis="y", labelcolor="#D88C48")
    ax1.set_title("LO-ARM-lite dry-run training")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_report(path: Path, scores: pd.DataFrame, samples: pd.DataFrame, trials: pd.DataFrame, history: pd.DataFrame) -> None:
    order_summary = scores.groupby("order_name")["mock_teacher_forced_nll"].mean().sort_values()
    best_order = order_summary.index[0]
    worst_order = order_summary.index[-1]
    delta = float(order_summary.iloc[-1] - order_summary.iloc[0])
    best_cma = float(trials["objective"].min())
    first_cma = float(trials.groupby("generation")["objective"].min().iloc[0])
    last_reward = float(history["reward"].iloc[-1])
    sample_summary = samples.groupby("order_name")["recovery"].mean().sort_values(ascending=False)

    text = f"""# Synthetic Order-Learning Dry Run

This report uses synthetic cached features and mock ProteinMPNN scorer/sampler plumbing. It checks whether the experiment harness produces sensible order-dependent signals before plugging in real ProteinMPNN weights.

## Headline

- Targets: {scores['target_id'].nunique()}
- Heuristic orders evaluated: {scores['order_name'].nunique()}
- Best mock-scored heuristic: `{best_order}` with mean NLL {order_summary.iloc[0]:.4f}
- Weakest mock-scored heuristic: `{worst_order}` with mean NLL {order_summary.iloc[-1]:.4f}
- Heuristic spread: {delta:.4f} mock NLL
- Best CMA-ES validation objective: {best_cma:.4f} versus first-generation best {first_cma:.4f}
- Final LO-ARM-lite mock reward: {last_reward:.4f}
- Best sampled recovery group: `{sample_summary.index[0]}` with mean recovery {sample_summary.iloc[0]:.3f}

## Pictures

![Heuristic mock NLL](figures/heuristic_mock_nll.png)

![Sample recovery](figures/sample_recovery.png)

![Order diagnostics](figures/order_diagnostics.png)

![CMA objective](figures/cmaes_objective.png)

![Best CMA weights](figures/cmaes_best_weights.png)

![LO-ARM training](figures/loarm_training.png)

## Morale

The harness is producing order-dependent signals: frontier/core-aware orders score differently from random and sequence orders under the mock teacher-forced objective. CMA-ES is writing a complete trial trace and learns interpretable signed weights. LO-ARM-lite runs end-to-end with policy gradients and checkpointing.

The important caveat is that this is still a plumbing and methodology check. The next meaningful scientific result needs the real ProteinMPNN sampling/scoring patch connected, because the current scorer is intentionally synthetic.
"""
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
