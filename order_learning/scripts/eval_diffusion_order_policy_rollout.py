"""Evaluate a trained diffusion order policy with full rollout recovery."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from order_learning.diffusion import PMPNNDiffBackend
from order_learning.scripts.run_diffusion_oracle_order_rollout import _read_targets, _write_csv
from order_learning.scripts.train_diffusion_order_policy import (
    build_policy_from_checkpoint,
    _evaluate_policy,
    _featurize_sorted,
    _gpu_snapshot,
    _limit,
    _select_split,
    _summarize_learned,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--steps", default="5,10,20")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-targets", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    parser.add_argument("--entry-cache-dir", default="")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.perf_counter()
    gpu_start = _gpu_snapshot()

    backend = PMPNNDiffBackend(args.pmpnndiff_path, device=args.device)
    checkpoint = torch.load(args.policy, map_location=backend.device, weights_only=False)
    policy = build_policy_from_checkpoint(checkpoint, backend.device)
    policy.eval()

    policy_args = _policy_args_from_checkpoint(checkpoint)
    rows = _limit(_select_split(_read_targets(Path(args.targets)), args.split), args.max_targets)
    entry_cache_dir = Path(args.entry_cache_dir) if args.entry_cache_dir else None
    entries = _featurize_sorted(backend, rows, label=args.split, cache_dir=entry_cache_dir)
    eval_steps = [int(item) for item in args.steps.split(",") if item.strip()]

    paired_rows = _evaluate_policy(backend, policy, entries, rows, eval_steps, args.batch_size, policy_args)
    _write_csv(out_dir / f"{args.split}_paired_deltas.csv", paired_rows)
    rollout = _summarize_learned(paired_rows)

    total_s = time.perf_counter() - started_at
    gpu_end = _gpu_snapshot()
    summary = {
        "mode": "diffusion_order_policy_rollout_eval",
        "policy": str(args.policy),
        "split": args.split,
        "targets": len(rows),
        "steps": eval_steps,
        "batch_size": args.batch_size,
        "feature_set": policy_args.feature_set,
        "score_mode": policy_args.score_mode,
        "loss_type": policy_args.loss_type,
        "total_s": total_s,
        "rollout": rollout,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "gpu_utilization.json").write_text(
        json.dumps({"start": gpu_start, "end": gpu_end}, indent=2),
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", summary, gpu_start, gpu_end)
    print(json.dumps(summary, indent=2), flush=True)


def _policy_args_from_checkpoint(checkpoint: dict) -> SimpleNamespace:
    return SimpleNamespace(
        feature_set=checkpoint.get("feature_set", "static"),
        loss_type=checkpoint.get("loss_type", "bce"),
        score_mode=checkpoint.get("score_mode", "direct"),
        residual_lambda=float(checkpoint.get("residual_lambda", 0.3)),
        listwise_tau=float(checkpoint.get("listwise_tau", 0.5)),
        correctness_alpha=float(checkpoint.get("correctness_alpha", 2.0)),
        rank_beta=float(checkpoint.get("rank_beta", 0.3)),
        rank_pairs=int(checkpoint.get("rank_pairs", 16)),
        disagree_beta=float(checkpoint.get("disagree_beta", 0.0)),
        delta_l2=float(checkpoint.get("delta_l2", 0.0)),
    )


def _write_report(path: Path, summary: dict, gpu_start: list[dict], gpu_end: list[dict]) -> None:
    lines = [
        "# Diffusion Order Policy Rollout Evaluation",
        "",
        f"Policy: `{summary['policy']}`.",
        f"Split: `{summary['split']}`. Targets: `{summary['targets']}`.",
        f"Steps: `{summary['steps']}`. Batch size: `{summary['batch_size']}`.",
        f"Features: `{summary['feature_set']}`. Loss: `{summary['loss_type']}`. Score: `{summary['score_mode']}`.",
        f"Wall time: `{summary['total_s']:.2f}` seconds.",
        "",
        "## GPU",
        "",
        f"Start: `{gpu_start}`",
        "",
        f"End: `{gpu_end}`",
        "",
        "## Rollout",
        "",
        "| steps | targets | pmax recovery | learned recovery | learned delta | oracle recovery | oracle delta | learned win frac | learned native NLL | pmax native NLL | learned delta NLL |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for steps, row in summary["rollout"].items():
        lines.append(
            f"| {steps} | {row['targets']} | {row['pmax_recovery']:.4f} | "
            f"{row['learned_recovery']:.4f} | {row['learned_delta_recovery']:+.4f} | "
            f"{row['oracle_recovery']:.4f} | {row['oracle_delta_recovery']:+.4f} | "
            f"{row['learned_win_fraction']:.4f} | {row['learned_native_nll']:.4f} | "
            f"{row['pmax_native_nll']:.4f} | {row['learned_delta_native_nll']:+.4f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
