"""Render a Markdown report for non-learning diffusion baseline runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--baseline", default="pmax")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    samples = pd.read_csv(run_dir / "sample_metrics.csv")
    trajectory = pd.read_csv(run_dir / "trajectory.csv")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    gpu = json.loads((run_dir / "gpu_utilization.json").read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else run_dir / "analysis_report.md"
    out.write_text(render_report(samples, trajectory, summary, gpu, args.baseline), encoding="utf-8")
    print(out)


def render_report(samples: pd.DataFrame, trajectory: pd.DataFrame, summary: dict, gpu: dict, baseline: str) -> str:
    lines: list[str] = []
    lines.extend(
        [
            "# pmpnndiff Non-Learning Baseline Report",
            "",
            "## Run",
            "",
            f"- mode: `{summary.get('mode')}`",
            f"- targets: `{summary.get('targets')}`",
            f"- sample rows: `{len(samples)}`",
            f"- trajectory rows: `{len(trajectory)}`",
            f"- samplers: `{', '.join(summary.get('samplers', []))}`",
            f"- steps: `{', '.join(str(x) for x in summary.get('steps', []))}`",
            f"- samples per target: `{summary.get('samples_per_target')}`",
            f"- wall time: `{float(summary.get('total_s', float('nan'))):.2f}` seconds",
            "",
            "## GPU",
            "",
            _gpu_table(gpu),
            "",
            "## Split Summary",
            "",
        ]
    )
    for steps in sorted(samples["steps"].unique()):
        lines.append(f"### Steps {steps}")
        by_split = _summary_table(samples[samples["steps"] == steps])
        lines.append(_markdown_table(by_split, ["split", "sampler", "recovery", "native_nll", "sampled_nll", "seconds"]))
        lines.append("")

    lines.extend(["## Paired Deltas", ""])
    for steps in sorted(samples["steps"].unique()):
        lines.append(f"### Steps {steps} vs `{baseline}`")
        deltas = _paired_deltas(samples[samples["steps"] == steps], baseline)
        lines.append(_markdown_table(deltas, ["split", "sampler", "delta_recovery", "delta_native_nll", "win_fraction_recovery", "pairs"]))
        lines.append("")

    lines.extend(["## Remasking Diagnostics", ""])
    remask = _remask_table(trajectory)
    lines.append(_markdown_table(remask, ["split", "sampler", "steps", "remask_events", "total_remasked", "wrong_rate_unmasked", "remasked_wrong_rate", "wrong_rate_lift"]))
    lines.append("")

    lines.extend(["## Interpretation", ""])
    lines.extend(_interpretation(samples, baseline))
    lines.append("")
    return "\n".join(lines)


def _summary_table(samples: pd.DataFrame) -> list[dict]:
    grouped = (
        samples.groupby(["split", "sampler"], as_index=False)
        .agg(
            recovery=("recovery", "mean"),
            native_nll=("native_nll", "mean"),
            sampled_nll=("sampled_nll", "mean"),
            seconds=("seconds", "mean"),
        )
        .sort_values(["split", "recovery"], ascending=[True, False])
    )
    return grouped.to_dict("records")


def _paired_deltas(samples: pd.DataFrame, baseline: str) -> list[dict]:
    key_cols = ["target_id", "split", "steps", "sample_id"]
    base = samples[samples["sampler"] == baseline][key_cols + ["recovery", "native_nll"]].rename(
        columns={"recovery": "base_recovery", "native_nll": "base_native_nll"}
    )
    rows = []
    for sampler, frame in samples.groupby("sampler"):
        if sampler == baseline:
            continue
        merged = frame.merge(base, on=key_cols, how="inner")
        if merged.empty:
            continue
        grouped = merged.groupby("split")
        for split, split_frame in grouped:
            delta_recovery = split_frame["recovery"] - split_frame["base_recovery"]
            delta_nll = split_frame["native_nll"] - split_frame["base_native_nll"]
            rows.append(
                {
                    "split": split,
                    "sampler": sampler,
                    "delta_recovery": float(delta_recovery.mean()),
                    "delta_native_nll": float(delta_nll.mean()),
                    "win_fraction_recovery": float((delta_recovery > 0).mean()),
                    "pairs": int(len(split_frame)),
                }
            )
    return sorted(rows, key=lambda row: (row["split"], -row["delta_recovery"]))


def _remask_table(trajectory: pd.DataFrame) -> list[dict]:
    frame = trajectory[trajectory["remasked_count"] > 0].copy()
    if frame.empty:
        return []
    frame["weighted_remasked_wrong"] = frame["remasked_wrong_rate"] * frame["remasked_count"]
    grouped = (
        frame.groupby(["split", "sampler", "steps"], as_index=False)
        .agg(
            remask_events=("remasked_count", "count"),
            total_remasked=("remasked_count", "sum"),
            wrong_rate_unmasked=("wrong_rate_unmasked", "mean"),
            weighted_remasked_wrong=("weighted_remasked_wrong", "sum"),
        )
        .sort_values(["split", "sampler", "steps"])
    )
    grouped["remasked_wrong_rate"] = grouped["weighted_remasked_wrong"] / grouped["total_remasked"].clip(lower=1)
    grouped["wrong_rate_lift"] = grouped["remasked_wrong_rate"] - grouped["wrong_rate_unmasked"]
    return grouped.drop(columns=["weighted_remasked_wrong"]).to_dict("records")


def _interpretation(samples: pd.DataFrame, baseline: str) -> list[str]:
    lines = []
    for split in sorted(samples["split"].unique()):
        split_frame = samples[samples["split"] == split]
        best = (
            split_frame.groupby(["steps", "sampler"], as_index=False)
            .agg(recovery=("recovery", "mean"), native_nll=("native_nll", "mean"))
            .sort_values(["steps", "recovery"], ascending=[True, False])
        )
        for steps in sorted(split_frame["steps"].unique()):
            top = best[best["steps"] == steps].iloc[0]
            lines.append(
                f"- `{split}`, steps `{steps}`: best mean recovery is `{top['sampler']}` "
                f"({top['recovery']:.4f}, native NLL {top['native_nll']:.4f})."
            )
    lines.append(f"- Paired deltas use `{baseline}` as the baseline; positive recovery is better and negative native NLL is better.")
    return lines


def _gpu_table(gpu: dict) -> str:
    rows = []
    for point in ("start", "end"):
        for item in gpu.get(point, []):
            rows.append(
                {
                    "point": point,
                    "gpu_util": item.get("gpu_util_percent", float("nan")),
                    "mem_util": item.get("mem_util_percent", float("nan")),
                    "memory_mib": f"{item.get('mem_used_mib', float('nan')):.0f}/{item.get('mem_total_mib', float('nan')):.0f}",
                    "power_w": item.get("power_w", float("nan")),
                }
            )
    return _markdown_table(rows, ["point", "gpu_util", "mem_util", "memory_mib", "power_w"])


def _markdown_table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        values = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
