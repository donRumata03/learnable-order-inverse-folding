"""Profile the local pmpnndiff oracle-order rollout pipeline.

This is a preparation tool before larger feature/policy runs. It measures where
wall time and process CPU time go in the current single-target loop.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psutil
import torch

from order_learning.diffusion import AA_ALPHABET, PMPNNDiffBackend
from order_learning.scripts.run_diffusion_oracle_order_rollout import (
    MASK_TOKEN,
    _mean,
    _normalize_probs,
    _read_targets,
    _select_rows,
    _seq_to_tokens,
    _summarize,
    _tokens_to_seq,
    _topk,
    _write_csv,
)


@dataclass
class PhaseStats:
    wall_s: float = 0.0
    cpu_s: float = 0.0
    calls: int = 0
    cuda_s: float = 0.0
    cuda_calls: int = 0

    def add(self, wall_s: float, cpu_s: float, cuda_s: float | None = None) -> None:
        self.wall_s += wall_s
        self.cpu_s += cpu_s
        self.calls += 1
        if cuda_s is not None:
            self.cuda_s += cuda_s
            self.cuda_calls += 1


@dataclass
class Profiler:
    process: psutil.Process = field(default_factory=psutil.Process)
    phases: dict[str, PhaseStats] = field(default_factory=dict)

    def measure(self, phase: str):
        return _PhaseContext(self, phase)

    def add(self, phase: str, wall_s: float, cpu_s: float, cuda_s: float | None = None) -> None:
        self.phases.setdefault(phase, PhaseStats()).add(wall_s, cpu_s, cuda_s)

    def cpu_seconds(self) -> float:
        times = self.process.cpu_times()
        return float(times.user + times.system)

    def rows(self) -> list[dict]:
        total_wall = sum(stat.wall_s for stat in self.phases.values())
        total_cpu = sum(stat.cpu_s for stat in self.phases.values())
        rows = []
        for phase, stat in sorted(self.phases.items()):
            rows.append(
                {
                    "phase": phase,
                    "calls": stat.calls,
                    "wall_s": stat.wall_s,
                    "cpu_s": stat.cpu_s,
                    "wall_fraction": stat.wall_s / total_wall if total_wall else 0.0,
                    "cpu_fraction": stat.cpu_s / total_cpu if total_cpu else 0.0,
                    "mean_wall_ms": 1000.0 * stat.wall_s / max(1, stat.calls),
                    "mean_cpu_ms": 1000.0 * stat.cpu_s / max(1, stat.calls),
                    "cuda_s": stat.cuda_s,
                    "cuda_calls": stat.cuda_calls,
                    "mean_cuda_ms": 1000.0 * stat.cuda_s / max(1, stat.cuda_calls),
                }
            )
        return rows


class _PhaseContext:
    def __init__(self, profiler: Profiler, phase: str):
        self.profiler = profiler
        self.phase = phase

    def __enter__(self):
        self.wall_start = time.perf_counter()
        self.cpu_start = self.profiler.cpu_seconds()
        return self

    def __exit__(self, exc_type, exc, tb):
        wall_s = time.perf_counter() - self.wall_start
        cpu_s = self.profiler.cpu_seconds() - self.cpu_start
        self.profiler.add(self.phase, wall_s, cpu_s)
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-targets", type=int, default=50)
    parser.add_argument("--steps", default="5,10,20")
    parser.add_argument("--device", default=None)
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _select_rows(_read_targets(Path(args.targets)), args.split, args.max_targets)
    steps_grid = [int(item) for item in args.steps.split(",") if item.strip()]
    profiler = Profiler()
    gpu_start = _gpu_snapshot()
    total_start = time.perf_counter()

    with profiler.measure("backend_load"):
        backend = PMPNNDiffBackend(args.pmpnndiff_path, device=args.device)

    sample_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    paired_rows: list[dict] = []
    for target_idx, target in enumerate(rows):
        with profiler.measure("target_featurize_pdb"):
            entry = backend.featurize_target(target)
        with profiler.measure("target_make_denoiser_encode"):
            denoiser = backend.make_denoiser(entry)
        native_tokens = _seq_to_tokens(entry["seq"])
        for steps in steps_grid:
            by_policy = {}
            for policy in ("pmax", "oracle_native_ce"):
                result = profiled_order_rollout(
                    denoiser,
                    native_tokens,
                    steps=steps,
                    policy=policy,
                    profiler=profiler,
                )
                by_policy[policy] = result
                sample_rows.append(
                    {
                        "target_id": target["target_id"],
                        "split": target.get("split", ""),
                        "target_index": target_idx,
                        "steps": steps,
                        "policy": policy,
                        "recovery": result["recovery"],
                        "native_nll": result["native_nll"],
                        "sampled_nll": result["sampled_nll"],
                        "model_calls": result["model_calls"],
                    }
                )
                with profiler.measure("row_log_build"):
                    for traj in result["trajectory"]:
                        trajectory_rows.append(
                            {
                                "target_id": target["target_id"],
                                "split": target.get("split", ""),
                                "target_index": target_idx,
                                "steps": steps,
                                "policy": policy,
                                **traj,
                            }
                        )
            paired_rows.append(
                {
                    "target_id": target["target_id"],
                    "split": target.get("split", ""),
                    "target_index": target_idx,
                    "steps": steps,
                    "pmax_recovery": by_policy["pmax"]["recovery"],
                    "oracle_recovery": by_policy["oracle_native_ce"]["recovery"],
                    "delta_recovery": by_policy["oracle_native_ce"]["recovery"] - by_policy["pmax"]["recovery"],
                    "pmax_native_nll": by_policy["pmax"]["native_nll"],
                    "oracle_native_nll": by_policy["oracle_native_ce"]["native_nll"],
                    "delta_native_nll": by_policy["pmax"]["native_nll"] - by_policy["oracle_native_ce"]["native_nll"],
                }
            )

    with profiler.measure("write_outputs"):
        _write_csv(out_dir / "sample_metrics.csv", sample_rows)
        _write_csv(out_dir / "trajectory.csv", trajectory_rows)
        _write_csv(out_dir / "paired_deltas.csv", paired_rows)

    total_s = time.perf_counter() - total_start
    gpu_end = _gpu_snapshot()
    profile_rows = profiler.rows()
    _write_csv(out_dir / "profile_phases.csv", profile_rows)
    summary = {
        "mode": "pmpnndiff_pipeline_profile",
        "targets": len(rows),
        "split": args.split,
        "steps": steps_grid,
        "total_s": total_s,
        "seconds_per_target": total_s / max(1, len(rows)),
        "rollout_summary": _summarize(paired_rows),
        "profile": profile_rows,
        "estimates": _runtime_estimates(total_s / max(1, len(rows))),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "gpu_utilization.json").write_text(
        json.dumps({"start": gpu_start, "end": gpu_end}, indent=2),
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", summary, gpu_start, gpu_end)
    print(json.dumps(summary, indent=2))


def profiled_order_rollout(denoiser, native_tokens: np.ndarray, *, steps: int, policy: str, profiler: Profiler) -> dict:
    length = len(native_tokens)
    current = np.full(length, MASK_TOKEN, dtype=np.int64)
    unmasked = np.zeros(length, dtype=bool)
    trajectory = []
    model_calls = 0

    for step in range(1, steps + 1):
        probs = _timed_predict(denoiser, current, step=step, total_steps=steps, profiler=profiler)
        model_calls += 1
        with profiler.measure("policy_numpy_update"):
            pred = np.argmax(probs, axis=1).astype(np.int64)
            masked_indices = np.flatnonzero(~unmasked)
            if len(masked_indices) == 0:
                break
            target_unmasked = int(np.floor(length * step / steps))
            if step == steps:
                target_unmasked = length
            add_count = max(0, min(len(masked_indices), target_unmasked - int(unmasked.sum())))
            if add_count <= 0:
                continue
            pmax = probs.max(axis=1)
            native_nll = -np.log(probs[np.arange(length), native_tokens] + 1e-8)
            if policy == "pmax":
                picked = _topk(masked_indices, np.log(pmax + 1e-8), add_count, descending=True)
            else:
                picked = _topk(masked_indices, native_nll, add_count, descending=False)
            current[picked] = pred[picked]
            unmasked[picked] = True
            unmasked_indices = np.flatnonzero(unmasked)
            trajectory.append(
                {
                    "step": step,
                    "target_unmasked": target_unmasked,
                    "actual_unmasked": int(unmasked.sum()),
                    "added_count": int(len(picked)),
                    "selected_correct": _mean(pred[picked] == native_tokens[picked]),
                    "selected_native_nll": _mean(native_nll[picked]),
                    "selected_log_pmax": _mean(np.log(pmax[picked] + 1e-8)),
                    "partial_recovery": _mean(current[unmasked_indices] == native_tokens[unmasked_indices]),
                }
            )

    final_probs = _timed_predict(denoiser, current, step=steps, total_steps=steps, profiler=profiler)
    model_calls += 1
    with profiler.measure("final_metrics_numpy"):
        final_mask = np.ones(length, dtype=bool)
        native_prob = final_probs[np.arange(length), native_tokens]
        sampled_prob = final_probs[np.arange(length), np.clip(current, 0, len(AA_ALPHABET) - 1)]
        return {
            "sequence": _tokens_to_seq(current, native_tokens),
            "recovery": _mean(current[final_mask] == native_tokens[final_mask]),
            "native_nll": _mean(-np.log(native_prob[final_mask] + 1e-8)),
            "sampled_nll": _mean(-np.log(sampled_prob[final_mask] + 1e-8)),
            "model_calls": model_calls,
            "trajectory": trajectory,
        }


def _timed_predict(denoiser, current: np.ndarray, *, step: int, total_steps: int, profiler: Profiler) -> np.ndarray:
    cuda_start = cuda_end = None
    if torch.cuda.is_available() and str(denoiser.device).startswith("cuda"):
        cuda_start = torch.cuda.Event(enable_timing=True)
        cuda_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        cuda_start.record()
    wall_start = time.perf_counter()
    cpu_start = profiler.cpu_seconds()
    probs = _normalize_probs(denoiser.predict_proba(current, step=step, total_steps=total_steps))
    if cuda_end is not None and cuda_start is not None:
        cuda_end.record()
        torch.cuda.synchronize()
        cuda_s = cuda_start.elapsed_time(cuda_end) / 1000.0
    else:
        cuda_s = None
    profiler.add("denoiser_predict_proba", time.perf_counter() - wall_start, profiler.cpu_seconds() - cpu_start, cuda_s)
    return probs


def _runtime_estimates(seconds_per_target: float) -> dict:
    counts = {
        "cath_train": 16699,
        "cath_val": 1529,
        "cath_test": 1882,
        "cath_full_manifest": 20110,
    }
    return {
        key: {
            "targets": value,
            "seconds": seconds_per_target * value,
            "hours": seconds_per_target * value / 3600.0,
        }
        for key, value in counts.items()
    }


def _write_report(path: Path, summary: dict, gpu_start: list[dict], gpu_end: list[dict]) -> None:
    lines = [
        "# Diffusion Pipeline Profile",
        "",
        f"Mode: `{summary['mode']}`.",
        f"Split: `{summary['split']}`. Targets profiled: `{summary['targets']}`.",
        f"Steps: `{summary['steps']}`.",
        f"Wall time: `{summary['total_s']:.2f}` seconds.",
        f"Seconds per target: `{summary['seconds_per_target']:.4f}`.",
        "",
        "## GPU",
        "",
        f"Start: `{gpu_start}`",
        "",
        f"End: `{gpu_end}`",
        "",
        "## Phase Profile",
        "",
        "| phase | calls | wall s | wall % | CPU s | CPU % | mean wall ms | mean CUDA ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary["profile"], key=lambda item: item["wall_s"], reverse=True):
        lines.append(
            f"| `{row['phase']}` | {row['calls']} | {row['wall_s']:.3f} | "
            f"{100 * row['wall_fraction']:.1f} | {row['cpu_s']:.3f} | "
            f"{100 * row['cpu_fraction']:.1f} | {row['mean_wall_ms']:.2f} | "
            f"{row['mean_cuda_ms']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Runtime Estimates",
            "",
            "| scope | targets | estimated time |",
            "|---|---:|---:|",
        ]
    )
    for key, value in summary["estimates"].items():
        lines.append(f"| `{key}` | {value['targets']} | {value['hours']:.2f} h |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This profile measures the current single-target Python loop. `denoiser_predict_proba` includes pmpnndiff decode, softmax, GPU-to-CPU transfer, and NumPy normalization. `policy_numpy_update` is the current CPU-side argmax/top-k/mask update path.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _gpu_snapshot() -> list[dict]:
    query = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(query, check=True, capture_output=True, text=True, timeout=10)
    except Exception as exc:
        return [{"error": str(exc)}]
    rows = []
    for line in proc.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 7:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "gpu_util_percent": float(parts[2]),
                "mem_util_percent": float(parts[3]),
                "mem_used_mib": float(parts[4]),
                "mem_total_mib": float(parts[5]),
                "power_w": float(parts[6]),
            }
        )
    return rows


if __name__ == "__main__":
    main()
