"""Profile batched pmpnndiff rollouts.

The earlier oracle-order runner feeds one target at a time. This script keeps a
batch of padded proteins on GPU, updates masks with torch operations, and only
copies final metrics to CPU. It is a prototype for making larger GPUs useful.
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
import torch.nn.functional as F

from order_learning.diffusion import AA_ALPHABET, PMPNNDiffBackend
from order_learning.scripts.run_diffusion_oracle_order_rollout import (
    _read_targets,
    _select_rows,
    _summarize,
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

    def cpu_seconds(self) -> float:
        times = self.process.cpu_times()
        return float(times.user + times.system)

    def add(self, phase: str, wall_s: float, cpu_s: float, cuda_s: float | None = None) -> None:
        self.phases.setdefault(phase, PhaseStats()).add(wall_s, cpu_s, cuda_s)

    def measure(self, phase: str):
        return _PhaseContext(self, phase)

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
        self.profiler.add(
            self.phase,
            time.perf_counter() - self.wall_start,
            self.profiler.cpu_seconds() - self.cpu_start,
        )
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-targets", type=int, default=50)
    parser.add_argument("--steps", default="5,10,20")
    parser.add_argument("--batch-sizes", default="1,2,4,8,16")
    parser.add_argument("--device", default=None)
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _select_rows(_read_targets(Path(args.targets)), args.split, args.max_targets)
    steps_grid = [int(item) for item in args.steps.split(",") if item.strip()]
    batch_sizes = [int(item) for item in args.batch_sizes.split(",") if item.strip()]

    gpu_start = _gpu_snapshot()
    start = time.perf_counter()
    backend_profiler = Profiler()
    with backend_profiler.measure("backend_load"):
        backend = PMPNNDiffBackend(args.pmpnndiff_path, device=args.device)

    with backend_profiler.measure("target_featurize_pdb"):
        entries = [backend.featurize_target(row) for row in rows]
    indexed_entries = list(enumerate(entries))
    indexed_entries.sort(key=lambda item: len(item[1]["seq"]))

    sweep_rows: list[dict] = []
    all_profile_rows: list[dict] = []
    for batch_size in batch_sizes:
        profiler = Profiler()
        paired_rows: list[dict] = []
        total_batch_start = time.perf_counter()
        for batch_indices in _chunks(indexed_entries, batch_size):
            original_indices = [idx for idx, _entry in batch_indices]
            batch_entries = [_entry for _idx, _entry in batch_indices]
            with profiler.measure("make_batch_encode"):
                obj = backend._batch_cls(batch_entries, backend.device)
                denoiser = BatchedPMPNNDiffDenoiser(backend.model, obj)
            for steps in steps_grid:
                by_policy = {}
                for policy in ("pmax", "oracle_native_ce"):
                    by_policy[policy] = run_batched_order_rollout(
                        denoiser,
                        steps=steps,
                        policy=policy,
                        profiler=profiler,
                    )
                for local_idx, original_idx in enumerate(original_indices):
                    target = rows[original_idx]
                    paired_rows.append(
                        {
                            "target_id": target["target_id"],
                            "split": target.get("split", ""),
                            "target_index": original_idx,
                            "steps": steps,
                            "pmax_recovery": by_policy["pmax"]["recovery"][local_idx],
                            "oracle_recovery": by_policy["oracle_native_ce"]["recovery"][local_idx],
                            "delta_recovery": by_policy["oracle_native_ce"]["recovery"][local_idx]
                            - by_policy["pmax"]["recovery"][local_idx],
                            "pmax_native_nll": by_policy["pmax"]["native_nll"][local_idx],
                            "oracle_native_nll": by_policy["oracle_native_ce"]["native_nll"][local_idx],
                            "delta_native_nll": by_policy["pmax"]["native_nll"][local_idx]
                            - by_policy["oracle_native_ce"]["native_nll"][local_idx],
                        }
                    )
        elapsed = time.perf_counter() - total_batch_start
        profile_rows = profiler.rows()
        for row in profile_rows:
            all_profile_rows.append({"batch_size": batch_size, **row})
        steady_forward_cuda = sum(row["cuda_s"] for row in profile_rows if row["phase"] == "batched_predict_logits")
        sweep_rows.append(
            {
                "batch_size": batch_size,
                "targets": len(rows),
                "total_s_excluding_backend_and_featurize": elapsed,
                "seconds_per_target": elapsed / max(1, len(rows)),
                "targets_per_second": len(rows) / elapsed if elapsed else 0.0,
                "batched_predict_cuda_s": steady_forward_cuda,
                "rollout_summary": json.dumps(_summarize(paired_rows), sort_keys=True),
            }
        )
        _write_csv(out_dir / f"paired_deltas_b{batch_size}.csv", paired_rows)

    gpu_end = _gpu_snapshot()
    total_s = time.perf_counter() - start
    _write_csv(out_dir / "batch_sweep.csv", sweep_rows)
    _write_csv(out_dir / "profile_phases.csv", all_profile_rows)
    summary = {
        "mode": "pmpnndiff_batched_pipeline_profile",
        "targets": len(rows),
        "split": args.split,
        "steps": steps_grid,
        "batch_sizes": batch_sizes,
        "total_s": total_s,
        "one_time_profile": backend_profiler.rows(),
        "sweep": sweep_rows,
        "best": min(sweep_rows, key=lambda row: row["seconds_per_target"]) if sweep_rows else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "gpu_utilization.json").write_text(
        json.dumps({"start": gpu_start, "end": gpu_end}, indent=2),
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", summary, gpu_start, gpu_end)
    print(json.dumps(summary, indent=2))


class BatchedPMPNNDiffDenoiser:
    def __init__(self, model, obj):
        self.model = model
        self.obj = obj
        self.device = next(model.parameters()).device
        with torch.inference_mode():
            self.h_V, self.h_E, self.E_idx = model._denoise_fn.encode(
                obj.X,
                obj.S,
                obj.mask,
                obj.chain_M,
                obj.residue_idx,
                obj.chain_encoding_all,
            )

    def diffusion_timestep(self, step: int, total_steps: int) -> int:
        if total_steps <= 1:
            return 1
        progress = (int(step) - 1) / max(int(total_steps) - 1, 1)
        t = round((1.0 - progress) * (self.model.num_timesteps - 1))
        return max(1, min(self.model.num_timesteps - 1, int(t)))

    def predict_logits(self, current_tokens: torch.Tensor, *, step: int, total_steps: int) -> torch.Tensor:
        x_t = torch.where(
            current_tokens < 0,
            torch.full_like(current_tokens, int(self.model.mask_id)),
            current_tokens,
        )
        t_value = self.diffusion_timestep(step, total_steps)
        t_tensor = torch.full((self.obj.B,), t_value, device=self.device, dtype=torch.long)
        one_hot_x_t = F.one_hot(x_t, self.model.num_classes)
        h_S = self.model._denoise_fn.W_s(self.obj.B, t_tensor, self.obj.N, one_hot_x_t)
        return self.model._denoise_fn.decode(
            self.obj.mask,
            self.obj.chain_M,
            self.h_V,
            self.h_E,
            self.E_idx,
            h_S,
        )[:, :, :20]


def run_batched_order_rollout(
    denoiser: BatchedPMPNNDiffDenoiser,
    *,
    steps: int,
    policy: str,
    profiler: Profiler,
) -> dict:
    obj = denoiser.obj
    valid = obj.mask.bool()
    native = obj.S.long()
    lengths = valid.sum(dim=1)
    current = torch.full_like(native, int(denoiser.model.mask_id))
    current = current.masked_fill(~valid, -1)
    unmasked = ~valid

    for step in range(1, steps + 1):
        logits = _timed_predict_logits(denoiser, current, step=step, total_steps=steps, profiler=profiler)
        with profiler.measure("batched_policy_update"):
            probs = torch.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1)
            pmax = torch.amax(probs, dim=-1)
            native_prob = probs.gather(2, native.clamp(min=0, max=19).unsqueeze(-1)).squeeze(-1)
            native_nll = -torch.log(native_prob.clamp_min(1e-8))
            score = torch.log(pmax.clamp_min(1e-8)) if policy == "pmax" else -native_nll
            masked = valid & ~unmasked
            score = score.masked_fill(~masked, -torch.inf)

            target_unmasked = torch.floor(lengths.float() * step / steps).long()
            if step == steps:
                target_unmasked = lengths
            add_counts = (target_unmasked - (unmasked & valid).sum(dim=1)).clamp(min=0)
            for batch_idx, add_count in enumerate(add_counts.tolist()):
                if add_count <= 0:
                    continue
                row_masked = torch.nonzero(masked[batch_idx], as_tuple=False).squeeze(-1)
                if row_masked.numel() == 0:
                    continue
                k = min(add_count, int(row_masked.numel()))
                picked_local = torch.topk(score[batch_idx, row_masked], k=k).indices
                picked = row_masked[picked_local]
                current[batch_idx, picked] = pred[batch_idx, picked]
                unmasked[batch_idx, picked] = True

    final_logits = _timed_predict_logits(denoiser, current, step=steps, total_steps=steps, profiler=profiler)
    with profiler.measure("batched_final_metrics"):
        final_probs = torch.softmax(final_logits, dim=-1)
        native_prob = final_probs.gather(2, native.clamp(min=0, max=19).unsqueeze(-1)).squeeze(-1)
        sampled_prob = final_probs.gather(2, current.clamp(min=0, max=19).unsqueeze(-1)).squeeze(-1)
        correct = (current == native) & valid
        recovery = (correct.sum(dim=1).float() / lengths.clamp_min(1).float()).detach().cpu().numpy().astype(float)
        native_nll = ((-torch.log(native_prob.clamp_min(1e-8)) * valid).sum(dim=1) / lengths.clamp_min(1)).detach().cpu().numpy().astype(float)
        sampled_nll = ((-torch.log(sampled_prob.clamp_min(1e-8)) * valid).sum(dim=1) / lengths.clamp_min(1)).detach().cpu().numpy().astype(float)
    return {
        "recovery": recovery.tolist(),
        "native_nll": native_nll.tolist(),
        "sampled_nll": sampled_nll.tolist(),
    }


def _timed_predict_logits(
    denoiser: BatchedPMPNNDiffDenoiser,
    current: torch.Tensor,
    *,
    step: int,
    total_steps: int,
    profiler: Profiler,
) -> torch.Tensor:
    cuda_start = cuda_end = None
    if torch.cuda.is_available() and str(denoiser.device).startswith("cuda"):
        cuda_start = torch.cuda.Event(enable_timing=True)
        cuda_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        cuda_start.record()
    wall_start = time.perf_counter()
    cpu_start = profiler.cpu_seconds()
    with torch.inference_mode():
        logits = denoiser.predict_logits(current, step=step, total_steps=total_steps)
    if cuda_end is not None and cuda_start is not None:
        cuda_end.record()
        torch.cuda.synchronize()
        cuda_s = cuda_start.elapsed_time(cuda_end) / 1000.0
    else:
        cuda_s = None
    profiler.add("batched_predict_logits", time.perf_counter() - wall_start, profiler.cpu_seconds() - cpu_start, cuda_s)
    return logits


def _chunks(values: list, size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _write_report(path: Path, summary: dict, gpu_start: list[dict], gpu_end: list[dict]) -> None:
    lines = [
        "# Batched Diffusion Pipeline Profile",
        "",
        f"Targets: `{summary['targets']}`. Split: `{summary['split']}`. Steps: `{summary['steps']}`.",
        "",
        "## GPU",
        "",
        f"Start: `{gpu_start}`",
        "",
        f"End: `{gpu_end}`",
        "",
        "## Batch Sweep",
        "",
        "| batch size | seconds/target | targets/s | predict CUDA s |",
        "|---:|---:|---:|---:|",
    ]
    for row in summary["sweep"]:
        lines.append(
            f"| {row['batch_size']} | {row['seconds_per_target']:.4f} | "
            f"{row['targets_per_second']:.2f} | {row['batched_predict_cuda_s']:.3f} |"
        )
    best = summary["best"]
    if best:
        lines.extend(
            [
                "",
                "## Interpretation",
                "",
                f"Best measured batch size: `{best['batch_size']}` with `{best['seconds_per_target']:.4f}s/target`.",
                "This prototype keeps rollout state and policy scores on GPU and batches padded proteins by length-sorted groups. It is the path that can make stronger GPUs useful.",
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
