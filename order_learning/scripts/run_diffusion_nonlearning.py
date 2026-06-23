"""Run Stage 1 non-learning masked-diffusion baselines."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from order_learning.diffusion import (
    AA_ALPHABET,
    DiffusionRunConfig,
    FixedProbabilityDenoiser,
    PMPNNDiffBackend,
    run_diffusion_sample,
)
from order_learning.proteinmpnn_adapter.real_backend import RealProteinMPNNBackend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--samplers",
        default="random,purity,pmax,margin,entropy_low,p2_pmax_stored_remask,p2_pmax_block_probe",
    )
    parser.add_argument("--steps", default="5,10,20")
    parser.add_argument("--samples-per-target", type=int, default=4)
    parser.add_argument("--max-per-split", type=int, default=0)
    parser.add_argument("--limit-targets", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mock", action="store_true", help="Use native-biased synthetic probabilities.")
    parser.add_argument(
        "--denoiser",
        choices=("proteinmpnn_fixed", "pmpnndiff"),
        default="proteinmpnn_fixed",
        help="Frozen denoiser backend for non-mock runs.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--repo-path", default="external/ProteinMPNN")
    parser.add_argument("--weights-path", default="external/ProteinMPNN/vanilla_model_weights/v_48_020.pt")
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sample-tokens", action="store_true")
    parser.add_argument("--remask-fraction", type=float, default=0.05)
    parser.add_argument("--remask-until", type=float, default=0.7)
    parser.add_argument("--purity-prior-weight", type=float, default=2.0)
    parser.add_argument("--block-probe-multiplier", type=int, default=4)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _limit_rows(_read_targets(Path(args.targets)), args.max_per_split, args.limit_targets)
    samplers = [item.strip() for item in args.samplers.split(",") if item.strip()]
    steps_grid = [int(item) for item in args.steps.split(",") if item.strip()]
    gpu_start = _gpu_snapshot()
    start = time.perf_counter()

    denoiser_mode = "mock" if args.mock else args.denoiser
    backend = None
    if not args.mock and args.denoiser == "proteinmpnn_fixed":
        backend = RealProteinMPNNBackend(args.repo_path, args.weights_path, device=args.device)
    elif not args.mock and args.denoiser == "pmpnndiff":
        backend = PMPNNDiffBackend(args.pmpnndiff_path, device=args.device)

    sample_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    for target_idx, target in enumerate(rows):
        native_seq = target["native_seq"]
        if args.mock:
            probs = _mock_probs(native_seq, args.seed + target_idx)
            design_mask = np.ones(len(native_seq), dtype=bool)
            denoiser = FixedProbabilityDenoiser(probs)
        elif args.denoiser == "pmpnndiff":
            assert isinstance(backend, PMPNNDiffBackend)
            entry = backend.featurize_target(target)
            native_seq = entry["seq"]
            design_mask = np.ones(len(native_seq), dtype=bool)
            denoiser = backend.make_denoiser(entry)
        else:
            assert backend is not None
            mpnn_target = backend.featurize_pdb(target["target_id"], target["pdb_path"], target.get("chain_id") or "A")
            probs = backend.unconditional_probs(mpnn_target)
            design_mask = (
                (mpnn_target.mask * mpnn_target.chain_M * mpnn_target.chain_M_pos)[0, : len(mpnn_target.native_seq)]
                .detach()
                .cpu()
                .numpy()
                > 0.5
            )
            native_seq = mpnn_target.native_seq
            denoiser = FixedProbabilityDenoiser(probs)

        for steps in steps_grid:
            for sampler in samplers:
                for sample_id in range(args.samples_per_target):
                    config = DiffusionRunConfig(
                        sampler=sampler,
                        steps=steps,
                        sample_tokens=args.sample_tokens,
                        temperature=args.temperature,
                        remask_fraction=args.remask_fraction,
                        remask_until=args.remask_until,
                        purity_prior_weight=args.purity_prior_weight,
                        block_probe_multiplier=args.block_probe_multiplier,
                    )
                    sample_start = time.perf_counter()
                    result = run_diffusion_sample(
                        denoiser,
                        native_seq,
                        config,
                        seed=args.seed + 1009 * target_idx + 97 * sample_id + steps,
                        design_mask=design_mask,
                    )
                    elapsed = time.perf_counter() - sample_start
                    sample_row = {
                        "target_id": target["target_id"],
                        "split": target.get("split", ""),
                        "sampler": sampler,
                        "steps": steps,
                        "sample_id": sample_id,
                        "recovery": result["recovery"],
                        "native_nll": result["native_nll"],
                        "sampled_nll": result["sampled_nll"],
                        "model_calls": result["model_calls"],
                        "seconds": elapsed,
                        "sequence": result["sequence"],
                    }
                    sample_rows.append(sample_row)
                    for traj in result["trajectory"]:
                        trajectory_rows.append(
                            {
                                "target_id": target["target_id"],
                                "split": target.get("split", ""),
                                "sampler": sampler,
                                "steps": steps,
                                "sample_id": sample_id,
                                **traj,
                            }
                        )

    total_s = time.perf_counter() - start
    gpu_end = _gpu_snapshot()
    _write_csv(out_dir / "sample_metrics.csv", sample_rows)
    _write_csv(out_dir / "trajectory.csv", trajectory_rows)
    summary = _summary(sample_rows)
    payload = {
        "mode": denoiser_mode,
        "targets": len(rows),
        "samplers": samplers,
        "steps": steps_grid,
        "samples_per_target": args.samples_per_target,
        "total_s": total_s,
        "summary": summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "gpu_utilization.json").write_text(
        json.dumps({"start": gpu_start, "end": gpu_end}, indent=2),
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", payload, gpu_start, gpu_end)
    print(json.dumps(payload, indent=2))


def _read_targets(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _limit_rows(rows: list[dict], max_per_split: int, limit_targets: int) -> list[dict]:
    if max_per_split > 0:
        counts: dict[str, int] = {}
        limited = []
        for row in rows:
            split = str(row.get("split", ""))
            if counts.get(split, 0) >= max_per_split:
                continue
            counts[split] = counts.get(split, 0) + 1
            limited.append(row)
        rows = limited
    if limit_targets > 0:
        rows = rows[:limit_targets]
    return rows


def _mock_probs(native_seq: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.ones(len(AA_ALPHABET), dtype=np.float32), size=len(native_seq)).astype(np.float32)
    lookup = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}
    for idx, aa in enumerate(native_seq):
        if aa in lookup:
            probs[idx, lookup[aa]] += 1.5
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def _summary(rows: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        key = (str(row["sampler"]), str(row["steps"]), str(row["split"]))
        grouped.setdefault(key, []).append(row)
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for (sampler, steps, split), values in sorted(grouped.items()):
        bucket = summary.setdefault(sampler, {}).setdefault(steps, {})
        prefix = split or "all"
        bucket[f"{prefix}_recovery"] = float(np.mean([float(v["recovery"]) for v in values]))
        bucket[f"{prefix}_native_nll"] = float(np.mean([float(v["native_nll"]) for v in values]))
        bucket[f"{prefix}_sampled_nll"] = float(np.mean([float(v["sampled_nll"]) for v in values]))
        bucket[f"{prefix}_seconds_per_sample"] = float(np.mean([float(v["seconds"]) for v in values]))
        bucket[f"{prefix}_model_calls"] = float(np.mean([float(v["model_calls"]) for v in values]))
    return summary


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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


def _write_report(path: Path, payload: dict, gpu_start: list[dict], gpu_end: list[dict]) -> None:
    lines = [
        "# Diffusion Non-Learning Baselines",
        "",
        f"Mode: `{payload['mode']}`.",
        f"Targets: `{payload['targets']}`. Samples per target: `{payload['samples_per_target']}`.",
        f"Total wall time: `{payload['total_s']:.2f}` seconds.",
        "",
        "This is the Stage 1 runner from `DIFFUSION_EXPERIMENT_PLAN.md`: random, purity, pmax, margin, entropy-low, stored-confidence P2 remasking, and block-probe P2 remasking. Modes: `mock` uses synthetic native-biased probabilities, `proteinmpnn_fixed` uses a fixed matrix of ProteinMPNN backbone-only probabilities, and `pmpnndiff` calls the upstream masked-state diffusion denoiser at every sampler step.",
        "",
        "## GPU",
        "",
        f"Start: `{gpu_start}`",
        "",
        f"End: `{gpu_end}`",
        "",
        "## Summary",
        "",
    ]
    for sampler, by_steps in payload["summary"].items():
        lines.append(f"### {sampler}")
        for steps, metrics in by_steps.items():
            rendered = ", ".join(f"{key}={value:.4f}" for key, value in metrics.items())
            lines.append(f"- steps `{steps}`: {rendered}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
