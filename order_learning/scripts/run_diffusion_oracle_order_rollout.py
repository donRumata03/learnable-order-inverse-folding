"""Compare pmax rollout with a native-CE oracle order rollout.

This is a cheating upper bound: the oracle may use the native amino acid only to
choose which masked positions to reveal. The token written at each chosen
position remains the denoiser argmax, exactly as in the pmax rollout.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from order_learning.diffusion import AA_ALPHABET, PMPNNDiffBackend

MASK_TOKEN = -1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-targets", type=int, default=200)
    parser.add_argument("--steps", default="5,10,20")
    parser.add_argument("--device", default=None)
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _select_rows(_read_targets(Path(args.targets)), args.split, args.max_targets)
    steps_grid = [int(item) for item in args.steps.split(",") if item.strip()]

    gpu_start = _gpu_snapshot()
    start = time.perf_counter()
    backend = PMPNNDiffBackend(args.pmpnndiff_path, device=args.device)

    sample_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    paired_rows: list[dict] = []
    for target_idx, target in enumerate(rows):
        entry = backend.featurize_target(target)
        denoiser = backend.make_denoiser(entry)
        native_tokens = _seq_to_tokens(entry["seq"])
        for steps in steps_grid:
            by_policy = {}
            for policy in ("pmax", "oracle_native_ce"):
                result = run_order_rollout(denoiser, native_tokens, steps=steps, policy=policy)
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
                        "sequence": result["sequence"],
                    }
                )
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

    total_s = time.perf_counter() - start
    gpu_end = _gpu_snapshot()
    _write_csv(out_dir / "sample_metrics.csv", sample_rows)
    _write_csv(out_dir / "trajectory.csv", trajectory_rows)
    _write_csv(out_dir / "paired_deltas.csv", paired_rows)
    summary = {
        "mode": "pmpnndiff_oracle_order_rollout",
        "targets": len(rows),
        "split": args.split,
        "steps": steps_grid,
        "total_s": total_s,
        "summary": _summarize(paired_rows),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "gpu_utilization.json").write_text(
        json.dumps({"start": gpu_start, "end": gpu_end}, indent=2),
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", summary, gpu_start, gpu_end)
    print(json.dumps(summary, indent=2))


def run_order_rollout(denoiser, native_tokens: np.ndarray, *, steps: int, policy: str) -> dict:
    if policy not in {"pmax", "oracle_native_ce"}:
        raise ValueError(f"unknown policy {policy!r}")
    length = len(native_tokens)
    current = np.full(length, MASK_TOKEN, dtype=np.int64)
    unmasked = np.zeros(length, dtype=bool)
    trajectory = []
    model_calls = 0

    for step in range(1, steps + 1):
        probs = _normalize_probs(denoiser.predict_proba(current, step=step, total_steps=steps))
        model_calls += 1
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

    final_probs = _normalize_probs(denoiser.predict_proba(current, step=steps, total_steps=steps))
    model_calls += 1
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


def _summarize(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row["steps"]), []).append(row)
    return {
        steps: {
            "targets": len(values),
            "pmax_recovery": _mean(float(v["pmax_recovery"]) for v in values),
            "oracle_recovery": _mean(float(v["oracle_recovery"]) for v in values),
            "delta_recovery": _mean(float(v["delta_recovery"]) for v in values),
            "oracle_win_fraction": _mean(float(v["delta_recovery"]) > 0 for v in values),
            "oracle_tie_fraction": _mean(float(v["delta_recovery"]) == 0 for v in values),
            "pmax_native_nll": _mean(float(v["pmax_native_nll"]) for v in values),
            "oracle_native_nll": _mean(float(v["oracle_native_nll"]) for v in values),
            "delta_native_nll": _mean(float(v["delta_native_nll"]) for v in values),
        }
        for steps, values in sorted(grouped.items(), key=lambda item: int(item[0]))
    }


def _write_report(path: Path, summary: dict, gpu_start: list[dict], gpu_end: list[dict]) -> None:
    lines = [
        "# Oracle-Order Rollout Diagnostic",
        "",
        f"Mode: `{summary['mode']}`.",
        f"Split: `{summary['split']}`. Targets: `{summary['targets']}`.",
        f"Steps: `{summary['steps']}`.",
        f"Wall time: `{summary['total_s']:.2f}` seconds.",
        "",
        "This is a cheating upper bound on order only: `oracle_native_ce` chooses the next positions by native CE, but each selected position still receives the denoiser argmax token.",
        "",
        "## GPU",
        "",
        f"Start: `{gpu_start}`",
        "",
        f"End: `{gpu_end}`",
        "",
        "## Final Recovery",
        "",
        "| steps | targets | pmax recovery | oracle-order recovery | delta | oracle win fraction | native NLL delta |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for steps, row in summary["summary"].items():
        lines.append(
            f"| {steps} | {row['targets']} | {row['pmax_recovery']:.4f} | "
            f"{row['oracle_recovery']:.4f} | {row['delta_recovery']:+.4f} | "
            f"{row['oracle_win_fraction']:.4f} | {row['delta_native_nll']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "If the oracle-order rollout has a large final recovery gain over pmax, then the masked-state oracle gap is actionable. If the gain is near zero, then better local CE ordering does not translate into better final sequences under argmax pmpnndiff decoding.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float32)
    probs = probs[:, : len(AA_ALPHABET)]
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = np.maximum(probs, 1e-8)
    return probs / probs.sum(axis=1, keepdims=True).clip(min=1e-8)


def _topk(indices: np.ndarray, scores: np.ndarray, count: int, *, descending: bool) -> np.ndarray:
    if count <= 0:
        return np.asarray([], dtype=np.int64)
    scoped = scores[indices]
    primary = -scoped if descending else scoped
    order = np.lexsort((indices, primary))
    return indices[order[: min(count, len(indices))]]


def _seq_to_tokens(seq: str) -> np.ndarray:
    lookup = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}
    return np.asarray([lookup[aa] for aa in seq], dtype=np.int64)


def _tokens_to_seq(tokens: np.ndarray, native_tokens: np.ndarray) -> str:
    chars = []
    for token, native in zip(tokens, native_tokens, strict=True):
        chars.append(AA_ALPHABET[int(native if token == MASK_TOKEN else token)])
    return "".join(chars)


def _mean(values) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan")
    return float(arr.mean())


def _read_targets(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _select_rows(rows: list[dict], split: str, max_targets: int) -> list[dict]:
    selected = [row for row in rows if not split or row.get("split", "") == split]
    if max_targets > 0:
        selected = selected[:max_targets]
    return selected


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


if __name__ == "__main__":
    main()
