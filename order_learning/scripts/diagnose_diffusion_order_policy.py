"""Offline postmortem diagnostics for a trained diffusion order policy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from types import SimpleNamespace
import subprocess
import time
from pathlib import Path

import torch

from order_learning.diffusion import PMPNNDiffBackend
from order_learning.scripts.profile_batched_diffusion_pipeline import BatchedPMPNNDiffDenoiser
from order_learning.scripts.run_diffusion_oracle_order_rollout import _read_targets, _write_csv
from order_learning.scripts.train_diffusion_order_policy import (
    build_policy_from_checkpoint,
    _policy_features,
    _policy_raw_scores,
    _policy_scores,
    _predict_logits_and_maybe_hidden,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--steps", default="5,10,20")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-targets-per-split", type=int, default=0)
    parser.add_argument("--paired-dir", default="")
    parser.add_argument("--device", default=None)
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    parser.add_argument("--entry-cache-dir", default="")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_start = _gpu_snapshot()
    started_at = time.perf_counter()

    all_rows = _read_targets(Path(args.targets))
    rows_by_split = {
        split: _limit([row for row in all_rows if row.get("split", "") == split], args.max_targets_per_split)
        for split in [item.strip() for item in args.splits.split(",") if item.strip()]
    }
    row_lookup = {row["target_id"]: row for row in all_rows}
    steps_grid = [int(item) for item in args.steps.split(",") if item.strip()]

    backend = PMPNNDiffBackend(args.pmpnndiff_path, device=args.device)
    checkpoint = torch.load(args.policy, map_location=backend.device, weights_only=False)
    policy = build_policy_from_checkpoint(checkpoint, backend.device)
    policy.eval()
    policy_args = _policy_args_from_checkpoint(checkpoint)
    entry_cache_dir = Path(args.entry_cache_dir) if args.entry_cache_dir else None

    all_state_rows: list[dict] = []
    split_summaries: dict[str, dict] = {}
    for split, rows in rows_by_split.items():
        entries = _featurize_sorted(backend, rows, label=split, cache_dir=entry_cache_dir)
        split_state_rows: list[dict] = []
        for batch_number, batch_indices in enumerate(_chunks(entries, args.batch_size), start=1):
            original_indices = [idx for idx, _entry in batch_indices]
            batch_entries = [entry for _idx, entry in batch_indices]
            obj = backend._batch_cls(batch_entries, backend.device)
            denoiser = BatchedPMPNNDiffDenoiser(backend.model, obj)
            for steps in steps_grid:
                split_state_rows.extend(
                    _diagnose_batch(
                        denoiser,
                        policy,
                        policy_args,
                        rows,
                        original_indices,
                        split=split,
                        steps=steps,
                    )
                )
            if batch_number == 1 or batch_number % 100 == 0:
                print(
                    json.dumps(
                        {
                            "event": "diagnostic_progress",
                            "split": split,
                            "batch": batch_number,
                            "rows": len(split_state_rows),
                        }
                    ),
                    flush=True,
                )
        all_state_rows.extend(split_state_rows)
        split_summaries[split] = _summarize_state_rows(split_state_rows)

    paired_summary = {}
    if args.paired_dir:
        paired_summary = _paired_delta_summary(Path(args.paired_dir), row_lookup)

    total_s = time.perf_counter() - started_at
    gpu_end = _gpu_snapshot()
    summary = {
        "mode": "diffusion_order_policy_offline_postmortem",
        "policy": str(args.policy),
        "splits": list(rows_by_split.keys()),
        "targets": {split: len(rows) for split, rows in rows_by_split.items()},
        "steps": steps_grid,
        "batch_size": args.batch_size,
        "total_s": total_s,
        "offline_ranking": split_summaries,
        "paired_delta_distribution": paired_summary,
    }
    _write_csv(out_dir / "state_metrics.csv", all_state_rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "gpu_utilization.json").write_text(
        json.dumps({"start": gpu_start, "end": gpu_end}, indent=2),
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", summary, gpu_start, gpu_end)
    print(json.dumps(summary, indent=2), flush=True)


@torch.inference_mode()
def _diagnose_batch(
    denoiser: BatchedPMPNNDiffDenoiser,
    policy: torch.nn.Module,
    policy_args: SimpleNamespace,
    rows: list[dict],
    original_indices: list[int],
    *,
    split: str,
    steps: int,
) -> list[dict]:
    obj = denoiser.obj
    valid = obj.mask.bool()
    native = obj.S.long()
    lengths = valid.sum(dim=1)
    current = torch.full_like(native, int(denoiser.model.mask_id))
    current = current.masked_fill(~valid, -1)
    unmasked = ~valid
    state_rows: list[dict] = []

    for step in range(1, steps + 1):
        logits, h_dec = _predict_logits_and_maybe_hidden(
            denoiser,
            current,
            step=step,
            total_steps=steps,
            feature_set=policy_args.feature_set,
        )
        probs = torch.softmax(logits, dim=-1)
        pred = torch.argmax(probs, dim=-1)
        sorted_probs, _ = torch.sort(probs, dim=-1)
        log_pmax = torch.log(sorted_probs[:, :, -1].clamp_min(1e-8))
        native_prob = probs.gather(2, native.clamp(min=0, max=19).unsqueeze(-1)).squeeze(-1)
        native_ce = -torch.log(native_prob.clamp_min(1e-8))
        oracle_score = -native_ce
        learned_raw = _policy_raw_scores(
            policy,
            _policy_features(
                denoiser.h_V,
                probs,
                valid,
                unmasked,
                step,
                steps,
                logits=logits,
                h_dec=h_dec,
                feature_set=policy_args.feature_set,
            ),
            denoiser,
        )
        learned_score = _policy_scores(learned_raw, probs, policy_args)

        masked = valid & ~unmasked
        target_unmasked = torch.floor(lengths.float() * step / steps).long()
        if step == steps:
            target_unmasked = lengths
        add_counts = (target_unmasked - (unmasked & valid).sum(dim=1)).clamp(min=0)

        for local_idx, original_idx in enumerate(original_indices):
            k = int(add_counts[local_idx].item())
            row_masked = torch.nonzero(masked[local_idx], as_tuple=False).squeeze(-1)
            if k <= 0 or row_masked.numel() == 0:
                continue
            k = min(k, int(row_masked.numel()))
            pmax_pick = _topk_indices(log_pmax[local_idx], row_masked, k)
            learned_pick = _topk_indices(learned_score[local_idx], row_masked, k)
            oracle_pick = _topk_indices(oracle_score[local_idx], row_masked, k)
            target = rows[original_idx]
            state_rows.append(
                {
                    "target_id": target["target_id"],
                    "split": split,
                    "target_index": original_idx,
                    "steps": steps,
                    "step": step,
                    "length": int(lengths[local_idx].item()),
                    "masked_count": int(row_masked.numel()),
                    "k": k,
                    "learned_oracle_overlap": _overlap_fraction(learned_pick, oracle_pick),
                    "pmax_oracle_overlap": _overlap_fraction(pmax_pick, oracle_pick),
                    "learned_pmax_overlap": _overlap_fraction(learned_pick, pmax_pick),
                    "learned_selected_ce": _selected_mean(native_ce[local_idx], learned_pick),
                    "pmax_selected_ce": _selected_mean(native_ce[local_idx], pmax_pick),
                    "oracle_selected_ce": _selected_mean(native_ce[local_idx], oracle_pick),
                    "learned_selected_correct": _selected_correct(pred[local_idx], native[local_idx], learned_pick),
                    "pmax_selected_correct": _selected_correct(pred[local_idx], native[local_idx], pmax_pick),
                    "oracle_selected_correct": _selected_correct(pred[local_idx], native[local_idx], oracle_pick),
                    "score_corr_learned_logpmax": _pearson(learned_score[local_idx, row_masked], log_pmax[local_idx, row_masked]),
                    "score_std_learned": _std(learned_score[local_idx, row_masked]),
                    "score_std_logpmax": _std(log_pmax[local_idx, row_masked]),
                }
            )
        _apply_pmax_update(current, unmasked, pred, log_pmax, valid, lengths, step, steps)
    return state_rows


def _apply_pmax_update(
    current: torch.Tensor,
    unmasked: torch.Tensor,
    pred: torch.Tensor,
    log_pmax: torch.Tensor,
    valid: torch.Tensor,
    lengths: torch.Tensor,
    step: int,
    steps: int,
) -> None:
    masked = valid & ~unmasked
    score = log_pmax.masked_fill(~masked, -torch.inf)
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
        picked = row_masked[torch.topk(score[batch_idx, row_masked], k=k).indices]
        current[batch_idx, picked] = pred[batch_idx, picked]
        unmasked[batch_idx, picked] = True


def _summarize_state_rows(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row["steps"]), []).append(row)
    return {steps: _summarize_group(values) for steps, values in sorted(grouped.items(), key=lambda item: int(item[0]))}


def _summarize_group(rows: list[dict]) -> dict:
    k_total = sum(int(row["k"]) for row in rows)
    if k_total <= 0:
        return {}
    return {
        "states": len(rows),
        "selected_positions": k_total,
        "learned_oracle_topk_recall": _weighted_mean(rows, "learned_oracle_overlap", "k"),
        "pmax_oracle_topk_recall": _weighted_mean(rows, "pmax_oracle_overlap", "k"),
        "learned_pmax_topk_overlap": _weighted_mean(rows, "learned_pmax_overlap", "k"),
        "learned_selected_ce": _weighted_mean(rows, "learned_selected_ce", "k"),
        "pmax_selected_ce": _weighted_mean(rows, "pmax_selected_ce", "k"),
        "oracle_selected_ce": _weighted_mean(rows, "oracle_selected_ce", "k"),
        "learned_selected_correct": _weighted_mean(rows, "learned_selected_correct", "k"),
        "pmax_selected_correct": _weighted_mean(rows, "pmax_selected_correct", "k"),
        "oracle_selected_correct": _weighted_mean(rows, "oracle_selected_correct", "k"),
        "score_corr_learned_logpmax": _mean(row["score_corr_learned_logpmax"] for row in rows),
        "score_std_learned": _mean(row["score_std_learned"] for row in rows),
        "score_std_logpmax": _mean(row["score_std_logpmax"] for row in rows),
    }


def _paired_delta_summary(paired_dir: Path, row_lookup: dict[str, dict]) -> dict:
    summary = {}
    for split in ("val", "test"):
        path = paired_dir / f"{split}_paired_deltas.csv"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        by_steps: dict[str, list[dict]] = {}
        for row in rows:
            target = row_lookup.get(row["target_id"], {})
            length = _as_float(target.get("kept_length") or target.get("original_length") or row.get("length") or 0)
            row = {**row, "length": length}
            by_steps.setdefault(str(row["steps"]), []).append(row)
        summary[split] = {steps: _summarize_paired(values) for steps, values in sorted(by_steps.items(), key=lambda item: int(item[0]))}
    return summary


def _summarize_paired(rows: list[dict]) -> dict:
    deltas = [_as_float(row["learned_delta_recovery"]) for row in rows]
    lengths = [_as_float(row["length"]) for row in rows]
    buckets = {
        "lt100": [delta for delta, length in zip(deltas, lengths, strict=True) if length < 100],
        "100_199": [delta for delta, length in zip(deltas, lengths, strict=True) if 100 <= length < 200],
        "200_299": [delta for delta, length in zip(deltas, lengths, strict=True) if 200 <= length < 300],
        "gte300": [delta for delta, length in zip(deltas, lengths, strict=True) if length >= 300],
    }
    return {
        "targets": len(rows),
        "mean": _mean(deltas),
        "quantiles": {str(q): _quantile(deltas, q) for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)},
        "win_fraction": _mean(delta > 0 for delta in deltas),
        "tie_fraction": _mean(delta == 0 for delta in deltas),
        "loss_fraction": _mean(delta < 0 for delta in deltas),
        "length_corr": _pearson_cpu(deltas, lengths),
        "length_buckets": {
            name: {"count": len(values), "mean_delta": _mean(values)} for name, values in buckets.items()
        },
    }


def _write_report(path: Path, summary: dict, gpu_start: list[dict], gpu_end: list[dict]) -> None:
    lines = [
        "# Diffusion Order Policy Offline Postmortem",
        "",
        f"Policy: `{summary['policy']}`.",
        f"Splits: `{summary['splits']}`. Targets: `{summary['targets']}`.",
        f"Steps: `{summary['steps']}`. Batch size: `{summary['batch_size']}`.",
        f"Wall time: `{summary['total_s']:.2f}` seconds.",
        "",
        "## GPU",
        "",
        f"Start: `{gpu_start}`",
        "",
        f"End: `{gpu_end}`",
        "",
        "## Offline Ranking",
        "",
        "| split | steps | states | learned-oracle recall | pmax-oracle recall | learned-pmax overlap | learned CE | pmax CE | oracle CE | learned correct | pmax correct | oracle correct | corr(learned, logpmax) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, split_summary in summary["offline_ranking"].items():
        for steps, row in split_summary.items():
            lines.append(
                f"| {split} | {steps} | {row['states']} | {row['learned_oracle_topk_recall']:.4f} | "
                f"{row['pmax_oracle_topk_recall']:.4f} | {row['learned_pmax_topk_overlap']:.4f} | "
                f"{row['learned_selected_ce']:.4f} | {row['pmax_selected_ce']:.4f} | {row['oracle_selected_ce']:.4f} | "
                f"{row['learned_selected_correct']:.4f} | {row['pmax_selected_correct']:.4f} | {row['oracle_selected_correct']:.4f} | "
                f"{row['score_corr_learned_logpmax']:.4f} |"
            )
    if summary.get("paired_delta_distribution"):
        lines.extend(
            [
                "",
                "## Rollout Delta Distribution",
                "",
                "| split | steps | mean | q05 | q25 | median | q75 | q95 | win | tie | loss | length corr |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for split, split_summary in summary["paired_delta_distribution"].items():
            for steps, row in split_summary.items():
                q = row["quantiles"]
                lines.append(
                    f"| {split} | {steps} | {row['mean']:+.5f} | {q['0.05']:+.5f} | {q['0.25']:+.5f} | "
                    f"{q['0.5']:+.5f} | {q['0.75']:+.5f} | {q['0.95']:+.5f} | "
                    f"{row['win_fraction']:.4f} | {row['tie_fraction']:.4f} | {row['loss_fraction']:.4f} | "
                    f"{row['length_corr']:.4f} |"
                )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "If learned-oracle recall and selected CE are not better than pmax, the policy did not learn a useful offline ranking on the same pmax states. If they are better offline but rollout is flat, the failure is likely rollout distribution shift or a local-label-to-final-recovery mismatch.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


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


def _topk_indices(score: torch.Tensor, indices: torch.Tensor, k: int) -> torch.Tensor:
    return indices[torch.topk(score[indices], k=k).indices]


def _overlap_fraction(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() == 0:
        return float("nan")
    left_set = set(int(x) for x in left.detach().cpu().tolist())
    right_set = set(int(x) for x in right.detach().cpu().tolist())
    return len(left_set & right_set) / max(1, len(left_set))


def _selected_mean(values: torch.Tensor, indices: torch.Tensor) -> float:
    return float(values[indices].float().mean().detach().cpu()) if indices.numel() else float("nan")


def _selected_correct(pred: torch.Tensor, native: torch.Tensor, indices: torch.Tensor) -> float:
    return float((pred[indices] == native[indices]).float().mean().detach().cpu()) if indices.numel() else float("nan")


def _pearson(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() < 2:
        return float("nan")
    x = left.float()
    y = right.float()
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x * x).sum() * (y * y).sum()).clamp_min(1e-12)
    return float(((x * y).sum() / denom).detach().cpu())


def _std(values: torch.Tensor) -> float:
    if values.numel() < 2:
        return 0.0
    return float(values.float().std(unbiased=False).detach().cpu())


def _weighted_mean(rows: list[dict], key: str, weight_key: str) -> float:
    numer = 0.0
    denom = 0.0
    for row in rows:
        value = float(row[key])
        weight = float(row[weight_key])
        if math.isfinite(value) and math.isfinite(weight):
            numer += value * weight
            denom += weight
    return numer / denom if denom else float("nan")


def _mean(values) -> float:
    arr = [float(value) for value in values if math.isfinite(float(value))]
    return sum(arr) / len(arr) if arr else float("nan")


def _quantile(values: list[float], q: float) -> float:
    arr = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not arr:
        return float("nan")
    pos = (len(arr) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return arr[lo]
    return arr[lo] * (hi - pos) + arr[hi] * (pos - lo)


def _pearson_cpu(left_values: list[float], right_values: list[float]) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(left_values, right_values, strict=True) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 2:
        return float("nan")
    xs, ys = zip(*pairs, strict=True)
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    x0 = [x - mx for x in xs]
    y0 = [y - my for y in ys]
    denom = math.sqrt(sum(x * x for x in x0) * sum(y * y for y in y0))
    return sum(x * y for x, y in zip(x0, y0, strict=True)) / denom if denom else float("nan")


def _as_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _featurize_sorted(
    backend: PMPNNDiffBackend,
    rows: list[dict],
    *,
    label: str,
    cache_dir: Path | None = None,
) -> list[tuple[int, dict]]:
    cache_path = _entry_cache_path(cache_dir, label, rows)
    if cache_path is not None and cache_path.exists():
        print(json.dumps({"event": "featurize_cache_hit", "label": label, "path": str(cache_path)}), flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    indexed = []
    start = time.perf_counter()
    for idx, row in enumerate(rows, start=1):
        indexed.append((idx - 1, backend.featurize_target(row)))
        if idx == 1 or idx % 500 == 0 or idx == len(rows):
            print(
                json.dumps(
                    {
                        "event": "featurize_progress",
                        "label": label,
                        "targets": idx,
                        "total": len(rows),
                        "seconds": time.perf_counter() - start,
                    }
                ),
                flush=True,
            )
    indexed.sort(key=lambda item: len(item[1]["seq"]))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(indexed, cache_path)
        print(json.dumps({"event": "featurize_cache_write", "label": label, "path": str(cache_path)}), flush=True)
    return indexed


def _entry_cache_path(cache_dir: Path | None, label: str, rows: list[dict]) -> Path | None:
    if cache_dir is None or not rows:
        return None
    digest = hashlib.sha1(
        "\n".join(f"{row.get('target_id','')}|{row.get('pdb_path','')}|{row.get('chain_id','')}" for row in rows).encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    safe_label = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in label)
    return cache_dir / f"{safe_label}_n{len(rows)}_{digest}.pt"


def _limit(rows: list[dict], max_rows: int) -> list[dict]:
    return rows[:max_rows] if max_rows and max_rows > 0 else rows


def _chunks(values: list, size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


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
