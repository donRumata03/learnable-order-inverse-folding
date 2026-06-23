"""Sweep constrained inference rules for a trained diffusion order policy."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from order_learning.diffusion import PMPNNDiffBackend
from order_learning.scripts.diagnose_diffusion_order_policy import (
    _featurize_sorted,
    _gpu_snapshot,
    _limit,
    _mean,
    _overlap_fraction,
    _pearson,
    _policy_args_from_checkpoint,
    _selected_correct,
    _selected_mean,
    _std,
    _topk_indices,
    _weighted_mean,
)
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
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-targets-per-split", type=int, default=0)
    parser.add_argument("--blend-alphas", default="0.1,0.2,0.3,0.5,0.7")
    parser.add_argument("--pool-rhos", default="1.25,1.5,2.0,3.0")
    parser.add_argument("--rank-clamp-fracs", default="0.25,0.5,1.0")
    parser.add_argument("--device", default=None)
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    parser.add_argument("--entry-cache-dir", default="")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.perf_counter()
    gpu_start = _gpu_snapshot()

    all_rows = _read_targets(Path(args.targets))
    split_names = [item.strip() for item in args.splits.split(",") if item.strip()]
    rows_by_split = {
        split: _limit([row for row in all_rows if row.get("split", "") == split], args.max_targets_per_split)
        for split in split_names
    }

    backend = PMPNNDiffBackend(args.pmpnndiff_path, device=args.device)
    checkpoint = torch.load(args.policy, map_location=backend.device, weights_only=False)
    policy = build_policy_from_checkpoint(checkpoint, backend.device)
    policy.eval()
    policy_args = _policy_args_from_checkpoint(checkpoint)
    entry_cache_dir = Path(args.entry_cache_dir) if args.entry_cache_dir else None

    variants = _make_variants(args)
    all_variant_rows: list[dict] = []
    split_summaries: dict[str, dict] = {}
    for split, rows in rows_by_split.items():
        entries = _featurize_sorted(backend, rows, label=split, cache_dir=entry_cache_dir)
        split_rows: list[dict] = []
        for batch_number, batch_indices in enumerate(_chunks(entries, args.batch_size), start=1):
            original_indices = [idx for idx, _entry in batch_indices]
            batch_entries = [entry for _idx, entry in batch_indices]
            obj = backend._batch_cls(batch_entries, backend.device)
            denoiser = BatchedPMPNNDiffDenoiser(backend.model, obj)
            split_rows.extend(
                _sweep_batch(
                    denoiser,
                    policy,
                    policy_args,
                    rows,
                    original_indices,
                    split=split,
                    steps=args.steps,
                    variants=variants,
                )
            )
            if batch_number == 1 or batch_number % 100 == 0:
                print(
                    json.dumps(
                        {
                            "event": "sweep_progress",
                            "split": split,
                            "batch": batch_number,
                            "rows": len(split_rows),
                        }
                    ),
                    flush=True,
                )
        all_variant_rows.extend(split_rows)
        split_summaries[split] = _summarize_variant_rows(split_rows)

    summary = {
        "mode": "diffusion_order_policy_inference_sweep",
        "policy": str(args.policy),
        "splits": split_names,
        "targets": {split: len(rows) for split, rows in rows_by_split.items()},
        "steps": args.steps,
        "batch_size": args.batch_size,
        "variants": variants,
        "total_s": time.perf_counter() - started_at,
        "sweep": split_summaries,
    }
    gpu_end = _gpu_snapshot()
    _write_csv(out_dir / "variant_state_metrics.csv", all_variant_rows)
    _write_variant_table(out_dir / "variant_summary.csv", summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "gpu_utilization.json").write_text(
        json.dumps({"start": gpu_start, "end": gpu_end}, indent=2),
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", summary, gpu_start, gpu_end)
    print(json.dumps(summary, indent=2), flush=True)


def _make_variants(args: argparse.Namespace) -> list[dict]:
    variants = [{"name": "pmax", "kind": "pmax"}, {"name": "learned", "kind": "learned"}]
    for alpha in _parse_float_list(args.blend_alphas):
        variants.append({"name": f"blend_a{alpha:g}", "kind": "blend", "alpha": alpha})
    for rho in _parse_float_list(args.pool_rhos):
        variants.append({"name": f"pool_rho{rho:g}", "kind": "candidate_pool", "rho": rho})
    for frac in _parse_float_list(args.rank_clamp_fracs):
        variants.append({"name": f"rank_clamp_d{frac:g}K", "kind": "rank_clamp", "frac": frac})
    return variants


def _parse_float_list(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip()]


@torch.inference_mode()
def _sweep_batch(
    denoiser: BatchedPMPNNDiffDenoiser,
    policy: torch.nn.Module,
    policy_args: argparse.Namespace,
    rows: list[dict],
    original_indices: list[int],
    *,
    split: str,
    steps: int,
    variants: list[dict],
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
        log_pmax = torch.log(torch.amax(probs, dim=-1).clamp_min(1e-8))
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
            oracle_pick = _topk_indices(oracle_score[local_idx], row_masked, k)
            target = rows[original_idx]
            for variant in variants:
                pick = _variant_pick(
                    variant,
                    log_pmax[local_idx],
                    learned_score[local_idx],
                    row_masked,
                    k,
                )
                state_rows.append(
                    {
                        "variant": variant["name"],
                        "kind": variant["kind"],
                        "split": split,
                        "target_id": target["target_id"],
                        "target_index": original_idx,
                        "steps": steps,
                        "step": step,
                        "length": int(lengths[local_idx].item()),
                        "masked_count": int(row_masked.numel()),
                        "k": k,
                        "oracle_overlap": _overlap_fraction(pick, oracle_pick),
                        "pmax_oracle_overlap": _overlap_fraction(pmax_pick, oracle_pick),
                        "pmax_overlap": _overlap_fraction(pick, pmax_pick),
                        "selected_ce": _selected_mean(native_ce[local_idx], pick),
                        "pmax_selected_ce": _selected_mean(native_ce[local_idx], pmax_pick),
                        "oracle_selected_ce": _selected_mean(native_ce[local_idx], oracle_pick),
                        "selected_correct": _selected_correct(pred[local_idx], native[local_idx], pick),
                        "pmax_selected_correct": _selected_correct(pred[local_idx], native[local_idx], pmax_pick),
                        "oracle_selected_correct": _selected_correct(pred[local_idx], native[local_idx], oracle_pick),
                        "score_corr_logpmax": _variant_corr(variant, log_pmax[local_idx], learned_score[local_idx], row_masked),
                        "score_std": _variant_std(variant, log_pmax[local_idx], learned_score[local_idx], row_masked),
                        "logpmax_std": _std(log_pmax[local_idx, row_masked]),
                    }
                )
        _apply_pmax_update(current, unmasked, pred, log_pmax, valid, lengths, step, steps)
    return state_rows


def _variant_pick(
    variant: dict,
    log_pmax: torch.Tensor,
    learned_score: torch.Tensor,
    row_masked: torch.Tensor,
    k: int,
) -> torch.Tensor:
    kind = variant["kind"]
    if kind == "pmax":
        return _topk_indices(log_pmax, row_masked, k)
    if kind == "learned":
        return _topk_indices(learned_score, row_masked, k)
    if kind == "blend":
        alpha = float(variant["alpha"])
        score = (1.0 - alpha) * log_pmax + alpha * learned_score
        return _topk_indices(score, row_masked, k)
    if kind == "candidate_pool":
        m = min(int(row_masked.numel()), max(k, int(math.ceil(float(variant["rho"]) * k))))
        candidates = _topk_indices(log_pmax, row_masked, m)
        return _topk_indices(learned_score, candidates, k)
    if kind == "rank_clamp":
        d = int(math.ceil(float(variant["frac"]) * k))
        m = min(int(row_masked.numel()), max(k, k + d))
        candidates = _topk_indices(log_pmax, row_masked, m)
        return _topk_indices(learned_score, candidates, k)
    raise ValueError(f"unknown variant kind {kind!r}")


def _variant_score(variant: dict, log_pmax: torch.Tensor, learned_score: torch.Tensor) -> torch.Tensor:
    if variant["kind"] == "blend":
        alpha = float(variant["alpha"])
        return (1.0 - alpha) * log_pmax + alpha * learned_score
    if variant["kind"] == "pmax":
        return log_pmax
    return learned_score


def _variant_corr(variant: dict, log_pmax: torch.Tensor, learned_score: torch.Tensor, row_masked: torch.Tensor) -> float:
    score = _variant_score(variant, log_pmax, learned_score)
    return _pearson(score[row_masked], log_pmax[row_masked])


def _variant_std(variant: dict, log_pmax: torch.Tensor, learned_score: torch.Tensor, row_masked: torch.Tensor) -> float:
    score = _variant_score(variant, log_pmax, learned_score)
    return _std(score[row_masked])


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


def _summarize_variant_rows(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)
    return {name: _summarize_group(values) for name, values in sorted(grouped.items())}


def _summarize_group(rows: list[dict]) -> dict:
    k_total = sum(int(row["k"]) for row in rows)
    if k_total <= 0:
        return {}
    selected_correct = _weighted_mean(rows, "selected_correct", "k")
    pmax_selected_correct = _weighted_mean(rows, "pmax_selected_correct", "k")
    oracle_recall = _weighted_mean(rows, "oracle_overlap", "k")
    pmax_oracle_recall = _weighted_mean(rows, "pmax_oracle_overlap", "k")
    selected_ce = _weighted_mean(rows, "selected_ce", "k")
    pmax_selected_ce = _weighted_mean(rows, "pmax_selected_ce", "k")
    return {
        "states": len(rows),
        "selected_positions": k_total,
        "oracle_topk_recall": oracle_recall,
        "pmax_oracle_topk_recall": pmax_oracle_recall,
        "delta_oracle_topk_recall": oracle_recall - pmax_oracle_recall,
        "pmax_overlap": _weighted_mean(rows, "pmax_overlap", "k"),
        "selected_ce": selected_ce,
        "pmax_selected_ce": pmax_selected_ce,
        "delta_selected_ce": selected_ce - pmax_selected_ce,
        "oracle_selected_ce": _weighted_mean(rows, "oracle_selected_ce", "k"),
        "selected_correct": selected_correct,
        "pmax_selected_correct": pmax_selected_correct,
        "delta_selected_correct": selected_correct - pmax_selected_correct,
        "oracle_selected_correct": _weighted_mean(rows, "oracle_selected_correct", "k"),
        "score_corr_logpmax": _mean(row["score_corr_logpmax"] for row in rows),
        "score_std": _mean(row["score_std"] for row in rows),
        "logpmax_std": _mean(row["logpmax_std"] for row in rows),
        "safe_gate": bool((selected_correct - pmax_selected_correct) > 0 and (oracle_recall - pmax_oracle_recall) >= -0.005),
    }


def _write_variant_table(path: Path, summary: dict) -> None:
    rows = []
    for split, variants in summary["sweep"].items():
        for variant, row in variants.items():
            rows.append({"split": split, "variant": variant, **row})
    _write_csv(path, rows)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, summary: dict, gpu_start: list[dict], gpu_end: list[dict]) -> None:
    lines = [
        "# Diffusion Order Policy Inference Sweep",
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
        "## Sweep",
        "",
        "| split | variant | delta selected correct | delta oracle recall | delta selected CE | pmax overlap | corr(score, logpmax) | safe gate |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for split, variants in summary["sweep"].items():
        for variant, row in sorted(variants.items()):
            lines.append(
                f"| {split} | {variant} | {row['delta_selected_correct']:+.4f} | "
                f"{row['delta_oracle_topk_recall']:+.4f} | {row['delta_selected_ce']:+.4f} | "
                f"{row['pmax_overlap']:.4f} | {row['score_corr_logpmax']:.4f} | {row['safe_gate']} |"
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def _chunks(items: list[tuple[int, dict]], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


if __name__ == "__main__":
    main()
