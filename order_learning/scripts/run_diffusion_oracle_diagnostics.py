"""Run Stage A oracle diagnostics for pmpnndiff masked diffusion.

The diagnostics are intentionally offline/no-policy-training except for a small
logistic classifier used to test whether scalar confidence features predict
pmax failures better than pmax itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from order_learning.diffusion import AA_ALPHABET, PMPNNDiffBackend

MASK_TOKEN = -1


@dataclass(frozen=True)
class StateConfig:
    steps: int
    remask_fraction: float


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-targets", type=int, default=50)
    parser.add_argument("--steps", default="5,10,20")
    parser.add_argument("--device", default=None)
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    parser.add_argument("--remask-fraction", type=float, default=0.05)
    parser.add_argument("--classifier-epochs", type=int, default=250)
    parser.add_argument("--classifier-lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _select_rows(_read_targets(Path(args.targets)), args.split, args.max_targets)
    steps_grid = [int(item) for item in args.steps.split(",") if item.strip()]

    gpu_start = _gpu_snapshot()
    start = time.perf_counter()
    backend = PMPNNDiffBackend(args.pmpnndiff_path, device=args.device)

    add_rows: list[dict] = []
    remask_rows: list[dict] = []
    feature_rows: list[dict] = []

    for target_idx, target in enumerate(rows):
        entry = backend.featurize_target(target)
        denoiser = backend.make_denoiser(entry)
        native_seq = entry["seq"]
        native_tokens = _seq_to_tokens(native_seq)
        for steps in steps_grid:
            state_config = StateConfig(steps=steps, remask_fraction=args.remask_fraction)
            target_add, target_remask, target_features = _diagnose_target(
                denoiser=denoiser,
                target_id=target["target_id"],
                split=target.get("split", ""),
                target_index=target_idx,
                native_tokens=native_tokens,
                config=state_config,
            )
            add_rows.extend(target_add)
            remask_rows.extend(target_remask)
            feature_rows.extend(target_features)

    classifier = _classifier_diagnostic(
        feature_rows,
        seed=args.seed,
        epochs=args.classifier_epochs,
        lr=args.classifier_lr,
    )
    total_s = time.perf_counter() - start
    gpu_end = _gpu_snapshot()

    _write_csv(out_dir / "oracle_add_order_gap.csv", add_rows)
    _write_csv(out_dir / "oracle_remask_upper_bound.csv", remask_rows)
    _write_csv(out_dir / "pmax_failure_features.csv", feature_rows)
    (out_dir / "classifier_auc.json").write_text(json.dumps(classifier, indent=2), encoding="utf-8")

    summary = {
        "mode": "pmpnndiff_oracle_diagnostics",
        "targets": len(rows),
        "split": args.split,
        "steps": steps_grid,
        "remask_fraction": args.remask_fraction,
        "total_s": total_s,
        "add_order_gap": _summarize_add(add_rows),
        "oracle_remask": _summarize_remask(remask_rows),
        "classifier": classifier,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "gpu_utilization.json").write_text(
        json.dumps({"start": gpu_start, "end": gpu_end}, indent=2),
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", summary, gpu_start, gpu_end)
    print(json.dumps(summary, indent=2))


def _diagnose_target(
    *,
    denoiser,
    target_id: str,
    split: str,
    target_index: int,
    native_tokens: np.ndarray,
    config: StateConfig,
) -> tuple[list[dict], list[dict], list[dict]]:
    length = len(native_tokens)
    current = np.full(length, MASK_TOKEN, dtype=np.int64)
    unmasked = np.zeros(length, dtype=bool)
    generation_logp = np.full(length, -np.inf, dtype=np.float32)
    add_rows: list[dict] = []
    remask_rows: list[dict] = []
    feature_rows: list[dict] = []

    for step in range(1, config.steps + 1):
        probs = _normalize_probs(denoiser.predict_proba(current, step=step, total_steps=config.steps))
        pred = np.argmax(probs, axis=1).astype(np.int64)
        masked = ~unmasked
        masked_indices = np.flatnonzero(masked)
        if len(masked_indices) == 0:
            break

        target_unmasked = int(np.floor(length * step / config.steps))
        if step == config.steps:
            target_unmasked = length
        add_count = max(0, min(len(masked_indices), target_unmasked - int(unmasked.sum())))

        scores = _scores(probs)
        native_prob = probs[np.arange(length), native_tokens]
        native_nll = -np.log(native_prob + 1e-8)

        for idx in masked_indices:
            feature_rows.append(
                {
                    "target_id": target_id,
                    "split": split,
                    "target_index": target_index,
                    "steps": config.steps,
                    "step": step,
                    "position": int(idx),
                    "label_argmax_native": int(pred[idx] == native_tokens[idx]),
                    "log_pmax": float(scores["log_pmax"][idx]),
                    "margin": float(scores["margin"][idx]),
                    "entropy": float(scores["entropy"][idx]),
                    "step_frac": float(step / config.steps),
                    "masked_frac": float(len(masked_indices) / length),
                    "native_nll": float(native_nll[idx]),
                }
            )

        if add_count > 0:
            pmax_pick = _topk(masked_indices, scores["log_pmax"], add_count, descending=True)
            oracle_pick = _topk(masked_indices, native_nll, add_count, descending=False)
            add_rows.append(
                {
                    "target_id": target_id,
                    "split": split,
                    "steps": config.steps,
                    "step": step,
                    "k": add_count,
                    "pmax_correct": _mean(pred[pmax_pick] == native_tokens[pmax_pick]),
                    "oracle_correct": _mean(pred[oracle_pick] == native_tokens[oracle_pick]),
                    "delta_correct": _mean(pred[oracle_pick] == native_tokens[oracle_pick])
                    - _mean(pred[pmax_pick] == native_tokens[pmax_pick]),
                    "pmax_native_nll": _mean(native_nll[pmax_pick]),
                    "oracle_native_nll": _mean(native_nll[oracle_pick]),
                    "delta_native_nll": _mean(native_nll[pmax_pick]) - _mean(native_nll[oracle_pick]),
                    "overlap_fraction": len(set(pmax_pick.tolist()) & set(oracle_pick.tolist())) / add_count,
                }
            )
            current[pmax_pick] = pred[pmax_pick]
            unmasked[pmax_pick] = True
            generation_logp[pmax_pick] = scores["log_pmax"][pmax_pick]

        remask_row = _oracle_remask_probe(
            denoiser=denoiser,
            target_id=target_id,
            split=split,
            native_tokens=native_tokens,
            current=current,
            unmasked=unmasked,
            generation_logp=generation_logp,
            step=step,
            total_steps=config.steps,
            remask_fraction=config.remask_fraction,
        )
        if remask_row is not None:
            remask_rows.append(remask_row)

    return add_rows, remask_rows, feature_rows


def _oracle_remask_probe(
    *,
    denoiser,
    target_id: str,
    split: str,
    native_tokens: np.ndarray,
    current: np.ndarray,
    unmasked: np.ndarray,
    generation_logp: np.ndarray,
    step: int,
    total_steps: int,
    remask_fraction: float,
) -> dict | None:
    unmasked_indices = np.flatnonzero(unmasked)
    if len(unmasked_indices) == 0:
        return None
    wrong = unmasked & (current != native_tokens)
    wrong_indices = np.flatnonzero(wrong)
    if len(wrong_indices) == 0:
        return {
            "target_id": target_id,
            "split": split,
            "steps": total_steps,
            "step": step,
            "unmasked_count": int(len(unmasked_indices)),
            "wrong_count": 0,
            "budget": 0,
            "selected_count": 0,
            "replacement_success": float("nan"),
            "before_recovery": _mean(current[unmasked_indices] == native_tokens[unmasked_indices]),
            "after_recovery": _mean(current[unmasked_indices] == native_tokens[unmasked_indices]),
            "delta_recovery": 0.0,
        }
    budget = max(1, int(math.floor(remask_fraction * len(unmasked_indices))))
    budget = min(budget, len(wrong_indices))

    probe_current = current.copy()
    probe_current[wrong_indices] = MASK_TOKEN
    probe_probs = _normalize_probs(denoiser.predict_proba(probe_current, step=step, total_steps=total_steps))
    probe_pred = np.argmax(probe_probs, axis=1).astype(np.int64)
    probe_native_prob = probe_probs[np.arange(len(native_tokens)), native_tokens]

    will_fix = probe_pred[wrong_indices] == native_tokens[wrong_indices]
    fix_score = np.full(len(native_tokens), -np.inf, dtype=np.float32)
    fix_score[wrong_indices] = will_fix.astype(np.float32) * 1000.0 + np.log(
        probe_native_prob[wrong_indices] + 1e-8
    )
    selected = _topk(wrong_indices, fix_score, budget, descending=True)
    after = current.copy()
    after[selected] = probe_pred[selected]

    before_recovery = _mean(current[unmasked_indices] == native_tokens[unmasked_indices])
    after_recovery = _mean(after[unmasked_indices] == native_tokens[unmasked_indices])
    return {
        "target_id": target_id,
        "split": split,
        "steps": total_steps,
        "step": step,
        "unmasked_count": int(len(unmasked_indices)),
        "wrong_count": int(len(wrong_indices)),
        "budget": int(budget),
        "selected_count": int(len(selected)),
        "replacement_success": _mean(probe_pred[selected] == native_tokens[selected]),
        "before_recovery": before_recovery,
        "after_recovery": after_recovery,
        "delta_recovery": after_recovery - before_recovery,
        "selected_stored_logp": _mean(generation_logp[selected]),
    }


def _classifier_diagnostic(rows: list[dict], *, seed: int, epochs: int, lr: float) -> dict:
    if not rows:
        return {"error": "no feature rows"}
    target_indices = np.asarray([int(row["target_index"]) for row in rows], dtype=np.int64)
    unique_targets = np.unique(target_indices)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_targets)
    split_at = max(1, int(round(0.6 * len(unique_targets))))
    train_targets = set(unique_targets[:split_at].tolist())
    train_mask = np.asarray([idx in train_targets for idx in target_indices], dtype=bool)
    if train_mask.all() or (~train_mask).sum() == 0:
        train_mask = np.zeros(len(rows), dtype=bool)
        train_mask[: max(1, len(rows) // 2)] = True

    feature_names = ["log_pmax", "margin", "entropy", "step_frac", "masked_frac"]
    x = np.asarray([[float(row[name]) for name in feature_names] for row in rows], dtype=np.float64)
    y = np.asarray([int(row["label_argmax_native"]) for row in rows], dtype=np.float64)
    x_train = x[train_mask]
    y_train = y[train_mask]
    x_eval = x[~train_mask]
    y_eval = y[~train_mask]

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-8] = 1.0
    x_train_z = (x_train - mean) / std
    x_eval_z = (x_eval - mean) / std
    x_train_aug = np.concatenate([np.ones((x_train_z.shape[0], 1)), x_train_z], axis=1)
    x_eval_aug = np.concatenate([np.ones((x_eval_z.shape[0], 1)), x_eval_z], axis=1)

    weights = np.zeros(x_train_aug.shape[1], dtype=np.float64)
    for _ in range(max(1, epochs)):
        pred = _sigmoid(x_train_aug @ weights)
        grad = (x_train_aug.T @ (pred - y_train)) / max(1, len(y_train))
        grad[1:] += 1e-3 * weights[1:]
        weights -= lr * grad

    eval_scores = _sigmoid(x_eval_aug @ weights)
    pmax_scores = x_eval[:, feature_names.index("log_pmax")]
    margin_scores = x_eval[:, feature_names.index("margin")]
    entropy_low_scores = -x_eval[:, feature_names.index("entropy")]
    return {
        "features": feature_names,
        "train_targets": int(len(train_targets)),
        "eval_targets": int(len(set(unique_targets.tolist()) - train_targets)),
        "train_rows": int(train_mask.sum()),
        "eval_rows": int((~train_mask).sum()),
        "positive_rate_eval": float(y_eval.mean()) if len(y_eval) else float("nan"),
        "auc_log_pmax": _auc(y_eval, pmax_scores),
        "auc_margin": _auc(y_eval, margin_scores),
        "auc_entropy_low": _auc(y_eval, entropy_low_scores),
        "auc_scalar_classifier": _auc(y_eval, eval_scores),
        "delta_classifier_vs_log_pmax": _auc(y_eval, eval_scores) - _auc(y_eval, pmax_scores),
        "weights": {name: float(value) for name, value in zip(["bias", *feature_names], weights, strict=True)},
    }


def _summarize_add(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row["steps"]), []).append(row)
    return {
        steps: {
            "states": len(values),
            "mean_pmax_correct": _mean([float(v["pmax_correct"]) for v in values]),
            "mean_oracle_correct": _mean([float(v["oracle_correct"]) for v in values]),
            "mean_delta_correct": _mean([float(v["delta_correct"]) for v in values]),
            "mean_delta_native_nll": _mean([float(v["delta_native_nll"]) for v in values]),
            "mean_overlap_fraction": _mean([float(v["overlap_fraction"]) for v in values]),
        }
        for steps, values in sorted(grouped.items(), key=lambda item: int(item[0]))
    }


def _summarize_remask(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        if int(row["selected_count"]) <= 0:
            continue
        grouped.setdefault(str(row["steps"]), []).append(row)
    return {
        steps: {
            "states_with_wrong_selected": len(values),
            "mean_wrong_count": _mean([float(v["wrong_count"]) for v in values]),
            "mean_budget": _mean([float(v["budget"]) for v in values]),
            "mean_replacement_success": _mean([float(v["replacement_success"]) for v in values]),
            "mean_delta_recovery": _mean([float(v["delta_recovery"]) for v in values]),
            "mean_before_recovery": _mean([float(v["before_recovery"]) for v in values]),
            "mean_after_recovery": _mean([float(v["after_recovery"]) for v in values]),
        }
        for steps, values in sorted(grouped.items(), key=lambda item: int(item[0]))
    }


def _write_report(path: Path, summary: dict, gpu_start: list[dict], gpu_end: list[dict]) -> None:
    lines = [
        "# Diffusion Oracle Diagnostics",
        "",
        f"Mode: `{summary['mode']}`.",
        f"Split: `{summary['split']}`. Targets: `{summary['targets']}`.",
        f"Steps: `{summary['steps']}`. Remask fraction: `{summary['remask_fraction']}`.",
        f"Wall time: `{summary['total_s']:.2f}` seconds.",
        "",
        "## GPU",
        "",
        f"Start: `{gpu_start}`",
        "",
        f"End: `{gpu_end}`",
        "",
        "## Oracle Add-Order Gap",
        "",
        "| steps | states | pmax correct | oracle correct | delta correct | delta native NLL | overlap |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for steps, row in summary["add_order_gap"].items():
        lines.append(
            f"| {steps} | {row['states']} | {row['mean_pmax_correct']:.4f} | "
            f"{row['mean_oracle_correct']:.4f} | {row['mean_delta_correct']:+.4f} | "
            f"{row['mean_delta_native_nll']:+.4f} | {row['mean_overlap_fraction']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Pmax-Failure Classifier",
            "",
            "| score | eval AUC |",
            "|---|---:|",
        ]
    )
    classifier = summary["classifier"]
    for key, label in [
        ("auc_log_pmax", "log pmax"),
        ("auc_margin", "margin"),
        ("auc_entropy_low", "entropy low"),
        ("auc_scalar_classifier", "scalar classifier"),
    ]:
        lines.append(f"| {label} | {classifier.get(key, float('nan')):.4f} |")
    lines.append("")
    lines.append(f"Classifier delta vs log pmax: `{classifier.get('delta_classifier_vs_log_pmax', float('nan')):+.4f}`.")
    lines.extend(
        [
            "",
            "## Oracle Remask Upper Bound",
            "",
            "| steps | states | wrong count | budget | replacement success | delta recovery | before | after |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for steps, row in summary["oracle_remask"].items():
        lines.append(
            f"| {steps} | {row['states_with_wrong_selected']} | {row['mean_wrong_count']:.2f} | "
            f"{row['mean_budget']:.2f} | {row['mean_replacement_success']:.4f} | "
            f"{row['mean_delta_recovery']:+.4f} | {row['mean_before_recovery']:.4f} | "
            f"{row['mean_after_recovery']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The add-order oracle measures whether native-aware top-k positions are materially better than pmax top-k positions on the same masked states. The classifier diagnostic tests whether scalar features can predict pmax argmax correctness better than log pmax alone. The oracle remask diagnostic is an optimistic upper bound: it remasks only known-wrong positions and then selects replacements that the probe pass would fix first.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _scores(probs: np.ndarray) -> dict[str, np.ndarray]:
    sorted_probs = np.sort(probs, axis=1)
    pmax = sorted_probs[:, -1]
    margin = np.log(sorted_probs[:, -1] + 1e-8) - np.log(sorted_probs[:, -2] + 1e-8)
    entropy = -np.sum(probs * np.log(probs + 1e-8), axis=1)
    return {
        "log_pmax": np.log(pmax + 1e-8).astype(np.float32),
        "margin": margin.astype(np.float32),
        "entropy": entropy.astype(np.float32),
    }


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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        avg_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = avg_rank
        start = end
    rank_sum_pos = ranks[pos].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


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
