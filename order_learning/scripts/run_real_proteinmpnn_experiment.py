"""Run a real ProteinMPNN order-learning experiment on bundled/example PDBs."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from order_learning.evaluation.cheap_metrics import order_diagnostics, recovery_by_regions
from order_learning.features.extract_static_features import build_target_features, compute_contact_features, probs_to_uncertainty
from order_learning.orders.cmaes_search import run_cmaes_search, save_cma_results
from order_learning.orders.heuristics import make_order
from order_learning.orders.loarm_policy import CachedOrderFeatures, OrderPolicy, TrainConfig, sample_order, train_reinforce
from order_learning.orders.weighted_greedy import weighted_greedy_order
from order_learning.proteinmpnn_adapter.real_backend import RealProteinMPNNBackend


DEFAULT_TARGETS = [
    ("5L33_A", "external/ProteinMPNN/inputs/PDB_monomers/pdbs/5L33.pdb", "A", "train"),
    ("6MRR_A", "external/ProteinMPNN/inputs/PDB_monomers/pdbs/6MRR.pdb", "A", "train"),
    ("3HTN_A", "external/ProteinMPNN/inputs/PDB_complexes/pdbs/3HTN.pdb", "A", "train"),
    ("4YOW_A", "external/ProteinMPNN/inputs/PDB_complexes/pdbs/4YOW.pdb", "A", "train"),
    ("4GYT_A", "external/ProteinMPNN/inputs/PDB_homooligomers/pdbs/4GYT.pdb", "A", "val"),
    ("6EHB_A", "external/ProteinMPNN/inputs/PDB_homooligomers/pdbs/6EHB.pdb", "A", "val"),
]

DEFAULT_ORDERS = [
    "proteinmpnn_random",
    "seq_N_to_C",
    "easy_first",
    "hard_first",
    "pmax_first",
    "margin_first",
    "degree_first",
    "core_first",
    "surface_first",
    "frontier_degree",
    "frontier_core",
    "manual_mixed",
]


def main() -> None:
    run_start = time.perf_counter()
    timings: dict[str, float] = {}
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/real_proteinmpnn")
    parser.add_argument("--repo-path", default="external/ProteinMPNN")
    parser.add_argument("--weights-path", default="external/ProteinMPNN/vanilla_model_weights/v_48_020.pt")
    parser.add_argument("--targets", default=None, help="Optional CSV with target_id,pdb_path,chain_id,split.")
    parser.add_argument("--orders", default=",".join(DEFAULT_ORDERS))
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--sample-top-k-orders", type=int, default=0, help="After scoring all orders, sample only top K by validation NLL; 0 samples all orders.")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--cma-generations", type=int, default=20)
    parser.add_argument("--loarm-epochs", type=int, default=80)
    parser.add_argument("--loarm-samples-per-target", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--loarm-device", default="cpu", choices=["cpu", "cuda"], help="Device for the small order-policy rollout.")
    parser.add_argument("--skip-sampling", action="store_true")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--ca-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    cache_dir = out_dir / "features"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    phase = time.perf_counter()
    backend = RealProteinMPNNBackend(
        repo_path=args.repo_path,
        weights_path=args.weights_path,
        device=args.device,
        ca_only=args.ca_only,
    )
    timings["load_backend_s"] = time.perf_counter() - phase
    target_rows = _load_or_default_targets(args.targets)
    phase = time.perf_counter()
    targets = _prepare_targets(target_rows, backend, cache_dir, out_dir / "real_targets.csv")
    timings["prepare_targets_s"] = time.perf_counter() - phase
    order_names = [name.strip() for name in args.orders.split(",") if name.strip()]

    print(f"Prepared {len(targets)} real ProteinMPNN targets on {backend.device}")
    phase = time.perf_counter()
    heuristic_scores, sample_rows, order_rows = _run_heuristics(
        targets,
        backend,
        order_names,
        num_samples=args.num_samples,
        temperature=args.temperature,
        seed=args.seed,
        skip_sampling=args.skip_sampling,
        sample_top_k_orders=args.sample_top_k_orders,
    )
    timings["heuristics_and_sampling_s"] = time.perf_counter() - phase
    _write_csv(out_dir / "heuristic_order_scores.csv", heuristic_scores)
    _write_csv(out_dir / "samples.csv", sample_rows)
    _write_csv(out_dir / "orders.csv", order_rows)
    _write_fasta(out_dir / "samples.fasta", sample_rows)
    print(f"Heuristic scoring complete: {len(heuristic_scores)} target/order pairs")

    val_targets = [t for t in targets if t["split"] == "val"]
    train_targets = [t for t in targets if t["split"] == "train"]
    phase = time.perf_counter()
    cma_result = run_cmaes_search(
        val_targets,
        lambda target, order: backend.score_native_with_order(
            {"mpnn_target": target["mpnn_target"]},
            target["native_seq"],
            _complete_decoding_order(order, target["design_mask"]),
        )["mean_nll"],
        generations=args.cma_generations,
        seed=args.seed,
    )
    timings["cmaes_s"] = time.perf_counter() - phase
    save_cma_results(cma_result, out_dir / "cmaes")
    print(f"CMA-ES complete: best validation NLL {cma_result.best_objective:.4f}")

    policy = OrderPolicy()
    config = TrainConfig(
        epochs=args.loarm_epochs,
        samples_per_target=args.loarm_samples_per_target,
        entropy_coef=0.01,
        lr=1e-3,
        device=args.loarm_device,
        cache_features=True,
    )
    phase = time.perf_counter()
    history = train_reinforce(
        policy,
        train_targets,
        lambda target, order: backend.score_native_with_order(
            {"mpnn_target": target["mpnn_target"]},
            target["native_seq"],
            _complete_decoding_order(order, target["design_mask"]),
        )["mean_nll"],
        config,
        out_dir=out_dir / "loarm",
    )
    timings["loarm_train_s"] = time.perf_counter() - phase
    _write_csv(out_dir / "loarm" / "history.csv", history)
    phase = time.perf_counter()
    loarm_eval = _evaluate_loarm_policy(policy, targets, backend)
    timings["loarm_eval_s"] = time.perf_counter() - phase
    _write_csv(out_dir / "loarm_eval.csv", loarm_eval)
    print(f"LO-ARM-lite training complete: {args.loarm_epochs} epochs")

    if args.skip_render:
        timings["render_report_s"] = 0.0
    else:
        phase = time.perf_counter()
        _render_report(out_dir, heuristic_scores, sample_rows, cma_result.trials, history, loarm_eval)
        timings["render_report_s"] = time.perf_counter() - phase
    timings["total_s"] = time.perf_counter() - run_start
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump({**vars(args), "device": str(backend.device), "weights_path": str(args.weights_path)}, handle, indent=2)
    with (out_dir / "timings.json").open("w", encoding="utf-8") as handle:
        json.dump(timings, handle, indent=2)
    print(f"Wrote real ProteinMPNN report to {out_dir / 'report.md'}")


def _load_or_default_targets(path: str | None) -> list[dict]:
    if path is None:
        return [
            {"target_id": target_id, "pdb_path": pdb_path, "chain_id": chain_id, "split": split}
            for target_id, pdb_path, chain_id, split in DEFAULT_TARGETS
        ]
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _prepare_targets(rows: list[dict], backend: RealProteinMPNNBackend, cache_dir: Path, targets_csv: Path) -> list[dict]:
    targets = []
    target_csv_rows = []
    for row in rows:
        target_id = row["target_id"]
        chain_id = row.get("chain_id") or "A"
        try:
            mpnn_target = backend.featurize_pdb(target_id, row["pdb_path"], chain_id)
            probs = backend.unconditional_probs(mpnn_target)
        except Exception as exc:
            print(f"Skipping {target_id}: ProteinMPNN featurization failed: {exc}")
            continue
        try:
            features = build_target_features(
                row["pdb_path"],
                chain_id,
                mpnn_target.native_seq,
                mpnn_probs=probs,
            )
        except Exception as exc:
            print(f"{target_id}: static PDB feature extraction failed ({exc}); using ProteinMPNN-coordinate fallback")
            features = _features_from_mpnn_target(mpnn_target, probs)
        arrays = {k: v for k, v in features.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(cache_dir / f"{target_id}.npz", **arrays)
        metadata = {
            "target_id": target_id,
            "pdb_path": row["pdb_path"],
            "chain_id": chain_id,
            "native_seq": mpnn_target.native_seq,
            "split": row.get("split", "train"),
        }
        with (cache_dir / f"{target_id}.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        target_csv_rows.append(metadata)
        design_mask = (
            (mpnn_target.mask * mpnn_target.chain_M * mpnn_target.chain_M_pos)[0, : len(mpnn_target.native_seq)]
            .detach()
            .cpu()
            .numpy()
            > 0.5
        )
        targets.append({**metadata, "features": features, "mpnn_target": mpnn_target, "design_mask": design_mask})
    with targets_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["target_id", "pdb_path", "chain_id", "native_seq", "split"])
        writer.writeheader()
        writer.writerows(target_csv_rows)
    return targets


def _run_heuristics(
    targets: list[dict],
    backend: RealProteinMPNNBackend,
    order_names: list[str],
    num_samples: int,
    temperature: float,
    seed: int,
    skip_sampling: bool,
    sample_top_k_orders: int = 0,
) -> tuple[list[dict], list[dict], list[dict]]:
    heuristic_scores = []
    sample_rows = []
    order_rows = []
    order_records = []
    for target in targets:
        for order_name in order_names:
            heuristic_order = make_order(order_name, target["features"], design_mask=target["design_mask"], seed=seed)
            order = _complete_decoding_order(heuristic_order, target["design_mask"])
            scored = backend.score_native_with_order({"mpnn_target": target["mpnn_target"]}, target["native_seq"], order)
            diagnostics = order_diagnostics(order, target["features"])
            score_row = {
                "target_id": target["target_id"],
                "split": target["split"],
                "order_name": order_name,
                "native_nll": scored["mean_nll"],
                "length": len(target["native_seq"]),
                **diagnostics,
            }
            heuristic_scores.append(score_row)
            order_rows.append({"target_id": target["target_id"], "order_name": order_name, "order": " ".join(map(str, order)), **diagnostics})
            order_records.append((target, order_name, order))
    if skip_sampling:
        return heuristic_scores, sample_rows, order_rows

    sampled_names = set(order_names)
    if sample_top_k_orders > 0:
        sampled_names = set(_top_order_names_for_sampling(heuristic_scores, sample_top_k_orders))
        print(f"Sampling only top {len(sampled_names)} order(s): {', '.join(sorted(sampled_names))}")

    for target, order_name, order in order_records:
        if order_name not in sampled_names:
            continue
        sampled = backend.sample_with_order(
            {"mpnn_target": target["mpnn_target"]},
            order,
            temperature=temperature,
            num_samples=num_samples,
            seed=seed,
        )
        for sample_id, sequence in enumerate(sampled["sequences"]):
            sample_rows.append(
                {
                    "target_id": target["target_id"],
                    "split": target["split"],
                    "order_name": order_name,
                    "seed": seed,
                    "temperature": temperature,
                    "sample_id": sample_id,
                    "sequence": sequence,
                    "native_seq": target["native_seq"],
                    "proteinmpnn_sample_nll": sampled["scores"][sample_id],
                    "proteinmpnn_global_nll": sampled["global_scores"][sample_id],
                    **recovery_by_regions(target["native_seq"], sequence, target["features"]),
                }
            )
    return heuristic_scores, sample_rows, order_rows


def _top_order_names_for_sampling(score_rows: list[dict], top_k: int) -> list[str]:
    rows = [row for row in score_rows if row.get("split") == "val"] or score_rows
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["order_name"]), []).append(float(row["native_nll"]))
    ranked = sorted((sum(values) / len(values), name) for name, values in grouped.items())
    return [name for _score, name in ranked[:top_k]]


def _evaluate_loarm_policy(policy: OrderPolicy, targets: list[dict], backend: RealProteinMPNNBackend) -> list[dict]:
    rows = []
    policy_device = next(policy.parameters()).device
    for target in targets:
        policy_features = target.get("_loarm_cached_features")
        if policy_features is None:
            policy_features = CachedOrderFeatures(target["features"], target["design_mask"], device=policy_device)
            target["_loarm_cached_features"] = policy_features
        heuristic_order, _logp, _ent = sample_order(policy, policy_features, greedy=True)
        order = _complete_decoding_order(heuristic_order, target["design_mask"])
        scored = backend.score_native_with_order({"mpnn_target": target["mpnn_target"]}, target["native_seq"], order)
        rows.append({"target_id": target["target_id"], "split": target["split"], "order_name": "loarm_greedy", "native_nll": scored["mean_nll"]})
    return rows


def _features_from_mpnn_target(mpnn_target, probs: np.ndarray) -> dict:
    if mpnn_target.X.dim() == 4:
        coords_ca = mpnn_target.X[0, : len(mpnn_target.native_seq), 1, :].detach().cpu().numpy()
    else:
        coords_ca = mpnn_target.X[0, : len(mpnn_target.native_seq), :].detach().cpu().numpy()
    coords_ca = np.nan_to_num(coords_ca.astype(np.float32), nan=0.0)
    contacts = compute_contact_features(coords_ca, contact_threshold=8.0)
    design_mask = (
        (mpnn_target.mask * mpnn_target.chain_M * mpnn_target.chain_M_pos)[0, : len(mpnn_target.native_seq)]
        .detach()
        .cpu()
        .numpy()
        > 0.5
    )
    contact_adj = contacts["contact_adj"]
    contact_adj[~design_mask, :] = 0.0
    contact_adj[:, ~design_mask] = 0.0
    contact_degree = contact_adj.sum(axis=1).astype(np.float32)
    weighted_degree = (np.exp(-contacts["dist_ca"] / 8.0).astype(np.float32) * contact_adj).sum(axis=1).astype(np.float32)
    rsa = np.full(len(coords_ca), 0.5, dtype=np.float32)
    burial = 1.0 - rsa
    ss3 = np.zeros((len(coords_ca), 3), dtype=np.float32)
    ss3[:, 2] = 1.0
    terminal_dist = (
        np.minimum(np.arange(len(coords_ca)), len(coords_ca) - 1 - np.arange(len(coords_ca))) / max(len(coords_ca), 1)
    ).astype(np.float32)
    entropy, pmax, margin = probs_to_uncertainty(probs, len(coords_ca))
    static_features = np.column_stack(
        [
            contact_degree,
            weighted_degree,
            contacts["knn_mean_dist"],
            rsa,
            burial,
            ss3,
            terminal_dist,
            entropy,
            pmax,
            margin,
        ]
    ).astype(np.float32)
    return {
        "native_seq": mpnn_target.native_seq,
        "coords_ca": coords_ca,
        "contact_adj": contact_adj,
        "edge_index": np.asarray(np.nonzero(contact_adj), dtype=np.int64),
        "dist_ca": contacts["dist_ca"],
        "contact_degree": contact_degree,
        "weighted_degree": weighted_degree,
        "knn_mean_dist": contacts["knn_mean_dist"],
        "rsa": rsa,
        "burial": burial.astype(np.float32),
        "ss3": ss3,
        "terminal_dist": terminal_dist,
        "entropy": entropy,
        "pmax": pmax,
        "margin": margin,
        "static_features": static_features,
    }


def _complete_decoding_order(design_order: np.ndarray, design_mask: np.ndarray) -> np.ndarray:
    design_order = np.asarray(design_order, dtype=np.int64)
    fixed_first = np.flatnonzero(~np.asarray(design_mask, dtype=bool)).astype(np.int64)
    return np.concatenate([fixed_first, design_order]).astype(np.int64)


def _render_report(out_dir: Path, scores: list[dict], samples: list[dict], cma_trials: list[dict], history: list[dict], loarm_eval: list[dict]) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    fig_dir = out_dir / "figures"
    score_df = pd.DataFrame(scores)
    sample_df = pd.DataFrame(samples)
    cma_df = pd.DataFrame(cma_trials)
    hist_df = pd.DataFrame(history)
    loarm_df = pd.DataFrame(loarm_eval)

    order_summary = score_df.groupby("order_name")["native_nll"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(order_summary.index, order_summary.values, color="#3B6EA8")
    ax.set_ylabel("ProteinMPNN native NLL")
    ax.set_title("Teacher-forced native NLL by decoding order")
    ax.tick_params(axis="x", rotation=40)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "real_heuristic_nll.png", dpi=180)
    plt.close(fig)

    if not sample_df.empty:
        sample_summary = sample_df.groupby("order_name")[["proteinmpnn_sample_nll", "recovery"]].mean().sort_values("proteinmpnn_sample_nll")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].bar(sample_summary.index, sample_summary["proteinmpnn_sample_nll"], color="#D88C48")
        axes[0].set_title("Generated sequence NLL")
        axes[0].tick_params(axis="x", rotation=40)
        axes[0].grid(axis="y", alpha=0.25)
        axes[1].bar(sample_summary.index, sample_summary["recovery"], color="#4F8F68")
        axes[1].set_title("Native recovery")
        axes[1].tick_params(axis="x", rotation=40)
        axes[1].grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "real_sample_metrics.png", dpi=180)
        plt.close(fig)

    cma_curve = cma_df.groupby("generation")["objective"].agg(["min", "mean"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(cma_curve["generation"], cma_curve["min"], marker="o", label="best", color="#3B6EA8")
    ax.plot(cma_curve["generation"], cma_curve["mean"], marker="o", label="mean", color="#D88C48")
    ax.set_title("CMA-ES real ProteinMPNN validation objective")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Native NLL")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "real_cmaes_objective.png", dpi=180)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(hist_df["epoch"], hist_df["loss"], color="#3B6EA8", label="loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Policy loss", color="#3B6EA8")
    ax2 = ax1.twinx()
    ax2.plot(hist_df["epoch"], hist_df["reward"], color="#D88C48", label="reward")
    ax2.set_ylabel("Reward", color="#D88C48")
    ax1.set_title("LO-ARM-lite real ProteinMPNN training")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "real_loarm_training.png", dpi=180)
    plt.close(fig)

    best_order = order_summary.index[0]
    best_order_nll = float(order_summary.iloc[0])
    loarm_val = loarm_df[loarm_df["split"] == "val"]["native_nll"].mean()
    cma_best = float(cma_df["objective"].min())
    sample_line = ""
    if not sample_df.empty:
        best_sample = sample_df.groupby("order_name")["proteinmpnn_sample_nll"].mean().sort_values().iloc[0]
        best_sample_name = sample_df.groupby("order_name")["proteinmpnn_sample_nll"].mean().sort_values().index[0]
        sample_line = f"- Best generated-sample NLL group: `{best_sample_name}` at {best_sample:.4f}\n"
    report = f"""# Real ProteinMPNN Order-Learning Experiment

This run used the local official ProteinMPNN checkout and vanilla weights with explicit decoding-order overrides.

## Headline

- Targets: {score_df['target_id'].nunique()}
- Heuristic orders: {score_df['order_name'].nunique()}
- Best teacher-forced heuristic: `{best_order}` at native NLL {best_order_nll:.4f}
- Best CMA-ES validation objective: {cma_best:.4f}
- LO-ARM-lite greedy validation NLL after training: {loarm_val:.4f}
{sample_line}- LO-ARM epochs: {len(hist_df)}

## Pictures

![Real heuristic NLL](figures/real_heuristic_nll.png)

![Real sample metrics](figures/real_sample_metrics.png)

![Real CMA objective](figures/real_cmaes_objective.png)

![Real LO-ARM training](figures/real_loarm_training.png)

## Morale

This is now a real ProteinMPNN run, not the synthetic scorer. The experiment is still small because it uses the bundled example PDBs, but the scoring, sampling, CMA objective, and LO-ARM reward all call the actual frozen ProteinMPNN model.
"""
    (out_dir / "report.md").write_text(report, encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_fasta(path: Path, rows: list[dict]) -> None:
    lines = []
    for row in rows:
        lines.extend(
            [
                f">{row['target_id']}|{row['order_name']}|seed={row['seed']}|sample={row['sample_id']}|nll={row['proteinmpnn_sample_nll']:.4f}",
                row["sequence"],
            ]
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


if __name__ == "__main__":
    main()
