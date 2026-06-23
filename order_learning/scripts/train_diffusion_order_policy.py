"""Train a lightweight pmpnndiff order policy.

The policy is intentionally small: a per-position MLP scores masked residues
from frozen pmpnndiff logits plus static encoder hidden states.  Supervision is
the oracle add-order choice from native CE on the same masked state; generated
tokens are still pmpnndiff argmax tokens during rollout evaluation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from order_learning.diffusion import PMPNNDiffBackend
from order_learning.scripts.profile_batched_diffusion_pipeline import BatchedPMPNNDiffDenoiser
from order_learning.scripts.run_diffusion_oracle_order_rollout import _read_targets, _summarize, _write_csv


class OrderPolicyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.0, layers: int = 2):
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")
        modules: list[nn.Module] = [nn.LayerNorm(input_dim)]
        in_dim = input_dim
        for layer_idx in range(layers):
            modules.extend([nn.Linear(in_dim, hidden_dim), nn.SiLU()])
            if dropout > 0 and layer_idx < layers - 1:
                modules.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        modules.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*modules)

    def forward(self, features: torch.Tensor, edge_idx: torch.Tensor | None = None) -> torch.Tensor:
        del edge_idx
        return self.net(features).squeeze(-1)


class OrderPolicyGNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")
        self.input = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.SiLU())
        self.message_layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(layers))
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, features: torch.Tensor, edge_idx: torch.Tensor | None = None) -> torch.Tensor:
        if edge_idx is None:
            raise ValueError("OrderPolicyGNN requires edge_idx")
        h = self.input(features)
        edge_idx = edge_idx.long().clamp(min=0, max=h.shape[1] - 1)
        for norm, message_layer in zip(self.norms, self.message_layers, strict=True):
            neigh = _gather_neighbors(h, edge_idx)
            center = h.unsqueeze(2).expand_as(neigh)
            msg = message_layer(torch.cat([center, neigh], dim=-1)).mean(dim=2)
            h = norm(h + msg)
        return self.output(h).squeeze(-1)


def _gather_neighbors(values: torch.Tensor, edge_idx: torch.Tensor) -> torch.Tensor:
    bsz, length, hidden = values.shape
    offsets = torch.arange(bsz, device=values.device).view(bsz, 1, 1) * length
    flat_idx = (edge_idx + offsets).reshape(-1)
    return values.reshape(bsz * length, hidden)[flat_idx].view(bsz, length, edge_idx.shape[-1], hidden)


@dataclass
class RunningLoss:
    total_loss: float = 0.0
    steps: int = 0
    positives: int = 0
    examples: int = 0

    def add(self, loss: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> None:
        self.total_loss += float(loss.detach().cpu())
        self.steps += 1
        self.positives += int((labels.bool() & mask).sum().detach().cpu())
        self.examples += int(mask.sum().detach().cpu())

    @property
    def mean_loss(self) -> float:
        return self.total_loss / max(1, self.steps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--eval-steps", default="5,10,20")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--policy-type", choices=["mlp", "gnn"], default="mlp")
    parser.add_argument("--mlp-layers", type=int, default=2)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--feature-set", choices=["static", "dynamic"], default="static")
    parser.add_argument("--loss-type", choices=["bce", "listwise"], default="bce")
    parser.add_argument("--score-mode", choices=["direct", "residual"], default="direct")
    parser.add_argument("--residual-lambda", type=float, default=0.3)
    parser.add_argument("--listwise-tau", type=float, default=0.5)
    parser.add_argument("--correctness-alpha", type=float, default=2.0)
    parser.add_argument("--rank-beta", type=float, default=0.3)
    parser.add_argument("--rank-pairs", type=int, default=16)
    parser.add_argument("--disagree-beta", type=float, default=0.0)
    parser.add_argument("--delta-l2", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--device", default=None)
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    parser.add_argument("--max-train-targets", type=int, default=0)
    parser.add_argument("--max-val-targets", type=int, default=0)
    parser.add_argument("--max-test-targets", type=int, default=0)
    parser.add_argument("--eval-splits", default="val,test")
    parser.add_argument("--entry-cache-dir", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_start = _gpu_snapshot()
    started_at = time.perf_counter()

    all_rows = _read_targets(Path(args.targets))
    train_rows = _limit(_select_split(all_rows, "train"), args.max_train_targets)
    eval_splits = [
        item.strip()
        for item in args.eval_splits.split(",")
        if item.strip() and item.strip().lower() not in {"none", "null", "-"}
    ]
    eval_rows_by_split = {
        split: _limit(_select_split(all_rows, split), _max_for_split(args, split)) for split in eval_splits
    }

    backend = PMPNNDiffBackend(args.pmpnndiff_path, device=args.device)
    device = backend.device
    entry_cache_dir = Path(args.entry_cache_dir) if args.entry_cache_dir else None
    train_entries = _featurize_sorted(backend, train_rows, label="train", cache_dir=entry_cache_dir)
    first_obj = backend._batch_cls([train_entries[0][1]], device)
    first_denoiser = BatchedPMPNNDiffDenoiser(backend.model, first_obj)
    input_dim = _feature_dim(first_denoiser, args.feature_set)
    del first_denoiser, first_obj

    policy = _build_policy_from_args(args, input_dim).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_log: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        loss_meter = RunningLoss()
        epoch_start = time.perf_counter()
        policy.train()
        train_batches = list(_chunks(train_entries, args.batch_size))
        for batch_idx, batch_indices in enumerate(train_batches, start=1):
            batch_entries = [entry for _idx, entry in batch_indices]
            obj = backend._batch_cls(batch_entries, device)
            denoiser = BatchedPMPNNDiffDenoiser(backend.model, obj)
            _train_batch(policy, optimizer, denoiser, args.steps, loss_meter, args)
            if batch_idx == 1 or batch_idx % 100 == 0 or batch_idx == len(train_batches):
                print(
                    json.dumps(
                        {
                            "event": "train_progress",
                            "epoch": epoch,
                            "batch": batch_idx,
                            "batches": len(train_batches),
                            "mean_loss": loss_meter.mean_loss,
                        }
                    ),
                    flush=True,
                )
        row = {
            "epoch": epoch,
            "loss": loss_meter.mean_loss,
            "steps": loss_meter.steps,
            "positive_fraction": loss_meter.positives / max(1, loss_meter.examples),
            "examples": loss_meter.examples,
            "seconds": time.perf_counter() - epoch_start,
        }
        train_log.append(row)
        _write_csv(out_dir / "train_log.csv", train_log)
        _save_checkpoint(out_dir / "policy.pt", policy, args, input_dim, train_log)
        _save_checkpoint(out_dir / f"policy_epoch_{epoch}.pt", policy, args, input_dim, train_log)
        print(json.dumps({"event": "epoch_done", **row}), flush=True)

    eval_steps = [int(item) for item in args.eval_steps.split(",") if item.strip()]
    eval_outputs: dict[str, dict] = {}
    policy.eval()
    for split, rows in eval_rows_by_split.items():
        entries = _featurize_sorted(backend, rows, label=f"eval_{split}", cache_dir=entry_cache_dir)
        paired_rows = _evaluate_policy(backend, policy, entries, rows, eval_steps, args.batch_size, args)
        _write_csv(out_dir / f"{split}_paired_deltas.csv", paired_rows)
        eval_outputs[split] = _summarize_learned(paired_rows)
        print(json.dumps({"event": "eval_done", "split": split, "summary": eval_outputs[split]}), flush=True)

    total_s = time.perf_counter() - started_at
    gpu_end = _gpu_snapshot()
    summary = {
        "mode": "pmpnndiff_order_policy_training",
        "train_targets": len(train_rows),
        "eval_targets": {split: len(rows) for split, rows in eval_rows_by_split.items()},
        "steps": args.steps,
        "eval_steps": eval_steps,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "input_dim": input_dim,
        "hidden_dim": args.hidden_dim,
        "policy_type": args.policy_type,
        "mlp_layers": args.mlp_layers,
        "gnn_layers": args.gnn_layers,
        "feature_set": args.feature_set,
        "loss_type": args.loss_type,
        "score_mode": args.score_mode,
        "residual_lambda": args.residual_lambda,
        "listwise_tau": args.listwise_tau,
        "correctness_alpha": args.correctness_alpha,
        "rank_beta": args.rank_beta,
        "disagree_beta": args.disagree_beta,
        "delta_l2": args.delta_l2,
        "total_s": total_s,
        "train_log": train_log,
        "eval": eval_outputs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "gpu_utilization.json").write_text(
        json.dumps({"start": gpu_start, "end": gpu_end}, indent=2),
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", summary, gpu_start, gpu_end)
    print(json.dumps(summary, indent=2), flush=True)


def _build_policy_from_args(args: argparse.Namespace, input_dim: int) -> nn.Module:
    if args.policy_type == "mlp":
        return OrderPolicyMLP(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            layers=args.mlp_layers,
        )
    if args.policy_type == "gnn":
        return OrderPolicyGNN(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            layers=args.gnn_layers,
        )
    raise ValueError(f"unknown policy_type {args.policy_type!r}")


def build_policy_from_checkpoint(checkpoint: dict, device: torch.device | str) -> nn.Module:
    policy_type = checkpoint.get("policy_type", "mlp")
    if policy_type == "mlp":
        policy = OrderPolicyMLP(
            input_dim=int(checkpoint["input_dim"]),
            hidden_dim=int(checkpoint.get("hidden_dim", 128)),
            dropout=float(checkpoint.get("dropout", 0.0)),
            layers=int(checkpoint.get("mlp_layers", 2)),
        )
    elif policy_type == "gnn":
        policy = OrderPolicyGNN(
            input_dim=int(checkpoint["input_dim"]),
            hidden_dim=int(checkpoint.get("hidden_dim", 64)),
            dropout=float(checkpoint.get("dropout", 0.1)),
            layers=int(checkpoint.get("gnn_layers", 2)),
        )
    else:
        raise ValueError(f"unknown policy_type {policy_type!r}")
    policy.load_state_dict(checkpoint["state_dict"])
    return policy.to(device)


def _policy_raw_scores(policy: nn.Module, features: torch.Tensor, denoiser: BatchedPMPNNDiffDenoiser) -> torch.Tensor:
    return policy(features, denoiser.E_idx)


def _train_batch(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    denoiser: BatchedPMPNNDiffDenoiser,
    steps: int,
    loss_meter: RunningLoss,
    args: argparse.Namespace,
) -> None:
    obj = denoiser.obj
    valid = obj.mask.bool()
    native = obj.S.long()
    lengths = valid.sum(dim=1)
    current = torch.full_like(native, int(denoiser.model.mask_id))
    current = current.masked_fill(~valid, -1)
    unmasked = ~valid

    for step in range(1, steps + 1):
        with torch.inference_mode():
            logits, h_dec = _predict_logits_and_maybe_hidden(
                denoiser,
                current,
                step=step,
                total_steps=steps,
                feature_set=args.feature_set,
            )
            probs = torch.softmax(logits, dim=-1)
            features = _policy_features(
                denoiser.h_V,
                probs,
                valid,
                unmasked,
                step,
                steps,
                logits=logits,
                h_dec=h_dec,
                feature_set=args.feature_set,
            )
            labels, pmax_labels, masked, pred = _oracle_labels_and_pmax_pred(
                probs,
                native,
                valid,
                unmasked,
                lengths,
                step,
                steps,
            )
            native_prob = probs.gather(2, native.clamp(min=0, max=19).unsqueeze(-1)).squeeze(-1)
            native_ce = -torch.log(native_prob.clamp_min(1e-8))
        features = features.detach().clone()
        labels = labels.detach().clone()
        pmax_labels = pmax_labels.detach().clone()
        masked = masked.detach().clone()
        native_ce = native_ce.detach().clone()
        pred_correct = (pred == native).float().detach().clone()

        if int(masked.sum().detach().cpu()) > 0:
            optimizer.zero_grad(set_to_none=True)
            raw_scores = _policy_raw_scores(policy, features, denoiser)
            scores = _policy_scores(raw_scores, probs, args)
            if args.loss_type == "bce":
                loss = _masked_bce_loss(scores, labels, masked)
            else:
                loss = _listwise_ranking_loss(scores, native_ce, pred_correct, labels, pmax_labels, masked, args)
            if args.delta_l2 > 0:
                residual_delta = _score_delta(raw_scores, args)
                loss = loss + float(args.delta_l2) * residual_delta[masked].pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()
            loss_meter.add(loss, labels, masked)

        with torch.inference_mode():
            _apply_pmax_update(current, unmasked, probs, pred, valid, lengths, step, steps)


def _evaluate_policy(
    backend: PMPNNDiffBackend,
    policy: nn.Module,
    entries: list[tuple[int, dict]],
    rows: list[dict],
    eval_steps: list[int],
    batch_size: int,
    args: argparse.Namespace,
) -> list[dict]:
    paired_rows: list[dict] = []
    device = backend.device
    eval_batches = list(_chunks(entries, batch_size))
    for batch_number, batch_indices in enumerate(eval_batches, start=1):
        original_indices = [idx for idx, _entry in batch_indices]
        batch_entries = [_entry for _idx, _entry in batch_indices]
        obj = backend._batch_cls(batch_entries, device)
        denoiser = BatchedPMPNNDiffDenoiser(backend.model, obj)
        for steps in eval_steps:
            by_policy = {
                "pmax": _rollout(denoiser, policy, steps=steps, rollout_policy="pmax", args=args),
                "learned": _rollout(denoiser, policy, steps=steps, rollout_policy="learned", args=args),
                "oracle_native_ce": _rollout(denoiser, policy, steps=steps, rollout_policy="oracle_native_ce", args=args),
            }
            for local_idx, original_idx in enumerate(original_indices):
                target = rows[original_idx]
                pmax_recovery = by_policy["pmax"]["recovery"][local_idx]
                learned_recovery = by_policy["learned"]["recovery"][local_idx]
                oracle_recovery = by_policy["oracle_native_ce"]["recovery"][local_idx]
                paired_rows.append(
                    {
                        "target_id": target["target_id"],
                        "split": target.get("split", ""),
                        "target_index": original_idx,
                        "steps": steps,
                        "pmax_recovery": pmax_recovery,
                        "learned_recovery": learned_recovery,
                        "oracle_recovery": oracle_recovery,
                        "learned_delta_recovery": learned_recovery - pmax_recovery,
                        "oracle_delta_recovery": oracle_recovery - pmax_recovery,
                        "pmax_native_nll": by_policy["pmax"]["native_nll"][local_idx],
                        "learned_native_nll": by_policy["learned"]["native_nll"][local_idx],
                        "oracle_native_nll": by_policy["oracle_native_ce"]["native_nll"][local_idx],
                        "learned_delta_native_nll": by_policy["pmax"]["native_nll"][local_idx]
                        - by_policy["learned"]["native_nll"][local_idx],
                        "oracle_delta_native_nll": by_policy["pmax"]["native_nll"][local_idx]
                        - by_policy["oracle_native_ce"]["native_nll"][local_idx],
                    }
                )
        if batch_number == 1 or batch_number % 100 == 0 or batch_number == len(eval_batches):
            print(
                json.dumps({"event": "eval_progress", "batch": batch_number, "batches": len(eval_batches)}),
                flush=True,
            )
    return paired_rows


@torch.inference_mode()
def _rollout(
    denoiser: BatchedPMPNNDiffDenoiser,
    policy: nn.Module,
    *,
    steps: int,
    rollout_policy: str,
    args: argparse.Namespace,
) -> dict:
    obj = denoiser.obj
    valid = obj.mask.bool()
    native = obj.S.long()
    lengths = valid.sum(dim=1)
    current = torch.full_like(native, int(denoiser.model.mask_id))
    current = current.masked_fill(~valid, -1)
    unmasked = ~valid

    for step in range(1, steps + 1):
        logits, h_dec = _predict_logits_and_maybe_hidden(
            denoiser,
            current,
            step=step,
            total_steps=steps,
            feature_set=args.feature_set,
        )
        probs = torch.softmax(logits, dim=-1)
        pred = torch.argmax(probs, dim=-1)
        pmax = torch.amax(probs, dim=-1)
        native_prob = probs.gather(2, native.clamp(min=0, max=19).unsqueeze(-1)).squeeze(-1)
        native_nll = -torch.log(native_prob.clamp_min(1e-8))
        if rollout_policy == "pmax":
            score = torch.log(pmax.clamp_min(1e-8))
        elif rollout_policy == "oracle_native_ce":
            score = -native_nll
        elif rollout_policy == "learned":
            raw_score = _policy_raw_scores(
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
                    feature_set=args.feature_set,
                ),
                denoiser,
            )
            score = _policy_scores(raw_score, probs, args)
        else:
            raise ValueError(f"unknown rollout_policy {rollout_policy!r}")
        _apply_score_update(current, unmasked, pred, score, valid, lengths, step, steps)

    final_logits = denoiser.predict_logits(current, step=steps, total_steps=steps)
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


def _policy_features(
    h_v: torch.Tensor,
    probs: torch.Tensor,
    valid: torch.Tensor,
    unmasked: torch.Tensor,
    step: int,
    steps: int,
    *,
    logits: torch.Tensor | None = None,
    h_dec: torch.Tensor | None = None,
    feature_set: str = "static",
) -> torch.Tensor:
    sorted_probs, _ = torch.sort(probs, dim=-1)
    pmax = sorted_probs[:, :, -1]
    p2 = sorted_probs[:, :, -2]
    log_pmax = torch.log(pmax.clamp_min(1e-8))
    margin = log_pmax - torch.log(p2.clamp_min(1e-8))
    entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
    bsz, length = pmax.shape
    denom = valid.sum(dim=1).clamp_min(1).float().unsqueeze(1)
    pos = torch.arange(length, device=probs.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
    pos_frac = pos / denom
    step_frac = torch.full_like(pmax, float(step) / max(1, steps))
    masked_frac = ((valid & ~unmasked).sum(dim=1).float() / denom.squeeze(1)).unsqueeze(1).expand_as(pmax)
    valid_float = valid.float()
    scalar = torch.stack([log_pmax, margin, entropy, pos_frac, step_frac, masked_frac, valid_float], dim=-1)
    pieces = [scalar, h_v.detach()]
    if feature_set == "dynamic":
        if logits is None or h_dec is None:
            raise ValueError("dynamic feature_set requires logits and h_dec")
        pieces.extend([logits.detach(), h_dec.detach()])
    elif feature_set != "static":
        raise ValueError(f"unknown feature_set {feature_set!r}")
    return torch.cat(pieces, dim=-1)


def _feature_dim(denoiser: BatchedPMPNNDiffDenoiser, feature_set: str) -> int:
    base_dim = 7 + int(denoiser.h_V.shape[-1])
    if feature_set == "static":
        return base_dim
    if feature_set == "dynamic":
        return base_dim + 20 + int(denoiser.h_V.shape[-1])
    raise ValueError(f"unknown feature_set {feature_set!r}")


def _policy_scores(raw_scores: torch.Tensor, probs: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    if args.score_mode == "direct":
        return raw_scores
    if args.score_mode == "residual":
        log_pmax = torch.log(torch.amax(probs, dim=-1).clamp_min(1e-8))
        return log_pmax + float(args.residual_lambda) * torch.tanh(raw_scores)
    raise ValueError(f"unknown score_mode {args.score_mode!r}")


def _predict_logits_and_maybe_hidden(
    denoiser: BatchedPMPNNDiffDenoiser,
    current: torch.Tensor,
    *,
    step: int,
    total_steps: int,
    feature_set: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if feature_set == "static":
        return denoiser.predict_logits(current, step=step, total_steps=total_steps), None
    return _predict_logits_and_hidden(denoiser, current, step=step, total_steps=total_steps)


def _predict_logits_and_hidden(
    denoiser: BatchedPMPNNDiffDenoiser,
    current: torch.Tensor,
    *,
    step: int,
    total_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from models import pmpnn_utils as pu

    model = denoiser.model
    obj = denoiser.obj
    x_t = torch.where(
        current < 0,
        torch.full_like(current, int(model.mask_id)),
        current,
    )
    t_value = denoiser.diffusion_timestep(step, total_steps)
    t_tensor = torch.full((obj.B,), t_value, device=denoiser.device, dtype=torch.long)
    one_hot_x_t = F.one_hot(x_t, model.num_classes)
    h_s = model._denoise_fn.W_s(obj.B, t_tensor, obj.N, one_hot_x_t)
    h_v = denoiser.h_V
    h_es = pu.cat_neighbors_nodes(h_s, denoiser.h_E, denoiser.E_idx)
    chain_m = obj.chain_M * obj.mask
    del chain_m
    for layer in model._denoise_fn.decoder_layers:
        h_esv = pu.cat_neighbors_nodes(h_v, h_es, denoiser.E_idx)
        h_v = layer(h_v, h_esv, obj.mask)
    logits = model._denoise_fn.W_out(h_v)[:, :, :20]
    return logits, h_v


def _oracle_labels_and_pmax_pred(
    probs: torch.Tensor,
    native: torch.Tensor,
    valid: torch.Tensor,
    unmasked: torch.Tensor,
    lengths: torch.Tensor,
    step: int,
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pred = torch.argmax(probs, dim=-1)
    native_prob = probs.gather(2, native.clamp(min=0, max=19).unsqueeze(-1)).squeeze(-1)
    score = -torch.log(native_prob.clamp_min(1e-8))
    masked = valid & ~unmasked
    target_unmasked = torch.floor(lengths.float() * step / steps).long()
    if step == steps:
        target_unmasked = lengths
    add_counts = (target_unmasked - (unmasked & valid).sum(dim=1)).clamp(min=0)
    labels = torch.zeros_like(score)
    pmax_labels = torch.zeros_like(score)
    pmax_score = torch.log(torch.amax(probs, dim=-1).clamp_min(1e-8))
    for batch_idx, add_count in enumerate(add_counts.tolist()):
        if add_count <= 0:
            continue
        row_masked = torch.nonzero(masked[batch_idx], as_tuple=False).squeeze(-1)
        if row_masked.numel() == 0:
            continue
        k = min(add_count, int(row_masked.numel()))
        picked_local = torch.topk(-score[batch_idx, row_masked], k=k).indices
        labels[batch_idx, row_masked[picked_local]] = 1.0
        pmax_local = torch.topk(pmax_score[batch_idx, row_masked], k=k).indices
        pmax_labels[batch_idx, row_masked[pmax_local]] = 1.0
    return labels, pmax_labels, masked, pred


def _masked_bce_loss(scores: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_scores = scores[mask]
    masked_labels = labels[mask]
    positives = masked_labels.sum().clamp_min(1.0)
    negatives = (masked_labels.numel() - masked_labels.sum()).clamp_min(1.0)
    pos_weight = (negatives / positives).detach()
    return F.binary_cross_entropy_with_logits(masked_scores, masked_labels, pos_weight=pos_weight)


def _listwise_ranking_loss(
    scores: torch.Tensor,
    native_ce: torch.Tensor,
    pred_correct: torch.Tensor,
    oracle_labels: torch.Tensor,
    pmax_labels: torch.Tensor,
    mask: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    losses = []
    tau = max(float(args.listwise_tau), 1e-6)
    for batch_idx in range(scores.shape[0]):
        idx = torch.nonzero(mask[batch_idx], as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            continue
        utility = float(args.correctness_alpha) * pred_correct[batch_idx, idx] - native_ce[batch_idx, idx]
        q = torch.softmax(utility / tau, dim=0)
        log_pi = torch.log_softmax(scores[batch_idx, idx], dim=0)
        list_loss = -(q.detach() * log_pi).sum()
        rank_loss = scores.new_tensor(0.0)
        if args.rank_beta > 0 and args.rank_pairs > 0:
            k = min(int(args.rank_pairs), max(1, idx.numel() // 2))
            good = torch.topk(utility, k=k).indices
            bad = torch.topk(-utility, k=k).indices
            rank_loss = -F.logsigmoid(scores[batch_idx, idx[good]].unsqueeze(1) - scores[batch_idx, idx[bad]].unsqueeze(0)).mean()
        disagree_loss = scores.new_tensor(0.0)
        if args.disagree_beta > 0:
            oracle_row = oracle_labels[batch_idx].bool()
            pmax_row = pmax_labels[batch_idx].bool()
            pos = torch.nonzero(mask[batch_idx] & oracle_row & ~pmax_row, as_tuple=False).squeeze(-1)
            neg = torch.nonzero(mask[batch_idx] & pmax_row & ~oracle_row, as_tuple=False).squeeze(-1)
            if pos.numel() > 0 and neg.numel() > 0:
                disagree_loss = -F.logsigmoid(scores[batch_idx, pos].unsqueeze(1) - scores[batch_idx, neg].unsqueeze(0)).mean()
        losses.append(
            list_loss
            + float(args.rank_beta) * rank_loss
            + float(args.disagree_beta) * disagree_loss
        )
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def _score_delta(raw_scores: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    if args.score_mode == "residual":
        return float(args.residual_lambda) * torch.tanh(raw_scores)
    return raw_scores


def _apply_pmax_update(
    current: torch.Tensor,
    unmasked: torch.Tensor,
    probs: torch.Tensor,
    pred: torch.Tensor,
    valid: torch.Tensor,
    lengths: torch.Tensor,
    step: int,
    steps: int,
) -> None:
    pmax = torch.amax(probs, dim=-1)
    _apply_score_update(current, unmasked, pred, torch.log(pmax.clamp_min(1e-8)), valid, lengths, step, steps)


def _apply_score_update(
    current: torch.Tensor,
    unmasked: torch.Tensor,
    pred: torch.Tensor,
    score: torch.Tensor,
    valid: torch.Tensor,
    lengths: torch.Tensor,
    step: int,
    steps: int,
) -> None:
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


def _summarize_learned(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row["steps"]), []).append(row)
    return {
        steps: {
            "targets": len(values),
            "pmax_recovery": _mean(float(v["pmax_recovery"]) for v in values),
            "learned_recovery": _mean(float(v["learned_recovery"]) for v in values),
            "oracle_recovery": _mean(float(v["oracle_recovery"]) for v in values),
            "learned_delta_recovery": _mean(float(v["learned_delta_recovery"]) for v in values),
            "oracle_delta_recovery": _mean(float(v["oracle_delta_recovery"]) for v in values),
            "learned_win_fraction": _mean(float(v["learned_delta_recovery"]) > 0 for v in values),
            "oracle_win_fraction": _mean(float(v["oracle_delta_recovery"]) > 0 for v in values),
            "learned_native_nll": _mean(float(v["learned_native_nll"]) for v in values),
            "pmax_native_nll": _mean(float(v["pmax_native_nll"]) for v in values),
            "learned_delta_native_nll": _mean(float(v["learned_delta_native_nll"]) for v in values),
        }
        for steps, values in sorted(grouped.items(), key=lambda item: int(item[0]))
    }


def _write_report(path: Path, summary: dict, gpu_start: list[dict], gpu_end: list[dict]) -> None:
    lines = [
        "# Diffusion Order Policy Training",
        "",
        f"Mode: `{summary['mode']}`.",
        f"Train targets: `{summary['train_targets']}`. Eval targets: `{summary['eval_targets']}`.",
        f"Training steps: `{summary['steps']}`. Eval steps: `{summary['eval_steps']}`.",
        f"Batch size: `{summary['batch_size']}`. Epochs: `{summary['epochs']}`.",
        f"Policy: `{summary['policy_type']}`, hidden dim `{summary['hidden_dim']}`, "
        f"MLP layers `{summary['mlp_layers']}`, GNN layers `{summary['gnn_layers']}`.",
        f"Wall time: `{summary['total_s']:.2f}` seconds.",
        "",
        "## GPU",
        "",
        f"Start: `{gpu_start}`",
        "",
        f"End: `{gpu_end}`",
        "",
        "## Training",
        "",
        "| epoch | loss | positive fraction | examples | seconds |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in summary["train_log"]:
        lines.append(
            f"| {row['epoch']} | {row['loss']:.6f} | {row['positive_fraction']:.4f} | "
            f"{row['examples']} | {row['seconds']:.1f} |"
        )
    for split, split_summary in summary["eval"].items():
        lines.extend(
            [
                "",
                f"## Evaluation: {split}",
                "",
                "| steps | targets | pmax recovery | learned recovery | learned delta | oracle recovery | oracle delta | learned win frac |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for steps, row in split_summary.items():
            lines.append(
                f"| {steps} | {row['targets']} | {row['pmax_recovery']:.4f} | "
                f"{row['learned_recovery']:.4f} | {row['learned_delta_recovery']:+.4f} | "
                f"{row['oracle_recovery']:.4f} | {row['oracle_delta_recovery']:+.4f} | "
                f"{row['learned_win_fraction']:.4f} |"
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def _save_checkpoint(path: Path, policy: nn.Module, args: argparse.Namespace, input_dim: int, train_log: list[dict]) -> None:
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "input_dim": input_dim,
        "hidden_dim": args.hidden_dim,
        "policy_type": args.policy_type,
        "mlp_layers": args.mlp_layers,
        "gnn_layers": args.gnn_layers,
        "dropout": args.dropout,
            "feature_set": args.feature_set,
            "loss_type": args.loss_type,
            "score_mode": args.score_mode,
            "residual_lambda": args.residual_lambda,
            "listwise_tau": args.listwise_tau,
            "correctness_alpha": args.correctness_alpha,
            "rank_beta": args.rank_beta,
            "rank_pairs": args.rank_pairs,
            "disagree_beta": args.disagree_beta,
            "delta_l2": args.delta_l2,
            "steps": args.steps,
            "train_log": train_log,
        },
        path,
    )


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


def _select_split(rows: list[dict], split: str) -> list[dict]:
    return [row for row in rows if row.get("split", "") == split]


def _limit(rows: list[dict], max_rows: int) -> list[dict]:
    return rows[:max_rows] if max_rows and max_rows > 0 else rows


def _max_for_split(args: argparse.Namespace, split: str) -> int:
    if split == "val":
        return args.max_val_targets
    if split == "test":
        return args.max_test_targets
    return 0


def _chunks(values: list, size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _mean(values) -> float:
    arr = [float(v) for v in values if math.isfinite(float(v))]
    if not arr:
        return float("nan")
    return float(sum(arr) / len(arr))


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
