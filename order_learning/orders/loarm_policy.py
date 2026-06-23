"""LO-ARM-lite order policy.

This is a residue-position policy adapted from LO-ARM's state-dependent
order-policy idea. It keeps ProteinMPNN frozen and learns only pi_phi(i | B_t, X).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .weighted_greedy import CONTINUOUS_FEATURES, FEATURE_NAMES, feature_matrix


FEATURE_INDEX = {name: idx for idx, name in enumerate(FEATURE_NAMES)}


class OrderPolicy(nn.Module):
    def __init__(self, input_dim: int = len(FEATURE_NAMES), hidden_dim: int = 64):
        super().__init__()
        if hidden_dim <= 0:
            self.net = nn.Linear(input_dim, 1)
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, features_t: torch.Tensor, available_mask: torch.Tensor) -> torch.Tensor:
        logits = self.net(features_t).squeeze(-1)
        logits = logits.masked_fill(~available_mask.bool(), torch.finfo(logits.dtype).min)
        return torch.softmax(logits, dim=-1)


def policy_distribution(policy: OrderPolicy, features: dict, selected_mask: np.ndarray, design_mask=None):
    fm = feature_matrix(features, selected_mask, design_mask=design_mask, normalize=True)
    available = np.asarray(design_mask if design_mask is not None else np.ones(len(selected_mask)), dtype=bool)
    available = available & ~selected_mask
    with torch.no_grad():
        probs = policy(
            torch.as_tensor(fm, dtype=torch.float32),
            torch.as_tensor(available, dtype=torch.bool),
        )
    return probs.detach().cpu().numpy()


def sample_order(
    policy: OrderPolicy,
    features: dict,
    design_mask: np.ndarray | None = None,
    greedy: bool = False,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    if isinstance(features, CachedOrderFeatures):
        return sample_order_cached(policy, features, greedy=greedy)
    length = _feature_length(features)
    if design_mask is None:
        design_mask = np.ones(length, dtype=bool)
    else:
        design_mask = np.asarray(design_mask, dtype=bool)
    selected = np.zeros(length, dtype=bool)
    order: list[int] = []
    log_probs = []
    entropies = []
    policy_device = next(policy.parameters()).device
    for _ in range(int(design_mask.sum())):
        fm = feature_matrix(features, selected, design_mask=design_mask, normalize=True)
        available = design_mask & ~selected
        probs = policy(
            torch.as_tensor(fm, dtype=torch.float32, device=policy_device),
            torch.as_tensor(available, dtype=torch.bool, device=policy_device),
        )
        dist = torch.distributions.Categorical(probs=probs)
        action = torch.argmax(probs) if greedy else dist.sample()
        idx = int(action.item())
        selected[idx] = True
        order.append(idx)
        log_probs.append(dist.log_prob(action))
        entropies.append(dist.entropy())
    return np.asarray(order, dtype=np.int64), torch.stack(log_probs).sum(), torch.stack(entropies).sum()


class CachedOrderFeatures:
    """Torch-native per-target feature cache for fast LO-ARM rollouts."""

    def __init__(self, features: dict, design_mask: np.ndarray | None = None, device: str | torch.device | None = None):
        length = _feature_length(features)
        self.device = torch.device(device or "cpu")
        if design_mask is None:
            design_mask_np = np.ones(length, dtype=bool)
        else:
            design_mask_np = np.asarray(design_mask, dtype=bool)
        self.length = length
        self.design_mask = torch.as_tensor(design_mask_np, dtype=torch.bool, device=self.device)
        self.design_count = int(design_mask_np.sum())
        self.contact_adj = torch.as_tensor(
            np.asarray(features.get("contact_adj", np.zeros((length, length))), dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        self.contact_degree_raw = torch.as_tensor(
            np.asarray(features.get("contact_degree", np.asarray(self.contact_adj.cpu()).sum(axis=1)), dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        coords = np.asarray(features.get("coords_ca", np.zeros((length, 3))), dtype=np.float32)
        diff = coords[:, None, :] - coords[None, :, :]
        self.dist_ca = torch.as_tensor(np.sqrt(np.sum(diff * diff, axis=-1)), dtype=torch.float32, device=self.device)
        self.static_matrix = self._build_static_matrix(features)
        extra = np.asarray(features.get("policy_extra_features", np.zeros((length, 0), dtype=np.float32)), dtype=np.float32)
        if extra.ndim == 1:
            extra = extra[:, None]
        if extra.shape[0] != length:
            raise ValueError(f"policy_extra_features must have {length} rows, got {extra.shape}")
        if extra.shape[1] > 0:
            extra = np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0)
            mask = self.design_mask.detach().cpu().numpy()
            for col in range(extra.shape[1]):
                extra[:, col] = _zscore_np(extra[:, col], mask)
            extra_t = torch.as_tensor(extra, dtype=torch.float32, device=self.device)
            self.static_matrix = torch.cat([self.static_matrix, extra_t], dim=1)

    def _build_static_matrix(self, features: dict) -> torch.Tensor:
        length = self.length
        ss3 = np.asarray(features.get("ss3", np.column_stack([np.zeros(length), np.zeros(length), np.ones(length)])))
        raw = {
            "neg_entropy": -np.asarray(features.get("entropy", np.zeros(length)), dtype=np.float32),
            "pmax": np.asarray(features.get("pmax", np.ones(length)), dtype=np.float32),
            "margin": np.asarray(features.get("margin", np.ones(length)), dtype=np.float32),
            "contact_degree": np.asarray(features.get("contact_degree", np.zeros(length)), dtype=np.float32),
            "weighted_degree": np.asarray(features.get("weighted_degree", np.zeros(length)), dtype=np.float32),
            "burial": np.asarray(features.get("burial", np.full(length, 0.5)), dtype=np.float32),
            "ss_H": ss3[:, 0].astype(np.float32),
            "ss_E": ss3[:, 1].astype(np.float32),
            "ss_C": ss3[:, 2].astype(np.float32),
            "terminal_dist": np.asarray(features.get("terminal_dist", np.zeros(length)), dtype=np.float32),
        }
        matrix = np.zeros((length, len(FEATURE_NAMES)), dtype=np.float32)
        mask = self.design_mask.detach().cpu().numpy()
        for name, values in raw.items():
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
            if name in CONTINUOUS_FEATURES:
                values = _zscore_np(values, mask)
            matrix[:, FEATURE_INDEX[name]] = values.astype(np.float32)
        return torch.as_tensor(matrix, dtype=torch.float32, device=self.device)

    def matrix_for_selected(self, selected: torch.Tensor) -> torch.Tensor:
        matrix = self.static_matrix.clone()
        selected_f = selected.to(dtype=torch.float32)
        frontier_count = self.contact_adj @ selected_f
        frontier_frac = frontier_count / torch.clamp(self.contact_degree_raw, min=1.0)
        if bool(selected.any()):
            min_dist = self.dist_ca[:, selected].min(dim=1).values
            neg_min_dist = -min_dist
        else:
            neg_min_dist = torch.zeros(self.length, dtype=torch.float32, device=self.device)
        matrix[:, FEATURE_INDEX["frontier_count"]] = self._zscore_torch(frontier_count)
        matrix[:, FEATURE_INDEX["frontier_frac"]] = self._zscore_torch(frontier_frac)
        matrix[:, FEATURE_INDEX["neg_min_dist_to_generated"]] = self._zscore_torch(neg_min_dist)
        return matrix

    def matrix_from_dynamic(self, frontier_count: torch.Tensor, neg_min_dist: torch.Tensor) -> torch.Tensor:
        matrix = self.static_matrix.clone()
        frontier_frac = frontier_count / torch.clamp(self.contact_degree_raw, min=1.0)
        matrix[:, FEATURE_INDEX["frontier_count"]] = self._zscore_torch(frontier_count)
        matrix[:, FEATURE_INDEX["frontier_frac"]] = self._zscore_torch(frontier_frac)
        matrix[:, FEATURE_INDEX["neg_min_dist_to_generated"]] = self._zscore_torch(neg_min_dist)
        return matrix

    def _zscore_torch(self, values: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(values)
        valid = self.design_mask & torch.isfinite(values)
        if int(valid.sum().item()) == 0:
            return out
        subset = values[valid]
        std = subset.std(unbiased=False)
        if float(std.detach().cpu()) < 1e-8:
            return out
        out[valid] = (subset - subset.mean()) / std
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def to(self, device: str | torch.device) -> "CachedOrderFeatures":
        device = torch.device(device)
        self.device = device
        self.design_mask = self.design_mask.to(device)
        self.contact_adj = self.contact_adj.to(device)
        self.contact_degree_raw = self.contact_degree_raw.to(device)
        self.dist_ca = self.dist_ca.to(device)
        self.static_matrix = self.static_matrix.to(device)
        return self


@dataclass
class ImitationStateCache:
    feature_matrices: torch.Tensor
    available_masks: torch.Tensor
    actions: torch.Tensor

    def to(self, device: str | torch.device) -> "ImitationStateCache":
        device = torch.device(device)
        self.feature_matrices = self.feature_matrices.to(device)
        self.available_masks = self.available_masks.to(device)
        self.actions = self.actions.to(device)
        return self


def build_imitation_state_cache(cached: CachedOrderFeatures, target_order: np.ndarray) -> ImitationStateCache:
    feature_matrices = []
    available_masks = []
    actions = []
    selected = torch.zeros(cached.length, dtype=torch.bool, device=cached.device)
    frontier_count = torch.zeros(cached.length, dtype=torch.float32, device=cached.device)
    min_dist = torch.full((cached.length,), float("inf"), dtype=torch.float32, device=cached.device)
    neg_min_dist = torch.zeros(cached.length, dtype=torch.float32, device=cached.device)
    for idx in np.asarray(target_order, dtype=np.int64):
        idx_int = int(idx)
        if not bool(cached.design_mask[idx_int]) or bool(selected[idx_int]):
            continue
        feature_matrices.append(cached.matrix_from_dynamic(frontier_count, neg_min_dist))
        available_masks.append(cached.design_mask & ~selected)
        actions.append(idx_int)
        selected[idx_int] = True
        frontier_count = frontier_count + cached.contact_adj[:, idx_int]
        min_dist = torch.minimum(min_dist, cached.dist_ca[:, idx_int])
        neg_min_dist = -min_dist
    if not actions:
        empty_features = torch.zeros((0, cached.length, cached.static_matrix.shape[1]), dtype=torch.float32, device=cached.device)
        empty_masks = torch.zeros((0, cached.length), dtype=torch.bool, device=cached.device)
        empty_actions = torch.zeros((0,), dtype=torch.long, device=cached.device)
        return ImitationStateCache(empty_features, empty_masks, empty_actions)
    return ImitationStateCache(
        torch.stack(feature_matrices),
        torch.stack(available_masks),
        torch.as_tensor(actions, dtype=torch.long, device=cached.device),
    )


def sample_order_cached(
    policy: OrderPolicy,
    cached: CachedOrderFeatures,
    greedy: bool = False,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    policy_device = next(policy.parameters()).device
    if cached.device != policy_device:
        cached = cached.to(policy_device)
    selected = torch.zeros(cached.length, dtype=torch.bool, device=policy_device)
    frontier_count = torch.zeros(cached.length, dtype=torch.float32, device=policy_device)
    min_dist = torch.full((cached.length,), float("inf"), dtype=torch.float32, device=policy_device)
    neg_min_dist = torch.zeros(cached.length, dtype=torch.float32, device=policy_device)
    order: list[int] = []
    log_probs = []
    entropies = []
    for _ in range(cached.design_count):
        fm = cached.matrix_from_dynamic(frontier_count, neg_min_dist)
        available = cached.design_mask & ~selected
        probs = policy(fm, available)
        dist = torch.distributions.Categorical(probs=probs)
        action = torch.argmax(probs) if greedy else dist.sample()
        idx = int(action.detach().cpu().item())
        selected[idx] = True
        frontier_count = frontier_count + cached.contact_adj[:, idx]
        min_dist = torch.minimum(min_dist, cached.dist_ca[:, idx])
        neg_min_dist = -min_dist
        order.append(idx)
        log_probs.append(dist.log_prob(action))
        entropies.append(dist.entropy())
    return np.asarray(order, dtype=np.int64), torch.stack(log_probs).sum(), torch.stack(entropies).sum()


def _zscore_np(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    valid = np.isfinite(values) & mask
    if not np.any(valid):
        return out
    std = float(values[valid].std())
    if std < 1e-8:
        return out
    out[valid] = (values[valid] - float(values[valid].mean())) / std
    return out


def imitation_loss(policy: OrderPolicy, features: dict, target_order: np.ndarray, design_mask=None) -> torch.Tensor:
    if isinstance(features, CachedOrderFeatures):
        return imitation_loss_cached(policy, features, target_order)
    length = _feature_length(features)
    selected = np.zeros(length, dtype=bool)
    losses = []
    for idx in np.asarray(target_order, dtype=np.int64):
        fm = feature_matrix(features, selected, design_mask=design_mask, normalize=True)
        available = np.asarray(design_mask if design_mask is not None else np.ones(length), dtype=bool) & ~selected
        probs = policy(torch.as_tensor(fm, dtype=torch.float32), torch.as_tensor(available, dtype=torch.bool))
        losses.append(-torch.log(probs[int(idx)].clamp_min(1e-8)))
        selected[int(idx)] = True
    return torch.stack(losses).mean()


def imitation_loss_cached(
    policy: OrderPolicy,
    cached: CachedOrderFeatures,
    target_order: np.ndarray,
) -> torch.Tensor:
    policy_device = next(policy.parameters()).device
    if cached.device != policy_device:
        cached = cached.to(policy_device)
    selected = torch.zeros(cached.length, dtype=torch.bool, device=policy_device)
    frontier_count = torch.zeros(cached.length, dtype=torch.float32, device=policy_device)
    min_dist = torch.full((cached.length,), float("inf"), dtype=torch.float32, device=policy_device)
    neg_min_dist = torch.zeros(cached.length, dtype=torch.float32, device=policy_device)
    losses = []
    for idx in np.asarray(target_order, dtype=np.int64):
        idx_int = int(idx)
        if not bool(cached.design_mask[idx_int]) or bool(selected[idx_int]):
            continue
        fm = cached.matrix_from_dynamic(frontier_count, neg_min_dist)
        available = cached.design_mask & ~selected
        probs = policy(fm, available)
        losses.append(-torch.log(probs[idx_int].clamp_min(1e-8)))
        selected[idx_int] = True
        frontier_count = frontier_count + cached.contact_adj[:, idx_int]
        min_dist = torch.minimum(min_dist, cached.dist_ca[:, idx_int])
        neg_min_dist = -min_dist
    if not losses:
        return torch.zeros((), dtype=torch.float32, device=policy_device, requires_grad=True)
    return torch.stack(losses).mean()


def imitation_loss_state_cache(policy: OrderPolicy, state_cache: ImitationStateCache) -> torch.Tensor:
    policy_device = next(policy.parameters()).device
    if state_cache.feature_matrices.device != policy_device:
        state_cache = state_cache.to(policy_device)
    if int(state_cache.actions.numel()) == 0:
        return torch.zeros((), dtype=torch.float32, device=policy_device, requires_grad=True)
    logits = policy.net(state_cache.feature_matrices).squeeze(-1)
    logits = logits.masked_fill(~state_cache.available_masks.bool(), torch.finfo(logits.dtype).min)
    return F.cross_entropy(logits, state_cache.actions)


@dataclass
class TrainConfig:
    epochs: int = 10
    samples_per_target: int = 2
    entropy_coef: float = 0.01
    lr: float = 1e-3
    grad_clip: float = 1.0
    device: str | None = None
    cache_features: bool = True


def train_reinforce(
    policy: OrderPolicy,
    targets: list[dict],
    score_fn: Callable[[dict, np.ndarray], float],
    config: TrainConfig,
    out_dir: str | Path | None = None,
) -> list[dict]:
    if config.device:
        policy.to(torch.device(config.device))
    policy_device = next(policy.parameters()).device
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr)
    history: list[dict] = []
    out_path = Path(out_dir) if out_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)
    if config.cache_features:
        for target in targets:
            if "_loarm_cached_features" not in target:
                target["_loarm_cached_features"] = CachedOrderFeatures(
                    target["features"], target.get("design_mask"), device=policy_device
                )

    for epoch in range(config.epochs):
        epoch_losses = []
        epoch_rewards = []
        for target in targets:
            policy_features = target.get("_loarm_cached_features", target["features"])
            samples = [sample_order(policy, policy_features, target.get("design_mask")) for _ in range(config.samples_per_target)]
            rewards = torch.as_tensor(
                [-float(score_fn(target, order)) for order, _, _ in samples],
                dtype=torch.float32,
                device=policy_device,
            )
            losses = []
            for k, (_, logp, ent) in enumerate(samples):
                if len(samples) == 1:
                    baseline = rewards.mean()
                else:
                    baseline = torch.cat([rewards[:k], rewards[k + 1 :]]).mean()
                advantage = rewards[k] - baseline
                losses.append(-advantage.detach() * logp - config.entropy_coef * ent)
            loss = torch.stack(losses).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
            epoch_rewards.extend([float(r) for r in rewards])
        row = {
            "epoch": epoch,
            "loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            "reward": float(np.mean(epoch_rewards)) if epoch_rewards else 0.0,
        }
        history.append(row)
        if out_path:
            torch.save({"model_state_dict": policy.state_dict(), "epoch": epoch, "history": history}, out_path / "checkpoint.pt")
    return history


def train_imitation(
    policy: OrderPolicy,
    targets: list[dict],
    target_order_fn: Callable[[dict], np.ndarray],
    config: TrainConfig,
    out_dir: str | Path | None = None,
) -> list[dict]:
    """Fast order-only training by imitating precomputed teacher orders.

    This avoids ProteinMPNN calls inside the epoch loop. ProteinMPNN remains
    frozen and is only needed to build teacher orders/evaluate the final policy.
    """

    if config.device:
        policy.to(torch.device(config.device))
    policy_device = next(policy.parameters()).device
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr)
    history: list[dict] = []
    out_path = Path(out_dir) if out_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)
    if config.cache_features:
        for target in targets:
            if "_loarm_cached_features" not in target:
                target["_loarm_cached_features"] = CachedOrderFeatures(
                    target["features"], target.get("design_mask"), device=policy_device
                )
            if "_loarm_teacher_order" not in target:
                target["_loarm_teacher_order"] = np.asarray(target_order_fn(target), dtype=np.int64)
            if "_loarm_imitation_state_cache" not in target:
                target["_loarm_imitation_state_cache"] = build_imitation_state_cache(
                    target["_loarm_cached_features"], target["_loarm_teacher_order"]
                )

    for epoch in range(config.epochs):
        epoch_losses = []
        for target in targets:
            state_cache = target.get("_loarm_imitation_state_cache")
            if state_cache is None:
                policy_features = target.get("_loarm_cached_features", target["features"])
                teacher_order = target.get("_loarm_teacher_order")
                if teacher_order is None:
                    teacher_order = np.asarray(target_order_fn(target), dtype=np.int64)
                loss = imitation_loss(policy, policy_features, teacher_order, target.get("design_mask"))
            else:
                loss = imitation_loss_state_cache(policy, state_cache)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        row = {
            "epoch": epoch,
            "loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            "reward": 0.0,
        }
        history.append(row)
        if out_path:
            torch.save({"model_state_dict": policy.state_dict(), "epoch": epoch, "history": history}, out_path / "checkpoint.pt")
    return history


def _feature_length(features: dict) -> int:
    for key in ("coords_ca", "contact_degree", "entropy", "rsa", "burial", "terminal_dist", "ss3"):
        if key in features:
            return int(len(features[key]))
    raise ValueError("Cannot infer target length from features")
