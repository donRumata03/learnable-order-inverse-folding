import importlib.util

import numpy as np
import pytest

torch_available = importlib.util.find_spec("torch") is not None


@pytest.mark.skipif(not torch_available, reason="PyTorch is not installed")
def test_loarm_policy_distribution_valid():
    from order_learning.orders.loarm_policy import OrderPolicy, policy_distribution

    features = {
        "coords_ca": np.asarray([[i, 0.0, 0.0] for i in range(5)], dtype=np.float32),
        "contact_adj": np.zeros((5, 5), dtype=np.float32),
        "contact_degree": np.ones(5, dtype=np.float32),
        "weighted_degree": np.ones(5, dtype=np.float32),
        "burial": np.linspace(0, 1, 5, dtype=np.float32),
        "entropy": np.linspace(1, 0, 5, dtype=np.float32),
        "pmax": np.ones(5, dtype=np.float32) * 0.5,
        "margin": np.ones(5, dtype=np.float32) * 0.1,
        "terminal_dist": np.zeros(5, dtype=np.float32),
        "ss3": np.column_stack([np.ones(5), np.zeros(5), np.zeros(5)]).astype(np.float32),
    }
    selected = np.asarray([True, False, False, False, False])
    probs = policy_distribution(OrderPolicy(), features, selected)
    assert np.isclose(probs.sum(), 1.0)
    assert probs[0] == 0.0
    assert np.all(probs[1:] >= 0.0)


@pytest.mark.skipif(not torch_available, reason="PyTorch is not installed")
def test_loarm_linear_imitation_runs():
    from order_learning.orders.loarm_policy import CachedOrderFeatures, OrderPolicy, TrainConfig, sample_order, train_imitation

    features = {
        "coords_ca": np.asarray([[i, 0.0, 0.0] for i in range(6)], dtype=np.float32),
        "contact_adj": np.eye(6, k=1, dtype=np.float32) + np.eye(6, k=-1, dtype=np.float32),
        "contact_degree": np.asarray([1, 2, 2, 2, 2, 1], dtype=np.float32),
        "weighted_degree": np.asarray([1, 2, 2, 2, 2, 1], dtype=np.float32),
        "burial": np.linspace(0, 1, 6, dtype=np.float32),
        "entropy": np.linspace(1, 0, 6, dtype=np.float32),
        "pmax": np.linspace(0.2, 0.8, 6, dtype=np.float32),
        "margin": np.linspace(0.0, 0.5, 6, dtype=np.float32),
        "terminal_dist": np.zeros(6, dtype=np.float32),
        "ss3": np.column_stack([np.ones(6), np.zeros(6), np.zeros(6)]).astype(np.float32),
    }
    target = {"features": features, "design_mask": np.ones(6, dtype=bool)}
    teacher = np.asarray([5, 4, 3, 2, 1, 0], dtype=np.int64)
    policy = OrderPolicy(hidden_dim=0)
    history = train_imitation(
        policy,
        [target],
        lambda _target: teacher,
        TrainConfig(epochs=2, lr=0.05, cache_features=True),
    )
    order, _logp, _entropy = sample_order(policy, target["_loarm_cached_features"], greedy=True)
    assert len(history) == 2
    assert sorted(order.tolist()) == list(range(6))
    assert isinstance(target["_loarm_cached_features"], CachedOrderFeatures)
