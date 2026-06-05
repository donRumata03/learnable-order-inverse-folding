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
