import numpy as np

from order_learning.orders.heuristics import ORDER_NAMES, make_order
from order_learning.orders.weighted_greedy import FEATURE_NAMES, dynamic_values, weighted_greedy_order, zscore


def toy_features():
    coords = np.asarray([[i, 0.0, 0.0] for i in range(6)], dtype=np.float32)
    contact_adj = np.zeros((6, 6), dtype=np.float32)
    for i in range(5):
        contact_adj[i, i + 1] = 1.0
        contact_adj[i + 1, i] = 1.0
    return {
        "coords_ca": coords,
        "contact_adj": contact_adj,
        "contact_degree": contact_adj.sum(axis=1),
        "weighted_degree": contact_adj.sum(axis=1),
        "burial": np.asarray([0.2, 0.8, 0.5, 0.7, 0.1, 0.3], dtype=np.float32),
        "rsa": np.asarray([0.8, 0.2, 0.5, 0.3, 0.9, 0.7], dtype=np.float32),
        "entropy": np.asarray([2.0, 0.5, 1.5, 0.2, 1.0, 2.5], dtype=np.float32),
        "pmax": np.asarray([0.3, 0.8, 0.4, 0.9, 0.5, 0.2], dtype=np.float32),
        "margin": np.asarray([0.1, 0.5, 0.2, 0.6, 0.3, 0.05], dtype=np.float32),
        "terminal_dist": np.asarray([0.0, 0.16, 0.33, 0.33, 0.16, 0.0], dtype=np.float32),
        "ss3": np.asarray(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1], [0, 1, 0]],
            dtype=np.float32,
        ),
    }


def test_orders_include_each_designable_residue_once():
    features = toy_features()
    mask = np.asarray([True, False, True, True, False, True])
    expected = set(np.flatnonzero(mask))
    for name in ORDER_NAMES:
        order = make_order(name, features, design_mask=mask, seed=7)
        assert len(order) == int(mask.sum())
        assert set(order.tolist()) == expected
        assert len(np.unique(order)) == len(order)


def test_frontier_features_update():
    features = toy_features()
    selected = np.asarray([True, False, False, False, False, False])
    dyn = dynamic_values(features, selected)
    assert dyn["frontier_count"][1] == 1.0
    assert dyn["frontier_count"][3] == 0.0


def test_zscore_no_nans_for_constant_or_nan_inputs():
    values = np.asarray([1.0, 1.0, np.nan, 1.0], dtype=np.float32)
    out = zscore(values)
    assert np.isfinite(out).all()
    assert np.allclose(out, 0.0)


def test_weighted_greedy_deterministic():
    features = toy_features()
    weights = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    weights[FEATURE_NAMES.index("contact_degree")] = 1.0
    first = weighted_greedy_order(features, weights, seed=1)
    second = weighted_greedy_order(features, weights, seed=99)
    assert np.array_equal(first, second)
