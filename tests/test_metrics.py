import numpy as np

from order_learning.evaluation.cheap_metrics import group_sequence_metrics, order_diagnostics, recovery_by_regions, sequence_recovery


def test_recovery_and_diversity_metrics():
    assert sequence_recovery("ACDE", "ACDF") == 0.75
    group = group_sequence_metrics(["AAAA", "AAAT", "TTTT"], native_seq="AAAA")
    assert 0.0 <= group["unique_sequence_fraction"] <= 1.0
    assert group["mean_pairwise_hamming"] > 0.0


def test_region_and_order_metrics():
    features = {
        "rsa": np.asarray([0.1, 0.6, 0.4, 0.8], dtype=np.float32),
        "contact_degree": np.asarray([4, 1, 3, 0], dtype=np.float32),
        "entropy": np.asarray([0.2, 1.0, 0.5, 1.5], dtype=np.float32),
        "ss3": np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=np.float32),
        "contact_adj": np.asarray(
            [[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0]],
            dtype=np.float32,
        ),
    }
    regions = recovery_by_regions("ACDE", "ACDF", features)
    assert regions["recovery"] == 0.75
    diag = order_diagnostics(np.asarray([0, 2, 1, 3]), features)
    assert "spearman_rank_rsa" in diag
    assert diag["frontier_connectivity_auc"] >= 0.0
