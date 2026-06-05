from pathlib import Path

import numpy as np

from order_learning.features.cache_features import cache_target, load_cached_features
from order_learning.features.extract_static_features import build_target_features


def test_feature_extraction_toy_pdb():
    features = build_target_features("order_learning/data/toy_helix.pdb", "A", "ACDEFGHI")
    assert features["coords_ca"].shape == (8, 3)
    assert features["contact_adj"].shape == (8, 8)
    assert features["static_features"].shape[0] == 8
    assert np.isfinite(features["static_features"]).all()


def test_cache_pipeline(tmp_path: Path):
    target = {
        "target_id": "toy",
        "pdb_path": "order_learning/data/toy_helix.pdb",
        "chain_id": "A",
        "native_seq": "ACDEFGHI",
        "split": "debug",
    }
    path = cache_target(target, tmp_path)
    loaded = load_cached_features(tmp_path, "toy")
    assert path.exists()
    assert loaded["coords_ca"].shape == (8, 3)
    assert loaded["native_seq"] == "ACDEFGHI"
