from pathlib import Path

import numpy as np

from order_learning.features.cache_features import cache_target, load_cached_features
from order_learning.features.extract_static_features import build_target_features
from order_learning.scripts.prepare_cath_targets import filter_complete_backbone, write_single_chain_pdb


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


def test_cath_jsonl_pdb_conversion_filters_missing_backbone(tmp_path: Path):
    seq = "ACD"
    coords = {
        "N": [[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [2.0, 0.0, 0.0]],
        "CA": [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0]],
        "C": [[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 0.0]],
        "O": [[0.0, 3.0, 0.0], [1.0, 3.0, 0.0], [2.0, 3.0, 0.0]],
    }
    kept_seq, kept_coords = filter_complete_backbone(seq, coords)
    pdb_path = tmp_path / "toy_cath.pdb"
    write_single_chain_pdb(pdb_path, kept_seq, kept_coords)

    features = build_target_features(pdb_path, "A", kept_seq)
    assert kept_seq == "AD"
    assert features["coords_ca"].shape == (2, 3)
    assert features["native_seq"] == "AD"
