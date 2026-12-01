"""特征工具测试：L2 归一化与元数据 sidecar。"""

import json

import numpy as np

from rdss.features import l2_normalize, save_features


def test_l2_normalize_shape_dtype_and_nan() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(64, 768)).astype(np.float32)

    normalized = l2_normalize(features)

    assert normalized.shape == (64, 768)
    assert normalized.dtype == np.float32
    assert not np.isnan(normalized).any()
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), 1.0, atol=1e-5)


def test_l2_normalize_keeps_zero_rows_finite() -> None:
    features = np.zeros((3, 8), dtype=np.float32)

    normalized = l2_normalize(features)

    assert np.isfinite(normalized).all()


def test_save_features_records_l2_flag(tmp_path) -> None:
    features = np.ones((5, 768), dtype=np.float32)
    path = tmp_path / "cifar10_clip_vit_b32_l2.npy"

    save_features(path, features, l2_normalized=True)

    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["l2_normalized"] is True
    assert metadata["shape"] == [5, 768]
    assert metadata["dtype"] == "float32"
