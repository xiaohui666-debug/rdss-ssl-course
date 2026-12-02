"""高斯核性质测试：对称、单位对角、正定与取值范围。"""

import numpy as np

from rdss.selectors import _gaussian_kernel


def _toy_points(samples: int = 24, dims: int = 8) -> np.ndarray:
    rng = np.random.default_rng(0)
    points = rng.normal(size=(samples, dims)).astype(np.float32)
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def test_kernel_symmetric_with_unit_diagonal() -> None:
    points = _toy_points()
    kernel = _gaussian_kernel(points, points, 0.5)

    assert kernel.shape == (points.shape[0], points.shape[0])
    np.testing.assert_allclose(np.diag(kernel), 1.0, atol=1e-6)
    np.testing.assert_allclose(kernel, kernel.T, atol=1e-6)


def test_kernel_positive_definite_and_bounded() -> None:
    points = _toy_points()
    kernel = _gaussian_kernel(points, points, 0.5).astype(np.float64)

    assert np.linalg.eigvalsh(kernel).min() > -1e-8
    assert (kernel > 0.0).all()
    assert (kernel <= 1.0 + 1e-6).all()
