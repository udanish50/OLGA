import numpy as np
from olga_xai import OLGA, olga_attributions
from olga_xai.metrics import sparsity


def test_linear_exactness():
    weights = np.array([1.5, -2.0, 0.25])
    f = lambda x: np.dot(weights, x) + 4
    attrs = olga_attributions(f, np.array([2.0, -1.0, 5.0]), 1e-5)
    assert np.allclose(attrs, weights, atol=1e-6)


def test_batch():
    e = OLGA(lambda x: float(x[0] ** 2 + x[1]), epsilon=1e-5)
    out = e.explain_batch(np.array([[1.0, 2.0], [2.0, 3.0]]))
    assert out.shape == (2, 2)
    assert np.allclose(out[:, 1], 1, atol=1e-5)


def test_sparsity():
    assert sparsity(np.array([0.0, 1.0, 1e-9])) > 0.6
