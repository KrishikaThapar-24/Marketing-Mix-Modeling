import numpy as np
import pytest
from mmmlab.transforms import geometric_adstock, hill


def test_alpha_zero_is_identity():
    x = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(geometric_adstock(x, 0.0, 4), x)


def test_constant_series_is_preserved_after_warmup():
    out = geometric_adstock(np.full(30, 5.0), 0.6, 8)
    np.testing.assert_allclose(out[8:], 5.0)


def test_impulse_decays_geometrically():
    x = np.zeros(10); x[0] = 1.0
    out = geometric_adstock(x, 0.5, 3)
    w = 0.5 ** np.arange(4); w /= w.sum()
    np.testing.assert_allclose(out[:4], w)
    assert out[4:].sum() == 0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        geometric_adstock([1, -1], 0.5)
    with pytest.raises(ValueError):
        geometric_adstock([1, 1], 1.5)


def test_hill_half_at_ec_and_monotone():
    assert hill(10.0, ec=10.0) == pytest.approx(0.5)
    y = hill(np.linspace(0, 100, 50), ec=10, slope=2)
    assert (np.diff(y) >= 0).all() and y.max() < 1
