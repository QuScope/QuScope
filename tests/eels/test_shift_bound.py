"""Adversarial checks for the scalar resolvent leakage bound."""

import numpy as np
import pytest
from scipy.special import voigt_profile

from quscope.eels.experimental.leakage import omitted_shift_bound


@pytest.mark.parametrize("d", [-0.37, 0.11])
@pytest.mark.parametrize("sigma", [0.0, 0.019, 0.12])
def test_resolvent_bound_and_convolution(d, sigma):
    rng = np.random.default_rng(64)
    a = rng.normal(size=(6, 6)) * 0.14
    a = a + a.T
    ids = [2, 5]
    grid = np.linspace(-0.7, 0.8, 80)
    eta = 0.11
    y, b = omitted_shift_bound(
        a, ids, d, grid, hwhm_ev=eta, resolution_ev=np.sqrt(8 * np.log(2)) * sigma
    )
    h = a.copy()
    h[ids, ids] += d

    def exact(h):
        levels, u = np.linalg.eigh(h)
        return voigt_profile(grid[:, None] - levels, sigma, eta) @ (u[0] ** 2)

    np.testing.assert_allclose(y, exact(a), atol=1.0e-12)
    assert np.all(abs(exact(h) - y) <= b + 1.0e-12)
    # Numerically integrate the norm separately, without partial fractions.
    x = np.linspace(-1, 1, 2001) if sigma else np.zeros(1)
    w = np.exp(-0.5 * (x / sigma) ** 2) if sigma else np.ones(1)
    g = np.linalg.inv((grid[17] + x[:, None, None] + 1j * eta) * np.eye(6) - a)
    leakage = np.average(np.sum(abs(g[:, ids, 0]) ** 2, axis=-1), weights=w)
    assert b[17] == pytest.approx(
        abs(d) * (1 + abs(d) / eta) * leakage / np.pi, rel=1e-9
    )


def test_uncoupled_omitted_states_have_zero_bound():
    y, b = omitted_shift_bound(
        np.eye(3), [1, 2], 1.0, [1.0, 2.0], hwhm_ev=0.1, resolution_ev=0.07
    )
    np.testing.assert_allclose(b, 0.0, atol=1.0e-12)
    with pytest.raises(ValueError):
        omitted_shift_bound(np.eye(2), [1], 1.0, [1.0], hwhm_ev=0)
