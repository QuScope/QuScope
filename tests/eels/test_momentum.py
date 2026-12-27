"""Finite spatial support and simultaneous uncertainty for all-zero measurements."""

import numpy as np
import pytest

from quscope.eels.experimental.momentum import momentum_rule


def synthetic(q, length, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(length, 8))
    x = np.exp(1j * np.outer(q, np.arange(length))) @ a
    w = (abs(x) ** 2).sum(axis=1)
    phase = np.exp(-1j * rng.normal(size=(8, 2)))
    return w, abs((abs(x) ** 2 @ phase) / w[:, None]) ** 2


@pytest.mark.parametrize("length", [2, 3, 5])
def test_reciprocal_recovery(length):
    q = np.linspace(0, np.pi, 173)
    nodes = np.linspace(0, np.pi, 2 * length - 1)
    data = [synthetic(nodes, length, b) for b in (12, 13)]
    w, p = map(np.stack, zip(*data, strict=True))
    rule = momentum_rule(length, q, w)
    actual = rule.interpolate(p)
    for i, b in enumerate((12, 13)):
        weight, exact = synthetic(q, length, b)
        np.testing.assert_allclose(rule.weights[i], weight, atol=2e-12)
        np.testing.assert_allclose(actual[i], exact, atol=2e-12)
    # Dividing by a different common normalization at each temperature is harmless.
    scaled = momentum_rule(length, q, w * np.array([[0.7], [1.9]]))
    np.testing.assert_allclose(actual, scaled.interpolate(p), atol=2e-12)


def test_hits_and_radii():
    q = np.linspace(0, np.pi, 5)
    rule = momentum_rule(3, q, np.ones((2, 5)))
    x = np.tile(np.array([[[100, 400]], [[300, 300]]]), (1, 5, 1))
    check = rule.estimate(x, 1000, alpha=0.05, families=3)
    np.testing.assert_allclose(check.radii, np.sqrt(np.log(2 * 30 / 0.05) / 1000))
    np.testing.assert_allclose(check.changes, np.tile([0.2, -0.1], (5, 1)))
    assert check.crossing.all()
    assert not rule.estimate(x, 1000, tolerance=0.08).crossing.any()
    with pytest.raises(ValueError):
        rule.estimate(x, 100)


def test_symmetry_validation_and_zero_at_unsampled_momentum():
    q = np.array([0.37])
    nodes = np.linspace(0, np.pi, 5)
    with pytest.raises(ValueError, match="support"):
        momentum_rule(3, q, np.tile(2 + np.cos(3 * nodes), (2, 1)))
    w = (np.cos(nodes) - np.cos(q[0])) ** 2
    with pytest.raises(ValueError, match="Unresolved"):
        momentum_rule(3, q, np.tile(w, (2, 1)))
    with pytest.raises(ValueError):
        momentum_rule(3, [4], np.ones((2, 5)))
