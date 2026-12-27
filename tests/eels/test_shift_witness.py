"""Independent checks for bounded witnesses and shared finite-band records."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from scipy.stats import norm

from quscope.eels.experimental.band_records import band_circuit, shifted_records
from quscope.eels.experimental.shift_witness import (
    fit_shift_witness,
    harmonics,
    ratio_limit,
    shifted_band,
)


def test_fractional_shift_and_mixture_cannot_pass():
    rng = np.random.default_rng(443)
    x = rng.uniform(size=18)
    raw = np.lib.stride_tricks.sliding_window_view(x, 12)
    s = shifted_band(x, 3)
    b = 0.3 * raw[4] + 0.7 * raw[5]
    b /= b.sum()
    phi = np.outer(np.arange(12), [0.28, 0.74])
    witness = fit_shift_witness(s, b, phi)
    assert abs(witness.training_margin) < 1e-8
    assert witness.separation(s, b) < 1e-9
    h = fit_shift_witness(s, np.eye(12)[1], phi)
    for _ in range(10):
        r = rng.dirichlet(np.ones(len(s)))
        assert h.separation(s, r @ s) < 1e-11


def test_bound_below_tv_and_rigid_shift_rejected_only_outside_support():
    x = np.eye(14)[7]
    band = shifted_band(x, 2)
    y = np.eye(10)[0]
    w = fit_shift_witness(band, y, np.outer(np.arange(10), [0.31, 0.93]))
    assert 0 < w.training_margin <= 1 + 1e-10
    assert np.allclose(w.training_margin, w.separation(band, y))
    assert w.values.min() >= -1e-11 and w.values.max() <= 1 + 1e-11
    assert w.separation(band, 0.8 * band[2] + 0.2 * y) <= 0.2 + 1e-11
    with pytest.raises(ValueError):
        fit_shift_witness(band, y, np.zeros((10, 1)))
    with pytest.raises(ValueError):
        shifted_band(np.zeros(5), 1)
    with pytest.raises(ValueError):
        shifted_band(np.arange(4), 2)


def test_one_sided_gaussian_ratio():
    n = np.array([0.6, 0.7])
    m = np.array([1, 1.0])
    noise = np.array([[0.01, 0.02], [0.01, 0.01]])
    lower = ratio_limit(n, m, noise, np.zeros_like(noise), tail=0.005)
    np.testing.assert_allclose(lower, n - norm.isf(0.005) * np.linalg.norm(noise, axis=1))
    for upper in (True, False):
        u = ratio_limit(n, m, noise * n[:, None], noise, tail=0.005, upper=upper)
        np.testing.assert_allclose(u, n, atol=1e-12)
        loose = ratio_limit(n, m, noise, noise * 100, tail=0.005, upper=upper)
        assert np.all(loose == float(upper))


@pytest.mark.parametrize("margin", [0, 1, 3])
def test_complex_rotation_for_all_crops(margin):
    n = 12
    step = np.array([0.117, 0.351])
    p = np.arange(1, n + 2 * margin + 1, dtype=float)
    p /= p.sum()
    tables = []
    for k in range(4):
        theta = step[k // 2]
        qc = band_circuit(p, (0.5 - margin) * theta, theta, sine=bool(k % 2), measure=False)
        prob = Statevector.from_instruction(qc).probabilities().reshape(2, -1)
        assert prob[:, len(p) :].sum() < 1e-15
        tables.append(np.rint(1e12 * prob[:, : len(p)]).astype(int))
    record = shifted_records(tables, margin, step)
    c = np.array([0.34, -0.2, 0.64, -0.13, 0.45])
    value, v, _ = record.evaluate(c)
    expected = shifted_band(p, margin) @ harmonics(np.outer(np.arange(n) + 0.5, step)) @ c
    np.testing.assert_allclose(value, expected, rtol=0, atol=4e-10)
    assert (v > 0).all()
    with pytest.raises(ValueError):
        shifted_records(np.zeros_like(tables), margin, step)
    with pytest.raises(ValueError):
        shifted_records(tables, margin, [0.117])


def test_input_validation():
    with pytest.raises(ValueError):
        band_circuit([-0.1, 1], 0.0, 0.65)
    with pytest.raises(ValueError):
        ratio_limit([1], [2], [[0]], [[0]], tail=0.55)
    with pytest.raises(ValueError):
        fit_shift_witness([[0.2, 0.1]], [0.3, 0.7], [[0.2], [0.1]])
