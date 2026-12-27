"""Known lines, degeneracies, quadrature weights and held-out transfer."""

import numpy as np
import pytest

from quscope.eels.experimental import line_returns, split_return_change, transport_returns


def test_known_split_with_cross_term_and_order():
    t = np.arange(16, dtype=float)
    e = np.array([[6.4, 7.7], [6.6, 7.4]])
    p = np.array([[0.65, 0.35], [0.25, 0.75]])
    c = line_returns(e, p, t, 7.0)
    s, r = split_return_change(e, p, t, 7.0)
    np.testing.assert_allclose(s + r, c[1] - c[0], rtol=0, atol=1e-14)
    s2, r2 = split_return_change(e[::-1], p[::-1], t, 7.0)
    np.testing.assert_allclose([s2, r2], [-s, -r])
    assert abs(np.vdot(s, r).real) > 1e-3
    y = e.copy()
    y[1] = y[0]
    np.testing.assert_allclose(split_return_change(y, p, t, 7.0)[0], 0.0)


def test_positive_time_records_and_count_weights():
    t = np.arange(16, dtype=float)
    e = np.array([[6.4, 7.7], [6.6, 7.4]])
    p = np.array([[0.65, 0.35], [0.25, 0.75]])
    c = line_returns(e, p, t, 7.0)
    c[:, 0] = 0.0
    fit = transport_returns(
        [0, 2], e, c, t, [1, 0, 2], reference_ev=7.0, shots=np.arange(1, 16)[:, None]
    )
    np.testing.assert_allclose(fit.anchor_weights, p, atol=1e-13)
    np.testing.assert_allclose(
        fit.returns[0],
        line_returns(e.mean(0, keepdims=True), p.mean(0, keepdims=True), t, 7.0)[0],
        atol=1e-13,
    )
    np.testing.assert_allclose(fit.returns[:, 0], 1.0, atol=1e-13)
    assert fit.residual_rms.max() < 1e-13


def test_degenerate_labels_reproduce_anchors_and_bad_inputs_fail():
    t = np.arange(16, dtype=float)
    e = np.array([[6.4, 6.4], [6.6, 7.4]])
    p = np.array([[0.65, 0.35], [0.25, 0.75]])
    c = line_returns(e, p, t, 7.0)
    fit = transport_returns([0, 1], e, c, t, [0, 1], reference_ev=7.0)
    np.testing.assert_allclose(fit.returns, c, rtol=0, atol=1e-13)
    for q, target, shots in [
        ([1, 0], [0.2], 1),
        ([0, 1], [-1], 1),
        ([0, 1], [0.1], -1),
        ([0, 1], [0.1], 0.9),
    ]:
        with pytest.raises(ValueError):
            transport_returns(q, e, c, t, target, shots=shots)
    with pytest.raises(ValueError):
        line_returns(e, -p, t)
    with pytest.raises(ValueError):
        transport_returns([0, 1], e, c * np.nan, t, [0.5])
