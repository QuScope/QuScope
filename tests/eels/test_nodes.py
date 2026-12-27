"""Custom momentum nodes, the reciprocity check and the ladder examples."""

import sys
from pathlib import Path

import numpy as np
import pytest

from quscope.eels.experimental import momentum_rule, node_design, reciprocity_margin

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _even_model(length, q, seed):
    """Weights and squared returns of a random real probe with a symmetric kernel."""
    rng = np.random.default_rng(seed)
    phase = np.exp(1j * np.outer(q, np.arange(length)))
    weights, returns = [], []
    for _ in range(2):
        a = rng.normal(size=(length, 6))
        k = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        kernel = a @ (k + k.T) @ a.T
        w = np.sum((phase.conj() @ (a @ a.T)) * phase, axis=1).real
        weights.append(w)
        returns.append(abs(np.sum((phase.conj() @ kernel) * phase, axis=1)) ** 2 / w**2)
    return np.array(weights), np.array(returns)[..., None]


def test_default_nodes_reproduce_momentum_rule():
    grid = np.linspace(0, np.pi, 41)
    for length in (2, 3, 5):
        default = np.linspace(0, np.pi, 2 * length - 1)
        w, _ = _even_model(length, default, length)
        rule = momentum_rule(length, grid, w)
        design = node_design(length, grid, w, np.cos(default))
        np.testing.assert_allclose(
            design.rule.coefficients, rule.coefficients, atol=1e-11
        )
        np.testing.assert_allclose(design.rule.weights, rule.weights, atol=1e-12)
        assert 1 <= design.condition < 20


def test_custom_nodes_interpolate_exactly_and_report_sensitivity():
    grid = np.linspace(0, np.pi, 61)
    nodes = np.array([0.1, 0.9, 1.4, 2.2, 3.0])
    w, r = _even_model(3, nodes, 11)
    target_w, target_r = _even_model(3, grid, 11)
    design = node_design(3, grid, w, np.cos(nodes))
    np.testing.assert_allclose(design.rule.weights, target_w, atol=1e-10)
    np.testing.assert_allclose(design.rule.interpolate(r), target_r, atol=1e-9)
    assert design.amplification.shape == (2, 61)
    # Counts flow through the same estimator as the default rule.
    hits = np.rint(np.clip(r, 0, 1) * 100000).astype(int)
    assert design.rule.estimate(hits, 100000).changes.shape == (61, 1)
    # Crowding the nodes costs conditioning and amplifies node errors.
    crowded = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    w2, _ = _even_model(3, crowded, 11)
    worse = node_design(3, grid, w2, np.cos(crowded), max_condition=1e12)
    assert worse.condition > 100 * design.condition
    assert worse.amplification.max() > 100 * design.amplification.max()
    with pytest.raises(ValueError, match="ill conditioned"):
        node_design(3, grid, w2, np.cos(crowded), max_condition=1e3)


def test_node_design_validation():
    grid = np.linspace(0, np.pi, 5)
    ones = np.ones((2, 5))
    x = np.cos(np.linspace(0, np.pi, 5))
    for bad in (x[::-1], x[:4], np.r_[x[:4], x[3]], 1.2 * x):
        with pytest.raises(ValueError, match="strictly decreasing cosines"):
            node_design(3, grid, ones, bad)
    with pytest.raises(ValueError, match="positive weights"):
        node_design(3, grid, 0 * ones, x)
    with pytest.raises(ValueError, match="finite reciprocal support"):
        node_design(3, grid, 2 + np.cos(4 * np.arccos(x)) * ones, x)
    with pytest.raises(ValueError, match="momenta"):
        node_design(3, [4.0], ones, x)


def test_reciprocity_margin():
    forward = np.array([[5000, 2000], [7000, 100]])
    assert reciprocity_margin(forward, forward + 30, 10000) > 0
    assert reciprocity_margin(forward, forward + [[0, 600], [0, 0]], 10000) < 0
    with pytest.raises(ValueError):
        reciprocity_margin(forward, forward[:1], 10000)
    with pytest.raises(ValueError):
        reciprocity_margin(forward, forward, 6000)


def test_ladder_examples_at_reduced_filter_degree(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    for name in ("eels_ladder", "eels_ramsey"):
        sys.modules.pop(name, None)
    import eels_ladder
    import eels_ramsey

    result, truth = eels_ladder.main(["--degree", "64"])
    assert "Interpolation error without shot noise" in capsys.readouterr().out
    assert np.all(abs(result.changes - truth) <= result.radii)
    change, low, high, reduced, _ = eels_ramsey.main(["--degree", "64"])
    # The interval covers sampling and calibration around the reduced model.
    assert np.all((low <= reduced) & (reduced <= high))
    assert "846 one-qubit settings" in capsys.readouterr().out
    assert np.isfinite(change).all()
