"""One-register circuits, grouping invariants, and weighted shot bounds."""

from itertools import combinations

import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

from quscope.eels.experimental.momentum import momentum_rule
from quscope.eels.experimental.single_register import (
    coherent_return,
    interference_plan,
    interference_scan,
    project_commutator,
)


def zero(circuit):
    return abs(Statevector.from_instruction(circuit)[0]) ** 2


def test_commutator_projection_and_deflation():
    h = np.array([[1, 1, 0], [1, 0, 0.25], [0, 0.25, -2.0]])
    b = np.arange(18, dtype=float).reshape(2, 3, 3)
    probes = np.stack((b[0], b[1], b[1]))
    v = expm(-1j * 0.52 * h)
    projected = project_commutator(h, probes, 10)
    assert projected.dimensions[0] == 2 and projected.dimensions[-1] <= 9
    for q in (0.0, 0.236, 1.9, np.pi):
        x = np.einsum("i,ijk->jk", np.exp(1j * q * np.arange(3)), probes)
        raw = np.vdot(x, v @ x @ v.conj().T)
        w = projected.weights(q)
        assert w.sum() == pytest.approx(np.vdot(x, x).real)
        assert w @ np.exp(-0.52j * projected.energies) == pytest.approx(raw, rel=1e-11)
        np.testing.assert_allclose(w, projected.weights(-q), atol=1e-12)


def test_common_projection_obeys_five_point_rule_before_convergence():
    rng = np.random.default_rng(25)
    h = rng.normal(size=(6, 6))
    b = rng.normal(size=(3, 6, 6))
    proj = project_commutator(h + h.T, b, 2)
    q = np.linspace(0, np.pi, 101)
    w = proj.weights(q)
    anchor = w[::25].sum(axis=1)
    rule = momentum_rule(3, q, [anchor, anchor])
    probs = abs(w @ np.exp(-2j * proj.energies) / w.sum(axis=1)) ** 2
    p = probs[::25, None]
    np.testing.assert_allclose(rule.interpolate([p, p])[1, :, 0], probs, atol=1e-13)


@pytest.mark.parametrize("k", [2, 3, 5, 15])
def test_all_zero_matches_coherent_and_groups(k):
    rng = np.random.default_rng(k)
    e = rng.normal(size=k)
    p = rng.uniform(0.01, 1, size=k)
    if k == 3:
        p[:] = [0.34, 0.35, 0.31]
    t = 2.12
    ref = abs(p @ np.exp(-1j * t * e) / p.sum()) ** 2
    assert zero(coherent_return(e, p, t, measure=False)) == pytest.approx(ref, abs=2e-11)
    for use in (False, True):
        plan = interference_plan(p, 32768, triangles=use)
        assert plan.shots.sum() == 32768
        assert plan.shots.min() > 0
        loss = 0.0
        covered = []
        for g in plan.groups:
            covered.extend(combinations(g.modes, 2))
            circuit = g.circuit(g.phases(e, t), measure=False)
            assert circuit.count_ops().get("cx", 0) == 2 * (g.width - 1)
            loss += g.coefficient * (1 - zero(circuit))
        assert sorted(covered) == list(combinations(range(k), 2))
        assert 1 - loss == pytest.approx(ref, abs=1e-12)
        if k == 3 and use:
            assert len(plan.groups) == 1
    assert (
        interference_plan(p, 32768).coefficients.sum()
        <= interference_plan(p, 32768, triangles=False).coefficients.sum() + 1e-13
    )


def test_discarded_pairs_and_zero_weight():
    plan = interference_plan([1, 0, 1e-10], 300, discard=1e-8)
    assert not plan.groups and plan.estimate([]) == 1
    assert plan.discarded == pytest.approx(4e-10)
    assert plan.squared_range == 0
    with pytest.raises(ValueError):
        interference_plan([0, 0], 30)
    with pytest.raises(ValueError):
        interference_plan([1, 2, 3, 4], 1)
    with pytest.raises(ValueError):
        project_commutator(np.eye(2), np.zeros((3, 2, 2)), 1)
    with pytest.raises(ValueError):
        project_commutator([[0, 1], [2, 0]], np.ones((3, 2, 2)), 1)
    with pytest.raises(ValueError):
        coherent_return([0, 1], [1, -1], 3)


def test_propagated_ranges():
    rule = momentum_rule(3, np.linspace(0, np.pi, 5), np.ones((2, 5)))
    x = np.tile([[[0.2, 0.8]], [[0.5, 0.4]]], (1, 5, 1))
    a = interference_scan(rule, x, 1 / 10000, discarded=0.001, families=3)
    np.testing.assert_allclose(a.radii, np.sqrt(np.log(2 * 3 * 10 / 0.01) / 10000) + 0.002)
    assert a.crossing.all()
    assert not interference_scan(rule, x, 1 / 10000, tolerance=0.31).crossing.any()
    with pytest.raises(ValueError):
        interference_scan(rule, x, -1)
    with pytest.raises(ValueError):
        interference_plan([0.5, 0.5], 3).estimate([4])


def test_shared_ramsey_counts_have_common_affine_calibration():
    from quscope.eels.experimental.single_register import (
        calibrated_changes,
        ramsey_circuit,
        shared_ramsey,
    )

    q = np.linspace(0, np.pi, 21)
    w = np.array([[0.25, 0.75]] * 5)
    rule = momentum_rule(3, q, np.ones((2, 5)))
    p = shared_ramsey([0, np.pi], w, rule.coefficients[0], 100000)
    assert sum(p.shots) == 100000
    assert zero(ramsey_circuit(p.angles(1)[0], measure=False)) == pytest.approx(0.0, abs=1e-14)
    # Common channel p -> .10 + .85 p. Warm and cold swap at the two lags.
    hot = np.array([[95000, 10000]])
    cold = hot[:, ::-1]
    refs = np.array([[95000, 95000], [10000, 10000]])
    delta, lo, hi = calibrated_changes(p, p, hot, cold, refs, 100000)
    np.testing.assert_allclose(delta, np.tile([-0.75, 0.75], (len(q), 1)), atol=1e-13)
    assert (lo < delta).all() and (hi > delta).all()
    refs[:, 0] = 50000
    d, x, y = calibrated_changes(p, p, hot, cold, refs, 100000)
    assert np.isnan(d[:, 0]).all() and (x[:, 0] == -np.inf).all() and (y[:, 0] == np.inf).all()
    assert np.isfinite(d[:, 1]).all()


def test_ramsey_coefficients_exact_between_nodes():
    from quscope.eels.experimental.single_register import shared_ramsey

    nodes = np.linspace(0, np.pi, 5)
    q = np.linspace(0, np.pi, 61)
    e = np.array([0.14, 0.2, 0.74, 0.96, 1.12])
    v = np.arange(15).reshape(3, 5) / 10

    def weights(r):
        return abs(np.exp(1j * np.outer(r, range(3))) @ v) ** 2

    w = weights(nodes)
    rule = momentum_rule(3, q, [w.sum(1), w.sum(1)])
    plan = shared_ramsey(e, w, rule.coefficients[0], 30000)
    result = 1 - plan.coefficients @ np.sin(plan.angles(1.35) / 2) ** 2
    expected = abs(weights(q) @ np.exp(-1.35j * e) / weights(q).sum(1)) ** 2
    np.testing.assert_allclose(result, expected, atol=3e-13)
    with pytest.raises(ValueError):
        shared_ramsey(e, w, rule.coefficients[0], 1)


def test_independent_calibrations_and_focus():
    from quscope.eels.experimental.single_register import (
        local_changes,
        ramsey_circuit,
        shared_ramsey,
    )

    for angle in [0, np.pi / 3, np.pi, -3, 8]:
        qc = ramsey_circuit(angle, measure=False, native_basis=True)
        assert qc.depth() == 3
        assert zero(qc) == pytest.approx(np.cos(angle / 2) ** 2, abs=1e-14)
    # Probability p -> .10 + .80 p warm, .05 + .65 p cold.
    a = shared_ramsey([0, 1], np.ones((1, 2)), np.ones((2, 1)), 500000, focus=1, fraction=0.5)
    args = (a, a, np.array([[450000, 50000]]), np.array([[25000, 350000]]))
    ref = np.array([[450000, 50000], [350000, 25000]])
    d, lo, hi = local_changes(*args, ref, 500000)
    np.testing.assert_allclose(d, [[-1, 1], [-1, 1]], atol=1e-13)
    assert (lo < d).all() and (d < hi).all()
    d, lo, hi = local_changes(*args, ref * 0, 500000)
    assert np.isnan(d).all() and np.isneginf(lo).all() and np.isposinf(hi).all()
    with pytest.raises(ValueError):
        local_changes(*args, ref, 120)
    with pytest.raises(ValueError):
        shared_ramsey([0, 1], np.ones((1, 2)), np.ones((2, 1)), 10000, fraction=0.5)
    w = np.array([[1, 1, 0], [0, 1, 1]])
    g = shared_ramsey([1, 2, 3], w, np.eye(2), 10000, focus=1, fraction=0.5)
    assert g.shots.sum() == 10000 and g.shots[1] > g.shots[0] > 0


def test_shifted_counts_cancel_offsets_and_test_channel():
    from quscope.eels.experimental.single_register import (
        local_changes,
        ramsey_audit,
        shared_ramsey,
    )

    a = shared_ramsey([0, np.pi], np.ones((1, 2)), np.ones((2, 1)), 500000)
    ref = np.array([[450000, 50000], [350000, 25000]])
    warm = np.array([[450000, 50000]])
    cold = np.array([[25000, 350000]])
    # A common shift of the probabilities of a pair drops out of its difference.
    d, lo, hi = local_changes(
        a, a, warm + 1000, cold, ref, 500000, shifted_hits=(warm[:, ::-1] + 1000, cold[:, ::-1])
    )
    np.testing.assert_allclose(d, [[-1, 1], [-1, 1]], atol=1e-13)
    assert (lo < d).all() and (d < hi).all()

    def check(x):
        return ramsey_audit(a, [0, 1], x, x[:, ::-1], ref[0], 500000)

    assert min(check(warm)) > 0
    assert check(warm - 40000)[0] < 0
    assert check(np.array([[420000, 80000]]))[1] < 0
    assert np.isnan(ramsey_audit(a, [0.5], warm[:, :1], warm[:, 1:], ref[0], 500000)[1])
    with pytest.raises(ValueError):
        local_changes(a, a, warm, cold, ref, 500000, shifted_hits=(warm, -cold))


def test_contrast_bounds_over_entire_phase_range():
    from quscope.eels.experimental.single_register import ramsey_audit, shared_ramsey

    m = 1000000
    a = shared_ramsey([0, 1], np.ones((1, 2)), np.ones((2, 1)), m)
    t = np.array([0.49, 1.03, 2.23, -2.15, 7.33])
    p = np.rint(m * (0.5 + 0.45 * np.cos(t)))[None, :].astype(int)

    def margins(x):
        return ramsey_audit(a, t, x, m - x, [950000, 50000], m, cutoff=None)

    assert min(margins(p)) > 0
    assert margins(np.rint(0.88 * p + 0.06 * m).astype(int))[1] < 0
    assert margins(np.rint(1.1 * p - 0.05 * m).astype(int))[1] < 0
