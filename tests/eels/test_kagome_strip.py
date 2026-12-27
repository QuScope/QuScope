"""Strip geometries, signed phase gates and the randomized band estimator."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from quscope.eels.experimental.kagome import KagomeDrive, magnetic_hopping, side_probes
from quscope.eels.experimental.kagome_strip import StripDrive, ribbon, star_strip, strip_plan


def test_extension_keeps_the_star_and_every_illuminated_bond():
    for mirror in (True, False):
        g = star_strip(2, mirror=mirror)
        assert g.n == 24 and len(g.bonds) == 38
        h = g.hopping(0.71)
        np.testing.assert_allclose(h[:12, :12], magnetic_hopping(0.71))
        assert not np.any(h[:12, 12:][g.z[:12].real > 0])
        assert np.count_nonzero(h[:12, 12:]) == 3
        assert all(np.isclose(abs(g.z[i] - g.z[j]), 1.0) for i, j in g.bonds)
    np.testing.assert_allclose(star_strip().probe(1.2), side_probes([1.2])[0], atol=1e-12)


def test_strip_gate_convention_and_number():
    d = StripDrive(star_strip(), 0.81, 1.0, 4, 0.15, 2)
    z = KagomeDrive(0.81, 1.0, 4, 0.15, 2)
    a = Statevector(d.circuit(3, -1, 2, measure=False))
    assert a.equiv(Statevector(z.circuit(3, -1, 2, measure=False)))
    small = StripDrive(ribbon(1), 0.6, 1.2, 2, 0.05, 3)
    qc = small.circuit(3, 1, 2)
    assert qc.num_clbits == 6
    p = Statevector(qc.remove_final_measurements(inplace=False)).probabilities()
    assert p[[i.bit_count() != 2 for i in range(64)]].sum() < 1e-20


@pytest.mark.parametrize("length", [2, 3])
def test_periodic_reuse_matches_all_sources(length):
    g = ribbon(2, length, periodic=True)
    h = g.hopping(0.4)
    for s in g.shifts:
        np.testing.assert_allclose(h[np.ix_(s, s)], h)
    q = 2 * np.pi / g.circumference
    f = g.probe(q)
    np.testing.assert_allclose(f[g.shifts[1]], np.exp(2j * q) * f, atol=1e-12)
    args = g, q, np.arange(6) * 0.25, [0.8, 1.2], 0.16, g.n // 3
    full = strip_plan(*args)
    reduced = strip_plan(*args, translate=True)
    assert len(reduced.sources) == g.n // length
    r = np.random.default_rng(20).normal(size=(6, g.n, g.n))
    r = sum(r[:, s][:, :, s] for s in g.shifts)
    assert reduced.expected(r[:, reduced.sources]) == pytest.approx(full.expected(r))


def test_constant_source_and_detector_are_invisible_at_fixed_charge():
    g = star_strip(2)
    args = g, 1.2, np.arange(11) * 0.2, [0.9, 1.1], 0.16, 8
    c = strip_plan(*args, localized=False)
    s = strip_plan(*args)
    p = np.eye(g.n) - np.ones((g.n, g.n)) / g.n
    r = p @ np.random.default_rng(5).normal(size=(11, g.n, g.n)) @ p
    assert c.expected(r) == pytest.approx(s.expected(r))
    assert s.radius(1000) < c.radius(1000)
    assert s.radius(4000) == pytest.approx(s.radius(1000) / 2)


def test_unbiased_randomized_score_and_range_including_sign_draw():
    g = ribbon(1)
    plan = strip_plan(g, 1.2, np.arange(5) * 0.35, [0.9, 1.1], 0.16, 2)
    prob = plan.probabilities
    assert prob.sum() == pytest.approx(1)
    assert not prob[0].any()
    assert plan.schedule(500, np.random.default_rng(0)).sum() == 500
    x = np.zeros((*prob.shape, g.n), int)
    mean = 0.0
    for t, j, s in np.argwhere(prob > 0):
        n = np.zeros_like(prob, int)
        n[t, j, s] = 1
        x[t, j, s, [(t + j + s) % 6, (t + j + s + 2) % 6]] = 1
        score = plan.estimate(n, x * n[..., None])
        assert abs(score) <= plan.scale / 2 + 1e-13
        mean += prob[t, j, s] * score
    assert mean == pytest.approx(plan.expected((x[:, :, 0] - x[:, :, 1]) / 2))
    with pytest.raises(ValueError):
        plan.estimate(n, x * 0)


def test_invalid_symmetry_filling_and_clock():
    with pytest.raises(ValueError):
        ribbon(2, 1, periodic=True)
    with pytest.raises(ValueError):
        ribbon(1, 3, periodic=True).probe(1.2)
    with pytest.raises(ValueError):
        star_strip(-1)
    with pytest.raises(ValueError):
        StripDrive(star_strip(), 0.0, 0.3, 12)
    with pytest.raises(ValueError):
        StripDrive(star_strip(), 0.5, 0.3, 4, ramp_steps=0)
    with pytest.raises(ValueError):
        strip_plan(star_strip(), 1.2, [0, 1], [0.9, 1.1], 0.16, 4, translate=True)
    with pytest.raises(ValueError):
        strip_plan(star_strip(), 1.2, [0, 1, 3], [0.9, 1.1], 0.16, 4)
