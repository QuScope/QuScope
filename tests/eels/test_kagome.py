"""Circuit, geometry, filter and shot accounting checks for the magnetic star."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

from quscope.eels.experimental.hall_surface import surface_losses
from quscope.eels.experimental.kagome import (
    BONDS,
    KagomeDrive,
    band_allocation,
    circular_response,
    directional_bands,
    effective_hall,
    kick_columns,
    loss_pair,
    magnetic_hopping,
    orbit_coefficients,
    orbit_matrix,
    side_probes,
    star_sites,
    unrestricted_bands,
)


def test_orbital_circuit_and_number():
    model = KagomeDrive(np.pi / 4, 0)
    x = star_sites()
    h = magnetic_hopping(model.flux)
    assert len(BONDS) == 18
    np.testing.assert_allclose([np.linalg.norm(x[i] - x[j]) for i, j in BONDS], 1.0)
    np.testing.assert_allclose(h, h.T.conj())
    words = np.arange(4096)
    bits = (words[:, None] >> np.arange(12)) & 1
    allowed = words[bits.sum(1) == 4]
    sites = bits[allowed].nonzero()[1].reshape(-1, 4)
    v = np.linalg.eigh(h)[1][:, :4]
    exact = np.linalg.det(v[sites])
    sim = Statevector(model.prepare()).data
    assert abs(exact.conj() @ sim[allowed]) ** 2 == pytest.approx(1)
    assert np.sum(abs(sim) ** 2) == pytest.approx(1)
    # Verify the complete two-body step on an arbitrary occupation including wrap bonds.
    initial = 0b100001001001
    source = np.flatnonzero(bits[initial])
    one = expm(-1j * 0.1 * h)
    amp = np.linalg.det(one[sites[:, :, None], source[None, None, :]])
    pairs = sum(bits[:, a] * bits[:, b] for a, b in BONDS)
    amp *= np.exp(-0.1j * (pairs[initial] + pairs[allowed]))
    full = KagomeDrive(np.pi / 4, 2)
    final = Statevector.from_int(initial, 2**12).evolve(full.evolution(1))
    np.testing.assert_allclose(final.data[allowed], amp, atol=1e-12)
    assert full.sources == (0, 6)
    assert full.circuit(0, 1, 1).num_clbits == 12
    assert len(KagomeDrive(0.6, 1, potential=tuple(np.eye(12)[6])).sources) == 12


def test_signed_kicks_both_layouts():
    zero = {"0" * 12: 5}
    pair = [{"0" * 11 + "1": 8}, zero]
    for n in (2, 12):
        c, shots = kick_columns(pair * n)
        assert shots.shape == (n, 2) and shots.sum() == 13 * n
        np.testing.assert_allclose(c[:, 0], 0.5)
        assert not np.any(c[:, 1:])
    rng = np.random.default_rng(8)
    x = rng.normal(size=(10, 2, 12))
    matrix = orbit_matrix(x)
    f = side_probes([0.01, 0.4, 1.15])
    expected = np.einsum("qi,tij,qj->qt", f.conj(), matrix, f)
    actual = np.einsum("qoi,toi->qt", orbit_coefficients(f), x)
    np.testing.assert_allclose(actual, expected, atol=2e-14)
    np.testing.assert_allclose(f.sum(1), 0, atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(f, axis=1), 1)


def test_direction_and_integral():
    t = np.linspace(0, 4, 21)
    q = np.array([0.01, 0.4, 1.2])
    f = side_probes(q)
    c = np.random.default_rng(5).normal(size=(len(t), 2, 12))
    c[0] = 0.0
    e = np.linspace(0.5, 1.1, 1201)
    curves = loss_pair(c, f, t, e, 0.15)
    opposite = loss_pair(c, side_probes(q, face=-1), t, e, 0.15)
    np.testing.assert_allclose(curves, opposite[::-1], atol=1e-12)
    a, b = loss_pair(c, side_probes(q, face=0), t, e, 0.15)
    np.testing.assert_allclose(a, b, atol=1e-12)
    bands = [[0.5, 1.1]]
    n = np.full((len(t), 2, 2), 5000)
    stats = directional_bands(c, n, f, t, bands, 0.15, particles=4)
    np.testing.assert_allclose(
        stats.difference[:, 0], np.trapezoid(curves[0] - curves[1], e), atol=2e-7
    )
    np.testing.assert_allclose(
        stats.difference, unrestricted_bands(orbit_matrix(c), f, t, bands, 0.15)
    )
    twice = directional_bands(c, n * 4, f, t, bands, 0.15, particles=4)
    np.testing.assert_allclose(twice.radius * 2, stats.radius)
    assert np.all(stats.radius <= directional_bands(c, n, f, t, bands, 0.15).radius + 1e-12)
    plan = band_allocation(f, t, bands, 0.15, n.sum(), particles=4)
    assert plan.sum() == n.sum() and plan.min() > 0
    assert np.linalg.norm(
        directional_bands(c, plan, f, t, bands, 0.15, particles=4).radius
    ) < np.linalg.norm(stats.radius)


def test_dipole_limit():
    t = np.arange(25) * 0.2
    c = np.random.default_rng(52).normal(size=(len(t), 2, 12))
    e = np.linspace(0.5, 2, 24)
    circ = circular_response(c, t, e, 0.25)
    direct = np.array(loss_pair(c, side_probes([1e-6]), t, e, 0.25))[:, 0]
    np.testing.assert_allclose(-circ.imag / np.pi, direct, atol=1e-10)
    resp = np.array([[0.1 - 0.3j, 0.5 + 0.2j], [0.5 - 0.1j, 0.1 - 0.3j]])
    eps, g, valid = effective_hall(resp, scale=2)
    np.testing.assert_array_equal(valid, [True, False])
    np.testing.assert_allclose(
        surface_losses(eps[valid], g[valid]), -(1 / (2 - 2 * resp[:, valid])).imag
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda: KagomeDrive(0, 1),
        lambda: KagomeDrive(np.pi / 4, -1),
        lambda: KagomeDrive(np.pi / 4, 1, ramp_steps=0),
        lambda: KagomeDrive(0.4, 1, potential=[1, 2]),
        lambda: KagomeDrive(0.4, 1, particles=True),
        lambda: KagomeDrive(0.4, 1).circuit(12, 1, 1),
        lambda: kick_columns([{"0": 3}] * 4),
        lambda: kick_columns([{"0" * 12: -1}] * 4),
        lambda: kick_columns([{}] * 4),
        lambda: kick_columns([{}] * 2),
        lambda: side_probes([0]),
        lambda: side_probes([0.3], face=4),
        lambda: band_allocation(side_probes([0.3]), [0, 1, 2], [[0, 1]], 0.2, 2),
        lambda: directional_bands(
            np.zeros((2, 2, 12)), np.ones((2, 2, 2), int), side_probes([0.3]), [0, 1], [[1, 0]], 0.2
        ),
        lambda: orbit_matrix(np.zeros((2, 3))),
        lambda: effective_hall([[0, 1]], scale=1),
    ],
)
def test_invalid(call):
    with pytest.raises(ValueError):
        call()
