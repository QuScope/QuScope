"""Small-system checks for phase-sensitive density measurements."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from quscope.eels.experimental.cross_response import (
    kick_derivative,
    transverse_circuit,
    transverse_counts,
    transverse_detector,
)
from quscope.eels.experimental.directional import (
    circular_probe,
    directional_counts,
    directional_weights,
    site_kick_circuit,
)


def compact(f, u, t):
    result = 0.0
    for s in (1, -1):
        qc, w = circular_probe(f, u, t, s, measure=False)
        result += s * w * (2 * Statevector(qc).probabilities([0])[0] - 1)
    return result


@pytest.mark.parametrize("flux", [-1.2, 0, 0.9])
def test_free_particle_gap(flux):
    # In a uniform orbital each handed dipole creates one free excitation.
    c, s = np.cos(flux / 4), np.sin(flux / 4)
    t = 0.7
    expected = 0.5 * (np.cos(2 * (c - s) * t) - np.cos(2 * (c + s) * t))
    assert compact(flux, 0, t) == pytest.approx(expected, abs=2e-14)


def test_both_spin_and_single_spin_with_finite_timestep():
    f, t, u = 0.89, 0.73, 3.1

    def kick(spin, angles):
        out = []
        for theta in angles:
            qc = transverse_circuit(f, u, t, 12, "x", theta, spin=spin, measure=False)
            out.append(Statevector(qc).probabilities() @ transverse_detector("x"))
        return out

    signed = np.pi * np.array([0.5, -0.5])
    shifts = np.pi * np.array([0.25, -0.25, 0.75, -0.75])
    result = kick_derivative(kick("up", signed))
    assert result == pytest.approx(kick_derivative(kick("down", signed)), abs=1e-12)
    assert result == pytest.approx(
        kick_derivative(kick("both", shifts), collective=True), abs=1e-12
    )
    assert result == pytest.approx(compact(f, u, t), abs=0.002)
    assert abs(result - kick_derivative(kick("both", signed)) / 2) > 0.001


def test_exact_angular_derivative():
    def probe(t):
        return 0.1 + 0.2 * np.sin(t) - 0.3 * np.sin(2 * t) + 0.15 * np.cos(t)

    angles = np.pi * np.array([0.25, -0.25, 0.75, -0.75])
    assert kick_derivative(probe(angles), collective=True) == pytest.approx(-0.4)


def test_signed_records_and_family():
    counts = [{"1010": 1000}, {"0000": 500}, {"0000": 500}, {"0101": 1000}]
    est = transverse_counts(counts)
    assert est.antisymmetric == 2 and est.sign == 1
    assert transverse_counts(counts, family=6).radius > est.radius
    assert transverse_counts(counts, tolerance=2).sign == 0
    assert transverse_counts([counts[1], counts[0], counts[3], counts[2]]).antisymmetric == -2


def test_site_reconstruction_uses_every_shot():
    positions = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    q = np.pi * np.array([[0.5, 0], [-0.5, 0], [0, 0]])
    counts = [{"00100010": 20}, {"00010001": 20}] + [{"00010001": 17}] * 6
    assert np.allclose(directional_counts(counts, positions, q), [0.5, -0.5, 0])
    w = directional_weights(positions, q)
    assert np.allclose(w, -w.transpose(0, 2, 1))


def test_wrap_parity_and_number_conservation():
    # A spin register with two fermions picks up a minus sign on the wrap
    # bond. At infinitesimal time its directed hopping has the opposite phase.
    qc = QuantumCircuit(8)
    qc.x([1, 3, 4, 6])
    t = 1e-6
    out = site_kick_circuit(qc, np.zeros(4), 1.2, 4, t, 1, 0, 1, 2, measure=False)
    psi = Statevector(out).data
    assert psi[0b01010011] / t == pytest.approx(-1j * np.exp(0.3j), abs=1e-5)
    assert sum(
        p
        for i, p in enumerate(abs(psi) ** 2)
        if (i >> 4).bit_count() == 2 and (i % 16).bit_count() == 2
    ) == pytest.approx(1)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        transverse_counts([{"0000": 0}] * 4)
    with pytest.raises(ValueError):
        transverse_counts([{"100X": 3}] * 4)
    with pytest.raises(ValueError):
        transverse_circuit(0, 4, 0.5, 0, "x", np.pi)
    with pytest.raises(ValueError):
        circular_probe(np.pi, 0, 0.5, 1)
    with pytest.raises(ValueError):
        circular_probe(0.5, 4, 0.5, 0)
    with pytest.raises(ValueError):
        directional_counts([], [[0]], [[0]])
    with pytest.raises(ValueError):
        directional_weights([[0, 0]], [[np.inf, 0]])
    with pytest.raises(ValueError):
        site_kick_circuit(QuantumCircuit(8), np.zeros(4), 1.2, 4, 0.1, 2, 4, 1, 2)
