"""The validation cases here use small sectors separate from the six-site study."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from scipy.linalg import expm

from quscope.eels.experimental.thermal import (
    HubbardLadder,
    LossBand,
    density_probe,
    gap_bound,
    return_amplitude,
    thermal_return_circuit,
    thermal_root,
)


def test_thermal_purification_and_energy_origin():
    h = np.array([[-1, 2], [2, 1.0]])
    g = thermal_root(h, 0.7)
    direct = expm(-0.7 * h)
    np.testing.assert_allclose(g @ g.T, direct / np.trace(direct), atol=3e-14)
    np.testing.assert_allclose(g, thermal_root(h + 1e4 * np.eye(2), 0.7), atol=3e-14)
    assert gap_bound(h) >= np.ptp(np.linalg.eigvalsh(h))


def test_positive_loss_filter_orientation_and_strength():
    # An off-diagonal transition is obtained from a diagonal density in a rotated basis.
    h = np.array([[0, -1.0], [-1.0, 0]])
    v = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    beta = 0.8
    a, weight = density_probe(
        h, thermal_root(h, beta), [1, -1], band=LossBand(0.3, 3, 0.4), beta=beta
    )
    np.testing.assert_allclose(v.T @ a @ v, [[0, 0], [1, 0]], atol=1e-7)
    assert weight == pytest.approx(np.tanh(beta), abs=2e-7)
    assert return_amplitude(a, expm(-0.4j * h)) == pytest.approx(np.exp(-0.8j))


def test_doubled_unitary_uses_conjugate_in_existing_order():
    # This example has complex coefficients and a non-symmetric time step.
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    a /= np.linalg.norm(a)
    prep = QuantumCircuit(4)
    prep.prepare_state(a.ravel(order="F"), range(4))
    step = QuantumCircuit(2, global_phase=0.4)
    step.ry(0.81, 0)
    step.cx(0, 1)
    step.u(0.23, 0.55, -0.12, 1)
    step.cp(-0.37, 0, 1)
    qc = thermal_return_circuit(prep, step, measure=False)
    actual = Statevector.from_instruction(qc)[0]
    assert actual == pytest.approx(return_amplitude(a, Operator(step).data), abs=1e-12)
    assert thermal_return_circuit(prep, step).num_clbits == 4


@pytest.mark.parametrize("filling", [1, 2])
def test_fermion_circuit_and_convergence(filling):
    model = HubbardLadder(2, filling, 4, 0.83)
    sec = model.states
    h = model.matrix().toarray()
    errors = []
    for tau in [0.06, 0.03]:
        u = model.sector_step(tau)
        q = Operator(model.step(tau)).data
        np.testing.assert_allclose(q[np.ix_(sec, sec)], u, atol=1e-13)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(len(u)), atol=1e-13)
        errors.append(np.linalg.norm(expm(-1j * tau * h) - u))
    assert 7.8 < errors[0] / errors[1] < 8.2


def test_plaquette_against_direct_lehmann_sum():
    model = HubbardLadder(2, 2, 4)
    h = model.matrix()
    beta = 2.0
    d = model.density(np.pi, np.pi)
    band = LossBand(0.45, 4.45, 0.25)
    g = thermal_root(h, beta)
    e, v = np.linalg.eigh(h.toarray())
    p = np.exp(-beta * (e - e.min()))
    p /= p.sum()
    gaps = e[:, None] - e
    w = np.abs(v.T @ (d[:, None] * v)) ** 2 * p[None, :]
    w *= band.amplitude(gaps, beta) ** 2
    a, strength = density_probe(h, g, d, band=band, beta=beta, degree=2048)
    assert strength == pytest.approx(w.sum(), abs=2e-5)
    expected = np.sum(w * np.exp(-1j * gaps)) / w.sum()
    assert return_amplitude(a, expm(-1j * h.toarray())) == pytest.approx(expected, abs=2e-5)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        thermal_root([[1, 1], [0, 1]], 1)
    with pytest.raises(ValueError):
        thermal_root(np.eye(2), -1)
    with pytest.raises(ValueError):
        LossBand(0, 3, 0.2)
    with pytest.raises(ValueError):
        HubbardLadder(2, 4, 1)
    with pytest.raises(ValueError):
        density_probe(np.eye(2), np.eye(2) / np.sqrt(2), [0, 0])
    with pytest.raises(ValueError):
        thermal_return_circuit(QuantumCircuit(1), QuantumCircuit(1))
    with pytest.raises(ValueError):
        return_amplitude(np.eye(2), np.eye(2))
