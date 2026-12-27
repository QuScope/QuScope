"""Independent tests of physical units, controlled readout and collective sensitivities."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector

from quscope.eels.experimental.collective import (
    collective_circuit,
    collective_response,
    coupled_susceptibility,
    hubbard_step,
)
from quscope.eels.experimental.dispersion import HBAR_EV_FS, BrightState, loss_kernel


def test_collective_response_finite_difference_and_vanishing_probe():
    h = np.array([[0.55, 0.22, 0.02], [0.22, 0.93, 0.10], [0.02, 0.10, 1.4]])
    dt = 0.24
    model = BrightState(h, dt, 0.9)
    k = loss_kernel(np.linspace(0, 2, 31), 30, dt, reference_ev=0.9, hwhm_ev=0.15)
    q = np.array([0.0, 0.28, np.pi / 2, np.pi])
    w = 0.3
    c = model.statevector_returns(30)

    def direct(j):
        shifted = [
            model.statevector_returns(30, shift_ev=2 * j * w * np.cos(x)) for x in q
        ]
        return w * (np.stack(shifted) @ k.T).real

    y, dy = collective_response(c, q, dt, k, weight=w, coupling_ev=0.2)
    np.testing.assert_allclose(y, direct(0.2), atol=1e-12)
    np.testing.assert_allclose(
        dy, (direct(0.200001) - direct(0.199999)) / 2e-6, atol=1e-8
    )
    np.testing.assert_allclose(dy[2], 0, atol=1e-12)
    for bad in [0.0, -1.0, np.nan]:
        with pytest.raises(ValueError):
            collective_response(c, q, dt, k, weight=bad, coupling_ev=0.1)


def test_grouped_hubbard_registers_and_interferometer():
    # N_up=N_down=1 on a dimer. Indices (5,6,9,10) correspond to sites
    # (0,0),(1,0),(0,1),(1,1) for up and down.
    from scipy.linalg import expm

    u, t, dt = 2.3, 0.45, 0.21
    tau = dt / HBAR_EV_FS
    hop = -t * np.array([[0, 1], [1, 0]])
    hop = np.kron(hop, np.eye(2)) + np.kron(np.eye(2), hop)
    half = np.diag([np.exp(-0.5j * u * tau), 1, 1, np.exp(-0.5j * u * tau)])
    exact = half @ expm(-1j * tau * hop) @ half
    b = np.array([0.5, 0.5j, -0.5, 0.5])
    full = np.zeros(16, complex)
    full[[5, 6, 9, 10]] = b
    prep = QuantumCircuit(4)
    prep.append(StatePreparation(full), range(4))
    step = hubbard_step(2, t, u, dt)
    phase = 0.34
    ref = np.exp(2j * phase) * np.vdot(b, exact @ exact @ b)
    for part, expected in (("real", ref.real), ("imag", ref.imag)):
        qc = collective_circuit(
            prep, step, 2, part, phase_per_step=phase, measure=False
        )
        observed = 1 - 2 * Statevector.from_instruction(qc).probabilities([0])[1]
        assert observed == pytest.approx(expected, abs=1e-11)
        vac = collective_circuit(
            prep,
            step,
            2,
            part,
            phase_per_step=phase,
            measure=False,
            vacuum_reference=True,
        )
        assert 1 - 2 * Statevector.from_instruction(vac).probabilities([0])[
            1
        ] == pytest.approx(expected, abs=1e-11)
    with pytest.raises(ValueError):
        collective_circuit(prep, step, 3, "wrong")


def test_two_frequency_response_against_the_single_pole_solution():
    dt, n, eta, eref = 0.015, 3600, 0.27, 1.6
    en = np.linspace(-3, 3, 101)
    ks = [
        loss_kernel(sign * en, n, dt, reference_ev=eref, hwhm_ev=eta)
        for sign in (1, -1)
    ]
    energy, w, j = 2.1, 0.3, 0.18
    c = np.exp(-1j * (energy - eref) * np.arange(n + 1) * dt / HBAR_EV_FS)
    q = np.array([0.0, np.pi / 2, np.pi])
    y, dy = coupled_susceptibility(c, q, *ks, weight=w, coupling_ev=j)

    def expected(x):
        return (
            2
            * w
            * energy
            / (
                (en + 1j * eta) ** 2
                - energy**2
                - 4 * np.cos(q[:, None]) * w * energy * x
            )
        )

    np.testing.assert_allclose(y, expected(j), atol=2e-6)
    np.testing.assert_allclose(
        dy, (expected(j + 1e-5) - expected(j - 1e-5)) / 2e-5, atol=2e-6
    )
    np.testing.assert_allclose(y[:, ::-1], y.conj(), atol=1e-13)
