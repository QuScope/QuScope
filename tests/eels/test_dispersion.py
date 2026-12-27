"""Cross-check the measurement circuit and finite-time projector identity."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

from quscope.eels.experimental.dispersion import (
    HBAR_EV_FS,
    BrightState,
    allocate_shots,
    loss_kernel,
    partner_derivative,
    returns_from_counts,
    scan_jacobian,
    shifted_returns,
)

H = np.array([[6.6, 0.1, 0.03], [0.1, 6.86, -0.06], [0.03, -0.06, 7.12]])


def test_complement_derivative_against_separate_circuits():
    dt = 0.35
    shifts = [0.03, 0.17]
    anchor = BrightState(H, dt, 6.9).statevector_returns(35)
    record = shifted_returns(anchor, shifts, dt)
    actual = partner_derivative(record, dt)

    def direct(epsilon):
        model = BrightState(H + np.diag([0, epsilon, epsilon]), dt, 6.9)
        return np.stack([model.statevector_returns(35, shift_ev=s) for s in shifts])

    step = 1e-5
    reference = (direct(step) - direct(-step)) / (2 * step)
    np.testing.assert_allclose(actual, reference, rtol=1e-7, atol=2e-9)
    isolated = np.exp(-0.73j * np.arange(40))
    np.testing.assert_allclose(partner_derivative(isolated, dt), 0, atol=1e-12)
    for bad in (1, [], [1], [0, 1], [1, np.nan]):
        with pytest.raises(ValueError):
            partner_derivative(bad, dt)


def test_measured_quadratures_and_order():
    model = BrightState(H, 0.35, 6.9)
    c = model.statevector_returns(20, shift_ev=0.17)
    for k in (0, 1, 6, 20):
        for part, target in [("real", c.real), ("imag", c.imag)]:
            qc = model.circuit(k, part, shift_ev=0.17)
            assert qc.num_qubits == 3 and qc.num_clbits == 1
            sv = Statevector.from_instruction(
                qc.remove_final_measurements(inplace=False)
            )
            assert 1 - 2 * sv.probabilities([0])[1] == pytest.approx(
                target[k], abs=1e-12
            )
    result, shots = returns_from_counts(
        [[{"0": 3, "1": 1}, {"1": 5}], [{"0": 2}, {"1": 2, "0": 2}]]
    )
    np.testing.assert_array_equal(shots, [[4, 5], [2, 4]])
    np.testing.assert_allclose(result, [1, 0.5 - 1j, 1])
    with pytest.raises(ValueError):
        returns_from_counts([[{"00": 4}, {"1": 3}]])


def test_projector_shift_equals_independent_circuits_and_has_boundary():
    model = BrightState(H, 0.25, 6.85)
    c = model.statevector_returns(50, shift_ev=0.2)
    deltas = np.array([-0.3, 0, 0.15, 0.32])
    got = shifted_returns(c, deltas, 0.25)
    for row, d in zip(got, deltas, strict=True):
        np.testing.assert_allclose(
            row, model.statevector_returns(50, shift_ev=0.2 + d), atol=1e-12
        )
    np.testing.assert_allclose(shifted_returns(got[2], [-0.15], 0.25)[0], c, atol=1e-12)
    changed = BrightState(H + np.diag([0, 0.04, 0]), 0.25, 6.85)
    assert np.max(abs(got[2] - changed.statevector_returns(50, shift_ev=0.35))) > 0.01


def test_step_converges_to_unsplit_evolution():
    exact = expm(-1j * (H - 6.8 * np.eye(3)) * 4 / HBAR_EV_FS)[0, 0]
    errors = [
        abs(BrightState(H, 4 / m, 6.8).statevector_returns(m)[-1] - exact)
        for m in (8, 16, 32)
    ]
    assert 3.9 < errors[0] / errors[1] < 4.1
    assert 3.9 < errors[1] / errors[2] < 4.1


def test_shift_sensitivity_and_budget():
    c = BrightState(H, 0.3, 6.8).statevector_returns(14)
    k = loss_kernel(np.linspace(6.1, 7.3, 21), 14, 0.3, reference_ev=6.8, hwhm_ev=0.11)
    shifts = [-0.2, 0, 0.25]
    j = scan_jacobian(c, shifts, 0.3, k)
    for lag in [1, 5, 14]:
        for p in [0, 1]:
            dc = np.zeros_like(c)
            dc[lag] = (1j**p) * 1e-6
            plus, minus = [shifted_returns(c + d, shifts, 0.3) for d in (dc, -dc)]
            np.testing.assert_allclose(
                ((plus - minus) @ k.T).real / 2e-6, j[:, :, lag - 1, p], atol=2e-9
            )
    n = allocate_shots(j, 3127, minimum=4)
    assert n.min() >= 4 and n.shape == (14, 2) and n.sum() == 3127
    with pytest.raises(ValueError):
        allocate_shots(j, 27)
    with pytest.raises(ValueError):
        shifted_returns([0.9, 1], [0], 0.1)
    with pytest.raises(ValueError):
        loss_kernel([10.0], 12, 1.0, reference_ev=0)
    with pytest.raises(ValueError):
        BrightState(np.array([[0, 1], [0, 0]]), 0.1)
