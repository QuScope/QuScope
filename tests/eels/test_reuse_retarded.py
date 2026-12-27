"""Independent circuit, theory and accounting checks for finite-shot readout."""

from itertools import product

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from quscope.eels.experimental.collective import (
    collective_circuit,
    coupled_susceptibility,
    hubbard_step,
)
from quscope.eels.experimental.dispersion import HBAR_EV_FS, loss_kernel
from quscope.eels.experimental.retarded import retarded_allocation, retarded_response
from quscope.eels.experimental.reuse import fit_reuse


def test_block_contrast_by_enumeration_with_correlated_errors():
    direct = np.array([[1.0, 2.0], [2.0, 1.0], [0.0, 2.0]])
    shared = direct * 0.4 + [1.0, 0.0]
    fit = fit_reuse(direct, shared)
    diff = shared - direct
    cross = np.mean(
        [diff[i] @ diff[j] for i, j in product(range(3), repeat=2) if i != j]
    )
    assert fit.mismatch == pytest.approx(cross)
    # Treat the three pairs as an entire population, drawing future
    # blocks independently with replacement. Undo sample corrections.
    target = direct.mean(axis=0)
    for k in (1, 2, 4):
        indices = np.array(list(product(range(3), repeat=k)))

        def mse(x, indices=indices):
            return np.mean(np.sum((x[indices].mean(axis=1) - target) ** 2, axis=1))

        exact = np.sum(diff.mean(axis=0) ** 2) + (
            fit.reuse_variance - fit.direct_variance
        ) * 2 / (3 * k)
        assert mse(shared) - mse(direct) == pytest.approx(exact)
    np.testing.assert_allclose(
        fit_reuse(direct + 17, shared + 17).contrast(2), fit.contrast(2)
    )
    const = np.tile(target, (3, 1))
    check = fit_reuse(direct, const)
    assert check.crossover == np.inf and check.choose(1) == "reuse"
    assert check.contrast(1, signed=True) < check.contrast(1)
    assert fit_reuse(const, direct).choose(1) == "direct"
    assert fit_reuse(const, const).choose(1) == "direct"
    for x in (direct[:1], np.full_like(direct, np.inf), 1j * direct):
        with pytest.raises(ValueError):
            fit_reuse(x, x)
    with pytest.raises(ValueError):
        fit.choose(0)


def test_retarded_probe_measured_in_an_actual_circuit():
    # The Hubbard dimer step fixes vacuum. Same prepared state on all runs.
    prep = QuantumCircuit(4)
    prep.x(0)
    prep.x(2)
    dt, ef, eg = 0.18, 1.2, -0.64
    step = hubbard_step(2, 0.4, 1.6, dt)

    def expectation(n, part, frame):
        qc = collective_circuit(
            prep,
            step,
            n,
            part,
            phase_per_step=(eg + frame) * dt / HBAR_EV_FS,
            vacuum_reference=True,
            measure=False,
        )
        return 1 - 2 * Statevector.from_instruction(qc).probabilities([0])[1]

    c = np.r_[
        1.0,
        [
            expectation(i, "real", ef) + 1j * expectation(i, "imag", ef)
            for i in range(1, 7)
        ],
    ]
    sine = np.r_[0.0, [expectation(i, "imag", 0.0) for i in range(1, 7)]]
    e, q = np.linspace(0, 4, 31), np.linspace(0, np.pi, 7)
    kernels = [
        loss_kernel(sign * e, 6, dt, reference_ev=ef, hwhm_ev=0.2) for sign in (1, -1)
    ]
    params = {"weight": 0.36, "coupling_ev": 0.13}
    full = coupled_susceptibility(c, q, *kernels, **params)
    direct = retarded_response(sine, q, e, dt, hwhm_ev=0.2, **params)
    np.testing.assert_allclose(direct, full, atol=2e-13, rtol=0)
    for bad in (sine + 1, c):
        with pytest.raises(ValueError):
            retarded_response(bad, q, e, dt, hwhm_ev=0.2, **params)


def test_allocation_charges_pilot_and_depth():
    g = np.array([1.0, 2.0, 1.0, 3.0])
    steps = np.array([1, 2, 4, 6])
    for pilot in [0, 16]:
        kw = (
            {"pilot_hits": np.array([10, 5, 7, 0]), "pilot_shots": pilot}
            if pilot
            else {}
        )
        a = retarded_allocation(g, steps, 1000, 2500, **kw)
        assert (a + pilot).sum() == 1000 and min(a) > 0
        assert (a + pilot) @ steps <= 2500
    for budget, cap in [(3, 300), (1000, 1000)]:
        with pytest.raises(ValueError):
            retarded_allocation(g, steps, budget, cap)
    with pytest.raises(ValueError):
        retarded_allocation(g, steps, 1000, 3000, pilot_shots=30)
