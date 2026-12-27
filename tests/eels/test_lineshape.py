"""Test a phase-insensitive return probability and both broadening directions."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from quscope.eels.experimental.lineshape import (
    audit_broadening,
    return_probability_circuit,
)


def test_probability_and_phase_invariance():
    prep = QuantumCircuit(2)
    prep.h(0)
    prep.cx(0, 1)
    evolve = QuantumCircuit(2)
    evolve.p(0.75, 0)
    for origin in (0.0, 1.7):
        evolve.global_phase = origin
        circuit = return_probability_circuit(prep, evolve, measure=False)
        value = abs(Statevector.from_instruction(circuit)[0]) ** 2
        assert value == pytest.approx(np.cos(0.75 / 2) ** 2)
    assert return_probability_circuit(prep, evolve).num_clbits == 2
    with pytest.raises(ValueError):
        return_probability_circuit(prep, QuantumCircuit(1))
    prep.reset(1)
    with pytest.raises(ValueError):
        return_probability_circuit(prep, evolve)


def test_forward_reverse_and_crossing():
    n = 10000
    x = np.array([[5000, 1000], [3000, 1000]])
    test = audit_broadening(x, n)
    assert test.rejects_narrowing and not test.rejects_broadening
    assert audit_broadening(x[::-1], n).rejects_broadening
    x[1, 1] = 1800
    other = audit_broadening(x, n, records=5)
    assert other.crossing
    np.testing.assert_allclose(other.change, [-0.2, 0.08])
    np.testing.assert_allclose(other.radius, np.sqrt(np.log(2000) / n))
    assert not audit_broadening([[1, 0], [0, 1]], 1).crossing
    for invalid in (x / n, x[0], x * 3, -x):
        with pytest.raises(ValueError):
            audit_broadening(invalid, n)
