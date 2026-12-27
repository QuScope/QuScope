"""Dense small-system circuits for probe-state autocorrelations."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from scipy.linalg import expm

from ..instrument import HBAR_EV_FS
from .block_encoding import _matrix


def _probe_circuit(h, probe, ancillas):
    n = len(h).bit_length() - 1
    circuit = QuantumCircuit(n + ancillas)
    if probe is not None:
        vector = np.asarray(probe, dtype=complex)
        if vector.shape != (len(h),) or not np.isclose(
            np.linalg.norm(vector), 1, atol=1e-10, rtol=0
        ):
            raise ValueError("Expected a normalized probe state")
        circuit.prepare_state(vector, range(n))
    return circuit, n


def hadamard_test(matrix, time_fs, part="real", *, probe=None):
    """Z on the last qubit estimates the chosen part of <p|exp(-iHt/hbar)|p>."""
    h = _matrix(matrix)
    if part not in ("real", "imag") or not np.isfinite(time_fs):
        raise ValueError("Require finite time and part 'real' or 'imag'")
    circuit, ancilla = _probe_circuit(h, probe, 1)
    circuit.h(ancilla)
    evolution = UnitaryGate(expm(-1j * h * time_fs / HBAR_EV_FS))
    circuit.append(evolution.control(), [ancilla, *range(ancilla)])
    if part == "imag":
        circuit.sdg(ancilla)
    circuit.h(ancilla)
    return circuit
