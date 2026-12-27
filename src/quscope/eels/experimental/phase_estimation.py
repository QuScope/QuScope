"""Finite-register phase estimation on a bounded energy interval."""

import numpy as np
from qiskit.circuit.library import QFTGate, UnitaryGate
from scipy.linalg import expm

from .block_encoding import _matrix
from .hadamard import _probe_circuit


def phase_estimation(matrix, phase_bits, energy_range, *, probe=None):
    """Return (circuit, bins in eV). Read the last phase_bits wires in increasing order."""
    h = _matrix(matrix)
    low, high = energy_range
    levels = np.linalg.eigvalsh(h)
    if (
        not isinstance(phase_bits, int)
        or phase_bits < 1
        or not np.isfinite([low, high]).all()
        or not low <= levels[0]
        or not levels[-1] < high
    ):
        raise ValueError("Require positive phase_bits and spectrum inside [low, high)")
    circuit, n = _probe_circuit(h, probe, phase_bits)
    clock = list(range(n, n + phase_bits))
    circuit.h(clock)
    exponent = 2j * np.pi * (h - low * np.eye(len(h))) / (high - low)
    for k, control in enumerate(clock):
        evolution = UnitaryGate(expm(2**k * exponent))
        circuit.append(evolution.control(), [control, *range(n)])
    circuit.append(QFTGate(phase_bits).inverse(), clock)
    return circuit, np.linspace(low, high, 2**phase_bits, endpoint=False)
