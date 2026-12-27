"""Dense Hermitian dilation for small reference systems."""

import numpy as np
from qiskit import QuantumCircuit


def _matrix(matrix):
    h = np.asarray(matrix, dtype=complex)
    if (
        h.ndim != 2
        or h.shape[0] != h.shape[1]
        or len(h) < 2
        or len(h) & (len(h) - 1)
        or not np.isfinite(h).all()
        or not np.allclose(h, h.conj().T, rtol=0, atol=1e-12)
    ):
        raise ValueError("Require a finite Hermitian matrix of size 2**n, n >= 1")
    return h


def block_encoding(matrix, scale=None):
    """Return (unitary circuit, alpha) whose ancilla-zero block equals H/alpha."""
    h = _matrix(matrix)
    levels, vectors = np.linalg.eigh(h)
    norm = np.max(np.abs(levels))
    if scale is None:
        scale = norm or 1.0
    if not np.isfinite(scale) or scale <= 0 or scale < norm - 1e-12 * norm:
        raise ValueError("Scale must be positive and bound the spectral norm")
    complement = (
        vectors * np.sqrt(np.maximum(0, 1 - (levels / scale) ** 2))
    ) @ vectors.conj().T
    unitary = np.block([[h / scale, complement], [complement, -h / scale]])
    circuit = QuantumCircuit(len(h).bit_length())
    circuit.unitary(unitary, circuit.qubits, label="H dilation")
    return circuit, float(scale)
