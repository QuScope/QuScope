"""Measure all overlapping band shifts from one set of quadrature records."""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from .dispersion import _integer
from .shift_witness import _real


def band_circuit(weights, phase0, step, *, sine=False, measure=True):
    """Ancilla in the high bit, energy in the low bits. Energies are unshifted."""
    p = _real(weights, 1)
    if not np.isfinite([phase0, step]).all() or p.min() < 0 or not 0 < p.sum() < np.inf:
        raise ValueError("Invalid weights or phases")
    n = max(1, (len(p) - 1).bit_length())
    qc = QuantumCircuit(n + 1)
    qc.prepare_state(np.sqrt(np.pad(p / p.sum(), (0, 2**n - len(p)))), range(n))
    qc.h(n)
    qc.p(phase0 - (np.pi / 2 if sine else 0), n)
    for bit in range(n):
        qc.cp(step * 2**bit, n, bit)
    qc.h(n)
    if measure:
        qc.measure_all()
    return qc


@dataclass(frozen=True)
class ConditionalBands:
    means: np.ndarray
    accepted: np.ndarray
    phases: np.ndarray

    def evaluate(self, coefficients):
        """Mean, sum of squared ranges, and raw coefficients per possible crop."""
        c = _real(coefficients, 1)
        if c.shape != (1 + self.means.shape[1],):
            raise ValueError("Mismatched harmonics")
        rot = (c[1::2] - 1j * c[2::2]) * np.exp(1j * self.phases)
        effect = np.stack((rot.real, -rot.imag), axis=2).reshape(self.means.shape)
        mean = c[0] + np.sum(effect * self.means, axis=1)
        return mean, 4 * np.sum(effect**2 / self.accepted, axis=1), effect


def shifted_records(counts, margin, steps):
    """Each quadrature has independent shots. Each shot can serve many crops.

    counts has axes (cos1,sin1,cos2,sin2,...), ancilla, bin. Supply the true
    number of bins without padding. steps is in radians per energy bin.
    """
    data = np.asarray(counts)
    x = _real(steps, 1)
    m = _integer(margin, "margin", 0)
    if (
        data.ndim != 3
        or data.shape[:2] != (2 * len(x), 2)
        or data.dtype.kind not in "iu"
        or (data < 0).any()
        or data.shape[2] <= 2 * m
    ):
        raise ValueError("Check shot table or margins")
    sums = np.cumsum(np.pad(data.astype(float), ((0, 0), (0, 0), (1, 0))), axis=2)
    size = data.shape[2] - 2 * m
    crops = sums[:, :, size:] - sums[:, :, : 2 * m + 1]
    accepted = crops.sum(axis=1).T
    if (accepted == 0).any():
        raise ValueError("Unobserved crop")
    phase = np.outer(np.arange(m, -m - 1, -1), x)
    return ConditionalBands((crops[:, 0] - crops[:, 1]).T / accepted, accepted, phase)
