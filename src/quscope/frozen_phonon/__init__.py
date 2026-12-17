"""
Frozen-phonon averages of detector signals, with an error bar and far fewer multislice runs.

The thermal average of a detector signal is usually estimated by averaging independent
displaced configurations. ``estimate_mean`` gives the same average, without bias, from mostly
coarse-grid runs. It combines two standard variance-reduction methods: a quadratic control
variate fitted to adjoint gradients, and multilevel Monte Carlo over grids.

``compare_quantum`` sets the cost of that estimate beside the fewest calls a quantum computer
would need to read the same average through a detector flag.

Scope: plane-wave illumination, one annular detector and an orthogonal cell.

Example:
    >>> from ase.build import bulk
    >>> from quscope.frozen_phonon import (
    ...     DetectorSignal, Displacements, compare_quantum, estimate_mean)
    >>> atoms = bulk("Au", cubic=True) * (2, 2, 10)
    >>> atoms.positions[:, 2] += 0.5  # keep atomic planes off the slice boundaries
    >>> signal = DetectorSignal(atoms, grid=256, voltage=200e3, slice_thickness=2.04,
    ...                         inner_mrad=20, outer_mrad=60)
    >>> result = estimate_mean(signal, Displacements(atoms, rms=0.08), epsilon=1e-4)
    >>> result.mean, result.half_width
    >>> print(compare_quantum(result))
"""

from .batched import BatchedSignal
from .correlation import (
    exponential_correlation,
    harmonic_covariance,
    srtio3_springs,
    unit_diagonal,
)
from .displacements import Displacements, displaced_potentials
from .estimator import Estimate, estimate_mean
from .quantum_cost import QuantumComparison, compare_quantum, flag_call_lower_bound
from .signal import DetectorSignal

__all__ = [
    "BatchedSignal",
    "DetectorSignal",
    "Displacements",
    "Estimate",
    "QuantumComparison",
    "compare_quantum",
    "displaced_potentials",
    "estimate_mean",
    "exponential_correlation",
    "flag_call_lower_bound",
    "harmonic_covariance",
    "srtio3_springs",
    "unit_diagonal",
]
