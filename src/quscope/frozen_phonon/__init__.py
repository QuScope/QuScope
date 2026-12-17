"""
Frozen-phonon averages of detector signals, with an error bar and far fewer multislice runs.

The thermal average of a detector signal is usually estimated by averaging independent
displaced configurations. ``estimate_mean`` gives the same average, without bias, from mostly
coarse-grid runs. It combines two standard variance-reduction methods: a quadratic control
variate fitted to adjoint gradients, and multilevel Monte Carlo over grids.

Scope: plane-wave illumination, one annular detector and an orthogonal cell.

Example:
    >>> from ase.build import bulk
    >>> from quscope.frozen_phonon import DetectorSignal, Displacements, estimate_mean
    >>> atoms = bulk("Au", cubic=True) * (2, 2, 10)
    >>> atoms.positions[:, 2] += 0.5  # keep atomic planes off the slice boundaries
    >>> signal = DetectorSignal(atoms, grid=256, voltage=200e3, slice_thickness=2.04,
    ...                         inner_mrad=20, outer_mrad=60)
    >>> result = estimate_mean(signal, Displacements(atoms, rms=0.08), epsilon=1e-4)
    >>> result.mean, result.half_width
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
from .signal import DetectorSignal

__all__ = [
    "BatchedSignal",
    "DetectorSignal",
    "Displacements",
    "Estimate",
    "displaced_potentials",
    "estimate_mean",
    "exponential_correlation",
    "harmonic_covariance",
    "srtio3_springs",
    "unit_diagonal",
]
