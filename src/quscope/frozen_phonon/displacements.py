"""Gaussian thermal displacements of atoms, independent or correlated."""

import numpy as np

from .signal import DetectorSignal


def symmetric_root(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    if values[0] < -1e-9 * values[-1]:
        raise ValueError("the covariance matrix is not positive semidefinite")
    return (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T


class Displacements:
    """Zero-mean Gaussian displacements.

    Args:
        atoms: ASE ``Atoms``.
        rms: RMS displacement along one axis [Angstrom], one number or a dictionary by
            element symbol. ``DebyeWaller(B).rms_displacement()`` converts a B factor.
        correlation: optional matrix over (atom, axis), shape ``(3n, 3n)`` with a unit
            diagonal. ``None`` means independent atoms.
    """

    def __init__(self, atoms, rms, correlation=None):
        if isinstance(rms, dict):
            missing = set(atoms.get_chemical_symbols()) - set(rms)
            if missing:
                raise ValueError(f"no RMS displacement for {sorted(missing)}")
            values = [rms[symbol] for symbol in atoms.get_chemical_symbols()]
        else:
            values = np.full(len(atoms), rms)
        self.rms = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(self.rms)) or np.any(self.rms <= 0):
            raise ValueError("RMS displacements must be positive")
        self.covariance = self.root = None
        if correlation is not None:
            correlation = np.asarray(correlation, dtype=float)
            size = 3 * len(atoms)
            if correlation.shape != (size, size):
                raise ValueError(f"the correlation matrix needs shape {(size, size)}")
            if not np.allclose(np.diag(correlation), 1) or not np.allclose(
                correlation, correlation.T
            ):
                raise ValueError(
                    "the correlation matrix must be symmetric with a unit diagonal"
                )
            scale = np.repeat(self.rms, 3)
            self.covariance = correlation * np.outer(scale, scale)
            self.root = symmetric_root(self.covariance)

    def draw(self, *key: int) -> np.ndarray:
        """One configuration, shape ``(atoms, 3)``. Equal integer keys give equal draws."""
        generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
        normal = generator.normal(size=(len(self.rms), 3))
        if self.root is None:
            return normal * self.rms[:, None]
        return (self.root @ normal.ravel()).reshape(-1, 3)

    def lateral_covariance(self) -> np.ndarray:
        """Covariance of (x, y) components: variances if independent, otherwise a matrix."""
        if self.covariance is None:
            return np.repeat(self.rms**2, 2)
        keep = np.flatnonzero(np.arange(len(self.covariance)) % 3 != 2)
        return self.covariance[np.ix_(keep, keep)]


def displaced_potentials(
    atoms,
    grid,
    displacements: Displacements,
    configurations: int,
    seed: int = 0,
    **options,
) -> np.ndarray:
    """Projected potentials of randomly displaced atoms [V Angstrom], shape ``(configurations, nx, ny)``.

    The whole specimen is projected into one slice. For the slices of a thick specimen use
    ``DetectorSignal.potentials``. ``options`` may set ``parametrization``.
    """
    # The detector and voltage do not enter the potential.
    signal = DetectorSignal(
        atoms, grid, 200e3, atoms.cell.lengths()[2], 0, 1e9, **options
    )
    return np.array(
        [
            signal.potentials(displacements.draw(seed, k))[0]
            for k in range(configurations)
        ]
    )
