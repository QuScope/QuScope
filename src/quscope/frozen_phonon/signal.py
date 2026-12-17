"""Multislice detector signal of one atomic configuration, and its gradient."""

import numpy as np
from scipy import fft

from quscope.ctem.atomic_potential import PARAMETRIZATIONS, _load, element_symbol
from quscope.quantum_ctem.quantum_ctem_circuit import (
    interaction_constant,
    relativistic_wavelength,
)


class DetectorSignal:
    """Fraction of a normal-incidence plane wave that reaches an annular detector.

    Elastic multislice with independent atoms. Projected potentials are built in Fourier
    space from abTEM's scattering factors, so every atom sits at its exact position and a
    coarse grid is the band-limited version of a finer one. Each atom belongs whole to the
    slice that contains its centre. The specimen is periodic laterally and open along z.

    Args:
        atoms: ASE ``Atoms`` with an orthogonal cell and 0 <= z <= thickness. The cell
            length along z is the specimen thickness.
        grid: pixels per axis, an integer or ``(nx, ny)``.
        voltage: acceleration voltage [V].
        slice_thickness: requested slice thickness [Angstrom], rounded to divide the
            specimen. Keep atomic planes away from slice boundaries.
        inner_mrad, outer_mrad: detector range, inner edge included.
        center_mrad: detector centre ``(x, y)``.
        parametrization: ``"kirkland"`` or ``"lobato"``.
    """

    def __init__(
        self,
        atoms,
        grid,
        voltage: float,
        slice_thickness: float,
        inner_mrad: float,
        outer_mrad: float,
        center_mrad=(0.0, 0.0),
        parametrization: str = "kirkland",
    ):
        cell = np.asarray(atoms.cell)
        if not np.allclose(cell, np.diag(np.diag(cell)), atol=1e-9) or np.any(
            np.diag(cell) <= 0
        ):
            raise ValueError(
                "the cell must be orthogonal, with positive lengths on x, y and z"
            )
        if not 0 <= inner_mrad < outer_mrad:
            raise ValueError("the detector needs 0 <= inner_mrad < outer_mrad")
        if voltage <= 0 or slice_thickness <= 0:
            raise ValueError("voltage and slice thickness must be positive")
        if parametrization.lower() not in PARAMETRIZATIONS:
            raise ValueError(f"parametrization must be one of {PARAMETRIZATIONS}")
        self.atoms = atoms.copy()
        self.positions = np.asarray(atoms.positions, dtype=float).copy()
        self.numbers = np.asarray(atoms.numbers).copy()
        self.lengths = np.diag(cell).astype(float)
        if np.any(self.positions[:, 2] < 0) or np.any(
            self.positions[:, 2] > self.lengths[2]
        ):
            raise ValueError("every atom needs 0 <= z <= cell length along z")
        self.shape = (
            (int(grid),) * 2 if np.ndim(grid) == 0 else tuple(int(n) for n in grid)
        )
        if len(self.shape) != 2 or min(self.shape) < 4:
            raise ValueError("the grid needs at least 4 pixels on both axes")
        self.voltage = float(voltage)
        self.num_slices = max(1, int(round(self.lengths[2] / slice_thickness)))
        self.slice_thickness = self.lengths[2] / self.num_slices
        self.inner_mrad, self.outer_mrad = float(inner_mrad), float(outer_mrad)
        self.center_mrad = tuple(float(c) for c in center_mrad)
        self.parametrization = parametrization.lower()

        self.wavelength = relativistic_wavelength(self.voltage)
        self.sigma = interaction_constant(self.voltage, self.wavelength)
        nx, ny = self.shape
        lx, ly = self.lengths[:2]
        self.frequency = np.fft.fftfreq(nx, d=lx / nx), np.fft.fftfreq(ny, d=ly / ny)
        fx, fy = self.frequency
        k2 = fx[:, None] ** 2 + fy[None, :] ** 2
        self.propagator = np.exp(
            -1j * np.pi * self.wavelength * self.slice_thickness * k2
        )
        angle = 1e3 * self.wavelength
        radius = np.hypot(
            angle * fx[:, None] - self.center_mrad[0],
            angle * fy[None, :] - self.center_mrad[1],
        )
        self.mask = (radius >= self.inner_mrad) & (radius < self.outer_mrad)
        if not self.mask.any():
            raise ValueError(
                "the detector selects no pixels; change its range, the cell or the grid"
            )
        # Phase per atom in Fourier space: sigma V(k), with V in V Angstrom.
        self.factors = {
            int(z): self.sigma
            * nx
            * ny
            / (lx * ly)
            * self._scattering_factor(int(z), k2)
            for z in np.unique(self.numbers)
        }

    def _scattering_factor(self, number, k2):
        import abtem

        with abtem.config.set({"device": "cpu", "precision": "float64"}):
            factor = _load(self.parametrization).projected_scattering_factor(
                element_symbol(number)
            )
            return np.asarray(factor(k2.ravel()), dtype=np.float64).reshape(k2.shape)

    def at_grid(self, grid) -> "DetectorSignal":
        """The same problem on another grid."""
        return DetectorSignal(
            self.atoms,
            grid,
            self.voltage,
            self.slice_thickness,
            self.inner_mrad,
            self.outer_mrad,
            self.center_mrad,
            self.parametrization,
        )

    @property
    def covers_detector(self) -> bool:
        """Whether the grid represents every angle on the detector."""
        reach = [
            1e3 * self.wavelength * n / (2 * a)
            for n, a in zip(self.shape, self.lengths[:2], strict=True)
        ]
        return all(
            abs(c) + self.outer_mrad <= r
            for c, r in zip(self.center_mrad, reach, strict=True)
        )

    def slice_index(self, z):
        """Slice of each height. Atoms pushed through a surface stay in the surface slice."""
        index = np.floor(z / self.slice_thickness + 1e-9).astype(int)
        return np.clip(index, 0, self.num_slices - 1)

    def _setup(self, displacement):
        displacement = np.asarray(displacement, dtype=float)
        if displacement.shape != self.positions.shape:
            raise ValueError(f"displacements need shape {self.positions.shape}")
        positions = self.positions + displacement
        index = self.slice_index(positions[:, 2])
        members = [
            [
                (z, np.flatnonzero((index == t) & (self.numbers == z)))
                for z in self.factors
            ]
            for t in range(self.num_slices)
        ]
        phases = [
            np.exp(-2j * np.pi * positions[:, axis, None] * self.frequency[axis])
            for axis in (0, 1)
        ]
        return members, *phases

    def _phase(self, members, phase_x, phase_y):
        coefficients = np.zeros(self.shape, dtype=complex)
        for z, atoms in members:
            if len(atoms):
                coefficients += self.factors[z] * (phase_x[atoms].T @ phase_y[atoms])
        return fft.ifft2(coefficients).real

    @staticmethod
    def _propagate(wave, propagator):
        return fft.ifft2(fft.fft2(wave, norm="ortho") * propagator, norm="ortho")

    def potentials(self, displacement=None) -> np.ndarray:
        """Projected potential of every slice [V Angstrom], shape ``(slices, nx, ny)``.

        ``QuantumMultisliceCircuit`` accepts this array on a square grid and cell.
        """
        displacement = (
            np.zeros_like(self.positions) if displacement is None else displacement
        )
        members, *phases = self._setup(displacement)
        return np.array([self._phase(atoms, *phases) for atoms in members]) / self.sigma

    def __call__(self, displacement) -> float:
        """Detector signal for displacements of shape ``(atoms, 3)`` in Angstrom."""
        members, *phases = self._setup(displacement)
        wave = np.full(self.shape, np.prod(self.shape) ** -0.5, dtype=complex)
        for t, atoms in enumerate(members):
            if t:
                wave = self._propagate(wave, self.propagator)
            wave = wave * np.exp(1j * self._phase(atoms, *phases))
        return float(np.sum(abs(fft.fft2(wave, norm="ortho")[self.mask]) ** 2))

    def gradient(self, displacement):
        """Signal and its derivative with x and y of every atom, by the adjoint method."""
        members, phase_x, phase_y = self._setup(displacement)
        wave = np.full(self.shape, np.prod(self.shape) ** -0.5, dtype=complex)
        transmissions, waves = [], []
        for t, atoms in enumerate(members):
            if t:
                wave = self._propagate(wave, self.propagator)
            transmissions.append(np.exp(1j * self._phase(atoms, phase_x, phase_y)))
            wave = wave * transmissions[-1]
            waves.append(wave)
        exit_wave = fft.fft2(wave, norm="ortho")
        value = float(np.sum(abs(exit_wave[self.mask]) ** 2))
        adjoint = fft.ifft2(exit_wave * self.mask, norm="ortho")
        result = np.zeros((len(self.numbers), 2))
        dx, dy = (-2j * np.pi * f for f in self.frequency)
        for t in range(len(members) - 1, -1, -1):
            sensitivity = fft.fft2(-2 * (np.conj(adjoint) * waves[t]).imag)
            for z, atoms in members[t]:
                if len(atoms):
                    weight = (
                        self.factors[z] * np.conj(sensitivity) / np.prod(self.shape)
                    )
                    x, y = phase_x[atoms], phase_y[atoms]
                    result[atoms, 0] = np.sum(((x * dx) @ weight) * y, axis=1).real
                    result[atoms, 1] = np.sum((x @ weight) * (y * dy), axis=1).real
            if t:
                adjoint = self._propagate(
                    adjoint * np.conj(transmissions[t]), np.conj(self.propagator)
                )
        return value, result
