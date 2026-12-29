"""4D STEM: a diffraction pattern at every probe position."""

from dataclasses import dataclass

import numpy as np

from quscope.quantum_cten.backends import Backend

from .circuits import Grid, multislice, probe, to_detector
from .pattern import DiffractionPattern, on_detector, probabilities

@dataclass(frozen=True)
class Scan4D:
    """Patterns of a scan as fractions of the incident beam.

    ``intensity`` has shape ``(*scan, nx, ny)``, ``positions`` has shape ``(*scan, 2)`` in
    Angstrom, and ``shots`` is the number of electrons per position (``None`` if exact).
    """

    intensity: np.ndarray
    positions: np.ndarray
    grid: Grid
    shots: int | None = None

    def __getitem__(self, index) -> DiffractionPattern:
        """Pattern at one scan position."""
        intensity = self.intensity[index]
        if intensity.shape != self.grid.shape:
            raise IndexError("give one index per scan axis")
        return DiffractionPattern(intensity, self.grid, self.shots)

    def detector_image(self, inner_mrad: float, outer_mrad: float) -> np.ndarray:
        """Signal of an annular or round detector at every position."""
        if not 0 <= inner_mrad <= outer_mrad:
            raise ValueError("the detector needs 0 <= inner_mrad <= outer_mrad")
        radius = np.fft.fftshift(self.grid.angle_mrad)
        inside = (radius >= inner_mrad) & (radius <= outer_mrad)
        return self.intensity[..., inside].sum(axis=-1)

    def center_of_mass(self) -> np.ndarray:
        """Mean scattering angle ``(x, y)`` at every position [mrad], shape ``(*scan, 2)``.

        This is the deflection of the beam. It points towards the nearest atomic columns,
        and for a thin specimen it follows the gradient of the projected potential, averaged
        over the probe.
        """
        scale = 1e3 * self.grid.wavelength
        axes = [scale * np.fft.fftshift(k) for k in self.grid.frequencies]
        # The outermost row and column stand for both +k and -k, so they cancel.
        axes[0][0, :] = axes[1][:, 0] = 0
        total = self.intensity.sum(axis=(-2, -1))
        return np.stack(
            [(self.intensity * axis).sum(axis=(-2, -1)) / total for axis in axes],
            axis=-1,
        )

def scan_positions(extent, points) -> np.ndarray:
    """Regular scan ``(nx, ny, 2)`` over ``extent`` [Angstrom], without the far edges."""
    axes = [
        np.arange(count) * length / count
        for length, count in zip(extent, points, strict=True)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

def simulate_4dstem(
    potentials,
    extent,
    voltage: float,
    slice_thickness: float,
    semiangle_mrad: float,
    positions,
    defocus: float = 0.0,
    cs_mm: float = 0.0,
    shots: int | None = None,
    seed: int | None = None,
    backend: Backend | None = None,
) -> Scan4D:
    """CBED pattern at every probe position, one circuit each.

    Args:
        positions: probe centres [Angstrom], shape ``(*scan, 2)``; see ``scan_positions``.
        shots: electrons per position. ``None`` returns exact probabilities.
        seed: seed of the first position; it increases by one per position.

    The remaining arguments are those of ``simulate_cbed``.
    """
    positions = np.asarray(positions, dtype=float)
    if positions.ndim < 1 or positions.shape[-1] != 2 or not positions.size:
        raise ValueError("positions need shape (..., 2)")
    grid = Grid(np.shape(potentials)[-2:], extent, voltage)
    # Everything after the probe is the same circuit at every position.
    rest = multislice(grid, potentials, slice_thickness).compose(to_detector(grid))
    patterns, total = [], None
    for index, position in enumerate(positions.reshape(-1, 2)):
        circuit = probe(
            grid, semiangle_mrad, position=position, defocus=defocus, cs_mm=cs_mm
        )
        circuit.compose(rest, inplace=True)
        this_seed = None if seed is None else seed + index
        values, total = probabilities(circuit, shots, this_seed, backend)
        patterns.append(on_detector(values, grid)[0])
    intensity = np.reshape(patterns, (*positions.shape[:-1], *grid.shape))
    return Scan4D(intensity, positions, grid, total)


