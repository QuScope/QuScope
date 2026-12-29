"""Reference patterns from abTEM, on the same detector pixels."""

import numpy as np

from .circuits import Grid
from .pattern import DiffractionPattern


def abtem_pattern(
    atoms,
    shape,
    voltage: float,
    slice_thickness: float,
    semiangle_mrad: float | None = None,
    position=(0.0, 0.0),
    defocus: float = 0.0,
    cs_mm: float = 0.0,
    tilt_mrad=(0.0, 0.0),
    refine: int = 1,
    parametrization: str = "kirkland",
) -> DiffractionPattern:
    """Pattern of an ASE structure from abTEM's potentials and multislice.

    Args:
        shape: pixels ``(nx, ny)`` of the pattern to compare with.
        semiangle_mrad: convergence semi-angle [mrad], or ``None`` for a parallel beam.
        refine: factor between abTEM's grid and ``shape``. abTEM interpolates atoms between
                pixels linearly, which weakens large angles; use 2 or more for displaced atoms.

    abTEM removes scattering beyond two thirds of the largest angle on its grid.
    """
    import abtem

    if int(refine) != refine or refine < 1:
        raise ValueError("refine must be a positive integer")
    grid = Grid(shape, atoms.cell.lengths()[:2], voltage)
    gpts = tuple(refine * n for n in grid.shape)
    with abtem.config.set({"precision": "float64", "diagnostics.progress_bar": False}):
        potential = abtem.Potential(
            atoms,
            gpts=gpts,
            slice_thickness=slice_thickness,
            projection="infinite",
            parametrization=parametrization,
        )
        if semiangle_mrad is None:
            beam = abtem.PlaneWave(energy=voltage, tilt=tuple(tilt_mrad))
            exit_wave = beam.multislice(potential)
        else:
            beam = abtem.Probe(
                energy=voltage,
                semiangle_cutoff=semiangle_mrad,
                soft=False,
                C10=defocus,
                C30=cs_mm * 1e7,
                tilt=tuple(tilt_mrad),
            )
            beam.grid.match(potential)
            exit_wave = beam.multislice(potential, scan=tuple(position))
        pattern = exit_wave.diffraction_patterns(max_angle=None, parity="same")
        intensity = np.asarray(pattern.compute().array, dtype=float)
    window = tuple(
        slice((full - n) // 2, (full + n) // 2)
        for full, n in zip(gpts, grid.shape, strict=True)
    )
    if semiangle_mrad is None:
        intensity = intensity / intensity.sum()
    return DiffractionPattern(intensity[window], grid)


def residual(
    pattern: DiffractionPattern, reference: DiffractionPattern, max_angle_mrad: float
) -> float:
    """Summed absolute difference up to an angle, relative to the reference."""
    if pattern.grid.shape != reference.grid.shape:
        raise ValueError("the patterns have different shapes")
    near = reference.radius_mrad <= max_angle_mrad
    difference = np.abs(pattern.intensity - reference.intensity)[near].sum()
    return float(difference / reference.intensity[near].sum())
