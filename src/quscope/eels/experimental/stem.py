"""Exploratory thin-specimen STEM projections using the QuScope incident probe."""

import numpy as np

from quscope.quantum_ctem.quantum_stem import (
    _focused_probe_k,
    _probe_real,
    relativistic_wavelength,
)

from ..operators import project


def stem_response(
    site_matrix,
    site_pixels,
    scan_pixels,
    q,
    *,
    grid_size,
    pixel_size,
    voltage=200e3,
    convergence_mrad=20.0,
    defocus_ang=0.0,
    cs_mm=0.0,
):
    """Project a reciprocal site spectrum onto the focused probe at each scan point.

    Pixel pairs follow QuScope's two array axes. q contains outgoing transverse
    angular wavevectors (rad/Angstrom) relative to the incident optic axis.
    Returns [position, wavevector, energy] in model units.
    """
    sites, scan = np.asarray(site_pixels), np.asarray(scan_pixels)
    q = np.atleast_2d(np.asarray(q, dtype=float))
    if (
        not isinstance(grid_size, int)
        or grid_size < 1
        or min(pixel_size, voltage, convergence_mrad) <= 0
        or not np.isfinite(
            [pixel_size, voltage, convergence_mrad, defocus_ang, cs_mm]
        ).all()
    ):
        raise ValueError("Invalid grid or probe parameters")
    for pairs in (sites, scan):
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or not len(pairs)
            or pairs.dtype.kind not in "iu"
            or pairs.min() < 0
            or pairs.max() >= grid_size
        ):
            raise ValueError("Expected pairs of integer pixels inside the grid")
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("Expected pairs of finite transverse momenta")
    if (
        np.ndim(site_matrix) != 3
        or site_matrix.shape[:2] != (len(sites), len(sites))
        or not np.allclose(site_matrix, site_matrix.swapaxes(0, 1).conj())
    ):
        raise ValueError("Supply a Hermitian site spectral matrix, e.g. from lehmann")
    aperture = _focused_probe_k(
        grid_size,
        pixel_size,
        relativistic_wavelength(voltage),
        convergence_mrad,
        defocus_ang,
        cs_mm,
    )
    outgoing = np.exp(-1j * pixel_size * (q @ sites.T))
    result = []
    for x, y in scan:
        incident = _probe_real(aperture, x, y)[tuple(sites.T)]
        result.append(project(site_matrix, outgoing * incident).real)
    return np.stack(result)
