"""Calibration of the reduced eight-state hBN benchmark from supplied theory spectra."""

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import nnls

from ..instrument import gaussian_lines

HBN_ANCHORS = (0, 1, 3, 6, 9, 12, 15, 16, 17, 18, 19, 20, 21, 24, 27, 29, 30)
HBN_FWHM = 0.15 * np.sqrt(8 * np.log(2))


def calibrate_hbn(path, energy_ev, spectra, branches_ev):
    """Fit only the 17 theory anchors on the 31-point M–Gamma–K path. Probe is |000>."""
    path, energy_ev, spectra, branches_ev = map(
        np.asarray, (path, energy_ev, spectra, branches_ev)
    )
    if (
        path.shape != (31,)
        or energy_ev.ndim != 1
        or spectra.shape != (31, len(energy_ev))
        or branches_ev.shape != (31, 3)
        or not np.all(np.diff(path) > 0)
        or not np.all(np.diff(energy_ev) > 0)
    ):
        raise ValueError(
            "Expected increasing path and energy, 31 spectra and three branches per point"
        )
    matrices = []
    for j in HBN_ANCHORS:
        levels = np.r_[branches_ev[j], 6.8, 7.6, 8.0, 8.3, 8.6]
        areas, _ = nnls(gaussian_lines(energy_ev, levels, HBN_FWHM), spectra[j])
        if not areas.sum() > 0:
            raise ValueError("Cannot normalize a zero-weight anchor")
        # Householder reflection gives the first basis state the fitted line weights.
        v = np.sqrt(areas / areas.sum())
        v[0] += 1
        rotation = np.eye(8) - 2 * np.outer(v, v) / (v @ v)
        matrices.append((rotation * levels) @ rotation.T)
    return interp1d(path[list(HBN_ANCHORS)], matrices, axis=0)(path)
