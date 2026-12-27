"""Energy filtering and detector averages for a chain."""

import numpy as np
from scipy.constants import electron_volt, hbar
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d
from scipy.special import j1

HBAR_EV_FS = hbar * 1e15 / electron_volt


def sigma(fwhm):
    if not np.isfinite(fwhm) or fwhm <= 0:
        raise ValueError("Energy resolution must be a positive Gaussian FWHM in eV")
    return fwhm / np.sqrt(8 * np.log(2))


def time_grid(fwhm, dt_fs, cutoff):
    if not np.isfinite(dt_fs) or dt_fs <= 0 or not 0 < cutoff < 1:
        raise ValueError("Require dt_fs > 0 and 0 < cutoff < 1")
    stop = HBAR_EV_FS * np.sqrt(-2 * np.log(cutoff)) / sigma(fwhm)
    return dt_fs * np.arange(1 + int(np.ceil(stop / dt_fs)))


def sine_kernel(times_fs, fwhm, *, energy=None, window=None):
    """Transform Im C(t) to signed response, or integrate it analytically over a window."""
    tau = times_fs / HBAR_EV_FS
    scale = -2 * tau[1] / np.pi * np.exp(-0.5 * (sigma(fwhm) * tau) ** 2)
    if window is None:
        return np.sin(np.outer(energy, tau)) * scale
    low, high = window
    if not 0 <= low < high < np.pi / tau[1]:
        raise ValueError("Require increasing loss window below the Nyquist energy")
    x = tau[1:]
    return np.r_[0, (np.cos(low * x) - np.cos(high * x)) / x] * scale


def gaussian_lines(energy, levels, fwhm):
    width = sigma(fwhm)
    return np.exp(-0.5 * (np.subtract.outer(energy, levels) / width) ** 2) / (
        width * np.sqrt(2 * np.pi)
    )


def collection_average(qa, spectra, bounds, efficiency=None):
    """Average a sampled momentum path over a slit, with optional relative efficiencies."""
    qa = np.asarray(qa)
    spectra = np.asarray(spectra)
    if qa.ndim != 1 or len(qa) < 2 or spectra.ndim != 2 or len(spectra) != len(qa):
        raise ValueError("Expected a momentum vector and a [momentum, energy] map")
    low, high = bounds
    if not np.all(np.diff(qa) > 0) or not qa[0] <= low < high <= qa[-1]:
        raise ValueError("Require increasing qa and a slit inside its range")
    weights = np.ones_like(qa) if efficiency is None else np.asarray(efficiency)
    if (
        weights.shape != qa.shape
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):
        raise ValueError("Expected one nonnegative efficiency per momentum")
    grid = np.r_[low, qa[(qa > low) & (qa < high)], high]
    # Interpolate on both slit boundaries, including windows narrower than a grid cell.
    response = interp1d(qa, spectra, axis=0)(grid)
    w = np.interp(grid, qa, weights)
    norm = trapezoid(w, grid)
    if norm <= 0:
        raise ValueError("Slit has zero integrated efficiency")
    return trapezoid(response * w[:, None], grid, axis=0) / norm


def angle_to_qa(angle_mrad, voltage, spacing_angstrom):
    """Small-angle transverse transfer relative to a parallel beam."""
    from quscope.quantum_ctem.quantum_ctem_circuit import relativistic_wavelength

    if (
        not np.isfinite([voltage, spacing_angstrom]).all()
        or min(voltage, spacing_angstrom) <= 0
    ):
        raise ValueError("Require positive voltage and site spacing")
    return (
        2
        * np.pi
        * spacing_angstrom
        * np.asarray(angle_mrad)
        * 1e-3
        / relativistic_wavelength(voltage)
    )


def collection_matrix(model, collection_mrad, voltage):
    """Average cos(qa(i-j))/L across a full zone or a centered circular aperture."""
    n = model.sites
    if collection_mrad is None:
        # Every nonzero integer cosine integrates to zero on [0, pi].
        return np.eye(n) / n
    if (
        not np.isscalar(collection_mrad)
        or not np.isfinite(collection_mrad)
        or collection_mrad <= 0
    ):
        raise ValueError("collection_mrad must be a positive collection semi-angle")
    radius = angle_to_qa(collection_mrad, voltage, model.spacing_angstrom)
    x = radius * np.subtract.outer(np.arange(n), np.arange(n))
    # The normalized Fourier transform of a uniform disk has limit 1 at x = 0.
    return np.divide(2 * j1(x), x, out=np.ones_like(x), where=x != 0) / n
