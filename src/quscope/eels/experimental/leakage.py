"""Classical check of a truncation bound for real symmetric Hamiltonians."""

import numpy as np
from scipy.special import wofz


def omitted_shift_bound(
    matrix_ev, omitted, delta_ev, energy_ev, *, hwhm_ev, resolution_ev=0.0, probe=0
):
    """Spectrum of the reduced-shift model and an absolute error bound in 1/eV.

    matrix_ev contains the retained shifts at the target momentum. Adding
    delta_ev on all omitted diagonals defines the full problem. The truncation
    bound applies to the exact resolvent with Lorentzian HWHM eta, optionally
    followed by a Gaussian resolution convolution. It does not bound time
    discretization, shot noise, state preparation or the material model.

    A classical eigendecomposition implements this audit. It is deliberately
    separate from the return measurement circuits.
    """
    h = np.asarray(matrix_ev)
    e = np.asarray(energy_ev, float)
    if (
        h.ndim != 2
        or h.shape[0] != h.shape[1]
        or not h.size
        or not np.isrealobj(h)
        or not np.isfinite(h).all()
        or not np.allclose(h, h.T, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected a real symmetric matrix")
    if not e.size or e.ndim != 1 or not np.isfinite(e).all():
        raise ValueError("Expected finite energy grid")
    if (
        not np.isfinite([hwhm_ev, resolution_ev, delta_ev]).all()
        or hwhm_ev <= 0
        or resolution_ev < 0
    ):
        raise ValueError(
            "Require positive Lorentzian half width and nonnegative Gaussian FWHM"
        )
    ids = list(omitted)
    if len(set(ids)) != len(ids) or any(
        not isinstance(i, int | np.integer) or i < 0 or i >= len(h)
        for i in [probe, *ids]
    ):
        raise ValueError("Check probe and omitted indices")
    lam, u = np.linalg.eigh(h)
    z = e[:, None] - lam + 1j * hwhm_ev
    if resolution_ev:
        sigma = resolution_ev / np.sqrt(8 * np.log(2))
        g = -1j * np.sqrt(np.pi / 2) * wofz(z / (np.sqrt(2) * sigma)) / sigma
    else:
        g = 1 / z
    density = -g.imag @ (u[probe] ** 2) / np.pi
    if not ids or delta_ev == 0.0:
        return density, np.zeros_like(e)
    # The Gaussian average of g_i g_j* is the average of g_i - g_j*
    # divided by lambda_i - lambda_j - 2i eta. Sum the conjugate pair.
    amplitudes = u[ids] * u[probe]
    gram = amplitudes.T @ amplitudes
    coefficients = (gram / (lam[:, None] - lam - 2j * hwhm_ev)).sum(axis=1)
    leakage = 2 * (g @ coefficients).real
    if leakage.min() < -1.0e-10:
        raise ArithmeticError("Numerical cancellation in projected resolvent norm")
    bound = (
        abs(delta_ev) * (1 + abs(delta_ev) / hwhm_ev) * np.maximum(0.0, leakage) / np.pi
    )
    return density, bound
