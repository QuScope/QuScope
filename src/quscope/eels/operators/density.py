"""Spatial probes for a chain with dimensionless momentum qa."""

import numpy as np


def plane_waves(sites, qa):
    x = np.arange(sites) - (sites - 1) / 2
    return np.exp(1j * np.outer(qa, x)) / np.sqrt(sites)


def parity_weights(sites, qa=np.pi / 2):
    """Even and odd phase components, scaled so their mean response is the qa projection."""
    wave = plane_waves(sites, [qa])[0]
    return np.sqrt(2) * np.stack([wave.real, wave.imag])


def project(matrix, weights):
    """Contract w* S w for each row of weights, retaining the final energy or time axis."""
    w = np.asarray(weights)
    if (
        w.ndim not in (1, 2)
        or w.shape[-1] != matrix.shape[-2]
        or not np.isfinite(w).all()
    ):
        raise ValueError("Expected finite weights with one entry per site")
    return np.einsum("...i,ijt,...j->...t", w.conj(), matrix, w, optimize=True)


def mixed_response(matrix, qa, qa_prime):
    """Fourier transform both indices of a site matrix to [q, q', energy]."""
    left = plane_waves(matrix.shape[0], qa)
    right = plane_waves(matrix.shape[1], qa_prime)
    return np.einsum("ai,ije,bj->abe", left.conj(), matrix, right, optimize=True)
