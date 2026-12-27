"""Finite-q form factors from sampled transition densities."""

from math import factorial

import numpy as np


def transition_form_factor(positions, transition_weights, q, *, order=None):
    """Sum rho_r exp(i q.r), or return the Cartesian term of one specified order.

    Coordinates use Angstroms, q uses radians/Angstrom. Each complex transition
    weight includes its quadrature volume. Order 1 is dipole and 2 is quadratic.
    """
    positions, q = (
        np.asarray(positions, dtype=float),
        np.atleast_2d(np.asarray(q, dtype=float)),
    )
    weights = np.asarray(transition_weights, dtype=complex)
    if (
        positions.ndim != 2
        or q.ndim != 2
        or positions.shape[1] != q.shape[1]
        or weights.shape != (len(positions),)
        or not all(np.isfinite(x).all() for x in (positions, weights, q))
    ):
        raise ValueError(
            "Expected matching coordinate dimensions and one finite weight per position"
        )
    phase = 1j * (q @ positions.T)
    if order is None:
        return np.exp(phase) @ weights
    if not isinstance(order, int) or order < 0:
        raise ValueError("order must be a nonnegative integer")
    return (phase**order / factorial(order)) @ weights
