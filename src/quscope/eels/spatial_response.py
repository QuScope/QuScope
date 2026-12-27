"""Project charge integrals and propagate shared-shot covariance."""

from dataclasses import dataclass

import numpy as np

from .operators import project


@dataclass(frozen=True)
class SpatialAreas:
    values: np.ndarray
    covariance: np.ndarray | None

    @property
    def standard_errors(self):
        if self.covariance is None:
            return None
        return np.sqrt(np.maximum(0, np.diag(self.covariance)))


def charge_coefficients(products, n_sources):
    """Map [projection, source, detector] weights onto measured spin occupations."""
    # Each mirrored column is the same random variable with reversed detectors.
    # Fold it into the measured column before propagating variances.
    if n_sources < products.shape[1]:
        products = (products + products[:, ::-1, ::-1])[:, :n_sources]
    return np.tile(products, (1, 1, 2))


def integrate(signal, covariance, weights, kernel):
    weights = np.atleast_2d(weights)
    values = project(signal.sum(axis=0), weights).real @ kernel
    if covariance is None:
        return SpatialAreas(values, None)
    products = (weights[:, :, None] * weights[:, None, :].conj()).real
    coeff = charge_coefficients(products, len(covariance))
    area_cov = np.einsum(
        "aji,jtik,bjk,t->ab", coeff, covariance, coeff, kernel**2, optimize=True
    )
    return SpatialAreas(values, area_cov)
