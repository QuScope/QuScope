"""Quadratic control variate for a detector signal.

q(x) = g x + (x' H x - tr(H S)) / 2, with x the lateral displacements and S their
covariance, has zero mean under the sampling distribution for any g and H. Subtracting it
never biases an average. g and H are fitted to adjoint gradients, whose model is g + H x.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .signal import DetectorSignal


@dataclass(frozen=True)
class QuadraticControl:
    linear: np.ndarray
    hessian: np.ndarray
    expectation: float  # tr(H S)

    def __call__(self, displacement: np.ndarray) -> float:
        x = displacement[:, :2].ravel()
        return float(self.linear @ x + 0.5 * (x @ self.hessian @ x - self.expectation))


def lateral_symmetries(signal: DetectorSignal, rms: np.ndarray) -> list:
    """Lateral operations that leave the specimen and detector unchanged.

    Returns (rotation, permutation) pairs: atom i moves to atom permutation[i]. Only cell
    translations and the operations of 4mm or 2mm along the beam are tried. A missed
    symmetry makes the control less precise, never the average biased.
    """
    lengths, positions = signal.lengths[:2], signal.positions
    quarter, mirror = np.array([[0, -1], [1, 0]]), np.diag([1, -1])
    rotations = [np.eye(2, dtype=int)]
    if not any(signal.center_mrad):
        square = np.isclose(*lengths, rtol=1e-9) and signal.shape[0] == signal.shape[1]
        rotations = [
            np.linalg.matrix_power(quarter, turns) @ flip
            for turns in (range(4) if square else (0, 2))
            for flip in (np.eye(2, dtype=int), mirror)
        ]
    kinds = np.unique(
        np.column_stack([signal.numbers, rms]), axis=0, return_inverse=True
    )[1]
    kinds = kinds.ravel()
    labels = np.column_stack([kinds, np.round(positions[:, 2], 4)])
    _, group, sizes = np.unique(labels, axis=0, return_inverse=True, return_counts=True)
    targets = np.flatnonzero(group.ravel() == np.argmin(sizes))

    def wrap(points):
        points = points % lengths
        return np.where(points >= lengths, 0.0, points)

    tree = cKDTree(
        np.column_stack([wrap(positions[:, :2]), positions[:, 2]]),
        boxsize=[*lengths, 0],
    )
    operations = []
    for rotation in rotations:
        moved = positions[:, :2] @ rotation.T
        for target in targets:
            shifted = wrap(moved + positions[target, :2] - moved[targets[0]])
            distance, image = tree.query(np.column_stack([shifted, positions[:, 2]]))
            if (
                distance.max() < 1e-3
                and np.array_equal(kinds[image], kinds)
                and len(np.unique(image)) == len(image)
            ):
                operations.append((rotation, image))
    return operations


def fit_control(
    signal: DetectorSignal,
    displacements: np.ndarray,
    gradients: np.ndarray,
    covariance: np.ndarray,
    rms: np.ndarray,
) -> QuadraticControl:
    """Least squares gradient = g + H x over all symmetry images of the training set.

    ``displacements`` and ``gradients`` have shape (samples, atoms, 2). The fit uses
    whitened coordinates, so that its small ridge weights all sampled directions equally.
    """
    samples, size = len(displacements), displacements.shape[1] * 2
    x, y = displacements.reshape(samples, size), gradients.reshape(samples, size)
    gram, cross, sum_x, sum_y = x.T @ x, y.T @ x, x.sum(axis=0), y.sum(axis=0)
    total = [np.zeros_like(a) for a in (gram, cross, sum_x, sum_y)]
    operations = lateral_symmetries(signal, rms)
    source = np.arange(size).reshape(-1, 2)
    for rotation, permutation in operations:
        # Each operation permutes components and flips signs, so the sums over an image are
        # the original sums with rows and columns reordered.
        order = np.empty_like(source)
        order[permutation] = source[:, np.argmax(abs(rotation), axis=1)]
        order, signs = order.ravel(), np.tile(rotation.sum(axis=1), size // 2)
        block, flips = np.ix_(order, order), np.outer(signs, signs)
        total[0] += gram[block] * flips
        total[1] += cross[block] * flips
        total[2] += sum_x[order] * signs
        total[3] += sum_y[order] * signs
    gram, cross, sum_x, sum_y = total
    count = samples * len(operations)
    centered_gram = gram - np.outer(sum_x, sum_x) / count
    centered_cross = cross - np.outer(sum_y, sum_x) / count
    if covariance.ndim == 1:
        scale = np.sqrt(covariance)
        centered_gram = centered_gram / np.outer(scale, scale)
        centered_cross = centered_cross * np.outer(scale, 1 / scale)
    else:
        values, vectors = np.linalg.eigh(covariance)
        kept = values > 1e-10 * values[-1]
        vectors, scale = vectors[:, kept], np.sqrt(values[kept])
        root, whiten = (vectors * scale) @ vectors.T, (vectors / scale) @ vectors.T
        centered_gram = whiten @ centered_gram @ whiten
        centered_cross = root @ centered_cross @ whiten
    ridge = 1e-3 * np.trace(centered_gram) / size
    hessian = np.linalg.solve(centered_gram + ridge * np.eye(size), centered_cross.T).T
    if covariance.ndim == 1:
        hessian = hessian / np.outer(scale, scale)
        hessian = (hessian + hessian.T) / 2
        expectation = float(np.diag(hessian) @ covariance)
    else:
        hessian = whiten @ hessian @ whiten
        hessian = (hessian + hessian.T) / 2
        expectation = float(np.sum(hessian * covariance))
    return QuadraticControl((sum_y - hessian @ sum_x) / count, hessian, expectation)
