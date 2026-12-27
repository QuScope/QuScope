"""Momentum scans of return probabilities for a finite reciprocal density probe."""

from dataclasses import dataclass

import numpy as np

from .dispersion import _integer


@dataclass(frozen=True)
class MomentumReturn:
    """The two temperatures can share momenta but need separate normalizations."""

    changes: np.ndarray
    radii: np.ndarray
    calls: np.ndarray
    crossing: np.ndarray


@dataclass(frozen=True)
class MomentumRule:
    """Linear map of independent all-zero proportions onto a momentum grid.

    Rows correspond to grid momenta. Columns refer to q_j = j*pi/(2L-2).
    The weights must be known, up to a separate common factor per temperature.
    Use an independent reciprocity check for chiral Hamiltonians, unsymmetric
    time integration, or momentum-dependent errors.
    """

    nodes: np.ndarray
    momenta: np.ndarray
    weights: np.ndarray
    coefficients: np.ndarray

    def interpolate(self, returns):
        """Apply the rule to [temperature, node, time] without clipping."""
        r = np.asarray(returns)
        if (
            r.ndim != 3
            or r.shape[:2] != (2, len(self.nodes))
            or r.shape[-1] < 1
            or np.iscomplexobj(r)
            or not np.isfinite(r).all()
        ):
            raise ValueError("Expected real finite returns [2, node, time]")
        return np.einsum("bqj,bjt->bqt", self.coefficients, r)

    def estimate(self, hits, shots, *, alpha=0.01, families=1, tolerance=0.0):
        """Bound second minus first across the whole finite grid.

        Assume fixed settings and independent binomial counts across conditions
        and nodes. Grid estimates can share samples. The Hoeffding radii cover
        shot noise only. A separately justified absolute error per change may
        be added as tolerance. No uncertainty in the supplied weights is covered.
        """
        m = _integer(families, "families")
        x = np.asarray(hits)
        n = np.broadcast_to(shots, x.shape)
        if (
            x.dtype.kind not in "iu"
            or n.dtype.kind not in "iu"
            or np.any(n < 1)
            or np.any(x < 0)
            or np.any(x > n)
            or not 0 < alpha < 1
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("Invalid counts or uncertainty settings")
        values = self.interpolate(x / n)
        changes = values[1] - values[0]
        squared = np.einsum("bqj,bjt->qt", self.coefficients**2, 1.0 / n)
        radii = np.sqrt(0.5 * np.log(2 * m * changes.size / alpha) * squared)
        calls = np.where(abs(changes) > radii + tolerance, np.sign(changes), 0).astype(int)
        crossing = (calls.min(axis=1) == -1) & (calls.max(axis=1) == 1)
        return MomentumReturn(changes, radii, calls, crossing)


def momentum_rule(length, momenta, weights):
    """Interpolate an intensity using 2L-1 equally spaced points from 0 to pi.

    For A(q) = sum_x exp(iqx) A_x, define W = ||A||² and C = <A|U|A>.
    If W and C are even in q, both have degree at most L-1 in cos(q).
    Consequently |C|² = W² R has degree at most 2L-2 even though the
    normalized probability R generally has no finite polynomial degree.
    Fixed Hamiltonian, time, transverse parity and filter are essential.
    Supply W at the nodes as [2,2L-1]. Never use the rule through a zero
    of W. The map is conditional on the symmetry and on the supplied W.
    """
    length = _integer(length, "length", 2)
    q, w = np.asarray(momenta), np.asarray(weights)
    k = 2 * length - 1
    if (
        q.ndim != 1
        or not q.size
        or np.iscomplexobj(q)
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or np.any(q > np.pi)
    ):
        raise ValueError("Expected momenta in [0, pi]")
    if w.shape != (2, k) or np.iscomplexobj(w) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Supply positive weights at every node and temperature")
    nodes = np.linspace(0.0, np.pi, k)
    vand = np.cos(np.outer(nodes, np.arange(k)))
    basis = np.cos(np.outer(q, np.arange(k)))
    interp = np.linalg.solve(vand.T, basis.T).T
    # Guard against inconsistent high spatial harmonics before using the rule.
    normalized = w / w.max(axis=1, keepdims=True)
    coeff = np.linalg.solve(vand, normalized.T)
    if np.max(abs(coeff[length:])) > 1e-9:
        raise ValueError("Weights violate the assumed finite reciprocal support")
    target = normalized @ interp.T
    if np.any(target < 1e-10):
        raise ValueError("Unresolved spectral weight on target grid")
    rule = interp[None] * (normalized[:, None] / target[:, :, None]) ** 2
    return MomentumRule(nodes, q.copy(), target * w.max(axis=1, keepdims=True), rule)
