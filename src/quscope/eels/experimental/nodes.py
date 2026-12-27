"""Momentum rules on chosen nodes, and a reciprocity check from counts."""

from dataclasses import dataclass

import numpy as np

from .dispersion import _integer
from .momentum import MomentumRule


@dataclass(frozen=True)
class NodeDesign:
    """A momentum rule on custom nodes with two measures of its sensitivity.

    condition is the 2-norm condition number of the cosine collocation matrix.
    amplification [temperature, target] is the Euclidean norm of each row of
    coefficients: the factor by which equal, independent node errors grow in
    the interpolated return. It is at least 1 at a node of constant weight.
    """

    rule: MomentumRule
    condition: float
    amplification: np.ndarray


def node_design(length, momenta, weights, cosines, *, max_condition=1e6):
    """Build the rule of momentum_rule on 2L-1 chosen values of cos(q).

    Give cosines strictly decreasing in [-1, 1], so the nodes run from small
    to large q, and weights [2, 2L-1] in that order. The assumptions are those
    of momentum_rule. A design whose condition number exceeds max_condition is
    rejected. With the default nodes cos(j pi/(2L-2)) this returns the
    coefficients of momentum_rule.
    """
    length = _integer(length, "length", 2)
    k = 2 * length - 1
    q, w, x = np.asarray(momenta), np.asarray(weights), np.asarray(cosines)
    if (
        q.ndim != 1
        or not q.size
        or np.iscomplexobj(q)
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or np.any(q > np.pi)
    ):
        raise ValueError("Expected momenta in [0, pi]")
    if (
        x.shape != (k,)
        or np.iscomplexobj(x)
        or not np.isfinite(x).all()
        or np.any(abs(x) > 1)
        or np.any(np.diff(x) >= 0)
    ):
        raise ValueError(f"Expected {k} strictly decreasing cosines in [-1, 1]")
    if (
        w.shape != (2, k)
        or np.iscomplexobj(w)
        or not np.isfinite(w).all()
        or np.any(w <= 0)
    ):
        raise ValueError("Supply positive weights at every node and temperature")
    if not np.isfinite(max_condition) or max_condition <= 1:
        raise ValueError("Invalid condition limit")
    nodes = np.arccos(x)
    vand = np.cos(np.outer(nodes, np.arange(k)))
    condition = float(np.linalg.cond(vand))
    if not condition <= max_condition:
        raise ValueError(
            f"Node design is singular or ill conditioned ({condition:.3g})"
        )
    basis = np.cos(np.outer(q, np.arange(k)))
    interp = np.linalg.solve(vand.T, basis.T).T
    normalized = w / w.max(axis=1, keepdims=True)
    coeff = np.linalg.solve(vand, normalized.T)
    if np.max(abs(coeff[length:])) > 1e-9 * max(1.0, condition / k):
        raise ValueError("Weights violate the assumed finite reciprocal support")
    target = normalized @ interp.T
    if np.any(target < 1e-10):
        raise ValueError("Unresolved spectral weight on target grid")
    coefficients = interp[None] * (normalized[:, None] / target[:, :, None]) ** 2
    rule = MomentumRule(
        nodes, q.copy(), target * w.max(axis=1, keepdims=True), coefficients
    )
    return NodeDesign(rule, condition, np.linalg.norm(coefficients, axis=2))


def reciprocity_margin(forward_hits, backward_hits, shots, *, alpha=0.01):
    """Compare all-zero counts taken at +q and -q with otherwise equal settings.

    Returns the simultaneous Hoeffding radius minus the largest difference of
    proportions. A negative margin shows the return is not even in q, so the
    momentum rules do not apply. A positive margin only fails to find a
    difference at the momenta, times and shot counts supplied.
    """
    a, b = np.asarray(forward_hits), np.asarray(backward_hits)
    if a.shape != b.shape or not a.size:
        raise ValueError("Expected matching count arrays")
    n = np.broadcast_to(shots, a.shape)
    if (
        a.dtype.kind not in "iu"
        or b.dtype.kind not in "iu"
        or n.dtype.kind not in "iu"
        or np.any(n < 1)
        or np.any(a < 0)
        or np.any(b < 0)
        or np.any(a > n)
        or np.any(b > n)
        or not 0 < alpha < 1
    ):
        raise ValueError("Invalid counts or significance level")
    radius = np.sqrt(np.log(2 * a.size / alpha) / n)
    return float(np.min(radius - abs(a - b) / n))
