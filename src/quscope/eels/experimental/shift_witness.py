"""Lower bounds on redistribution after energy shifts and band selection."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm


def _real(x, ndim):
    a = np.asarray(x)
    if a.ndim != ndim or not a.size or np.iscomplexobj(a) or not np.isfinite(a).all():
        raise ValueError("Expected a finite real array of the stated rank")
    return np.asarray(a, dtype=float)


def shifted_band(signal, margin):
    """Crop all admissible shifts of a histogram padded by margin cells on each side.

    Row 0 corresponds to a blueshift of margin cells. Under a uniform density
    in each cell, shifting by a fraction of a cell mixes adjacent unnormalized
    crops. Their normalized mixture is in the convex hull of these rows.
    """
    s = _real(signal, 1)
    if (
        not isinstance(margin, (int, np.integer))
        or margin < 0
        or 2 * margin >= len(s)
        or (s < 0).any()
    ):
        raise ValueError("Invalid signal or shift range")
    cells = np.lib.stride_tricks.sliding_window_view(s, len(s) - 2 * margin)
    mass = cells.sum(axis=1, keepdims=True)
    if (mass <= 0).any():
        raise ValueError("Unresolved mass")
    return cells / mass


def harmonics(angles):
    """A constant followed by interleaved cosine and sine columns [energy,time]."""
    x = _real(angles, 2)
    return np.column_stack(
        [np.ones(len(x)), np.stack([np.cos(x), np.sin(x)], axis=-1).reshape(len(x), -1)]
    )


@dataclass(frozen=True)
class ShiftWitness:
    values: np.ndarray
    coefficients: np.ndarray
    training_margin: float

    def separation(self, source, target):
        a, b = _real(source, 2), _real(target, 1)
        if (
            a.shape[1] != len(self.values)
            or b.shape != self.values.shape
            or (a < 0).any()
            or (b < 0).any()
            or abs(b.sum() - 1) > 1e-10
            or np.max(abs(a.sum(1) - 1)) > 1e-10
        ):
            raise ValueError("Require normalized source crops and target")
        return float(b @ self.values - np.max(a @ self.values))


def fit_shift_witness(source, target, angles):
    """Fit on independent calibration data. A positive evaluation bounds TV below.

    Maximize the minimum expectation gap against every pre-crop shift.
    The observable lives in the real span of the supplied time quadratures.
    Only its values on this discrete histogram are constrained to [0,1].
    """
    a, b, F = _real(source, 2), _real(target, 1), harmonics(angles)
    if (
        a.shape[1] != len(b)
        or len(F) != len(b)
        or (a < 0).any()
        or (b < 0).any()
        or np.max(abs(a.sum(1) - 1)) > 1e-10
        or abs(b.sum() - 1) > 1e-10
    ):
        raise ValueError("Inputs must be normalized on the same energy grid")
    m, n = F.shape
    if np.linalg.matrix_rank(F) != n:
        raise ValueError("Dependent quadratures")
    A = np.vstack(
        [np.c_[F, np.zeros(m)], np.c_[-F, np.zeros(m)], np.c_[(a - b) @ F, np.ones(len(a))]]
    )
    result = linprog(
        np.r_[np.zeros(n), -1],
        A_ub=A,
        b_ub=np.r_[np.ones(m), np.zeros(m + len(a))],
        bounds=(None, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise ArithmeticError("Could not fit bounded observable")
    c = result.x[:-1].copy()
    y = F @ c
    if y.min() < -1e-7 or y.max() > 1 + 1e-7:
        raise ArithmeticError("Invalid observable range")
    # Enforce the [0,1] range even under small solver feasibility errors.
    c[0] -= min(0.0, y.min())
    c /= max(1.0, (F @ c).max()) * (1 + 1e-14)
    y = F @ c
    return ShiftWitness(y, c, float(np.min((b - a) @ y)))


def ratio_limit(numerator, denominator, noise_num, noise_den, *, tail, upper=False):
    """One-sided Fieller limits on ratios of means with Gaussian channel errors.

    Rows are alternative cropped spectra, columns independent standard normal
    noise sources. Use common columns to represent within-trace correlations.
    Requires a positive true denominator and true expectation in [0,1].
    Return a vacuous limit if the measured denominator is unresolved.
    """
    a, b = _real(numerator, 1), _real(denominator, 1)
    u, v = _real(noise_num, 2), _real(noise_den, 2)
    if u.shape != v.shape or a.shape != b.shape or len(a) != len(u) or not 0 < tail < 0.5:
        raise ValueError("Mismatched shapes or invalid tail")
    z = norm.isf(tail)
    lo = np.zeros(len(a))
    hi = np.ones_like(lo)
    valid = b > z * np.linalg.norm(v, axis=1)
    for _ in range(55):
        x = (lo + hi) / 2
        margin = a - b * x + (1 if upper else -1) * z * np.linalg.norm(u - v * x[:, None], axis=1)
        lo = np.where(margin >= 0, x, lo)
        hi = np.where(margin < 0, x, hi)
    return np.where(valid, hi if upper else lo, 1.0 if upper else 0.0)
