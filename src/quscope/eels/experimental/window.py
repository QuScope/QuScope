"""Bounded spectral fractions from real-time quadratures on a known energy grid."""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import linprog

from .dispersion import HBAR_EV_FS, _integer, _positive, _vector


def _real(x, name):
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real")
    return _vector(x, name)


def _angles(size, degree):
    return np.pi * (np.arange(size) + 0.5)[:, None] * np.arange(degree + 1) / size


@dataclass(frozen=True)
class WindowEstimate:
    value: float
    truncation: float
    shot_radius: float

    @property
    def interval(self):
        half = self.truncation + self.shot_radius
        return self.value - half, self.value + half


@dataclass(frozen=True)
class WindowPlan:
    """Constant and positive-time coefficients, shots and grid error."""

    coefficients: np.ndarray
    shots: np.ndarray
    grid_error: float
    dt_fs: float

    def estimate(self, plus, contrast=None, *, alpha=0.01):
        """Estimate a signed combination of independently sampled records.

        plus[i,k] is the number of +1 outcomes for positive lag k+1 in
        record i. Reused records must first be combined into a single row
        with the net contrast coefficient. The interval is pointwise under
        stationary independent binary sampling, conditional on a fixed
        spectral measure for each input, with no implementation bias.
        """
        x = np.asarray(plus)
        if x.ndim == 1:
            x = x[None, :]
        if (
            x.ndim != 2
            or x.dtype.kind not in "iu"
            or x.shape[1] != len(self.shots)
            or np.any(x < 0)
            or np.any(x > self.shots)
            or not 0 < alpha < 1
        ):
            raise ValueError(
                "Require valid binary counts at all positive lags and 0 < alpha < 1"
            )
        w = _real([1.0] if contrast is None else contrast, "contrast")
        if len(w) != len(x):
            raise ValueError("One contrast coefficient per independent record")
        a = self.coefficients
        value = w @ (a[0] + (2.0 * x / self.shots - 1) @ a[1:])
        variance_bound = (w @ w) * np.sum(a[1:] ** 2 / self.shots)
        return WindowEstimate(
            float(value),
            float(np.abs(w).sum() * self.grid_error),
            float(np.sqrt(2 * np.log(2 / alpha) * variance_bound)),
        )


def plan_window(window, bandwidth_ev, degree, shots, *, alpha=0.01):
    """Choose a short cosine expansion for a normalized positive spectral measure.

    The grid consists of M midpoints of [E0,E0+bandwidth_ev]. Supply one
    desired weight in [0,1] per midpoint. At lag k, measure the real part of
    the return in the E0 rotating frame at k*pi*hbar/bandwidth_ev. The
    constant term is exact. Minimize the worst midpoint error plus a
    Hoeffding penalty proportional to the L1 norm of the remaining terms.
    Allocating one shot per lag and splitting the rest by absolute coefficient
    makes the penalty an upper bound for one record even after rounding.
    Off-grid response, leakage, state loading and gate errors require
    separate checks. A direct probability measurement can be cheaper if the
    energy eigenbasis is already available.
    """
    target = _real(window, "window")
    n = _integer(degree, "degree")
    budget = _integer(shots, "shots", n + 1)
    width = _positive(bandwidth_ev, "bandwidth_ev")
    if (
        n >= len(target)
        or not 0 < alpha < 1
        or np.min(target) < 0
        or np.max(target) > 1
    ):
        raise ValueError(
            "Require more grid points than lags, weights in [0,1] and 0 < alpha < 1"
        )
    basis = np.cos(_angles(len(target), n))
    # Unknowns are c0, positive and negative parts of c1..cn, and the error.
    matrix = np.column_stack([basis, -basis[:, 1:]])
    penalty = np.sqrt(2 * np.log(2 / alpha) / (budget - n))
    fit = linprog(
        np.r_[0, np.full(2 * n, penalty), 1],
        A_ub=np.column_stack([np.vstack([matrix, -matrix]), -np.ones(2 * len(target))]),
        b_ub=np.r_[target, -target],
        bounds=[(None, None)] + [(0, None)] * (2 * n + 1),
        method="highs",
    )
    if not fit.success:
        raise ArithmeticError(fit.message)
    coeff = np.r_[fit.x[0], fit.x[1 : n + 1] - fit.x[n + 1 : -1]]
    error = float(np.max(abs(basis @ coeff - target)))
    weights = np.abs(coeff[1:])
    if not weights.any():
        weights[:] = 1
    quota = (budget - n) * weights / weights.sum()
    counts = 1 + np.floor(quota).astype(int)
    counts[
        np.argsort(-(quota - np.floor(quota)), kind="stable")[: budget - counts.sum()]
    ] += 1
    counts.flags.writeable = coeff.flags.writeable = False
    return WindowPlan(coeff, counts, error, float(np.pi * HBAR_EV_FS / width))


def window_circuit(probabilities, lag, *, measure=True):
    """Hadamard test of the midpoint-grid return, using classical state loading.

    This is a calibration circuit for testing the readout estimator. Index
    register amplitudes are square roots of the supplied probabilities.
    Controlled phases directly implement the requested lag on this diagonal
    model. They do not represent the cost of general many-body evolution.
    """
    p = _real(probabilities, "probabilities")
    n = len(p)
    if n < 2 or n & (n - 1) or np.min(p) < 0 or abs(p.sum() - 1) > 1e-10:
        raise ValueError("Require normalized probabilities on a power-of-two grid")
    k = _integer(lag, "lag", 0)
    bits = n.bit_length() - 1
    qc = QuantumCircuit(bits + 1, int(measure))
    qc.prepare_state(np.sqrt(p / p.sum()), list(range(bits)))
    qc.h(bits)
    theta = -np.pi * k / n
    qc.p(theta / 2, bits)
    for j in range(bits):
        qc.cp(theta * (1 << j), bits, j)
    qc.h(bits)
    if measure:
        qc.measure(bits, 0)
    return qc
