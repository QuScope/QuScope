"""Directional tests of predeclared response changes across implementations."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .dispersion import _integer, _positive
from .dynamics import _array, _interval, _remove_shared


@dataclass(frozen=True)
class ResponseWitness:
    """One contrast with simultaneous bounds on its signed mean."""

    origin: str
    alternative: str
    projection: float
    radius: float
    allowance: float
    excluded: bool


@dataclass(frozen=True)
class WitnessAudit:
    """Non-rejection of a response is not validation of its physical cause."""

    possible: tuple[str, ...]
    excluded: tuple[str, ...]
    witnesses: tuple[ResponseWitness, ...]
    controls: tuple[dict, ...]
    outcome: str


def affine_weights(known):
    """Rows of the linear map from controls to complex offset and gain per lag."""
    z = _array(known, 2)
    v = z - z.mean(axis=0)
    power = np.sum(abs(v) ** 2, axis=0)
    if len(z) < 3 or np.min(power) < 1e-8:
        raise ValueError("Use three or more known controls with contrast at every lag")
    gain = v.conj() / power
    return 1 / len(z) - z.mean(axis=0) * gain, gain


def response_witnesses(
    forecasts,
    known,
    signals,
    controls,
    shots,
    *,
    bias_rms,
    control_tolerance,
    alpha=0.01,
):
    """Test fixed predictions with directional residuals and shared controls.

    Forecasts have axes (cell, momentum, lag). Known controls are (control, lag).
    Use decoded X+iY records of shape (cell, half, row, lag) with independent
    stationary binary shots per quadrature and half. Training and validation
    must be disjoint. All forecasts and the choice of cells must be fixed
    before seeing any validation record. The same controls may serve every
    signal within a cell. Do not repeat their shot counts as independent.

    For f versus h project y - offset - gain*f onto the unit real direction
    h-f, using only differing cells. Fit both nuisance terms linearly from
    controls. Sum coefficients on shared controls BEFORE computing the noise
    radius. Under f, permit additional mean error of bias_rms per signal
    entry in RMS over each active subset. The rate alpha covers these
    one-sided tests and two control gates per cell in this call. The bounds
    concern measured projections, conditional on the training data.
    """
    n = _integer(shots, "shots")
    tol = _positive(control_tolerance, "control_tolerance")
    if not 0 < alpha < 1 or not np.isfinite(bias_rms) or bias_rms < 0:
        raise ValueError("Invalid error budget")
    if len(forecasts) < 2 or not all(isinstance(k, str) and k for k in forecasts):
        raise ValueError("Require at least two named forecasts")
    z = _array(known, 2)
    off, gain = affine_weights(z)
    y = _array(signals, 4, True)
    c = _array(controls, 4, True)
    cells, halves, q, lags = y.shape
    if halves != 2 or c.shape != (cells, 2, *z.shape) or lags != z.shape[1]:
        raise ValueError("Check cell, half, row and lag dimensions")
    for a in (np.asarray(signals), np.asarray(controls)):
        if (
            np.shares_memory(a[:, 0], a[:, 1])
            or any(np.shares_memory(b, d) for b, d in combinations(a, 2))
            or any(
                np.shares_memory(a, np.asarray(f)) for f in (known, *forecasts.values())
            )
        ):
            raise ValueError("Require independent forecasts and disjoint shots")
    if np.shares_memory(np.asarray(signals), np.asarray(controls)):
        raise ValueError("Use disjoint controls")
    models = {k: _array(v, 3) for k, v in forecasts.items()}
    if any(v.shape != (cells, q, lags) for v in models.values()):
        raise ValueError("Require one template per cell, momentum and lag")
    tail = alpha / (len(models) * (len(models) - 1) + 2 * cells)
    limits = []
    for obs in c:
        contrast = _interval(obs - obs.mean(axis=1, keepdims=True), z.size, n, tail)
        residual = _interval(_remove_shared(obs, z), z.size, n, tail)
        limits.append(
            {
                "visibility": contrast.lower,
                "residual": residual.upper,
                "passed": contrast.lower > tol and residual.upper <= tol,
            }
        )
    if not all(u["passed"] for u in limits):
        return WitnessAudit((), (), (), tuple(limits), "control_failure")
    s, aux = y.mean(axis=1), c.mean(axis=1)
    results = []
    for key, f in models.items():
        for alt, h in models.items():
            diff = h - f
            scale = np.linalg.norm(diff)
            if scale < 1e-12:
                continue
            active = np.count_nonzero(np.any(diff != 0, axis=(1, 2)))
            d = diff.conj() / scale
            # Re(sum d*y + w*c), valid also for complex gain and offset.
            w = -(
                np.sum(d, axis=1)[:, None, :] * off
                + np.sum(d * f, axis=1)[:, None, :] * gain
            )
            rms = np.sqrt(active * q * lags)
            projection = float((np.sum(d * s) + np.sum(w * aux)).real / rms)
            radius = float(
                np.sqrt(np.log(1 / tail) * (1 + np.vdot(w, w).real) / n) / rms
            )
            results.append(
                ResponseWitness(
                    key,
                    alt,
                    projection,
                    radius,
                    float(bias_rms),
                    bool(projection > radius + bias_rms),
                )
            )
    bad = tuple(k for k in models if any(t.origin == k and t.excluded for t in results))
    possible = tuple(k for k in models if k not in bad)
    outcome = (
        "isolated"
        if len(possible) == 1
        else "unresolved"
        if possible
        else "unexplained"
    )
    return WitnessAudit(possible, bad, tuple(results), tuple(limits), outcome)
