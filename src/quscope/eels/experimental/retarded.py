"""One ancilla quadrature for a Hermitian density probe and a retarded response."""

import numpy as np

from .dispersion import _integer, _positive, _vector, loss_kernel


def retarded_response(sine, q_rad, energy_ev, dt_fs, *, weight, coupling_ev, hwhm_ev):
    """Return complex susceptibility and d/dJ using a single real time series.

    sine[n] = Im <b|exp[-i(H-E_g)t_n/hbar]|b>, including sine[0]=0.
    Use the imaginary Hadamard test with the ground energy phase only. With
    an additional rotating frame, rotate the readout axis back on the ancilla.
    Use for a Hermitian probe or equal conjugate channels. A general dynamic
    structure factor cannot be reconstructed from a commutator alone.

    The transverse dressing uses interchain RPA, keeping the isolated unit
    fixed. Apply any instrument convolution after dressing. The frequency grid
    must be resolved without folding in the unrotated frame.
    """
    y = np.asarray(sine)
    if np.iscomplexobj(y):
        raise ValueError("Supply the real-valued imaginary quadrature")
    y = _vector(y, "sine")
    if y[0] != 0 or not np.isfinite(coupling_ev):
        raise ValueError("Require sine[0]=0 and finite coupling")
    k = loss_kernel(
        energy_ev,
        len(y) - 1,
        dt_fs,
        reference_ev=0.0,
        hwhm_ev=_positive(hwhm_ev, "hwhm_ev"),
    )
    unit = 2 * np.pi * _positive(weight, "weight") * (k @ y)
    v = 2 * np.cos(_vector(q_rad, "q_rad"))[:, None]
    denominator = 1 - coupling_ev * v * unit
    if np.any(np.abs(denominator) < 1e-12):
        raise ArithmeticError("Unresolved pole in the coupled susceptibility")
    chi = unit / denominator
    return chi, v * chi**2


def retarded_allocation(
    sensitivity, steps, budget, step_budget, *, pilot_hits=None, pilot_shots=0
):
    """Allocate production shots subject to a propagation and total shot cap.

    sensitivity[i] is a precomputed nonnegative column norm for the linear
    loss, e.g. |Richardson coefficient| times norm(Im K[:,i]). steps[i]
    counts the propagation steps for one shot. Optional pilot_hits counts
    +1 outcomes from pilot_shots per time. Pilots debit both caps. Use only
    fresh production outcomes for reconstruction. The proxy minimizes the
    linearized trace variance, not the error of a nonlinear RPA map.
    """
    g = _vector(sensitivity, "sensitivity")
    t = np.asarray(steps)
    total = _integer(budget, "budget")
    cap = _integer(step_budget, "step_budget")
    p = _integer(pilot_shots, "pilot_shots", 0)
    if (
        np.any(g < 0)
        or not np.any(g > 0)
        or t.dtype.kind not in "iu"
        or t.shape != g.shape
        or t.min() < 1
    ):
        raise ValueError("Expected nonnegative sensitivities and positive step counts")
    t = t.astype(np.int64)
    if p:
        hits = np.asarray(pilot_hits)
        if (
            hits.shape != g.shape
            or hits.dtype.kind not in "iu"
            or np.any(hits < 0)
            or np.any(hits > p)
        ):
            raise ValueError("Invalid pilot counts")
        mu = 2.0 * hits / p - 1
        g = g * np.sqrt(np.maximum(1 - mu**2, 1 / p))
    elif pilot_hits is not None:
        raise ValueError("Pilot shots missing")
    # One production observation per time, plus the pilot. Shift costs by
    # the cheapest time so that a tight active constraint is representable.
    extra = total - (p + 1) * len(g)
    remaining = cap - (p + 1) * int(t.sum())
    if extra < 0 or remaining < extra * int(t.min()):
        raise ValueError("Insufficient budget for the required settings")
    if not extra:
        return np.ones(len(t), dtype=np.int64)

    # The continuous interior solution is proportional to g/sqrt(a+b*t).
    # Search the shadow price of a step. Resolve integer ties stably.
    def plan(price):
        scaled = g / np.sqrt(1 + price * (t - t.min()))
        quota = extra * (scaled / scaled.sum())
        n = np.floor(quota).astype(np.int64)
        n[np.argsort(-(quota - n), kind="stable")[: extra - int(n.sum())]] += 1
        return n

    n = plan(0.0)
    if int(n @ t) > remaining:
        low, high = 0.0, 1.0
        while high < 1.0e24 and int(plan(high) @ t) > remaining:
            high *= 2
        n = plan(high)
        if int(n @ t) > remaining:
            # All cheapest settings can have zero sensitivity.
            raise ValueError("Step budget infeasible for these nonzero sensitivities")
        for _ in range(36):
            mid = 0.5 * (low + high)
            trial = plan(mid)
            if int(trial @ t) <= remaining:
                high, n = mid, trial
            else:
                low = mid
    return 1 + n
