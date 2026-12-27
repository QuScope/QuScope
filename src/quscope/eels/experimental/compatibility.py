"""Test the rank-one shift hypothesis on independent quantum measurements."""

from dataclasses import dataclass

import numpy as np

from .dispersion import HBAR_EV_FS, _integer, _positive, _vector, shifted_returns


@dataclass(frozen=True)
class ReuseAudit:
    """One entry per checked momentum, in the supplied order.

    A ratio above one rejects the proposed shift (specified_ratio) or every
    possible real shift (all_shifts_ratio, conservative lower bound). The
    ratios measure discrepancy relative to a noise bound. A pass is inconclusive.
    """

    specified_ratio: np.ndarray
    all_shifts_ratio: np.ndarray

    @property
    def verdicts(self):
        return np.where(
            self.all_shifts_ratio > 1,
            "beyond_shift",
            np.where(self.specified_ratio > 1, "check_shift", "unresolved"),
        )

    @property
    def use_direct(self):
        """Fall back on either kind of discrepancy."""
        return bool(np.any(self.specified_ratio > 1))


def _xy(records, rows):
    x = np.asarray(records, complex)
    if (
        x.ndim != 2
        or len(x) != rows
        or x.shape[1] < 3
        or not np.isfinite(x).all()
        or np.any(x[:, 0] != 1)
        or np.any(abs(x.real) > 1)
        or np.any(abs(x.imag) > 1)
    ):
        raise ValueError(
            "Use raw X+iY means [anchor then checks, time], including exact C(0)=1"
        )
    return x


def _bias(bias_bound, rows, steps=None):
    bound = np.asarray(bias_bound)
    if (
        not bound.size
        or bound.dtype.kind not in "iuf"
        or not np.isfinite(bound).all()
        or np.any(bound < 0)
    ):
        raise ValueError("bias_bound must be finite, real and nonnegative")
    if steps is None:
        steps = bound.shape[-1] if bound.ndim else 1
    # The difference of a raw complex mean and an ideal amplitude is <= 1+sqrt(2).
    return np.broadcast_to(np.minimum(bound, 3.0), (rows, steps))


def _terms(a, b):
    # a[0], b[0] are lag ONE. There is no constant term.
    conv = np.r_[0j, np.convolve(a, b)[: len(a) - 1]]
    return b + conv, a + conv


def _directions(d, e, phase, precision):
    # The second residual removes even a complex multiple of e.
    power = np.vdot(e, precision * e).real
    scale = np.vdot(e, precision * d) / power if power else 0j
    for factor in (phase, scale):
        w = precision * (d - factor * e).conj()
        norm = np.linalg.norm(w)
        yield w / norm if norm else np.ones_like(d) / np.sqrt(len(d))


def _projection(w, x):
    # For strictly positive lags, w @ (x * y) = _projection(w, x) @ y.
    return np.r_[np.convolve(w[::-1], x)[: len(x) - 1][::-1], 0j]


def _norm_line(c, m, inverse_shots, phases):
    # Evaluate ||c+p*m|| for the full circle without a [phase,time] array.
    a = np.vdot(c, inverse_shots * c).real
    b = np.vdot(m, inverse_shots * m).real
    cross = np.vdot(c, inverse_shots * m)
    return np.sqrt(np.maximum(0, a + b + 2 * (phases * cross).real)), np.sqrt(b)


def _ratios(a, b, ra, rb, w, phases, gap, delta, bias):
    """Lower bound for |w F(p)| / noise radius on each phase cell."""
    u, v = _projection(w, a), _projection(w, b)
    # Conditional on the measured anchor, bound the target error. The
    # anchor-error coefficient involves the TRUE target, so also bound
    # the difference between that coefficient and its measured version.
    target, slope_b = _norm_line(w + u, -u, rb, phases)
    anchor, slope_a = _norm_line(v, -w - v, ra, phases)
    pairs = np.r_[0.0, np.convolve(ra, rb)[: len(w) - 1]]
    correction = 2 * np.sqrt(np.log(4 * len(w) / delta) * (abs(w) ** 2 @ pairs))
    # Eight one-sided projections cover a complex disk. Three tail events
    # per direction: target, anchor and coefficient error.
    factor = np.sqrt(2 * np.log(8 / delta)) / np.cos(np.pi / 8)
    radius = factor * (
        target
        + anchor
        + abs(1 - phases) * correction
        + gap * (slope_a + slope_b + correction)
    )
    if bias is not None:
        # Expand F around compatible ideal returns of modulus at most one.
        # Include both cross terms and the product of the two bias bounds.
        linear, convolution = bias
        radius += abs(w) @ linear + (abs(1 - phases) + gap) * (abs(w) @ convolution)
    d, e = _terms(a, b)
    numerator = np.maximum(0, abs(w @ d - phases * (w @ e)) - gap * abs(w @ e))
    return numerator / np.maximum(radius, np.finfo(float).eps)


def audit_reuse(
    discovery,
    validation,
    delta_ev,
    dt_fs,
    shots,
    *,
    alpha=0.05,
    phase_bins=512,
    bias_bound=0.0,
):
    """Screen a scan for violations of a rank-one probe energy shift.

    Supply two disjoint blocks of bare complex X+iY records, each with the
    anchor first and one independent row per check. Include exact C(0)=1
    and at least two later samples on a common uniform grid. delta_ev gives
    check minus anchor energies. Validation shots are a positive integer or
    broadcastable to [1 + checks, positive times, 2] for X and Y. The check
    set and validation design may depend on discovery, never on validation.

    bias_bound bounds the absolute complex deviation of the validation mean
    from its ideal amplitude, per [source, positive time] or scalar. With zero
    allowance this tests the measured means. With a valid external bound it
    tests compatibility even allowing for that bias. Include the failure
    probability of any estimated bound separately.

    Conditional on discovery, validation shots must be independent bounded
    +/-1 measurements with stationary means. At family level alpha, a true
    phase survives both projections at all compatible checks simultaneously.
    Sharing the anchor across checks is allowed. No readout inversion, time
    window, clipping, repeated looks or reuse of discovery shots. Device bias
    can violate the same identity as a physical change. Unchecked momenta
    and dynamics invisible to the probe are outside the test.
    """
    delta = _vector(delta_ev, "delta_ev")
    dt = _positive(dt_fs, "dt_fs")
    bins = _integer(phase_bins, "phase_bins", 4)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if discovery is validation or np.shares_memory(
        np.asarray(discovery), np.asarray(validation)
    ):
        raise ValueError("Supply independent blocks")
    train = _xy(discovery, 1 + len(delta))
    test = _xy(validation, 1 + len(delta))
    if train.shape != test.shape:
        raise ValueError("Use independent discovery and validation data of equal shape")
    n = np.broadcast_to(shots, (len(test), test.shape[1] - 1, 2))
    if n.dtype.kind not in "iu" or n.min() < 1:
        raise ValueError("Supply positive integer validation shot counts for X and Y")
    rates = 1.0 / n.min(axis=-1)
    bounds = _bias(bias_bound, len(test), test.shape[1] - 1)
    # No multiplicity cost for searching phase. Under compatibility only
    # the one true phase per check must survive. Cover cells between centres.
    tail = alpha / (6 * len(delta))
    circle = np.exp(2j * np.pi * np.arange(bins) / bins)
    gap = np.r_[0.0, np.full(bins, 2 * np.sin(np.pi / (2 * bins)))]
    rows = []
    for j, energy in enumerate(delta, 1):
        phase = np.exp(-1j * energy * dt / HBAR_EV_FS)
        phases = np.r_[phase, circle]
        d, e = _terms(train[0, 1:], train[j, 1:])
        directions = _directions(d, e, phase, 1 / (rates[0] + rates[j]))
        bias = None
        if bounds[0].any() or bounds[j].any():
            linear = bounds[0] + bounds[j]
            conv = np.cumsum(linear) + np.convolve(bounds[0], bounds[j])[: len(linear)]
            bias = linear, np.r_[0.0, conv[:-1]]
        scores = np.maximum.reduce(
            [
                _ratios(
                    test[0, 1:],
                    test[j, 1:],
                    rates[0],
                    rates[j],
                    w,
                    phases,
                    gap,
                    tail,
                    bias,
                )
                for w in directions
            ]
        )
        rows.append((scores[0], min(scores[0], scores[1:].min())))
    return ReuseAudit(*np.asarray(rows).T)


@dataclass(frozen=True)
class GuardedScan:
    """One complete scan. The audit is ordered as the requested checks."""

    audit: ReuseAudit
    returns: np.ndarray
    shots_per_axis: np.ndarray


def guarded_scan(
    acquire,
    shifts_ev,
    anchor,
    checks,
    dt_fs,
    shots,
    discovery_shots,
    *,
    alpha=0.05,
    bias_bound=0.0,
):
    """Spend one record per momentum on average with a direct fallback.

    acquire(indices, shots_per_axis) returns raw X+iY records in that order
    with C(0)=1. Each invocation and index must consume fresh independent
    shots. All lags and axes cost the same per record. The anchor is a grid
    index. A rejection buys the rest of the grid directly. Otherwise the
    unspent shots go to the anchor for transfer to unmeasured momenta.
    Measured points always retain their own pooled data. As for audit_reuse,
    bias_bound is in anchor-then-checks order, excluding time zero.
    """
    x = _vector(shifts_ev, "shifts_ev")
    dt = _positive(dt_fs, "dt_fs")
    anchor = _integer(anchor, "anchor", 0)
    checks = [_integer(c, "check", 0) for c in checks]
    sites = np.array([anchor, *checks])
    if not checks or max(sites) >= len(x) or len(set(sites)) != len(sites):
        raise ValueError("Select an anchor and distinct nonempty checks on the grid")
    shots = _integer(shots, "shots", 2)
    initial = _integer(discovery_shots, "discovery_shots")
    if initial >= shots or not 0 < alpha < 1:
        raise ValueError(
            "Reserve validation shots and use alpha strictly between zero and one"
        )
    # Reject invalid allowances before the first callback. The actual number
    # of lags becomes available once the discovery records arrive.
    _bias(bias_bound, len(sites))
    discovery = _xy(acquire(sites.copy(), initial), len(sites)).copy()
    _bias(bias_bound, len(sites), discovery.shape[1] - 1)
    validation = _xy(acquire(sites.copy(), shots - initial), len(sites))
    audit = audit_reuse(
        discovery,
        validation,
        x[checks] - x[anchor],
        dt,
        shots - initial,
        alpha=alpha,
        bias_bound=bias_bound,
    )
    c = np.empty((len(x), discovery.shape[1]), complex)
    c[sites] = (initial * discovery + (shots - initial) * validation) / shots
    counts = np.zeros(len(x), dtype=int)
    counts[sites] = shots
    rest = np.setdiff1d(np.arange(len(x)), sites)
    if len(rest):
        direct = audit.use_direct
        ids = rest if direct else np.array([anchor])
        n = shots if direct else len(rest) * shots
        fresh = _xy(acquire(ids.copy(), n), len(ids))
        if fresh.shape[1] != c.shape[1]:
            raise ValueError("The time grid changed during acquisition")
        counts[ids] += n
        if direct:
            c[rest] = fresh
        else:
            c[anchor] = (shots * c[anchor] + n * fresh[0]) / counts[anchor]
            c[rest] = shifted_returns(c[anchor], x[rest] - x[anchor], dt)
    return GuardedScan(audit, c, counts)
