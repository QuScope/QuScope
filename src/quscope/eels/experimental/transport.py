"""Transfer finite-time spectral measures between labeled reference records."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .dispersion import HBAR_EV_FS


def _real(value):
    a = np.asarray(value)
    if np.iscomplexobj(a) or not np.isfinite(a).all():
        raise ValueError("Expected finite real values")
    return a.astype(float)


def _phases(energies_ev, times_fs, reference_ev):
    t = _real(times_fs)
    en = _real(energies_ev)
    ref = _real(reference_ev)
    if (
        t.ndim != 1
        or t.size < 2
        or t[0] != 0
        or np.any(np.diff(t) <= 0)
        or en.ndim != 2
        or not en.size
        or ref.ndim
    ):
        raise ValueError("Use times from zero in increasing order and energies [q,line]")
    return np.exp(-1j * (en[:, :, None] - ref) * t / HBAR_EV_FS)


def _weights(weights, shape):
    p = _real(weights)
    if p.shape != shape or np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=1e-9, rtol=0):
        raise ValueError("Expected normalized nonnegative line weights [q,line]")
    return p


def line_returns(energies_ev, weights, times_fs, reference_ev=0.0):
    """Complex probe return for a labeled spectral measure at each position."""
    u = _phases(energies_ev, times_fs, reference_ev)
    return np.einsum("ql,qln->qn", _weights(weights, u.shape[:2]), u)


def split_return_change(energies_ev, weights, times_fs, reference_ev=0.0):
    """Split a difference of two records into energy and weight contributions.

    The two rows must have corresponding line labels. Average the two orders
    of changing energies and weights. Returns (energy, weight) complex changes
    from row zero to row one. Keep the interference term when squaring.
    """
    u = _phases(energies_ev, times_fs, reference_ev)
    if len(u) != 2:
        raise ValueError("Expected two positions")
    p = _weights(weights, u.shape[:2])
    return p.mean(0) @ (u[1] - u[0]), (p[1] - p[0]) @ u.mean(0)


@dataclass(frozen=True)
class TransportResult:
    """Fitted anchor weights and linearly transported predictions at requested q."""

    anchor_weights: np.ndarray
    energies_ev: np.ndarray
    weights: np.ndarray
    returns: np.ndarray
    residual_rms: np.ndarray


def transport_returns(
    anchor_q, anchor_energies_ev, records, times_fs, target_q, *, reference_ev=0.0, shots=1
):
    """Interpolate labeled energies and fitted weights on a path.

    Fit nonnegative coefficients to real and imaginary positive-time data.
    Supply known energies [anchor,line], bare complex returns [anchor,time]
    and times including zero. The positive-lag shot counts must broadcast
    to [anchor,time-1,2] (X and Y). Normalize after weighted least squares.
    No extrapolation is permitted. The same label must be meaningful on
    adjacent anchors. Unresolved or degenerate lines can exchange fitted
    weight without appreciably changing the return. The output gives
    predictions, without an error guarantee or microscopic assignment.
    """
    q, y = _real(anchor_q), _real(target_q)
    if (
        q.ndim != 1
        or len(q) < 2
        or np.any(np.diff(q) <= 0)
        or y.ndim != 1
        or not y.size
        or np.any(y < q[0])
        or np.any(y > q[-1])
    ):
        raise ValueError("Use increasing anchors and in-range target coordinates")
    levels = _real(anchor_energies_ev)
    u = _phases(levels, times_fs, reference_ev)
    c = np.asarray(records, complex)
    if len(u) != len(q) or c.shape != (len(q), u.shape[2]) or not np.isfinite(c).all():
        raise ValueError("Record and anchor dimensions disagree")
    n = np.broadcast_to(_real(shots), (len(q), c.shape[1] - 1, 2))
    if np.any(n <= 0) or np.any(n != np.floor(n)):
        raise ValueError("Expected positive integer counts")
    w = []
    for row, signal, count in zip(u, c, n, strict=True):
        a = row[:, 1:].T
        m = np.stack([a.real, a.imag], axis=1)
        b = np.stack([signal[1:].real, signal[1:].imag], axis=1)
        design = (m * np.sqrt(count)[:, :, None]).reshape(-1, m.shape[2])
        r, _ = nnls(design, (b * np.sqrt(count)).ravel())
        if r.sum() <= 0:
            raise ValueError("No positive spectral weight")
        w.append(r / r.sum())
    w = np.asarray(w)
    err = np.einsum("ql,qln->qn", w, u) - c
    rms = np.sqrt(np.mean(abs(err[:, 1:]) ** 2, axis=1))
    j = np.clip(np.searchsorted(q, y, side="right"), 1, len(q) - 1)
    fraction = ((y - q[j - 1]) / (q[j] - q[j - 1]))[:, None]

    def combine(v):
        return v[j - 1] * (1 - fraction) + v[j] * fraction

    e, p = combine(levels), combine(w)
    return TransportResult(w, e, p, line_returns(e, p, times_fs, reference_ev), rms)
