"""Spectral occupancy, momentum visibility and resolution from cosine returns.

Energies share a unit. Time is in inverse energy with hbar=1. The support must
enclose the entire measured spectral measure, including any elastic component.
All guarantees assume independent ideal trials and a fixed finite Hamiltonian.
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from scipy.fft import dct
from scipy.special import voigt_profile

from .dispersion import _integer


def _vector(x):
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected a finite real vector")
    return a.astype(float)


def _clock(support, degree):
    a, b = _vector(support)
    if b <= a:
        raise ValueError("Specify an increasing spectral support")
    return a, b, _integer(degree, "degree")


def _positive(x):
    v = _vector([x])[0]
    if v <= 0:
        raise ValueError("Expected a positive parameter")
    return v


def return_circuit(preparation, step, *, system=None, herald=None, measure=True):
    """Measure Re <v|U|v> with an optional zero herald for an unnormalized v.

    step is the rotating-frame evolution for one requested lag. Supply a
    QuantumCircuit or a matrix. The herald must be outside the evolved wires.
    Outcome bit zero is the X readout, bit one the herald. Map failed heralds
    to score zero, keeping them in the total number of trials.
    """
    if not isinstance(preparation, QuantumCircuit) or preparation.num_clbits:
        raise ValueError("Supply an unmeasured preparation")
    n = preparation.num_qubits
    wires = list(range(n)) if system is None else list(system)
    if not wires or len(set(wires)) != len(wires) or not set(wires) <= set(range(n)):
        raise ValueError("Invalid system wires")
    if herald is not None and (herald not in range(n) or herald in wires):
        raise ValueError("Use a separate herald")
    gate = step.to_gate() if isinstance(step, QuantumCircuit) else UnitaryGate(step)
    if gate.num_qubits != len(wires):
        raise ValueError("Evolution width mismatch")
    qc = QuantumCircuit(n + 1)
    qc.compose(preparation, range(n), inplace=True)
    qc.h(n)
    if isinstance(step, QuantumCircuit):
        qc.append(gate.control(), [n, *wires])
    else:
        # Exact small-system oracle. Keep the phase of U relative to identity.
        identity = np.eye(2 ** len(wires))
        zeros = np.zeros_like(identity)
        qc.append(UnitaryGate(np.block([[identity, zeros], [zeros, step]])), [*wires, n])
    qc.h(n)
    if measure:
        from qiskit import ClassicalRegister

        qc.add_register(ClassicalRegister(1 + int(herald is not None), "result"))
        qc.measure(n, 0)
        if herald is not None:
            qc.measure(herald, 1)
    return qc


@dataclass(frozen=True)
class FilterBank:
    """Cosine coefficients by functional and lag, with a uniform error per row."""

    support: tuple
    coefficients: np.ndarray
    errors: np.ndarray
    paired_masks: bool = False

    @property
    def times(self):
        return np.arange(self.coefficients.shape[1]) * np.pi / (self.support[1] - self.support[0])

    def estimate(self, counts, *, alpha=0.01, family=1):
        """Return estimates and simultaneous two-sided errors, including filter bias.

        counts[k] contains positive, negative and zero outcomes at lag k,
        including lag zero. family counts simultaneous banks or records in
        addition to the rows in this bank. No independence across rows assumed.
        """
        n = np.asarray(counts)
        if (
            n.shape != (len(self.times), 3)
            or n.dtype.kind not in "iu"
            or np.any(n < 0)
            or np.any(n.sum(axis=1) <= 0)
        ):
            raise ValueError("Require nonnegative integer trials at each lag")
        if not 0 < _positive(alpha) < 1:
            raise ValueError("Use 0 < alpha < 1")
        total = n.sum(axis=1).astype(float)
        values = (n[:, 0].astype(float) - n[:, 1]) / total
        log = np.log(2 * _integer(family, "family") * len(self.errors) / alpha)
        err = self.errors + np.sqrt(2 * log * (self.coefficients**2 @ (1 / total)))
        return self.coefficients @ values, err


def _bank(support, degree, fn, curvature, *, paired=False):
    """Uniform interpolation certificate, independent of any eigenvalue grid.

    For a C1 function with bounded piecewise second derivative, the difference
    from its linear interpolant is at most M*h^2/8 on each cell. Apply to the
    residual, bounding the curvature of the cosine polynomial term by term.
    """
    a, b, k = _clock(support, degree)
    length = b - a
    n = 2 * (k + 1)
    y = fn(a + length * (np.arange(n) + 0.5) / n)
    c = dct(y, type=2, axis=1)[:, : k + 1] / n
    c[:, 0] *= 0.5
    m = max(8192, 32 * k)
    grid = np.linspace(a, b, m + 1)
    rate = (np.arange(k + 1) * np.pi / length) ** 2
    bound = np.broadcast_to(curvature, (len(c),)) + abs(c) @ rate
    errors = np.empty(len(c))
    for start in range(0, len(c), 64):
        sl = slice(start, start + 64)
        coeff = c[sl].copy()
        coeff[:, 1:] *= 0.5
        signal = dct(coeff, type=1, n=m + 1, axis=1)
        errors[sl] = np.max(abs(signal - fn(grid, sl)), axis=1) + bound[sl] * (length / m) ** 2 / 8
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite filter approximation")
    return FilterBank((float(a), float(b)), c, errors, paired)


def band_bank(support, degree, centres, radius):
    """Return inner and outer masks for every [centre-radius, centre+radius].

    The first half tapers to zero inside each edge. The second half stays
    one throughout the interval, then tapers to zero outside. Each ramp spans
    75% of the radius. The probability between these bounds is sharp-band
    weight, even for eigenvalues between mesh points.
    """
    centres = _vector(centres)
    r = _positive(radius)
    start = np.repeat([0.25, 1.0], len(centres))[:, None]
    c = np.tile(centres, 2)[:, None]

    def masks(grid, sl=slice(None)):
        z = (abs(grid[None, :] - c[sl]) / r - start[sl]) / 0.75
        return (1 + np.cos(np.pi * np.clip(z, 0, 1))) / 2

    return _bank(support, degree, masks, 0.5 * (np.pi / (0.75 * r)) ** 2, paired=True)


def line_bank(support, degree, energies, fwhm, lorentz_hwhm):
    """Voigt density filters. All line widths use the same units as support."""
    e = _vector(energies)
    s = _positive(fwhm) / np.sqrt(8 * np.log(2))
    g = _positive(lorentz_hwhm)

    def kernel(grid, sl=slice(None)):
        return voigt_profile(e[sl, None] - grid[None, :], s, g)

    # Convolution with a normalized Gaussian cannot increase the supremum.
    return _bank(support, degree, kernel, 2 / (np.pi * g**3))


def weight_intervals(bank, counts, *, alpha=0.01, family=1):
    """Use only a bank created by band_bank, with total spectral mass <= 1."""
    if not isinstance(bank, FilterBank) or not bank.paired_masks or len(bank.errors) % 2:
        raise ValueError("Require paired masks")
    x, r = bank.estimate(counts, alpha=alpha, family=family)
    h = len(x) // 2
    return np.c_[np.maximum(0.0, x[:h] - r[:h]), np.minimum(1.0, x[h:] + r[h:])]


def classify(occupancy, probes, dimension, *, dark=0.02, visible=0.05):
    """One band, one normalized sector trace and absolute-weight probe intervals.

    The first probe is the requested momentum. Alternatives must refer to
    the same Hamiltonian and sector. A hidden label concerns a band, not
    necessarily one mode in a degenerate band. Zero levels requires a complete
    sector trace. Omit it (None) to prevent any absence claim.
    """
    d = _integer(dimension, "sector dimension")
    x = np.asarray(probes)
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] != 2
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or not 0 <= dark < visible <= 1
    ):
        raise ValueError("Require absolute probe intervals and ordered thresholds")
    if occupancy is None:
        lo, hi = 0, d
    else:
        a, b = _vector(occupancy)
        if not 0 <= a <= b <= 1:
            return dict(levels=None, decision="inconsistent")
        lo = max(0, int(np.ceil(a * d)))
        hi = min(d, int(np.floor(b * d)))
    if (
        np.any(x[:, 0] > x[:, 1])
        or np.any(x < 0)
        or np.any(x > 1)
        or lo > hi
        or (hi == 0 and x[:, 0].max() > 0)
    ):
        tag = "inconsistent"
    elif hi == 0:
        tag = "absent in sector"
    elif x[0, 0] >= visible:
        tag = "visible"
    elif x[0, 1] <= dark and np.any(x[1:, 0] >= visible):
        tag = "momentum hidden"
    elif lo > 0 and np.all(x[:, 1] <= dark):
        tag = "occupied, probes dark"
    else:
        tag = "unresolved"
    return dict(levels=[lo, hi], decision=tag)


def pair_contrast(y, separation, *, error=0.0):
    """Relative prominence of two separated peaks and a simultaneous interval.

    For each candidate pair use its intervening minimum and both outer minima.
    A uniform absolute error on y changes the unnormalized statistic by at
    most twice that error. Empty or poorly bounded profiles abstain.
    """
    y = _vector(y)
    step = _integer(separation, "minimum spacing", 2)
    e = _vector([error])[0]
    if e < 0 or len(y) < step + 3:
        raise ValueError("Invalid profile size or radius")
    left = np.minimum.accumulate(y)
    right = np.minimum.accumulate(y[::-1])[::-1]
    height = 0.0
    for i in range(1, len(y) - step - 1):
        mid = np.minimum.accumulate(y[i + 1 : -2])[step - 2 :]
        j = slice(i + step, -1)
        gap = np.minimum(
            y[i] - np.maximum(left[i - 1], mid), y[j] - np.maximum(right[i + step + 1 :], mid)
        )
        height = max(height, float(gap.max()))
    top = y.max()
    if top <= 0:
        raise ValueError("Positive signal maximum required")
    return (
        float(height / top),
        float(max(0.0, height - 2 * e) / (top + e)),
        float((height + 2 * e) / (top - e)) if top > e else np.inf,
    )


def resolution_decision(fine, coarse, bands, centres, radius, *, dip=0.01, minimum=0.02):
    """Require two disjoint occupied intervals and a resolved-to-merged change."""
    c = _vector(centres)
    r = _positive(radius)
    b = np.asarray(bands)
    if (
        b.shape != (len(c), 2)
        or b.dtype.kind not in "iuf"
        or not np.isfinite(b).all()
        or np.any(b < 0)
        or np.any(b > 1)
        or np.any(b[:, 0] > b[:, 1])
    ):
        raise ValueError("Require consistent sharp-band intervals")
    for contrast in (fine, coarse):
        values = np.asarray(contrast)
        if (
            values.shape != (3,)
            or values.dtype.kind not in "iuf"
            or not np.isfinite(values[:2]).all()
            or not 0 <= values[1] <= values[0] <= values[2]
        ):
            raise ValueError("Require (estimate, lower, upper) contrast triples")
    if not 0 < minimum <= 1 or not 0 < dip < 1:
        raise ValueError("Invalid thresholds")
    selected = c[b[:, 0] >= minimum]
    # Touching closed windows could count the same boundary level twice.
    rounding = 8 * np.finfo(float).eps * max(abs(c).max(), r)
    if len(selected) < 2 or np.ptp(selected) <= 2 * r + rounding:
        return "unresolved"
    if fine[1] >= dip and coarse[2] < dip:
        return "resolution hidden"
    if coarse[1] >= dip:
        return "resolved at coarse width"
    if fine[2] < dip:
        return "unresolved at fine width"
    return "unresolved"


def _prominence(d, step):
    """Extend the max-min prominence formula monotonically to difference bounds."""
    n = len(d)
    i, j = np.indices((n, n))
    rise = np.where(j < i, d, -np.inf).max(1)
    fall = np.where(j > i, d, -np.inf).max(1)
    value = 0.0
    for left in range(1, n - step - 1):
        ks = np.arange(left + step, n - 1)
        # j labels the shared valley, between the two peaks.
        shared = np.minimum(d[left], d[ks])
        shared[(j[ks] <= left) | (j[ks] >= ks[:, None])] = -np.inf
        best = np.minimum(fall[ks], shared.max(1)).max()
        value = max(value, min(rise[left], best))
    return value


def paired_contrast(bank, counts, separation, *, background=None, alpha=0.01, family=1):
    """Bound every candidate peak-to-valley difference using the shared record.

    Use a line_bank on an ordered, uniform output grid. A known deterministic
    background may be added. The union bound includes every pair of energies
    and the pointwise normalizer. It does not cover model or background error.
    """
    if bank.paired_masks:
        raise ValueError("Use line-density filters")
    step = _integer(separation, "minimum spacing", 2)
    n = len(bank.errors)
    if n < step + 3:
        raise ValueError("Insufficient energy grid")
    # Half the probability budget for heights, half for pairwise differences.
    y, r = bank.estimate(counts, alpha=alpha, family=2 * _integer(family, "family"))
    if background is not None:
        bg = _vector(background)
        if len(bg) != n:
            raise ValueError("One background value per energy")
        y += bg
    point = pair_contrast(y, step)[0]
    w = bank.coefficients / np.sqrt(np.asarray(counts).sum(axis=1))
    gram = w @ w.T
    v = np.maximum(gram.diagonal()[:, None] + gram.diagonal()[None, :] - 2 * gram, 0.0)
    log = np.log(2 * family * n * (n - 1) / alpha)
    delta = bank.errors[:, None] + bank.errors[None, :] + np.sqrt(2 * log * v)
    z = y[:, None] - y[None, :]
    low = _prominence(z - delta, step) / max(y + r)
    high = _prominence(z + delta, step) / max(y - r) if max(y - r) > 0 else np.inf
    return point, float(low), float(high)
