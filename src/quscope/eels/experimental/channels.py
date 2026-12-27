"""Learn which measured reference subspace predicts new probe returns."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

from .dispersion import HBAR_EV_FS, _integer, _positive


def _hermitian(h):
    return np.isfinite(h).all() and np.allclose(
        h, h.conj().swapaxes(-2, -1), rtol=0, atol=1e-12
    )


def _kicked(record, shifts, tau):
    # Diagonalize ONLY the small proposed update, never the reference dynamics.
    # Its eigenprojectors commute with one another. Apply their one-sided
    # phases successively to the *full* projected return matrix.
    values, rotations = np.linalg.eigh(shifts)
    out = np.empty((len(shifts), *record.shape), complex)
    size = len(record)
    for q, (energies, v) in enumerate(zip(values, rotations, strict=True)):
        c = v.conj().T @ record @ v
        c[0] = record[0]
        for j, eta in enumerate(np.expm1(-1j * energies * tau)):
            if eta == 0:
                continue
            col = c[:, :, j].copy()
            col[0] = 0
            den = -eta * col[:, j]
            den[0] = 1
            row = lfilter([1], den, c[:, j, :], axis=0)
            for a in range(len(v)):
                for b in range(len(v)):
                    c[:, a, b] += eta * np.convolve(col[:, a], row[:, b])[:size]
        out[q] = v @ c @ v.conj().T
    out[:, 0] = record[0]
    if not np.isfinite(out).all():
        raise FloatingPointError("Unstable projected dynamics")
    return out


def channel_returns(record, shifts_ev, dt_fs):
    """Compute P(U D_q)^n P for independently moving or mixing channels.

    record[n,i,j] = <i|U^n|j> on an orthonormal reference subspace with
    exact identity at n=0. shifts_ev[q] is a Hermitian matrix in that basis.
    D_q = exp(-i shifts_ev[q] dt / hbar) on the subspace and identity outside.
    Returns [q,time,destination,source]. A kick precedes each U. For updates
    that mix the probe, splitting a kick across step boundaries changes the
    external states. No correction for a continuous Hamiltonian is implied.
    """
    c = np.asarray(record, complex)
    h = np.asarray(shifts_ev, complex)
    if (
        c.ndim != 3
        or len(c) < 2
        or not c.size
        or c.shape[1] != c.shape[2]
        or not np.isfinite(c).all()
        or not np.array_equal(c[0], np.eye(c.shape[1]))
    ):
        raise ValueError("Supply a finite [time, mode, mode] record starting at I")
    if h.ndim != 3 or not h.size or h.shape[1:] != c.shape[1:] or not _hermitian(h):
        raise ValueError("Supply Hermitian updates [q, mode, mode]")
    return _kicked(c, h, _positive(dt_fs, "dt_fs") / HBAR_EV_FS)


@dataclass(frozen=True)
class ChannelModel:
    """A fixed candidate basis and update law for one acquisition.

    modes labels the measured reference states, with probe 0 first.
    generators[k,q] is the dimensionless Hermitian update for coefficient k
    at momentum index q. The coefficient is fitted in eV. Predeclare one
    or more training starts [starts, coefficients] and a positive absolute
    bound in eV. Keep every law and start independent of validation data.
    """

    name: str
    modes: tuple[int, ...]
    generators: np.ndarray
    starts_ev: np.ndarray
    bound_ev: float = 0.6

    def __post_init__(self):
        ids = tuple(_integer(i, "mode", 0) for i in self.modes)
        g = np.array(self.generators, complex, copy=True)
        s = np.array(self.starts_ev, float, copy=True)
        _positive(self.bound_ev, "bound_ev")
        if (
            not isinstance(self.name, str)
            or not self.name
            or not ids
            or ids[0] != 0
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Use a named model with distinct modes starting at 0")
        if (
            g.ndim != 4
            or g.shape[2:] != (len(ids), len(ids))
            or not g.size
            or not _hermitian(g)
        ):
            raise ValueError("Expected Hermitian generators [term,q,mode,mode]")
        if (
            s.ndim != 2
            or not len(s)
            or s.shape[1] != len(g)
            or not np.isfinite(s).all()
            or np.max(abs(s)) > self.bound_ev
        ):
            raise ValueError("Use bounded starts [start,term] in eV")
        g.flags.writeable = s.flags.writeable = False
        object.__setattr__(self, "modes", ids)
        object.__setattr__(self, "generators", g)
        object.__setattr__(self, "starts_ev", s)


@dataclass(frozen=True)
class ChannelFit:
    """Fitted predictions and simultaneous validation RMS interval."""

    name: str
    modes: tuple[int, ...]
    parameters_ev: np.ndarray
    returns: np.ndarray
    train_rms: float
    lower: float
    upper: float


@dataclass(frozen=True)
class ChannelSelection:
    """A decision among the declared fits, with all reference costs exposed."""

    fits: tuple[ChannelFit, ...]
    selected: ChannelFit | None
    acquired: tuple[tuple[int, int], ...]
    tolerance: float

    @property
    def minimum_resolved(self):
        """Every attempted smaller fitted model lies above the tolerance."""
        if self.selected is None:
            return False
        return all(
            f.lower > self.tolerance
            for f in self.fits
            if len(f.modes) < len(self.selected.modes)
        )

    @property
    def verdict(self):
        if self.selected is None:
            return "abstain"
        return "resolved" if self.minimum_resolved else "ambiguous"


def _interval(prediction, a, b, shots, tail, bias):
    # Real inner product over complex entries. Conditioning on the first
    # block leaves a fixed direction for the independent second block.
    u, v = prediction - a, prediction - b
    d = u.size
    z = np.vdot(u, v).real / d
    c = np.sqrt(2 * np.log(4 / tail) / (d * shots))
    h = c * np.linalg.norm(u) / np.sqrt(d)
    low = max(0.0, np.sqrt(max(0.0, z - h + c * c / 4)) - c / 2 - bias)
    high = np.sqrt(max(0.0, z + h + c * c / 4)) + c / 2 + bias
    return float(low), float(high)


def _fit(model, record, ids, train, tau):
    design = model.generators[:, ids]

    def residual(params):
        h = np.einsum("k,kqij->qij", params, design)
        diff = _kicked(record, h, tau)[:, 1:, 0, 0] - train[:, 1:]
        return np.concatenate((diff.real.ravel(), diff.imag.ravel()))

    fits = [
        least_squares(
            residual,
            x,
            bounds=(-model.bound_ev, model.bound_ev),
            max_nfev=600,
            ftol=1e-9,
            xtol=1e-9,
        )
        for x in model.starts_ev
    ]
    converged = [f for f in fits if f.success and np.isfinite(f.cost)]
    if not converged:
        raise ArithmeticError(f"No converged training fit for {model.name}")
    fit = min(converged, key=lambda r: r.cost)
    grid = np.einsum("k,kqij->qij", fit.x, model.generators)
    y = _kicked(record, grid, tau)[:, :, 0, 0]
    return fit.x, y, float(np.sqrt(2 * fit.cost / (train[:, 1:].size)))


def _bounded(x):
    return (
        np.isfinite(x).all() and np.all(abs(x.real) <= 1) and np.all(abs(x.imag) <= 1)
    )


def select_channels(
    acquire,
    models,
    anchor,
    train_indices,
    training,
    check_indices,
    validation,
    shots_per_half,
    dt_fs,
    *,
    tolerance,
    alpha=0.05,
    bias_bound=0.0,
):
    """Acquire the smallest adequate measured subspace among fixed candidates.

    Each callback acquire(pairs) receives previously unmeasured ordered
    (destination, source) pairs and supplies [pair,time] complex records
    at the reference. Use independent raw X+iY data with the exact identity
    at lag zero. Training data are [train q,time]. Validation data have
    shape [2,check q,time], with shots_per_half independent +/-1 shots per
    quadrature, positive lag and check in EACH half. All grids include t=0.

    Freeze the candidates, training design and potential reference draws
    independently of both validation halves. A single reference entry can
    be shared by several candidates. Do not adapt fits to earlier decisions.
    At each dimension, compare all candidates' simultaneous RMS bounds on
    the measured check means. Stop if any upper bound is within tolerance.
    bias_bound optionally allows a uniform absolute bias per complex check.
    The guarantee concerns the fitted models on the checked positions alone.
    It does not identify microscopic modes or bound errors between checks.
    """
    models = tuple(models)
    if (
        not models
        or any(not isinstance(m, ChannelModel) for m in models)
        or len({m.name for m in models}) != len(models)
    ):
        raise ValueError("Supply distinct named channel models")
    q = models[0].generators.shape[1]
    anchor = _integer(anchor, "anchor", 0)
    train = [_integer(i, "training index", 0) for i in train_indices]
    checks = [_integer(i, "check index", 0) for i in check_indices]
    ids = [anchor, *train, *checks]
    if not train or not checks or len(set(ids)) != len(ids) or max(ids) >= q:
        raise ValueError("Use disjoint reference, training and validation locations")
    if any(
        m.generators.shape[1] != q or np.any(m.generators[:, anchor] != 0)
        for m in models
    ):
        raise ValueError("Every generator must vanish at the common reference")
    shots = _integer(shots_per_half, "shots_per_half")
    tau = _positive(dt_fs, "dt_fs") / HBAR_EV_FS
    tol = _positive(tolerance, "tolerance")
    if not 0 < alpha < 1 or not np.isfinite(bias_bound) or bias_bound < 0:
        raise ValueError("Require 0 < alpha < 1 and nonnegative finite bias_bound")
    # Check for shared buffers before conversion, which may create copies.
    original = np.asarray(validation)
    if (
        original.ndim == 3
        and len(original) == 2
        and (
            np.shares_memory(np.asarray(training), original)
            or np.shares_memory(original[0], original[1])
        )
    ):
        raise ValueError("Supply independent validation halves and training data")
    y = np.asarray(training, complex)
    z = np.asarray(original, complex)
    if (
        y.ndim != 2
        or len(y) != len(train)
        or y.shape[1] < 2
        or z.shape != (2, len(checks), y.shape[1])
        or not _bounded(y)
        or not _bounded(z)
        or not np.all(y[:, 0] == 1)
        or not np.all(z[:, :, 0] == 1)
    ):
        raise ValueError(
            "Use disjoint raw X+iY records with exact unit returns at time zero"
        )
    bank = {}
    attempted = []
    for rank in sorted({len(m.modes) for m in models}):
        stage = [m for m in models if len(m.modes) == rank]
        pairs = tuple(
            sorted(
                {(i, j) for m in stage for i in m.modes for j in m.modes} - bank.keys()
            )
        )
        if pairs:
            supplied = np.asarray(acquire(pairs))
            raw = np.asarray(supplied, complex)
            if (
                raw.shape != (len(pairs), y.shape[1])
                or not _bounded(raw)
                or not np.array_equal(raw[:, 0], [i == j for i, j in pairs])
                or np.shares_memory(supplied, original)
            ):
                raise ValueError(
                    "Expected new raw [pair,time] records starting at the identity"
                )
            bank.update(zip(pairs, raw.copy(), strict=True))
        for model in stage:
            block = np.asarray(
                [[bank[i, j] for j in model.modes] for i in model.modes]
            ).transpose(2, 0, 1)
            params, pred, rms = _fit(model, block, train, y, tau)
            low, high = _interval(
                pred[checks, 1:],
                z[0, :, 1:],
                z[1, :, 1:],
                shots,
                alpha / len(models),
                bias_bound,
            )
            attempted.append(
                ChannelFit(model.name, model.modes, params, pred, rms, low, high)
            )
        winner = min(attempted[-len(stage) :], key=lambda f: f.upper)
        if winner.upper <= tol:
            return ChannelSelection(tuple(attempted), winner, tuple(bank), tol)
    return ChannelSelection(tuple(attempted), None, tuple(bank), tol)
