"""Compare return forecasts after allowing for errors shared with control circuits.

All arrays omit time zero. This is a test of measured predictions under a
specific nuisance model. It cannot distinguish errors that follow the same
control dependence as the excitation Hamiltonian.
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from .dispersion import HBAR_EV_FS, BrightState, _integer, _positive


def response_circuit(
    model, kick_ev, steps, *, axis="X", conjugate=False, source=0, probe=0, measure=True
):
    """Bare X or Y measurement of one transition of a real BrightState.

    Each kick precedes the split step. The second encoding conjugates the
    evolution in the computational basis, without reversing its order. Keep
    raw Y outcomes. audit_dynamics negates Y for the second encoding.
    """
    n = _integer(steps, "steps")
    k = np.asarray(kick_ev)
    size = len(model.matrix_ev)
    if k.shape != (size,) or k.dtype.kind not in "iuf" or not np.isfinite(k).all():
        raise ValueError("Provide one finite real kick in eV per mode")
    if not isinstance(measure, bool | np.bool_):
        raise ValueError("measure must be boolean")
    if axis not in ("X", "Y") or not isinstance(conjugate, bool | np.bool_):
        raise ValueError("Choose X or Y and a boolean orientation")
    src = _integer(source, "source", 0)
    dest = _integer(probe, "probe", 0)
    if max(src, dest) >= size:
        raise ValueError("Transition outside the model")
    sign = -1 if conjugate else 1
    step = BrightState(
        sign * model.matrix_ev, model.dt_fs, sign * model.reference_ev
    ).step()
    qc = QuantumCircuit(size, int(measure))
    qc.h(src)
    for _ in range(n):
        for j, energy in enumerate(k.astype(float)):
            qc.p(-sign * energy * model.dt_fs / HBAR_EV_FS, j)
        qc.compose(step, inplace=True)
    if axis == "Y":
        qc.sdg(dest)
    qc.h(dest)
    if measure:
        qc.measure(dest, 0)
    return qc


def _array(x, ndim, raw=False):
    a = np.asarray(x, complex)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite, nonempty {ndim}-dimensional array")
    if raw and (np.any(abs(a.real) > 1) or np.any(abs(a.imag) > 1)):
        raise ValueError("Raw quadrature means must lie in [-1,1]")
    return a


@dataclass(frozen=True)
class ControlTransfer:
    """Working gain and offset for training or forward prediction only."""

    gain: np.ndarray
    offset: complex

    def forward(self, returns):
        return self.offset + self.gain * returns

    def correct_training(self, measured, *, minimum_gain=0.5):
        if np.min(abs(self.gain)) < _positive(minimum_gain, "minimum_gain"):
            raise ValueError("Insufficient gain for training correction")
        return (np.asarray(measured) - self.offset) / self.gain


def fit_control_transfer(ideal, measured, *, readout=None):
    """Fit y = (1 + slope * n/N) z + offset by complex least squares.

    Use a dedicated calibration record of known evolution. This empirical
    correction gives no bound on the error of other circuits. With independent
    readout=(P(1|0), P(0|1)), fix the offset and initial gain to their
    assignment estimates and fit only the complex slope.
    """
    z = _array(ideal, 1)
    y = _array(measured, 1, True)
    if z.shape != y.shape or len(z) < 3:
        raise ValueError("Use at least three corresponding positive lags")
    t = np.arange(1, len(z) + 1) / len(z)
    if readout is not None:
        rates = np.asarray(readout)
        if (
            rates.shape != (2,)
            or rates.dtype.kind not in "iuf"
            or not np.all((rates >= 0) & (rates <= 1))
        ):
            raise ValueError("Provide two readout error probabilities")
        p01, p10 = rates.astype(float)
        scale = 1 - p01 - p10
        offset = complex(p10 - p01, p10 - p01)
        v = t * z
        if scale <= 0 or np.linalg.norm(v) < 1e-8:
            raise ValueError("Insufficient calibration contrast")
        slope = np.vdot(v, y - offset - scale * z) / np.vdot(v, v).real
        return ControlTransfer(scale + t * slope, offset)
    design = np.column_stack([t * z, np.ones(len(z))])
    if np.linalg.cond(design) > 1e8:
        raise ValueError("Insufficient calibration contrast")
    (slope, offset), *_ = np.linalg.lstsq(design, y - z, rcond=None)
    return ControlTransfer(1 + t * slope, complex(offset))


@dataclass(frozen=True)
class RMSInterval:
    lower: float
    upper: float


@dataclass(frozen=True)
class EncodingCheck:
    """Simultaneous RMS limits for one orientation in decoded coordinates."""

    profiled: dict[str, RMSInterval]
    raw: dict[str, RMSInterval]
    control_error: RMSInterval
    visibility: RMSInterval
    transfer: RMSInterval | None
    selected: str | None
    raw_selected: str | None


@dataclass(frozen=True)
class DynamicsAudit:
    """The first model is the baseline. A change is always conditional."""

    outcome: str
    selected: str | None
    checks: tuple[EncodingCheck, ...]
    tolerance: float
    alpha: float

    @property
    def baseline_excluded(self):
        return all(
            next(iter(c.profiled.values())).lower > self.tolerance for c in self.checks
        )


def _interval(residual, size, shots, tail, allowance=0.0):
    # The residual is orthogonally projected. Both linear Hoeffding directions
    # lie in the range of the projector. Dimension normalization uses only
    # the signal entries for joint signal/control residuals.
    a, b = residual
    product = np.vdot(a, b).real / size
    c = np.sqrt(2 * np.log(4 / tail) / (size * shots))
    h = c * np.linalg.norm(a) / np.sqrt(size)
    lo = np.sqrt(max(0.0, product - h + c * c / 4)) - c / 2
    hi = np.sqrt(max(0.0, product + h + c * c / 4)) + c / 2
    return RMSInterval(float(max(0.0, lo - allowance)), float(hi + allowance))


def _remove_shared(y, z):
    """Project off the complex span of 1 and z separately at each lag."""
    centered = y - y.mean(axis=1, keepdims=True)
    v = z - z.mean(axis=0, keepdims=True)
    power = np.sum(abs(v) ** 2, axis=0)
    # Exactly flat templates span only the offset. Avoid any division by
    # a control difference or a fitted gain.
    weights = np.divide(v, np.sqrt(power), out=np.zeros_like(v), where=power > 0)
    coeff = np.sum(weights.conj() * centered, axis=1, keepdims=True)
    return centered - weights * coeff


def _first(bounds, tol):
    for name, band in bounds.items():
        if band.upper <= tol:
            return name
        if band.lower <= tol:
            break
    return None


def audit_dynamics(
    forecasts,
    known,
    signals,
    controls,
    shots,
    *,
    tolerance,
    alpha=0.01,
    bias_rms=0.0,
    control_forecast=None,
    control_shots=None,
):
    """Screen ordered candidate responses for a change beyond shared errors.

    forecasts maps names in increasing complexity to fixed [q, lag] arrays.
    The first is the unchanged response. known is [control, lag] with at
    least two known, distinct controls. Use raw positive-lag X+iY means for
    signals and controls [orientation, half, row, lag]. Axis 0 is either one
    original encoding or original then conjugate. Half 0 and 1 must consist
    of independent +/-1 samples with the same means and positive integer
    shots per quadrature. Optional control_shots gives a separate count
    per control row, constant across lags, orientations and halves.
    Supply disjoint training, signal and control shots.
    A common control bank can be used across candidates. Do not duplicate
    a control as though it were an independent observation.

    The distance profiles out an arbitrary common complex gain and offset at
    each lag, normalizing the joint residual by sqrt(number of signal entries).
    bias_rms allows an additional bound in these RMS units. The optional
    control_forecast predicts the first independent control from training
    in decoded measurement coordinates, one vector per orientation. A
    failure of transfer or visibility prevents attribution. Require every
    orientation to pass the same candidate and reject all simpler ones.

    Simultaneous limits hold within this call under independent stationary
    sampling, conditional on fixed forecasts and a valid discrepancy budget.
    They concern distances, not confidence in labels. A single orientation
    cannot check encoding sensitivity. A coherent fault that transforms as
    the Hamiltonian remains indistinguishable even with both orientations.
    """
    tol = _positive(tolerance, "tolerance")
    n = _integer(shots, "shots")
    if (
        not 0 < alpha < 1
        or not np.isfinite(bias_rms)
        or bias_rms < 0
        or not forecasts
        or not all(isinstance(k, str) and k for k in forecasts)
    ):
        raise ValueError(
            "Require named forecasts, 0 < alpha < 1 and finite nonnegative bias_rms"
        )
    ideal = _array(known, 2)
    y = _array(signals, 4, True)
    u = _array(controls, 4, True)
    if (
        y.shape[0] not in (1, 2)
        or y.shape[1] != 2
        or u.shape != (*y.shape[:2], *ideal.shape)
        or y.shape[3] != ideal.shape[1]
        or len(ideal) < 2
        or y.shape[2] < 2
    ):
        raise ValueError(
            "Use matching orientations, two halves, at least two signals and two controls"
        )
    if np.all(ideal == ideal[:1]):
        raise ValueError("Use distinct known controls")
    data = [np.asarray(signals), np.asarray(controls)]
    sources = [known, *forecasts.values()]
    if control_forecast is not None:
        sources.append(control_forecast)
    if any(np.shares_memory(v, np.asarray(f)) for v in data for f in sources):
        raise ValueError("Forecasts must be independent of validation shots")
    if np.shares_memory(*data) or any(
        np.shares_memory(v[:, 0], v[:, 1])
        or (len(v) == 2 and np.shares_memory(v[0], v[1]))
        for v in data
    ):
        raise ValueError("Use disjoint halves, orientations and controls")
    cf = None if control_forecast is None else _array(control_forecast, 2)
    if cf is not None and cf.shape != (len(y), ideal.shape[-1]):
        raise ValueError("Predict the first control for each orientation")
    models = {k: _array(v, 2) for k, v in forecasts.items()}
    if any(v.shape != y.shape[2:] for v in models.values()):
        raise ValueError("Forecasts must match signal rows and lags")
    rates = np.asarray(n if control_shots is None else control_shots)
    if (
        rates.shape not in ((), (len(ideal),))
        or rates.dtype.kind not in "iu"
        or np.min(rates) < 1
    ):
        raise ValueError("Supply positive integer shot counts per control")
    nc = int(np.min(rates))
    n0 = int(rates.reshape(-1)[0])
    tail = alpha / (len(y) * (2 * len(models) + 2 + int(cf is not None)))
    m = y[0, 0].size
    checks = []
    for e, (s, c) in enumerate(zip(y, u, strict=True)):
        if e:
            s, c = s.conj(), c.conj()
        joint = np.concatenate([s, c], axis=1)
        raw, profiled = {}, {}
        for name, model in models.items():
            raw[name] = _interval(s - model, m, n, tail, bias_rms)
            z = np.concatenate([model, ideal])
            profiled[name] = _interval(
                _remove_shared(joint, z), m, min(n, nc), tail, bias_rms
            )
        ctrl = _interval(c - ideal, ideal.size, nc, tail)
        visibility = _interval(c - c.mean(axis=1, keepdims=True), ideal.size, nc, tail)
        transfer = (
            None if cf is None else _interval(c[:, 0] - cf[e], len(cf[e]), n0, tail)
        )
        checks.append(
            EncodingCheck(
                profiled,
                raw,
                ctrl,
                visibility,
                transfer,
                _first(profiled, tol),
                _first(raw, tol),
            )
        )
    baseline = next(iter(models))
    selected = None
    if any(
        c.visibility.lower <= tol or (c.transfer is not None and c.transfer.upper > tol)
        for c in checks
    ):
        outcome = "control_failure"
    elif all(
        c.selected is not None and c.selected == checks[0].selected for c in checks
    ):
        selected = checks[0].selected
        if selected != baseline:
            outcome = "change_candidate" if len(checks) == 1 else "change_supported"
        elif all(
            c.raw[baseline].lower > tol and c.control_error.lower > 0 for c in checks
        ):
            outcome = "shared_error"
        else:
            outcome = "baseline_compatible"
    elif any(
        c.selected is not None and other.profiled[c.selected].lower > tol
        for c in checks
        for other in checks
    ):
        outcome = "encoding_conflict"
    elif all(all(b.lower > tol for b in c.profiled.values()) for c in checks):
        outcome = "unexplained"
    else:
        outcome = "inconclusive"
    return DynamicsAudit(outcome, selected, tuple(checks), tol, float(alpha))
