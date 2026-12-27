"""Test a common response across physical placements and circuit conjugates."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit

from .dispersion import HBAR_EV_FS, _integer, _positive
from .dynamics import (
    EncodingCheck,
    RMSInterval,
    _interval,
    _remove_shared,
    audit_dynamics,
)


@dataclass(frozen=True)
class PlacementCheck:
    """One cell of the assignment by sign design."""

    wires: tuple[int, int]
    conjugate: bool
    fit: EncodingCheck
    control_residual: RMSInterval


@dataclass(frozen=True)
class ForecastContrast:
    """Check one predictor even if the ordered selection abstains.

    Gaps are lower bounds on differences in adjusted RMS misfit. None
    denotes a missing comparison or an unreliable control. A zero lower
    bound gives no assurance that the implementations are equivalent.
    """

    status: str
    sign_gap: float | None
    layout_gap: float | None


@dataclass(frozen=True)
class PlacementAudit:
    """Contradictions require a passing response and an explicit rejection."""

    cells: tuple[PlacementCheck, ...]
    outcome: str
    selected: str | None
    sign_conflict: bool
    layout_conflict: bool
    tolerance: float
    alpha: float

    def contrast(self, name: str) -> ForecastContrast:
        """Use the same simultaneous bounds to test one fixed forecast.

        Exclusion requires just one rejecting cell. Compatibility requires
        every cell to pass. Neither asks if simpler predictions also pass.
        A positive gap detects differential misfit on at least one edge.
        Different gains can amplify an imperfect prediction differently.
        """
        bands = [cell.fit.profiled[name] for cell in self.cells]
        if self.outcome == "control_failure":
            return ForecastContrast("withheld", None, None)
        if any(b.lower > self.tolerance for b in bands):
            status = "excluded"
        elif all(b.upper <= self.tolerance for b in bands):
            status = "compatible"
        else:
            status = "unresolved"
        signs, layouts = [], []
        for (u, a), (v, b) in combinations(zip(self.cells, bands, strict=True), 2):
            gap = max(0.0, a.lower - b.upper, b.lower - a.upper)
            if u.wires == v.wires:
                signs.append(gap)
            if u.conjugate == v.conjugate:
                layouts.append(gap)
        return ForecastContrast(
            status, max(signs, default=None), max(layouts, default=None)
        )


def _pair(wires):
    a = tuple(_integer(i, "physical wire", 0) for i in wires)
    if len(a) != 2 or a[0] == a[1]:
        raise ValueError("Supply two different physical wires in probe, partner order")
    return a


def audit_placements(
    forecasts,
    known,
    signals,
    controls,
    shots,
    *,
    layouts,
    tolerance,
    alpha=0.01,
    bias_rms=0.0,
):
    """Compare fixed predictions on a rectangular layout by sign design.

    Use bare X+iY data [layout, sign, half, row, positive lag]. Signs
    are original alone, or original followed by conjugate. Use independent
    binary samples with the same integer shot count per quadrature in every
    entry. Keep the same independently fitted, ordered forecasts across cells.
    layouts contains ordered physical probe and partner IDs per placement.
    Supply three or more independently measured control rows with known
    returns [control,lag]. One complex gain and offset per lag and cell is
    allowed. A control-only projection and a visibility test gate selection.

    The simultaneous error budget concerns RMS distances within this call
    under independent stationary sampling. A conflict compares the same
    prediction across cells differing in just one factor. It diagnoses
    implementation sensitivity, not a unique source of error. A fault
    covariant under all tested encodings can still pass as a real change.
    """
    ids = tuple(_pair(pair) for pair in layouts)
    y, c = np.asarray(signals), np.asarray(controls)
    known = np.asarray(known)
    if (
        not ids
        or len(set(ids)) != len(ids)
        or y.ndim != 5
        or c.ndim != 5
        or y.shape[:3] != c.shape[:3]
        or len(y) != len(ids)
    ):
        raise ValueError("Use distinct placements and matching layout, sign, half axes")
    if known.ndim != 2 or len(known) < 3:
        raise ValueError("Use at least three control rows for the independent residual")
    if not 0 < alpha < 1:
        raise ValueError("Require 0 < alpha < 1")
    for a in (y, c):
        if any(np.shares_memory(left, right) for left, right in combinations(a, 2)):
            raise ValueError("Independent shots required between placements")
    if np.shares_memory(y, c) or any(
        np.shares_memory(a, np.asarray(b))
        for a in (y, c)
        for b in (known, *forecasts.values())
    ):
        raise ValueError("Forecast, signal and control records must be independent")
    if y.shape[1] not in (1, 2):
        raise ValueError("Use original alone or original then conjugate")
    # audit_dynamics uses 2*K+2 limits per sign. Reserve one more for
    # failure of the common affine model on independent controls.
    per = 2 * len(forecasts) + 3
    tail = alpha / (len(ids) * y.shape[1] * per)
    cells = []
    for pair, raw, aux in zip(ids, y, c, strict=True):
        result = audit_dynamics(
            forecasts,
            known,
            raw,
            aux,
            shots,
            tolerance=tolerance,
            alpha=tail * (per - 1) * y.shape[1],
            bias_rms=bias_rms,
        )
        for sign, check in enumerate(result.checks):
            observed = aux[sign].conj() if sign else aux[sign]
            band = _interval(_remove_shared(observed, known), known.size, shots, tail)
            cells.append(PlacementCheck(pair, bool(sign), check, band))

    def contradicts(one, other):
        k = one.fit.selected
        return k is not None and other.fit.profiled[k].lower > tolerance

    visibility_ok = all(
        v.fit.visibility.lower > tolerance and v.control_residual.upper <= tolerance
        for v in cells
    )
    sign_conflict = layout_conflict = False
    if visibility_ok:
        for u, v in combinations(cells, 2):
            if contradicts(u, v) or contradicts(v, u):
                sign_conflict |= u.wires == v.wires
                layout_conflict |= u.conjugate == v.conjugate
    selected = None
    first = cells[0].fit.selected
    baseline = next(iter(forecasts))
    if not visibility_ok:
        outcome = "control_failure"
    elif sign_conflict or layout_conflict:
        outcome = (
            "both_conflicts"
            if sign_conflict and layout_conflict
            else "sign_conflict"
            if sign_conflict
            else "layout_conflict"
        )
    elif first is not None and all(v.fit.selected == first for v in cells):
        selected = first
        if first != baseline:
            outcome = (
                "change_supported"
                if len(ids) > 1 and y.shape[1] == 2
                else "change_candidate"
            )
        elif all(
            v.fit.raw[first].lower > tolerance and v.fit.control_error.lower > 0
            for v in cells
        ):
            outcome = "shared_error"
        else:
            outcome = "baseline_compatible"
    elif all(all(b.lower > tolerance for b in v.fit.profiled.values()) for v in cells):
        outcome = "unexplained"
    else:
        outcome = "inconclusive"
    return PlacementAudit(
        tuple(cells),
        outcome,
        selected,
        bool(sign_conflict),
        bool(layout_conflict),
        float(tolerance),
        float(alpha),
    )


def marked_return(
    basis,
    step,
    steps,
    kick_ev,
    dt_fs,
    *,
    assignment=(0, 1),
    conjugate=False,
    frame_ev=0.0,
    axis="X",
    wire_error_ev=(0.0, 0.0),
    measure=True,
):
    """Small-system reference circuit with two explicit phase markers.

    basis is a real unitary preparation mapping computational addresses
    1 and 2 to the probe and partner and fixing the vacuum. Its transpose
    decodes these addresses before marking. Supply a data-only step that
    fixes vacuum. For conjugate=True supply its complex conjugate in the
    SAME order. The function reverses the kick and rotating phase. Raw
    Y must be negated when decoding this second orientation.

    Wire 0 reads the return, the next n wires hold data, and the final
    two are marker slots. assignment maps (probe, partner) to these slots.
    wire_error_ev is an optional laboratory-frame offset on the two fixed
    slots. It is never automatically swapped or negated. Marker wires
    must remain pinned at the phase gates to interpret physical errors.
    Full basis preparation can be expensive.
    """
    count = _integer(steps, "steps")
    tau = _positive(dt_fs, "dt_fs") / HBAR_EV_FS
    order = _pair(assignment)
    params = np.asarray([kick_ev, wire_error_ev])
    if (
        params.shape != (2, 2)
        or params.dtype.kind not in "iuf"
        or not np.isfinite(params).all()
    ):
        raise ValueError("Supply two real shifts and two real wire errors")
    if not isinstance(measure, bool | np.bool_):
        raise ValueError("measure must be boolean")
    n = step.num_qubits
    if (
        n < 2
        or basis.num_qubits != n
        or step.num_clbits
        or basis.num_clbits
        or set(order) != {0, 1}
    ):
        raise ValueError(
            "Require matching data registers and a permutation of slots 0 and 1"
        )
    if (
        axis not in ("X", "Y")
        or not np.isfinite(frame_ev)
        or not isinstance(conjugate, bool | np.bool_)
    ):
        raise ValueError("Invalid quadrature, frame or conjugate flag")
    qc = QuantumCircuit(n + 3, int(measure))
    data = list(range(1, n + 1))
    slots = [n + 1, n + 2]
    s = -1 if conjugate else 1
    qc.h(0)
    qc.cx(0, data[0])
    qc.compose(basis, qubits=data, inplace=True)
    mark = QuantumCircuit(n + 2)
    for j, slot in enumerate(order):
        flip = [k for k in range(n) if k != j]
        mark.x(flip)
        mark.mcx(list(range(n)), n + slot)
        mark.x(flip)
    undo = basis.inverse()
    unmark = mark.inverse()
    for _ in range(count):
        qc.compose(undo, qubits=data, inplace=True)
        qc.compose(mark, qubits=data + slots, inplace=True)
        for j, slot in enumerate(order):
            qc.p(-s * float(params[0, j]) * tau, slots[slot])
        for k, wire in enumerate(slots):
            qc.p(-float(params[1, k]) * tau, wire)
        qc.compose(unmark, qubits=data + slots, inplace=True)
        qc.compose(basis, qubits=data, inplace=True)
        qc.compose(step, qubits=data, inplace=True)
    qc.compose(undo, qubits=data, inplace=True)
    qc.cx(0, data[0])
    qc.p(s * frame_ev * tau * count, 0)
    if axis == "Y":
        qc.sdg(0)
    qc.h(0)
    if measure:
        qc.measure(0, 0)
    return qc
