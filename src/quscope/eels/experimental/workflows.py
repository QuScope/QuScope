"""Reports that combine the experimental checks and keep their conditions visible.

Nothing here adds a statistical method. Each function calls existing routines,
keeps their return objects and records what a later reader needs in order not
to over-read the result: units, support, which points were measured, which
controls ran and how they came out.
"""

from dataclasses import dataclass, field

import numpy as np

from .compatibility import ReuseAudit
from .dispersion import _integer
from .lineshape import LineShapeCheck, audit_broadening
from .residuals import ResponseResiduals
from .shift_witness import fit_shift_witness, shifted_band
from .visibility import (
    band_bank,
    classify,
    paired_contrast,
    resolution_decision,
    weight_intervals,
)

RESPONSE_KINDS = ("signed local-kick response", "nonnegative spectral measure")
TRACE_ORIGINS = ("uniform sector state", "summed loss spectrum")


@dataclass(frozen=True)
class Provenance:
    """What a result is, in which units, and what stands behind it.

    response separates a signed local-kick response, which can be negative
    and is not a probability, from a nonnegative spectral measure. measured
    and inferred are disjoint point indices. uncertainty lists the error
    sources an interval covers and excluded those it does not. controls maps
    a control's name to its outcome.
    """

    response: str
    q_units: str
    energy_units: str
    time_units: str
    support: tuple | None = None
    sector: str | None = None
    weights: str | None = None
    measured: tuple = ()
    inferred: tuple = ()
    uncertainty: tuple = ()
    excluded: tuple = ()
    shots: int | None = None
    circuits: int | None = None
    backend: str | None = None
    controls: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.response not in RESPONSE_KINDS:
            raise ValueError(f"response must be one of {RESPONSE_KINDS}")
        if set(self.measured) & set(self.inferred):
            raise ValueError("A point is either measured or inferred")
        if self.support is not None and not self.support[0] < self.support[1]:
            raise ValueError("Specify an increasing spectral support")

    @property
    def is_spectral_measure(self):
        return self.response == RESPONSE_KINDS[1]


# Visibility: occupancy, probe visibility and resolution stay separate.


@dataclass(frozen=True)
class SectorTrace:
    """Counts of a normalized trace over one sector of dimension `dimension`.

    Only a trace taken on the uniform state of the whole sector, with the
    Hamiltonian and support of the probes, can show that a band is empty.
    Set complete=False if any of that is in doubt. A trace obtained by
    summing a measured loss spectrum is never complete: momenta that were
    not probed and levels dark to every probe are missing from the sum.
    """

    counts: np.ndarray
    dimension: int
    complete: bool
    origin: str = TRACE_ORIGINS[0]

    def __post_init__(self):
        _integer(self.dimension, "sector dimension")
        if self.origin not in TRACE_ORIGINS:
            raise ValueError(f"origin must be one of {TRACE_ORIGINS}")

    @property
    def usable(self):
        return bool(self.complete) and self.origin == TRACE_ORIGINS[0]


@dataclass(frozen=True)
class Broadening:
    """Two line banks on the same output grid for a resolution check.

    Without coarse_counts the coarse profile is the fine record refiltered,
    which is computational broadening. With coarse_counts it is a second
    acquisition and carries its own shot noise and its own device state.
    """

    fine: object
    coarse: object
    separation: int
    coarse_counts: np.ndarray | None = None
    record: int = 0


@dataclass(frozen=True)
class ResolutionReport:
    decision: str
    fine: tuple
    coarse: tuple
    broadening: str


@dataclass(frozen=True)
class VisibilityReport:
    """Three answers that must not be merged.

    occupancy [band, 2] bounds the fraction of sector levels in each band, or
    is None without a usable trace. levels [band] is the matching integer
    range. visibility [band] is the decision of classify for the first probe
    against the alternatives. probes [probe, band, 2] are absolute weight
    intervals. heralds [record, 2] gives failed and total trials, probes
    first, then the trace. absence [band] is True only where a usable trace
    bounds the band below one level.
    """

    occupancy: np.ndarray | None
    levels: tuple
    visibility: tuple
    probes: np.ndarray
    resolution: ResolutionReport | None
    heralds: np.ndarray
    absence: tuple
    trace_note: str
    provenance: Provenance | None = None


def _heralds(counts):
    n = np.asarray(counts)
    return [int(n[:, 2].sum()), int(n.sum())]


def visibility_report(
    support,
    centres,
    radius,
    probes,
    *,
    trace=None,
    broadening=None,
    alpha=0.01,
    dark=0.02,
    visible=0.05,
    provenance=None,
):
    """Classify bands from momentum probes, an optional trace and two widths.

    probes is a sequence of (degree + 1, 3) count records of positive,
    negative and failed-herald outcomes on the clock of `support`. The first
    is the requested momentum and the others are alternatives on the same
    Hamiltonian and sector. Failed heralds stay in every total. alpha is
    shared by all records and banks used in this call.

    Without a usable SectorTrace no band can be called absent: dark probes
    give "unresolved" or, with a trace, "occupied, probes dark". The
    assumptions of band_bank, classify and paired_contrast apply unchanged.
    """
    records = [np.asarray(c) for c in probes]
    if not records or any(c.shape != records[0].shape for c in records):
        raise ValueError("Supply at least one probe record, all of one shape")
    if provenance is not None and not provenance.is_spectral_measure:
        raise ValueError("Band weights need a nonnegative spectral measure")
    bank = band_bank(support, len(records[0]) - 1, centres, radius)
    family = len(records) + (trace is not None) + 2 * (broadening is not None)
    weights = np.array(
        [weight_intervals(bank, c, alpha=alpha, family=family) for c in records]
    )
    heralds = [_heralds(c) for c in records]
    occupancy, dimension, note = None, 1, "no trace supplied: no absence claim"
    if trace is not None:
        measured = weight_intervals(bank, trace.counts, alpha=alpha, family=family)
        heralds.append(_heralds(trace.counts))
        if trace.usable:
            occupancy, dimension, note = (
                measured,
                trace.dimension,
                "complete sector trace",
            )
        elif trace.origin != TRACE_ORIGINS[0]:
            note = "trace is a summed loss spectrum: no absence claim"
        else:
            note = "trace marked incomplete: no absence claim"
    labels, levels = [], []
    for b in range(len(weights[0])):
        result = classify(
            None if occupancy is None else occupancy[b],
            weights[:, b],
            dimension,
            dark=dark,
            visible=visible,
        )
        labels.append(result["decision"])
        levels.append(
            None
            if occupancy is None or result["levels"] is None
            else tuple(result["levels"])
        )
    resolution = None
    if broadening is not None:
        counts = records[_integer(broadening.record, "record", 0)]
        second = (
            counts if broadening.coarse_counts is None else broadening.coarse_counts
        )
        fine = paired_contrast(
            broadening.fine, counts, broadening.separation, alpha=alpha, family=family
        )
        coarse = paired_contrast(
            broadening.coarse, second, broadening.separation, alpha=alpha, family=family
        )
        resolution = ResolutionReport(
            resolution_decision(
                fine, coarse, weights[broadening.record], centres, radius
            ),
            fine,
            coarse,
            "computational"
            if broadening.coarse_counts is None
            else "second acquisition",
        )
    return VisibilityReport(
        occupancy,
        tuple(levels),
        tuple(labels),
        weights,
        resolution,
        np.array(heralds),
        tuple(label == "absent in sector" for label in labels),
        note,
        provenance,
    )


# Scans: record every acquisition so the decisions can be replayed offline.


class ScanLog:
    """Wrap an acquire callback, keep what it returned, and replay it later.

    Pass the log wherever a scan expects `acquire`. A replay returns the
    stored data in order and raises if the scan asks for anything else, so a
    reprocessing run cannot silently take a different path through the data.
    Discovery, validation and calibration records stay separate calls.
    """

    def __init__(self, acquire=None, calls=()):
        self._acquire = acquire
        self.calls = [
            (tuple(np.array(r) for r in req), np.array(data)) for req, data in calls
        ]
        self._next = 0

    def __call__(self, *request):
        req = tuple(np.array(r) for r in request)
        if self._acquire is not None:
            data = np.array(self._acquire(*request))
            self.calls.append((req, data))
            return data.copy()
        if self._next >= len(self.calls):
            raise ValueError("The replay asked for more data than was recorded")
        saved, data = self.calls[self._next]
        if len(saved) != len(req) or not all(
            np.array_equal(a, b) for a, b in zip(saved, req, strict=True)
        ):
            raise ValueError(
                f"The replay diverged from the recording at call {self._next}"
            )
        self._next += 1
        return data.copy()

    @property
    def exhausted(self):
        return self._next == len(self.calls)

    def replay(self):
        """A fresh offline copy that starts from the first recorded call."""
        return ScanLog(None, self.calls)

    def save(self, path):
        arrays = {"calls": np.array(len(self.calls))}
        for k, (req, data) in enumerate(self.calls):
            arrays[f"n{k}"] = np.array(len(req))
            arrays[f"d{k}"] = data
            arrays.update({f"r{k}_{i}": r for i, r in enumerate(req)})
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            calls = [
                (tuple(z[f"r{k}_{i}"] for i in range(int(z[f"n{k}"]))), z[f"d{k}"])
                for k in range(int(z["calls"]))
            ]
        return cls(None, calls)


CONFLICTS = ("encoding_conflict", "sign_conflict", "layout_conflict", "both_conflicts")


@dataclass(frozen=True)
class CheckSummary:
    """One check in common terms. `outcome` is the label of the original audit.

    status is "control failed", "supported" or "unresolved". Supported means
    that one forecast other than nothing passed every gate of that audit. It
    stays conditional on the audit's assumptions and never names a cause.
    """

    source: str
    outcome: str
    status: str
    selected: str | None = None


def check_summary(audit):
    """Reduce a dynamics, placement, witness or residual audit to one status."""
    flagged = ()
    if isinstance(audit, ResponseResiduals):
        flagged, audit = audit.flagged, audit.decision
    outcome = getattr(audit, "outcome", None)
    if not isinstance(outcome, str):
        raise ValueError("Expected an audit with an outcome")
    selected = getattr(audit, "selected", None)
    if selected is None and outcome == "isolated":
        selected = audit.possible[0]
    if outcome == "control_failure":
        status = "control failed"
    elif outcome in ("change_supported", "isolated") and selected not in flagged:
        status = "supported"
    else:
        status = "unresolved"
    return CheckSummary(type(audit).__name__, outcome, status, selected)


@dataclass(frozen=True)
class ScanOutcome:
    """Why a shared scan was or was not reused.

    cause is one of
    "hardware control failed": a control did not pass, so nothing is attributed;
    "shift fit rejected": the rank-one shift was rejected and every supplied
    control passed;
    "unresolved": the shift was not rejected (which does not validate it), or
    it was rejected with no control to say whether the device or the
    specimen is responsible.
    An error that follows every transformation of the Hamiltonian passes the
    controls and looks like a genuine shift.
    """

    cause: str
    rejected: bool
    verdicts: tuple
    checks: tuple


def scan_outcome(audit, *checks):
    """Combine a ReuseAudit with any number of control audits or booleans."""
    if not isinstance(audit, ReuseAudit):
        raise ValueError("Expected the ReuseAudit of the scan")
    summaries = tuple(
        CheckSummary(
            "bool",
            "passed" if c else "control_failure",
            "supported" if c else "control failed",
        )
        if isinstance(c, bool | np.bool_)
        else check_summary(c)
        for c in checks
    )
    rejected = audit.use_direct
    if any(s.status == "control failed" for s in summaries):
        cause = "hardware control failed"
    elif rejected and summaries:
        cause = "shift fit rejected"
    else:
        cause = "unresolved"
    return ScanOutcome(
        cause, rejected, tuple(str(v) for v in audit.verdicts), summaries
    )


# Thermal returns: a change in a cropped, normalized return and its controls.


@dataclass(frozen=True)
class ThermalChangeReport:
    """A temperature comparison with the choices that shape it written down.

    window is the energy band kept before normalization, normalization says
    what each return was divided by, and displacement is the range of rigid
    energy shifts the histogram control allows for. change compares the two
    temperatures, null compares two runs at one temperature, and gap holds
    the held-out witness separations for the forward and reversed roles.

    status is "control failed" if the same-temperature runs differ, "no
    resolved change", "change resolved, controls incomplete", "change beyond
    a displacement in range" or "change resolved, displacement not excluded".
    None of these identifies a mechanism: cropping after a shift, a
    temperature-dependent width and drift all change a cropped return.
    """

    window: tuple
    normalization: str
    displacement: tuple | None
    change: LineShapeCheck
    null: LineShapeCheck | None
    gap: tuple | None
    status: str
    provenance: Provenance | None = None


def _gap(calibration, test, angles, margin):
    source, target = (shifted_band(x, margin) for x in calibration)
    witness = fit_shift_witness(source, target[margin], angles)
    held_source, held_target = (shifted_band(x, margin) for x in test)
    return witness.separation(held_source, held_target[margin])


def thermal_change_report(
    hits,
    shots,
    *,
    window,
    normalization,
    same_temperature=None,
    histograms=None,
    angles=None,
    margin=0,
    cell=None,
    gap_radius=0.0,
    alpha=0.01,
    provenance=None,
):
    """Audit a warm-to-cold change in return probability together with controls.

    hits [2, times] holds all-zero counts, reference temperature first, as for
    audit_broadening. same_temperature is an equally shaped pair of
    independent runs at one temperature and is the null control. histograms
    is ((calibration_warm, calibration_cold), (test_warm, test_cold)), four
    energy histograms padded by `margin` cells of width `cell` on each side,
    with `angles` [cropped energy, time] as for fit_shift_witness. The witness
    is fitted on the calibration pair and scored on the test pair, in both
    directions. gap_radius is the uncertainty of that score, which this
    function does not derive: zero is right only for exact histograms.
    """
    window = tuple(float(x) for x in window)
    if len(window) != 2 or not window[0] < window[1]:
        raise ValueError("Specify the energy window as (low, high)")
    if not normalization:
        raise ValueError("State what each return was normalized by")
    if not np.isfinite(gap_radius) or gap_radius < 0:
        raise ValueError("Invalid gap radius")
    records = 1 + (same_temperature is not None)
    change = audit_broadening(hits, shots, records=records, alpha=alpha)
    null = (
        None
        if same_temperature is None
        else audit_broadening(same_temperature, shots, records=records, alpha=alpha)
    )
    gap = displacement = None
    if histograms is not None:
        if angles is None or cell is None or not cell > 0:
            raise ValueError(
                "The histogram control needs angles and a positive cell width"
            )
        margin = _integer(margin, "margin", 0)
        calibration, test = histograms
        gap = (
            _gap(calibration, test, angles, margin),
            _gap(calibration[::-1], test[::-1], angles, margin),
        )
        displacement = (-margin * float(cell), margin * float(cell))
    if null is not None and (null.rejects_broadening or null.rejects_narrowing):
        status = "control failed"
    elif not (change.rejects_broadening or change.rejects_narrowing):
        status = "no resolved change"
    elif null is None or gap is None:
        status = "change resolved, controls incomplete"
    elif max(gap) > gap_radius:
        status = "change beyond a displacement in range"
    else:
        status = "change resolved, displacement not excluded"
    return ThermalChangeReport(
        window, str(normalization), displacement, change, null, gap, status, provenance
    )
