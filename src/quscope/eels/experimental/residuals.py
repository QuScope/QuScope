"""Check residuals in both directions after testing response forecasts."""

from dataclasses import dataclass
from math import log, sqrt

from .dispersion import _integer
from .witness import WitnessAudit, response_witnesses


@dataclass(frozen=True)
class ResidualBound:
    """Interval for the magnitude of one signed mean projection."""

    origin: str
    alternative: str
    projection: float
    radius: float
    lower: float
    upper: float


@dataclass(frozen=True)
class ResponseResiduals:
    """Original decision and separately flagged surviving forecasts."""

    decision: WitnessAudit
    bounds: tuple[ResidualBound, ...]
    flagged: tuple[str, ...]


def audit_response_residuals(
    forecasts,
    known,
    signals,
    controls,
    shots,
    *,
    bias_rms,
    control_tolerance,
    records=1,
    alpha=0.01,
):
    """Test for model discrepancy even when a residual points away from a rival.

    Arguments and shot assumptions follow response_witnesses. Use the number
    of planned records, including failures, with the same candidate count.
    For unequal candidate counts use one call family per count and split alpha.
    Freeze candidate forecasts and directions independently of test shots.

    The original decisions retain their per-record error budgets. The separate
    two-sided bounds cover all ordered projections across the supplied family
    at error probability alpha, conditional on training, under independent
    stationary shots within each contrast. Records may share controls.
    Each lower bound also bounds the RMS mean discrepancy from below on the
    active cells. A surviving forecast is flagged if any lower bound exceeds
    bias_rms. Absence of a flag cannot certify an RMS upper bound. A failed
    control or identical forecasts may leave no testable directions.
    """
    records = _integer(records, "records")
    decision = response_witnesses(
        forecasts,
        known,
        signals,
        controls,
        shots,
        bias_rms=bias_rms,
        control_tolerance=control_tolerance,
        alpha=alpha,
    )
    pairs = len(forecasts) * (len(forecasts) - 1)
    # The original one-sided test reserves two further checks per cell.
    # Rescale its exact shot coefficient norm for the new two-sided family.
    original_tests = pairs + 2 * len(decision.controls)
    factor = sqrt(
        (log(2 * records * pairs) - log(alpha)) / (log(original_tests) - log(alpha))
    )
    bounds = []
    failed = set()
    for w in decision.witnesses:
        radius = factor * w.radius
        lo = max(0.0, abs(w.projection) - radius)
        bounds.append(
            ResidualBound(
                w.origin,
                w.alternative,
                w.projection,
                radius,
                lo,
                abs(w.projection) + radius,
            )
        )
        if lo > bias_rms:
            failed.add(w.origin)
    flagged = tuple(k for k in decision.possible if k in failed)
    return ResponseResiduals(decision, tuple(bounds), flagged)
