"""Two-sided error diagnostic for a forecast selected by a one-sided rule."""

from math import log, sqrt

import numpy as np
import pytest

from quscope.eels.experimental import audit_response_residuals


def audit(records=1, bad=False, tie=False, error=-0.30):
    z = np.exp(2j * np.pi * np.arange(3)[:, None] / 3 + 0.1j * np.arange(7))
    controls = np.zeros((1, 2, 3, 7), complex)
    if not bad:
        controls[:] = 0.8 * z
    f = np.zeros((1, 2, 7), complex)
    signals = np.full((1, 2, 2, 7), error, complex)
    return audit_response_residuals(
        {"a": f, "b": f.copy() if tie else f + 0.6},
        z,
        signals,
        controls,
        5000,
        bias_rms=0.08,
        control_tolerance=0.12,
        records=records,
    )


def test_negative_projection_disproves_small_error_without_changing_choice():
    result = audit(36)
    assert result.decision.possible == ("a",)
    assert result.flagged == ("a",)
    first = result.bounds[0]
    assert first.projection == pytest.approx(-0.3)
    # 14 signal entries, shared offset from three controls with two rows.
    radius = sqrt(log(2 * 36 * 2 / 0.01) * (1 + 2 / 3) / (5000 * 14))
    assert first.radius == pytest.approx(radius)
    assert first.lower == pytest.approx(0.3 - radius)
    assert first.upper == pytest.approx(0.3 + radius)
    assert audit().bounds[0].lower > first.lower
    clean = audit(error=0)
    assert not clean.flagged and clean.bounds[0].lower == 0


def test_unavailable_contrasts_and_invalid_multiplicity():
    for result in [audit(bad=True), audit(tie=True)]:
        assert not result.flagged and not result.bounds
    assert audit(bad=True).decision.outcome == "control_failure"
    assert audit(tie=True).decision.outcome == "unresolved"
    for invalid in [True, 0, 1.5]:
        with pytest.raises(ValueError):
            audit(invalid)
