"""The flag-readout lower bound and its comparison with the classical estimate."""

import dataclasses
import math

import numpy as np
import pytest

from quscope.frozen_phonon import (
    Displacements,
    compare_quantum,
    estimate_mean,
    flag_call_lower_bound,
)
from quscope.frozen_phonon.estimator import Estimate

from .test_signal import signal


def estimate(**changes):
    values = {
        "mean": 0.19,
        "standard_error": 5e-5,
        "epsilon": 1e-4,
        "confidence": 0.95,
        "method": "multilevel",
        "uses_control": True,
        "grids": ((64, 64), (512, 512)),
        "samples": (500, 32),
        "production_cost": 100.0,
        "setup_cost": 50.0,
        "plain_cost": 20000.0,
        "pilot_signals": tuple(np.random.default_rng(1).normal(0.19, 0.0075, 32)),
    }
    return Estimate(**{**values, **changes})


def test_bound_is_reached_by_coherent_repetition():
    """For a single configuration, repeated calls separate the two specimens optimally."""
    p, epsilon, alpha = 0.1876, 1e-4, 0.05
    theta, delta = math.asin(math.sqrt(p)), math.asin(epsilon / math.sqrt(p * (1 - p)))
    low, high = (math.sin(theta + s * delta / 2) ** 2 for s in (-1, 1))
    assert high - low == pytest.approx(2 * epsilon, rel=1e-9)
    calls = flag_call_lower_bound([p], epsilon, alpha)
    assert math.sin(calls * delta) == pytest.approx(1 - 2 * alpha, rel=1e-9)


def test_bound_scales_as_inverse_epsilon_and_ignores_configuration_variance():
    rng = np.random.default_rng(2)
    noisy, quiet = rng.normal(0.19, 0.0075, 100000), rng.normal(0.19, 0.0017, 100000)
    bound = flag_call_lower_bound(noisy, 1e-4, 0.05)
    assert flag_call_lower_bound(noisy, 1e-5, 0.05) == pytest.approx(10 * bound)
    assert flag_call_lower_bound(quiet, 1e-4, 0.05) == pytest.approx(bound, rel=2e-3)
    # 4,371 calls for SrTiO3, 78 A in QuScope Bench, with mean 0.1876 and SD 0.0075.
    bench = flag_call_lower_bound(rng.normal(0.1876, 0.0075, 20000), 1e-4, 0.05)
    assert bench == pytest.approx(4371, rel=2e-3)


def test_comparison_from_an_estimate():
    result = compare_quantum(estimate())
    assert result.classical_cost == 150
    assert 0.98 * 4390 < result.flag_calls < result.ideal_flag_calls
    assert result.break_even == pytest.approx(150 / result.flag_calls)
    assert "Not worth it unless" in str(result)


def test_expensive_classical_case_is_not_ruled_out():
    result = compare_quantum(estimate(production_cost=20000.0))
    assert result.break_even > 1
    assert "Not ruled out" in str(result)


def test_missed_tolerance_is_charged_to_the_classical_side():
    wide = estimate(standard_error=2e-4)
    assert compare_quantum(wide).classical_cost == pytest.approx(
        100 * (wide.half_width / 1e-4) ** 2 + 50
    )


def test_no_bound_without_scattering():
    result = compare_quantum(estimate(mean=0.0, pilot_signals=(0.0,) * 32))
    assert result.flag_calls == 0 and result.break_even == math.inf
    assert "says nothing" in str(result)


@pytest.mark.parametrize("epsilon", [1e-2, 2e-5])
def test_estimator_supplies_the_signals(epsilon):
    """Both the plain and the variance-reduced path keep finest-grid signals."""
    problem = signal(64)
    source = Displacements(problem.atoms, 0.12)
    options = {"training": 30, "pilot": 40, "correction_pilot": 20}
    result = estimate_mean(problem, source, epsilon, **options)
    assert (result.method == "plain") == (epsilon == 1e-2)
    assert len(result.pilot_signals) == 32 and "pilot_signals" not in repr(result)
    assert np.mean(result.pilot_signals) == pytest.approx(result.mean, rel=0.1)
    direct = flag_call_lower_bound(result.pilot_signals, epsilon, 0.05)
    assert 0.8 * direct < compare_quantum(result).flag_calls <= direct


@pytest.mark.parametrize(
    "signals, epsilon, alpha",
    [([], 1e-4, 0.05), ([1.2], 1e-4, 0.05), ([0.2], 0, 0.05), ([0.2], 1e-4, 0.5)],
)
def test_invalid_inputs(signals, epsilon, alpha):
    with pytest.raises(ValueError):
        flag_call_lower_bound(signals, epsilon, alpha)


def test_comparison_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        compare_quantum(estimate()).flag_calls = 1
