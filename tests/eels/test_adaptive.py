"""Acquisition, exact evolution and constrained risk checks without a provider."""

import numpy as np
import pytest
from scipy.optimize import minimize

from quscope.eels.experimental.adaptive import AdaptiveScan, _weights
from quscope.eels.experimental.dispersion import BrightState, loss_kernel


def small_scan():
    energy = np.linspace(6.3, 7.35, 47)
    kernel = loss_kernel(energy, 8, 0.7, reference_ev=6.9, hwhm_ev=0.08)
    return AdaptiveScan(
        np.linspace(0.0, 0.64, 9), 0.30, 0.7, kernel, np.full((8, 2), 250)
    )


def test_multisource_matches_independent_circuits():
    policy = small_scan()
    model = BrightState([[6.61, 0.12], [0.12, 6.85]], 0.7, 6.9)
    source = np.stack(
        [model.statevector_returns(8, shift_ev=x) for x in policy.source_ev]
    )
    calls = []

    def sample(i, indices):
        calls.append((i, indices))
        return source[indices]

    stages = list(policy.run(sample, 3, max_direct=4))
    np.testing.assert_array_equal(calls[0][1], policy.pilot)
    assert [i for i, _ in calls] == [0, 0, 1, 2]
    assert sum(len(indices) for _, indices in calls) == 27
    for i, stage in enumerate(stages, 1):
        assert stage.counts.sum() == i * policy.size
        assert np.count_nonzero(stage.counts[:-1]) <= 4
        assert stage.counts[:-1].max() <= i
        assert stage.counts[-1] >= len(policy.pilot) - 2
        assert np.all(stage.weights >= 0)
        assert not np.any(stage.weights[stage.counts == 0])
        np.testing.assert_allclose(stage.weights.sum(axis=0), 1, atol=1e-14)
        np.testing.assert_allclose(stage.returns, source[:-1], rtol=0, atol=2e-13)
        np.testing.assert_allclose(
            stage.spectra, (source[:-1] @ policy.kernel.T).real, atol=1e-12
        )


def test_weights_match_constrained_minimum():
    rng = np.random.default_rng(3910)
    x = np.array([-0.5, -0.05, 0.35, 0.5, 0.21])
    distance = abs(x[:, None] - x[None, :-1])
    variance = rng.uniform(0.4, 2, size=distance.shape)
    counts = np.array([[3, 1, 5, 0, 2], [0, 1, 1, 4, 1]])
    for slope in [0.0, 0.3, 7.0, 80.0]:
        weights, risks = _weights(counts, variance, distance, slope)
        for n, w, risk in zip(counts, weights, risks, strict=True):
            assert np.all(w[n == 0] == 0.0)
            assert np.all(w >= 0)
            np.testing.assert_allclose(w.sum(axis=0), 1.0)
            total = 0.0
            for j in range(len(x) - 1):
                keep = n > 0
                d = distance[keep, j]
                matrix = np.diag(variance[keep, j] / n[keep]) + slope * np.outer(d, d)
                result = minimize(
                    lambda v, matrix=matrix: v @ matrix @ v,
                    np.full(len(d), 1.0 / len(d)),
                    bounds=[(0, 1)] * len(d),
                    constraints={"type": "eq", "fun": lambda v: sum(v) - 1},
                    method="SLSQP",
                    tol=1e-12,
                )
                assert result.success
                assert w[keep, j] @ matrix @ w[keep, j] == pytest.approx(
                    result.fun, abs=2e-9
                )
                total += result.fun
            assert risk == pytest.approx(total, abs=5e-9)


def test_pilot_changes_decisions_and_future_data_do_not():
    policy = small_scan()
    model = BrightState([[6.61, 0.12], [0.12, 6.85]], 0.7, 6.9)
    table = np.stack(
        [model.statevector_returns(8, shift_ev=x) for x in policy.source_ev]
    )

    def run(corrupt_at):
        calls = []

        def sample(b, sites):
            result = table[sites].copy()
            if len(calls) == corrupt_at:
                result[sites != policy.size, 1:] *= -1
            calls.append(sites)
            return result

        return list(policy.run(sample, blocks=2))

    a, b, c = run(None), run(0), run(1)
    assert a[0].planning_slope_squared == 0
    assert b[0].planning_slope_squared > 0
    assert not np.array_equal(a[0].sources, b[0].sources)
    np.testing.assert_array_equal(a[0].sources, c[0].sources)
    assert c[1].planning_slope_squared == pytest.approx(c[0].slope_squared)
    assert c[1].planning_slope_squared > 0


def test_schedule_validation_precedes_sampling():
    scan = small_scan()

    def forbidden(*args):
        pytest.fail("Invalid request reached sampler")

    for bad in (0, 1, 10, False):
        with pytest.raises(ValueError):
            list(scan.run(forbidden, max_direct=bad))
    plan = np.full((2, 9), 9)
    plan[0, : len(scan.pilot)] = scan.pilot
    plan[1, 0:2] = [4, 4]
    with pytest.raises(ValueError):
        list(scan.run(forbidden, 2, fixed=plan))
    plan[1, 1] = 1
    with pytest.raises(ValueError):
        list(scan.run(forbidden, 2, fixed=plan, max_direct=2))
    with pytest.raises(ValueError):
        list(scan.run(lambda i, x: np.zeros((len(x), 9))))
    for shots in (np.zeros((8, 2), int), np.ones((8, 2)), np.ones((9, 2), int)):
        with pytest.raises(ValueError):
            AdaptiveScan(scan.source_ev[:-1], 0.30, 0.7, scan.kernel, shots)
