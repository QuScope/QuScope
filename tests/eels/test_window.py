"""Check finite-time limits and the spectral-grid Hadamard circuit."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from quscope.eels.experimental.window import plan_window, window_circuit


def test_midpoints_with_endian_and_half_bin_phase():
    p = np.array([4, 0, 5, 1, 9, 0, 2, 3]) / 24
    for k in range(9):
        qc = window_circuit(p, k, measure=False)
        x = 2 * Statevector.from_instruction(qc).probabilities([3])[0] - 1
        assert x == pytest.approx(p @ np.cos(np.pi * k * (np.arange(8) + 0.5) / 8))


def test_grid_error_and_rounded_hoeffding_budget():
    y = np.linspace(0, 1, 32) ** 2
    plan = plan_window(y, 1.2, 12, 1024)
    n = plan.shots
    assert n.min() >= 1 and sum(n) == 1024
    basis = np.cos(np.pi * np.outer(np.arange(32) + 0.5, np.arange(13)) / 32)
    assert plan.grid_error == pytest.approx(max(abs(basis @ plan.coefficients - y)))
    counts = np.stack([n, n * 0, n // 2])
    result = plan.estimate(counts, [1, -1, 0])
    assert result.truncation == pytest.approx(2 * plan.grid_error)
    assert result.value == pytest.approx(2 * plan.coefficients[1:].sum())
    assert result.shot_radius == pytest.approx(
        np.sqrt(4 * np.log(200) * np.sum(plan.coefficients[1:] ** 2 / n))
    )
    assert result.shot_radius <= np.linalg.norm(plan.coefficients[1:], 1) * np.sqrt(
        4 * np.log(200) / (1024 - 12)
    )


def test_edges_and_invalid_inputs():
    plan = plan_window(np.ones(8), 2, 4, 11)
    assert plan.estimate(plan.shots).interval == pytest.approx((1, 1))
    for x in ([1], [0.5, 0.2], [-1, 2], [0.2, 0.3, 0.5]):
        with pytest.raises(ValueError):
            window_circuit(x, 1)
    for y in ([0, 1, 0], [0, -1, 0, 1], [0, 2, 0, 1]):
        with pytest.raises(ValueError):
            plan_window(y, 1.0, 3, 9)
    for x in (plan.shots + 1, -plan.shots, plan.shots / 2, plan.shots[1:]):
        with pytest.raises(ValueError):
            plan.estimate(x)
