"""Independent checks of the projected updates and adaptive validation rule."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from quscope.eels.experimental import ChannelModel, channel_returns, select_channels
from quscope.eels.experimental.dispersion import (
    HBAR_EV_FS,
    BrightState,
    shifted_returns,
)
from quscope.eels.experimental.phonon import projected_statevector, shifted_blocks
from scipy.linalg import expm


def test_embedded_updates_match_independent_matrix_powers():
    rng = np.random.default_rng(213)
    n = 7
    u = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
    for r in [1, 2, 3, 5]:
        c = np.stack([np.linalg.matrix_power(u, k)[:r, :r] for k in range(20)])
        h = rng.normal(size=(6, r, r)) + 1j * rng.normal(size=(6, r, r))
        h += h.conj().transpose(0, 2, 1)
        h[0] = 0
        actual = channel_returns(c, h, 0.21)
        for row, m in zip(actual, h, strict=True):
            d = np.eye(n, dtype=complex)
            d[:r, :r] = expm(-1j * 0.21 * m / HBAR_EV_FS)
            reference = np.stack(
                [np.linalg.matrix_power(u @ d, k)[:r, :r] for k in range(len(c))]
            )
            np.testing.assert_allclose(row, reference, rtol=0, atol=2e-13)


def test_recovery_of_common_phase_and_independent_qiskit_kicks():
    m = BrightState([[0.21, 0.33, 0.06], [0.33, -0.15, 0.17], [0.06, 0.17, 0.41]], 0.3)
    c = projected_statevector(m, (0, 1), 9)
    shifts = np.array([-0.21, 0.0, 0.33])
    expected = shifted_blocks(c, shifts, m.dt_fs)
    np.testing.assert_allclose(
        channel_returns(c, shifts[:, None, None] * np.eye(2), m.dt_fs),
        expected,
        atol=1e-13,
        rtol=0,
    )
    one = channel_returns(c[:, :1, :1], shifts[:, None, None], m.dt_fs)
    np.testing.assert_allclose(
        one[:, :, 0, 0],
        shifted_returns(c[:, 0, 0], shifts, m.dt_fs),
        atol=1e-13,
        rtol=0,
    )
    step = QuantumCircuit(3)
    for j, x in enumerate([0.13, -0.29]):
        step.p(-x * m.dt_fs / HBAR_EV_FS, j)
    step.compose(m.step(), inplace=True)
    pred = channel_returns(c, np.diag([0.13, -0.29])[None], m.dt_fs)[0]
    for k in (0, 1):
        state = Statevector.from_int(1 << k, 2**3)
        for row in pred[1:]:
            state = state.evolve(step)
            np.testing.assert_allclose(
                state.data[[1, 2]], row[:, k], atol=1e-13, rtol=0
            )


def problem(added):
    model = BrightState([[0.12, 0.37], [0.37, -0.18]], 0.45)
    ref = projected_statevector(model, (0, 1), 20)
    x = np.array([0.0, -1.0, 1.0, -0.7, 0.7, -0.45, 0.45])
    one = ChannelModel("one", (0,), x[None, :, None, None], [[0.1]])
    h = np.stack(
        [x[:, None, None] * np.diag([1, 0]), x[:, None, None] * np.diag([0, 1])]
    )
    two = ChannelModel("two", (0, 1), h, [[0.1, 0]])
    c = channel_returns(ref, 0.16 * h[0] + added * h[1], 0.45)[:, :, 0, 0]
    return ref, [two, one], c


@pytest.mark.parametrize("added,expected", [(0.0, "one"), (0.24, "two")])
def test_minimum_dimension_and_acquisition_cost(added, expected):
    ref, models, c = problem(added)
    calls = []

    def read(pairs):
        calls.append(pairs)
        return np.stack([ref[:, i, j] for i, j in pairs])

    decision = select_channels(
        read,
        models,
        0,
        [1, 2],
        c[1:3],
        [3, 4],
        np.stack([c[3:5], c[3:5]]),
        100000,
        0.45,
        tolerance=0.025,
    )
    assert decision.verdict == "resolved" and decision.selected.name == expected
    assert calls[0] == ((0, 0),)
    assert len(decision.acquired) == (1 if not added else 4)
    assert len(set(decision.acquired)) == len(decision.acquired)
    np.testing.assert_allclose(decision.selected.returns[5:], c[5:], atol=1e-7, rtol=0)


def test_uncertainty_can_force_abstention_and_checks_cannot_refit():
    ref, models, c = problem(0.24)

    def call(a, bias):
        return select_channels(
            lambda pairs: np.stack([ref[:, i, j] for i, j in pairs]),
            models,
            0,
            [1, 2],
            c[1:3],
            [3, 4],
            a,
            4096,
            0.45,
            tolerance=0.05,
            bias_bound=bias,
        )

    z = np.stack([c[3:5], c[3:5]])
    good = call(z, 0)
    assert good.selected.name == "two"
    bad = call(z, 0.1)
    assert bad.selected is None and bad.verdict == "abstain"
    z[:, :, 1:] *= -1
    wrong = call(z, 0)
    assert wrong.selected is None
    for old, new in zip(good.fits, wrong.fits, strict=True):
        np.testing.assert_array_equal(old.returns, new.returns)


def test_validation_precedes_acquisition():
    _, models, c = problem(0.0)

    def never(pairs):
        pytest.fail("Invalid inputs triggered acquisition")

    a = np.stack([c[3:5], c[3:5]])
    for checks, z, shots in [
        ([1, 3], a, 20),
        ([3, 4], a, 0),
        ([3, 4], a * 2, 20),
        ([3, 4], np.broadcast_to(a[0], a.shape), 20),
    ]:
        with pytest.raises(ValueError):
            select_channels(
                never, models, 0, [1, 2], c[1:3], checks, z, shots, 0.45, tolerance=0.05
            )
    with pytest.raises(ValueError):
        ChannelModel("bad", (0, 0), np.zeros((1, 3, 2, 2)), [[0.0]])
    with pytest.raises(ValueError):
        channel_returns(np.ones((2, 1, 1)), np.array([[[1j]]]), 0.5)
    with pytest.raises(ValueError):
        channel_returns(np.zeros((2, 1, 1)), np.ones((2, 1, 1)), 0.5)
