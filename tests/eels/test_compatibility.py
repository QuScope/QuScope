"""Independent circuit, shot accounting and phase coverage tests."""

import numpy as np
import pytest

from quscope.eels.experimental import audit_reuse, guarded_scan
from quscope.eels.experimental.compatibility import (
    _projection,
    _ratios,
    _terms,
)
from quscope.eels.experimental.dispersion import (
    HBAR_EV_FS,
    BrightState,
    shifted_returns,
)


def through_circuit():
    model = BrightState([[0.21, 0.42], [0.42, -0.19]], 0.4)
    altered = BrightState([[0.21, 0.42], [0.42, 0.31]], 0.4)
    return np.stack(
        [
            model.statevector_returns(27, shift_ev=0.0),
            model.statevector_returns(27, shift_ev=-0.3),
            model.statevector_returns(27, shift_ev=0.27),
            altered.statevector_returns(27, shift_ev=0.27),
        ]
    )


def sample(record, n, rng):
    x = np.stack([record[:, 1:].real, record[:, 1:].imag], axis=-1)
    z = 2 * rng.binomial(n, (1 + x) / 2) / n - 1
    return np.column_stack((np.ones(len(x)), z[..., 0] + 1j * z[..., 1]))


def test_shift_only_and_changed_partner_on_independent_circuits():
    c = through_circuit()
    rng = np.random.default_rng(945)
    a = sample(c, 1024, rng)
    b = sample(c, 3072, rng)
    audit = audit_reuse(a, b, [-0.3, 0.1, 0.27], 0.4, 3072)
    assert audit.verdicts.tolist() == ["unresolved", "check_shift", "beyond_shift"]
    assert audit.use_direct
    assert np.all(audit.all_shifts_ratio <= audit.specified_ratio)
    d, e = _terms(c[0, 1:], c[2, 1:])
    np.testing.assert_allclose(
        d, np.exp(-0.27j * 0.4 / HBAR_EV_FS) * e, atol=2e-13, rtol=0
    )


def test_coarse_circle_does_not_reject_an_exact_off_grid_phase():
    c = through_circuit()[:2]
    for rate in (1.0, 0.97):
        raw = c * rate ** np.arange(c.shape[1])
        for bins in (4, 15, 512):
            result = audit_reuse(raw, raw.copy(), [0.0], 0.4, 10**10, phase_bins=bins)
            assert result.verdicts.tolist() == ["check_shift"]


def test_discrepancy_within_declared_bias_and_unequal_shots():
    c = through_circuit()[:2]
    raw = c.copy()
    raw[1] *= 0.93 ** np.arange(c.shape[1])
    shots = np.full((2, c.shape[1] - 1, 2), 100000)
    shots[0, :, 1] *= 2
    result = audit_reuse(raw, raw.copy(), [-0.3], 0.4, shots)
    assert result.verdicts.tolist() == ["beyond_shift"]
    allowed = abs(c[:, 1:] - raw[:, 1:])
    bounded = audit_reuse(raw, raw.copy(), [-0.3], 0.4, shots, bias_bound=allowed)
    assert not bounded.use_direct


def test_projected_noise_and_continuous_phase_lower_bound():
    rng = np.random.default_rng(562)
    a, b, w = rng.normal(size=(2, 3, 13))[0] + 1j * rng.normal(size=(3, 13))
    ra, rb = rng.uniform(0.0001, 0.002, size=(2, 13))
    np.testing.assert_allclose(_projection(w, a) @ b, w @ (_terms(a, b)[0] - b))
    cells = np.exp(2j * np.pi * np.arange(24) / 24)
    gap = 2 * np.sin(np.pi / 48)
    scores = _ratios(a, b, ra, rb, w, cells, gap, 0.001, None)
    for angle in np.linspace(-np.pi / 24, np.pi / 24, 17):
        p = cells * np.exp(1j * angle)
        exact = _ratios(a, b, ra, rb, w, p, 0, 0.001, None)
        assert np.all(scores <= exact + 1e-12)


@pytest.mark.parametrize("changed", [False, True])
def test_guarded_scan_spends_every_shot_once(changed):
    shifts = np.linspace(-0.3, 0.3, 7)
    c = shifted_returns(through_circuit()[0], shifts, 0.4)
    if changed:
        c[0] = through_circuit()[-1]
    rng = np.random.default_rng(50)
    calls = []

    def buy(ids, n):
        z = sample(c[ids], n, rng)
        calls.append((ids.copy(), n, z))
        return z

    result = guarded_scan(buy, shifts, 3, [0, 6], 0.4, 4096, 1024)
    assert result.audit.use_direct == changed
    assert [n for _, n, _ in calls[:2]] == [1024, 3072]
    assert sum(n * len(ids) for ids, n, _ in calls) == len(shifts) * 4096
    assert result.shots_per_axis.sum() == len(shifts) * 4096
    assert calls[-1][0].tolist() == ([1, 2, 4, 5] if changed else [3])
    if changed:
        assert (result.shots_per_axis == 4096).all()
        np.testing.assert_array_equal(result.returns[calls[-1][0]], calls[-1][2])
    else:
        assert result.shots_per_axis.tolist() == [4096, 0, 0, 20480, 0, 0, 4096]
        np.testing.assert_allclose(
            result.returns[1], shifted_returns(result.returns[3], shifts[1:2], 0.4)[0]
        )


def test_reject_invalid_inputs_before_acquisition():
    def never(*args):
        pytest.fail("Invalid plan spent shots")

    for checks in ([], [0], [1, 1], [2]):
        with pytest.raises(ValueError):
            guarded_scan(never, [0, 1], 0, checks, 0.1, 2048, 512)
    for kw in ({"alpha": 0}, {"alpha": 1}, {"discovery_shots": 2048}):
        with pytest.raises(ValueError):
            guarded_scan(
                never, [0, 1], 0, [1], 0.1, 2048, **({"discovery_shots": 512} | kw)
            )
    a = np.ones((2, 4), complex)
    with pytest.raises(ValueError):
        audit_reuse(a, a, [0], 0.3, 32)
    rows = a.tolist()
    with pytest.raises(ValueError):
        audit_reuse(rows, rows, [0], 0.3, 32)
    for bad in (0, 20.5, np.array([-1, 20])):
        with pytest.raises(ValueError):
            audit_reuse(a, a.copy(), [0], 0.3, bad)
    for bad in (-0.1, np.inf, 1j, [], np.zeros((3, 5))):
        with pytest.raises(ValueError):
            guarded_scan(never, [0, 1], 0, [1], 0.1, 2048, 512, bias_bound=bad)
        with pytest.raises(ValueError):
            audit_reuse(a, a.copy(), [0], 0.3, 32, bias_bound=bad)
    for bad in (a * 0, a * 1.1, a[:, :2], a[:1], a * np.nan):
        with pytest.raises(ValueError):
            audit_reuse(a, bad, [0], 0.3, 32)


def test_null_with_no_return_signal_is_inconclusive():
    a = np.zeros((2, 4))
    a[:, 0] = 1
    result = audit_reuse(a, a.copy(), [0.2], 0.4, 32)
    assert not result.use_direct
    assert result.all_shifts_ratio[0] == 0
