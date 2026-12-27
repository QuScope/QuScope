import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from quscope.eels.experimental.dispersion import BrightState, shifted_returns
from quscope.eels.experimental.phonon import (
    projected_circuit,
    projected_from_counts,
    projected_statevector,
    shifted_blocks,
    valley_phonons,
)


def test_phonon_momentum_and_normalization():
    h, ids, occ = valley_phonons(6.6, 6.75, 0.104, 0.1, 2)
    assert h.shape == (6, 6) and ids == (0, 4)
    assert [occ[j] for j in ids] == [(0, 0), (1, 1)]
    assert h[1, 1] == pytest.approx(6.854)
    assert h[4, 4] == pytest.approx(6.808)
    np.testing.assert_allclose(np.linalg.norm(h[0, 1:]), 0.1)
    assert h[1, 3] == pytest.approx(0.1)
    _, ids3, occ3 = valley_phonons(6.6, 6.75, 0.104, 0.1, 3)
    assert {occ3[i] for i in ids3} == {(0, 0), (1, 1), (3, 0), (0, 3)}
    with pytest.raises(ValueError):
        valley_phonons(6.6, 6.75, 0, 0.1, 1)


def test_subspace_shift_joint_readout_and_collapse():
    model = BrightState(
        [[1.0, 0.35, 0.21], [0.35, 0.82, 0.1], [0.21, 0.1, 1.1]], 0.45, 1.0
    )
    modes = [2, 0]
    c = projected_statevector(model, modes, 18, shift_ev=0.2)
    for j, source in enumerate(modes):
        for part, expected in [("real", c.real), ("imag", c.imag)]:
            qc = projected_circuit(
                model, modes, source, 4, part, shift_ev=0.2, measure=False
            )
            state = Statevector.from_instruction(qc)
            actual = [1 - 2 * state.probabilities([i])[1] for i in modes]
            np.testing.assert_allclose(actual, expected[4, :, j], atol=1e-12)
    scan = shifted_blocks(c, [-0.31, 0, 0.17], 0.45)
    for x, d in zip(scan, [-0.31, 0, 0.17], strict=True):
        np.testing.assert_allclose(
            x, projected_statevector(model, modes, 18, shift_ev=0.2 + d), atol=1e-12
        )
    one = shifted_blocks(c[:, :1, :1], [0.17], 0.45)[0, :, 0, 0]
    np.testing.assert_allclose(
        one, shifted_returns(c[:, 0, 0], [0.17], 0.45)[0], atol=1e-12
    )
    assert np.max(abs(scan[2, :, 0, 0] - one)) > 0.01
    with pytest.raises(ValueError):
        projected_statevector(model, [0, 0], 2)


def test_joint_covariance_bit_order():
    c, cov = projected_from_counts(
        [[[{"01": 3, "10": 1}, {"00": 4}], [{"11": 2}, {"01": 2}]]]
    )
    np.testing.assert_allclose(c[1, :, 0], [-0.5 + 1j, 0.5 + 1j])
    np.testing.assert_allclose(c[1, :, 1], [-1 - 1j, -1 + 1j])
    np.testing.assert_allclose(cov[0, 0, 0], [[0.25, -0.25], [-0.25, 0.25]])
    with pytest.raises(ValueError):
        projected_from_counts([[[{"01": 2}, {"10": 2}]]])
