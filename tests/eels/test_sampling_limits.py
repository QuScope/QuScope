"""Portable QuScope tests for Fig. 3 of the momentum-resolved EELS manuscript.

Copy to tests/eels/ in QuScope. No research checkout, IBM account, raw
spectra or plotting dependencies are needed to exercise these estimators.
"""

import numpy as np
import pytest
from numpy.polynomial import Chebyshev, Polynomial

from quscope.eels.experimental import momentum_rule


def _matrix(poly, length):
    """Represent poly(cos q) in a unit-norm plane wave of length L."""
    c = poly.convert(kind=Chebyshev).coef
    m = np.eye(length) * c[0]
    for d, a in enumerate(c[1:], 1):
        off = np.diag(np.full(length - d, a * length / (2 * (length - d))), d)
        m += off + off.T
    return m


def _opposite_phase_spectra(length, x):
    """Make two positive two-line spectra with equal returns at the given x."""
    p, q = (Polynomial.fromroots(r) for r in np.split(x, 2))
    m = np.stack([_matrix(p + sign * q, length) for sign in (1, -1)])
    m /= np.max(np.abs(np.linalg.eigvalsh(m)))
    return np.stack([(np.eye(length) + m) / 2, (np.eye(length) - m) / 2], axis=1)


def _returns(residues, x):
    length = residues.shape[-1]
    u = np.exp(1j * np.outer(np.arccos(x), np.arange(length))) / np.sqrt(length)
    w = np.einsum("qi,abij,qj->abq", u.conj(), residues, u)
    np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-12, rtol=0)
    return np.abs(w[:, 0] - w[:, 1]) ** 2


@pytest.mark.parametrize("length", range(2, 9))
def test_one_fewer_fixed_momentum_can_be_ambiguous(length):
    # The two rows are different candidate spectra. The pair has unit weight.
    # Its two transition energies differ by pi*hbar/tau at the chosen lag.
    n = 2 * length - 1
    grid = np.linspace(0, np.pi, 501)
    rule = momentum_rule(length, grid, np.ones((2, n)))
    nodes = np.cos(rule.nodes)
    rng = np.random.default_rng(528 + length)
    designs = [np.delete(nodes, j) for j in range(n)]
    designs.extend(rng.uniform(-1, 1, n - 1) for _ in range(8))
    for x in designs:
        pair = _opposite_phase_spectra(length, x)
        assert np.min(np.linalg.eigvalsh(pair)) >= -1e-12
        observed = _returns(pair, x)
        np.testing.assert_allclose(observed[0], observed[1], atol=1e-12, rtol=0)
        expected = _returns(pair, np.cos(grid))
        assert np.max(np.abs(expected[0] - expected[1])) > 1e-11
        full = rule.interpolate(_returns(pair, nodes)[..., None])
        np.testing.assert_allclose(full[..., 0], expected, atol=1e-11, rtol=0)


def test_ladder_cooling_from_archived_node_counts():
    # q-resolved-eels/data/results/thermal_ladder/scan.json, rows[0].
    # Simulated two-hole ladder, U/t = 4, axes [warm/cold, node, early/late].
    # These inputs replay the estimator only. They do not simulate evolution.
    weights = [
        [
            1.2714552951156737,
            1.2429521081203982,
            1.171956498145589,
            1.0978739012855803,
            1.0662837274051054,
        ],
        [
            1.6464693487990916,
            1.6296091256246081,
            1.6489171859784926,
            1.7530953697749174,
            1.8211052700429746,
        ],
    ]
    hits = [
        [
            [208733, 61610],
            [190231, 15190],
            [174610, 38808],
            [138202, 29057],
            [112019, 45974],
        ],
        [
            [236076, 111286],
            [221351, 78721],
            [193646, 57211],
            [138013, 69750],
            [107791, 144428],
        ],
    ]
    rule = momentum_rule(3, np.linspace(0, np.pi, 101), weights)
    result = rule.estimate(hits, 262144, families=3, alpha=0.01, tolerance=0.005)
    np.testing.assert_allclose(
        result.changes[98],
        [-0.016049403828122366, 0.37397303207487653],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        result.radii[98], 0.0066110939041656444, atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(result.calls[98], [-1, 1])
    np.testing.assert_array_equal(np.flatnonzero(result.crossing), np.arange(84, 101))
