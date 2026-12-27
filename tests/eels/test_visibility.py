"""Tests for conditional spectral decisions with ideal cosine records."""

from itertools import combinations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.special import voigt_profile

from quscope.eels.experimental.visibility import (
    band_bank,
    classify,
    line_bank,
    pair_contrast,
    paired_contrast,
    resolution_decision,
    return_circuit,
    weight_intervals,
)


def test_controlled_phase_and_herald():
    prep = QuantumCircuit(2)
    prep.h(1)
    phase = QuantumCircuit(1, global_phase=np.pi)
    for evolution in (phase, -np.eye(2)):
        qc = return_circuit(prep, evolution, system=[0], herald=1)
        assert qc.num_clbits == 2
        p = Statevector(qc.remove_final_measurements(inplace=False)).probabilities([2, 1])
        np.testing.assert_allclose(p, [0, 0.5, 0, 0.5], atol=1e-13)
    with pytest.raises(ValueError):
        return_circuit(prep, phase, system=[0], herald=0)
    with pytest.raises(ValueError):
        return_circuit(prep, phase)


def test_off_grid_including_support_endpoints():
    x = np.r_[np.random.default_rng(527).uniform(0, 1, 2003), 0, 1, 0.25, 0.45]
    bank = band_bank([0, 1], 90, [0.35, 0.96], 0.10)
    y = bank.coefficients @ np.cos(np.outer(bank.times, x))
    mask = abs(x[None, :] - np.array([[0.35], [0.96]])) <= 0.10
    assert np.all(y[:2] - bank.errors[:2, None] <= mask)
    assert np.all(y[2:] + bank.errors[2:, None] >= mask)
    g = line_bank([0, 1], 110, [0.35], 0.04, 0.08)
    target = voigt_profile(0.35 - x, 0.04 / np.sqrt(8 * np.log(2)), 0.08)
    assert abs(g.coefficients @ np.cos(np.outer(g.times, x)) - target).max() <= g.errors[0]


def test_empty_and_dark_are_different_hypotheses():
    dark = [0, 0.015]
    bright = [0.15, 0.22]
    assert classify(None, [dark], 16)["decision"] == "unresolved"
    assert classify([0, 0.0625], [dark], 16)["decision"] == "unresolved"
    assert classify([0, 0.0624], [dark], 16)["decision"] == "absent in sector"
    assert classify([0, 0.0624], [bright], 16)["decision"] == "inconsistent"
    assert classify([0.11, 0.13], [dark, bright], 16) == dict(
        levels=[2, 2], decision="momentum hidden"
    )
    assert classify([0.11, 0.13], [dark, dark], 16)["decision"] == "occupied, probes dark"
    assert classify([0.11, 0.13], [bright, dark], 16)["decision"] == "visible"
    assert classify([0.11, 0.12], [dark], 16)["decision"] == "inconsistent"
    assert classify([0.11, 0.13], [[0, 0.03], bright], 16)["decision"] == "unresolved"


def test_unnormalized_mass_and_negative_unsigned_return():
    bank = band_bank([0, 1], 96, [1], 0.085)
    c = np.zeros((97, 3), dtype=np.uint32)
    c[::2, 0] = c[1::2, 1] = 250000
    c[:, 2] = 750000
    lo, hi = weight_intervals(bank, c)[0]
    assert 0.23 < lo <= 0.25 <= hi < 0.27
    for invalid in (c[:5], c.astype(float), -c.astype(int), np.zeros_like(c)):
        with pytest.raises(ValueError):
            bank.estimate(invalid)
    with pytest.raises(ValueError):
        weight_intervals(line_bank([0, 1], 96, [0.5, 0.75], 0.02, 0.05), c)


@pytest.mark.parametrize("spacing", [2, 3, 5])
def test_two_peaks_against_all_five_positions(spacing):
    rng = np.random.default_rng(32)
    for _ in range(15):
        y = rng.random(11)
        best = max(
            0,
            max(
                min(y[b] - y[a], y[b] - y[c], y[d] - y[c], y[d] - y[e])
                for a, b, c, d, e in combinations(range(len(y)), 5)
                if d - b >= spacing
            ),
        )
        point, lo, hi = pair_contrast(y, spacing, error=0.02)
        assert point == pytest.approx(best / y.max())
        assert lo <= pair_contrast(y + rng.uniform(-0.02, 0.02, len(y)), spacing)[0] <= hi


def test_shared_record_doublet_and_disjointness():
    e = np.linspace(0.1, 0.9, 41)
    fine = line_bank([0, 1], 100, e, 0.045, 0.075)
    coarse = line_bank([0, 1], 100, e, 0.40, 0.075)
    mu = np.cos(np.outer(fine.times, [0.37, 0.63])).mean(axis=1)
    n = 1_000_000
    p = np.rint(n * (1 + mu) / 2).astype(int)
    counts = np.c_[p, n - p, np.zeros_like(p)]
    contrasts = []
    for width, bank in zip([0.045, 0.4], [fine, coarse], strict=True):
        y = voigt_profile(e[:, None] - [0.37, 0.63], width / np.sqrt(8 * np.log(2)), 0.075).mean(
            axis=1
        )
        r = paired_contrast(bank, counts, 4, family=3)
        assert r[1] <= pair_contrast(y, 4)[0] <= r[2]
        assert r[0] == pytest.approx(pair_contrast(bank.estimate(counts)[0], 4)[0])
        contrasts.append(r)
    mass = weight_intervals(band_bank([0, 1], 100, [0.37, 0.63], 0.08), counts, family=3)
    assert resolution_decision(*contrasts, mass, [0.37, 0.63], 0.08) == "resolution hidden"
    assert resolution_decision(*contrasts, mass, [0.37, 0.63], 0.13) == "unresolved"
    with pytest.raises(ValueError):
        resolution_decision(*contrasts, mass + 1, [0.37, 0.63], 0.08)
    with pytest.raises(ValueError):
        resolution_decision((0.2, 0.25, 0.4), contrasts[1], mass, [0.37, 0.63], 0.08)
