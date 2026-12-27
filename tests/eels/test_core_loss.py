"""Hydrogenic K and L edges against analytic limits and independent values."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from quscope.eels.experimental import (
    core_loss_edge,
    hydrogenic_gos,
    partial_cross_section,
)
from quscope.eels.experimental.core_loss import L1_EDGE_EV, L3_EDGE_EV, RYDBERG_EV


def test_hydrogen_limits():
    # Photoionization of H 1s: 128/(3 e^4) per Rydberg at threshold, and a
    # continuum oscillator strength of 0.435 (the bound states hold 0.565).
    threshold = hydrogenic_gos(1, "K", RYDBERG_EV, [0.0])[0, 0]
    assert threshold * RYDBERG_EV == pytest.approx(128 / (3 * np.e**4), rel=1e-6)
    energy = np.geomspace(RYDBERG_EV, 1e6, 20001)
    strength = trapezoid(hydrogenic_gos(1, "K", energy, [0.0])[:, 0], energy)
    assert strength == pytest.approx(0.435, abs=5e-4)
    # The continuation below the hydrogenic threshold joins it without a step.
    around = hydrogenic_gos(1, "K", RYDBERG_EV * np.array([0.9999, 1.0001]), [0.3])
    assert around[0, 0] == pytest.approx(around[1, 0], rel=1e-3)


@pytest.mark.parametrize(
    "z, shell, energy, qa02, expected",
    [
        # pyEELSMODEL 0.1 hydrogen_gdos (R = 13.606 eV), an independent code.
        (6, "K", 300.0, 0.01, 0.008702116824845656),
        (8, "K", 600.0, 0.5, 0.0038246099854665565),
        (14, "L", 120.0, 0.01, 0.04301043549100737),
        (14, "L", 200.0, 0.3, 0.024293633061079234),
        (29, "L", 1000.0, 0.05, 0.006855864864887795),
    ],
)
def test_gos_matches_independent_values(z, shell, energy, qa02, expected):
    assert hydrogenic_gos(z, shell, energy, [qa02])[0, 0] == pytest.approx(
        expected, rel=3e-4
    )


def test_l_shell_thresholds_and_white_line_rule():
    assert len(L3_EDGE_EV) == len(L1_EDGE_EV) == 24
    assert L3_EDGE_EV[14 - 13] == 99 and L3_EDGE_EV[26 - 13] == 710
    q = [0.01]
    # SIGMAL3 drops the empirical reduction within 20 eV of L3 for Z = 18-28.
    iron = hydrogenic_gos(26, "L", 710 + np.array([19.9, 20.1]), q)[:, 0]
    silicon = hydrogenic_gos(14, "L", 99 + np.array([19.9, 20.1]), q)[:, 0]
    assert iron[0] > 1.5 * iron[1]
    assert silicon[0] == pytest.approx(silicon[1], rel=0.02)
    assert hydrogenic_gos(14, "L", 90.0, q)[0, 0] == 0
    # The 2s channel opens at L1.
    step = hydrogenic_gos(14, "L", L1_EDGE_EV[1] + np.array([-0.01, 0.01]), q)[:, 0]
    assert step[1] != pytest.approx(step[0], rel=1e-3)


def test_edge_and_partial_cross_section():
    energy = np.linspace(250, 600, 141)
    edge = core_loss_edge(6, "K", energy, edge_ev=284)
    assert np.all(edge[energy < 284] == 0) and np.all(edge[energy >= 284] > 0)
    assert np.all(np.diff(edge[energy >= 284]) < 0)
    wide = core_loss_edge(6, "K", energy, edge_ev=284, collection_mrad=30)
    narrow = core_loss_edge(6, "K", energy, edge_ev=284, collection_mrad=3)
    assert np.all(wide >= edge) and np.all(edge >= narrow)
    slow = core_loss_edge(6, "K", energy, edge_ev=284, voltage=80e3)
    assert slow[energy >= 284][0] > edge[energy >= 284][0]

    window = np.geomspace(284, 384, 2001)
    direct = trapezoid(core_loss_edge(6, "K", window, edge_ev=284), window)
    sigma = partial_cross_section(6, "K", 100, edge_ev=284)
    assert sigma == pytest.approx(direct, rel=1e-4)
    # Carbon K at 200 kV, 10 mrad, 100 eV: a few kilobarn per atom.
    assert 3e3 < sigma < 8e3
    assert partial_cross_section(14, "L", 100) == pytest.approx(
        partial_cross_section(14, "L", 100, edge_ev=99)
    )
    assert partial_cross_section(6, "K", 100, edge_ev=284, q_points=65) == (
        pytest.approx(sigma, rel=1e-3)
    )


def test_core_loss_validation():
    with pytest.raises(ValueError, match="shell"):
        hydrogenic_gos(6, "M", 300.0, [0.1])
    with pytest.raises(ValueError, match="integer Z from 13 to 36"):
        hydrogenic_gos(6, "L", 300.0, [0.1])
    with pytest.raises(ValueError, match="positive energies"):
        hydrogenic_gos(6, "K", -1.0, [0.1])
    with pytest.raises(ValueError, match="K threshold"):
        core_loss_edge(6, "K", [300.0])
    with pytest.raises(ValueError, match="below the beam energy"):
        core_loss_edge(6, "K", [300.0], edge_ev=284, voltage=200.0)
    with pytest.raises(ValueError, match="collection angle"):
        core_loss_edge(6, "K", [300.0], edge_ev=284, collection_mrad=0)
    with pytest.raises(ValueError, match="threshold"):
        partial_cross_section(6, "K", 100)
