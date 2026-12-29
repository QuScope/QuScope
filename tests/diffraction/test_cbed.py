"""CBED patterns against exact limits and abTEM."""

import numpy as np
import pytest
from ase import Atoms

from quscope import get_backend
from quscope.diffraction import (
    DiffractionPattern,
    Grid,
    abtem_pattern,
    measure,
    residual,
    simulate_cbed,
)
from quscope.frozen_phonon import DetectorSignal

A = 3.905
VOLTAGE = 200e3
SETTINGS = {
    "extent": (2 * A, 2 * A),
    "voltage": VOLTAGE,
    "slice_thickness": A / 2,
    "semiangle_mrad": 10.0,
}


def srtio3(cells):
    basis = [(0, 0, 0.25), (0.5, 0.5, 0.75), (0.5, 0.5, 0.25), (0.5, 0, 0.75)]
    basis.append((0, 0.5, 0.75))
    unit = Atoms("SrTiO3", scaled_positions=basis, cell=[A] * 3, pbc=True)
    return unit * (2, 2, cells)


def potentials(cells=2, grid=64):
    return DetectorSignal(srtio3(cells), grid, VOLTAGE, A / 2, 0, 60).potentials()


def test_empty_specimen_leaves_a_uniform_disc():
    pattern = simulate_cbed(np.zeros((3, 32, 32)), **SETTINGS)
    inside = pattern.radius_mrad <= 10.0
    assert inside.sum() > 4
    np.testing.assert_allclose(pattern.intensity[inside], 1 / inside.sum(), atol=1e-12)
    np.testing.assert_allclose(pattern.intensity[~inside], 0, atol=1e-12)
    assert pattern.fraction(0, 10.0) == pytest.approx(1)


@pytest.mark.parametrize(
    "optics",
    [
        {},
        {"position": (A / 2, 0.8)},
        {"defocus": -150.0, "cs_mm": 0.5, "position": (0.7, 0.3)},
    ],
)
def test_agrees_with_abtem(optics):
    grid = 128
    pattern = simulate_cbed(potentials(4, grid), **SETTINGS, **optics)
    reference = abtem_pattern(
        srtio3(4), (grid, grid), VOLTAGE, A / 2, semiangle_mrad=10.0, **optics
    )
    assert residual(pattern, reference, 60) < 0.01  # inside abTEM's band limit


def test_lattice_translation_does_not_change_the_pattern():
    slices = potentials()
    first = simulate_cbed(slices, **SETTINGS, position=(0.4, 1.1))
    second = simulate_cbed(slices, **SETTINGS, position=(0.4 + A, 1.1))
    np.testing.assert_allclose(first.intensity, second.intensity, atol=1e-10)


def test_measured_electrons_follow_the_exact_pattern():
    slices, shots = potentials(grid=32), 50_000
    exact = simulate_cbed(slices, **SETTINGS)
    sampled = simulate_cbed(slices, **SETTINGS, shots=shots, seed=3)
    again = simulate_cbed(slices, **SETTINGS, shots=shots, seed=3)
    np.testing.assert_array_equal(sampled.intensity, again.intensity)
    assert sampled.shots == shots and exact.standard_errors is None
    expected = exact.intensity * shots
    counted = expected > 10
    chi2 = np.sum(
        (sampled.intensity * shots - expected)[counted] ** 2 / expected[counted]
    )
    assert abs(chi2 - counted.sum()) < 5 * np.sqrt(2 * counted.sum())


def test_runs_on_a_quscope_backend():
    slices = potentials(1, 16)
    exact = simulate_cbed(slices, **SETTINGS)
    backend = get_backend("simulator")
    sampled = simulate_cbed(slices, **SETTINGS, shots=20_000, seed=1, backend=backend)
    p = exact.fraction(0, 10)
    error = np.sqrt(p * (1 - p) / 20_000)
    assert abs(sampled.fraction(0, 10) - p) < 5 * error


def test_pattern_helpers():
    grid = Grid((8, 4), (4.0, 4.0), VOLTAGE)
    intensity = np.zeros(grid.shape)
    intensity[4, 2], intensity[5, 2] = 0.75, 0.25
    pattern = DiffractionPattern(intensity, grid, shots=100)
    step = 1e3 * grid.wavelength / 4.0
    x, y = pattern.angles_mrad
    assert (len(x), len(y)) == grid.shape and x[4] == y[2] == 0
    assert pattern.fraction(0, 0.5 * step) == 0.75
    assert pattern.fraction(0.5 * step, 1.1 * step) == 0.25
    profile = pattern.radial_profile([0, 0.5 * step, 0.9 * step, 1.1 * step])
    assert profile[0] == 0.75 and np.isnan(profile[1])
    assert profile[2] == pytest.approx(0.25 / 4)
    assert pattern.standard_errors[4, 2] == pytest.approx(np.sqrt(0.75 * 0.25 / 100))
    with pytest.raises(ValueError):
        pattern.fraction(5, 2)


def test_rejects_bad_measurements():
    slices = np.zeros((8, 8))
    with pytest.raises(ValueError, match="set shots"):
        simulate_cbed(slices, **SETTINGS, seed=1)
    pattern = simulate_cbed(slices, **SETTINGS)
    with pytest.raises(ValueError, match="positive"):
        measure(pattern.circuit, pattern.grid, 0)


def test_old_function_warns():
    from quscope.quantum_ctem.quantum_diffraction import simulate_cbed as old

    with pytest.warns(DeprecationWarning, match="quscope.diffraction"):
        old(np.zeros((8, 8)), 0.5, VOLTAGE, use_bloch_wave=False)


