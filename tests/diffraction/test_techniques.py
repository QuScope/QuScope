"""SAED, precession, thermal and 4D-STEM patterns."""

import numpy as np
import pytest
from ase import Atoms

from quscope.diffraction import (
    Grid,
    abtem_pattern,
    area_aperture,
    precession_tilts,
    residual,
    scan_positions,
    simulate_4dstem,
    simulate_cbed,
    simulate_precession,
    simulate_saed,
    simulate_thermal,
)
from quscope.frozen_phonon import DetectorSignal, Displacements

A = 3.905
VOLTAGE = 200e3
SETTINGS = {"extent": (2 * A, 2 * A), "voltage": VOLTAGE, "slice_thickness": A / 2}


def srtio3(cells):
    basis = [(0, 0, 0.25), (0.5, 0.5, 0.75), (0.5, 0.5, 0.25), (0.5, 0, 0.75)]
    basis.append((0, 0.5, 0.75))
    unit = Atoms("SrTiO3", scaled_positions=basis, cell=[A] * 3, pbc=True)
    return unit * (2, 2, cells)


def specimen(cells, grid):
    return DetectorSignal(srtio3(cells), grid, VOLTAGE, A / 2, 0, 60)


@pytest.mark.parametrize("tilt", [(0, 0), (10, 0), (8, -15)])
def test_saed_agrees_with_abtem(tilt):
    pattern = simulate_saed(specimen(8, 128).potentials(), **SETTINGS, tilt_mrad=tilt)
    reference = abtem_pattern(srtio3(8), (128, 128), VOLTAGE, A / 2, tilt_mrad=tilt)
    assert residual(pattern, reference, 60) < 0.01
    assert pattern.intensity.sum() == pytest.approx(1)
    if tilt == (10, 0):  # tilting towards +x breaks the symmetry between +x and -x
        plus, minus = (pattern.spot(h, 0, (2, 2)) for h in (2, -2))
        assert abs(plus / minus - 1) > 0.1


def test_aperture_is_the_stopped_wave():
    grid = Grid((32, 32), SETTINGS["extent"], VOLTAGE)
    slices = specimen(2, 32).potentials()
    aperture = area_aperture(grid, 2.5, 1.5)
    pattern = simulate_saed(slices, **SETTINGS, aperture_radius=2.5, aperture_edge=1.5)
    # The same wave without an aperture, from its own circuit.
    from qiskit.quantum_info import Statevector

    from quscope.diffraction import multislice, plane_wave

    circuit = plane_wave(grid).compose(multislice(grid, slices, A / 2))
    wave = np.asarray(Statevector(circuit)).reshape(grid.shape)
    expected = np.abs(np.fft.fft2(wave * aperture, norm="ortho")) ** 2
    np.testing.assert_allclose(pattern.intensity, np.fft.fftshift(expected), atol=1e-12)
    assert 0 < pattern.intensity.sum() < 1


def test_aperture_shape():
    grid = Grid((64, 64), (10.0, 10.0), VOLTAGE)
    soft = area_aperture(grid, 2.5, 1.0)
    assert soft[32, 32] == 1 and soft[0, 0] == 0
    assert soft[32 + 16, 32] == pytest.approx(0.5)  # 2.5 Angstrom from the centre
    assert set(np.unique(area_aperture(grid, 2.5))) == {0.0, 1.0}
    for radius, edge in ((0, 0), (2, 5), (5, 1)):
        with pytest.raises(ValueError):
            area_aperture(grid, radius, edge)


def test_shots_count_stopped_electrons():
    slices = specimen(2, 16).potentials()
    options = {"aperture_radius": 2.5, "aperture_edge": 1.0}
    exact = simulate_saed(slices, **SETTINGS, **options)
    sampled = simulate_saed(slices, **SETTINGS, **options, shots=20_000, seed=4)
    p = exact.intensity.sum()
    assert sampled.shots == 20_000
    error = np.sqrt(p * (1 - p) / 20_000)
    assert abs(sampled.intensity.sum() - p) < 5 * error


def test_precession_circuit_is_the_average_over_directions():
    slices = specimen(4, 32).potentials()
    pattern = simulate_precession(slices, **SETTINGS, angle_mrad=20, directions=8)
    separate = [
        simulate_saed(slices, **SETTINGS, tilt_mrad=tilt).intensity
        for tilt in precession_tilts(20, 8)
    ]
    np.testing.assert_allclose(pattern.intensity, np.mean(separate, axis=0), atol=1e-12)
    assert pattern.circuit.num_qubits == 13
    still = simulate_precession(slices, **SETTINGS, angle_mrad=0, directions=2)
    np.testing.assert_allclose(
        still.intensity, simulate_saed(slices, **SETTINGS).intensity, atol=1e-12
    )


@pytest.mark.parametrize("semiangle", [None, 10.0])
def test_thermal_circuit_splits_elastic_and_diffuse(semiangle):
    problem = specimen(2, 32)
    move = Displacements(problem.atoms, 0.09)
    stack = np.array([problem.potentials(move.draw(0, k)) for k in range(4)])
    result = simulate_thermal(stack, **SETTINGS, semiangle_mrad=semiangle)
    if semiangle is None:
        runs = [simulate_saed(slices, **SETTINGS).intensity for slices in stack]
    else:
        runs = [
            simulate_cbed(slices, **SETTINGS, semiangle_mrad=semiangle).intensity
            for slices in stack
        ]
    np.testing.assert_allclose(result.total.intensity, np.mean(runs, 0), atol=1e-12)
    parts = result.elastic.intensity + result.diffuse.intensity
    np.testing.assert_allclose(parts, result.total.intensity, atol=1e-12)
    assert result.configurations == 4 and result.diffuse.intensity.sum() > 0


def test_diffuse_part_is_the_variance_of_the_wave():
    # One slice and a parallel beam: exit waves are the gratings themselves.
    grid = Grid((16, 16), SETTINGS["extent"], VOLTAGE)
    stack = np.random.default_rng(1).normal(0, 300, (8, 1, 16, 16))
    result = simulate_thermal(stack, **SETTINGS)
    waves = np.fft.fft2(np.exp(1j * grid.sigma * stack[:, 0]), norm="ortho") / 16
    variance = np.fft.fftshift(waves.var(axis=0, ddof=1))
    np.testing.assert_allclose(result.diffuse.intensity, variance, atol=1e-12)


def test_equal_configurations_have_no_diffuse_part():
    slices = specimen(2, 16).potentials()
    result = simulate_thermal(np.array([slices, slices]), **SETTINGS)
    np.testing.assert_allclose(result.diffuse.intensity, 0, atol=1e-12)


def test_4dstem_patterns_and_images():
    slices = specimen(2, 64).potentials()
    positions = scan_positions((A, A), (4, 4))
    scan = simulate_4dstem(slices, **SETTINGS, semiangle_mrad=20, positions=positions)
    single = simulate_cbed(
        slices, **SETTINGS, semiangle_mrad=20, position=positions[1, 2]
    )
    np.testing.assert_allclose(scan[1, 2].intensity, single.intensity, atol=1e-12)
    image = scan.detector_image(30, 60)
    assert image.shape == (4, 4)
    # Sr at the corner, Ti+O at the centre, O columns between them
    assert image[0, 0] > image[2, 2] > image[2, 0]
    assert image[2, 0] == pytest.approx(image[0, 2], rel=1e-6)
    deflection = scan.center_of_mass()
    np.testing.assert_allclose(deflection[0, 0], 0, atol=1e-6)  # symmetric position
    # one step away from Sr along x, the beam is pulled back towards it
    assert deflection[1, 0, 0] < -0.1 and abs(deflection[1, 0, 1]) < 0.01
    assert deflection[3, 0, 0] == pytest.approx(-deflection[1, 0, 0], rel=1e-6)


def test_rejects_bad_input():
    slices = specimen(2, 16).potentials()
    with pytest.raises(ValueError, match="power of two"):
        simulate_precession(slices, **SETTINGS, angle_mrad=10, directions=6)
    with pytest.raises(ValueError, match="single slice"):
        simulate_precession(slices[0], **SETTINGS, angle_mrad=10)
    with pytest.raises(ValueError, match="power of two"):
        simulate_thermal(np.array([slices] * 3), **SETTINGS)
    with pytest.raises(ValueError, match="positions"):
        simulate_4dstem(slices, **SETTINGS, semiangle_mrad=10, positions=[1, 2, 3])



