"""Bloch waves against a two-beam closed form, multislice and exact eigenvalues."""

import numpy as np
import pytest
from ase import Atoms

from quscope.diffraction import (
    StructureMatrix,
    bloch_spectrum,
    simulate_beams,
    simulate_saed,
    structure_matrix,
)
from quscope.frozen_phonon import DetectorSignal

A = 3.905
VOLTAGE = 200e3
CELL = Atoms(
    "SrTiO3",
    scaled_positions=[
        (0, 0, 0.5),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.4),
        (0.5, 0, 0.5),
        (0, 0.5, 0.5),
    ],
    cell=[A] * 3,
    pbc=True,
)


def test_two_beams_follow_the_closed_form():
    s, u = 2e-3, 1.5e-3  # excitation error and coupling [1/Angstrom]
    structure = StructureMatrix(np.array([(0, 0), (1, 0)]), np.array([[0, u], [u, s]]))
    w = np.hypot(s, 2 * u)
    for thickness in (0, 70.0, 300.0):
        expected = (2 * u / w) ** 2 * np.sin(np.pi * w * thickness) ** 2
        beams = simulate_beams(structure, thickness)
        np.testing.assert_allclose(beams, [1 - expected, expected], atol=1e-12)


@pytest.mark.parametrize("tilt", [(0, 0), (6, -4)])
def test_agrees_with_multislice_of_the_averaged_potential(tilt):
    grid, steps, thickness, rms = 32, 200, 100.0, 0.1
    projected = DetectorSignal(CELL, grid, VOLTAGE, A, 0, 60).potentials()[0]
    k = np.fft.fftfreq(grid, A / grid)
    damping = np.exp(-2 * np.pi**2 * rms**2 * (k[:, None] ** 2 + k[None] ** 2))
    projected = np.fft.ifft2(np.fft.fft2(projected) * damping).real
    thin = np.repeat(projected[None] * thickness / steps / A, steps, axis=0)
    pattern = simulate_saed(thin, (A, A), VOLTAGE, thickness / steps, tilt_mrad=tilt)
    structure = structure_matrix(CELL, VOLTAGE, 2.5, tilt_mrad=tilt, rms=rms)
    beams = simulate_beams(structure, thickness)
    reference = np.array([pattern.spot(h, k) for h, k in structure.beams])
    assert beams.sum() == pytest.approx(1)
    assert np.abs(beams - reference).max() < 0.005
    assert 0.1 < beams[0] < 0.9  # strongly dynamical, so the potential scale matters


def test_displacements_by_element():
    same = structure_matrix(CELL, VOLTAGE, 1.0, rms={"Sr": 0.1, "Ti": 0.1, "O": 0.1})
    np.testing.assert_allclose(
        same.matrix, structure_matrix(CELL, VOLTAGE, 1.0, rms=0.1).matrix
    )


def test_matrix_properties():
    structure = structure_matrix(CELL, VOLTAGE, g_max=1.0)
    np.testing.assert_array_equal(structure.beams[0], (0, 0))
    np.testing.assert_allclose(structure.matrix, structure.matrix.conj().T)
    assert structure.beams[structure.index(1, -1)].tolist() == [1, -1]
    # shifting the crystal changes phases but no intensity
    moved = CELL.copy()
    moved.positions += (0.7, 1.1, 0)
    shifted = structure_matrix(moved, VOLTAGE, g_max=1.0)
    np.testing.assert_allclose(
        simulate_beams(structure, 80.0), simulate_beams(shifted, 80.0), atol=1e-12
    )
    with pytest.raises(ValueError, match="not in"):
        structure.index(9, 9)
    with pytest.raises(ValueError, match="orthogonal"):
        structure_matrix(
            Atoms("C", cell=[[2, 0, 0], [1, 2, 0], [0, 0, 3]]), VOLTAGE, 1.0
        )


def test_phase_estimation_finds_known_eigenvalues():
    rng = np.random.default_rng(2)
    basis = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    length, points = 10.0, 64
    bins = np.array([-20, 3, 17])  # exactly on the grid
    matrix = basis @ np.diag(bins / points / length) @ basis.conj().T
    structure = StructureMatrix(np.array([(0, 0), (1, 0), (0, 1)]), matrix)
    spectrum = bloch_spectrum(structure, precision_qubits=6, length=length)
    expected = np.zeros(points)
    expected[bins + points // 2] = np.abs(basis[0]) ** 2
    np.testing.assert_allclose(spectrum.probabilities, expected, atol=1e-10)
    np.testing.assert_allclose(
        spectrum.eigenvalues[bins + points // 2], bins / points / length
    )


def test_spectrum_of_a_crystal_and_sampling():
    structure = structure_matrix(CELL, VOLTAGE, g_max=0.8)
    values, vectors = np.linalg.eigh(structure.matrix)
    weights = np.abs(vectors[0]) ** 2
    spectrum = bloch_spectrum(structure, precision_qubits=8)
    assert spectrum.eigenvalues[0] < values.min() < values.max()
    assert values.max() < spectrum.eigenvalues[-1]
    step = spectrum.eigenvalues[1] - spectrum.eigenvalues[0]
    strongest = values[weights.argmax()]
    peak = spectrum.eigenvalues[spectrum.probabilities.argmax()]
    assert abs(peak - strongest) <= step
    exact = simulate_beams(structure, 60.0)
    sampled = simulate_beams(structure, 60.0, shots=40_000, seed=1)
    error = np.sqrt(exact * (1 - exact) / 40_000)
    assert np.all(np.abs(sampled - exact) <= 5 * error + 1e-4)

