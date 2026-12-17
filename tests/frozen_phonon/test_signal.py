"""The fast detector signal against QuScope's own quantum and classical multislice."""

import numpy as np
import pytest
from ase import Atoms
from ase.spacegroup import crystal

from quscope.frozen_phonon import BatchedSignal, DetectorSignal, Displacements
from quscope.quantum_ctem import QuantumMultisliceCircuit, QuantumMultisliceParameters


def srtio3(repeats=(2, 2, 2)):
    a = 3.905
    basis = [
        (0, 0, 0.25),
        (0.5, 0.5, 0.75),
        (0.5, 0.5, 0.25),
        (0.5, 0, 0.75),
        (0, 0.5, 0.75),
    ]
    return Atoms("SrTiO3", scaled_positions=basis, cell=[a] * 3, pbc=True) * repeats


def signal(grid=32, **options):
    settings = {"inner_mrad": 5, "outer_mrad": 15} | options
    return DetectorSignal(srtio3(), grid, 200e3, 3.905 / 2, **settings)


def test_matches_the_quantum_multislice_circuit():
    problem = signal(16)
    u = Displacements(problem.atoms, 0.075).draw(1)
    circuit = QuantumMultisliceCircuit(
        QuantumMultisliceParameters(
            acceleration_voltage=200e3,
            grid_size=16,
            pixel_size=problem.lengths[0] / 16,
            slice_thickness=problem.slice_thickness,
        )
    )
    wave = circuit.simulate(list(problem.potentials(u)))["wave_function"]
    # The lens only changes phases in reciprocal space, so it leaves the diffraction intact.
    pattern = np.abs(np.fft.fft2(wave, norm="ortho")) ** 2
    assert pattern.sum() == pytest.approx(1)
    assert problem(u) == pytest.approx(pattern[problem.mask].sum(), abs=1e-12)


def test_matches_stored_benchmark_value():
    """QuScope Bench commit 584ff94: 20 cells along the beam, every atom shifted by a wave."""
    problem = DetectorSignal(srtio3((2, 2, 20)), 64, 200e3, 3.905 / 2, 5, 15)
    x, y, z = problem.positions.T
    u = 0.1 * np.column_stack([np.sin(z + x), np.cos(2 * z + y), np.sin(x - y)])
    # QuScope rounds the electron rest energy to 511 keV, which moves sigma by 4e-7.
    assert problem(u) == pytest.approx(0.20880016556145192, abs=1e-6)


def test_rigid_lateral_shift_changes_nothing():
    problem = signal()
    still = np.zeros((len(problem.atoms), 3))
    pixel = problem.lengths[0] / 32  # a pixel grid is only invariant to whole pixels
    assert problem(still + [3 * pixel, -2 * pixel, 0]) == pytest.approx(
        problem(still), abs=1e-12
    )


@pytest.mark.parametrize("center", [(0, 0), (4, -3)])
def test_gradient_matches_finite_differences(center):
    atoms = Atoms(
        "AuCu", positions=[(0.3, 1.1, 1.0), (2.2, 3.0, 3.1)], cell=[4.1, 5.3, 4.2]
    )
    problem = DetectorSignal(
        atoms * (2, 1, 2), (32, 24), 200e3, 2.1, 5, 40, center_mrad=center
    )
    u = Displacements(problem.atoms, 0.1).draw(2)
    value, gradient = problem.gradient(u)
    assert value == pytest.approx(problem(u), abs=1e-14)
    for atom, axis in ((0, 0), (3, 1), (6, 0), (7, 1)):
        step = np.zeros_like(u)
        step[atom, axis] = 1e-5
        numeric = (problem(u + step) - problem(u - step)) / 2e-5
        assert gradient[atom, axis] == pytest.approx(numeric, abs=1e-8)


def test_batches_match_single_runs():
    problem = signal()
    source = Displacements(problem.atoms, 0.3)  # large enough to cross slices
    u = np.array([source.draw(3, k) for k in range(5)])
    expected = [problem(v) for v in u]
    np.testing.assert_allclose(BatchedSignal(problem)(u), expected, atol=1e-14)


def test_vacuum_does_not_scatter_and_atoms_stay_in_the_specimen():
    problem = signal()
    out = np.zeros_like(problem.positions)
    out[:, 2] = -100
    assert np.all(problem.slice_index(problem.positions[:, 2] + out[:, 2]) == 0)
    light = DetectorSignal(Atoms("H", cell=[40, 40, 2]), 64, 200e3, 2, 5, 15)
    assert 0 < light(np.zeros((1, 3))) < 1e-6


def test_invalid_problems_are_rejected():
    atoms = srtio3()
    hexagonal = crystal(
        "Mg", [(1 / 3, 2 / 3, 0.75)], spacegroup=194, cellpar=[3, 3, 5, 90, 90, 120]
    )
    for bad, message in (
        (lambda: DetectorSignal(hexagonal, 32, 200e3, 2, 5, 15), "orthogonal"),
        (lambda: DetectorSignal(atoms, 32, 200e3, 2, 15, 5), "inner_mrad"),
        (lambda: DetectorSignal(atoms, 32, 200e3, 2, 0.1, 0.2), "no pixels"),
        (
            lambda: DetectorSignal(atoms, 32, 200e3, 2, 5, 15, parametrization="x"),
            "one of",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            bad()
    atoms.positions[0, 2] = -0.1
    with pytest.raises(ValueError, match="0 <= z"):
        DetectorSignal(atoms, 32, 200e3, 2, 5, 15)
