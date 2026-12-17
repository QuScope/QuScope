"""Displacement models, the control variate and the estimator."""

import numpy as np
import pytest
from ase import Atoms

from quscope.frozen_phonon import (
    DetectorSignal,
    Displacements,
    displaced_potentials,
    estimate_mean,
    exponential_correlation,
    harmonic_covariance,
    srtio3_springs,
    unit_diagonal,
)
from quscope.frozen_phonon.control import (
    QuadraticControl,
    fit_control,
    lateral_symmetries,
)
from quscope.quantum_ctem.quantum_frozen_phonon import DebyeWaller

from .test_signal import signal, srtio3


def low_symmetry(outer_mrad=15):
    """Three atoms at general positions: the linear term of the control matters here."""
    atoms = Atoms(
        "AuCuAg",
        positions=[(0.3, 1.1, 1.0), (2.2, 3.0, 1.0), (1.0, 4.4, 3.1)],
        cell=[4.1, 5.3, 4.2],
        pbc=True,
    )
    return DetectorSignal(atoms, (32, 32), 200e3, 2.1, 5, outer_mrad)


def test_rms_by_element_and_correlation():
    atoms = srtio3((1, 1, 1))
    rms = {"Sr": 0.09, "Ti": 0.07, "O": DebyeWaller(0.6).rms_displacement()}
    source = Displacements(atoms, rms)
    u = np.array([source.draw(1, k) for k in range(20000)])
    np.testing.assert_allclose(u.std(axis=(0, 2)), source.rms, rtol=0.02)
    correlated = Displacements(atoms, rms, exponential_correlation(atoms, 4.0))
    x = np.array([correlated.draw(2, k)[:, :2].ravel() for k in range(20000)])
    np.testing.assert_allclose(np.cov(x.T), correlated.lateral_covariance(), atol=3e-4)
    with pytest.raises(ValueError, match="no RMS"):
        Displacements(atoms, {"Sr": 0.1})


def test_harmonic_crystal_has_the_expected_amplitude_and_symmetry():
    atoms = srtio3()
    covariance = harmonic_covariance(atoms, 3.905, srtio3_springs())
    assert np.linalg.eigvalsh(covariance)[0] > 0
    # 0.061 A at 300 K, as in QuScope Bench; classical amplitudes grow as sqrt(T).
    assert np.sqrt(np.diag(covariance).mean()) == pytest.approx(0.061, abs=0.001)
    hot = harmonic_covariance(atoms, 3.905, srtio3_springs(), temperature=600)
    np.testing.assert_allclose(hot, 2 * covariance)
    assert np.allclose(np.diag(unit_diagonal(covariance)), 1)


def test_symmetry_search():
    crystal = signal(32)
    rms = np.full(len(crystal.atoms), 0.075)
    operations = lateral_symmetries(crystal, rms)
    assert len(operations) == 32  # 4 translations times 4mm
    u = Displacements(crystal.atoms, 0.075).draw(3)
    for rotation, permutation in operations:
        image = np.zeros_like(u)
        image[permutation, :2] = u[:, :2] @ rotation.T
        image[permutation, 2] = u[:, 2]
        # Exact up to the unpaired Nyquist row of an even grid.
        assert crystal(image) == pytest.approx(crystal(u), abs=1e-5)
    off_axis = signal(32, center_mrad=(3, 0))
    assert len(lateral_symmetries(off_axis, rms)) == 4
    assert len(lateral_symmetries(low_symmetry(), np.full(3, 0.1))) == 1


def test_control_has_zero_mean_for_any_coefficients():
    atoms = srtio3((1, 1, 1))
    source = Displacements(atoms, 0.1, exponential_correlation(atoms, 3.0))
    rng = np.random.default_rng(4)
    matrix = rng.normal(size=(10, 10))
    matrix = matrix + matrix.T
    expectation = float(np.sum(matrix * source.lateral_covariance()))
    control = QuadraticControl(rng.normal(size=10), matrix, expectation)
    values = np.array([control(source.draw(5, k)) for k in range(20000)])
    assert abs(values.mean()) < 4 * values.std() / np.sqrt(len(values))


@pytest.mark.parametrize(
    "make, length",
    [(lambda: signal(64), None), (lambda: signal(64), 4.0), (low_symmetry, None)],
)
def test_fitted_control_removes_most_variance(make, length):
    problem = make()
    correlation = exponential_correlation(problem.atoms, length) if length else None
    source = Displacements(problem.atoms, 0.075, correlation)
    u = np.array([source.draw(6, k) for k in range(60)])
    gradients = np.array([problem.gradient(v)[1] for v in u])
    control = fit_control(
        problem, u[:, :, :2], gradients, source.lateral_covariance(), source.rms
    )
    held_out = [source.draw(7, k) for k in range(100)]
    values = np.array([problem(v) for v in held_out])
    residual = values - [control(v) for v in held_out]
    assert residual.var() < 0.25 * values.var()


@pytest.mark.parametrize("make", [lambda: signal(64), low_symmetry])
def test_estimates_agree_with_brute_force_at_the_stated_rate(make):
    problem = make()
    source = Displacements(problem.atoms, 0.12)
    brute = np.array([problem(source.draw(99, k)) for k in range(3000)])
    reference, error = brute.mean(), brute.std() / np.sqrt(len(brute))
    epsilon = 4 * error
    options = {"training": 40, "pilot": 60, "correction_pilot": 20, "finest_pilot": 20}
    results = [
        estimate_mean(problem, source, epsilon, seed=k, **options) for k in range(20)
    ]
    assert results[0].method != "plain" and results[0].uses_control
    assert sum(r.meets_tolerance for r in results) >= 17
    assert sum(abs(r.mean - reference) <= epsilon + 2 * error for r in results) >= 18
    average = np.mean([r.mean for r in results])
    combined = np.hypot(error, np.std([r.mean for r in results], ddof=1) / np.sqrt(20))
    assert abs(average - reference) < 4 * combined


def test_a_control_that_does_not_help_is_dropped():
    """Heavy atoms, large displacements and high angles: the response is not quadratic."""
    problem = low_symmetry(outer_mrad=40)
    source = Displacements(problem.atoms, 0.12)
    values = np.array([problem(source.draw(99, k)) for k in range(3000)])
    error = values.std() / np.sqrt(len(values))
    result = estimate_mean(
        problem, source, 4 * error, training=40, pilot=60, finest_pilot=20
    )
    assert result.method == "control" and not result.uses_control
    assert abs(result.mean - values.mean()) < 4 * np.hypot(error, result.standard_error)


def test_loose_tolerance_uses_plain_sampling_and_results_repeat():
    problem = signal(32)
    source = Displacements(problem.atoms, 0.075)
    first = estimate_mean(problem, source, 1e-2, seed=5)
    assert first.method == "plain" and first.samples == (32,)
    assert first == estimate_mean(problem, source, 1e-2, seed=5, workers=3)


def test_batched_estimate_matches_serial():
    problem = signal(64)
    source = Displacements(problem.atoms, 0.12)
    options = {"epsilon": 2e-5, "training": 30, "pilot": 40, "correction_pilot": 20}
    serial = estimate_mean(problem, source, **options)
    batched = estimate_mean(problem, source, xp=np, batch=7, **options)
    assert serial.method != "plain"
    assert batched.samples == serial.samples
    assert batched.mean == pytest.approx(serial.mean, abs=1e-12)


def test_invalid_requests_are_rejected():
    problem = signal(32)
    source = Displacements(problem.atoms, 0.075)
    with pytest.raises(ValueError, match="epsilon"):
        estimate_mean(problem, source, 0)
    with pytest.raises(ValueError, match="outer detector"):
        estimate_mean(signal(32, outer_mrad=500), source, 1e-3)
    with pytest.raises(ValueError, match="coarse to fine"):
        estimate_mean(problem, source, 1e-3, coarse_grids=[64])


def test_displaced_potentials_move_atoms_and_leave_vacuum_empty():
    atoms = Atoms("Au", positions=[(8, 8, 1)], cell=[16, 16, 2], pbc=True)
    stack = displaced_potentials(atoms, 64, Displacements(atoms, 0.3), 5, seed=1)
    assert stack.shape == (5, 64, 64)
    # Moving an atom conserves the integrated potential.
    np.testing.assert_allclose(stack.sum(axis=(1, 2)), stack[0].sum(), rtol=1e-12)
    assert abs(stack[:, :8, :8]).max() < 0.02 * stack.max()
    assert abs(stack[0] - stack[1]).max() > 0.01 * stack.max()
