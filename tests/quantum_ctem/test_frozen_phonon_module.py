"""Regression tests for the physics of quantum_frozen_phonon and simulate_kikuchi."""

import numpy as np
import pytest
from ase import Atoms

from quscope.frozen_phonon import Displacements, displaced_potentials
from quscope.quantum_ctem.quantum_diffraction import simulate_kikuchi
from quscope.quantum_ctem.quantum_frozen_phonon import (
    DebyeWaller,
    QuantumPhononSuperposition,
    QuantumThermalPhaseChannel,
)


@pytest.fixture(scope="module")
def configurations():
    atoms = Atoms("C2", positions=[(1, 1, 1), (2.6, 2.2, 1)], cell=[4, 4, 2], pbc=True)
    return displaced_potentials(atoms, 8, Displacements(atoms, 0.1), 4, seed=2)


def test_debye_waller_factor_is_the_average_phase_of_a_vibrating_atom():
    dw = DebyeWaller(0.5)
    g = np.array([0.5, 1.0, 2.0])
    u = np.random.default_rng(0).normal(0, dw.rms_displacement(), 400_000)
    average = np.exp(2j * np.pi * g[:, None] * u).mean(axis=1)
    np.testing.assert_allclose(dw.factor(g), average.real, atol=3e-3)


def test_thermal_phase_channel_conserves_intensity(configurations):
    channel = QuantumThermalPhaseChannel(8, 0.5, 200e3, DebyeWaller(0.5))
    result = channel.simulate(configurations[0])
    elastic, diffuse = (
        np.abs(np.fft.fft2(result[key], norm="ortho")) ** 2
        for key in ("psi_exit", "psi_diffuse")
    )
    wave = np.exp(1j * channel.sigma * configurations[0]) / 8
    np.testing.assert_allclose(
        elastic + diffuse, np.abs(np.fft.fft2(wave, norm="ortho")) ** 2, atol=1e-12
    )


def test_phonon_superposition_is_the_frozen_phonon_average(configurations):
    model = QuantumPhononSuperposition(
        8, 0.5, 200e3, DebyeWaller(0.5), n_phonon_qubits=2
    )
    result = model.simulate(configurations)
    assert result["metrics"]["fully_quantum"]
    waves = np.exp(1j * model.sigma * configurations) / 8
    patterns = np.fft.fftshift(np.fft.fft2(waves, norm="ortho"), axes=(1, 2))
    expected = np.mean(np.abs(patterns) ** 2, axis=0)
    np.testing.assert_allclose(result["I_thermal"], expected, atol=1e-12)
    np.testing.assert_allclose(
        result["I_elastic"], np.abs(patterns.mean(axis=0)) ** 2, atol=1e-12
    )
    assert result["I_thermal"].sum() == pytest.approx(1)
    assert 0 < result["I_tds"].sum() < 1


def test_a_single_potential_is_not_a_set_of_configurations(configurations):
    model = QuantumPhononSuperposition(
        8, 0.5, 200e3, DebyeWaller(0.5), n_phonon_qubits=2
    )
    with pytest.raises(ValueError, match="displaced atoms"):
        model.build_circuit(configurations[0])
    with pytest.raises(ValueError, match="expected 4"):
        model.build_circuit(configurations[:3])


def test_kikuchi_engines(configurations):
    quantum = simulate_kikuchi(configurations[0], 0.5, 200e3)
    classical = simulate_kikuchi(
        configurations[0],
        0.5,
        200e3,
        use_quantum_phonon=False,
        phonon_potentials=configurations,
    )
    for result in (quantum, classical):
        assert np.isfinite(result["pattern"]).all()
        assert result["I_tds_raw"].min() >= 0
        # A rigid average position does not scatter diffusely into the direct beam.
        assert result["I_tds_raw"][4, 4] < 0.1
    assert classical["n_phonon_configs"] == 4
    with pytest.raises(ValueError, match="phonon_potentials"):
        simulate_kikuchi(configurations[0], 0.5, 200e3, use_quantum_phonon=False)
