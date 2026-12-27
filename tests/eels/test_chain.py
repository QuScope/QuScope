from dataclasses import replace

import numpy as np
import pytest
from qiskit.quantum_info import Operator
from scipy.linalg import expm

from quscope import get_backend
from quscope.eels import HubbardChain, MomentumEELS, lehmann
from quscope.eels.algorithms import trotter_step
from quscope.eels.instrument import HBAR_EV_FS
from quscope.quantum_ctem.backends import ExecutionResult


@pytest.fixture
def experiment():
    model = HubbardChain(4, U=2, inter_hopping=0.6, spacing_angstrom=2.5)
    return MomentumEELS(model, backend=get_backend("simulator", seed=42))


def test_hidden_mode(experiment):
    diagnostic = experiment.preparation_diagnostic()
    np.testing.assert_allclose(
        diagnostic["ground"], [0.53861177, 0.04297260], atol=1e-8
    )
    np.testing.assert_allclose(diagnostic["dimers"], [0.54444159, 0], atol=1e-8)
    assert diagnostic["relative_mean_change"] == pytest.approx(-0.06386482, abs=1e-7)
    assert diagnostic["suppressed_modes"] == ("odd",)


def test_trotter_controls_match_source_coverage(experiment):
    full = replace(experiment, reflect=False)
    for prep in ("ground", "dimers"):
        np.testing.assert_allclose(
            experiment.reference(preparation=prep).signal,
            full.reference(preparation=prep).signal,
            atol=1e-12,
        )
    reflected = experiment.reference(preparation="dimers", evolution="trotter")
    direct = full.reference(preparation="dimers", evolution="trotter")
    np.testing.assert_allclose(
        reflected.spatial_areas((2, 5.5)).values, [0.53557903, 0.00252191], atol=1e-8
    )
    np.testing.assert_allclose(
        direct.spatial_areas((2, 5.5)).values, [0.53557903, 0], atol=1e-8
    )


@pytest.mark.parametrize("v", [0, 1.2])
def test_strang_step_against_sector(v):
    model = HubbardChain(4, U=2, inter_hopping=0.6, V=v)
    basis, _, h = model.sector()
    errors = []
    for dt in (0.04, 0.02):
        unitary = Operator(trotter_step(model, dt)).data[np.ix_(basis, basis)]
        np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(36), atol=1e-12)
        errors.append(
            np.linalg.norm(unitary - expm(-1j * h.toarray() * dt / HBAR_EV_FS))
        )
    assert 7.9 < errors[0] / errors[1] < 8.1


def test_spin_sum_and_signed_lehmann():
    model = HubbardChain(2, U=2, V=0.3)
    result = MomentumEELS(model, algorithm="exact", dt_fs=0.1, cutoff=1e-10).run()
    e = result.energy_ev
    target = lehmann(model, e, 1) - lehmann(model, -e, 1)
    np.testing.assert_allclose(result.site_response, target, atol=1e-10)
    parallel, opposite, charge, mag = result.spectra
    np.testing.assert_allclose(charge, parallel + opposite)
    np.testing.assert_allclose(mag, parallel - opposite)
    np.testing.assert_allclose(charge[0], 0, atol=1e-12)
    assert result.records is None
    assert result.spatial_areas((0, 5)).standard_errors is None


def test_local_kick_and_replay(experiment):
    r = experiment.run()
    assert r.spectra.shape == (4, 31, 111)
    assert len(r.records) == 80
    summary = r.resource_summary()
    assert summary["qubits"] == 8
    assert summary["backend_circuits"] == 4
    assert summary["shots"] == summary["accepted_shots"] == 320000
    np.testing.assert_allclose(r.charge[0], 0, atol=1e-12)
    np.testing.assert_allclose(
        r.spatial_response().mean(axis=0), r.charge[15], atol=1e-12
    )
    replay = experiment.replay(r.records, momentum_points=51)
    np.testing.assert_allclose(replay.spectra, r.at_momenta(replay.qa))
    np.testing.assert_allclose(replay.spectra[:, ::5], r.spectra[:, ::3], atol=1e-12)
    areas = r.spatial_areas((2, 5.5))
    momentum = r.momentum_areas((2, 5.5))
    np.testing.assert_allclose(momentum.values[15], areas.values.mean())
    np.testing.assert_allclose(momentum.covariance[15, 15], areas.covariance.mean())
    np.testing.assert_allclose(r.q_rad_angstrom, r.qa / 2.5)
    np.testing.assert_allclose(areas.values, [0.544, 0], atol=0.04)
    assert all(areas.standard_errors > 0)
    # Two identical projections share every shot, even after reflection.
    shared = r.spatial_areas((2, 5.5), [[1, 0, 0, 0], [0, 0, 0, 1]])
    np.testing.assert_allclose(shared.covariance, shared.covariance[0, 0])
    assert shared.covariance[0, 0] > 0
    with pytest.raises(ValueError, match="labels"):
        experiment.replay(dict(list(r.records.items())[1:]))
    with pytest.raises(ValueError, match="accepted shots"):
        experiment.replay({**r.records, (0, 1, 0): {"00000000": 4000}})
    with pytest.raises(ValueError, match="integer counts"):
        experiment.replay({**r.records, (0, 1, 0): {"00000000": -1}})


def test_batch_backend_and_failed_record():
    class Batch:
        name = "offline"
        success = True

        def run_batch(self, circuits, config):
            for circuit in circuits:
                assert set(circuit.count_ops()) <= {
                    "rz",
                    "sx",
                    "x",
                    "cx",
                    "measure",
                    "barrier",
                }
                assert circuit.cregs[0].name == "meas"
            return [
                ExecutionResult(
                    success=self.success,
                    counts={"0011": config.shots},
                    job_id="j0",
                    error_message="failed",
                )
                for c in circuits
            ]

    backend = Batch()
    exp = MomentumEELS(HubbardChain(2), backend=backend, reflect=False, shots=11)
    result = exp.run()
    assert result.resource_summary()["job_ids"] == ("j0",)
    assert result.resources["backend_circuits"] == len(result.records)
    assert result.resource_summary()["sources"] == (0, 1)
    np.testing.assert_array_equal(result.spectra, 0)
    backend.success = False
    with pytest.raises(RuntimeError, match="failed"):
        exp.run()


def test_automatic_aer():
    backend = get_backend("simulator", simulation_method="automatic")
    exp = MomentumEELS(
        HubbardChain(2), backend=backend, shots=128, energy_resolution=4, cutoff=0.8
    )
    result = exp.run()
    assert result.resources["accepted_shots"] == len(result.records) * 128


def test_plan_and_inputs(experiment):
    plan = experiment.resource_summary()
    finer = replace(experiment, energy_resolution=0.5).resource_summary()
    assert finer["circuits"] > plan["circuits"]
    assert finer["max_cx"] > plan["max_cx"] > 0
    assert finer["depth_upper_bound"] > plan["depth_upper_bound"]
    with pytest.raises(ValueError, match="even"):
        HubbardChain(3)
    for kwargs in (
        {"shots": 1},
        {"energy_resolution": 0},
        {"cutoff": 1},
        {"algorithm": "unknown"},
        {"dt_fs": 0},
    ):
        with pytest.raises(ValueError):
            replace(experiment, **kwargs)
    with pytest.raises(ValueError, match="Nyquist"):
        experiment.run(energy_ev=[0, 12])
