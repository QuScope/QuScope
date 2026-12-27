"""Exercise the IBM wrapper and real SamplerV2 locally, with no account or network."""

from unittest.mock import Mock

import pytest
from qiskit import QuantumCircuit

from quscope import get_backend
from quscope.eels import HubbardChain, MomentumEELS
from quscope.quantum_ctem.backends import BackendConfig

runtime = pytest.importorskip("qiskit_ibm_runtime")


@pytest.fixture
def service(monkeypatch):
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2

    factory = Mock()
    device = FakeManilaV2()
    factory.return_value.backend.return_value = device
    factory.return_value.least_busy.return_value = device
    monkeypatch.setattr(runtime, "QiskitRuntimeService", factory)
    monkeypatch.delenv("IBM_QUANTUM_TOKEN", raising=False)
    return factory


def test_ibm_eels_batch(service):
    backend = get_backend("ibm", instance="test-instance")
    experiment = MomentumEELS(
        HubbardChain(2), backend=backend, shots=512, energy_resolution=4, cutoff=0.8
    )
    service.assert_not_called()
    result = experiment.run()
    service.assert_called_once_with(
        channel="ibm_quantum_platform", token=None, instance="test-instance"
    )
    service.return_value.least_busy.assert_called_once_with(
        operational=True, simulator=False
    )
    assert (
        result.resources["backend"] == service.return_value.least_busy.return_value.name
    )
    assert result.resources["job_ids"] == (backend.last_job_id,)
    assert backend.last_job_id and len(result.records) == 6
    assert all(sum(counts.values()) == 512 for counts in result.records.values())
    assert result.spectra.shape == (4, 31, 111)


def test_ibm_logical_readout_and_account(service):
    backend = get_backend(
        "ibm", device_name="test", channel="ibm_quantum", token="test-token"
    )
    circuit = QuantumCircuit(2)
    circuit.x(0)
    result = backend.run(circuit, BackendConfig(shots=256))
    service.assert_called_once_with(
        channel="ibm_quantum_platform", token="test-token", instance=None
    )
    service.return_value.backend.assert_called_once_with("test")
    assert circuit.num_clbits == 0
    assert result.success and sum(result.counts.values()) == 256
    assert all(len(bits) == 2 for bits in result.counts)
    assert max(result.counts, key=result.counts.get) == "01"


def test_ibm_keeps_job_id_on_failure(service, monkeypatch):
    sampler = Mock()
    job = sampler.return_value.run.return_value
    job.job_id.return_value = "submitted"
    job.result.side_effect = RuntimeError("interrupted")
    monkeypatch.setattr(runtime, "SamplerV2", sampler)
    backend = get_backend("ibm")
    result = backend.run(QuantumCircuit(2))
    assert not result.success
    assert backend.last_job_id == result.job_id == "submitted"
    assert "submitted" in result.error_message
    sampler.return_value.run.assert_called_once()


def test_ibm_submit_then_retrieve(service, monkeypatch):
    jobs = {}
    sampler_type = runtime.SamplerV2

    def recording_sampler(mode):
        sampler = sampler_type(mode=mode)
        run = sampler.run

        def record(*args, **kwargs):
            job = run(*args, **kwargs)
            jobs[job.job_id()] = job
            return job

        sampler.run = record
        return sampler

    monkeypatch.setattr(runtime, "SamplerV2", recording_sampler)
    service.return_value.job.side_effect = jobs.__getitem__
    settings = {"shots": 512, "energy_resolution": 4, "cutoff": 0.8}
    job_id = MomentumEELS(
        HubbardChain(2), backend=get_backend("ibm"), **settings
    ).submit()
    assert list(jobs) == [job_id]
    jobs[job_id].result()  # the local job runs in a thread

    # A later session knows only the settings and the job ID.
    later = MomentumEELS(HubbardChain(2), backend=get_backend("ibm"), **settings)
    assert later.backend.job_status(job_id) == "DONE"
    result = later.retrieve(job_id)
    assert len(jobs) == 1
    assert list(result.records) == later.plan.labels
    assert all(sum(counts.values()) == 512 for counts in result.records.values())
    assert result.resources["job_ids"] == (job_id,)
    assert result.resources["backend"] == jobs[job_id].backend().name
    assert result.spectra.shape == (4, 31, 111)

    mismatched = MomentumEELS(
        HubbardChain(2), backend=get_backend("ibm"), **{**settings, "shots": 256}
    )
    with pytest.raises(ValueError, match="does not match"):
        mismatched.retrieve(job_id)


def test_ibm_retrieve_waits_for_completion(service):
    service.return_value.job.return_value.status.return_value = "QUEUED"
    experiment = MomentumEELS(HubbardChain(2), backend=get_backend("ibm"))
    assert experiment.backend.job_status("pending") == "QUEUED"
    with pytest.raises(RuntimeError, match="pending is QUEUED"):
        experiment.retrieve("pending")
    service.return_value.least_busy.assert_not_called()


def test_job_calls_need_a_hardware_backend():
    for experiment in (
        MomentumEELS(HubbardChain(2)),
        MomentumEELS(HubbardChain(2), backend=get_backend("simulator")),
        MomentumEELS(HubbardChain(2), algorithm="exact"),
    ):
        with pytest.raises(ValueError, match="hardware backend"):
            experiment.submit()
        with pytest.raises(ValueError, match="hardware backend"):
            experiment.retrieve("job")
