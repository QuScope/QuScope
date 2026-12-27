"""IBM Quantum execution via Qiskit Runtime SamplerV2."""

import logging
import os
import time

from qiskit import QuantumCircuit, transpile

from .base import Backend, BackendConfig, ExecutionResult

logger = logging.getLogger(__name__)
DEFAULT_CHANNEL = "ibm_quantum_platform"


def _channel(channel):
    # Preserve callers that used the retired IBM Quantum Classic name.
    return DEFAULT_CHANNEL if channel == "ibm_quantum" else channel


class IBMBackend(Backend):
    """Use a named IBM device or select a least-busy operational QPU on connect.

    Authentication uses an explicit token, IBM_QUANTUM_TOKEN, or the saved
    Runtime account. Pass instance to restrict execution to a specific plan.
    Construction is offline. Only run, run_batch and submit_batch submit circuits.
    """

    def __init__(
        self,
        device_name: str | None = None,
        channel: str = DEFAULT_CHANNEL,
        instance: str | None = None,
        token: str | None = None,
    ):
        super().__init__(name=device_name or "ibm")
        self.device_name = device_name
        self.channel = _channel(channel)
        self.instance = instance
        self.token = token or os.environ.get("IBM_QUANTUM_TOKEN")
        self._service = None
        self._backend = None
        self.last_job_id = None

    def _get_service(self):
        if self._service is None:
            try:
                from qiskit_ibm_runtime import QiskitRuntimeService
            except ImportError as exc:
                raise RuntimeError(
                    "Install the IBM extra with pip install 'quscope[ibm]'"
                ) from exc
            self._service = QiskitRuntimeService(
                channel=self.channel, token=self.token, instance=self.instance
            )
        return self._service

    def connect(self) -> bool:
        """Resolve the device without submitting a job."""
        self._is_connected = False
        service = self._get_service()
        if self.device_name is None:
            self._backend = service.least_busy(operational=True, simulator=False)
        else:
            self._backend = service.backend(self.device_name)
        self.name = self.device_name = self._backend.name
        self._is_connected = True
        return True

    def run(
        self, circuit: QuantumCircuit, config: BackendConfig | None = None
    ) -> ExecutionResult:
        return self.run_batch([circuit], config)[0]

    def _submit(self, circuits, config):
        from qiskit_ibm_runtime import SamplerV2

        backend = self._get_qiskit_backend()
        # Measuring after routing would include idle hardware qubits.
        measured = [
            c if c.count_ops().get("measure") else c.measure_all(inplace=False)
            for c in circuits
        ]
        compiled = transpile(
            measured, backend=backend, optimization_level=config.optimization_level
        )
        job = SamplerV2(mode=backend).run(compiled, shots=config.shots)
        self.last_job_id = job.job_id()
        logger.info("Submitted IBM job %s on %s", self.last_job_id, self.name)
        return job, compiled

    def submit_batch(
        self,
        circuits: list[QuantumCircuit],
        config: BackendConfig | None = None,
    ) -> str:
        """Submit a single job and return its ID without waiting for results."""
        if not circuits:
            raise ValueError("No circuits to submit")
        self.last_job_id = None
        self._submit(circuits, config or BackendConfig(shots=4096))
        return self.last_job_id

    def _job(self, job_id):
        job = self._get_service().job(job_id)
        status = job.status()
        # Local primitive jobs report an enum, Runtime jobs a string.
        return job, getattr(status, "name", status)

    def job_status(self, job_id: str) -> str:
        """Status of an earlier submission, such as QUEUED, RUNNING or DONE."""
        return self._job(job_id)[1]

    def retrieve_batch(self, job_id: str) -> list[ExecutionResult]:
        """Counts of a finished job in submission order. Submits nothing.

        Raises RuntimeError unless the job is DONE. Routed depth and gate counts
        are not recorded for a retrieved job.
        """
        job, status = self._job(job_id)
        if status != "DONE":
            raise RuntimeError(f"IBM job {job_id} is {status}")
        name = job.backend().name
        results = []
        for publication in job.result():
            counts = publication.join_data().get_counts()
            results.append(
                ExecutionResult(
                    counts=counts,
                    shots=sum(counts.values()),
                    backend_name=name,
                    job_id=job_id,
                    num_qubits=len(next(iter(counts))),
                )
            )
        return results

    def run_batch(
        self,
        circuits: list[QuantumCircuit],
        config: BackendConfig | None = None,
    ) -> list[ExecutionResult]:
        """Submit a single job and keep counts in the original logical bit order.

        This waits for the result. Use submit_batch and retrieve_batch to
        return while the job is queued.
        """
        if not circuits:
            return []
        self.last_job_id = None
        self._get_qiskit_backend()
        config = config or BackendConfig(shots=4096)
        start = time.monotonic()
        try:
            job, compiled = self._submit(circuits, config)
            publications = job.result()
            elapsed = time.monotonic() - start
            return [
                ExecutionResult(
                    counts=publication.join_data().get_counts(),
                    shots=config.shots,
                    backend_name=self.name,
                    job_id=self.last_job_id,
                    num_qubits=original.num_qubits,
                    depth=routed.depth(),
                    gate_counts=dict(routed.count_ops()),
                    execution_time=elapsed,
                )
                for original, routed, publication in zip(
                    circuits, compiled, publications, strict=True
                )
            ]
        except Exception as exc:
            job_info = f"IBM job {self.last_job_id}: " if self.last_job_id else ""
            return [
                ExecutionResult(
                    success=False,
                    error_message=job_info + str(exc),
                    backend_name=self.name,
                    job_id=self.last_job_id,
                    num_qubits=c.num_qubits,
                )
                for c in circuits
            ]

    def _get_qiskit_backend(self):
        if not self.is_connected:
            self.connect()
        return self._backend

    def list_devices(self) -> list[dict]:
        """List devices accessible to the same account and instance used for execution."""
        devices = []
        for backend in self._get_service().backends():
            status = backend.status()
            devices.append(
                {
                    "name": backend.name,
                    "qubits": backend.num_qubits,
                    "status": status.status_msg,
                    "operational": status.operational,
                    "pending_jobs": status.pending_jobs,
                }
            )
        return devices

    def get_device_info(self) -> dict:
        """Get detailed info about the current device."""
        backend = self._get_qiskit_backend()
        return {
            "name": backend.name,
            "num_qubits": backend.num_qubits,
            "basis_gates": list(backend.operation_names),
            "coupling_map": list(backend.coupling_map.get_edges()),
            "status": backend.status().status_msg,
        }

    @staticmethod
    def save_credentials(token: str, channel: str = DEFAULT_CHANNEL) -> None:
        """Save IBM Quantum credentials for future use."""
        from qiskit_ibm_runtime import QiskitRuntimeService

        QiskitRuntimeService.save_account(
            channel=_channel(channel), token=token, overwrite=True
        )
