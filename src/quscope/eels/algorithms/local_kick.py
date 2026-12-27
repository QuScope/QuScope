"""Ancilla-free, spin-relative local kicks on a line of 2L qubits.

Adapted from the q-resolved-eels chain and spin workflows (see ../LICENSE).
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import XXPlusYYGate

from quscope.quantum_ctem.backends import BackendConfig, SimulatorBackend

from ..instrument import HBAR_EV_FS
from ..models import HubbardChain

Label = tuple[int, int, int]
Records = dict[Label, dict[str, int]]


def trotter_step(model, dt_fs):
    """Strang split over facing hops, interactions and the other spin's hops.

    Wires interleave spins (see HubbardChain.wires). This is the step used by
    EELS and MomentumEELS. experimental.hubbard_step uses grouped spin registers
    and is not interchangeable with it.
    """
    circuit = QuantumCircuit(2 * model.sites)
    tau = dt_fs / HBAR_EV_FS

    def hop(duration):
        for j, t in enumerate(model.bonds):
            if t:
                circuit.append(XXPlusYYGate(-2 * t * duration), [2 * j + 1, 2 * j + 2])

    def interactions_and_swap():
        for j in range(model.sites):
            a = 2 * j
            if model.U:
                circuit.cp(-model.U * tau / 2, a, a + 1)
            if model.V and j + 1 < model.sites:
                for p in (a, a + 1):
                    for r in (a + 2, a + 3):
                        circuit.cp(-model.V * tau / 2, p, r)
            # Fermionic swap exposes the other spin at each bond.
            circuit.swap(a, a + 1)
            circuit.cz(a, a + 1)

    hop(tau / 2)
    interactions_and_swap()
    hop(tau)
    interactions_and_swap()
    hop(tau / 2)
    return circuit


def _decompose(circuit):
    return transpile(
        circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0,
        num_processes=1,
        seed_transpiler=17,
    )


@dataclass(frozen=True)
class KickPlan:
    model: HubbardChain
    times_fs: np.ndarray
    substeps: int
    reflect: bool

    @property
    def sources(self):
        return range(self.model.sites // 2 if self.reflect else self.model.sites)

    @property
    def labels(self):
        return [
            (j, s, k)
            for j in self.sources
            for s in (1, -1)
            for k in range(len(self.times_fs))
        ]

    def prepare(self, site, sign):
        circuit = QuantumCircuit(2 * self.model.sites)
        state = self.model.dimer_state()
        for start in range(0, circuit.num_qubits, 4):
            circuit.prepare_state(state, range(start, start + 4))
        circuit.rz(-sign * np.pi / 2, 2 * site)
        return _decompose(circuit)

    def step(self):
        return _decompose(trotter_step(self.model, self.times_fs[1] / self.substeps))

    def circuits(self):
        """Yield labeled, measured circuits in logical order, ready for run_batch."""
        step = self.step()
        for j in self.sources:
            for sign in (1, -1):
                circuit = self.prepare(j, sign)
                for k in range(len(self.times_fs)):
                    if k:
                        for _ in range(self.substeps):
                            circuit.compose(step, inplace=True)
                    measured = circuit.measure_all(inplace=False)
                    measured.name = f"j{j}s{sign}k{k}"
                    yield (j, sign, k), measured

    def _sample_snapshots(self, backend, shots):
        # Exact Aer can share each unitary prefix. Draw independent multinomials
        # for each time, without collapse, repeated compilation or repeated seeds.
        simulator = backend._get_qiskit_backend()
        rng = np.random.default_rng(backend.seed)
        step = self.step()
        records = {}
        for j in self.sources:
            for sign in (1, -1):
                circuit = self.prepare(j, sign)
                for k in range(len(self.times_fs)):
                    if k:
                        for _ in range(self.substeps):
                            circuit.compose(step, inplace=True)
                    circuit.save_probabilities(label=str(k))
                data = simulator.run(circuit, shots=1).result().data()
                for k in range(len(self.times_fs)):
                    prob = np.asarray(data[str(k)])
                    counts = rng.multinomial(shots, prob / prob.sum())
                    records[j, sign, k] = {
                        format(i, f"0{circuit.num_qubits}b"): int(counts[i])
                        for i in np.flatnonzero(counts)
                    }
                del data
        return records

    def execute(self, backend, shots):
        if (
            type(backend) is SimulatorBackend
            and backend.simulation_method == "statevector"
            and not backend.device
        ):
            if self.model.sites > 8:
                raise ValueError("Use a sampled backend for more than eight sites")
            return self._sample_snapshots(backend, shots), (), 2 * len(self.sources)
        circuits = dict(self.circuits())
        if isinstance(backend, SimulatorBackend) and backend.seed is not None:
            # SimulatorBackend.run_batch applies the same seed to every circuit.
            rng = np.random.default_rng(backend.seed)
            results = [
                backend.run(
                    c,
                    BackendConfig(
                        shots=shots, seed_simulator=int(rng.integers(1, 2**31))
                    ),
                )
                for c in circuits.values()
            ]
        else:
            results = backend.run_batch(
                list(circuits.values()), BackendConfig(shots=shots)
            )
        records = {}
        jobs = set()
        for label, result in zip(circuits, results, strict=True):
            if not result.success or sum(result.counts.values()) != shots:
                raise RuntimeError(
                    f"Failed local kick {label}: {result.error_message or 'invalid shot count'}"
                )
            records[label] = result.counts
            if result.job_id:
                jobs.add(result.job_id)
        return records, tuple(sorted(jobs)), len(circuits)

    def submit(self, backend, shots):
        """Send every circuit as one job and return its ID without waiting."""
        circuits = [circuit for _, circuit in self.circuits()]
        return backend.submit_batch(circuits, BackendConfig(shots=shots))

    def retrieve(self, backend, job_id, shots):
        """Label the counts of a finished job. Return (records, device name)."""
        results = backend.retrieve_batch(job_id)
        labels = self.labels
        if len(results) != len(labels) or any(
            sum(r.counts.values()) != shots for r in results
        ):
            raise ValueError(
                f"Job {job_id} does not match this experiment: expected "
                f"{len(labels)} circuits with {shots} shots each"
            )
        records = {label: r.counts for label, r in zip(labels, results, strict=True)}
        return records, results[0].backend_name


def moments(counts, model, source, postselect):
    """Occupation mean and its covariance, flattening spin before site."""
    width = 2 * model.sites
    strings = [key.replace(" ", "") for key in counts]
    if not strings or any(len(s) != width or set(s) - {"0", "1"} for s in strings):
        raise ValueError("Expected binary outcomes with two qubits per site")
    frequencies = np.array(list(counts.values()))
    if frequencies.dtype.kind not in "iu" or np.any(frequencies < 0):
        raise ValueError("Expected nonnegative integer counts")
    bits = (
        np.frombuffer("".join(strings).encode(), dtype=np.uint8).reshape(-1, width)[
            :, ::-1
        ]
        - 48
    )
    wires = model.wires if source % 2 == 0 else model.wires[::-1]
    occupations = bits[:, wires]
    if postselect:
        frequencies *= (occupations.sum(axis=2) == model.sites // 2).all(axis=1)
    kept = int(frequencies.sum())
    if kept < 2:
        raise ValueError("Need at least two accepted shots per circuit")
    samples = occupations.reshape(-1, width).astype(float)
    mean = frequencies @ samples / kept
    centered = samples - mean
    cov = (centered.T * frequencies) @ centered / (kept * (kept - 1))
    return mean.reshape(2, -1), cov, kept


def reconstruct(plan, records, postselect):
    """Estimate Im C [spin, detector, source, time] and independent column covariances."""
    if set(records) != set(plan.labels):
        raise ValueError("Missing or unexpected (source, sign, time index) labels")
    n, nt = plan.model.sites, len(plan.times_fs)
    signal = np.zeros((2, n, n, nt))
    cov = np.zeros((len(plan.sources), nt, 2 * n, 2 * n))
    accepted = 0
    for (j, sign, k), counts in records.items():
        mean, covariance, kept = moments(counts, plan.model, j, postselect)
        signal[:, :, j, k] += sign * mean / 2
        cov[j, k] += covariance / 4
        accepted += kept
    if plan.reflect:
        signal[:, :, n // 2 :] = signal[:, ::-1, n // 2 - 1 :: -1]
    return signal, cov, accepted
