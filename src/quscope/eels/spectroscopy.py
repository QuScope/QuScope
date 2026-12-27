"""Energy-loss spectra and momentum maps from local spin-orbital kicks."""

from dataclasses import dataclass

import numpy as np

from quscope.quantum_ctem.backends import Backend, get_backend

from .algorithms.local_kick import KickPlan, Records, reconstruct
from .instrument import HBAR_EV_FS, collection_matrix, time_grid
from .models import HubbardChain
from .resources import estimate
from .response import EELSResult, EELSSpectrum
from .validation import reference_signal


class EELS:
    """One loss spectrum. Additional settings are the same as for MomentumEELS.

    With no collection angle, average uniformly across the chain's full zone.
    Set collection_mrad to a circular collection semi-angle for a parallel beam.
    """

    def __init__(
        self, model: HubbardChain, *, collection_mrad=None, voltage=200e3, **settings
    ):
        self.experiment = MomentumEELS(model, **settings)
        # Reject invalid geometry before any backend submission.
        collection_matrix(model, collection_mrad, voltage)
        self.collection_mrad = collection_mrad
        self.voltage = voltage

    def resource_summary(self):
        return self.experiment.resource_summary()

    def run(self, *, energy_ev=None) -> EELSSpectrum:
        """Compute one loss curve directly from the underlying site response."""
        result = self.experiment.run(energy_ev=energy_ev)
        return result.spectrum(
            collection_mrad=self.collection_mrad, voltage=self.voltage
        )

    def submit(self) -> str:
        """Submit the batch to a hardware backend and return its job ID."""
        return self.experiment.submit()

    def retrieve(self, job_id: str, *, energy_ev=None) -> EELSSpectrum:
        """Collect a spectrum from a finished job without submitting another."""
        result = self.experiment.retrieve(job_id, energy_ev=energy_ev)
        return result.spectrum(
            collection_mrad=self.collection_mrad, voltage=self.voltage
        )

    def replay(self, records: Records, *, energy_ev=None) -> EELSSpectrum:
        """Collect a spectrum from archived local kicks without submitting jobs."""
        result = self.experiment.replay(records, energy_ev=energy_ev)
        return result.spectrum(
            collection_mrad=self.collection_mrad, voltage=self.voltage
        )


@dataclass(frozen=True)
class MomentumEELS:
    """Half-filled open chain. Energy and time use eV and fs, momentum is qa."""

    model: HubbardChain
    algorithm: str = "local_kick"
    energy_resolution: float = 1.0
    backend: Backend | None = None
    dt_fs: float = 0.25
    cutoff: float = 0.01
    shots: int = 4000
    substeps: int = 1
    reflect: bool = True
    postselect: bool = True

    def __post_init__(self):
        if self.algorithm not in ("local_kick", "exact"):
            raise ValueError("Choose 'local_kick' or 'exact'")
        if (
            not isinstance(self.shots, int)
            or self.shots < 2
            or not isinstance(self.substeps, int)
            or self.substeps < 1
        ):
            raise ValueError(
                "Require at least two shots and a positive integer substep count"
            )
        if self.algorithm == "exact" and self.backend is not None:
            raise ValueError("Exact evolution is classical and takes no backend")
        time_grid(self.energy_resolution, self.dt_fs, self.cutoff)

    @property
    def plan(self):
        times = time_grid(self.energy_resolution, self.dt_fs, self.cutoff)
        return KickPlan(self.model, times, self.substeps, self.reflect)

    def resource_summary(self):
        """Estimate costs without connecting to a backend."""
        if self.algorithm == "exact":
            return {
                "algorithm": "exact",
                "qubits": 0,
                "shots": 0,
                "circuits": 0,
                "time_samples": len(self.plan.times_fs),
            }
        return dict(algorithm="local_kick", **estimate(self.plan, self.shots))

    def _axes(self, momentum_points, energy_ev):
        if not isinstance(momentum_points, int) or momentum_points < 2:
            raise ValueError("Require at least two momentum points")
        qa = np.linspace(0, np.pi, momentum_points)
        limit = np.pi * HBAR_EV_FS / self.dt_fs
        energy = (
            np.linspace(0, min(5.5, 0.95 * limit), 111)
            if energy_ev is None
            else np.asarray(energy_ev, dtype=float)
        )
        if (
            energy.ndim != 1
            or len(energy) < 2
            or not np.all(np.diff(energy) > 0)
            or energy[0] < 0
            or not energy[-1] < limit
        ):
            raise ValueError(
                "Use increasing nonnegative energies below the Nyquist energy"
            )
        return qa, energy

    def run(self, momentum_points=31, *, energy_ev=None):
        """Run a fresh batch, or the exact ground-state control."""
        if self.algorithm == "exact":
            return self.reference(momentum_points, energy_ev=energy_ev)
        self._axes(momentum_points, energy_ev)
        backend = self.backend if self.backend is not None else get_backend("simulator")
        records, jobs, backend_circuits = self.plan.execute(backend, self.shots)
        result = self.replay(records, momentum_points, energy_ev=energy_ev)
        result.resources.update(
            backend=backend.name, job_ids=jobs, backend_circuits=backend_circuits
        )
        return result

    def _job_backend(self):
        if self.algorithm != "local_kick" or not hasattr(self.backend, "submit_batch"):
            raise ValueError(
                "Job submission and retrieval need local_kick and a hardware "
                "backend such as get_backend('ibm'). Other backends finish in run"
            )
        return self.backend

    def submit(self) -> str:
        """Submit the batch as one job and return its ID without waiting.

        Keep the ID. Pass it to retrieve on an experiment with the same
        settings once the job has finished, including from a later session.
        """
        return self.plan.submit(self._job_backend(), self.shots)

    def retrieve(self, job_id: str, momentum_points=31, *, energy_ev=None):
        """Analyze a finished job from submit, or from a run that was interrupted.

        Submits nothing. Raises RuntimeError while the job is queued or running,
        and ValueError if its circuits or shots differ from this experiment.
        Check progress with experiment.backend.job_status(job_id).
        """
        self._axes(momentum_points, energy_ev)
        records, device = self.plan.retrieve(self._job_backend(), job_id, self.shots)
        result = self.replay(records, momentum_points, energy_ev=energy_ev)
        result.resources.update(
            backend=device, job_ids=(job_id,), backend_circuits=len(records)
        )
        return result

    def replay(self, records: Records, momentum_points=31, *, energy_ev=None):
        """Analyze logical bit-string counts keyed by (source, kick sign, time index)."""
        if self.algorithm != "local_kick":
            raise ValueError("Only local_kick accepts count records")
        qa, energy = self._axes(momentum_points, energy_ev)
        plan = self.plan
        signal, cov, accepted = reconstruct(plan, records, self.postselect)
        summary = self.resource_summary()
        summary.update(
            shots=sum(sum(c.values()) for c in records.values()),
            accepted_shots=accepted,
            backend="replay",
            preparation="dimers",
            reflect=self.reflect,
            postselect=self.postselect,
        )
        return EELSResult(
            qa,
            energy,
            plan.times_fs,
            self.energy_resolution,
            signal,
            summary,
            self.model,
            records,
            cov,
        )

    def reference(
        self,
        momentum_points=31,
        *,
        energy_ev=None,
        preparation="ground",
        evolution="exact",
    ):
        """Keep the time filter fixed and compute a noiseless preparation/evolution control."""
        qa, energy = self._axes(momentum_points, energy_ev)
        plan = self.plan
        times = plan.times_fs
        signal = reference_signal(plan, preparation, evolution)
        summary = {
            "algorithm": evolution,
            "preparation": preparation,
            "reflect": plan.reflect,
            "sources": tuple(plan.sources),
            "qubits": 0,
            "circuits": 0,
            "shots": 0,
            "time_samples": len(times),
        }
        return EELSResult(
            qa, energy, times, self.energy_resolution, signal, summary, self.model
        )

    def preparation_diagnostic(self, window=(2.0, 5.5)):
        """Compare parity areas at qa=pi/2 for two preparations under exact evolution."""
        ground, dimers = [
            self.reference(preparation=p).spatial_areas(window).values
            for p in ("ground", "dimers")
        ]
        return {
            "ground": ground,
            "dimers": dimers,
            "relative_mean_change": (
                dimers.mean() / ground.mean() - 1
                if abs(ground.mean()) > 1e-12
                else np.nan
            ),
            "suppressed_modes": tuple(
                name
                for name, g, d in zip(("even", "odd"), ground, dimers, strict=True)
                if abs(g) > 1e-12 and abs(d) < 1e-12
            ),
        }
