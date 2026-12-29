"""Running detector-plane circuits, and the patterns they give."""

from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from quscope.quantum_ctem.backends import Backend, BackendConfig

from .circuits import Grid


@dataclass(frozen=True)
class DiffractionPattern:
    """Detector signal as a fraction of the incident beam.

    ``intensity`` has the shape of the grid with the forward beam at ``(nx // 2, ny // 2)``.
    ``shots`` is the number of incident electrons, or ``None`` for exact probabilities. The
    sum of ``intensity`` falls below one when an aperture stops part of the beam.
    """

    intensity: np.ndarray
    grid: Grid
    shots: int | None = None
    circuit: QuantumCircuit | None = field(default=None, repr=False)

    @property
    def angles_mrad(self) -> tuple:
        """Angles along x and y [mrad], increasing."""
        return tuple(
            1e3 * self.grid.wavelength * np.fft.fftshift(np.fft.fftfreq(n, d=length / n))
            for n, length in zip(self.grid.shape, self.grid.extent, strict=True)
        )

    @property
    def radius_mrad(self) -> np.ndarray:
        """Scattering angle of every pixel [mrad]."""
        return np.fft.fftshift(self.grid.angle_mrad)

    @property
    def standard_errors(self) -> np.ndarray | None:
        """Counting error per pixel, estimated from the counts; zero for empty pixels."""
        if self.shots is None:
            return None
        return np.sqrt(self.intensity * (1 - self.intensity) / self.shots)

    def fraction(self, inner_mrad: float, outer_mrad: float) -> float:
        """Part of the beam between two angles, both edges included."""
        return float(self.intensity[self._annulus(inner_mrad, outer_mrad)].sum())

    def _annulus(self, inner_mrad, outer_mrad):
        if not 0 <= inner_mrad <= outer_mrad:
            raise ValueError("the detector needs 0 <= inner_mrad <= outer_mrad")
        radius = self.radius_mrad
        return (radius >= inner_mrad) & (radius <= outer_mrad)

    def radial_profile(self, edges_mrad) -> np.ndarray:
        """Mean intensity per pixel between consecutive angles; NaN without pixels."""
        radius = self.radius_mrad.ravel()
        total = np.histogram(radius, edges_mrad, weights=self.intensity.ravel())[0]
        pixels = np.histogram(radius, edges_mrad)[0]
        return np.divide(
            total, pixels, out=np.full(len(total), np.nan), where=pixels > 0
        )

    def spot(self, h: int, k: int, repeats=(1, 1)) -> float:
        """Intensity of the reflection ``(h, k)`` for a parallel beam.

        ``repeats`` is the number of unit cells along x and y in the field of view.
        """
        index = [
            n // 2 + order * count
            for n, order, count in zip(self.grid.shape, (h, k), repeats, strict=True)
        ]
        if any(not 0 <= i < n for i, n in zip(index, self.grid.shape, strict=True)):
            raise ValueError(f"reflection ({h}, {k}) lies outside the detector")
        return float(self.intensity[tuple(index)])

    def plot(self, ax=None, max_angle_mrad=None, floor=1e-7):
        """Show the pattern on a logarithmic scale."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        x, y = self.angles_mrad
        level = np.log10(np.clip(self.intensity.T, 0, None) + floor)
        mesh = ax.pcolormesh(x, y, level, shading="nearest", cmap="magma")
        ax.set(xlabel="x (mrad)", ylabel="y (mrad)", aspect="equal")
        if max_angle_mrad is not None:
            limits = (-max_angle_mrad, max_angle_mrad)
            ax.set(xlim=limits, ylim=limits)
        ax.figure.colorbar(mesh, ax=ax, label="log10(fraction of the beam per pixel)")
        return ax


def exact_probabilities(circuit: QuantumCircuit) -> np.ndarray:
    """Probability of every bit string from a statevector simulation.

    Aer runs diagonal gates natively, so they are not synthesised into elementary gates.
    """
    simulator = AerSimulator(method="statevector")
    saved = circuit.copy()
    saved.save_statevector()
    result = simulator.run(transpile(saved, simulator, optimization_level=0)).result()
    if not result.success:
        raise RuntimeError(f"the simulation failed: {result.status}")
    return np.abs(np.asarray(result.get_statevector())) ** 2


def sampled_probabilities(
    circuit: QuantumCircuit,
    shots: int,
    seed: int | None = None,
    backend: Backend | None = None,
) -> tuple:
    """Relative frequency of every bit string, and the number of shots."""
    if int(shots) != shots or shots < 1:
        raise ValueError("shots must be a positive integer")
    shots = int(shots)
    if backend is None:
        simulator = AerSimulator(method="statevector")
        measured = circuit.copy()
        measured.measure_all()
        measured = transpile(measured, simulator, optimization_level=0)
        options = {} if seed is None else {"seed_simulator": seed}
        counts = simulator.run(measured, shots=shots, **options).result().get_counts()
    else:
        config = BackendConfig(shots=shots, seed_simulator=seed)
        result = backend.run(circuit, config)
        if not result.success:
            raise RuntimeError(f"{result.backend_name} failed: {result.error_message}")
        counts = result.counts
    frequencies = np.zeros(2**circuit.num_qubits)
    for bits, count in counts.items():
        frequencies[int(bits.replace(" ", ""), 2)] += count
    total = int(frequencies.sum())
    return frequencies / total, total


def probabilities(circuit, shots=None, seed=None, backend=None) -> tuple:
    """Exact or sampled probabilities, and the number of shots (``None`` if exact)."""
    if shots is None:
        if backend is not None or seed is not None:
            raise ValueError("seed and backend apply to measurements; set shots")
        return exact_probabilities(circuit), None
    return sampled_probabilities(circuit, shots, seed, backend)


def on_detector(values: np.ndarray, grid: Grid) -> np.ndarray:
    """Split bit-string probabilities into ``(register, nx, ny)``, beam at the centre.

    The register holds the qubits above those of the grid, and has length one without them.
    """
    return np.fft.fftshift(values.reshape(-1, *grid.shape), axes=(1, 2))


def _check(circuit: QuantumCircuit, grid: Grid):
    if circuit.num_qubits != grid.num_qubits:
        raise ValueError(
            f"the circuit has {circuit.num_qubits} qubits, the grid {grid.num_qubits}"
        )


def simulate(circuit: QuantumCircuit, grid: Grid) -> DiffractionPattern:
    """Exact pattern of a circuit that ends in the detector plane."""
    _check(circuit, grid)
    intensity = on_detector(exact_probabilities(circuit), grid)[0]
    return DiffractionPattern(intensity, grid, None, circuit)


def measure(
    circuit: QuantumCircuit,
    grid: Grid,
    shots: int,
    seed: int | None = None,
    backend: Backend | None = None,
) -> DiffractionPattern:
    """Pattern from ``shots`` measurements, one electron each.

    Args:
        seed: seed of the simulator.
        backend: a QuScope backend. By default the circuit runs on a local Aer simulator.
                Hardware must synthesise the state preparation and the diagonal gates, which
                takes a number of gates of the order of the number of pixels for each of them.
    """
    _check(circuit, grid)
    values, total = sampled_probabilities(circuit, shots, seed, backend)
    return DiffractionPattern(on_detector(values, grid)[0], grid, total, circuit)



