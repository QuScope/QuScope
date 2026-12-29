"""Dynamical diffraction with one basis state per beam (Bloch waves).

The beam amplitudes of a crystal with a potential that is constant along the beam obey
``d phi / dz = 2 pi i A phi`` with a Hermitian matrix ``A``. A register of
``log2(number of beams)`` qubits evolves under it, and a measurement returns the beam an
electron leaves in. Phase estimation reads the eigenvalues of ``A``, the Bloch wave spectrum.
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, UnitaryGate
from scipy.linalg import expm

from quscope.ctem.atomic_potential import _load, element_symbol
from quscope.quantum_ctem.backends import Backend
from quscope.quantum_ctem.quantum_ctem_circuit import (
    interaction_constant,
    relativistic_wavelength,
)

from .pattern import probabilities


@dataclass(frozen=True)
class StructureMatrix:
    """Beams ``(h, k)``, shape ``(n, 2)``, and the matrix ``A`` [1/Angstrom] between them.

    The direct beam comes first and the others follow by increasing angle.
    """

    beams: np.ndarray
    matrix: np.ndarray

    @property
    def num_qubits(self) -> int:
        return max(1, int(np.ceil(np.log2(len(self.beams)))))

    def index(self, h: int, k: int) -> int:
        found = np.flatnonzero((self.beams == (h, k)).all(axis=1))
        if not len(found):
            raise ValueError(f"beam ({h}, {k}) is not in the matrix")
        return int(found[0])

    def unitary(self, thickness: float) -> np.ndarray:
        """``exp(2 pi i A t)``, extended by the identity to a power of two."""
        size = 2**self.num_qubits
        result = np.eye(size, dtype=complex)
        n = len(self.beams)
        result[:n, :n] = expm(2j * np.pi * self.matrix * thickness)
        return result


def structure_matrix(
    atoms,
    voltage: float,
    g_max: float,
    tilt_mrad=(0.0, 0.0),
    rms=None,
    parametrization: str = "kirkland",
) -> StructureMatrix:
    """Matrix ``A`` of a crystal seen along z.

    Args:
        atoms: ASE ``Atoms`` of one unit cell with an orthogonal cell.
        voltage: acceleration voltage [V].
        g_max: largest spatial frequency of a beam [1/Angstrom].
        tilt_mrad: direction ``(x, y)`` of the incident beam [mrad].
        rms: thermal RMS displacement along one axis [Angstrom], one number or a dictionary
            by element symbol. It smooths the potential by a Debye-Waller factor, which
            gives elastic scattering only. ``None`` keeps the atoms at rest, and then many
            more beams are needed.
        parametrization: ``"kirkland"`` or ``"lobato"``, from abTEM.

    The potential is averaged along z, so only the zero-order Laue zone is included. The
    diagonal holds the excitation errors and the mean potential, and the element between two
    beams is ``sigma V_g / (2 pi)`` with ``V_g`` the Fourier coefficient of the averaged
    potential [V] at their difference.
    """
    cell = np.asarray(atoms.cell)
    if not np.allclose(cell, np.diag(np.diag(cell)), atol=1e-9):
        raise ValueError("the cell must be orthogonal")
    if not g_max > 0:
        raise ValueError("g_max must be positive")
    lx, ly, lz = np.diag(cell)
    if min(lx, ly, lz) <= 0:
        raise ValueError("the cell needs positive lengths on x, y and z")
    wavelength = relativistic_wavelength(voltage)
    sigma = interaction_constant(voltage, wavelength)
    limits = [int(np.floor(g_max * length + 1e-9)) for length in (lx, ly)]
    axes = [np.arange(-limit, limit + 1) for limit in limits]
    beams = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    g = beams / (lx, ly)
    order = np.lexsort((beams[:, 1], beams[:, 0], (g**2).sum(1).round(9)))
    keep = order[(g[order] ** 2).sum(1) <= g_max**2 + 1e-9]
    beams, g = beams[keep], g[keep]

    difference = beams[:, None] - beams[None]
    q = difference / (lx, ly)
    q2 = (q**2).sum(-1)
    source = _load(parametrization)
    coefficients = np.zeros(q2.shape, dtype=complex)
    for number in np.unique(atoms.numbers):
        factor = source.projected_scattering_factor(element_symbol(int(number)))
        amplitude = np.asarray(factor(q2.ravel()), dtype=float).reshape(q2.shape)
        if rms is not None:
            symbol = element_symbol(int(number))
            width = rms[symbol] if isinstance(rms, dict) else rms
            amplitude = amplitude * np.exp(-2 * np.pi**2 * width**2 * q2)
        for position in atoms.positions[atoms.numbers == number, :2]:
            coefficients += amplitude * np.exp(-2j * np.pi * (q @ position))
    coefficients /= lx * ly * lz

    tilt = 1e-3 * np.asarray(tilt_mrad, dtype=float) / wavelength
    excitation = -0.5 * wavelength * ((g + tilt) ** 2 - tilt**2).sum(1)
    matrix = sigma * coefficients / (2 * np.pi) + np.diag(excitation)
    return StructureMatrix(beams, (matrix + matrix.conj().T) / 2)


def beam_circuit(structure: StructureMatrix, thickness: float) -> QuantumCircuit:
    """Evolution of the direct beam through ``thickness`` [Angstrom].

    The evolution is one dense gate, exact in simulation. Its synthesis takes a number of
    elementary gates of the order of the squared number of beams.
    """
    if thickness < 0:
        raise ValueError("thickness must not be negative")
    circuit = QuantumCircuit(structure.num_qubits)
    gate = UnitaryGate(structure.unitary(thickness), label="exp(2 pi i A t)")
    circuit.append(gate, range(structure.num_qubits))
    return circuit


def simulate_beams(
    structure: StructureMatrix,
    thickness: float,
    shots: int | None = None,
    seed: int | None = None,
    backend: Backend | None = None,
) -> np.ndarray:
    """Intensity of every beam in ``structure.beams`` as a fraction of the incident one."""
    circuit = beam_circuit(structure, thickness)
    values, _ = probabilities(circuit, shots, seed, backend)
    return values[: len(structure.beams)]


@dataclass(frozen=True)
class BlochSpectrum:
    """Outcome of phase estimation.

    ``probabilities`` belongs to ``eigenvalues`` [1/Angstrom], a uniform grid. An eigenvalue
    of ``A`` appears as a peak whose weight is the excitation of that Bloch wave.
    """

    eigenvalues: np.ndarray
    probabilities: np.ndarray
    shots: int | None
    circuit: QuantumCircuit


def bloch_spectrum(
    structure: StructureMatrix,
    precision_qubits: int = 7,
    length: float | None = None,
    shots: int | None = None,
    seed: int | None = None,
    backend: Backend | None = None,
) -> BlochSpectrum:
    """Eigenvalues of ``A`` excited by the direct beam, from quantum phase estimation.

    Args:
        precision_qubits: the grid has ``2**precision_qubits`` points.
        length: shortest evolution [Angstrom]. The grid covers ``-1 / (2 length)`` to
            ``1 / (2 length)`` and eigenvalues outside it wrap around. The default comes from
            the largest row sum of ``A``, which bounds every eigenvalue.
    """
    if int(precision_qubits) != precision_qubits or precision_qubits < 1:
        raise ValueError("precision_qubits must be a positive integer")
    bound = np.abs(structure.matrix).sum(axis=1).max()
    if length is None:
        length = 0.49 / bound
    if not length > 0:
        raise ValueError("length must be positive")
    n = structure.num_qubits
    circuit = QuantumCircuit(n + precision_qubits)
    readout = range(n, n + precision_qubits)
    circuit.h(readout)
    step = structure.unitary(length)
    for qubit in readout:
        # Qubit 0 of a controlled gate is its control, which selects odd rows and columns.
        size = len(step)
        controlled = np.eye(2 * size, dtype=complex)
        controlled[1::2, 1::2] = step
        circuit.append(UnitaryGate(controlled), [qubit, *range(n)])
        step = step @ step
    circuit.append(QFTGate(precision_qubits).inverse(), readout)
    values, shots = probabilities(circuit, shots, seed, backend)
    points = 2**precision_qubits
    outcome = values.reshape(points, -1).sum(axis=1)
    phase = np.fft.fftshift(np.fft.fftfreq(points))
    return BlochSpectrum(phase / length, np.fft.fftshift(outcome), shots, circuit)



