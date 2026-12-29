"""Circuit stages shared by the diffraction techniques.

A wave on an ``nx`` by ``ny`` grid is stored in ``log2(nx) + log2(ny)`` qubits, flattened in
C order: y on the low qubits, x on the high ones. Qiskit's QFT has a positive exponent, so
it takes the detector plane to real space and its inverse takes real space to the detector.

Phases follow the convention of abTEM and of QuScope's STEM code: ``exp(i sigma V)`` for the
specimen, ``exp(-i pi lambda dz k^2)`` for propagation and ``exp(-i chi)`` for the lens.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, QFTGate

from quscope.quantum_ctem.quantum_ctem_circuit import (
    interaction_constant,
    relativistic_wavelength,
)


@dataclass(frozen=True)
class Grid:
    """Real-space sampling of the wave and the detector pixels that follow from it.

    Args:
        shape: pixels ``(nx, ny)``, each a power of two.
        extent: field of view ``(lx, ly)`` [Angstrom]. The field is periodic, so it should
                hold whole unit cells. A detector pixel is ``wavelength / extent`` wide.
        voltage: acceleration voltage [V].
    """

    shape: tuple
    extent: tuple
    voltage: float

    def __post_init__(self):
        shape, extent = tuple(self.shape), tuple(float(e) for e in self.extent)
        if len(shape) != 2 or any(int(n) != n or n < 2 or n & (n - 1) for n in shape):
            raise ValueError(f"grid needs two powers of two, got {shape}")
        if len(extent) != 2 or not all(np.isfinite(e) and e > 0 for e in extent):
            raise ValueError("extent needs two positive lengths in Angstrom")
        if not self.voltage > 0:
            raise ValueError("voltage must be positive")
        object.__setattr__(self, "shape", tuple(int(n) for n in shape))
        object.__setattr__(self, "extent", extent)

    @property
    def registers(self) -> tuple:
        """Qubits of the x and y registers."""
        qx, qy = (n.bit_length() - 1 for n in self.shape)
        return range(qy, qy + qx), range(qy)

    @property
    def num_qubits(self) -> int:
        return sum(len(register) for register in self.registers)

    @cached_property
    def wavelength(self) -> float:
        """Electron wavelength [Angstrom]."""
        return relativistic_wavelength(self.voltage)

    @cached_property
    def sigma(self) -> float:
        """Interaction constant [rad / (V Angstrom)]."""
        return interaction_constant(self.voltage, self.wavelength)

    @cached_property
    def frequencies(self) -> tuple:
        """Spatial frequencies ``(kx, ky)`` [1/Angstrom] as 2D arrays in FFT order."""
        axes = [
            np.fft.fftfreq(n, d=length / n)
            for n, length in zip(self.shape, self.extent, strict=True)
        ]
        return tuple(np.meshgrid(*axes, indexing="ij"))

    @cached_property
    def angle_mrad(self) -> np.ndarray:
        """Scattering angle of every detector pixel [mrad] in FFT order."""
        return 1e3 * self.wavelength * np.hypot(*self.frequencies)

    @property
    def max_angle_mrad(self) -> float:
        """Largest angle [mrad] that the grid holds in every direction."""
        return min(
            500 * self.wavelength * n / length
            for n, length in zip(self.shape, self.extent, strict=True)
        )


def fourier(grid: Grid, inverse: bool) -> QuantumCircuit:
    circuit = QuantumCircuit(grid.num_qubits)
    for register in grid.registers:
        gate = QFTGate(len(register))
        circuit.append(gate.inverse() if inverse else gate, register)
    return circuit


def to_detector(grid: Grid) -> QuantumCircuit:
    """Two-dimensional Fourier transform from real space to the detector plane."""
    return fourier(grid, inverse=True)


def plane_wave(grid: Grid) -> QuantumCircuit:
    """Plane wave at normal incidence: one Hadamard gate per qubit."""
    circuit = QuantumCircuit(grid.num_qubits)
    circuit.h(range(grid.num_qubits))
    return circuit


def probe_wave(
    grid: Grid,
    semiangle_mrad: float,
    position=(0.0, 0.0),
    defocus: float = 0.0,
    cs_mm: float = 0.0,
) -> np.ndarray:
    """Focused probe in the detector plane, normalised, in FFT order.

    Args:
        semiangle_mrad: convergence semi-angle [mrad], with a hard edge.
        position: probe centre ``(x, y)`` [Angstrom]; it need not fall on a pixel.
        defocus: C1 [Angstrom], negative for underfocus.
        cs_mm: spherical aberration [mm].
    """
    if not 0 <= semiangle_mrad <= grid.max_angle_mrad:
        raise ValueError(
            f"semiangle_mrad must lie between 0 and {grid.max_angle_mrad:.1f}, "
            "the largest angle on this grid"
        )
    kx, ky = grid.frequencies
    k2 = kx**2 + ky**2
    chi = np.pi * grid.wavelength * defocus * k2
    chi += 0.5 * np.pi * grid.wavelength**3 * cs_mm * 1e7 * k2**2
    shift = 2 * np.pi * (kx * position[0] + ky * position[1])
    wave = (grid.angle_mrad <= semiangle_mrad) * np.exp(-1j * (chi + shift))
    return wave / np.linalg.norm(wave)


def probe(grid: Grid, semiangle_mrad: float, **options) -> QuantumCircuit:
    """Focused probe in real space; ``options`` are those of ``probe_wave``.

    The aperture is loaded in the detector plane, where few amplitudes are nonzero, and a
    QFT focuses it on the specimen.
    """
    circuit = QuantumCircuit(grid.num_qubits)
    wave = probe_wave(grid, semiangle_mrad, **options)
    circuit.initialize(wave.ravel(), range(grid.num_qubits))
    return circuit.compose(fourier(grid, inverse=False))


def as_slices(grid: Grid, potentials) -> np.ndarray:
    """Check projected potentials and return them with shape ``(slices, nx, ny)``."""
    slices = np.asarray(potentials, dtype=float)
    if slices.ndim == 2:
        slices = slices[None]
    if slices.ndim != 3 or slices.shape[1:] != grid.shape or not len(slices):
        raise ValueError(
            f"potentials need shape (slices, {grid.shape[0]}, {grid.shape[1]}), "
            f"got {slices.shape}"
        )
    if not np.all(np.isfinite(slices)):
        raise ValueError("potentials must be finite")
    return slices


def propagator_phase(grid: Grid, slice_thickness: float, tilt_mrad=(0.0, 0.0)):
    """Phase [rad] of free propagation over one slice, in FFT order.

    ``tilt_mrad`` is the direction of the incident beam. The wave is described relative to
    the tilted beam, so it stays periodic and the forward beam stays at the centre.
    """
    if not slice_thickness > 0:
        raise ValueError("slice_thickness must be positive")
    kx, ky = grid.frequencies
    tx, ty = (1e-3 * t / grid.wavelength for t in tilt_mrad)
    return (
        -np.pi * grid.wavelength * slice_thickness * ((kx + tx) ** 2 + (ky + ty) ** 2)
    )


def multislice(
    grid: Grid, potentials, slice_thickness: float, tilt_mrad=(0.0, 0.0)
) -> QuantumCircuit:
    """Propagation of a real-space wave through the specimen.

    Args:
        potentials: projected potential of each slice [V Angstrom], shape
                    ``(slices, nx, ny)`` or ``(nx, ny)`` for a single slice.
        slice_thickness: distance between slices [Angstrom].
        tilt_mrad: direction ``(x, y)`` of the incident beam [mrad]; see ``propagator_phase``.

    The wave leaves at the last slice. Free propagation after it only changes phases in the
    detector plane, so it does not affect a diffraction pattern.
    """
    slices = as_slices(grid, potentials)
    phase = propagator_phase(grid, slice_thickness, tilt_mrad)
    return alternate(grid, [grid.sigma * potential for potential in slices], phase)


def alternate(grid: Grid, gratings, propagator) -> QuantumCircuit:
    """Phase gratings with free propagation between them, from phases [rad].

    A phase array has the shape of the grid, or a leading axis with a power-of-two number of
    entries. The leading axis is held by a register above the qubits of the grid and selects
    the phase that is applied, so one circuit carries several specimens or beam tilts.
    """
    gratings = [np.reshape(phase, (-1, *grid.shape)) for phase in gratings]
    propagator = np.reshape(propagator, (-1, *grid.shape))
    entries = max(len(phase) for phase in (*gratings, propagator))
    if entries & (entries - 1):
        raise ValueError(f"the register needs a power of two entries, got {entries}")
    circuit = QuantumCircuit(grid.num_qubits + entries.bit_length() - 1)

    def diagonal(phase):
        qubits = circuit.num_qubits if len(phase) > 1 else grid.num_qubits
        return DiagonalGate(np.exp(1j * phase).ravel().tolist()), range(qubits)

    step = diagonal(propagator)
    forward, backward = fourier(grid, True), fourier(grid, False)
    wave = range(grid.num_qubits)
    for index, phase in enumerate(gratings):
        if index:
            circuit.compose(forward, wave, inplace=True)
            circuit.append(*step)
            circuit.compose(backward, wave, inplace=True)
        circuit.append(*diagonal(phase))
    return circuit





