"""Selected-area electron diffraction (SAED): a parallel beam and an area aperture."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate

from quscope.quantum_ctem.backends import Backend

from .circuits import Grid, multislice, plane_wave, to_detector
from .pattern import DiffractionPattern, on_detector, probabilities


def area_aperture(grid: Grid, radius: float, edge: float = 0.0) -> np.ndarray:
    """Transmission of a round aperture at the center of the field of view.

    Args:
        radius: radius at half transmission [Angstrom].
        edge: width [Angstrom] over which a cosine edge falls from one to zero. A sharp edge
              spreads every spot into rings that can hide weak reflections.
    """
    if not radius > 0 or not 0 <= edge <= 2 * radius:
        raise ValueError("the aperture needs radius > 0 and 0 <= edge <= 2 * radius")
    if radius + edge / 2 > min(grid.extent) / 2:
        raise ValueError("the aperture does not fit in the field of view")
    x, y = (
        (np.arange(n) - n // 2) * length / n
        for n, length in zip(grid.shape, grid.extent, strict=True)
    )
    distance = np.hypot(x[:, None], y[None, :])
    if edge == 0:
        return (distance <= radius).astype(float)
    ramp = np.clip((distance - radius) / edge + 0.5, 0, 1)
    return 0.5 * (1 + np.cos(np.pi * ramp))


def saed_circuit(
    grid: Grid,
    potentials,
    slice_thickness: float,
    tilt_mrad=(0.0, 0.0),
    aperture: np.ndarray | None = None,
) -> QuantumCircuit:
    """Plane wave, multislice, optional aperture and Fourier transform to the detector.

    An aperture removes electrons, so it is not unitary. It takes one more qubit, above
    those of the grid: with ``cos(a)`` the transmission of a pixel, two Hadamard gates around
    a diagonal gate ``exp(+-i a)`` leave that qubit in 0 for electrons that pass and in 1 for
    electrons that are stopped.
    """
    circuit = plane_wave(grid)
    circuit.compose(
        multislice(grid, potentials, slice_thickness, tilt_mrad), inplace=True
    )
    if aperture is None:
        return circuit.compose(to_detector(grid))
    transmission = np.asarray(aperture, dtype=float)
    if transmission.shape != grid.shape:
        raise ValueError(f"the aperture needs shape {grid.shape}")
    if not np.all((transmission >= 0) & (transmission <= 1)):
        raise ValueError("the transmission must lie between 0 and 1")
    flagged = QuantumCircuit(grid.num_qubits + 1)
    flagged.compose(circuit, range(grid.num_qubits), inplace=True)
    angle = np.arccos(transmission)
    flagged.h(grid.num_qubits)
    phases = np.exp(1j * np.array([angle, -angle])).ravel()
    flagged.append(DiagonalGate(phases.tolist()), range(grid.num_qubits + 1))
    flagged.h(grid.num_qubits)
    return flagged.compose(to_detector(grid), range(grid.num_qubits))


def simulate_saed(
    potentials,
    extent,
    voltage: float,
    slice_thickness: float,
    tilt_mrad=(0.0, 0.0),
    aperture_radius: float | None = None,
    aperture_edge: float = 0.0,
    shots: int | None = None,
    seed: int | None = None,
    backend: Backend | None = None,
) -> DiffractionPattern:
    """Diffraction pattern of a parallel beam.

    ``potentials``, ``extent``, ``voltage``, ``slice_thickness``, ``shots``, ``seed`` and
    ``backend`` are those of ``simulate_cbed``.

    Args:
        tilt_mrad: direction ``(x, y)`` of the beam [mrad]. Angles in the pattern are
                  measured from the tilted beam.
        aperture_radius, aperture_edge: see ``area_aperture``. Without an aperture the whole
                                        periodic field contributes and every reflection is a single pixel.

    With an aperture the pattern sums to the part of the beam that passes. ``shots`` counts
    all incident electrons, also those that the aperture stops.
    """
    grid = Grid(np.shape(potentials)[-2:], extent, voltage)
    aperture = None
    if aperture_radius is not None:
        aperture = area_aperture(grid, aperture_radius, aperture_edge)
    circuit = saed_circuit(grid, potentials, slice_thickness, tilt_mrad, aperture)
    values, shots = probabilities(circuit, shots, seed, backend)
    return DiffractionPattern(on_detector(values, grid)[0], grid, shots, circuit)



