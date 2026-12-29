"""Precession electron diffraction: the average over a cone of beam directions."""

import numpy as np
from qiskit import QuantumCircuit

from quscope.quantum_ctem.backends import Backend

from .circuits import Grid, alternate, as_slices, propagator_phase, to_detector
from .pattern import DiffractionPattern, on_detector, probabilities


def precession_tilts(angle_mrad: float, directions: int) -> np.ndarray:
    """Beam directions evenly spaced on a cone [mrad], shape ``(directions, 2)``."""
    azimuth = 2 * np.pi * np.arange(directions) / directions
    return angle_mrad * np.column_stack([np.cos(azimuth), np.sin(azimuth)])


def precession_circuit(
    grid: Grid, potentials, slice_thickness: float, tilts_mrad
) -> QuantumCircuit:
    """All beam directions in one circuit.

    A register above the qubits of the grid holds the directions in equal superposition and
    selects the propagator. It is never recombined, so the directions add as intensities, as
    they do on a detector that is exposed during the precession.
    """
    slices = as_slices(grid, potentials)
    phases = [propagator_phase(grid, slice_thickness, tilt) for tilt in tilts_mrad]
    body = alternate(grid, [grid.sigma * v for v in slices], np.array(phases))
    circuit = QuantumCircuit(body.num_qubits)
    circuit.h(range(body.num_qubits))
    circuit.compose(body, inplace=True)
    return circuit.compose(to_detector(grid), range(grid.num_qubits))


def simulate_precession(
    potentials,
    extent,
    voltage: float,
    slice_thickness: float,
    angle_mrad: float,
    directions: int = 16,
    shots: int | None = None,
    seed: int | None = None,
    backend: Backend | None = None,
) -> DiffractionPattern:
    """Precession pattern with the beam motion compensated below the specimen.

    ``potentials``, ``extent``, ``voltage``, ``slice_thickness``, ``shots``, ``seed`` and
    ``backend`` are those of ``simulate_cbed``.

    Args:
        angle_mrad: precession angle, the half-angle of the cone [mrad].
        directions: number of beam directions, a power of two. They take ``log2(directions)``
                    qubits. Increase it until the pattern stops changing.
    """
    if int(directions) != directions or directions < 2 or directions & (directions - 1):
        raise ValueError("directions must be a power of two, at least 2")
    if angle_mrad < 0:
        raise ValueError("angle_mrad must not be negative")
    grid = Grid(np.shape(potentials)[-2:], extent, voltage)
    if len(as_slices(grid, potentials)) < 2:
        raise ValueError("a single slice does not depend on the beam direction")
    tilts = precession_tilts(angle_mrad, int(directions))
    circuit = precession_circuit(grid, potentials, slice_thickness, tilts)
    values, shots = probabilities(circuit, shots, seed, backend)
    return DiffractionPattern(
        on_detector(values, grid).sum(axis=0), grid, shots, circuit
    )


