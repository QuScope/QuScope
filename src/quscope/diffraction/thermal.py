"""Elastic and thermal diffuse scattering from displaced atomic configurations."""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from quscope.quantum_ctem.backends import Backend

from .circuits import Grid, alternate, plane_wave, probe, propagator_phase, to_detector
from .pattern import DiffractionPattern, on_detector, probabilities


@dataclass(frozen=True)
class ThermalPattern:
    """Thermally averaged pattern and its two parts. ``total`` is their sum.

    ``elastic`` is the pattern of the average wave and ``diffuse`` the rest. Both are free of
    the bias from a finite number of configurations, so single pixels can be slightly
    negative.
    """

    total: DiffractionPattern
    elastic: DiffractionPattern
    diffuse: DiffractionPattern
    configurations: int


def as_configurations(grid: Grid, potentials) -> np.ndarray:
    """Check the potentials of the configurations, ``(configurations, slices, nx, ny)``."""
    values = np.asarray(potentials, dtype=float)
    if values.ndim != 4 or values.shape[2:] != grid.shape or not values.shape[1]:
        raise ValueError("potentials need shape (configurations, slices, nx, ny)")
    count = len(values)
    if count < 2 or count & (count - 1):
        raise ValueError("the number of configurations must be a power of two above 1")
    if not np.all(np.isfinite(values)):
        raise ValueError("potentials must be finite")
    return values


def thermal_circuit(
    grid: Grid, potentials, slice_thickness: float, incident: QuantumCircuit
) -> QuantumCircuit:
    """All configurations in one circuit, with elastic electrons flagged.

    A register above the qubits of the grid holds the configurations in equal superposition
    and selects the phase gratings. Hadamard gates at the end recombine it. Reading the
    register as 0 projects on the average wave, which is elastic scattering. Every other
    outcome is diffuse, up to the bias that ``simulate_thermal`` removes. Ignoring the
    register gives the frozen-phonon average.
    """
    values = as_configurations(grid, potentials)
    gratings = [grid.sigma * values[:, index] for index in range(values.shape[1])]
    body = alternate(grid, gratings, propagator_phase(grid, slice_thickness))
    wave = range(grid.num_qubits)
    register = range(grid.num_qubits, body.num_qubits)
    circuit = QuantumCircuit(body.num_qubits)
    circuit.compose(incident, wave, inplace=True)
    circuit.h(register)
    circuit.compose(body, inplace=True)
    circuit.h(register)
    return circuit.compose(to_detector(grid), wave)


def simulate_thermal(
    potentials,
    extent,
    voltage: float,
    slice_thickness: float,
    semiangle_mrad: float | None = None,
    position=(0.0, 0.0),
    defocus: float = 0.0,
    cs_mm: float = 0.0,
    shots: int | None = None,
    seed: int | None = None,
    backend: Backend | None = None,
) -> ThermalPattern:
    """Frozen-phonon average of a diffraction pattern, split into elastic and diffuse parts.

    Args:
        potentials: slice potentials of every configuration [V Angstrom], shape
                    ``(configurations, slices, nx, ny)`` with a power of two of configurations.
                    ``quscope.frozen_phonon`` draws displacements and builds them.
        semiangle_mrad: convergence semi-angle [mrad]. ``None`` is a parallel beam, for
                        which the probe options do not apply.

    The remaining arguments are those of ``simulate_cbed``. A small number of configurations
    leaves speckle in the diffuse part.
    """
    grid = Grid(np.shape(potentials)[-2:], extent, voltage)
    if semiangle_mrad is None:
        incident = plane_wave(grid)
    else:
        incident = probe(
            grid, semiangle_mrad, position=position, defocus=defocus, cs_mm=cs_mm
        )
    circuit = thermal_circuit(grid, potentials, slice_thickness, incident)
    values, shots = probabilities(circuit, shots, seed, backend)
    outcomes = on_detector(values, grid)
    count = len(outcomes)
    total = outcomes.sum(axis=0)
    # |mean of n waves|^2 exceeds |mean wave|^2 by the diffuse part over n.
    elastic = (count * outcomes[0] - total) / (count - 1)
    parts = [
        DiffractionPattern(part, grid, shots, circuit)
        for part in (total, elastic, total - elastic)
    ]
    return ThermalPattern(*parts, configurations=count)



