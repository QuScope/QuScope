"""Convergent-beam electron diffraction (CBED)."""

import numpy as np
from qiskit import QuantumCircuit

from quscope.quantum_ctem.backends import Backend

from .circuits import Grid, multislice, probe, to_detector
from .pattern import DiffractionPattern, on_detector, probabilities


def cbed_circuit(
    grid: Grid,
    potentials,
    slice_thickness: float,
    semiangle_mrad: float,
    position=(0.0, 0.0),
    defocus: float = 0.0,
    cs_mm: float = 0.0,
) -> QuantumCircuit:
    """Probe, multislice and Fourier transform to the detector, without measurements.

    Arguments are those of ``simulate_cbed``.
    """
    circuit = probe(grid, semiangle_mrad, position=position, defocus=defocus, cs_mm=cs_mm)
    circuit.compose(multislice(grid, potentials, slice_thickness), inplace=True)
    circuit.compose(to_detector(grid), inplace=True)
    return circuit

def simulate_cbed(
    potentials,
    extent,
    voltage: float,
    slice_thickness: float,
    semiangle_mrad: float,
    position=(0.0, 0.0),
    defocus: float = 0.0,
    cs_mm: float = 0.0,
    shots: int | None = None,
    seed: int | None = None,
    backend: Backend | None = None,
) -> DiffractionPattern:
    """CBED pattern of a specimen given by its slice potentials.

    Args:
        potentials: projected potential of each slice [V Angstrom], shape
                    ``(slices, nx, ny)`` or ``(nx, ny)``, with powers of two for ``nx`` and ``ny``.
                    ``quscope.frozen_phonon.DetectorSignal.potentials`` gives them for an ASE
                    structure, with or without thermal displacements.
        extent: field of view ``(lx, ly)`` [Angstrom]. It sets the angular size of a
                detector pixel, so narrow discs need a wide field.
        voltage: acceleration voltage [V].
        slice_thickness: distance between slices [Angstrom].
        semiangle_mrad: convergence semi-angle [mrad].
        position: probe centre ``(x, y)`` [Angstrom].
        defocus: C1 [Angstrom], negative for underfocus.
        cs_mm: spherical aberration [mm].
        shots: number of electrons to measure. ``None`` returns exact probabilities.
        seed, backend: see ``measure``. They need ``shots``.

    The circuit has no band limit. Choose pixels small enough that little intensity reaches
    ``Grid.max_angle_mrad``, where it would wrap around.
    """
    grid = Grid(np.shape(potentials)[-2:], extent, voltage)
    circuit = cbed_circuit(grid, potentials, slice_thickness, semiangle_mrad,
                           position, defocus, cs_mm)
    values, shots = probabilities(circuit, shots, seed, backend)
    return DiffractionPattern(on_detector(values, grid)[0], grid, shots, circuit)



  
