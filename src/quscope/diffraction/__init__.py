"""Electron diffraction patterns from quantum circuits.

Every circuit prepares the incident wave, propagates it through the specimen and ends in the
detector plane. Each measured bit string is one electron on one detector pixel.

========================  ==========================================================
``simulate_saed``         parallel beam, optional tilt and area aperture
``simulate_cbed``         focused probe
``simulate_4dstem``       focused probe at many positions
``simulate_precession``   average over a cone of beam directions, in one circuit
``simulate_thermal``      elastic and thermal diffuse scattering, in one circuit
``simulate_beams``        Bloch waves: one basis state per diffracted beam
``bloch_spectrum``        Bloch wave eigenvalues by phase estimation
``abtem_pattern``         reference pattern from abTEM
========================  ==========================================================

Example:
    >>> from ase.build import bulk
    >>> from quscope.diffraction import simulate_cbed
    >>> from quscope.frozen_phonon import DetectorSignal
    >>> atoms = bulk("Au", cubic=True) * (4, 4, 5)
    >>> atoms.positions[:, 2] += 0.5  # keep atomic planes off the slice boundaries
    >>> specimen = DetectorSignal(atoms, 128, 200e3, 2.04, inner_mrad=0, outer_mrad=60)
    >>> pattern = simulate_cbed(
    ...     specimen.potentials(), extent=specimen.lengths[:2], voltage=200e3,
    ...     slice_thickness=specimen.slice_thickness, semiangle_mrad=8)
    >>> pattern.fraction(0, 8)  # part of the beam left in the central disc
"""

from .bloch import (
    BlochSpectrum,
    StructureMatrix,
    beam_circuit,
    bloch_spectrum,
    simulate_beams,
    structure_matrix,
)
from .cbed import cbed_circuit, simulate_cbed
from .circuits import Grid, multislice, plane_wave, probe, probe_wave, to_detector
from .pattern import DiffractionPattern, measure, simulate
from .precession import precession_circuit, precession_tilts, simulate_precession
from .saed import area_aperture, saed_circuit, simulate_saed
from .scan4d import Scan4D, scan_positions, simulate_4dstem
from .thermal import ThermalPattern, simulate_thermal, thermal_circuit
from .validation import abtem_pattern, residual

__all__ = [
    "BlochSpectrum",
    "DiffractionPattern",
    "Grid",
    "Scan4D",
    "StructureMatrix",
    "ThermalPattern",
    "abtem_pattern",
    "area_aperture",
    "beam_circuit",
    "bloch_spectrum",
    "cbed_circuit",
    "measure",
    "multislice",
    "plane_wave",
    "precession_circuit",
    "precession_tilts",
    "probe",
    "probe_wave",
    "residual",
    "saed_circuit",
    "scan_positions",
    "simulate",
    "simulate_4dstem",
    "simulate_beams",
    "simulate_cbed",
    "simulate_precession",
    "simulate_saed",
    "simulate_thermal",
    "structure_matrix",
    "thermal_circuit",
    "to_detector",
]
