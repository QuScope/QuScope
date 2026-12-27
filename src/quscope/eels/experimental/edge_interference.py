"""Conditional two-channel interference for a chiral plasmon splitter.

Bit 0 labels outputs (0 for S41, 1 for S21) and bit 1 records an absorbed
component. Each incident trial counts, even if the flag is subsequently
discarded. These are normalized wave amplitudes in a linear model. A
microwave network analyser does not measure individual plasmon counts.
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from .dispersion import _integer


def _real(x):
    a = np.asarray(x)
    if not a.size or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("Use finite real coordinates")
    return a.astype(float)


def propagation(f_ghz, delay_ns, relaxation_ns):
    """Complex transmission for the damped mode in the long-range limit.

    Frequencies in GHz, propagation and relaxation times in ns.
    Convention is exp(-ikL), kL=omega*delay/(1+i*omega*relaxation).
    """
    f = _real(f_ghz)
    t, r = _real(delay_ns), _real(relaxation_ns)
    if t.ndim or r.ndim or t <= 0 or r < 0 or np.any(f < 0):
        raise ValueError("Use positive delay, nonnegative relaxation and frequency")
    w = 2 * np.pi * f
    return np.exp(-1j * w * t / (1 + 1j * w * r))


def output_axes(s41, s21):
    """Normalized X, Y and Z coordinates of the output, on the last axis."""
    a, b = np.broadcast_arrays(np.asarray(s41, complex), np.asarray(s21, complex))
    if not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid complex amplitudes")
    scale = np.maximum(abs(a), abs(b))
    if np.any(scale == 0):
        raise ValueError("Zero total transmission has no direction")
    a, b = a / scale, b / scale
    cross = 2 * a.conj() * b
    return (
        np.stack([cross.real, cross.imag, abs(a) ** 2 - abs(b) ** 2], -1)
        / (abs(a) ** 2 + abs(b) ** 2)[..., None]
    )


def splitter_circuit(f_ghz, delay_ns, relaxation_ns, axis, *, measure=True):
    """Two mode dilation with an environment qubit, followed by one Pauli readout.

    Keep flag 0 for interference. Port amplitudes on this branch are
    (1+z)/2 and (1-z)/2. No measured port spectrum is prepared.
    """
    z = propagation(f_ghz, delay_ns, relaxation_ns)
    if np.ndim(z) or axis not in ("X", "Y", "Z"):
        raise ValueError("Supply one frequency and a Pauli axis")
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cry(2 * np.arccos(min(1.0, abs(z))), 0, 1)
    qc.p(float(np.angle(z)), 0)
    qc.h(0)
    if axis == "Y":
        qc.sdg(0)
    if axis != "Z":
        qc.h(0)
    if measure:
        qc.measure_all()
    return qc


@dataclass(frozen=True)
class InterferenceReadout:
    value: float
    radius: float
    kept: int
    trials: int


def read_splitter(counts, *, alpha=0.01, family=1):
    """One conditional expectation and simultaneous Hoeffding shot radius.

    Fixed settings, independent shots and perfect flag classification are
    assumed. This bound excludes errors in preparation or model parameters.
    """
    m = _integer(family, "family")
    level = _real(alpha)
    if level.ndim or not 0 < level < 1 or not counts or set(counts) - {"00", "01", "10", "11"}:
        raise ValueError("Expected an error probability and two-bit outcomes")
    hist = {k: _integer(n, "count", 0) for k, n in counts.items()}
    a, b = hist.get("00", 0), hist.get("01", 0)
    if not a + b:
        raise ValueError("No accepted shots")
    return InterferenceReadout(
        (a - b) / (a + b),
        float(np.sqrt(2 * np.log(2 * m / level) / (a + b))),
        a + b,
        sum(hist.values()),
    )


def interference_scan(x, y, phase):
    """Probability at a balanced analyser with relative phase q dot d.

    x and y are estimates from the same preparation in two bases. Do not
    clip shot fluctuations. The last output dimension indexes relative phases.
    This ideal coherent analyser is not an electron scattering cross section.
    """
    x, y = np.broadcast_arrays(_real(x), _real(y))
    phi = _real(phase)
    if phi.ndim != 1:
        raise ValueError("Supply a vector of phases")
    return (1 + x[..., None] * np.cos(phi) - y[..., None] * np.sin(phi)) / 2
