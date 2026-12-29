"""
Quantum Electron Diffraction Pattern Simulation
================================================

Three diffraction modes, backed by quantum circuits (Qiskit Statevector /
DiagonalGate / QFT) where feasible:

  SAED    — Selected-Area Electron Diffraction
              Engine: Bloch wave (dynamical) OR WPOA quantum circuit
  CBED    — Convergent-Beam Electron Diffraction
              Engine: focused probe × Bloch wave exit wave
  WPOA    — Weak Phase Object Approximation
              Engine: single quantum DiagonalGate circuit

Each function returns a dict with 'pattern', 'log_pattern', 'psi_exit'
(where applicable), 'KX', 'KY' and 'metrics'.

Nano-beam diffraction, Kikuchi and EBSD patterns were removed in 0.4.0.

References
----------
- Williams & Carter (2009). Transmission Electron Microscopy.
- Kirkland (2010). Advanced Computing in Electron Microscopy.
- Ophus (2023). 4D-STEM diffraction. arXiv:2301.00345.
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Statevector

from quscope.quantum_ctem.quantum_ctem_circuit import (
    relativistic_wavelength,
    interaction_constant,
)
from quscope.quantum_ctem.quantum_bloch_wave import (
    ClassicalBlochWave,
    BlochWaveExitWave,
)


# ── k-space helpers ───────────────────────────────────────────────────────────

def _k_grid_shifted(N: int, pixel_size: float) -> Tuple[np.ndarray, np.ndarray]:
    freq = np.fft.fftshift(np.fft.fftfreq(N, d=pixel_size))
    return np.meshgrid(freq, freq, indexing="ij")


def _diffraction_pattern(psi: np.ndarray) -> np.ndarray:
    """|FFT(ψ)|² in shifted k-space."""
    return np.abs(np.fft.fftshift(np.fft.fft2(psi))) ** 2


def _focused_probe(
    N: int,
    pixel_size: float,
    wavelength: float,
    convergence_mrad: float,
    defocus: float = 0.0,
    cs_mm: float = 0.0,
    position: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Focused probe in real space, optionally shifted to (ix, iy)."""
    freq = np.fft.fftfreq(N, d=pixel_size)
    KX, KY = np.meshgrid(freq, freq, indexing="ij")
    K = np.sqrt(KX ** 2 + KY ** 2)
    k_c = convergence_mrad * 1e-3 / wavelength
    A = (K <= k_c).astype(float)
    k2 = KX ** 2 + KY ** 2
    chi = np.pi * wavelength * defocus * k2
    if cs_mm:
        chi += 0.5 * np.pi * wavelength ** 3 * (cs_mm * 1e7) * k2 ** 2
    probe_k = A * np.exp(-1j * chi)
    probe_r = np.fft.ifft2(probe_k)
    probe_r /= np.sqrt(np.sum(np.abs(probe_r) ** 2) + 1e-20)
    if position is not None:
        ix, iy = position
        probe_r = np.roll(np.roll(probe_r, ix - N // 2, axis=0), iy - N // 2, axis=1)
    return probe_r


def _quantum_exit_wave(
    V: np.ndarray,
    sigma: float,
    incident: np.ndarray,
    max_qubits: int = 14,
) -> np.ndarray:
    """
    Quantum exit wave via a single DiagonalGate circuit (WPOA).

    For n_q ≤ max_qubits runs Statevector; otherwise falls back to numpy.
    |ψ_exit⟩ = exp(iσV) |ψ_inc⟩
    """
    N = V.shape[0]
    n_q = 2 * int(np.log2(N))
    if n_q <= max_qubits:
        psi = incident.flatten()
        norm = np.linalg.norm(psi)
        if norm < 1e-20:
            psi = np.ones(N * N, dtype=complex) / N
        else:
            psi = psi / norm
        qc = QuantumCircuit(n_q, name="WPOA_ExitWave")
        qc.initialize(psi.tolist(), range(n_q))
        grating = np.exp(1j * sigma * V).flatten()
        qc.append(DiagonalGate(grating.tolist()), range(n_q))
        sv = Statevector.from_instruction(qc)
        return sv.data.reshape(N, N)
    else:
        return incident * np.exp(1j * sigma * V)


# ── 1. SAED — Selected-Area Electron Diffraction ────────────────────────────

def simulate_saed(
    V: np.ndarray,
    pixel_size: float,
    voltage: float,
    cbw: Optional[ClassicalBlochWave] = None,
    thickness: float = 50.0,
    aperture_radius_ang: Optional[float] = None,
    collection_mrad: float = 150.0,
    use_bloch_wave: bool = True,
) -> Dict:
    """
    Selected-Area Electron Diffraction (SAED).

    Engine:
      use_bloch_wave=True  → dynamical Bloch wave exit wave (most accurate)
      use_bloch_wave=False → WPOA quantum circuit (valid for thin samples)

    Parameters
    ----------
    aperture_radius_ang : SA aperture radius in Å (None uses 45% of field)
    collection_mrad     : detector half-angle in mrad
    """
    N = V.shape[0]
    lam = relativistic_wavelength(voltage)
    sigma = interaction_constant(voltage, lam)
    KX, KY = _k_grid_shifted(N, pixel_size)
    K = np.sqrt(KX ** 2 + KY ** 2)

    if use_bloch_wave and cbw is not None:
        bw_ew = BlochWaveExitWave(cbw, grid_size=N, pixel_size=pixel_size)
        psi_exit = bw_ew.exit_wave(thickness)
        method = f"Bloch wave (dynamical, t={thickness:.0f} Å)"
        fully_quantum = False  # Bloch wave is classical + QPE uses classical fallback
    else:
        psi_inc  = np.ones((N, N), dtype=complex) / N
        psi_exit = _quantum_exit_wave(V, sigma, psi_inc)
        method = "WPOA quantum circuit (DiagonalGate)"
        fully_quantum = 2 * int(np.log2(N)) <= 14

    # SA aperture mask in real space
    r_px = (aperture_radius_ang / pixel_size) if aperture_radius_ang else N * 0.45
    cx, cy = N // 2, N // 2
    xs = np.arange(N)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    psi_sel = psi_exit * (R <= r_px).astype(float)

    I = _diffraction_pattern(psi_sel)
    k_coll = collection_mrad * 1e-3 / lam
    I[K > k_coll] = 0.0

    return {
        "pattern":      I,
        "log_pattern":  np.log10(1.0 + I / (I.max() + 1e-20) * 1e4),
        "psi_exit":     psi_exit,
        "KX": KX, "KY": KY,
        "k_extent":     float(KX.max()),
        "pixel_size":   pixel_size,
        "wavelength":   lam,
        "voltage":      voltage,
        "thickness":    thickness,
        "method":       method,
        "mode":         "SAED",
        "metrics": {"fully_quantum": fully_quantum, "approach": method},
    }


# ── 2. CBED — Convergent-Beam Electron Diffraction ───────────────────────────

def simulate_cbed(
    V: np.ndarray,
    pixel_size: float,
    voltage: float,
    cbw: Optional[ClassicalBlochWave] = None,
    thickness: float = 50.0,
    convergence_mrad: float = 10.0,
    defocus: float = 0.0,
    cs_mm: float = 0.0,
    probe_pos_frac: Tuple[float, float] = (0.5, 0.5),
    use_bloch_wave: bool = True,
) -> Dict:
    """
    Convergent-Beam Electron Diffraction (CBED).

    .. deprecated:: 0.5
        The probe is multiplied in twice, so the patterns are wrong.
        Use ``quscope.diffraction.simulate_cbed``.

    Engine: focused probe × Bloch wave sample exit wave (most accurate),
    or focused probe × WPOA quantum exit wave.
    """
    N = V.shape[0]
    lam = relativistic_wavelength(voltage)
    sigma = interaction_constant(voltage, lam)
    warnings.warn("quantum_diffracton.simulate_cbed applies the probe twice and gives wrong "
                  "patterns; use quscope.diffraction.simulate_cbed", DeprecationWarning,
                  stacklevel=2,
                 )
    ix = int(probe_pos_frac[0] * N)
    iy = int(probe_pos_frac[1] * N)

    probe = _focused_probe(N, pixel_size, lam, convergence_mrad,
                           defocus, cs_mm, position=(ix, iy))

    if use_bloch_wave and cbw is not None:
        bw_ew = BlochWaveExitWave(cbw, grid_size=N, pixel_size=pixel_size)
        psi_sample = bw_ew.exit_wave(thickness)
        method = f"Bloch wave (t={thickness:.0f} Å, α={convergence_mrad:.0f} mrad)"
        fully_quantum = False
    else:
        psi_inc  = probe.copy()
        psi_sample = _quantum_exit_wave(V, sigma, psi_inc)
        method = f"WPOA quantum circuit (α={convergence_mrad:.0f} mrad)"
        fully_quantum = 2 * int(np.log2(N)) <= 14

    psi_exit = probe * psi_sample
    I = _diffraction_pattern(psi_exit)
    I /= I.max() + 1e-20
    KX, KY = _k_grid_shifted(N, pixel_size)

    return {
        "pattern":          I,
        "log_pattern":      np.log10(1.0 + I * 1e4),
        "psi_exit":         psi_exit,
        "KX": KX, "KY": KY,
        "k_extent":         float(KX.max()),
        "pixel_size":       pixel_size,
        "wavelength":       lam,
        "convergence_mrad": convergence_mrad,
        "probe_position":   (ix, iy),
        "voltage":          voltage,
        "thickness":        thickness,
        "method":           method,
        "mode":             "CBED",
        "metrics": {"fully_quantum": fully_quantum, "approach": method},
    }


# ── 3. WPOA — Weak Phase Object Approximation ─────────────────────────────────

def simulate_wpoa(
    V: np.ndarray,
    pixel_size: float,
    voltage: float,
    collection_mrad: float = 150.0,
) -> Dict:
    """
    Weak Phase Object Approximation diffraction.

    Single quantum DiagonalGate circuit:
        |ψ_exit⟩ = exp(iσV)|ψ_inc⟩

    Valid for thin (< ~5 nm), light-element samples.
    Always fully quantum for N ≤ 128 (n_q ≤ 14).
    """
    N = V.shape[0]
    lam = relativistic_wavelength(voltage)
    sigma = interaction_constant(voltage, lam)

    psi_inc  = np.ones((N, N), dtype=complex) / N
    psi_exit = _quantum_exit_wave(V, sigma, psi_inc)

    I = _diffraction_pattern(psi_exit)
    KX, KY = _k_grid_shifted(N, pixel_size)
    K = np.sqrt(KX ** 2 + KY ** 2)
    k_coll = collection_mrad * 1e-3 / lam
    I[K > k_coll] = 0.0

    n_q = 2 * int(np.log2(N))
    fully_quantum = n_q <= 14

    return {
        "pattern":       I,
        "log_pattern":   np.log10(1.0 + I / (I.max() + 1e-20) * 1e4),
        "psi_exit":      psi_exit,
        "phase":         np.angle(psi_exit),
        "amplitude":     np.abs(psi_exit),
        "KX": KX, "KY": KY,
        "k_extent":      float(KX.max()),
        "pixel_size":    pixel_size,
        "wavelength":    lam,
        "voltage":       voltage,
        "method":         "WPOA quantum circuit (DiagonalGate)",
        "mode":           "WPOA",
        "metrics": {"fully_quantum": fully_quantum, "approach": "WPOA"},
    }
