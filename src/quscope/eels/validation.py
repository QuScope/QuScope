"""Small-system controls for separating preparation, evolution and sampling errors."""

import numpy as np
from qiskit.quantum_info import Operator
from scipy.sparse.linalg import eigsh, expm_multiply

from .instrument import HBAR_EV_FS, gaussian_lines


def lehmann(model, energy_ev, energy_resolution):
    """Positive-loss, connected charge S_ij(E) [site, site, eV grid] at zero temperature."""
    if model.sites > 6:
        raise ValueError("Dense Lehmann sums support at most six sites")
    _, occ, h = model.sector()
    levels, vectors = np.linalg.eigh(h.toarray())
    amplitudes = (occ.sum(axis=1).T * vectors[:, 0]) @ vectors[:, 1:]
    lines = gaussian_lines(energy_ev, levels[1:] - levels[0], energy_resolution)
    return np.einsum("ia,ja,ea->ije", amplitudes, amplitudes, lines, optimize=True)


def reference_signal(plan, preparation, evolution):
    """Propagate both kick signs in the sector with exact or circuit evolution."""
    model, times_fs = plan.model, plan.times_fs
    n = model.sites
    if evolution not in ("exact", "trotter"):
        raise ValueError("evolution must be 'exact' or 'trotter'")
    if evolution == "trotter" and n > 4:
        raise ValueError("Dense circuit controls support at most four sites")
    basis, occ, h = model.sector()
    if preparation == "ground":
        _, vectors = eigsh(
            h, k=1, which="SA", v0=np.random.default_rng(0).normal(size=len(basis))
        )
        initial = vectors[:, 0]
    elif preparation == "dimers":
        pair = model.dimer_state()
        initial = np.prod(
            [pair[(basis >> shift) & 15] for shift in range(0, 2 * n, 4)], axis=0
        )
    else:
        raise ValueError("preparation must be 'ground' or 'dimers'")
    # Match the physical source wires even if product splitting breaks spin symmetry.
    sites = np.array(plan.sources)
    count = len(sites)
    kicked = initial[:, None] * np.exp(-0.5j * np.pi * occ[:, sites % 2, sites])
    states = np.hstack([kicked, kicked.conj()])
    signal = np.empty((2, n, n, len(times_fs)))
    generator = -1j * (times_fs[1] / HBAR_EV_FS) * h
    if evolution == "trotter":
        step = Operator(plan.step()).data[np.ix_(basis, basis)]
        interval = np.linalg.matrix_power(step, plan.substeps)
    for k in range(len(times_fs)):
        if k:
            states = (
                expm_multiply(generator, states)
                if evolution == "exact"
                else interval @ states
            )
        diff = np.abs(states[:, :count]) ** 2 - np.abs(states[:, count:]) ** 2
        signal[:, :, :count, k] = (occ.reshape(len(basis), -1).T @ diff).reshape(
            2, n, count
        ) / 2
    signal[:, :, 1:count:2] = signal[::-1, :, 1:count:2].copy()
    if plan.reflect:
        signal[:, :, count:] = signal[:, ::-1, count - 1 :: -1]
    return signal
