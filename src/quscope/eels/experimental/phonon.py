"""Reuse time traces for an energy shift on a subspace of modes."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from .dispersion import HBAR_EV_FS, BrightState, _integer, _positive, _vector


def valley_phonons(bright_ev, valley_ev, phonon_ev, coupling_ev, cutoff):
    """Zero-temperature test Hamiltonian with two phonons of momentum ±K.

    Work at fixed total momentum with 3K a reciprocal vector. In the state
    (n_plus,n_minus), the exciton momentum relative to the probe is
    (n_minus-n_plus)*K. A shift of the zone-centre valley acts on all
    configurations with n_minus = n_plus mod 3. The coupling for each
    direction is g/sqrt(2), so the first symmetric satellite couples by g.

    Returns (Hamiltonian in eV, shifted indices, occupation pairs). This
    finite model omits other modes, momentum dependence of g and temperature.
    The bare off-centre exciton energy excludes the phonon energy.
    """
    cutoff = _integer(cutoff, "cutoff", 0)
    if not np.isfinite([bright_ev, valley_ev, coupling_ev]).all():
        raise ValueError("Energies and coupling must be finite")
    _positive(phonon_ev, "phonon_ev")
    states = [(j, n - j) for n in range(cutoff + 1) for j in range(n + 1)]
    position = {state: i for i, state in enumerate(states)}
    h = np.zeros((len(states), len(states)))
    modes = []
    for i, (a, b) in enumerate(states):
        central = (a - b) % 3 == 0
        if central:
            modes.append(i)
        h[i, i] = (bright_ev if central else valley_ev) + (a + b) * phonon_ev
        if a + b < cutoff:
            for target, n in [((a + 1, b), a), ((a, b + 1), b)]:
                j = position[target]
                h[j, i] = h[i, j] = coupling_ev * np.sqrt((n + 1) / 2)
    return h, tuple(modes), tuple(states)


def _subspace(model, modes, shift_ev):
    ids = [_integer(i, "mode", 0) for i in modes]
    if not ids or len(set(ids)) != len(ids) or max(ids) >= len(model.matrix_ev):
        raise ValueError("Expected distinct in-range mode indices")
    h = model.matrix_ev.copy()
    h[ids, ids] += shift_ev
    return ids, BrightState(h, model.dt_fs, model.reference_ev).step()


def projected_circuit(
    model, modes, source, steps, part="real", *, shift_ev=0.0, measure=True
):
    """One column of a projected propagator using joint X (or Y) readout.

    Source is a wire index in modes. Measured bit k in little-endian order
    corresponds to modes[k]. Each circuit measures all the destination modes.
    """
    ids, step = _subspace(model, modes, shift_ev)
    if _integer(source, "source", 0) not in ids or part not in ("real", "imag"):
        raise ValueError("Use a source in modes and part 'real' or 'imag'")
    qc = QuantumCircuit(step.num_qubits, len(ids) if measure else 0)
    qc.h(source)
    for _ in range(_integer(steps, "steps", 0)):
        qc.compose(step, inplace=True)
    if part == "imag":
        qc.sdg(ids)
    qc.h(ids)
    if measure:
        qc.measure(ids, range(len(ids)))
    return qc


def projected_statevector(model, modes, steps, *, shift_ev=0.0):
    """Ideal circuit record [time,destination,source] for small examples."""
    ids, step = _subspace(model, modes, shift_ev)
    steps = _integer(steps, "steps")
    c = np.zeros((steps + 1, len(ids), len(ids)), complex)
    c[0] = np.eye(len(ids))
    for j, wire in enumerate(ids):
        qc = QuantumCircuit(step.num_qubits)
        qc.h(wire)
        state = Statevector.from_instruction(qc)
        for n in range(1, steps + 1):
            state = state.evolve(step)
            c[n, :, j] = (
                2 * state.data[0].conjugate() * state.data[[1 << i for i in ids]]
            )
    return c


def projected_from_counts(counts):
    """Read [positive time][source column][X,Y] joint count dictionaries.

    Returns the time record including the identity and the covariance of each
    mean in [positive time,source,quadrature,destination,destination] order.
    Counts for different sources, quadratures and times are assumed independent.
    """
    if len(counts) == 0 or len(counts[0]) == 0:
        raise ValueError("Expected at least one time and mode")
    r = len(counts[0])
    c = np.zeros((len(counts) + 1, r, r), complex)
    c[0] = np.eye(r)
    cov = np.zeros((len(counts), r, 2, r, r))
    for t, sources in enumerate(counts):
        if len(sources) != r:
            raise ValueError("Expected every source at every time")
        for j, pair in enumerate(sources):
            if len(pair) != 2:
                raise ValueError("Missing quadrature")
            for a, d in enumerate(pair):
                if not d or any(len(k) != r or set(k) - {"0", "1"} for k in d):
                    raise ValueError("Expected one bit per mode")
                w = np.array([_integer(v, "count", 0) for v in d.values()], float)
                n = w.sum()
                if n < 2:
                    raise ValueError("Need at least two shots per setting")
                signs = np.array([[1 - 2 * int(b) for b in k[::-1]] for k in d])
                mean = w @ signs / n
                c[t + 1, :, j] += (1j**a) * mean
                centered = signs - mean
                cov[t, j, a] = (centered.T * w) @ centered / (n * (n - 1))
    return c, cov


def shifted_blocks(record, delta_ev, dt_fs):
    """Projected propagators for a common energy shift on all measured modes.

    Input axes are [time,destination,source] without damping. Output prepends
    a shift axis. For r shifted modes and N times the classical cost is
    O(len(delta_ev) N² r³). Each target assumes identical dynamics outside
    the selected subspace. Do not substitute independently varying shifts.
    """
    c = np.asarray(record, complex)
    if (
        c.ndim != 3
        or c.shape[0] < 2
        or not c.shape[1]
        or c.shape[1] != c.shape[2]
        or not np.isfinite(c).all()
        or not np.array_equal(c[0], np.eye(c.shape[1]))
    ):
        raise ValueError(
            "Expected a finite time series of square matrices starting at I"
        )
    delta = _vector(delta_ev, "delta_ev")
    eta = np.expm1(-1j * delta * _positive(dt_fs, "dt_fs") / HBAR_EV_FS)
    result = np.empty((len(delta), *c.shape), complex)
    result[:, 0] = c[0]
    for n in range(1, len(c)):
        conv = np.einsum("tij,qtjk->qik", c[n:0:-1], result[:, :n])
        result[:, n] = c[n] + eta[:, None, None] * conv
    if not np.isfinite(result).all():
        raise FloatingPointError(
            "Unstable projection. Use closer shifts or more shots."
        )
    return result
