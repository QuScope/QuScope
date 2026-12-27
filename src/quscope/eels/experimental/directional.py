"""Phase-sensitive charge response from a square or site-resolved ring.

The two-qubit shortcut needs a uniform square with one electron of each
spin in the symmetric ground state. The site estimator works at general
filling with identical dynamics and equal populations for the two spins.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate

from .cross_response import _ground, _real
from .dispersion import _integer


def circular_probe(flux, interaction, time, helicity, *, measure=True):
    """Return a two-qubit circuit and the squared norm of the circular kick.

    Obtain the real correlation as norm times the expectation of Z on bit 0.
    Use the difference between helicities +1 and -1. One ancilla controls
    the two-state orbit Hamiltonian. Input energies and clock as in
    transverse_circuit. The ground state comes from the position Hamiltonian.
    """
    flux = _real(flux, "flux")
    interaction = _real(interaction, "interaction")
    time = _real(time, "time")
    if time < 0 or isinstance(helicity, bool) or helicity not in (-1, 1):
        raise ValueError("Expected nonnegative time and helicity +1 or -1")
    g = _ground(flux, interaction).reshape(4, 4)
    order = np.array([0, 1, 3, 2])
    rotated = g[np.ix_(order, order)]
    if np.max(abs(g.imag)) > 1e-10 or not np.allclose(
        rotated, np.roll(rotated, (1, 1), (0, 1)), atol=1e-10, rtol=0
    ):
        raise ValueError("Need a real, rotationally invariant ground state")
    # Normalized orbit sums for doubly occupied, adjacent and opposite pairs.
    d, a, o = np.sqrt([4, 8, 4]) * g[0, [0, 1, 3]].real
    energy = interaction * d * d - 4 * np.sqrt(2) * np.cos(flux / 4) * a * (d + o)
    weight = d * d + a * a / 2
    # The opposite pair has zero dipole. The remaining orbit hopping
    # becomes real in a bond-centred angular momentum convention.
    coupling = -2 * np.sqrt(2) * np.cos(flux / 4 - helicity * np.pi / 4)
    radius = np.hypot(coupling, interaction / 2)
    axis = np.arctan2(coupling, interaction / 2)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.ry(2 * np.arctan2(a / np.sqrt(2), d) - axis, 1)
    qc.crz(2 * radius * time, 0, 1)
    qc.p((energy - interaction / 2) * time, 0)
    qc.h(0)
    if measure:
        qc.measure_all()
    return qc, float(weight)


def directional_weights(positions, momenta):
    """Linear map from response[detector,source] to S(q) - S(-q) cosine sums.

    Coordinates and wavevectors are real matrices of equal spatial dimension.
    Density normalization is 1/sqrt(L). Outputs have shape [q, detector, source].
    A single set of source kicks supplies every momentum and both directions.
    """
    r, q = np.asarray(positions), np.asarray(momenta)
    for data in (r, q):
        if (
            data.ndim != 2
            or not data.size
            or data.dtype.kind not in "iuf"
            or not np.isfinite(data).all()
        ):
            raise ValueError("Use finite real coordinate and momentum matrices")
    if q.shape[1] != r.shape[1]:
        raise ValueError("Incompatible coordinate dimensions")
    phase = q.astype(float) @ r.T
    return np.sin(phase[:, :, None] - phase[:, None, :]) / len(r)


def directional_counts(records, positions, momenta):
    """Combine single-spin +/- pi/2 occupation kicks without postselection.

    Supply two count dictionaries per source in (+,-) order, sources in
    site order. Low bits hold up orbitals. Each shot contributes all sites.
    The one-spin identity assumes a spin-symmetric initial state and dynamics.
    """
    weights = directional_weights(positions, momenta)
    n = weights.shape[1]
    if len(records) != 2 * n:
        raise ValueError("Supply a pair of records per site")
    response = np.zeros((n, n))
    for j, counts in enumerate(records):
        if not counts:
            raise ValueError("Empty record")
        total = 0
        raw = np.zeros(n)
        for word, count in counts.items():
            if not isinstance(word, str) or len(word) != 2 * n or set(word) - set("01"):
                raise ValueError("Expected two spin registers of binary digits")
            count = _integer(count, "count", 0)
            total += count
            raw += count * np.array(list(word[::-1]), float).reshape(2, n).sum(0)
        if not total:
            raise ValueError("Zero shots in source record")
        response[:, j // 2] += (-1) ** j * raw / total
    return np.einsum("qij,ij->q", weights, response)


def site_kick_circuit(
    initial, potential, flux, interaction, time, steps, source, sign, per_spin, *, measure=True
):
    """Apply an up-spin kick on a fixed-sector, even Hubbard ring and evolve.

    The state preparation circuit must produce per_spin particles of each
    species, with all up sites first in qubit order. The wrap bond uses the
    corresponding fixed fermionic parity. Input is an equilibrium state
    under the *same* potential when interpreting a spectral response.
    """
    v = np.asarray(potential)
    if v.ndim != 1 or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("Expected a finite on-site potential vector")
    n = len(v)
    if n < 4 or n % 2 or initial.num_qubits != 2 * n or initial.num_clbits:
        raise ValueError("Use an even ring and two equal unmeasured spin registers")
    steps = _integer(steps, "steps")
    per_spin = _integer(per_spin, "per_spin")
    source = _integer(source, "source", 0)
    dt = _real(time, "time") / steps
    phase = _real(flux, "flux") / n
    u = _real(interaction, "interaction")
    if dt < 0 or per_spin >= n or source >= n or isinstance(sign, bool) or sign not in (-1, 1):
        raise ValueError("Invalid sector, clock, site or kick sign")
    qc = initial.copy()
    qc.p(-sign * np.pi / 2, source)

    def diagonal(duration):
        for i, value in enumerate(v):
            qc.p(-duration * float(value), [i, i + n])
            qc.cp(-duration * u, i, i + n)

    def links(start, duration):
        for i in range(start, n, 2):
            parity = (-1) ** (per_spin - 1) if i == n - 1 else 1
            for offset in (0, n):
                qc.append(
                    XXPlusYYGate(-2 * duration * parity, phase), [i + offset, (i + 1) % n + offset]
                )

    diagonal(dt / 2)
    for k in range(steps):
        links(0, dt / 2)
        links(1, dt)
        links(0, dt / 2)
        diagonal(dt * (0.5 if k + 1 == steps else 1))
    if measure:
        qc.measure_all()
    return qc
