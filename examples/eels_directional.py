"""Direction-sensitive charge response of a Hubbard square and a biased ring.

Everything here is Hamiltonian-generated dynamics: the circuits evolve the
model and no optical constant or measured spectrum is an input. Both signals
are odd under reversal of the flux, and the ring signal is also odd under
reversal of the bias, which is how an offset that ignores the bias is removed.
Energies are in units of the hopping and times in hbar over the hopping.
"""

import argparse
from itertools import product

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from quscope.eels.experimental import (
    circular_probe,
    directional_counts,
    site_kick_circuit,
    transverse_circuit,
    transverse_counts,
)

INTERACTION = 4.0
TIME = 3 * np.pi / 4


def square(flux, shots, rng):
    """Exact two-qubit value and a sampled four-record estimate on the square."""
    exact = 0.0
    for helicity in (1, -1):
        circuit, weight = circular_probe(
            flux, INTERACTION, TIME, helicity, measure=False
        )
        p = Statevector(circuit).probabilities([0])
        exact += helicity * weight * (p[0] - p[1])
    records = []
    for axis, angle in product("xy", (np.pi / 2, -np.pi / 2)):
        state = Statevector(
            transverse_circuit(flux, INTERACTION, TIME, 24, axis, angle, measure=False)
        )
        state.seed(rng)
        records.append(state.sample_counts(shots))
    return exact, transverse_counts(records)


def ring_ground_state(sites, flux, bias):
    """Ground state of one up and one down electron on a ring in a potential gradient."""
    theta = np.arange(sites) * 2 * np.pi / sites - 3 * np.pi / 4
    positions = np.c_[np.cos(theta), np.sin(theta)] / (2 * np.sin(np.pi / sites))
    potential = bias * positions[:, 0]
    hop = np.zeros((sites, sites), complex)
    for j in range(sites):
        hop[(j + 1) % sites, j] = -np.exp(1j * flux / sites)
    hop += hop.conj().T
    unit = np.eye(sites)
    onsite = potential[:, None] + potential[None, :] + INTERACTION * unit
    # Index [down site, up site], matching up orbitals in the low qubits.
    h = np.kron(hop, unit) + np.kron(unit, hop) + np.diag(onsite.ravel())
    energies, vectors = np.linalg.eigh(h)
    if energies[1] - energies[0] < 1e-6:
        raise ValueError("Degenerate ground state")
    state = np.zeros(4**sites, complex)
    up, down = np.meshgrid(np.arange(sites), np.arange(sites))
    state[(1 << up.ravel()) | (1 << (down.ravel() + sites))] = vectors[:, 0]
    prepare = QuantumCircuit(2 * sites)
    prepare.prepare_state(state)
    return prepare, positions, potential


def ring(flux, bias, momenta, shots, rng, *, sites=4, steps=48):
    """Sampled cosine transform of S(q) - S(-q) at one time, for every q."""
    prepare, positions, potential = ring_ground_state(sites, flux, bias)
    records = []
    for site, sign in product(range(sites), (1, -1)):
        state = Statevector(
            site_kick_circuit(
                prepare,
                potential,
                flux,
                INTERACTION,
                TIME,
                steps,
                site,
                sign,
                1,
                measure=False,
            )
        )
        state.seed(rng)
        records.append(state.sample_counts(shots))
    return directional_counts(records, positions, momenta)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--shots", type=int, default=65536)
    cli.add_argument("--seed", type=int, default=2501)
    args = cli.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    print("Hamiltonian-generated dynamics. No optical input.")
    print("Square, antisymmetric transverse response at t = 3 pi/4:")
    squares = {}
    for flux in (np.pi / 2, -np.pi / 2, 0.0):
        exact, est = square(flux, args.shots, rng)
        squares[flux] = (exact, est)
        print(
            f"  flux {flux / np.pi:+.2f} pi: exact {exact:+.4f}, sampled "
            f"{est.antisymmetric:+.4f} +/- {est.radius:.4f}, sign {est.sign:+d}"
        )

    momenta = np.pi * np.array([[1.0, 0.5], [0.5, 1.0], [1.0, 0.0]])
    print("Ring of four sites, S(q) - S(-q) at q/pi = (1, 0.5), (0.5, 1), (1, 0):")
    rings = {}
    for flux in (np.pi / 2, -np.pi / 2):
        plus, minus = (ring(flux, b, momenta, args.shots, rng) for b in (0.25, -0.25))
        rings[flux] = ((plus - minus) / 2, (plus + minus) / 2)
        print(
            f"  flux {flux / np.pi:+.2f} pi: bias-odd half difference "
            f"{np.round(rings[flux][0], 4)}, bias-even remainder {np.round(rings[flux][1], 4)}"
        )
    print(
        "Both signals change sign with the flux. The last momentum is zero by symmetry."
    )
    return squares, rings


if __name__ == "__main__":
    main()
