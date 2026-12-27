"""Warm and cold momentum scans of a three-rung Hubbard ladder from five nodes.

The probe weights and return probabilities come from the Hamiltonian. Counts
are drawn at five momenta, the rule fills in 101, and the result is compared
with a direct contraction at every one of the 101 momenta. Energies are in
units of the leg hopping and hbar = 1. Takes about half a minute.
"""

import argparse

import numpy as np

from quscope.eels.experimental import (
    HubbardLadder,
    LossBand,
    density_probe,
    momentum_rule,
    thermal_root,
)

LENGTH = 3
BETAS = (1.0, 4.0)  # warm, cold
TIMES = (np.pi / 4, 3 * np.pi / 4)
BAND = (0.45, 4.45, 0.25)
GRID = np.linspace(0, np.pi, 101)
NODES = GRID[::25]
SHOTS = 262144


def ladder_probes(per_spin=2, interaction=4.0, *, degree=2048, steps=64):
    """Filtered rung-density probes [temperature, rung, D, D] and two propagators."""
    model = HubbardLadder(LENGTH, per_spin, interaction)
    h = model.matrix()
    first = np.linalg.matrix_power(model.sector_step(TIMES[0] / steps), steps)
    band = LossBand(*BAND)
    probes = []
    for beta in BETAS:
        root = thermal_root(h, beta)
        rows = []
        for rung in range(LENGTH):
            local = model.occupation[:, rung] - model.occupation[:, rung + LENGTH]
            density = (local[:, None] + local).ravel()
            a, weight = density_probe(
                h, root, density, band=band, beta=beta, degree=degree
            )
            rows.append(a * np.sqrt(weight))
        probes.append(np.stack(rows))
    return h, np.stack(probes), (first, first @ first @ first)


def scan(probes, propagators, angles):
    """Probe weights [temperature, q] and returns [temperature, q, time]."""
    phase = np.exp(1j * np.outer(angles, np.arange(LENGTH)))
    weights, returns = [], []
    for a in probes:
        flat = a.reshape(LENGTH, -1)
        w = np.sum((phase.conj() @ (flat @ flat.T)) * phase, axis=1).real
        rows = []
        for u in propagators:
            kernel = flat @ (u @ a @ u.conj().T).reshape(LENGTH, -1).T
            # A symmetric kernel is what makes the return even in q.
            np.testing.assert_allclose(kernel, kernel.T, atol=5e-11, rtol=0)
            rows.append(abs(np.sum((phase.conj() @ kernel) * phase, axis=1) / w) ** 2)
        weights.append(w)
        returns.append(np.stack(rows, axis=1))
    return np.stack(weights), np.stack(returns)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--per-spin", type=int, default=2)
    cli.add_argument("--interaction", type=float, default=4.0)
    cli.add_argument("--degree", type=int, default=2048, help="loss-filter degree")
    cli.add_argument("--shots", type=int, default=SHOTS)
    cli.add_argument("--seed", type=int, default=24122408)
    args = cli.parse_args(argv)

    _, probes, propagators = ladder_probes(
        args.per_spin, args.interaction, degree=args.degree
    )
    weights, returns = scan(probes, propagators, NODES)
    hits = np.random.default_rng(args.seed).binomial(args.shots, returns)
    rule = momentum_rule(LENGTH, GRID, weights)
    result = rule.estimate(hits, args.shots, alpha=0.01, families=3, tolerance=0.005)

    # Reference: contract the same probes at all 101 momenta, no interpolation.
    _, direct = scan(probes, propagators, GRID)
    truth = direct[1] - direct[0]
    print(
        f"Interpolation error without shot noise {abs(rule.interpolate(returns) - direct).max():.1e}"
    )
    print(
        f"Largest sampled error in the cold minus warm change {abs(result.changes - truth).max():.4f}"
    )
    print(f"Largest radius {result.radii.max():.4f} plus tolerance 0.005")
    k = 98
    for t, name in enumerate(("early", "late")):
        print(
            f"q = 0.98 pi, {name}: {100 * result.changes[k, t]:+.5f} points "
            f"(reference {100 * truth[k, t]:+.5f}), call {result.calls[k, t]:+d}"
        )
    crossing = np.flatnonzero(result.crossing)
    print(f"{len(crossing)} of 101 momenta change sign between the two times", end="")
    print(f", q/pi from {GRID[crossing[0]] / np.pi:.2f}" if len(crossing) else "")
    return result, truth


if __name__ == "__main__":
    main()
