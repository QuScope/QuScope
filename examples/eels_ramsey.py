"""Single-qubit Ramsey readout of the ladder scan in examples/eels_ladder.py.

The rung probes are reduced classically to 15 modes per temperature. Each
pair of modes then needs one phase measurement on one qubit, shared by all
five momentum nodes, in place of a circuit on the ladder register. Counts
are simulated here with an affine readout error that the references remove.
Run from the examples folder. Takes about half a minute.
"""

import argparse
import time

import numpy as np
from eels_ladder import GRID, LENGTH, NODES, TIMES, ladder_probes, scan

from quscope.eels.experimental import (
    local_changes,
    momentum_rule,
    project_commutator,
    ramsey_audit,
    shared_ramsey,
)

SIGNAL = 2**20  # signal shots per temperature, split over the two phases
CONTROL = (5 * 2**16, 2**17, 2**16)  # reference shots at phase 0, pi and pi/2
TARGET = 98  # grid index of q = 0.98 pi, fixed before any counts


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--blocks", type=int, default=5, help="commutator iterates kept")
    cli.add_argument("--degree", type=int, default=2048, help="loss-filter degree")
    cli.add_argument("--floor", type=float, default=0.01, help="readout offset")
    cli.add_argument("--visibility", type=float, default=0.96, help="readout contrast")
    cli.add_argument("--seed", type=int, default=7)
    args = cli.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    start = time.perf_counter()
    h, probes, propagators = ladder_probes(degree=args.degree)
    prepared = time.perf_counter()
    models = [project_commutator(h, a, args.blocks) for a in probes]
    projected = time.perf_counter()
    d = h.shape[0]
    print(f"Sector dimension {d}: each probe is a {d} x {d} matrix ({d * d:,} entries)")
    print(
        f"Preparation {prepared - start:.1f} s for {probes.shape[0] * LENGTH} filtered probes "
        f"of degree {args.degree}; projection {projected - prepared:.1f} s, "
        f"{max(len(m.energies) for m in models)} retained directions of {d * d:,} entries each"
    )

    weights = np.array([m.weights(NODES) for m in models])  # [temperature, node, mode]
    rule = momentum_rule(LENGTH, GRID, weights.sum(axis=2))
    plans = [
        shared_ramsey(
            m.energies,
            weights[b],
            rule.coefficients[b],
            SIGNAL // 2,
            focus=TARGET,
            fraction=0.5,
        )
        for b, m in enumerate(models)
    ]
    times = np.asarray(TIMES)
    pairs = [len(p.gaps) for p in plans]
    settings = sum(2 * len(times) * n for n in pairs) + len(plans) * len(CONTROL)
    shots = sum(2 * len(times) * int(p.shots.sum()) for p in plans) + len(plans) * sum(
        CONTROL
    )
    print(
        f"{pairs} mode pairs x 2 phases x {len(times)} times, plus "
        f"{len(plans) * len(CONTROL)} references: {settings} one-qubit settings, {shots:,} shots"
    )

    def measure(angle, n):
        # All-zero probability of ramsey_circuit(angle) through an affine channel.
        return rng.binomial(
            n, args.floor + args.visibility * np.cos(np.asarray(angle) / 2) ** 2
        )

    hits, shifted, references = [], [], []
    for plan in plans:
        angle = np.outer(plan.gaps, times)
        hits.append(measure(angle, plan.shots[:, None]))
        shifted.append(measure(angle + np.pi, plan.shots[:, None]))
        references.append(measure([0, np.pi, np.pi / 2], CONTROL))
    references = np.array(references)

    # Controls: the pi/2 reference must sit midway, and phase pairs must agree
    # with the references in sum and contrast. A failure withholds the scan.
    fractions = references / CONTROL
    midpoint = abs(fractions[:, 2] - fractions[:, :2].mean(axis=1))
    limit = np.sqrt(
        0.5
        * np.log(8 / 0.01)
        * (1 / CONTROL[2] + 0.25 / CONTROL[0] + 0.25 / CONTROL[1])
    )
    margins = np.array(
        [
            ramsey_audit(
                p,
                times,
                hits[b],
                shifted[b],
                references[b, :2],
                CONTROL[:2],
                cutoff=None,
                alpha=0.005,
            )
            for b, p in enumerate(plans)
        ]
    )
    print(
        f"Midpoint error {midpoint.max():.4f} (limit {limit:.4f}); audit margins {margins.min():+.4f} at worst"
    )
    if np.any(midpoint > limit) or not np.all(margins >= 0):
        print("A control failed, so no change is reported.")
        return None

    change, low, high = local_changes(
        *plans,
        *hits,
        references[:, :2],
        CONTROL[:2],
        shifted_hits=shifted,
        tolerance=0.005,
    )
    # Two references: the 15-mode model itself, and the full ladder contraction.
    # The interval covers shot noise and readout calibration. It does not cover
    # the truncation of the projection, which the first printed line measures.
    reduced = []
    for m in models:
        w = m.weights(GRID)
        reduced.append(
            abs(w @ np.exp(-1j * np.outer(m.energies, times)) / w.sum(1, keepdims=True))
            ** 2
        )
    reduced = reduced[1] - reduced[0]
    _, full = scan(probes, propagators, GRID)
    full = full[1] - full[0]
    print(
        f"Reduced model against the full ladder: largest difference {abs(reduced - full).max():.4f}"
    )
    print(
        f"Sampled change against the full ladder: largest error {abs(change - full).max():.4f}"
    )
    print(
        f"Reference inside the interval at {np.mean((low <= full) & (full <= high)):.0%} of grid points"
    )
    for t, name in enumerate(("early", "late")):
        print(
            f"q = 0.98 pi, {name}: {100 * change[TARGET, t]:+.3f} points in "
            f"[{100 * low[TARGET, t]:+.3f}, {100 * high[TARGET, t]:+.3f}], "
            f"full ladder {100 * full[TARGET, t]:+.3f}"
        )
    return change, low, high, reduced, full


if __name__ == "__main__":
    main()
