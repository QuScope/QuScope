"""Directional loss of a 12-site kagome star with a magnetic flux per triangle.

Hamiltonian-generated dynamics: a Slater determinant, an interaction ramp and
local kicks. No optical constant or measured spectrum is an input. The script
reverses the flux, compares a band area at two broadenings, checks the
randomized strip estimator against the same response, and ends with a clearly
separate, illustrative step that turns the cluster response into the optical
input of a surface-loss formula. Hopping, bond length and hbar are one.
Columns are exact statevector occupations. Takes about a minute.
"""

import argparse

import numpy as np
from qiskit.quantum_info import Statevector

from quscope.eels.experimental import (
    StripDrive,
    circular_response,
    directional_bands,
    effective_hall,
    side_probes,
    star_strip,
    strip_plan,
    surface_losses,
)
from quscope.eels.experimental.kagome import band_allocation

FLUX = np.pi / 4
REPULSION = 2.5
PARTICLES = 4
BANDS = [[0.9, 1.1], [1.4, 1.8]]
MOMENTA = np.array([0.4, 1.2])
BITS = (np.arange(4096)[:, None] >> np.arange(12)) & 1


def occupations(drive, sources, samples, *, draw=None):
    """Mean occupations [time, source, sign, site] after a signed kick.

    drive.circuit(source, sign, 2 * t) is the circuit behind each entry. The
    state is advanced two steps at a time instead of rebuilding that circuit.
    draw(t, j, s, probabilities) may take samples at each setting.
    """
    base = Statevector(drive.prepare()).data
    step = drive.evolution(2)
    out = np.zeros((samples, len(sources), 2, 12))
    for j, source in enumerate(sources):
        for s, sign in enumerate((1, -1)):
            state = Statevector(base * np.exp(-0.5j * np.pi * sign * BITS[:, source]))
            for t in range(samples):
                p = abs(state.data) ** 2
                out[t, j, s] = p @ BITS
                if draw is not None:
                    draw(t, j, s, p)
                if t + 1 < samples:
                    state = state.evolve(step)
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--samples", type=int, default=121, help="clock samples spaced by 0.2"
    )
    cli.add_argument(
        "--budget", type=int, default=16_000_000, help="shots for each scan"
    )
    cli.add_argument("--seed", type=int, default=122605)
    args = cli.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    times = 0.2 * np.arange(args.samples)
    probes = side_probes(MOMENTA)
    strip = star_strip(0)
    plan = strip_plan(strip, MOMENTA[1], times, BANDS[0], 0.16, PARTICLES)
    schedule = plan.schedule(args.budget, rng)
    ones = np.zeros((*schedule.shape, 12), dtype=np.int64)

    def draw(t, j, s, p):
        if schedule[t, j, s]:
            ones[t, j, s] = rng.multinomial(schedule[t, j, s], p / p.sum()) @ BITS

    print("Hamiltonian-generated dynamics. No optical input.")
    results = {}
    for flux in (FLUX, -FLUX):
        drive = StripDrive(strip, flux, REPULSION, PARTICLES)
        forward = flux > 0
        # All sources for the strip plan once; the star needs only sites 0 and 6.
        sources = plan.sources if forward else (0, 6)
        occ = occupations(drive, sources, args.samples, draw=draw if forward else None)
        columns = (occ[:, :, 0] - occ[:, :, 1]) / 2
        if forward:
            strip_columns = columns
            columns = columns[:, [plan.sources.index(0), plan.sources.index(6)]]
        shots = band_allocation(
            probes, times, BANDS, 0.16, args.budget, particles=PARTICLES
        )
        narrow = directional_bands(
            columns, shots, probes, times, BANDS, 0.16, particles=PARTICLES
        )
        broad = directional_bands(
            columns, shots, probes, times, BANDS, 0.32, particles=PARTICLES
        )
        results[flux] = (narrow, broad, columns)
        print(
            f"Flux {flux / np.pi:+.2f} pi, forward minus backward band areas [q, band]:"
        )
        print(f"  width 0.16: {np.round(narrow.difference, 4).tolist()}")
        print(f"  width 0.32: {np.round(broad.difference, 4).tolist()}")
        print(
            f"  radius at width 0.16 for {args.budget:,} ideal shots: "
            f"{np.round(narrow.radius, 4).tolist()}"
        )

    narrow, broad, columns = results[FLUX]
    reversed_ok = np.allclose(
        narrow.difference, -results[-FLUX][0].difference, atol=1e-9
    )
    print(f"Every area changes sign with the flux: {reversed_ok}")
    kept = broad.difference / narrow.difference
    print(
        "Doubling the broadening keeps "
        f"{np.round(100 * kept).astype(int).tolist()} percent of each area. The difference "
        "is weight the wider line shape carries across the band edges."
    )

    expected = plan.expected(strip_columns)
    estimate = plan.estimate(schedule, ones)
    print(
        f"Strip plan at q = {MOMENTA[1]}, band {BANDS[0]}: expected {expected:+.5f}, "
        f"band-area routine {narrow.difference[1, 0]:+.5f}, randomized estimate "
        f"{estimate:+.5f} +/- {plan.radius(args.budget, alpha=0.005):.5f} "
        f"from {args.budget:,} sampled shots"
    )

    # Separate step: an optical-input prediction built on the cluster response.
    energies = np.linspace(0.6, 2.0, 141)
    print(
        "Illustrative embedding (optical-input formula, externally chosen screening scale):"
    )
    signs = {}
    for flux in (FLUX, -FLUX):
        response = circular_response(results[flux][2], times, energies, 0.16)
        eps, g, valid = effective_hall(response, scale=0.5)
        forward, backward = surface_losses(eps[valid], g[valid])
        signs[flux] = np.sign(forward - backward)
        k = np.argmax(abs(forward - backward))
        print(
            f"  flux {flux / np.pi:+.2f} pi: {valid.sum()} of {len(energies)} energies absorbing, "
            f"largest surface-loss difference {(forward - backward)[k]:+.4f} at E = "
            f"{energies[valid][k]:.2f}"
        )
    print(
        "A 12-site response is not a bulk tensor, so these numbers carry no energy scale."
    )
    return results, (expected, estimate, plan.radius(args.budget, alpha=0.005)), signs


if __name__ == "__main__":
    main()
