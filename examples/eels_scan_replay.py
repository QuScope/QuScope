"""Record a momentum scan, replay it offline, and say why it was or was not reused.

Three scans of the same nine shifts are compared at the same cost of 18
records: a fixed schedule, the adaptive schedule, and a direct scan in which
every shift keeps its own two records. Each acquisition goes through a ScanLog,
so the analysis can be repeated later without the sampler. A guarded scan then
tests whether a rank-one energy shift explains the checked momenta, once on the
model itself and once after one checked momentum is given a different partner
coupling. Returns are exact values of a two-level model with binomial shot
noise on each quadrature. Energies in eV, times in fs.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from quscope.eels.experimental import (
    AdaptiveScan,
    BrightState,
    ScanLog,
    fit_reuse,
    guarded_scan,
    loss_kernel,
    scan_outcome,
)

STEPS = 12
SHIFTS = np.linspace(0, 0.55, 9)


def sampled(exact, shots, rng):
    """Means of independent +/-1 outcomes for the X and Y quadratures, with C(0) = 1."""
    means = []
    for part in (exact.real, exact.imag):
        means.append(2 * rng.binomial(shots, (1 + part[..., 1:]) / 2) / shots - 1)
    out = np.ones_like(exact)
    out[..., 1:] = means[0] + 1j * means[1]
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--shots", type=int, default=128, help="shots per quadrature and time"
    )
    cli.add_argument("--pilot-blocks", type=int, default=8)
    cli.add_argument("--seed", type=int, default=7321)
    args = cli.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    model = BrightState([[6.61, 0.10], [0.10, 6.86]], dt_fs=0.7, reference_ev=6.9)
    changed = BrightState([[6.61, 0.22], [0.22, 6.86]], dt_fs=0.7, reference_ev=6.9)
    kernel = loss_kernel(
        np.linspace(6.2, 8.5, 231),
        STEPS,
        model.dt_fs,
        reference_ev=model.reference_ev,
        hwhm_ev=0.13,
        resolution_ev=0.045,
    )
    policy = AdaptiveScan(
        SHIFTS, 0.26, model.dt_fs, kernel, np.full((STEPS, 2), args.shots)
    )
    exact = np.stack(
        [model.statevector_returns(STEPS, shift_ev=s) for s in policy.source_ev]
    )
    truth = (exact[:-1] @ kernel.T).real

    def acquire(block, sources):
        return sampled(exact[sources], args.shots, rng)

    def error(spectra):
        return np.linalg.norm(spectra - truth) / np.linalg.norm(truth)

    # A fixed schedule: the pilot, then the remaining shifts in grid order.
    rest = [i for i in range(policy.size) if i not in policy.pilot]
    room = policy.size - len(policy.pilot)
    fixed = np.array(
        [
            [*policy.pilot, *rest[:room]],
            [*rest[room:], *[policy.size] * (policy.size - len(rest) + room)],
        ]
    )
    logs = {
        "adaptive": ScanLog(acquire),
        "fixed": ScanLog(acquire),
        "direct": ScanLog(acquire),
    }
    adaptive = list(policy.run(logs["adaptive"], blocks=2))[-1]
    planned = list(policy.run(logs["fixed"], blocks=2, fixed=fixed))[-1]
    direct = np.stack([logs["direct"](b, np.arange(policy.size)) for b in range(2)])
    direct_maps = (direct @ kernel.T).real
    print("Relative map error at 18 records each:")
    print(f"  fixed schedule    {error(planned.spectra):.2%}")
    print(f"  adaptive schedule {error(adaptive.spectra):.2%}")
    print(f"  direct scan       {error(direct_maps.mean(axis=0)):.2%}")

    # Replay: write the logs, read them back, and rerun the same analysis offline.
    with tempfile.TemporaryDirectory() as folder:
        for name, log in logs.items():
            log.save(Path(folder) / f"{name}.npz")
        stored = {name: ScanLog.load(Path(folder) / f"{name}.npz") for name in logs}
    again = list(policy.run(stored["adaptive"], blocks=2))[-1]
    replayed = np.stack([stored["direct"](b, np.arange(policy.size)) for b in range(2)])
    same = np.array_equal(again.spectra, adaptive.spectra) and np.array_equal(
        replayed, direct
    )
    print(f"Offline replay reproduces the adaptive and direct results exactly: {same}")
    try:
        list(policy.run(stored["fixed"].replay(), blocks=2))
    except ValueError as err:
        print(f"Replaying the fixed log through the adaptive policy is refused: {err}")

    # Does repeating a shared scan pay? Paired one-block scans at equal cost.
    pilot_direct = np.stack(
        [
            (acquire(0, np.arange(policy.size)) @ kernel.T).real
            for _ in range(args.pilot_blocks)
        ]
    )
    pilot_reuse = np.stack(
        [
            list(policy.run(acquire, blocks=1))[-1].spectra
            for _ in range(args.pilot_blocks)
        ]
    )
    risk = fit_reuse(pilot_direct, pilot_reuse)
    print(
        f"Pilot of {args.pilot_blocks} paired blocks: block variance direct "
        f"{risk.direct_variance:.3g}, reuse {risk.reuse_variance:.3g}, squared mismatch "
        f"{risk.mismatch:.3g}; {risk.choose(2)} is preferred for two blocks, "
        f"break-even at {risk.crossover:.3g} blocks"
    )
    print("  (a design estimate, not a confidence statement)")

    # Guarded scan: is one energy shift enough at the checked momenta?
    outcomes = {}
    for name, checked in (
        ("unchanged model", model),
        ("coupling changed at one check", changed),
    ):
        table = exact[:-1].copy()
        table[3] = checked.statevector_returns(STEPS, shift_ev=SHIFTS[3])
        log = ScanLog(
            lambda indices, shots, table=table: sampled(table[indices], shots, rng)
        )
        result = guarded_scan(
            log, SHIFTS, 4, [0, 3, 8], model.dt_fs, shots=65536, discovery_shots=16384
        )
        offline = guarded_scan(
            log.replay(),
            SHIFTS,
            4,
            [0, 3, 8],
            model.dt_fs,
            shots=65536,
            discovery_shots=16384,
        )
        assert np.array_equal(offline.returns, result.returns)
        for control in (True, False):
            outcome = scan_outcome(result.audit, control)
            outcomes[name, control] = outcome
            print(
                f"{name}, control {'passed' if control else 'failed'}: verdicts "
                f"{list(outcome.verdicts)} -> {outcome.cause}"
            )
    print("A device error that depends on momentum is rejected in the same way as a")
    print("changed coupling, and an error that follows the shift passes as a shift.")
    return outcomes, same, risk


if __name__ == "__main__":
    main()
