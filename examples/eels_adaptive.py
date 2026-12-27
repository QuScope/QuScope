"""Run a complete adaptive protocol locally with Qiskit, including the pilot."""

import numpy as np
from qiskit.primitives import StatevectorSampler

from quscope.eels.experimental import (
    AdaptiveScan,
    BrightState,
    loss_kernel,
    returns_from_counts,
)


def main():
    model = BrightState([[6.61, 0.10], [0.10, 6.86]], dt_fs=0.7, reference_ev=6.9)
    kernel = loss_kernel(
        np.linspace(6.2, 8.5, 231),
        12,
        model.dt_fs,
        reference_ev=model.reference_ev,
        hwhm_ev=0.13,
        resolution_ev=0.045,
    )
    shifts = np.linspace(0, 0.55, 9)
    policy = AdaptiveScan(shifts, 0.26, model.dt_fs, kernel, np.full((12, 2), 128))
    # Pass a generator so repeated circuits draw fresh samples.
    sampler = StatevectorSampler(seed=np.random.default_rng(7321))

    def acquire(block, sources):
        pubs = []
        for i in sources:
            for t, shots in enumerate(policy.shots, 1):
                for part, n in zip(("real", "imag"), shots, strict=True):
                    c = model.circuit(t, part, shift_ev=policy.source_ev[i])
                    pubs.append((c, None, int(n)))
        rows = iter(sampler.run(pubs).result())
        returns = []
        for _ in sources:
            counts = [
                [next(rows).join_data().get_counts() for _ in range(2)]
                for _ in policy.shots
            ]
            c, actual = returns_from_counts(counts)
            np.testing.assert_array_equal(actual, policy.shots)
            returns.append(c)
        print(f"Block {block + 1} acquired sources {sources.tolist()}")
        return np.stack(returns)

    stages = list(policy.run(acquire, blocks=2, max_direct=4))
    # Build the ideal comparison only after all acquisition decisions.
    reference = np.stack([model.statevector_returns(12, shift_ev=s) for s in shifts])
    truth = (reference @ kernel.T).real
    for item in stages:
        error = np.linalg.norm(item.spectra - truth) / np.linalg.norm(truth)
        total = item.counts.sum() * policy.shots.sum()
        print(f"{total:,} shots including pilot, relative map error {error:.2%}")


if __name__ == "__main__":
    main()
