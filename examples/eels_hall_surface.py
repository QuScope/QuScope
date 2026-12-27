"""Which side of a magnetized face loses more energy, from optical constants.

An optical-input prediction: the only inputs are two complex conductivities,
here rounded values near 130 meV read from Fig. 3 of Okamura et al.,
https://doi.org/10.1038/s41467-020-18470-0. No Hamiltonian is evolved, and the result can be computed
classically. The one-qubit circuit encodes the local optical tensor and its
readout gives the sign of the forward-minus-backward surface loss at every
momentum. Reversing the magnetization reverses the Hall conductivity and
must reverse every sign. Energies are in eV, momenta in inverse angstroms and
conductivities in S/cm.
"""

import argparse

import numpy as np
from qiskit.quantum_info import Statevector

from quscope.eels.experimental import (
    hall_circuit,
    hall_scan,
    optical_tensor,
    surface_losses,
)

ENERGY = 0.13
SIGMA_XX = 1447 + 98j
SIGMA_XY = 304 + 776j


def signs(sigma_xy, momenta, shots, rng):
    """Certified signs from sampled readouts, and the direct boundary-matching result."""
    eps, g = optical_tensor(ENERGY, SIGMA_XX, sigma_xy)
    theta, rule = hall_scan(eps, g, ENERGY, momenta).centred()

    def read(angle):
        p = Statevector(hall_circuit(eps, g, angle, measure=False)).probabilities()[0]
        return 2 * rng.binomial(shots, p) / shots - 1

    # Two possible settings, each a mean of +/-1 outcomes.
    radius = np.sqrt(2 * np.log(2 * 2 / 0.01) / shots)
    first = read(theta)
    result = rule.first_signs(first, radius)
    settings = 1
    if np.any(result == 0):
        result = rule.signs(first, radius, y=read(theta + np.pi / 2), dy=radius)
        settings = 2
    forward, backward = surface_losses(eps, g, ENERGY, momenta)
    return (
        result,
        np.sign(forward - backward),
        settings,
        (forward - backward) / (forward + backward),
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--shots", type=int, default=20000)
    cli.add_argument("--seed", type=int, default=130)
    args = cli.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    momenta = np.geomspace(0.0005, 0.01, 31)

    print("Optical-input prediction. No Hamiltonian dynamics.")
    out = {}
    for name, sigma_xy in (("M along +z", SIGMA_XY), ("M along -z", -SIGMA_XY)):
        measured, direct, settings, contrast = signs(sigma_xy, momenta, args.shots, rng)
        out[name] = (measured, direct)
        resolved = measured != 0
        print(
            f"{name}: {resolved.sum()} of {len(momenta)} signs resolved with {settings} "
            f"setting(s) of {args.shots:,} shots, all equal to the direct calculation: "
            f"{bool(np.all(measured[resolved] == direct[resolved]))}; relative contrast "
            f"{contrast.min():+.3f} to {contrast.max():+.3f}"
        )
    flipped = np.all(out["M along +z"][1] == -out["M along -z"][1])
    print(f"Reversing the magnetization reverses every sign: {bool(flipped)}")
    print(
        "The local model omits spatial dispersion, the electron trajectory and the detector."
    )
    return out


if __name__ == "__main__":
    main()
