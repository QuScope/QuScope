"""Project a single Qiskit return record onto a range of bright-state shifts."""

import numpy as np

from quscope.eels.experimental import (
    BrightState,
    allocate_shots,
    loss_kernel,
    partner_derivative,
    scan_jacobian,
    shifted_returns,
)


def main():
    # Illustrative energies in eV. The satellite is a proposed channel.
    model = BrightState([[6.60, 0.10], [0.10, 6.86]], dt_fs=0.4, reference_ev=6.9)
    q = np.linspace(0.0, 0.13, 21)  # inverse angstrom
    shifts = 7.5 * q / (1 + 10 * q)
    anchor = shifts[8]
    times = 100
    energies = np.linspace(6.2, 7.5, 131)
    c = model.statevector_returns(times, shift_ev=anchor)
    kernel = loss_kernel(
        energies,
        times,
        model.dt_fs,
        reference_ev=model.reference_ev,
        hwhm_ev=0.13,
        resolution_ev=0.045,
    )
    projected = shifted_returns(c, shifts - anchor, model.dt_fs)
    direct = np.stack([model.statevector_returns(times, shift_ev=s) for s in shifts])
    np.testing.assert_allclose(projected, direct, rtol=0, atol=1e-11)
    response = (projected @ kernel.T).real
    derivative = (partner_derivative(projected, model.dt_fs) @ kernel.T).real
    print("Largest absolute slope with partner energy (1/eV²)", abs(derivative).max())
    jac = scan_jacobian(c, shifts - anchor, model.dt_fs, kernel)
    shots = allocate_shots(jac, 400_000, minimum=8)
    print("Relative response, shape", response.shape)
    print(
        "X and Y settings for one anchor and for independent scans",
        shots.size,
        len(q) * shots.size,
    )
    print("Illustrative shot budget using the ideal Jacobian", shots.sum())
    print(
        "First and last peak energies (eV)", energies[response.argmax(axis=1)[[0, -1]]]
    )


if __name__ == "__main__":
    main()
