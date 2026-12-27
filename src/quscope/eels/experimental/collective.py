"""Charge response of a periodic array projected onto one excited unit."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate

from .dispersion import (
    HBAR_EV_FS,
    _integer,
    _positive,
    _record,
    _vector,
    partner_derivative,
    shifted_returns,
)


def collective_response(returns, q_rad, dt_fs, kernel, *, weight, coupling_ev):
    """Return the relative loss and its derivative with respect to inter-unit J.

    The probe on a unit is D, with its ground-state expectation subtracted.
    Supply W=<D†D> as weight and undamped normalized returns from D|g>/sqrt(W).
    In the one-excited-unit sector, J sum D_j D_{j+1} adds a projector
    shift 2 J W cos(q) to this probe. q_rad is the transverse Bloch phase.
    The initial record is for zero shift. The spectral kernel includes
    the rotating frame and resolution. Both outputs have axes [q, energy].

    W and the isolated unit are fixed when differentiating. This treatment
    omits changes of the ground state and simultaneous excitations in several
    units. It cannot be applied to a varying longitudinal density probe.
    """
    c = _record(returns)
    q = _vector(q_rad, "q_rad")
    w = _positive(weight, "weight")
    k = np.asarray(kernel, complex)
    if (
        k.ndim != 2
        or k.shape[1] != len(c)
        or not k.shape[0]
        or not np.isfinite(k).all()
        or not np.isfinite(coupling_ev)
    ):
        raise ValueError("Require finite coupling and kernel [energy,time]")
    slope = 2 * w * np.cos(q)
    b = shifted_returns(c, slope * coupling_ev, dt_fs)
    # A common shift of the probe and its complement produces a pure phase.
    total = (-1j * dt_fs / HBAR_EV_FS) * np.arange(len(c)) * b
    tangent = slope[:, None] * (total - partner_derivative(b, dt_fs))
    return w * (b @ k.T).real, w * (tangent @ k.T).real


def hubbard_step(sites, hopping_ev, onsite_ev, dt_fs):
    """Second-order open Hubbard chain step with grouped up and down wires.

    Within each spin register, adjacent hopping uses a number-conserving
    XX+YY exchange. Double occupation is a controlled phase between spins.
    No reference phase, preparation, measurement, boundary link or J is included.
    The local-kick workflow uses algorithms.trotter_step, which has a different
    wire layout and also supports V and alternating hoppings.
    """
    n = _integer(sites, "sites", 2)
    tau = _positive(dt_fs, "dt_fs") / HBAR_EV_FS
    if not np.isfinite([hopping_ev, onsite_ev]).all():
        raise ValueError("Expected finite Hamiltonian parameters")
    qc = QuantumCircuit(2 * n)
    for j in range(n):
        qc.cp(-onsite_ev * tau / 2, j, j + n)
    for parity, scale in [(0, 0.5), (1, 1.0), (0, 0.5)]:
        for offset in (0, n):
            for j in range(parity, n - 1, 2):
                qc.append(
                    XXPlusYYGate(-2 * scale * hopping_ev * tau),
                    [offset + j, offset + j + 1],
                )
    for j in range(n):
        qc.cp(-onsite_ev * tau / 2, j, j + n)
    return qc


def coupled_susceptibility(
    returns, q_rad, kernel_plus, kernel_minus, *, weight, coupling_ev
):
    """Retarded inter-unit RPA response and analytic d/dJ at fixed isolated unit.

    Pass loss_kernel(E,...) and loss_kernel(-E,...) with the SAME rotating
    frame, Lorentzian width and no Gaussian. This is a complex susceptibility.
    Use -imag/pi for the loss. Any further resolution convolution acts last.
    The two signs of energy use the same bare quantum record. RPA retains
    both frequency sectors and the isolated-unit first moment in the
    infinite-time continuum limit. It neglects inter-unit vertex corrections.
    Check stability, time cutoff and denominator conditioning separately.
    """
    c = _record(returns)
    v = 2 * np.cos(_vector(q_rad, "q_rad"))[:, None]
    w = _positive(weight, "weight")
    kp, km = np.asarray(kernel_plus, complex), np.asarray(kernel_minus, complex)
    if (
        kp.ndim != 2
        or kp.shape != km.shape
        or not kp.size
        or kp.shape[1] != len(c)
        or not np.isfinite(kp).all()
        or not np.isfinite(km).all()
        or not np.isfinite(coupling_ev)
    ):
        raise ValueError("Require two matching kernels and finite coupling")
    pos, neg = -1j * np.pi * (kp @ c), -1j * np.pi * (km @ c)
    chi0 = w * (pos + neg.conj())
    denominator = 1 - coupling_ev * v * chi0
    if np.any(abs(denominator) < 1e-12):
        raise ArithmeticError("Unresolved pole in the coupled susceptibility")
    chi = chi0 / denominator
    return chi, v * chi**2


def collective_circuit(
    preparation,
    step,
    steps,
    part="real",
    *,
    phase_per_step=0.0,
    measure=True,
    vacuum_reference=False,
):
    """Hadamard test of a normalized many-body return from a supplied preparation.

    preparation acts on |0...0> and prepares the probe. For a time step
    exp(-i H dt / hbar), set phase_per_step=(E_ground+E_frame)*dt/hbar
    in radians. Ancilla 0 is the only readout. The default controls evolution.
    For a step that fixes the all-zero state with eigenvalue one, choose
    vacuum_reference=True to control preparation and its inverse instead.
    The caller must check this eigenvalue. Preparation cost is problem dependent.
    """
    count = _integer(steps, "steps", 0)
    if (
        part not in ("real", "imag")
        or not np.isfinite(phase_per_step)
        or preparation.num_clbits
        or step.num_clbits
        or preparation.num_qubits != step.num_qubits
    ):
        raise ValueError(
            "Require matching quantum registers, finite phase and real or imag"
        )
    n = step.num_qubits
    qc = QuantumCircuit(n + 1, int(measure))
    qc.h(0)
    if vacuum_reference:
        prepare = preparation.to_gate().control()
        qc.append(prepare, range(n + 1))
        for _ in range(count):
            qc.compose(step, qubits=list(range(1, n + 1)), inplace=True)
        qc.append(prepare.inverse(), range(n + 1))
    else:
        qc.compose(preparation, qubits=list(range(1, n + 1)), inplace=True)
        if count:
            ctrl = step.to_gate().control()
            for _ in range(count):
                qc.append(ctrl, range(n + 1))
    if count:
        qc.p(count * phase_per_step, 0)
    if part == "imag":
        qc.sdg(0)
    qc.h(0)
    if measure:
        qc.measure(0, 0)
    return qc
