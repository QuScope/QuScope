"""Momentum scans from single-excitation return amplitudes.

The probe is wire 0. Between samples a variable energy shift acts only on
that state. A scalar convolution then gives ALL shifted returns from one
reference record, even if the other states have nontrivial dynamics.
The recurrence is exact for this split step, not for arbitrary H(q).
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate
from qiskit.quantum_info import Statevector
from scipy.linalg import toeplitz
from scipy.signal import lfilter

from ..instrument import HBAR_EV_FS


def _positive(x, name):
    if not np.isfinite(x) or x <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(x)


def _integer(x, name, minimum=1):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(x)


def _vector(x, name, dtype=float):
    a = np.asarray(x, dtype=dtype)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return a


def _record(returns):
    c = _vector(returns, "returns", complex)
    if len(c) < 2 or c[0] != 1:
        raise ValueError("Include exact C(0)=1 and at least one later sample")
    return c


@dataclass(frozen=True)
class BrightState:
    """Real one-excitation Hamiltonian in eV, with probe state |0> in mode space.

    For a two-mode model use [[E_bright, g], [g, E_satellite]].
    The circuit vacuum is an internal phase reference, not the probe.
    One qubit per mode. No diagonalization or controlled evolution is used.
    """

    matrix_ev: np.ndarray
    dt_fs: float
    reference_ev: float = 0.0

    def __post_init__(self):
        h = np.asarray(self.matrix_ev)
        if h.ndim != 2 or not h.size or h.shape[0] != h.shape[1] or not np.isrealobj(h):
            raise ValueError("Expected a nonempty square real matrix")
        h = h.astype(float, copy=True)
        if not np.isfinite(h).all() or not np.allclose(h.T, h, atol=1e-12, rtol=0):
            raise ValueError("Hamiltonian must be finite and symmetric")
        if not np.isfinite(self.reference_ev):
            raise ValueError("Expected a finite reference energy")
        _positive(self.dt_fs, "dt_fs")
        h.flags.writeable = False
        object.__setattr__(self, "matrix_ev", h)

    def step(self, shift_ev=0.0):
        """Symmetric diagonal and pair-hopping split with a shift on wire zero."""
        if not np.isfinite(shift_ev):
            raise ValueError("Expected a finite shift")
        h = self.matrix_ev
        qc = QuantumCircuit(len(h))
        dt = self.dt_fs / HBAR_EV_FS
        phases = (self.reference_ev - h.diagonal()) * dt / 2
        phases[0] -= float(shift_ev) * dt / 2
        pairs = [
            (int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(h, 1)), strict=True)
        ]
        for i, phase in enumerate(phases):
            qc.p(phase, i)
        if pairs:
            sequence = pairs[:-1] + pairs[-1:] + pairs[-2::-1]
            for k, (i, j) in enumerate(sequence):
                angle = h[i, j] * dt * (2 if k == len(pairs) - 1 else 1)
                qc.append(XXPlusYYGate(angle), [i, j])
        for i, phase in enumerate(phases):
            qc.p(phase, i)
        return qc

    def circuit(self, steps, part="real", *, shift_ev=0.0, measure=True):
        """Read X or Y on wire 0 after a vacuum/excitation superposition."""
        steps = _integer(steps, "steps", 0)
        if part not in ("real", "imag"):
            raise ValueError("part must be 'real' or 'imag'")
        step = self.step(shift_ev)
        qc = QuantumCircuit(step.num_qubits, int(measure))
        qc.h(0)
        for _ in range(steps):
            qc.compose(step, inplace=True)
        if part == "imag":
            qc.sdg(0)
        qc.h(0)
        if measure:
            qc.measure(0, 0)
        return qc

    def statevector_returns(self, steps, *, shift_ev=0.0):
        """Ideal circuit expectations. Reuse the prefix state in simulation only."""
        steps = _integer(steps, "steps")
        step = self.step(shift_ev)
        initial = QuantumCircuit(step.num_qubits)
        initial.h(0)
        state = Statevector.from_instruction(initial)
        c = np.ones(steps + 1, complex)
        for i in range(1, steps + 1):
            state = state.evolve(step)
            # In the vacuum plus one-particle sector this is <X_0> + i<Y_0>.
            c[i] = 2 * state.data[0].conjugate() * state.data[1]
        return c


def returns_from_counts(counts):
    """Convert [time][real,imag] one-bit count dictionaries, starting at t=dt.

    Returns a complex record including exact C(0) and the individual shot counts.
    """
    values, shots = [], []
    for pair in counts:
        if len(pair) != 2:
            raise ValueError("Each time needs two quadratures")
        for c in pair:
            if not c or not set(c) <= {"0", "1"}:
                raise ValueError("Expected a single measured bit")
            n = sum(_integer(x, "count", 0) for x in c.values())
            if not n:
                raise ValueError("No shots for this setting")
            values.append(1 - 2 * c.get("1", 0) / n)
            shots.append(n)
    if not values:
        raise ValueError("No measured times")
    return np.r_[1.0, np.array(values[::2]) + 1j * np.array(values[1::2])], np.array(
        shots
    ).reshape(-1, 2)


def _series(c, phase):
    # A(z) = sum_{n>=1} c_n z^n. The shifted generating function is
    # 1 + phase*A/(1-(phase-1)*A). A has no constant term.
    a = np.r_[0j, c[1:]]
    denominator = -(phase - 1) * a
    denominator[0] = 1
    result = lfilter([phase], denominator, a)
    result[0] = 1
    if not np.isfinite(result).all():
        raise FloatingPointError(
            "Unstable shift. Move the reference closer or increase shots."
        )
    return result, denominator


def shifted_returns(returns, delta_ev, dt_fs):
    """Return complex samples [shift, time] for additive probe-energy differences.

    Supply shift minus reference shift, in eV. The input is one time series
    without any damping or spectral window. Use a uniform grid including zero.
    No clipping or positivity projection is performed on noisy estimates.
    """
    c = _record(returns)
    delta = _vector(delta_ev, "delta_ev")
    phase = np.exp(-1j * delta * _positive(dt_fs, "dt_fs") / HBAR_EV_FS)
    return np.stack([_series(c, p)[0] for p in phase])


def partner_derivative(returns, dt_fs):
    """Differentiate bare probe returns when all non-probe energies rise together.

    Accept one complex series or a stack [..., time] including C(0)=1.
    The perturbation is epsilon * (I - |b><b|) in the one-excitation sector,
    and the result has units of 1/eV. Apply the spectral kernel afterwards.
    This is a one-phonon sensitivity only if every non-probe state contains
    one such phonon and changing its energy leaves all other terms fixed.

    For a split step, a complementary shift is a global phase times a
    negative probe shift. Differentiating gives the causal convolution
    -i dt / hbar * ((n + 1) C_n - (C * C)_n). No new samples are needed.
    Noisy input makes this quadratic estimate subject to finite-shot bias.
    """
    c = np.asarray(returns, complex)
    if (
        c.ndim < 1
        or not c.size
        or c.shape[-1] < 2
        or not np.isfinite(c).all()
        or not np.all(c[..., 0] == 1)
    ):
        raise ValueError("Include exact C(0)=1 and finite later samples")
    dt = _positive(dt_fs, "dt_fs")
    size = c.shape[-1]
    conv = np.stack(
        [np.convolve(row, row)[:size] for row in c.reshape(-1, size)]
    ).reshape(c.shape)
    return (-1j * dt / HBAR_EV_FS) * (np.arange(1, size + 1) * c - conv)


def loss_kernel(
    energy_ev, steps, dt_fs, *, reference_ev, hwhm_ev=0.0, resolution_ev=0.0
):
    """Complex Simpson kernel. Re(C @ kernel.T) gives spectral density in 1/eV.

    Lorentzian half width and Gaussian full width are applied in time.
    A finite *relative spectral density* is returned, without Coulomb factors.
    Check the time cutoff, model bandwidth and sampling convergence separately.
    """
    steps = _integer(steps, "steps", 2)
    e = _vector(energy_ev, "energy_ev")
    if (
        steps % 2
        or not np.isfinite([reference_ev, hwhm_ev, resolution_ev]).all()
        or min(hwhm_ev, resolution_ev) < 0
    ):
        raise ValueError(
            "Require even steps, finite reference, nonnegative finite widths"
        )
    dt = _positive(dt_fs, "dt_fs") / HBAR_EV_FS
    if np.max(abs(e - reference_ev)) * dt >= np.pi:
        raise ValueError("Energy outside the rotating frame Nyquist range")
    tau = dt * np.arange(steps + 1)
    envelope = np.exp(-hwhm_ev * tau - (resolution_ev * tau) ** 2 / (16 * np.log(2)))
    weights = np.full(steps + 1, 2.0)
    weights[1::2] = 4
    weights[[0, -1]] = 1
    return np.exp(1j * np.outer(e - reference_ev, tau)) * (
        envelope * weights * dt / (3 * np.pi)
    )


def scan_jacobian(returns, delta_ev, dt_fs, kernel):
    """Jacobian of the real spectra with respect to the sampled quadratures.

    Shape [shift,energy,nonzero time,2], ordered X,Y. With independent
    settings, flatten its first and last two axes to calculate J diag(var) J.T.
    This preserves covariance across momenta. The linearization requires small
    input errors. No variance is assigned to C(0)=1.
    """
    c = _record(returns)
    delta = _vector(delta_ev, "delta_ev")
    k = np.asarray(kernel, complex)
    if (
        k.ndim != 2
        or k.shape[1] != len(c)
        or not k.shape[0]
        or not np.isfinite(k).all()
    ):
        raise ValueError("kernel must be [energy, time] matching returns")
    jac = np.empty((len(delta), len(k), len(c) - 1, 2))
    for i, p in enumerate(np.exp(-1j * delta * _positive(dt_fs, "dt_fs") / HBAR_EV_FS)):
        _, den = _series(c, p)
        # dF/dA = p / (1-(p-1)A)^2. Truncate after the last observed lag.
        impulse = np.zeros(len(c) - 1, complex)
        impulse[0] = p
        derivative = lfilter([1], den, lfilter([1], den, impulse))
        jac_c = k[:, 1:] @ toeplitz(derivative, impulse)
        jac[i, :, :, 0] = jac_c.real
        jac[i, :, :, 1] = -jac_c.imag
    return jac


def allocate_shots(jacobian, budget, *, minimum=1):
    """Allocate a total shot count across the final time and X/Y axes.

    Weight by the continuous unit-variance optimum for linearized total error.
    Reserve 'minimum' shots per setting and round by largest remainder.
    Supply a pilot Jacobian, or explicitly declare an oracle design study.
    """
    j = np.asarray(jacobian, float)
    if j.ndim < 3 or j.shape[-1] != 2 or not j.size or not np.isfinite(j).all():
        raise ValueError("Expected finite sensitivities with final axes [time,2]")
    weights = np.linalg.norm(j.reshape(-1, *j.shape[-2:]), axis=0)
    minimum = _integer(minimum, "minimum")
    remaining = _integer(budget, "budget") - minimum * weights.size
    if remaining < 0 or not weights.sum() > 0:
        raise ValueError("Insufficient shots or zero sensitivity")
    quota = remaining * weights.ravel() / weights.sum()
    extra = np.floor(quota).astype(int)
    order = np.argsort(-(quota - extra), kind="stable")
    extra[order[: remaining - int(extra.sum())]] += 1
    return minimum + extra.reshape(weights.shape)
