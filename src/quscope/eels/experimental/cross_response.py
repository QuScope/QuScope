"""Two perpendicular charge probes on a spinful Hubbard square.

One up and one down electron. Each position is a pair of bits (x, y),
with x least significant. Positive flux follows 00 -> 01 -> 11 -> 10
in (y,x) notation. Energies are in units of hopping and time in hbar/t.
"""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from qiskit import QuantumCircuit
from scipy.linalg import eigh

from .dispersion import _integer

_CYCLE = (0, 1, 3, 2)


def _real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"Expected finite real {name}")
    return float(value)


def _coordinate(axis):
    if axis not in ("x", "y"):
        raise ValueError("Kick axis must be x or y")
    return int(axis == "y")


def _ground(flux, interaction):
    """Use the lowest eigenpair only. Reject ambiguous preparations."""
    h = np.zeros((4, 4), complex)
    h[np.roll(_CYCLE, -1), _CYCLE] = -np.exp(0.25j * flux)
    h += h.conj().T
    system = np.kron(h, np.eye(4)) + np.kron(np.eye(4), h)
    system[::5, ::5] += interaction * np.eye(4)
    energy, column = eigh(system, subset_by_index=(0, 0))
    if np.linalg.matrix_rank(system - energy[0] * np.eye(16), tol=1e-9) != 15:
        raise ValueError("Ground state unresolved in the fixed spin sector")
    state = column[:, 0]
    state *= np.exp(-1j * np.angle(state[np.argmax(abs(state))]))
    if not np.allclose(state.reshape(4, 4), state.reshape(4, 4).T, atol=1e-10, rtol=0):
        raise ValueError("Single-spin shortcut requires an exchange-symmetric ground state")
    return state


def _prepare(qc, state):
    # A uniform first coordinate and an XOR difference suffice when the
    # ground state has zero angular momentum and is even under spin exchange.
    rel = 2 * state[:4]
    bits = np.arange(4)
    if np.allclose(state.reshape(4, 4), rel[bits[:, None] ^ bits] / 2, atol=1e-11, rtol=0):
        qc.h([0, 1])
        qc.prepare_state(rel / np.linalg.norm(rel), [2, 3])
        qc.cx(0, 2)
        qc.cx(1, 3)
    else:
        qc.prepare_state(state, range(4))


def _kinetic(qc, flux, dt):
    # The Hermitian and anti-Hermitian parts of the cyclic shift commute.
    for x in (0, 2):
        y = x + 1
        angle = -2 * dt * np.sin(flux / 4)
        qc.rx(-2 * dt * np.cos(flux / 4), [x, y])
        for a, b, theta in ((x, y, angle), (y, x, -angle)):
            qc.rx(np.pi / 2, a)
            qc.rzz(theta, a, b)
            qc.rx(-np.pi / 2, a)


def _onsite(qc, angle):
    # Impose the phase once, iff both position bits coincide.
    if angle != 0:
        qc.cx(0, 2)
        qc.cx(1, 3)
        qc.x([2, 3])
        qc.cp(-angle, 2, 3)
        qc.x([2, 3])
        qc.cx(0, 2)
        qc.cx(1, 3)


def transverse_circuit(flux, interaction, time, steps, axis, angle, *, spin="up", measure=True):
    """Apply a density kick, evolve, then measure both position registers.

    spin='up' or 'down' applies exp(-i angle X_spin) with X_spin=-Z_x/2
    (or the y analogue). 'both' implements a collective kick. The final
    on-site half step is retained so the full evolution is available.
    The classically prepared ground state must be unique in this sector.
    """
    flux = _real(flux, "flux")
    interaction = _real(interaction, "interaction")
    time = _real(time, "time")
    if time < 0 or spin not in ("up", "down", "both"):
        raise ValueError("Use nonnegative time and spin up, down or both")
    steps = _integer(steps, "steps")
    angle = _real(angle, "kick")
    k = _coordinate(axis)
    qc = QuantumCircuit(4)
    _prepare(qc, _ground(flux, interaction))
    if spin != "down":
        qc.rz(-angle, k)
    if spin != "up":
        qc.rz(-angle, k + 2)
    dt = time / steps
    _onsite(qc, interaction * dt / 2)
    for j in range(steps):
        _kinetic(qc, flux, dt)
        _onsite(qc, interaction * dt * (0.5 if j + 1 == steps else 1))
    if measure:
        qc.measure_all()
    return qc


def transverse_detector(axis):
    """Values for a measurement perpendicular to the kick, indexed by bitstring."""
    k = 1 - _coordinate(axis)
    words = np.arange(16)
    return ((words >> k) & 1) + ((words >> (k + 2)) & 1) - 1


def kick_derivative(values, *, collective=False):
    """Differentiate using signed pairs, ordered (+,-) at increasing magnitude.

    For one spin, supply values at +/- pi/2 and rely on exchange symmetry
    to infer the total derivative. For both spins, supply +/- pi/4 then
    +/- 3pi/4. Other leading dimensions are preserved.
    """
    a = np.asarray(values)
    if (
        a.shape[-1:] != (4 if collective else 2,)
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
    ):
        raise ValueError("Invalid signed kick observations")
    a = a.astype(float)
    if not collective:
        return a[..., 0] - a[..., 1]
    c = 1 / np.sqrt(2)
    return ((1 + c) * (a[..., 0] - a[..., 1]) + (c - 1) * (a[..., 2] - a[..., 3])) / 2


@dataclass(frozen=True)
class TransverseEstimate:
    y_from_x: float
    x_from_y: float
    antisymmetric: float
    radius: float
    sign: int


def transverse_counts(records, *, alpha=0.01, family=1, tolerance=0.0):
    """Estimate (chi_YX - chi_XY)/2 from four independent count dictionaries.

    Order x+, x-, y+, y- for a single spin kicked at +/- pi/2. The detector
    includes BOTH spins. Apply once per fixed time and flux. The Hoeffding
    radius covers shot noise for independent shots, including unequal counts.
    Supply a separate systematic allowance to include it in the reported radius.
    """
    family = _integer(family, "family")
    alpha = _real(alpha, "alpha")
    tolerance = _real(tolerance, "tolerance")
    if len(records) != 4 or not 0 < alpha < 1 or tolerance < 0:
        raise ValueError("Expected four records and valid uncertainty settings")
    means = []
    inv = 0.0
    for axis, counts in zip("xxyy", records, strict=True):
        if not counts:
            raise ValueError("Empty kick record")
        detector = transverse_detector(axis)
        total = 0
        numerator = 0
        for key, n in counts.items():
            if not isinstance(key, str) or len(key) != 4 or set(key) - set("01"):
                raise ValueError("Expected four binary digits per outcome")
            n = _integer(n, "counts", 0)
            total += n
            numerator += n * int(detector[int(key, 2)])
        if total == 0:
            raise ValueError("Zero shots")
        means.append(numerator / total)
        inv += 1 / total
    yx, xy = kick_derivative(np.reshape(means, (2, 2)))
    signal = float((yx - xy) / 2)
    radius = float(np.sqrt(0.5 * np.log(2 * family / alpha) * inv) + tolerance)
    return TransverseEstimate(
        float(yx), float(xy), signal, radius, int(np.sign(signal)) if abs(signal) > radius else 0
    )
