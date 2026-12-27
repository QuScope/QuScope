"""Pauli interference for a magnetized half-space in vacuum.

Material x < 0, M parallel z, q along +/-y. Units are eV, inverse angstrom
and S/cm. Time convention exp(-i omega t), epsilon_xy = i g. The retarded
result includes electrodynamic retardation with a *local* optical tensor.
It omits spatial dispersion, surface sheets and electron kinematic factors.
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from scipy.constants import c, e, epsilon_0, hbar

from .edge_interference import _real


def optical_tensor(energy_ev, sigma_xx, sigma_xy):
    """Return (epsilon_xx, g) for a passive in-plane conductivity in S/cm."""
    energy = _real(energy_ev)
    if np.any(energy <= 0):
        raise ValueError("Use positive energy")
    scale = epsilon_0 * energy * e / hbar / 100
    return _passive(
        1 + 1j * np.asarray(sigma_xx, complex) / scale, np.asarray(sigma_xy, complex) / scale
    )


def _passive(eps, g):
    eps, g = np.broadcast_arrays(np.asarray(eps, complex), np.asarray(g, complex))
    if (
        not eps.size
        or not np.isfinite(eps).all()
        or not np.isfinite(g).all()
        or np.any(eps.imag <= np.abs(g.imag))
    ):
        raise ValueError("Require strictly absorptive circular eigenchannels")
    return eps, g


def hall_circuit(eps, g, axis="X", *, measure=True):
    """Measure X, Y or an equatorial angle in radians on (1 + eps, g)."""
    eps, g = _passive(eps, g)
    if isinstance(axis, str):
        if axis not in ("X", "Y"):
            raise ValueError("Use X, Y or a real angle")
        axis = 0 if axis == "X" else np.pi / 2
    angle = _real(axis)
    if eps.ndim or angle.ndim:
        raise ValueError("Supply a single energy and readout axis")
    a = 1 + eps
    qc = QuantumCircuit(1)
    qc.ry(float(2 * np.arctan2(abs(g), abs(a))), 0)
    qc.p(float(np.angle(g) - np.angle(a) - angle), 0)
    qc.h(0)
    if measure:
        qc.measure_all()
    return qc


@dataclass(frozen=True)
class HallScan:
    """Coefficients for a single preparation reused over the last (q) axis."""

    x_weight: np.ndarray
    y_weight: np.ndarray
    eta: np.ndarray

    def margin(self, x, y=0.0):
        """Sign of the normalized forward-minus-backward loss when exact."""
        x, y = np.broadcast_arrays(_real(x), _real(y))
        return self.x_weight * x[..., None] + self.y_weight * y[..., None] - self.eta

    def radius(self, dx, dy=1.0):
        """Propagate simultaneous input radii. Omit Y using its unit bound."""
        dx, dy = np.broadcast_arrays(_real(dx), _real(dy))
        if np.any(dx < 0) or np.any(dy < 0):
            raise ValueError("Nonnegative radii required")
        return abs(self.x_weight) * dx[..., None] + abs(self.y_weight) * dy[..., None]

    def signs(self, x, dx, *, y=0.0, dy=1.0):
        """Return +/-1 or 0 for unresolved. With X alone the full Y range is allowed."""
        m = self.margin(x, y)
        return np.where(abs(m) > self.radius(dx, dy), np.sign(m), 0).astype(int)

    def centred(self):
        """Return the minimax equatorial angle (mod pi) and its rotated rule.

        Bisect the shortest arc of readout axes on the projective circle.
        This minimizes the largest normalized perpendicular coefficient.
        """
        weights = self.x_weight + 1j * self.y_weight
        angles = np.sort(np.mod(np.angle(weights), np.pi), axis=-1)
        gaps = np.diff(angles, axis=-1, append=angles[..., :1] + np.pi)
        j = gaps.argmax(-1)[..., None]
        end = np.take_along_axis(angles, j, axis=-1)[..., 0]
        middle = np.mod(end - (np.pi - gaps.max(-1)) / 2, np.pi)
        v = weights * np.exp(-1j * middle[..., None])
        return middle, HallScan(v.real, v.imag, self.eta)

    def first_signs(self, x, dx):
        """Certify signs before a second acquisition using the unit Bloch disk."""
        x, dx = np.broadcast_arrays(_real(x), _real(dx))
        if np.any(abs(x) > 1) or np.any(dx < 0):
            raise ValueError("Expected a Pauli mean and a nonnegative radius")
        dy = np.sqrt(1 - np.maximum(abs(x) - dx, 0) ** 2)
        return self.signs(x, dx, dy=dy)

    def contrast(self, x, y):
        """Reconstruct the relative loss. Ill-conditioned estimates raise."""
        delta = self.margin(x, y)
        denominator = 1 - self.eta * (self.eta + delta)
        if np.any(denominator <= 0):
            raise ValueError("Unresolved loss denominator")
        return delta / denominator


def _waves(eps, g, energy_ev, q_inv_a):
    eps, g = _passive(eps, g)
    energy = _real(energy_ev)
    q = _real(q_inv_a)
    if q.ndim != 1 or np.any(energy <= 0):
        raise ValueError("Supply positive energy and a vector of momentum magnitudes")
    eps, g, energy = np.broadcast_arrays(eps, g, energy)
    eps, g = eps[..., None], g[..., None]
    k = energy[..., None] * e / (hbar * c) * 1e-10
    if np.any(q <= k):
        raise ValueError("All momenta must lie outside the vacuum light cone")
    det = eps**2 - g**2
    return eps, g, k, q, np.sqrt(q**2 - k**2), np.sqrt(q**2 - k**2 * det / eps)


def hall_scan(eps, g, energy_ev, q_inv_a):
    """Reuse X,Y for any vacuum-evanescent momentum in the local model.

    Each q has an effective denominator a_q - s g_q. The complex rescaling
    of the reference overlap supplies both real weights. All coefficients
    are classical functions of the same input optics as the preparation.
    """
    eps, g, k, q, k0, km = _waves(eps, g, energy_ev, q_inv_a)
    a = 1 + eps
    scale = k0 / (q**2 - k**2 * eps)
    aq = 1 + eps * km * scale
    b = q * scale
    gq = g * b
    _passive(aq, gq)
    weight = (aq / a).conj() * b * (abs(a) ** 2 + abs(g) ** 2) / (abs(aq) ** 2 + abs(gq) ** 2)
    return HallScan(weight.real, -weight.imag, gq.imag / aq.imag)


def surface_losses(eps, g, energy_ev=None, q_inv_a=None):
    """Return the two reduced losses Im(r_p)/2, for +y and -y respectively.

    With no energy or momentum, use the electrostatic limit. Otherwise
    evaluate boundary matching directly, independently of the Pauli rule.
    """
    if energy_ev is None and q_inv_a is None:
        eps, g = _passive(eps, g)
        return tuple(-(1 / (1 + eps - s * g)).imag for s in (1, -1))
    eps, g, _, q, k0, km = _waves(eps, g, energy_ev, q_inv_a)
    d = (eps**2 - g**2) * k0

    def loss(s):
        u = eps * km + s * q * g
        return ((d - u) / (d + u)).imag / 2

    return loss(1), loss(-1)
