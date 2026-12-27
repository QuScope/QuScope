"""Local density measurements on open kagome strips and short cylinders.

Use spin-polarized fermions, hopping J = bond length a = hbar = 1.
No measured spectra are used. Translation reuse requires an invariant state
and propagation, in addition to the specified Hamiltonian symmetry.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate
from scipy.linalg import expm

from .cross_response import _real
from .dispersion import _integer
from .kagome import _band_kernel, _bands, _clock, star_sites


@dataclass(frozen=True)
class Strip:
    """Complex coordinates x+i*y, oriented bonds and y translation permutations."""

    z: np.ndarray
    bonds: tuple
    shifts: np.ndarray
    circumference: int | None

    @property
    def n(self):
        return len(self.z)

    def hopping(self, flux):
        phi = _real(flux, "triangle phase")
        h = np.zeros((self.n, self.n), complex)
        for i, j in self.bonds:
            h[j, i] = -np.exp(1j * phi / 3)
        return h + h.conj().T

    def probe(self, q):
        """Unit-norm probe on the +x face, projected off the uniform density."""
        q = _real(q, "momentum")
        if q <= 0:
            raise ValueError("Use a positive momentum magnitude")
        if self.circumference and abs(np.expm1(1j * q * self.circumference)) > 1e-10:
            raise ValueError("Choose a momentum compatible with the circumference")
        f = np.expm1(q * (self.z - max(self.z.real)))
        f -= f.mean()
        if np.linalg.norm(f) < 1e-12:
            raise ValueError("Uniform density cannot excite a fixed charge sector")
        return f / np.linalg.norm(f)


def _kagome_point(z):
    """Test membership of the infinite star lattice before cutting the boundary."""
    u = int(round(2 * z.real))
    v = int(round(2 * z.imag / np.sqrt(3)))
    return (u % 2 == 1 and v % 2 == 1) or (u % 2 == 0 and v % 2 == 0 and (u + v) % 4 == 2)


def star_strip(blocks=0, *, mirror=False):
    """Preserve the 12-site star, then append six-site cells on the back.

    Cell k adds columns at -2k, -2k-1/2, -2k-1 and -2k-3/2. The upper
    side contains the tip at -2k+i*sqrt(3). The mirror keeps the lower tip.
    Bonds retain their bulk phase even if the third vertex is outside.
    """
    blocks = _integer(blocks, "extension blocks", 0)
    z = list(star_sites() @ np.array([1, 1j]))
    d = 1j * np.sqrt(3) / 2
    for k in range(1, blocks + 1):
        z.extend(
            -2 * k
            + np.array([(-2 if mirror else 2) * d, -0.5 + d, -0.5 - d, -1, -1.5 + d, -1.5 - d])
        )
    z = np.array(z)
    bonds = []
    for i, j in combinations(range(len(z)), 2):
        if abs(abs(z[j] - z[i]) - 1) < 1e-9:
            other = z[i] + (z[j] - z[i]) * np.exp(1j * np.pi / 3)
            bonds.append((i, j) if _kagome_point(other) else (j, i))
    return Strip(z, tuple(bonds), np.arange(len(z))[None, :], None)


def ribbon(width, length=2, *, periodic=False):
    """Repeat cells along (-sqrt(3),1), with length cells along (0,2).

    The illuminated edge is the straight chain at x=0. The opposite edge
    ends in triangle tips. End bonds along the open cut are retained.
    """
    width = _integer(width, "width")
    length = _integer(length, "length", 2)
    z = []
    bonds = []
    for r in range(width):
        for j in range(length):
            a = len(z)
            b, c = a + 1, a + 2
            origin = -np.sqrt(3) * r + 1j * (2 * j + r)
            z.extend([origin, origin + 1j, origin - np.sqrt(3) / 2 + 0.5j])
            bonds.extend(((a, b), (b, c), (c, a)))
            if r:
                bonds.append((c - 3 * length, a))
            if j or periodic:
                prev = 3 * (r * length + (j - 1) % length) + 1
                bonds.append((a, prev))
                if r:
                    bonds.append((prev, c - 3 * length))
    labels = np.arange(len(z)).reshape(width, length, 3)
    shifts = np.array(
        [np.roll(labels, -k, axis=1).ravel() for k in range(length if periodic else 1)]
    )
    return Strip(np.array(z), tuple(bonds), shifts, 2 * length if periodic else None)


def _orbital_rotation(columns):
    """Lift a full unitary or its first columns to Fock space by adjacent rotations.

    For a thin matrix only the action on the determinant occupying the first
    columns is specified. Adjacent modes require no Jordan-Wigner string.
    """
    mat = columns.copy()
    rotations = []
    for j in range(mat.shape[1]):
        for row in range(len(mat) - 1, j, -1):
            a, b = mat[row - 1 : row + 1, j]
            if abs(b) < 1e-14:
                continue
            theta = np.arctan2(abs(b), abs(a))
            phase = np.angle(b) - np.angle(a)
            c = np.cos(theta)
            s = np.sin(theta) * np.exp(1j * phase)
            mat[row - 1 : row + 1] = (
                np.array([[c, s.conjugate()], [-s, c]]) @ mat[row - 1 : row + 1]
            )
            rotations.append((row, theta, phase))
    qc = QuantumCircuit(len(mat))
    for j, value in enumerate(mat.diagonal()):
        qc.p(float(np.angle(value)), j)
    for row, theta, phase in reversed(rotations):
        qc.append(XXPlusYYGate(2 * theta, phase + np.pi / 2), [row - 1, row])
    return qc


@dataclass(frozen=True)
class StripDrive:
    """One Jordan-Wigner qubit per site. Check ramp quality for each strip."""

    strip: Strip
    flux: float
    repulsion: float
    particles: int
    step: float = 0.1
    ramp_steps: int = 80

    def __post_init__(self):
        n = _integer(self.particles, "particles")
        if n >= self.strip.n or _real(self.step, "step") <= 0:
            raise ValueError("Use a partially filled sector and positive step")
        if _real(self.repulsion, "repulsion") < 0 or (
            _integer(self.ramp_steps, "ramp steps", 0) == 0 and self.repulsion
        ):
            raise ValueError("Use nonnegative repulsion and ramp it on if nonzero")
        w = np.linalg.eigvalsh(self.strip.hopping(self.flux))
        if w[n] - w[n - 1] < 1e-9:
            raise ValueError("The free reference has an open shell")

    def _strang(self, qc, angles):
        if not len(angles):
            return
        kinetic = _orbital_rotation(expm(-1j * self.step * self.strip.hopping(self.flux)))

        def interact(angle):
            if angle:
                for i, j in self.strip.bonds:
                    qc.cp(-float(angle), i, j)

        previous = 0.0
        for half in angles:
            interact(half + previous)
            qc.compose(kinetic, inplace=True)
            previous = half
        interact(previous)

    def prepare(self):
        """Free Slater determinant followed by a smooth, finite interaction ramp."""
        qc = QuantumCircuit(self.strip.n)
        qc.x(range(self.particles))
        u = np.linalg.eigh(self.strip.hopping(self.flux))[1][:, : self.particles]
        qc.compose(_orbital_rotation(u), inplace=True)
        if self.repulsion:
            f = (np.arange(self.ramp_steps) + 0.5) / self.ramp_steps
            self._strang(qc, self.step * self.repulsion * np.sin(np.pi * f / 2) ** 2 / 2)
        return qc

    def evolution(self, steps):
        qc = QuantumCircuit(self.strip.n)
        self._strang(qc, np.full(_integer(steps, "steps", 0), self.step * self.repulsion / 2))
        return qc

    def circuit(self, source, sign, steps, *, measure=True):
        """Apply a signed occupation phase after preparation and read all sites."""
        site = _integer(source, "source", 0)
        if site >= self.strip.n or isinstance(sign, bool) or sign not in (-1, 1):
            raise ValueError("Supply a strip site and sign +/-1")
        qc = self.prepare()
        qc.p(-sign * np.pi / 2, site)
        qc.compose(self.evolution(steps), inplace=True)
        if measure:
            qc.measure_all()
        return qc


@dataclass(frozen=True)
class StripPlan:
    """Randomized setting distribution for one integrated direction difference.

    Only for number-conserving evolution in the stated sector. Draw settings
    independently, including signs. Use an independent preparation per shot.
    """

    sources: tuple
    particles: int
    kernel: np.ndarray
    coefficients: np.ndarray
    minimum: np.ndarray
    span: np.ndarray

    @property
    def scale(self):
        """Full range of the centred single-shot score."""
        return float(2 * abs(self.kernel).sum() * self.span.sum())

    @property
    def probabilities(self):
        """Setting probabilities in time, source and sign (+, -) order."""
        w = abs(self.kernel[:, None]) * self.span[None, :]
        return np.repeat((w / (2 * w.sum()))[:, :, None], 2, axis=2)

    def schedule(self, budget, rng):
        p = self.probabilities
        return rng.multinomial(_integer(budget, "budget"), p.ravel()).reshape(p.shape)

    def radius(self, budget, alpha=0.01):
        """Two-sided Hoeffding radius including random setting selection."""
        if not 0 < _real(alpha, "alpha") < 1:
            raise ValueError("Use 0 < alpha < 1")
        return float(self.scale * np.sqrt(np.log(2 / alpha) / (2 * _integer(budget, "budget"))))

    def expected(self, columns):
        """Ideal finite-clock result from half the difference of occupation means."""
        c = np.asarray(columns)
        if (
            c.shape != (len(self.kernel), *self.coefficients.shape)
            or c.dtype.kind not in "iuf"
            or not np.isfinite(c).all()
        ):
            raise ValueError("Expected real columns in time, source, detector order")
        return float(2 * np.einsum("t,si,tsi->", self.kernel, self.coefficients, c))

    def estimate(self, shots, ones):
        """Decode totals and occupied-bit counts after checking each shot's charge.

        Aggregates alone cannot detect compensating out-of-sector events.
        Empty settings are allowed and zero-probability settings are forbidden.
        Do not pass a deterministic allocation to this randomized estimator.
        """
        n = np.asarray(shots)
        x = np.asarray(ones)
        p = self.probabilities
        if (
            n.shape != p.shape
            or x.shape != (*p.shape, self.coefficients.shape[1])
            or any(a.dtype.kind not in "iu" or np.any(a < 0) for a in (n, x))
            or n.sum() <= 0
            or np.any(n[p == 0])
            or np.any(x > n[..., None])
            or not np.array_equal(x.sum(-1), self.particles * n)
        ):
            raise ValueError("Inconsistent schedule, occupations or particle counts")
        score = (
            np.einsum("tsdi,si->tsd", x, self.coefficients)
            - n * (self.minimum + self.span / 2)[None, :, None]
        )
        reduced = np.divide(
            score[:, :, 0] - score[:, :, 1],
            self.span,
            out=np.zeros_like(score[:, :, 0]),
            where=self.span > 0,
        )
        return float(self.scale * np.sum(np.sign(self.kernel)[:, None] * reduced) / n.sum())


def strip_plan(strip, q, times, band, width, particles, *, translate=False, localized=True):
    """Construct a single-band plan using only geometry and the measurement clock.

    At fixed charge, a constant added to the source is invisible to the
    commutator. With localized=True undo mean subtraction on the source,
    retaining the normalization of the projected field. Set translate=True
    only for translation-invariant preparations and dynamics on a cylinder.
    """
    n = _integer(particles, "particles")
    if n >= strip.n:
        raise ValueError("Require a partial filling")
    if translate and not strip.circumference:
        raise ValueError("No periodic translations on this geometry")
    t, w = _clock(times, width)
    kernel = _band_kernel(t, w, _bands([band]))[0]
    # The equal-time kick commutes with every occupation.
    kernel[0] = 0.0
    f = strip.probe(q)
    source = f
    if localized:
        raw = np.exp(q * (strip.z - strip.z.real.max()))
        source = raw / np.linalg.norm(raw - raw.mean())
    shifts = strip.shifts if translate else strip.shifts[:1]
    reps = tuple(int(i) for i in np.flatnonzero(shifts.min(0) == np.arange(strip.n)))
    coeff = (source[shifts[:, reps]].T @ f[shifts].conj()).imag
    ordered = np.sort(coeff, axis=1)
    lower = ordered[:, :n].sum(1)
    span = ordered[:, -n:].sum(1) - lower
    if not span.sum() > 1e-14 or not abs(kernel).sum() > 0:
        raise ValueError("No resolvable directional phase or clock")
    return StripPlan(reps, n, kernel, coeff, lower, span)
