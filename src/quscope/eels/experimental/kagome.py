"""Directional charge loss from local kicks on a spin-polarized kagome star.

The 12 site occupations are qubits 0..11 (little endian). Hopping, bond
length and hbar are one. No measured tensor or many-body eigenstate is an
input. The drive is a one-body Slater preparation and an interaction ramp.
"""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate
from scipy.linalg import expm

from .cross_response import _real
from .dispersion import _integer

SOURCES = (0, 6)
# Each triangle goes counterclockwise. The hexagon has the opposite circulation.
BONDS = tuple(
    (u, v) for j in range(6) for u, v in [(j, j + 6), (j + 6, (j + 1) % 6), ((j + 1) % 6, j)]
)


def star_sites():
    """Hexagon and outward tips in bond-length units."""
    theta = np.arange(6) * np.pi / 3
    inner = np.column_stack((np.cos(theta), np.sin(theta)))
    return np.vstack([inner, inner + np.roll(inner, -1, axis=0)])


def magnetic_hopping(flux):
    """Return the one-body matrix for phase flux/3 on each oriented link."""
    phi = _real(flux, "triangle phase")
    h = np.zeros((12, 12), complex)
    for u, v in BONDS:
        h[v, u] = -np.exp(1j * phi / 3)
    return h + h.conj().T


def _orbital_rotation(columns):
    """Lift a full unitary or its first columns to Fock space by adjacent rotations.

    For a thin matrix only the action on the determinant occupying the first
    columns is specified. Adjacent modes require no Jordan-Wigner string.
    """
    mat = columns.copy()
    rotations = []
    for j in range(mat.shape[1]):
        for row in range(11, j, -1):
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
    qc = QuantumCircuit(12)
    for j, value in enumerate(mat.diagonal()):
        qc.p(float(np.angle(value)), j)
    for row, theta, phase in reversed(rotations):
        qc.append(XXPlusYYGate(2 * theta, phase + np.pi / 2), [row - 1, row])
    return qc


def _interaction(qc, angle):
    if angle:
        for u, v in BONDS:
            qc.cp(-angle, u, v)


def _sites(value):
    n = _integer(value, "particles")
    if n >= 12:
        raise ValueError("Use 1 to 11 spin-polarized fermions")
    return n


@dataclass(frozen=True)
class KagomeDrive:
    """Uniform spinless t-V model with a chiral hopping phase per triangle.

    The initial determinant must have a one-body gap. The smooth finite ramp
    need not reach the interacting ground state. Validate this independently.
    """

    flux: float
    repulsion: float
    particles: int = 4
    step: float = 0.1
    ramp_steps: int = 80
    potential: tuple | None = None

    def one_body(self):
        """A static potential is allowed. Without C6 symmetry acquire every source."""
        h = magnetic_hopping(self.flux)
        if self.potential is not None:
            v = _coords(self.potential)
            if len(v) != 12:
                raise ValueError("Require 12 on-site potentials")
            h += np.diag(v)
        return h

    @property
    def orbit_reuse(self):
        """Whether the specified Hamiltonian respects rotation by one sixth of a turn."""
        h = self.one_body()
        k = _indices()[1]
        return bool(np.allclose(h, h[np.ix_(k, k)], rtol=0, atol=1e-12))

    @property
    def sources(self):
        return SOURCES if self.orbit_reuse else tuple(range(12))

    def __post_init__(self):
        _real(self.flux, "flux")
        if _real(self.repulsion, "repulsion") < 0 or _real(self.step, "step") <= 0:
            raise ValueError("Use nonnegative repulsion and positive time step")
        _sites(self.particles)
        _integer(self.ramp_steps, "ramp steps", 0)
        if self.repulsion and not self.ramp_steps:
            raise ValueError("Interacting preparations need a nonzero ramp")
        w = np.linalg.eigvalsh(self.one_body())
        if w[self.particles] - w[self.particles - 1] < 1e-9:
            raise ValueError("Open shell at this flux. Choose a gapped initial filling.")

    def _kinetic(self):
        return _orbital_rotation(expm(-1j * self.step * self.one_body()))

    def prepare(self):
        """Prepare a Slater determinant, then turn on the repulsion smoothly."""
        qc = QuantumCircuit(12)
        qc.x(range(self.particles))
        orbitals = np.linalg.eigh(self.one_body())[1][:, : self.particles]
        qc.compose(_orbital_rotation(orbitals), inplace=True)
        if self.repulsion:
            kinetic = self._kinetic()
            last = 0.0
            for i in range(self.ramp_steps):
                f = (i + 0.5) / self.ramp_steps
                half = self.repulsion * self.step * np.sin(np.pi * f / 2) ** 2 / 2
                _interaction(qc, last + half)
                qc.compose(kinetic, inplace=True)
                last = half
            _interaction(qc, last)
        return qc

    def evolution(self, steps):
        """Symmetric splitting of exact quadratic motion and density interactions."""
        steps = _integer(steps, "steps", 0)
        qc = QuantumCircuit(12)
        if steps:
            kinetic = self._kinetic()
            half = self.step * self.repulsion / 2
            _interaction(qc, half)
            for j in range(steps):
                qc.compose(kinetic, inplace=True)
                _interaction(qc, half if j == steps - 1 else 2 * half)
        return qc

    def circuit(self, source, sign, steps, *, measure=True):
        """Kick exp(-i sign pi n_source/2), propagate and measure all occupations."""
        site = _integer(source, "source", 0)
        if site >= 12 or isinstance(sign, bool) or sign not in (-1, 1):
            raise ValueError("Supply a site 0..11 and sign +/-1")
        qc = self.prepare()
        qc.p(-sign * np.pi / 2, site)
        qc.compose(self.evolution(steps), inplace=True)
        if measure:
            qc.measure_all()
        return qc


def _coords(x):
    a = np.asarray(x)
    if a.ndim != 1 or a.dtype.kind not in "iuf" or not a.size or not np.isfinite(a).all():
        raise ValueError("Use a nonempty vector of real coordinates")
    return a.astype(float)


def side_probes(q, *, face=1):
    """Normalized inelastic weights exp(q(face*x + i*y)), with q positive.

    Project out the uniform density, which cannot excite a fixed-number
    cluster. For the reverse momentum take the complex conjugate. A face
    of zero is a spatially uniform plane-wave control.
    """
    q = _coords(q)
    if np.any(q <= 0) or isinstance(face, bool) or face not in (-1, 0, 1):
        raise ValueError("Positive momentum magnitudes and face -1, 0 or 1 required")
    x, y = star_sites().T
    weights = np.expm1(q[:, None] * (face * x - max(face * x) + 1j * y))
    weights -= weights.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(weights, axis=1)
    if np.any(norm < 1e-13):
        raise ValueError("No resolvable inelastic component")
    return weights / norm[:, None]


def _indices():
    j = np.arange(12)
    return 6 * (j // 6) + (j[None, :] + np.arange(6)[:, None]) % 6


def orbit_coefficients(probes):
    """Coefficients for contracting a C6-equivariant response from sources 0 and 6.

    The input has shape (number of probes,12). The output has shape
    (number of probes,2,12) with source orbit before detector index.
    """
    f = np.asarray(probes, complex)
    if f.ndim != 2 or not len(f) or f.shape[1] != 12 or not np.isfinite(f).all():
        raise ValueError("Supply finite probes of shape (q,12)")
    rotated = f[:, _indices()]
    return np.einsum("qri,qro->qoi", rotated.conj(), rotated[:, :, SOURCES])


def orbit_matrix(columns):
    """Expand response[...,source orbit,detector] to [...,detector,source]."""
    c = np.asarray(columns)
    if c.shape[-2:] != (2, 12) or c.dtype.kind not in "iuf" or not np.isfinite(c).all():
        raise ValueError("Expected a real pair of source columns per time")
    out = np.empty(c.shape[:-2] + (12, 12), float)
    for mapping in _indices():
        for j, src in enumerate(SOURCES):
            out[..., mapping, mapping[src]] = c[..., j, :]
    return out


def kick_columns(records):
    """Return the retarded columns [source,detector] for one time and shot counts.

    Use 0+,0-,6+,6- or all 12 sources in increasing order (+ then -).
    Transpose all-source columns for unrestricted_bands. No symmetry or noise
    correction is applied to measured counts. Ideal response requires C6
    symmetry of both the initial state and the propagation for orbit reuse.
    """
    if len(records) not in (4, 24):
        raise ValueError("Four or 24 signed records required per time")
    means = []
    shots = []
    for record in records:
        count = 0
        values = np.zeros(12)
        for word, num in record.items():
            if not isinstance(word, str) or len(word) != 12 or set(word) - set("01"):
                raise ValueError("Use 12-bit measurement strings")
            num = _integer(num, "count", 0)
            values += num * ((int(word, 2) >> np.arange(12)) & 1)
            count += num
        if not count:
            raise ValueError("Empty count record")
        means.append(values / count)
        shots.append(count)
    means = np.reshape(means, (-1, 2, 12))
    return (means[:, 0] - means[:, 1]) / 2, np.reshape(shots, (-1, 2))


def _clock(times, width):
    t = _coords(times)
    if (
        t.size < 2
        or t[0] != 0
        or t[1] <= 0
        or not np.allclose(t, np.arange(len(t)) * t[1], rtol=1e-11, atol=1e-13)
        or _real(width, "Gaussian width") <= 0
    ):
        raise ValueError("Use a uniform clock from zero and a positive standard deviation")
    window = np.exp(-0.5 * (t * width) ** 2) * t[1]
    window[[0, -1]] *= 0.5
    return t, window


def loss_pair(columns, probes, times, energies, width):
    """Gaussian-filtered causal losses for opposite momenta (probe,energy).

    Output is S_s(E) minus S_{-s}(-E) after broadening in a stationary ground
    state. No positivity clipping. The two curves share all shot records.
    """
    t, window = _clock(times, width)
    energy = _coords(energies)
    c = np.asarray(columns)
    if c.shape != (len(t), 2, 12) or c.dtype.kind not in "iuf" or not np.isfinite(c).all():
        raise ValueError("Expected real (time,2,12) columns")
    response = np.einsum("qoi,toi->qt", orbit_coefficients(probes), c)
    kernel = window[:, None] * np.exp(1j * np.outer(t, energy)) / np.pi
    return tuple(-(r @ kernel).imag for r in (response, response.conj()))


@dataclass(frozen=True)
class DirectionBands:
    difference: np.ndarray
    radius: np.ndarray
    signs: np.ndarray


def directional_bands(
    columns, shots, probes, times, bands, width, *, alpha=0.01, family=1, particles=None
):
    """Exact integration of the finite-time contrast numerator with a shot bound.

    Output shape (probe,band). Independent shots across signs, sources and
    times. Correlations of detector bits in one shot are included via their
    joint score range. Only pass particles for an exactly fixed sector. The
    default permits leakage. Family counts additional simultaneous scans.
    """
    t, window = _clock(times, width)
    b = _bands(bands)
    n = np.asarray(shots)
    c = np.asarray(columns)
    family = _integer(family, "family")
    if not 0 < _real(alpha, "alpha") < 1:
        raise ValueError("Use a probability in (0,1)")
    if (
        c.shape != (len(t), 2, 12)
        or c.dtype.kind not in "iuf"
        or not np.isfinite(c).all()
        or n.shape != (len(t), 2, 2)
        or n.dtype.kind not in "iu"
        or np.any(n < 1)
    ):
        raise ValueError("Invalid columns or shot totals")
    coeff = orbit_coefficients(probes).imag
    kernel = _band_kernel(t, window, b)
    diff = 2 * np.einsum("qoi,toi,bt->qb", coeff, c, kernel, optimize=True)
    span = _span(coeff, particles)
    variance = np.einsum("qo,bt,to->qb", span**2, kernel**2, (1 / n).sum(-1))
    radius = np.sqrt(0.5 * np.log(2 * family * diff.size / alpha) * variance)
    return DirectionBands(diff, radius, np.where(abs(diff) > radius, np.sign(diff), 0).astype(int))


def _bands(bands):
    b = np.asarray(bands)
    if (
        b.ndim != 2
        or b.shape[1] != 2
        or not len(b)
        or b.dtype.kind not in "iuf"
        or not np.isfinite(b).all()
        or np.any(b[:, 0] < 0)
        or np.any(b[:, 0] >= b[:, 1])
    ):
        raise ValueError("Use ordered nonnegative band edges")
    return b.astype(float)


def _band_kernel(t, window, b):
    # Integral of cos(E t) over each requested interval including t = 0.
    edges = b[:, :, None] * np.sinc(b[:, :, None] * t / np.pi)
    return -window[None, :] * np.diff(edges, axis=1)[:, 0, :] / np.pi


def _span(coeff, particles):
    if particles is None:
        return abs(coeff).sum(-1)
    k = _sites(particles)
    scores = np.sort(coeff, axis=-1)
    return scores[:, :, -k:].sum(-1) - scores[:, :, :k].sum(-1)


def band_allocation(probes, times, bands, width, budget, *, particles=None):
    """Integer shots per (time,source orbit,sign) for a fixed total budget.

    Minimize the sum of squared Hoeffding radii in the continuous relaxation.
    Reserve one trial everywhere and apportion the rest by largest remainder.
    Must be chosen independently of the trial outcomes. This optimizes shot
    allocation, not circuit depth or device time.
    """
    t, window = _clock(times, width)
    b = _bands(bands)
    total = _integer(budget, "budget", 4 * len(t))
    span = _span(orbit_coefficients(probes).imag, particles)
    k = _band_kernel(t, window, b)
    w = np.linalg.norm(k, axis=0)[:, None] * np.linalg.norm(span, axis=0)
    w = np.repeat(w[:, :, None], 2, axis=2)
    if w.max() <= 0:
        raise ValueError("No directional weight")
    real = w * (total - w.size) / w.sum()
    shots = 1 + np.floor(real).astype(int)
    order = np.argsort(-(real - np.floor(real)).ravel(), kind="stable")
    shots.ravel()[order[: total - shots.sum()]] += 1
    return shots


def unrestricted_bands(matrices, probes, times, bands, width):
    """Full-source fallback when the initial state or Hamiltonian breaks C6.

    Supply all twelve source pairs as a retarded response with indices
    [time,detector,source]. Return the signed areas without a shot bound.
    """
    t, window = _clock(times, width)
    f = np.asarray(probes, complex)
    c = np.asarray(matrices)
    b = _bands(bands)
    if (
        c.shape != (len(t), 12, 12)
        or c.dtype.kind not in "iuf"
        or not np.isfinite(c).all()
        or f.ndim != 2
        or f.shape[1] != 12
        or not len(f)
        or not np.isfinite(f).all()
    ):
        raise ValueError("Full real time response and 12-site probes required")
    im = np.einsum("qi,tij,qj->qt", f.conj(), c, f, optimize=True).imag
    return 2 * im @ _band_kernel(t, window, b).T


def circular_response(columns, times, energies, width):
    """Complex retarded dipole response in the two circular channels.

    Return an array [2,energy] for normalized x +/- i y dipoles. Absolute
    permittivity requires an additional volume, charge and energy convention.
    """
    t, window = _clock(times, width)
    e = _coords(energies)
    c = np.asarray(columns)
    if c.shape != (len(t), 2, 12) or c.dtype.kind not in "iuf" or not np.isfinite(c).all():
        raise ValueError("Expected real (time,2,12) columns")
    dipole = star_sites() @ np.array([1, 1j])
    dipole /= np.linalg.norm(dipole)
    weights = orbit_coefficients([dipole, dipole.conj()])
    response = np.einsum("qoi,toi->qt", weights, c)
    return (response * window[None, :]) @ np.exp(1j * np.outer(t, e))


def effective_hall(response, *, scale, background=1.0):
    """Illustrative local embedding, with epsilon_s = background - scale * chi_s.

    Return epsilon, g and the strict absorption mask for hall_surface.
    The screening scale must be given externally. No values are clipped.
    The finite-cluster dipolar response is not a calibrated bulk tensor.
    """
    r = np.asarray(response, complex)
    if (
        r.ndim != 2
        or r.shape[0] != 2
        or r.shape[1] == 0
        or not np.isfinite(r).all()
        or _real(scale, "scale") <= 0
        or _real(background, "background") <= 0
    ):
        raise ValueError("Require two response channels and positive embedding parameters")
    plus, minus = background - scale * r
    return (plus + minus) / 2, (minus - plus) / 2, (plus.imag > 0) & (minus.imag > 0)
