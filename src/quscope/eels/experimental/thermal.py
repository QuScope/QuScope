"""Finite-temperature density probes in occupation space, in hopping units.

Small-system hybrid benchmark. Preparation uses D by D matrices where D is
the fixed sector size. No eigenstates, transition lists or spectral data
enter the real-time circuit. Set hbar = 1 in the chosen energy units.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate
from qiskit.quantum_info import Operator
from scipy import sparse
from scipy.fft import dct
from scipy.sparse.linalg import expm_multiply

from .dispersion import _integer, _positive
from .lineshape import return_probability_circuit


@dataclass(frozen=True)
class LossBand:
    """Positive-loss amplitude window. The measured weight contains its square."""

    low: float
    high: float
    taper: float

    def __post_init__(self):
        if not np.isfinite([self.low, self.high, self.taper]).all() or not (
            self.low > 0 and 0 < 2 * self.taper <= self.high - self.low
        ):
            raise ValueError("Require a positive band and two non-overlapping tapers")

    def amplitude(self, energy, beta):
        """Square root of the positive dissipative response weight."""
        beta = _positive(beta, "beta")
        e = np.asarray(energy, float)
        if not np.isfinite(e).all():
            raise ValueError("Nonfinite energy")
        z = np.clip(np.minimum(e - self.low, self.high - e) / self.taper, 0, 1)
        return np.sin(np.pi * z / 2) ** 2 * np.sqrt(-np.expm1(-beta * np.maximum(e, 0)))


def thermal_root(hamiltonian, beta):
    """Compute exp(-beta H/2)/sqrt(Z) by sparse multiplication in a real sector."""
    beta = _positive(beta, "beta")
    h = _check_h(hamiltonian)
    h = h - sparse.eye(h.shape[0], format="csr") * h.diagonal().mean()
    a = expm_multiply((-beta / 2) * h, np.eye(h.shape[0]))
    return _normalized(a)[0]


def _check_h(hamiltonian):
    h = sparse.csr_matrix(hamiltonian)
    if h.shape[0] == 0 or h.shape[0] != h.shape[1] or np.iscomplexobj(h.data):
        raise ValueError("Expected a nonempty real square Hamiltonian")
    if not np.isfinite(h.data).all() or np.max(abs((h - h.T).data), initial=0) > 1e-12:
        raise ValueError("Expected a finite real symmetric Hamiltonian")
    return h.astype(float, copy=False)


def _normalized(x):
    square = np.vdot(x, x).real
    if not np.isfinite(square) or square <= 1e-24:
        raise ValueError("Unresolved or nonfinite probe norm")
    return x / np.sqrt(square), float(square)


def gap_bound(hamiltonian):
    """Gershgorin enclosure of every absolute energy difference."""
    h = _check_h(hamiltonian)
    diag = h.diagonal()
    radius = np.asarray(abs(h).sum(axis=1)).ravel() - abs(diag)
    return float(max(diag + radius) - min(diag - radius))


def loss_coefficients(band, beta, scale, degree):
    """Chebyshev projection of the amplitude window at oversampled cosine nodes."""
    n = _integer(degree, "degree")
    scale = _positive(scale, "scale")
    size = max(4096, 4 * (n + 1))
    x = scale * np.cos(np.pi * (np.arange(size) + 0.5) / size)
    c = dct(band.amplitude(x, beta), type=2)[: n + 1] / size
    c[0] /= 2
    return c


def _filter(h, a, c, scale):
    # L = H (.) - (.) H. Transposing is sufficient for the real symmetric H.
    def apply(x):
        return (h @ x - (h @ x.T).T) / scale

    prev, cur = a, apply(a)
    acc = c[0] * prev + c[1] * cur
    for coeff in c[2:]:
        prev, cur = cur, 2 * apply(cur) - prev
        acc += coeff * cur
    return acc


def density_probe(hamiltonian, root, density, *, band=None, beta=None, degree=1024):
    """Return a normalized matrix A and its weight before normalization.

    A[f,i] in the occupation basis is D sqrt(rho) for a diagonal density D.
    The optional loss filter acts on A with a polynomial in the commutator.
    Supply the same beta used in thermal_root. Very weak windows can amplify
    polynomial leakage. Check convergence and retain the unnormalized weight.
    """
    h = _check_h(hamiltonian)
    r, d = np.asarray(root), np.asarray(density)
    if r.shape != h.shape or d.shape != (len(r),) or not np.isfinite(d).all():
        raise ValueError("Expected a thermal matrix and a diagonal probe in the same sector")
    if not np.isclose(np.vdot(r, r).real, 1, atol=1e-10, rtol=0):
        raise ValueError("Thermal matrix must have unit Frobenius norm")
    a = d[:, None] * r
    if band is not None:
        if beta is None:
            raise ValueError("A loss filter requires inverse temperature")
        scale = gap_bound(h)
        c = loss_coefficients(band, beta, scale, degree)
        a = _filter(h, a, c, scale)
    return _normalized(a)


def thermal_return_circuit(preparation, evolution, *, measure=True):
    """Realize vec(A) -> vec(U A U†) with the physical register first.

    Supply a unitary preparing A.flatten(order='F') on equal-size registers.
    Evolution acts on one copy. Its partner must be complex conjugated,
    including the order of gates and any basis permutation.
    """
    n = evolution.num_qubits
    if preparation.num_qubits != 2 * n or n == 0 or evolution.num_clbits:
        raise ValueError("Require two matching registers and a unitary evolution")
    pair = QuantumCircuit(2 * n)
    pair.compose(evolution, range(n), inplace=True)
    # Complex conjugation preserves the order. For the symmetric phase
    # and exchange primitives it equals the inverse of each gate.
    for inst in evolution.data:
        if inst.operation.name in {"reset", "initialize", "measure"}:
            raise ValueError("Evolution must be unitary")
        wires = [evolution.find_bit(bit).index + n for bit in inst.qubits]
        op = inst.operation
        if op.name in {"cx", "cz", "x", "h", "swap", "ry"}:
            pair.append(op, wires)
        elif op.name in {"p", "cp", "rx", "rz", "rzz", "rxx", "ryy"}:
            pair.append(op.inverse(), wires)
        elif isinstance(op, XXPlusYYGate) and op.params[1] == 0:
            pair.append(op.inverse(), wires)
        else:
            pair.unitary(Operator(op).data.conj(), wires)
    pair.global_phase -= evolution.global_phase
    return return_probability_circuit(preparation, pair, measure=measure)


def _spin_basis(n, count):
    return np.array(sorted(sum(1 << s for s in c) for c in combinations(range(n), count)))


@dataclass(frozen=True)
class HubbardLadder:
    """Open two-leg ladder. Up-spin bits precede down-spin bits in Qiskit.

    Energy unit is positive leg hopping. Use a balanced fixed spin sector.
    Site x + leg * length labels the two rows. No periodic links.
    """

    length: int
    per_spin: int
    interaction: float
    rung: float = 1.0

    def __post_init__(self):
        _integer(self.length, "length", 2)
        _integer(self.per_spin, "per_spin")
        if self.per_spin >= self.sites or not np.isfinite([self.interaction, self.rung]).all():
            raise ValueError("Check filling and Hubbard couplings")

    @property
    def sites(self):
        return 2 * self.length

    @property
    def links(self):
        return [(i, i + 1, 1.0) for i in range(self.sites - 1) if (i + 1) % self.length] + [
            (i, i + self.length, self.rung) for i in range(self.length)
        ]

    @property
    def states(self):
        b = _spin_basis(self.sites, self.per_spin)
        return (b[:, None] * (1 << self.sites) + b).ravel()

    @property
    def occupation(self):
        b = _spin_basis(self.sites, self.per_spin)
        return (b[:, None] >> np.arange(self.sites)) & 1

    def density(self, qx, qy):
        """Sum exp(i q·r) (n_r - N/L), q in radians per site.

        For an open cluster a general q can retain an elastic component.
        The positive loss band removes it in the converged limit.
        """
        if not np.isfinite([qx, qy]).all():
            raise ValueError("Nonfinite momentum")
        i = np.arange(self.sites)
        w = np.exp(1j * (qx * (i % self.length) + qy * (i // self.length)))
        x = (self.occupation - self.per_spin / self.sites) @ w
        return np.real_if_close((x[:, None] + x).ravel())

    def matrix(self):
        """Sparse occupation matrix generated without a spectrum or eigenvectors."""
        b = _spin_basis(self.sites, self.per_spin)
        index = {int(state): i for i, state in enumerate(b)}
        hop = np.zeros((len(b), len(b)))
        for i, state in enumerate(b.tolist()):
            for a, z, strength in self.links:
                if ((state >> a) ^ (state >> z)) & 1:
                    mask = (1 << z) - (1 << (a + 1))
                    j = index[state ^ (1 << a) ^ (1 << z)]
                    hop[j, i] = -strength * (-1) ** (state & mask).bit_count()
        v = self.interaction * (self.occupation @ self.occupation.T).ravel()
        return sparse.kronsum(
            sparse.csr_matrix(hop), sparse.csr_matrix(hop), format="csr"
        ) + sparse.diags(v, dtype=float)

    def spin_step(self, dt):
        """One palindromic sweep of signed hopping gates on one spin register."""
        dt = _positive(dt, "dt")
        step = QuantumCircuit(self.sites)
        links = self.links
        for i, (a, z, strength) in enumerate(links + links[-2::-1]):
            if strength == 0:
                continue
            for middle in range(a + 1, z):
                step.cz(a, middle)
            angle = -strength * dt * (2 if i == len(links) - 1 else 1)
            step.append(XXPlusYYGate(angle), [a, z])
            for middle in reversed(range(a + 1, z)):
                step.cz(a, middle)
        return step

    def step(self, dt):
        """Second-order evolution for dimensionless time dt on one copy."""
        n = self.sites
        spin = self.spin_step(dt)
        qc = QuantumCircuit(2 * n)
        for repeat in range(2):
            if self.interaction:
                for i in range(n):
                    qc.cp(-self.interaction * dt / 2, i, i + n)
            if repeat == 0:
                qc.compose(spin, range(n), inplace=True)
                qc.compose(spin, range(n, 2 * n), inplace=True)
        return qc

    def sector_step(self, dt):
        """Contract the Qiskit spin gates and the two onsite phase layers."""
        b = _spin_basis(self.sites, self.per_spin)
        full = Operator(self.spin_step(dt)).data
        u = full[np.ix_(b, b)]
        phase = np.exp(
            -0.5j * dt * self.interaction * (self.occupation @ self.occupation.T).ravel()
        )
        return phase[:, None] * np.kron(u, u) * phase[None, :]


def return_amplitude(probe, propagator):
    """Contract the doubled unitary in the conserved sector without a Kronecker matrix."""
    a, u = np.asarray(probe), np.asarray(propagator)
    if a.ndim != 2 or a.shape != u.shape or a.shape[0] != a.shape[1]:
        raise ValueError("Expected equal square matrices")
    if not np.isclose(np.vdot(a, a).real, 1, atol=1e-10, rtol=0):
        raise ValueError("Expected a normalized probe")
    return complex(np.vdot(a, u @ a @ u.conj().T))
