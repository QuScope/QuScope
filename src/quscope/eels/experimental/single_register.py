"""One-register readout of a reciprocal thermal density response.

Use a common operator Krylov space for all spatial probes. The projected
generator is a small, real, symmetric matrix. Its eigenpairs give frequencies
and probe coefficients shared by the whole scan. The optional partition
measures the same probability with circuits of at most two qubits.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, UCRYGate

from .dispersion import _integer
from .thermal import _check_h


def _real(values):
    a = np.asarray(values)
    if np.iscomplexobj(a) or not np.isfinite(a).all():
        raise ValueError("Require finite real input")
    return a.astype(float, copy=False)


@dataclass(frozen=True)
class ProjectedResponse:
    """A single reduced operator space, independent of time and momentum.

    energies are in the units of H. Couplings have shape [mode, site].
    The common support and real couplings ensure the unnormalized complex
    return is even in q, including at finite projection order.
    """

    energies: np.ndarray
    couplings: np.ndarray
    dimensions: tuple

    def weights(self, q):
        """Nonnegative modal weights before dividing by the probe weight."""
        q = _real(q)
        if q.ndim > 1:
            raise ValueError("Use a scalar or vector of momenta")
        phases = np.exp(1j * q[..., None] * np.arange(self.couplings.shape[1]))
        return abs(phases @ self.couplings.T) ** 2


def project_commutator(hamiltonian, probes, blocks, *, rtol=1e-11):
    """Project [H, .] onto span of up to 'blocks' iterates of all local probes.

    Supply real occupation-space matrices B with shape [site, D, D], including
    their original amplitudes. This is a classical reduction, with storage
    proportional to D² times the number of retained directions. It does not
    form a D² by D² Liouvillian. The tolerance deflates numerical dependencies
    in each new block. Check convergence by increasing blocks.
    """
    h = _check_h(hamiltonian)
    p = _real(probes)
    if p.ndim != 3 or p.shape[1:] != h.shape or not len(p):
        raise ValueError("Expected real local probes [site, D, D]")
    order = _integer(blocks, "blocks")
    if not 0 < rtol < 1:
        raise ValueError("Invalid rank tolerance")
    a = p.reshape(len(p), -1).T
    space = np.empty((a.shape[0], 0))
    images = []
    ranks = []
    x = a.copy()
    for j in range(order):
        scale = np.linalg.norm(x)
        if scale == 0:
            break
        for _ in range(2):
            x -= space @ (space.T @ x)
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        free = a.shape[0] - space.shape[1]
        u = u[:, : min(int(np.sum(s > rtol * scale)), free)]
        if not u.shape[1]:
            break
        b = u.T.reshape(-1, *h.shape)
        image = np.stack([h @ v - (h @ v.T).T for v in b]).reshape(len(b), -1).T
        images.append(image)
        space = np.column_stack((space, u))
        ranks.append(space.shape[1])
        if space.shape[1] == a.shape[0] or j + 1 == order:
            break
        x = image.copy()
    if not ranks:
        raise ValueError("No nonzero probe directions")
    small = space.T @ np.hstack(images)
    e, v = np.linalg.eigh(0.5 * (small + small.T))
    coupling = v.T @ (space.T @ a)
    error = np.linalg.norm(coupling.T @ coupling - a.T @ a)
    if error > max(1e-10, 5 * rtol) * np.linalg.norm(a.T @ a):
        raise ArithmeticError("Lost a probe direction")
    return ProjectedResponse(e, coupling, tuple(ranks))


def _distribution(weights):
    p = _real(weights)
    if p.ndim != 1 or len(p) < 1 or p.min() < 0 or not np.isfinite(p.sum()) or p.sum() <= 0:
        raise ValueError("Expected a nonnegative nonempty distribution")
    return p / p.sum()


def coherent_return(energies, weights, time, *, measure=True):
    """Direct binary encoding with preparation and inverse on one register.

    No ancilla or second copy. time uses reciprocal energy units. The same
    preparation serves all times, with padding modes at zero probability.
    """
    e = _real(energies)
    p = _distribution(weights)
    if e.shape != p.shape or not np.isfinite(time):
        raise ValueError("Check mode energies and time")
    width = max(1, (len(e) - 1).bit_length())
    pad = 2**width - len(e)
    prep = QuantumCircuit(width)
    # Multiplexed rotations of subtree masses preserve small real components.
    full = np.pad(p, (0, pad))
    for bit in reversed(range(width)):
        left, right = np.sqrt(full.reshape(-1, 2, 1 << bit).sum(axis=2)).T
        theta = 2 * np.arctan2(right, left)
        if bit == width - 1:
            prep.ry(theta[0], bit)
        else:
            prep.append(UCRYGate(theta.tolist()), list(range(bit, width)))
    qc = prep.copy()
    qc.append(DiagonalGate(np.exp(-1j * time * np.pad(e - e[0], (0, pad)))), range(width))
    qc.compose(prep.inverse(), inplace=True)
    if measure:
        qc.measure_all()
    return qc


@dataclass(frozen=True)
class InterferenceGroup:
    modes: tuple
    coefficient: float
    probabilities: tuple

    @property
    def width(self):
        return len(self.modes) - 1

    def phases(self, energies, time):
        e = _real(energies)
        if e.ndim != 1 or not np.isfinite(time) or max(self.modes) >= len(e):
            raise ValueError("Check frequencies and time")
        return -time * (e[list(self.modes[1:])] - e[self.modes[0]])

    def circuit(self, angles, *, measure=True):
        """Return test on one edge or a triangle. Accept numeric or symbolic phases.

        The triangle state has amplitudes sqrt(p) on 00, 01, 10 and zero on
        11. A real Schmidt preparation uses one CX. Independent Z rotations
        give both relative phases. The inverse uses one more CX.
        """
        if len(angles) != self.width or self.width not in (1, 2):
            raise ValueError("Wrong number of relative phases")
        prep = QuantumCircuit(self.width)
        if self.width == 1:
            prep.h(0)
        else:
            x, y, z = np.sqrt(self.probabilities)
            left, s, right = np.linalg.svd([[x, z], [y, 0.0]])
            right = right.T
            for r in (left, right):
                if np.linalg.det(r) < 0:
                    r[:, 1] *= -1
                    s[1] *= -1
            prep.ry(2 * np.arctan2(s[1], s[0]), 0)
            prep.cx(0, 1)
            for i, r in enumerate((left, right)):
                prep.ry(2 * np.arctan2(r[1, 0], r[0, 0]), i)
        qc = prep.copy()
        for i, phi in enumerate(angles):
            qc.rz(phi, i)
        qc.compose(prep.inverse(), inplace=True)
        if measure:
            qc.measure_all()
        return qc


@dataclass(frozen=True)
class InterferencePlan:
    """Estimate R = 1 - sum(coefficients * nonzero frequencies)."""

    groups: tuple
    shots: np.ndarray
    discarded: float

    @property
    def coefficients(self):
        return np.array([g.coefficient for g in self.groups])

    @property
    def squared_range(self):
        """Sum of squared independent one-shot ranges for Hoeffding bounds."""
        return float(np.sum(self.coefficients**2 / self.shots))

    def estimate(self, zero_hits):
        """Unclipped linear estimate and a separate bound on dropped pairs."""
        x = np.asarray(zero_hits)
        if (
            x.shape != self.shots.shape
            or (x.size and x.dtype.kind not in "iu")
            or np.any(x < 0)
            or np.any(x > self.shots)
        ):
            raise ValueError("Expected one valid integer all-zero count per group")
        return float(1 - self.coefficients @ (1 - x / self.shots))


def _allocate(widths, total):
    if total < len(widths):
        raise ValueError("Not enough shots to cover the active terms")
    quota = (total - len(widths)) * widths / widths.sum()
    counts = 1 + np.floor(quota).astype(int)
    counts[np.argsort(counts - quota, kind="stable")[: total - counts.sum()]] += 1
    return counts


def interference_plan(weights, shots, *, triangles=True, discard=0.0):
    """Partition the pair terms of an intensity, using weights alone.

    Each pair i,j contributes 4 p_i p_j sin²((E_i-E_j)t/2) to 1-R.
    Three edges can be measured together for a penalty (sum p_i)².
    Greedily take disjoint edge sets that lower the sum of ranges.
    Allocate independent shots in proportion to ranges after reserving
    one per group. A tiny optional discard budget bounds the *absolute*
    loss per probability. It must be propagated through the scan.
    """
    p = _distribution(weights)
    total = _integer(shots, "shots")
    if not 0 <= discard < 1:
        raise ValueError("Invalid discard budget")
    positive = np.flatnonzero(p > 0).tolist()
    costs = {(i, j): float(4 * p[i] * p[j]) for i, j in combinations(positive, 2)}
    used = 0.0
    for edge in sorted(costs, key=costs.get):
        if used + costs[edge] > discard:
            break
        used += costs.pop(edge)
    groups = []
    if triangles:
        candidates = []
        for tri in combinations(positive, 3):
            edges = tuple(combinations(tri, 2))
            if all(edge in costs for edge in edges):
                mass = float(p[list(tri)].sum())
                gain = sum(costs[e] for e in edges) - mass**2
                if gain > 0:
                    candidates.append((-gain, tri, edges, mass))
        for _, tri, edges, mass in sorted(candidates):
            if all(e in costs for e in edges):
                for e in edges:
                    del costs[e]
                groups.append(InterferenceGroup(tri, mass**2, tuple(p[list(tri)] / mass)))
    groups.extend(InterferenceGroup(edge, c, (0.5, 0.5)) for edge, c in costs.items())
    if not groups:
        return InterferencePlan((), np.array([], int), float(used))
    if total < len(groups):
        raise ValueError("Need at least one shot per group")
    widths = np.array([g.coefficient for g in groups])
    counts = _allocate(widths, total)
    return InterferencePlan(tuple(groups), counts, float(used))


def interference_scan(
    rule, estimates, squared_ranges, *, discarded=0.0, families=1, alpha=0.01, tolerance=0.0
):
    """Reconstruct cold-minus-warm changes on a finite grid.

    Inputs are [temperature, node, time]. The simultaneous radius assumes
    independent stationary shots at each setting and fixed known weights.
    Numerical tolerance is per change. Hardware errors require separate
    controls. The same anchor observations can serve all requested momenta.
    """
    from .momentum import MomentumReturn

    m = _integer(families, "families")
    if not 0 < alpha < 1 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid uncertainty settings")
    recon = rule.interpolate(estimates)
    variance = np.broadcast_to(_real(squared_ranges), np.shape(estimates))
    bias = np.broadcast_to(_real(discarded), np.shape(estimates))
    if np.any(variance < 0) or np.any(bias < 0):
        raise ValueError("Invalid error budgets")
    a = rule.coefficients
    delta = recon[1] - recon[0]
    radius = np.sqrt(
        0.5 * np.log(2 * delta.size * m / alpha) * np.einsum("bqj,bjt->qt", a * a, variance)
    )
    radius += np.einsum("bqj,bjt->qt", abs(a), bias)
    signs = np.where(abs(delta) > radius + tolerance, np.sign(delta), 0).astype(int)
    return MomentumReturn(delta, radius, signs, (signs.min(axis=1) < 0) & (signs.max(axis=1) > 0))


@dataclass(frozen=True)
class RamseyScan:
    """One temperature, using the same Ramsey counts at all five nodes."""

    gaps: np.ndarray
    coefficients: np.ndarray
    shots: np.ndarray

    def angles(self, time):
        if not np.isfinite(time):
            raise ValueError("Invalid evolution time")
        return self.gaps * time


def shared_ramsey(energies, weights, interpolation, shots, *, focus=None, fraction=0.0):
    """Measure each distinct mode pair once and reuse its phase across q.

    Supply modal weights [node,mode] and the corresponding temperature's
    interpolation coefficients [target,node]. A signal budget is allocated
    according to each pair's Euclidean coefficient norm on the target grid.
    This minimizes the continuous sum of Hoeffding variance proxies. The
    five-node rule is applied before computing the range of shared shots.
    Optionally mix in a fraction of the allocation minimizing the proxy at
    one target grid index, chosen before collecting any outcomes.
    """
    e = _real(energies)
    w = _real(weights)
    a = _real(interpolation)
    n = _integer(shots, "shots")
    if (
        e.ndim != 1
        or not len(e)
        or w.ndim != 2
        or w.shape[1] != len(e)
        or a.ndim != 2
        or a.shape[1] != len(w)
        or not a.size
        or np.any(w < 0)
        or np.any(w.sum(1) <= 0)
    ):
        raise ValueError("Check frequencies, weights and interpolation shape")
    p = w / w.sum(axis=1, keepdims=True)
    i, j = np.triu_indices(len(e), 1)
    c = a @ (4 * p[:, i] * p[:, j])
    size = np.linalg.norm(c, axis=0)
    keep = (size > 0) & (e[j] != e[i])
    if not 0 <= fraction < 1 or (fraction and focus is None):
        raise ValueError("Invalid focus allocation")
    if focus is not None and _integer(focus, "focus", 0) >= len(c):
        raise ValueError("Focus outside scan")
    if not keep.any():
        return RamseyScan(np.zeros(0), c[:, keep], np.array([], int))
    size = size[keep]
    if fraction:
        target = abs(c[focus, keep])
        if target.sum() <= 0:
            raise ValueError("No active pairs at focus")
        size = (1 - fraction) * size / size.sum() + fraction * target / target.sum()
    return RamseyScan((e[i] - e[j])[keep], c[:, keep], _allocate(size, n))


def ramsey_circuit(angle, *, measure=True, native_basis=False):
    """Single-qubit phase test with all-zero probability cos²(angle/2).

    The optional SX-RZ-SX circuit preserves this probability for zero input
    and Z measurement. It need not implement the same unitary in other uses.
    """
    qc = QuantumCircuit(1)
    if native_basis:
        qc.sx(0)
        qc.rz(np.pi + angle, 0)
        qc.sx(0)
    else:
        qc.h(0)
        qc.rz(angle, 0)
        qc.h(0)
    if measure:
        qc.measure_all()
    return qc


def calibrated_changes(
    warm,
    cold,
    warm_hits,
    cold_hits,
    references,
    reference_shots,
    *,
    alpha=0.01,
    families=1,
    tolerance=0.0,
):
    """Estimate a temperature contrast with a common affine readout per time.

    Supply [pair,time] all-zero counts for each temperature, [2,time] counts
    at phase zero and pi, and scalar shots per reference. Returns the signed
    estimates and conservative simultaneous intervals including tolerance.
    For each time assume independent Bernoulli trials with a common response
    floor + visibility * ideal_probability. A reference with unresolved
    positive visibility makes its column unscored (NaN and infinite bounds).
    """
    families = _integer(families, "families")
    refn = _integer(reference_shots, "reference_shots")
    if not 0 < alpha < 1 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid error budgets")
    ref = np.asarray(references)
    if (
        ref.ndim != 2
        or ref.shape[0] != 2
        or ref.shape[1] == 0
        or ref.dtype.kind not in "iu"
        or np.any(ref < 0)
        or np.any(ref > refn)
    ):
        raise ValueError("Expected two rows of reference counts")
    times = ref.shape[1]
    q = len(warm.coefficients)
    zero, pi = ref / refn
    vis = zero - pi
    width = np.sqrt(np.log(4 * families * times / alpha) / refn)
    delta = np.zeros((q, times))
    variance = np.zeros(q)
    zero_coeff = np.zeros(q)
    for sign, plan, hits in ((-1, warm, warm_hits), (1, cold, cold_hits)):
        x = np.asarray(hits)
        n = plan.shots[:, None]
        if (
            len(plan.coefficients) != q
            or x.shape != (len(n), times)
            or x.dtype.kind not in "iu"
            or np.any(x < 0)
            or np.any(x > n)
        ):
            raise ValueError("Expected [pair,time] all-zero counts")
        c = sign * plan.coefficients
        delta += c @ (x / n)
        zero_coeff -= c.sum(axis=1)
        variance += np.sum(c**2 / plan.shots, axis=1)
    # Combine the coefficient of the one *shared* zero reference before squaring.
    delta += zero_coeff[:, None] * zero
    variance += zero_coeff**2 / refn
    radius = np.sqrt(0.5 * np.log(4 * families * delta.size / alpha) * variance[:, None])
    estimate = np.full_like(delta, np.nan)
    low, high = np.full_like(delta, -np.inf), np.full_like(delta, np.inf)
    good = vis > width
    estimate[:, good] = delta[:, good] / vis[good]
    corners = np.stack(
        [(delta[:, good] + a * radius) / (vis[good] + b * width) for a in (-1, 1) for b in (-1, 1)]
    )
    low[:, good] = corners.min(axis=0) - tolerance
    high[:, good] = corners.max(axis=0) + tolerance
    return estimate, low, high


def local_changes(
    warm,
    cold,
    warm_hits,
    cold_hits,
    references,
    reference_shots,
    *,
    shifted_hits=None,
    families=1,
    alpha=0.01,
    tolerance=0.0,
):
    """Calibrate each temperature separately, pooling the two lags.

    Supply all-zero counts [pair,time] per temperature, reference counts
    [temperature,phase] in warm,cold and zero,pi order, and shot totals per
    reference (scalar or broadcastable to [2,2]). Each temperature must
    have its own constant affine channel across lags, signals and controls.
    Return the changes and a simultaneous interval, or abstain if either
    visibility is unresolved. Inputs count independent Bernoulli trials.
    If supplied, shifted_hits contains matching warm and cold counts with
    pi added, each with the same per-setting shots as its original.
    """
    from scipy.special import betaincinv

    families = _integer(families, "families")
    if not 0 < alpha < 1 or tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("Invalid error budgets")
    ref = np.asarray(references)
    nref = np.broadcast_to(reference_shots, (2, 2))
    if (
        ref.shape != (2, 2)
        or ref.dtype.kind not in "iu"
        or nref.dtype.kind not in "iu"
        or (nref < 1).any()
        or (ref < 0).any()
        or (ref > nref).any()
    ):
        raise ValueError("Expected two references per temperature")
    # Half of alpha covers both tails of the four Clopper-Pearson intervals.
    tail = alpha / (16 * families)
    low = np.zeros_like(ref, dtype=float)
    high = np.ones_like(low)
    k = ref > 0
    low[k] = betaincinv(ref[k], nref[k] - ref[k] + 1, tail)
    k = ref < nref
    high[k] = betaincinv(ref[k] + 1, nref[k] - ref[k], 1 - tail)
    vmin = low[:, 0] - high[:, 1]
    q = len(warm.coefficients)
    inputs = []
    if shifted_hits is not None and len(shifted_hits) != 2:
        raise ValueError("Supply both shifted temperatures")
    nt = None
    for plan, hits in ((warm, warm_hits), (cold, cold_hits)):
        x = np.asarray(hits)
        n = plan.shots[:, None]
        if (
            len(plan.coefficients) != q
            or x.ndim != 2
            or x.shape[0] != len(n)
            or not x.shape[1]
            or (nt is not None and nt != x.shape[1])
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x > n).any()
        ):
            raise ValueError("Expected [pair,time] all-zero counts")
        nt = x.shape[1]
        if shifted_hits is None:
            inputs.append((plan.coefficients, plan.shots, x / n))
        else:
            y = np.asarray(shifted_hits[len(inputs)])
            if y.shape != x.shape or y.dtype.kind not in "iu" or (y < 0).any() or (y > n).any():
                raise ValueError("Expected shifted all-zero counts matching each signal")
            inputs.append((plan.coefficients, 2 * plan.shots, (x.astype(float) - y) / (2 * n)))
    if (vmin <= 0).any():
        blank = np.ones((q, nt))
        return blank * np.nan, blank * -np.inf, blank * np.inf
    point = np.zeros((q, nt))
    lower = point.copy()
    upper = point.copy()
    variance = np.zeros(q)
    for b, (c, n, means) in enumerate(inputs):
        sign = 2 * b - 1
        value = sign * (c @ means)
        total = sign * c.sum(axis=1, keepdims=True)
        zero, pi = ref[b] / nref[b]

        def term(z, p, value=value, total=total):
            if shifted_hits is not None:
                return value / (z - p) - total / 2
            return (value - total * z) / (z - p)

        point += term(zero, pi)
        # A linear-fractional function on a positive box has corner extrema.
        corners = np.stack(
            [term(z, p) for z in (low[b, 0], high[b, 0]) for p in (low[b, 1], high[b, 1])]
        )
        lower += corners.min(axis=0)
        upper += corners.max(axis=0)
        variance += np.sum(c**2 / n, axis=1) / vmin[b] ** 2
    # Apply Hoeffding once to the difference at the true channel parameters.
    radius = (
        np.sqrt(0.5 * np.log(4 * families * point.size / alpha) * variance[:, None]) + tolerance
    )
    return point, lower - radius, upper + radius


def ramsey_audit(
    plan, times, hits, shifted_hits, references, reference_shots, *, cutoff=0.30, alpha=0.01
):
    """Check offset and loss of contrast in phase-paired Ramsey data.

    Compare equal-shot pairs with phases phi and phi+pi to a zero,pi
    reference pair for one temperature. Pool times only for a common channel.
    Return margins in probability units. A negative margin falsifies one
    channel check. A missing near-extremal signal gives a nonfinite margin.
    Use cutoff=None for a two-sided contrast check on each lag over the
    whole phase range. Passing cannot exclude all phase-dependent errors.
    """
    t = _real(times)
    ref = np.asarray(references)
    n = np.broadcast_to(reference_shots, (2,))
    if (
        t.ndim != 1
        or not len(t)
        or not len(plan.gaps)
        or ref.shape != (2,)
        or ref.dtype.kind not in "iu"
        or n.dtype.kind not in "iu"
        or (n < 1).any()
        or (ref < 0).any()
        or (ref > n).any()
        or not 0 < alpha < 1
        or (cutoff is not None and not 0 < cutoff < 1)
    ):
        raise ValueError("Check phases, references and audit settings")
    phi = np.outer(plan.gaps, t)
    trials = np.broadcast_to(plan.shots[:, None], phi.shape)
    arrays = []
    for hit in (hits, shifted_hits):
        x = np.asarray(hit)
        if x.shape != phi.shape or x.dtype.kind not in "iu" or (x < 0).any() or (x > trials).any():
            raise ValueError("Expected [pair,time] all-zero counts")
        arrays.append(x.astype(float))
    x, y = arrays
    z, p = ref / n
    # Two-sided check of the common sum at every phase, pooled over shots.
    a = 1.0 / n[0] + 1.0 / n[1]
    difference = (x + y).sum() / trials.sum() - z - p
    offset = np.sqrt(0.5 * np.log(4 / alpha) * (2 / trials.sum() + a)) - abs(difference)
    # Near k*pi, (-1)^k cos(phi) >= 1 - (phi-k*pi)^2/2.
    k = np.rint(phi / np.pi)
    d = abs(phi - np.pi * k)
    if cutoff is None:
        # Cosine is concave on [0,pi/2] with second derivative bounded
        # in magnitude by one. Each chord is a lower bound and the
        # interpolation remainder gives a matching upper bound.
        step = np.pi / 24
        knots = np.arange(13) * step
        left = step * np.minimum(11, np.floor(d / step))
        chord = np.interp(d, knots, np.cos(knots))
        top = chord + (d - left) * (left + step - d) / 2
        m = trials.sum(axis=0)
        observed = np.sum(np.where(k % 2, -1, 1) * (x - y), axis=0) / m
        scores = []
        for side, curve in [(1, chord), (-1, top)]:
            bound = np.sum(trials * curve, axis=0) / m
            radius = np.sqrt(0.5 * np.log(4 * len(t) / alpha) * (2 / m + bound**2 * a))
            scores.append(radius + side * (observed - bound * (z - p)))
        return float(offset), float(np.min(scores))
    pick = d <= cutoff
    m = trials[pick].sum()
    if not m:
        return float(offset), float("nan")
    bound = 1 - 0.5 * (d[pick] ** 2 @ trials[pick]) / m
    contrast = (np.where(k[pick] % 2, -1, 1) @ (x - y)[pick]) / m
    radius = np.sqrt(0.5 * np.log(2 / alpha) * (2 / m + bound**2 * a))
    return float(offset), float(contrast - bound * (z - p) + radius)
