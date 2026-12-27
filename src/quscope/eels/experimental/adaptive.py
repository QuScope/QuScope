"""Adaptive acquisition of equal-cost X/Y return records for a rank-one shift."""

from dataclasses import dataclass

import numpy as np

from .dispersion import _integer, _positive, _vector, scan_jacobian, shifted_returns


@dataclass(frozen=True)
class ScanEstimate:
    """One decision round. The last source in counts and weights is the reference."""

    sources: np.ndarray  # requested in this round, including the first-round pilot
    counts: np.ndarray  # cumulative number of records per source
    weights: np.ndarray  # [source, target], cumulative
    returns: np.ndarray  # [target, time], including exact time zero
    spectra: np.ndarray  # [target, energy]
    planning_slope_squared: float  # before this round's allocation
    slope_squared: float  # after receiving its measurements


def _weights(counts, variance, distance, slope_squared):
    """Minimize the diagonal variance plus a squared, aligned transfer error.

    Each candidate row of counts represents a possible allocation. The active
    sources have weights proportional to p_i (1 - theta d_i), where p_i is
    precision. Removing a nonpositive term can only increase theta. A source
    therefore leaves the active set at most once per target.
    """
    precision = counts[..., :, None] / variance
    for _ in range(len(distance)):
        theta = (slope_squared * (precision * distance).sum(axis=-2, keepdims=True)) / (
            1 + slope_squared * (precision * distance**2).sum(axis=-2, keepdims=True)
        )
        raw = precision * (1 - theta * distance)
        if np.all(raw >= 0):
            break
        precision = np.where(raw > 0, precision, 0.0)
    normalizer = raw.sum(axis=-2, keepdims=True)
    if not np.all(np.isfinite(normalizer) & (normalizer > 0)):
        raise FloatingPointError("Ill-conditioned transfer risk")
    return raw / normalizer, (1.0 / normalizer).sum(axis=(-2, -1))


class AdaptiveScan:
    """Select new momenta or repeat a common reference using measured returns.

    Supply distinct additive probe shifts in eV, an interior reference shift,
    a uniform time step in fs, a complex loss kernel [energy, time] and the
    shot counts [positive time, X/Y] for ONE complete record. All sources
    must have equal shot and circuit costs. A round buys one record per
    target on average. Each target is available once per round. The reference
    can be repeated. No ground truth, Hamiltonian or backend is needed.

    Selection uses a local linearization and an empirical allowance for
    reference mismatch. It cannot diagnose a systematic error common to
    all shifts. The estimated risk is a design criterion, not an error bar.
    """

    def __init__(
        self, shifts_ev, reference_shift_ev, dt_fs, kernel, shots, *, pilot_repeats=None
    ):
        x = _vector(shifts_ev, "shifts_ev")
        self.size = len(x)
        if len(x) < 4 or len(np.unique(x)) != len(x):
            raise ValueError("Use at least four distinct shifts")
        if not x.min() < reference_shift_ev < x.max():
            raise ValueError("Reference must be inside the shift interval")
        self.source_ev = np.r_[x, float(reference_shift_ev)]
        self.dt_fs = _positive(dt_fs, "dt_fs")
        self.kernel = np.array(kernel, dtype=complex, copy=True)
        if (
            self.kernel.ndim != 2
            or not self.kernel.shape[0]
            or self.kernel.shape[1] < 2
            or not np.isfinite(self.kernel).all()
            or not self.kernel[:, 1:].any()
        ):
            raise ValueError(
                "Use a finite [energy, time] kernel with nonzero sensitivity"
            )
        self.shots = np.array(shots, copy=True)
        if (
            self.shots.shape != (self.kernel.shape[1] - 1, 2)
            or self.shots.dtype.kind not in "iu"
            or self.shots.min() < 1
        ):
            raise ValueError(
                "Supply positive integer shots for every positive time and quadrature"
            )
        if pilot_repeats is None:
            pilot_repeats = min(len(x) - 3, int(np.ceil(np.sqrt(len(x)))))
        n = _integer(pilot_repeats, "pilot_repeats")
        if n + 2 >= len(x):
            raise ValueError("Pilot must leave at least one adaptive record")
        self.pilot = np.array([len(x)] * n + [x.argmin(), x.argmax()], dtype=int)
        self._offsets = x[None, :] - self.source_ev[:, None]
        self._distance = np.abs(self._offsets)

    def _risk(self, sums, counts):
        # Use only the current common reference for candidate shot variances.
        ref = sums[-1] / counts[-1]
        ref[0] = 1
        predicted = shifted_returns(
            ref, self.source_ev - self.source_ev[-1], self.dt_fs
        )
        variance = np.empty_like(self._distance)
        for i, c in enumerate(predicted):
            z = np.stack([c[1:].real, c[1:].imag], axis=-1)
            # A one-count floor keeps saturated pilot bits from receiving infinite weight.
            noise = np.maximum(1 - z * z, 1.0 / self.shots) / self.shots
            jac = scan_jacobian(c, self._offsets[i], self.dt_fs, self.kernel)
            variance[i] = np.einsum("qeta,qeta,ta->q", jac, jac, noise)
        if not np.all(np.isfinite(variance) & (variance > 0)):
            raise FloatingPointError("Non-finite or zero projected variance")
        seen = np.flatnonzero(counts[:-1])
        residual = sums[seen] / counts[seen, None] - predicted[seen]
        discrepancy = np.sum((residual @ self.kernel.T).real ** 2)
        noise_power = np.sum(
            variance[seen, seen] / counts[seen] + variance[-1, seen] / counts[-1]
        )
        slope_squared = max(0.0, float(discrepancy - noise_power)) / np.sum(
            self._distance[-1, seen] ** 2
        )
        return variance, float(slope_squared)

    def _allocate(self, counts, used, variance, slope, max_direct):
        available = np.ones(self.size + 1, dtype=bool)
        available[used] = False
        available[-1] = True
        tally = counts.copy()
        options = np.eye(len(tally), dtype=int)
        chosen = []
        for _ in range(self.size - len(used)):
            if np.count_nonzero(tally[:-1]) >= max_direct:
                available[:-1] &= tally[:-1] > 0
            indices = np.flatnonzero(available)
            _, risk = _weights(
                tally + options[indices], variance, self._distance, slope
            )
            best = int(indices[np.argmin(risk)])
            chosen.append(best)
            tally[best] += 1
            if best != self.size:
                available[best] = False
        return np.asarray(chosen, dtype=int)

    def _estimate(self, sums, counts, variance, slope):
        weights, _ = _weights(counts, variance, self._distance, slope)
        result = np.zeros((self.size, sums.shape[1]), dtype=complex)
        for i in np.flatnonzero(counts):
            pooled = sums[i] / counts[i]
            pooled[0] = 1
            curves = shifted_returns(pooled, self._offsets[i], self.dt_fs)
            result += weights[i, :, None] * curves
        result[:, 0] = 1
        return weights, result

    def run(self, acquire, blocks=1, *, max_direct=None, fixed=None):
        """Yield cumulative estimates. Only iterating the generator acquires data.

        acquire(block, sources) must return [records, time] complex returns,
        with C(0)=1, in the requested order. Block and target indices start
        at zero. Index size denotes the common reference. Repeated indices
        must consume fresh shots. The first call requests the pilot, then
        one call per block buys the remaining records. max_direct caps
        distinct targets across ALL blocks, including the two endpoints.
        The reference does not count towards this cap. Optional fixed plans
        [blocks, size] must start with the identical pilot, for ablations.
        """
        blocks = _integer(blocks, "blocks")
        limit = (
            self.size if max_direct is None else _integer(max_direct, "max_direct", 2)
        )
        if limit > self.size:
            raise ValueError(
                "Cannot request more distinct direct settings than targets"
            )
        if fixed is not None:
            fixed = np.array(fixed, copy=True)
            if (
                fixed.shape != (blocks, self.size)
                or fixed.dtype.kind not in "iu"
                or fixed.min() < 0
                or fixed.max() > self.size
                or np.unique(fixed[fixed != self.size]).size > limit
                or not np.array_equal(fixed[0, : len(self.pilot)], self.pilot)
                or any(
                    len(np.unique(r[r != self.size]))
                    != np.count_nonzero(r != self.size)
                    for r in fixed
                )
            ):
                raise ValueError("Invalid fixed schedule or pilot")
        counts = np.zeros(self.size + 1, dtype=int)
        sums = np.zeros((self.size + 1, self.kernel.shape[1]), dtype=complex)

        def read(block, indices):
            c = np.asarray(acquire(block, indices.copy()), dtype=complex)
            if (
                c.shape != (len(indices), sums.shape[1])
                or not np.isfinite(c).all()
                or not np.all(c[:, 0] == 1)
            ):
                raise ValueError(
                    "Expected finite [record, time] returns with exact C(0)=1"
                )
            np.add.at(sums, indices, c)
            np.add.at(counts, indices, 1)

        read(0, self.pilot)
        variance, slope = self._risk(sums, counts)
        for block in range(blocks):
            used = self.pilot if block == 0 else np.empty(0, dtype=int)
            chosen = (
                self._allocate(counts, used, variance, slope, limit)
                if fixed is None
                else fixed[block, len(used) :]
            )
            previous = slope
            read(block, chosen)
            variance, slope = self._risk(sums, counts)
            weights, records = self._estimate(sums, counts, variance, slope)
            yield ScanEstimate(
                np.r_[used, chosen],
                counts.copy(),
                weights,
                records,
                (records @ self.kernel.T).real,
                previous,
                slope,
            )
