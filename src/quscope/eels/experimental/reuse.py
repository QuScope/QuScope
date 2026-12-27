"""Compare two measurement designs without an ideal spectrum in the pilot."""

from dataclasses import dataclass

import numpy as np

from .dispersion import _integer


@dataclass(frozen=True)
class ReuseRisk:
    """Trace variances per block and signed estimate of squared mean mismatch.

    Units are squared map units. Blocks must be independent and stationary,
    with paired arms at equal cost. Pairing may induce within-block covariance.
    A future estimate averages reconstructed maps, not raw amplitudes.
    """

    direct_variance: float
    reuse_variance: float
    mismatch: float

    @property
    def crossover(self):
        """Break-even block count, zero if direct always wins, infinity if no crossing."""
        gain = self.direct_variance - self.reuse_variance
        if gain <= 0:
            return 0.0
        return gain / self.mismatch if self.mismatch > 0 else float("inf")

    def contrast(self, blocks, *, signed=False):
        """Estimate reuse minus direct MSE relative to the direct population mean.

        The raw (signed=True) cross-product estimate is unbiased under the block
        assumptions. Default decisions floor squared mismatch at zero. Ties
        favour direct. No confidence level is implied.
        """
        k = _integer(blocks, "blocks")
        mismatch = self.mismatch if signed else max(self.mismatch, 0.0)
        return mismatch + (self.reuse_variance - self.direct_variance) / k

    def choose(self, blocks):
        return "reuse" if self.contrast(blocks) < 0 else "direct"


def fit_reuse(direct, reuse):
    """Fit a crossover from paired arrays with blocks on the first axis.

    Supply at least two independent pairs of finite real maps, both on the
    same grid and scale. The target is the mean direct measurement. Applying
    the choice to noiseless dynamics requires a separate check of hardware bias.
    """
    a, b = np.asarray(direct), np.asarray(reuse)
    if (
        a.shape != b.shape
        or a.ndim < 2
        or not a.size
        or len(a) < 2
        or any(x.dtype.kind not in "fiu" or not np.isfinite(x).all() for x in (a, b))
    ):
        raise ValueError("Supply at least two paired, finite real maps")
    a, b = (x.astype(float).reshape(len(a), -1) for x in (a, b))

    def variance(x):
        return float(np.sum((x - x.mean(axis=0)) ** 2) / (len(x) - 1))

    # Removing the diagonal excludes both arms' shot noise, including any
    # common readout fluctuation, without forming a map-sized covariance.
    diff = b - a
    power = float(np.sum(diff.mean(axis=0) ** 2) - variance(diff) / len(diff))
    return ReuseRisk(variance(a), variance(b), power)
