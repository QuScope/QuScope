"""Unbiased estimate of a thermally averaged detector signal to a requested tolerance."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2, norm

from .batched import BatchedSignal
from .control import fit_control
from .displacements import Displacements
from .signal import DetectorSignal

TRAIN, PILOT, PRODUCTION = range(3)
GRADIENT_COST = 2.0  # in signal runs on the same grid
PILOT_CONFIDENCE = 0.95


@dataclass(frozen=True)
class Estimate:
    """Result of ``estimate_mean``. Costs are in runs on the finest grid, taken as
    proportional to the number of pixels; the linear algebra of the control is not counted.
    """

    mean: float
    standard_error: float
    epsilon: float
    confidence: float
    method: str  # "plain", "control" or "multilevel"
    uses_control: bool
    grids: tuple
    samples: tuple  # per grid level
    production_cost: float
    setup_cost: float
    plain_cost: float  # expected runs of plain sampling, from a small pilot
    pilot_signals: tuple = field(repr=False)  # on the finest grid, for compare_quantum

    @property
    def half_width(self) -> float:
        """Normal-theory confidence half-width of the mean."""
        return float(norm.ppf(0.5 + self.confidence / 2)) * self.standard_error

    @property
    def meets_tolerance(self) -> bool:
        return self.half_width <= self.epsilon

    @property
    def total_cost(self) -> float:
        return self.production_cost + self.setup_cost


def default_grids(signal: DetectorSignal) -> list:
    """Up to two coarse grids that still hold the detector, then the finest grid."""
    grids = []
    for factor in (8, 4, 2):
        if len(grids) == 2 or any(n % factor or n // factor < 16 for n in signal.shape):
            continue
        coarse = signal.at_grid([n // factor for n in signal.shape])
        if coarse.covers_detector:
            grids.append(coarse)
    return [*grids, signal]


def allocate(variances, costs, standard_error: float, minimum: int) -> list:
    """Minimum-cost sample counts per level for a target standard error."""
    variances, costs = np.asarray(variances, float), np.asarray(costs, float)
    total = np.sum(np.sqrt(variances * costs))
    counts = np.ceil(total * np.sqrt(variances / costs) / standard_error**2)
    return [max(minimum, int(count)) for count in counts]


def estimate_mean(
    signal: DetectorSignal,
    displacements: Displacements,
    epsilon: float,
    confidence: float = 0.95,
    coarse_grids: list | None = None,
    training: int = 500,
    pilot: int = 1000,
    correction_pilot: int = 64,
    finest_pilot: int = 32,
    minimum: int = 32,
    seed: int = 0,
    workers: int = 1,
    xp=None,
    batch: int = 64,
) -> Estimate:
    """Average of ``signal`` over ``displacements``, within ``epsilon`` at ``confidence``.

    The target is the average on the grid of ``signal``. Coarser grids and the control only
    change the cost, so check separately that the grid and slices are converged. Training,
    pilot and production draws are independent. If plain sampling is cheaper than preparing
    the control, plain sampling is used.

    Args:
        signal: the problem on its finest grid, which must hold the whole detector.
        displacements: distribution of the thermal displacements.
        epsilon: tolerance of the mean, as a fraction of the incident beam.
        coarse_grids: grids for the multilevel corrections, coarsest first; chosen
            automatically by default. An empty list keeps only the control.
        training: gradients used to fit the control, on the coarsest grid. Cells with little
            symmetry need more than crystals.
        pilot, correction_pilot, finest_pilot: pilot samples on the coarsest grid, on
            intermediate levels and on the finest level.
        minimum: smallest number of samples per level.
        workers: threads for separate runs.
        xp: array module for batched runs, for example ``cupy``. Gradients stay on the CPU.
        batch: configurations per batch when ``xp`` is given.
    """
    if not epsilon > 0 or not 0 < confidence < 1:
        raise ValueError("epsilon must be positive and confidence between 0 and 1")
    if min(training, pilot, correction_pilot, finest_pilot, minimum) < 2:
        raise ValueError("training, pilots and minimum need at least 2 samples")
    if len(displacements.rms) != len(signal.positions):
        raise ValueError("displacements and signal describe different numbers of atoms")
    if not signal.covers_detector:
        raise ValueError("the finest grid does not reach the outer detector angle")
    if coarse_grids is None:
        levels = default_grids(signal)
    else:
        levels = [*(signal.at_grid(grid) for grid in coarse_grids), signal]
        sizes = [np.prod(level.shape) for level in levels]
        if sorted(set(sizes)) != sizes:
            raise ValueError("grids must be ordered from coarse to fine")
    runs = [np.prod(level.shape) / np.prod(signal.shape) for level in levels]
    costs = [
        fine + coarse for fine, coarse in zip(runs, [0.0, *runs[:-1]], strict=True)
    ]
    target = epsilon / float(norm.ppf(0.5 + confidence / 2))
    batched = (
        {} if xp is None else {id(level): BatchedSignal(level, xp) for level in levels}
    )

    def upper(values):
        # A variance from a small pilot is too low about half the time.
        dof = len(values) - 1
        return float(np.var(values, ddof=1) * dof / chi2.ppf(1 - PILOT_CONFIDENCE, dof))

    with ThreadPoolExecutor(workers) as pool:

        def values(stream, count, model, coarse=None, control=None):
            """Rows of (difference between the grids minus control, signal)."""

            def one(k):
                u = displacements.draw(seed, *stream, k)
                fine = model(u)
                low = 0.0 if coarse is None else coarse(u)
                return fine - low, fine, 0.0 if control is None else control(u)

            def many(start):
                stop = min(start + batch, count)
                u = [displacements.draw(seed, *stream, k) for k in range(start, stop)]
                stacked = np.array(u)
                fine = batched[id(model)](stacked)
                low = 0.0 if coarse is None else batched[id(coarse)](stacked)
                q = (
                    np.zeros(len(u))
                    if control is None
                    else np.array([control(v) for v in u])
                )
                return np.column_stack([fine - low, fine, q])

            if batched:
                rows = np.concatenate([many(start) for start in range(0, count, batch)])
            else:
                rows = np.array(list(pool.map(one, range(count))))
            return rows

        def pair(level):
            return levels[level], levels[level - 1] if level else None

        last = len(levels) - 1
        finest = values((PILOT, last), finest_pilot, *pair(last))
        plain = upper(finest[:, 1]) / target**2
        plain_cost = float(np.var(finest[:, 1], ddof=1)) / target**2
        setup = finest_pilot * costs[last]
        pilots = [correction_pilot] * len(levels)
        pilots[0], pilots[last] = pilot, finest_pilot if last else pilot
        remaining = training * GRADIENT_COST * runs[0] + float(
            np.dot(pilots[:last] if last else pilots, costs[:last] if last else costs)
        )

        if plain <= remaining:
            count = max(minimum, math.ceil(plain))
            rows = values((PRODUCTION, last + 1), count, signal)[:, 1]
            return Estimate(
                mean=float(rows.mean()),
                standard_error=float(rows.std(ddof=1) / math.sqrt(count)),
                epsilon=epsilon,
                confidence=confidence,
                method="plain",
                uses_control=False,
                grids=(signal.shape,),
                samples=(count,),
                production_cost=float(count),
                setup_cost=float(setup),
                plain_cost=plain_cost,
                pilot_signals=tuple(finest[:, 1].tolist()),
            )

        def gradient(k):
            u = displacements.draw(seed, TRAIN, k)
            return u[:, :2], levels[0].gradient(u)[1]

        trained = list(pool.map(gradient, range(training)))
        control = fit_control(
            levels[0],
            np.array([u for u, _ in trained]),
            np.array([g for _, g in trained]),
            displacements.lateral_covariance(),
            displacements.rms,
        )
        # A separate stream when the coarsest grid is also the finest.
        first = values((PILOT, 0 if last else 1), pilots[0], *pair(0), control)
        uses_control = np.var(first[:, 0] - first[:, 2]) < np.var(first[:, 0])
        if not uses_control:
            control = None
        variances = [upper(first[:, 0] - first[:, 2] * uses_control)]
        for level in range(1, last):
            variances.append(
                upper(values((PILOT, level), pilots[level], *pair(level))[:, 0])
            )
        if last:
            variances.append(upper(finest[:, 0]))
        counts = allocate(variances, costs, target, minimum)
        means, errors = [], []
        for level, count in enumerate(counts):
            rows = values(
                (PRODUCTION, level),
                count,
                *pair(level),
                control if level == 0 else None,
            )
            residual = rows[:, 0] - rows[:, 2]
            means.append(residual.mean())
            errors.append(residual.var(ddof=1) / count)
    return Estimate(
        mean=float(sum(means)),
        standard_error=math.sqrt(sum(errors)),
        epsilon=epsilon,
        confidence=confidence,
        method="multilevel" if last else "control",
        uses_control=bool(uses_control),
        grids=tuple(level.shape for level in levels),
        samples=tuple(counts),
        production_cost=float(np.dot(counts, costs)),
        setup_cost=float(setup + remaining),
        plain_cost=plain_cost,
        pilot_signals=tuple(finest[:, 1].tolist()),
    )
