"""Would a quantum computer need less work than the classical estimate just made?

The quantum method considered prepares the exit wave for a displacement and marks the
detector, so that a flag qubit reads 1 with probability equal to the detector signal. This is
how the compact encoding of QuScope (2 log2 N qubits for an N x N wave) reads a detector. The
number of circuit calls then has a lower bound that no classical variance reduction lowers.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import t

from .estimator import Estimate

PILOT_CONFIDENCE = 0.95


def flag_call_lower_bound(signals, epsilon: float, alpha: float) -> float:
    """Fewest flag calls for error ``epsilon`` with failure probability ``alpha``.

    Two-point argument: write the signal as sin(theta)^2 and compare two specimens whose angles
    all differ by the same delta, with means 2 epsilon apart. An estimator that meets the
    tolerance tells them apart, which needs final states asin(1 - 2 alpha) apart, and one call
    (or its inverse, or a controlled call) adds at most delta. Control variates and coarse
    grids known less precisely than epsilon are the same for both specimens, so they do not
    help. The circuit is treated as a black box.

    Args:
        signals: detector signals of sampled configurations, as fractions of the beam.
    """
    p = np.asarray(signals, float)
    if p.size == 0 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("signals must be fractions of the beam between 0 and 1")
    return _bound(float(np.mean(np.sqrt(p * (1 - p)))), epsilon, alpha)


def _bound(flag_deviation, epsilon, alpha):
    if not epsilon > 0 or not 0 < alpha < 0.5:
        raise ValueError("epsilon must be positive and alpha between 0 and 0.5")
    if flag_deviation <= epsilon:
        return 0.0  # no such pair of specimens: the argument gives no bound
    return math.asin(1 - 2 * alpha) / math.asin(epsilon / flag_deviation)


@dataclass(frozen=True)
class QuantumComparison:
    """Result of ``compare_quantum``. Classical costs are in runs on the finest grid."""

    epsilon: float
    confidence: float
    classical_cost: float  # with setup
    flag_calls: float  # lower bound
    ideal_flag_calls: float  # amplitude estimation without confidence overhead

    @property
    def break_even(self) -> float:
        """Cost of one quantum call, in classical runs, above which quantum cannot win."""
        return self.classical_cost / self.flag_calls if self.flag_calls else math.inf

    def __str__(self) -> str:
        ratio = self.break_even
        if not self.flag_calls:
            verdict = "The bound says nothing at this tolerance."
        elif ratio < 1:
            verdict = (
                "Not worth it unless one quantum call costs less than "
                f"1/{1 / ratio:.3g} of a classical run."
            )
        else:
            verdict = (
                "Not ruled out by the number of calls, but not shown to win either: one "
                f"quantum call must cost less than {ratio:.3g} classical runs."
            )
        return "\n".join(
            [
                f"Tolerance {self.epsilon:g} at {self.confidence:.0%} confidence",
                f"  Classical: {self.classical_cost:,.0f} runs, with setup",
                f"  Quantum:   at least {self.flag_calls:,.0f} calls with a detector flag",
                verdict,
                "Other ways of reading the signal, such as computing it in a register, are "
                "not covered.",
            ]
        )


def compare_quantum(estimate: Estimate) -> QuantumComparison:
    """Classical cost of ``estimate`` beside the lower bound for a detector flag.

    No further multislice runs are needed. The bound uses the lower 95% confidence limit of
    its one sampled quantity, and leaves out the cost of a call, of preparing the thermal
    displacements on the quantum computer and of error correction.

    The answer holds for the tolerance of ``estimate`` only: the bound grows as 1/epsilon and
    classical sampling, once past its fixed costs, as 1/epsilon^2.
    """
    p = np.clip(estimate.pilot_signals, 0, 1)
    deviation = np.sqrt(p * (1 - p))
    margin = t.ppf(PILOT_CONFIDENCE, len(p) - 1) * deviation.std(ddof=1)
    calls = _bound(
        float(deviation.mean() - margin / math.sqrt(len(p))),
        estimate.epsilon,
        1 - estimate.confidence,
    )
    # Charge the classical side for any shortfall in precision.
    shortfall = max(1.0, estimate.half_width / estimate.epsilon) ** 2
    production = estimate.production_cost * shortfall
    mean = min(max(estimate.mean, 0.0), 1.0)
    return QuantumComparison(
        epsilon=estimate.epsilon,
        confidence=estimate.confidence,
        classical_cost=production + estimate.setup_cost,
        flag_calls=calls,
        ideal_flag_calls=math.pi / 2 * math.sqrt(mean * (1 - mean)) / estimate.epsilon,
    )
