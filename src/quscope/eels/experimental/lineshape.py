"""Compare two spectral measures without fitting the energy origin or linewidth."""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from .dispersion import _integer


def return_probability_circuit(
    preparation: QuantumCircuit, evolution: QuantumCircuit, *, measure=True
):
    """Measure |<0|A† U(t) A|0>|² as the probability of an all-zero string.

    Use unitary preparation and evolution on the same ordered register.
    To interpret these probabilities as a function of time, U(t) must
    represent evolution under the same Hamiltonian at each time. Avoid
    classical reset, postselection and intermediate measurements.
    """
    n = preparation.num_qubits
    if (
        n == 0
        or evolution.num_qubits != n
        or preparation.num_clbits
        or evolution.num_clbits
    ):
        raise ValueError("Use matching quantum registers without classical bits")
    for circuit in (preparation, evolution):
        if any(
            inst.operation.name in {"reset", "initialize", "measure"}
            for inst in circuit.data
        ):
            raise ValueError("Use unitary circuits")
    qc = preparation.compose(evolution).compose(preparation.inverse())
    if measure:
        qc.measure_all()
    return qc


@dataclass(frozen=True)
class LineShapeCheck:
    """Sample differences, radii, and evidence against convolution in either order."""

    change: np.ndarray
    radius: np.ndarray
    rejects_broadening: bool
    rejects_narrowing: bool

    @property
    def crossing(self):
        return self.rejects_broadening and self.rejects_narrowing


def audit_broadening(hits, shots, *, records=1, alpha=0.01):
    """Test changes in return probability under an additive energy shift.

    Supply all-zero counts with shape (2, times), first reference then
    target. Shots may be scalar or broadcast to this shape. Use the same
    times on both inputs. Assume independent stationary Bernoulli shots
    per difference and prespecified samples and times. Use records for
    the number of comparisons of this width in the family. Comparisons
    may share samples. Bounds cover shot noise only.

    Convolving the reference with a probability distribution multiplies
    its characteristic function by one of modulus at most one. A positive
    difference rejects this model. A negative difference rejects its
    reverse. A translation preserves every probability. A crossing
    does not identify a mechanism. Band selection after convolution,
    energy-dependent broadening or device noise can alter this relation.
    """
    x = np.asarray(hits)
    if x.ndim != 2 or x.shape[0] != 2 or x.shape[1] == 0 or x.dtype.kind not in "iu":
        raise ValueError("Require integer all-zero counts with shape (2, times)")
    n = np.broadcast_to(shots, x.shape)
    records = _integer(records, "records")
    if (
        n.dtype.kind not in "iu"
        or np.min(n) < 1
        or np.any(x < 0)
        or np.any(x > n)
        or not 0 < alpha < 1
    ):
        raise ValueError("Check successes, trials and error probability")
    change = x[1] / n[1] - x[0] / n[0]
    scale = np.log(2 * records * x.shape[1] / alpha)
    radius = np.sqrt(0.5 * scale * np.sum(1.0 / n, axis=0))
    change.flags.writeable = radius.flags.writeable = False
    return LineShapeCheck(
        change, radius, bool(np.any(change > radius)), bool(np.any(change < -radius))
    )
