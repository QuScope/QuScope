"""Crossed conjugation and placement checks, including unidentifiable changes."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from quscope.eels.experimental import placement as p
from quscope.eels.experimental.dispersion import HBAR_EV_FS, BrightState

PAIRS = ((80, 81), (81, 80))


def inputs(labels=("new",) * 4):
    t = np.arange(1, 18)
    z = np.exp(0.6j * t)
    ideal = np.array([z, -z, 1j * z])
    forecasts = {
        "base": np.array([z, z.conj()]) * 0.7,
        "new": np.array([z.conj(), -z]) * 0.65,
    }
    y = np.empty((2, 2, 2, 2, len(t)), complex)
    c = np.empty((2, 2, 2, 3, len(t)), complex)
    for i, name in enumerate(labels):
        layout, sign = divmod(i, 2)
        gain = (0.72 - i * 0.02) * np.exp(0.09j * (t + i))
        for a, b in [(y, forecasts[name]), (c, ideal)]:
            raw = b.conj() if sign else b
            a[layout, sign] = gain * raw + 0.02j - 0.03
    return forecasts, ideal, y, c


def audit(*args, layouts=PAIRS, shots=100_000):
    return p.audit_placements(*args, shots, layouts=layouts, tolerance=0.04)


@pytest.mark.parametrize(
    "labels, outcome, sign, swap",
    [
        ("nnnn", "change_supported", False, False),
        ("bbbb", "shared_error", False, False),
        ("nbnb", "sign_conflict", True, False),
        ("nnbb", "layout_conflict", False, True),
        ("nbbn", "both_conflicts", True, True),
    ],
)
def test_one_factor_edges_and_contrast(labels, outcome, sign, swap):
    data = inputs(["new" if s == "n" else "base" for s in labels])
    result = audit(*data)
    assert result.outcome == outcome
    assert (result.sign_conflict, result.layout_conflict) == (sign, swap)
    assert result.selected == {"nnnn": "new", "bbbb": "base"}.get(labels)
    check = result.contrast("new")
    assert check.status == ("compatible" if labels == "nnnn" else "excluded")
    if sign:
        assert check.sign_gap > 0.1
    if swap:
        assert check.layout_gap > 0.1
    if labels == "nnnn":
        assert check.sign_gap == check.layout_gap == 0
    with pytest.raises(KeyError):
        result.contrast("untrained")


def test_partial_design_and_unresolved_are_distinct():
    m, z, y, c = inputs()
    result = audit(m, z, y[:1, :1], c[:1, :1], layouts=PAIRS[:1])
    assert result.outcome == "change_candidate"
    assert result.contrast("new") == p.ForecastContrast("compatible", None, None)
    # The same fit passes, but the simpler model is also compatible.
    m["base"] = m["new"].copy()
    assert audit(m, z, y, c).selected == "base"
    assert audit(m, z, y, c).contrast("new").status == "compatible"
    uncertain = p.audit_placements(
        m, z, y, c, 100_000, layouts=PAIRS, tolerance=0.04, bias_rms=0.04
    )
    assert uncertain.outcome == "inconclusive"
    assert uncertain.contrast("new").status == "unresolved"


@pytest.mark.parametrize("dark", [False, True])
def test_one_bad_control_cell_blocks_selection_and_warnings(dark):
    m, z, y, c = inputs()
    if dark:
        c[1, 1] = 0
    else:
        c[1, 1, :, 2] *= 0.2
    result = audit(m, z, y, c)
    assert result.outcome == "control_failure" and result.selected is None
    assert result.contrast("new") == p.ForecastContrast("withheld", None, None)
    assert not (result.sign_conflict or result.layout_conflict)


def test_reject_duplicate_axes_controls_and_shot_reuse():
    m, z, y, c = inputs()
    for layouts in [PAIRS[:1], (PAIRS[0], PAIRS[0]), ((0, 0), (1, 2))]:
        with pytest.raises(ValueError):
            audit(m, z, y, c, layouts=layouts)
    with pytest.raises(ValueError):
        audit(m, z[:2], y, c[:, :, :, :2])
    with pytest.raises(ValueError):
        audit(m, z, y, c, shots=0)
    for axis in range(3):
        with pytest.raises(ValueError):
            audit(m, z, np.broadcast_to(y.take([0], axis=axis), y.shape), c)
    with pytest.raises(ValueError):
        audit(m, z, c[:, :, :, :2], c)
    with pytest.raises(ValueError):
        audit({"base": y[1, 1, 0]}, z, y, c)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize("sign", [1, -1])
def test_marker_slot_error_survives_exchange_and_conjugation(order, sign):
    dt = 0.4
    step = BrightState(sign * np.array([[0.1, 0.29], [0.29, -0.1]]), dt).step()
    base = np.array([0.12, 0.20])
    err = np.array([0.0, 0.23])
    phases = np.exp(-1j * dt * (sign * base + err[list(order)]) / HBAR_EV_FS)
    block = Operator(step).data[1:3, 1:3] @ np.diag(phases)
    expected = np.linalg.matrix_power(block, 5)[0, 0]
    parts = []
    for axis in "XY":
        qc = p.marked_return(
            QuantumCircuit(2),
            step,
            5,
            base,
            dt,
            assignment=order,
            conjugate=sign < 0,
            wire_error_ev=err,
            axis=axis,
            measure=False,
        )
        psi = Statevector.from_instruction(qc)
        assert sum(psi.probabilities([3, 4])[1:]) < 1e-20
        parts.append(1 - 2 * psi.probabilities([0])[1])
    np.testing.assert_allclose(complex(*parts), expected, atol=1e-12, rtol=0)


def test_measurement_and_invalid_marker_settings():
    args = (QuantumCircuit(2), QuantumCircuit(2), 1, [0, 0], 1.0)
    qc = p.marked_return(*args)
    assert qc.num_clbits == 1 and qc.num_qubits == 5
    for kw in [
        {"assignment": (1, 3)},
        {"axis": "Z"},
        {"wire_error_ev": [np.nan, 1]},
        {"conjugate": 1},
        {"measure": "no"},
    ]:
        with pytest.raises(ValueError):
            p.marked_return(*args, **kw)
