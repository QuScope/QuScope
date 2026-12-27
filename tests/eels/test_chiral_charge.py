"""Statevector checks and passive limits of the directional-response modules."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from quscope.eels.experimental.edge_interference import (
    interference_scan,
    output_axes,
    propagation,
    read_splitter,
    splitter_circuit,
)
from quscope.eels.experimental.hall_surface import (
    hall_circuit,
    hall_scan,
    optical_tensor,
    surface_losses,
)


@pytest.mark.parametrize("f,t,r", [(0, 1, 0), (1, 0.45, 0), (2.9, 0.8, 0.05)])
def test_flag_and_phase(f, t, r):
    z = propagation(f, t, r)
    axes = output_axes(1 + z, 1 - z)
    for axis, target in zip("XYZ", axes, strict=True):
        p = Statevector.from_instruction(
            splitter_circuit(f, t, r, axis, measure=False)
        ).probabilities()
        assert p[:2].sum() == pytest.approx((1 + abs(z) ** 2) / 2)
        assert (p[0] - p[1]) / p[:2].sum() == pytest.approx(target)
    np.testing.assert_allclose(output_axes(1 + z.conjugate(), 1 - z.conjugate()), axes * [1, -1, 1])
    phi = np.linspace(0, np.pi, 11)
    a = interference_scan(*axes[:2], phi)
    b = interference_scan(*axes[:2], -phi)
    np.testing.assert_allclose(a - b, -axes[1] * np.sin(phi), atol=2e-15)


def test_budget_and_invalid_inputs():
    result = read_splitter({"00": 6, "01": 2, "11": 7}, family=3)
    assert (result.value, result.kept, result.trials) == (0.5, 8, 15)
    assert result.radius == pytest.approx(np.sqrt(2 * np.log(600) / 8))
    for counts in ({"10": 5}, {"1": 4}, {"00": True}, {"00": 1.5}, {"00": -1}):
        with pytest.raises(ValueError):
            read_splitter(counts)
    for call in (
        lambda: output_axes(0, 0),
        lambda: propagation(1, 1, -1),
        lambda: splitter_circuit(1, 1, 1, "W"),
        lambda: interference_scan(0, 0, 0),
        lambda: hall_circuit(1j, 1, "Z"),
        lambda: optical_tensor(-1, 1, 0),
        lambda: hall_scan(1j, 1, 1, [1e-5]),
        lambda: hall_scan(1j, 0, 1, []),
        lambda: hall_circuit(1j, 2j),
        lambda: hall_circuit(1j, [1, 2]),
    ):
        with pytest.raises(ValueError):
            call()


def measure(ep, g, axis):
    p = Statevector.from_instruction(hall_circuit(ep, g, axis, measure=False)).probabilities()
    return p[0] - p[1]


def test_retarded_directional_loss():
    rng = np.random.default_rng(42)
    energy = np.linspace(0.08, 0.4, 32)
    eps, g = optical_tensor(
        energy,
        1000 + 1200j * rng.normal(size=32),
        400 * rng.normal(size=32) + 1j * rng.uniform(-900, 900, 32),
    )
    q = np.geomspace(0.0003, 0.04, 31)
    rule = hall_scan(eps, g, energy, q)
    p, m = surface_losses(eps, g, energy, q)
    assert p.shape == (32, 31) and np.min([p, m]) > 0
    np.testing.assert_allclose(surface_losses(eps, -g, energy, q), [m, p])
    x, y = np.array([[measure(a, b, axis) for a, b in zip(eps, g, strict=True)] for axis in "XY"])
    exact = (p - m) / (p + m)
    np.testing.assert_allclose(rule.contrast(x, y), exact, atol=1e-12)
    partial = rule.signs(x, 0.01)
    assert np.any(partial) and np.any(partial == 0)
    assert np.all((partial == 0) | (partial == np.sign(exact)))
    np.testing.assert_array_equal(rule.signs(x, 0, y=y, dy=0), np.sign(exact))
    angle = np.arctan2(rule.y_weight[0], rule.x_weight[0])
    circuit = np.array([measure(eps[0], g[0], a) for a in angle])
    expected = rule.margin(x, y)[0] + rule.eta[0]
    np.testing.assert_allclose(circuit * np.hypot(rule.x_weight[0], rule.y_weight[0]), expected)
    np.testing.assert_allclose(
        surface_losses(eps, g), np.array(surface_losses(eps, g, energy, [1e3]))[:, :, 0], rtol=1e-10
    )
    np.testing.assert_allclose(surface_losses(eps, 0)[0], -(1 / (1 + eps)).imag)
    assert not np.any(hall_scan(eps, 0, energy, q).signs(0, 0, y=0, dy=0))
    with pytest.raises(ValueError):
        rule.radius(-0.2)


def test_arc_rotation_and_certified_first_readout():
    eps, g = optical_tensor(0.13, 1447 + 98j, 304 + 776j)
    q = np.geomspace(0.0005, 0.01, 31)
    base = hall_scan(eps, g, 0.13, q)
    angle, rule = base.centred()
    u, v = [measure(eps, g, angle + t) for t in (0, np.pi / 2)]
    p, m = surface_losses(eps, g, 0.13, q)
    np.testing.assert_allclose(rule.contrast(u, v), (p - m) / (p + m))
    rho = np.hypot(rule.x_weight, rule.y_weight)
    assert np.max(abs(rule.y_weight / rho)) < np.max(abs(base.y_weight / rho))
    assert np.all(rule.first_signs(u, 0.02) == 1)
    assert not np.any(rule.first_signs(0, 1))
    with pytest.raises(ValueError):
        rule.first_signs(1.1, 0.001)
    _, single = hall_scan(eps, g, 0.13, [0.001]).centred()
    assert abs(single.y_weight.item()) < 1e-14
