"""Checks of the common-error projection, conjugate circuits and decision logic."""

import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector

from quscope.eels.experimental import dynamics as d
from quscope.eels.experimental.dispersion import BrightState


def problem():
    rng = np.random.default_rng(1197)

    def grid(shape):
        return 0.72 * np.exp(1j * rng.uniform(-np.pi, np.pi, shape))

    base, other, controls = (grid((3, 18)) for _ in range(3))
    return {"base": base, "new": other}, controls


def halves(a):
    return np.stack([a, a])[None]


def test_transfer_and_projection_against_complex_least_squares():
    models, ctl = problem()
    z = ctl[0]
    gain = 1 + (-0.28 + 0.12j) * np.arange(1, 19) / 18
    offset = 0.012 - 0.005j
    fit = d.fit_control_transfer(z, gain * z + offset)
    np.testing.assert_allclose(fit.gain, gain)
    np.testing.assert_allclose(fit.correct_training(gain * ctl + offset), ctl)
    np.testing.assert_allclose(fit.forward(ctl), gain * ctl + offset)
    with pytest.raises(ValueError):
        d.fit_control_transfer(z * 0, z)
    with pytest.raises(ValueError):
        d.ControlTransfer(gain * 0, offset).correct_training(z)
    x = np.concatenate([models["base"], ctl])
    y = np.stack([np.concatenate([m, ctl]) for m in models.values()])
    actual = d._remove_shared(y, x)
    for t in range(x.shape[-1]):
        a = np.column_stack([np.ones(len(x)), x[:, t]])
        expected = (np.eye(len(x)) - a @ np.linalg.pinv(a)) @ y[:, :, t].T
        np.testing.assert_allclose(actual[:, :, t].T, expected, atol=1e-13)
    flat = np.ones_like(x)
    np.testing.assert_allclose(
        d._remove_shared(y, flat), y - y.mean(axis=1, keepdims=True)
    )


def test_distinguish_gain_and_dynamics_with_conjugate_challenge():
    m, c = problem()
    g = 0.57 * np.exp(0.6j * np.arange(18))
    b = 0.05 - 0.02j
    inputs = [halves(g * x + b) for x in m.values()]
    outputs = halves(g * c + b)

    def call(x):
        return d.audit_dynamics(
            m,
            c,
            x,
            outputs if len(x) == 1 else np.concatenate([outputs, outputs.conj()]),
            4096,
            tolerance=0.1,
        )

    result = call(inputs[0])
    assert result.outcome == "shared_error" and result.selected == "base"
    assert result.checks[0].raw["base"].lower > 0.1
    result = call(inputs[1])
    assert result.outcome == "change_candidate" and result.baseline_excluded
    assert result.selected == "new"
    result = call(np.concatenate([inputs[1], inputs[1].conj()]))
    assert result.outcome == "change_supported" and result.selected == "new"
    clash = call(np.concatenate([inputs[1], inputs[0].conj()]))
    assert clash.outcome == "encoding_conflict" and clash.selected is None


def test_controls_uncertainty_and_discrepancy_budget():
    m, c = problem()

    def call(t, ctl, n=4096, **kw):
        return d.audit_dynamics(m, c, halves(t), halves(ctl), n, tolerance=0.1, **kw)

    assert call(m["base"], c).outcome == "baseline_compatible"
    assert call(m["new"], c, bias_rms=0.11).selected is None
    assert call(-m["new"], c).outcome == "unexplained"
    assert call(m["base"], c * 0).outcome == "control_failure"
    assert call(m["new"], c, control_forecast=-c[:1]).outcome == "control_failure"
    assert call(m["new"], c, n=3).selected is None
    assert call(m["base"], c, control_forecast=c[:1]).selected == "base"
    with pytest.raises(ValueError):
        call(m["new"], c, alpha=0.0)
    with pytest.raises(ValueError):
        call(m["new"], c, n=0)
    with pytest.raises(ValueError):
        call(m["new"] * 3, c)
    with pytest.raises(ValueError):
        call(m["new"], c, bias_rms=-1.0)
    same = halves(c)
    with pytest.raises(ValueError, match="disjoint"):
        d.audit_dynamics(m, c, same, same, 512, tolerance=0.1)
    with pytest.raises(ValueError, match="disjoint"):
        d.audit_dynamics(
            m, c, halves(m["new"]), np.broadcast_to(c.copy(), same.shape), 512, tolerance=0.1
        )
    with pytest.raises(ValueError):
        d.audit_dynamics(m, c[:1], halves(m["new"]), halves(c[:1]), 512, tolerance=0.1)


def test_independent_qiskit_compilation_of_conjugate_transitions():
    model = BrightState([[6.61, 0.16], [0.16, 6.86]], 0.7, 6.90)
    kicks = np.array([0.16, -0.28])
    u = Operator(model.step()).data[np.ix_([1, 2], [1, 2])]
    step = u @ np.diag(np.exp(-1j * 0.7 * kicks / d.HBAR_EV_FS))
    for src, dst in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        for n in [1, 7, 14]:
            truth = np.linalg.matrix_power(step, n)[dst, src]
            for reverse in [True, False]:
                xy = []
                for axis in "XY":
                    qc = d.response_circuit(
                        model,
                        kicks,
                        n,
                        axis=axis,
                        source=src,
                        probe=dst,
                        conjugate=reverse,
                    )
                    assert qc.count_ops()["measure"] == 1
                    psi = Statevector.from_instruction(
                        qc.remove_final_measurements(inplace=False)
                    )
                    xy.append(1 - 2 * psi.probabilities([dst])[1])
                np.testing.assert_allclose(
                    complex(*xy), truth.conjugate() if reverse else truth, atol=1e-13
                )
    for bad in ([0.2], [0.0, np.inf]):
        with pytest.raises(ValueError):
            d.response_circuit(model, bad, 3)


def test_transfer_readout_intercept_and_distinct_control_counts():
    models, controls = problem()
    z = controls[0]
    target = (0.97 - 0.05j * np.arange(1, 19) / 18) * z + 0.01 + 0.01j
    fit = d.fit_control_transfer(z, target, readout=(0.01, 0.02))
    np.testing.assert_allclose(fit.forward(z), target, atol=1e-13)
    with pytest.raises(ValueError):
        d.fit_control_transfer(z, target, readout=(0.52, 0.52))

    def decide(rates):
        return d.audit_dynamics(
            models,
            controls,
            halves(models["new"]),
            halves(controls),
            256,
            tolerance=0.12,
            control_shots=rates,
            control_forecast=controls[:1],
        )

    low = decide([256, 256, 256]).checks[0]
    more = decide([1024, 256, 256]).checks[0]
    assert low.profiled == more.profiled and low.visibility == more.visibility
    assert more.transfer.upper == pytest.approx(low.transfer.upper / 2)
    for bad in ([1, 2], [0, 512, 1024], 512.5):
        with pytest.raises(ValueError):
            decide(bad)


def test_forecasts_must_be_disjoint_and_controls_distinct():
    models, c = problem()
    raw = halves(models["new"])
    with pytest.raises(ValueError, match="independent"):
        d.audit_dynamics({"leak": raw[0, 0]}, c, raw, halves(c), 512, tolerance=0.12)
    with pytest.raises(ValueError, match="distinct"):
        d.audit_dynamics(models, c * 0, raw, halves(c * 0), 512, tolerance=0.12)
