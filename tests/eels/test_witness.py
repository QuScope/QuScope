"""Test shared-control coefficient accounting and simultaneous one-sided tests."""

import numpy as np
import pytest

from quscope.eels.experimental import witness as w


def inputs():
    z = np.exp(2j * np.pi * np.arange(3)[:, None] / 3 + 0.3j * np.arange(9))
    f = np.array([0.52 * z[:2], 0.4j * z[:2]])
    h = f.copy()
    h[1] *= -1
    gain = 0.7 * np.exp(0.1j * np.arange(9))
    c = np.stack([np.stack([gain * z - 0.03j] * 2)] * 2)
    y = np.stack([gain * h - 0.03j] * 2, axis=1)
    return {"f": f, "h": h}, z, y, c


def run(inputs, n=5000, bias=0):
    return w.response_witnesses(*inputs, n, bias_rms=bias, control_tolerance=0.12)


def test_real_projection_and_exact_noise_weights_from_dense_design():
    models, z, y, c = inputs()
    answer = run((models, z, y, c))
    assert answer.possible == ("h",) and answer.excluded == ("f",)
    a, b = answer.witnesses
    assert abs(b.projection) < 1e-12 and a.excluded and not b.excluded
    diff = (models["h"] - models["f"])[1]
    # Explicit per-lag matrix from controls to the two forecast rows.
    proj = norm = 0.0
    for j, col in enumerate(z.T):
        design = np.column_stack([np.ones(len(col)), col])
        f = np.column_stack([np.ones(2), models["f"][1, :, j]])
        residual = np.column_stack([np.eye(2), -f @ np.linalg.pinv(design)])
        weights = diff[:, j].conj() @ residual / np.linalg.norm(diff)
        proj += (weights @ np.r_[y[1, 0, :, j], c[1, 0, :, j]]).real
        norm += np.sum(abs(weights) ** 2)
    assert a.projection == pytest.approx(proj / np.sqrt(diff.size))
    assert a.radius == pytest.approx(
        np.sqrt(np.log(6 / 0.01) * norm / (5000 * diff.size))
    )


def test_duplicate_forecast_bad_controls_and_uncertainty():
    m, z, y, c = inputs()
    m["same"] = m["h"].copy()
    a = run((m, z, y, c))
    assert a.possible == ("h", "same") and a.outcome == "unresolved"
    assert not run((m, z, y, c), bias=1.0).excluded
    c[0, :, -1] = 0
    assert run((m, z, y, c)).outcome == "control_failure"
    c[:] = 0
    assert not run((m, z, y, c)).excluded


def test_invalid_samples_and_control_design():
    m, z, y, c = inputs()
    for data in [
        (m, z, y, c[:1]),
        (m, z, y, np.broadcast_to(c[:1], c.shape)),
        (m, z, y, np.broadcast_to(c[:, :1], c.shape)),
        (m, z, c[:, :, :2], c),
        (m, z * 0, y, c),
        ({"a": y[:, 0], "b": m["h"]}, z, y, c),
        (m, z, y * 5, c),
    ]:
        with pytest.raises(ValueError):
            run(data)
    with pytest.raises(ValueError):
        run(inputs(), n=0)
