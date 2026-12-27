import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector
from scipy.linalg import expm

from quscope.eels import (
    HubbardChain,
    angle_to_qa,
    collection_average,
    lehmann,
    mixed_response,
)
from quscope.eels.experimental import (
    HBN_ANCHORS,
    block_encoding,
    calibrate_hbn,
    hadamard_test,
    phase_estimation,
    stem_response,
    transition_form_factor,
)
from quscope.eels.instrument import HBAR_EV_FS


def test_interferometry_and_dilation():
    h = np.array([[1, 1j], [-1j, 1]])
    probe = np.array([1, 2j]) / np.sqrt(5)
    target = probe.conj() @ expm(-1j * h * 0.37 / HBAR_EV_FS) @ probe
    for part in ("real", "imag"):
        circuit = hadamard_test(h, 0.37, part, probe=probe)
        p = Statevector.from_instruction(circuit).probabilities([1])
        np.testing.assert_allclose(p[0] - p[1], getattr(target, part), atol=1e-10)
    encoding, scale = block_encoding(h)
    unitary = Operator(encoding).data
    np.testing.assert_allclose(unitary[:2, :2] * scale, h)
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(4), atol=1e-12)
    with pytest.raises(ValueError, match="Scale"):
        block_encoding(h, 1.9)


def test_phase_estimation_non_diagonal():
    h = np.array([[2.0, -1.0], [-1.0, 2.0]])
    circuit, bins = phase_estimation(h, 3, (-1.0, 7.0))
    probabilities = Statevector.from_instruction(circuit).probabilities([1, 2, 3])
    np.testing.assert_allclose(probabilities, np.isin(bins, [1, 3]) * 0.5, atol=1e-10)
    with pytest.raises(ValueError, match="spectrum"):
        phase_estimation(h, 3, (0, 3))


def test_mixed_and_probe():
    model = HubbardChain(2, U=1)
    s = lehmann(model, np.linspace(0, 5, 101), 0.2)
    q = [0, np.pi / 2, np.pi]
    mixed = mixed_response(s, q, q)
    np.testing.assert_allclose(mixed, mixed.swapaxes(0, 1).conj(), atol=1e-12)
    np.testing.assert_allclose(mixed[0], 0, atol=1e-12)
    assert np.linalg.eigvalsh(mixed.transpose(2, 0, 1)).min() > -1e-10
    # Only the central aperture pixel passes, so the probe is uniform.
    maps = stem_response(
        s,
        [[1, 1], [3, 1]],
        [[0, 0], [3, 1]],
        [[0, 0], [np.pi / 2, 0]],
        grid_size=8,
        pixel_size=1,
        convergence_mrad=0.01,
    )
    assert maps.shape == (2, 2, 101)
    np.testing.assert_allclose(maps[0], maps[1], atol=1e-12)
    np.testing.assert_allclose(maps[0, 1], mixed[-1, -1] * 2 / 64, atol=1e-12)
    with pytest.raises(ValueError, match="Hermitian"):
        stem_response(
            np.triu(s[:, :, 50])[:, :, None],
            [[1, 1], [3, 1]],
            [[0, 0]],
            [[0, 0]],
            grid_size=4,
            pixel_size=1,
        )


def test_geometry_and_multipole():
    qa = angle_to_qa([0, 1, 2], 200e3, 2.5)
    np.testing.assert_allclose(qa, [0, 0.626, 1.252], atol=0.002)
    response = np.stack([qa, 2 * qa], axis=1)
    np.testing.assert_allclose(collection_average(qa, response, (0.1, 0.3)), [0.2, 0.4])
    with pytest.raises(ValueError, match="efficiency"):
        collection_average(qa, response, (0, 1), [0, 0, 0])
    args = ([[-1], [0], [1]], [1, -2, 1], [[0.1], [0.5]])
    np.testing.assert_allclose(transition_form_factor(*args, order=1), 0)
    np.testing.assert_allclose(transition_form_factor(*args, order=2), [-0.01, -0.25])
    np.testing.assert_allclose(
        transition_form_factor(*args), 2 * np.cos([0.1, 0.5]) - 2
    )


def test_hbn_no_held_out_leakage():
    path = np.arange(31)
    e = np.linspace(5, 9, 100)
    spectra = np.tile(np.exp(-0.5 * ((e - 6.4) / 0.15) ** 2), (31, 1))
    levels = np.tile([6.4, 7.0, 7.5], (31, 1))
    withheld = np.setdiff1d(path, HBN_ANCHORS)
    spectra[withheld] = np.nan
    levels[withheld] = np.nan
    h = calibrate_hbn(path, e, spectra, levels)
    np.testing.assert_allclose(h[:, 0, 0], 6.4)
    np.testing.assert_allclose(h[:, 1:, 0], 0, atol=1e-6)
