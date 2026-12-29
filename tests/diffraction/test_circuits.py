"""Circuit stages against NumPy and closed forms."""

import numpy as np
import pytest

from quscope.diffraction import (
    Grid,
    multislice,
    plane_wave,
    probe,
    probe_wave,
    simulate,
    to_detector,
)

# Different sizes and lengths along x and y catch swapped registers.
GRID = Grid((16, 8), (6.0, 5.0), 200e3)


def classical_multislice(grid, wave, slices, thickness):
    kx, ky = grid.frequencies
    propagator = np.exp(-1j * np.pi * grid.wavelength * thickness * (kx**2 + ky**2))
    for index, potential in enumerate(slices):
        if index:
            wave = np.fft.ifft2(np.fft.fft2(wave) * propagator)
        wave = wave * np.exp(1j * grid.sigma * potential)
    return wave


def test_matches_classical_multislice_on_a_rectangular_grid():
    slices = np.random.default_rng(0).normal(0, 800, (3, *GRID.shape))
    options = {"position": (1.3, 2.2), "defocus": -40.0, "cs_mm": 0.1}
    circuit = probe(GRID, 14, **options)
    circuit.compose(multislice(GRID, slices, 20.0), inplace=True)
    circuit.compose(to_detector(GRID), inplace=True)
    wave = np.fft.ifft2(probe_wave(GRID, 14, **options), norm="ortho")
    exit_wave = classical_multislice(GRID, wave, slices, 20.0)
    expected = np.abs(np.fft.fft2(exit_wave, norm="ortho")) ** 2
    pattern = simulate(circuit, GRID).intensity
    np.testing.assert_allclose(pattern, np.fft.fftshift(expected), atol=1e-12)
    assert pattern.sum() == pytest.approx(1)


def test_plane_wave_through_a_grating_gives_bessel_orders():
    from scipy.special import jv

    grid = Grid((32, 4), (8.0, 4.0), 200e3)
    x = np.arange(32) * 8.0 / 32
    amplitude = 0.7
    potential = amplitude / grid.sigma * np.cos(2 * np.pi * x / 8.0)
    circuit = plane_wave(grid)
    circuit.compose(
        multislice(grid, np.tile(potential[:, None], (1, 4)), 1.0), inplace=True
    )
    circuit.compose(to_detector(grid), inplace=True)
    pattern = simulate(circuit, grid).intensity
    orders = np.arange(-3, 4)
    np.testing.assert_allclose(
        pattern[16 + orders, 2], jv(orders, amplitude) ** 2, atol=1e-12
    )


@pytest.mark.parametrize("position", [(0.0, 0.0), (1.5, 3.125), (4.125, 0.625)])
def test_probe_is_centred_on_the_requested_position(position):
    wave = simulate(probe(GRID, 14, position=position), GRID).intensity
    wave = np.fft.ifftshift(wave)  # the circuit ends in real space here
    peak = np.unravel_index(wave.argmax(), wave.shape)
    pixel = np.array(GRID.extent) / GRID.shape
    np.testing.assert_allclose(peak * pixel, position)


def test_grid_angles():
    assert GRID.num_qubits == 7
    assert GRID.angle_mrad[1, 0] == pytest.approx(1e3 * GRID.wavelength / 6.0)
    assert GRID.angle_mrad[0, 1] == pytest.approx(1e3 * GRID.wavelength / 5.0)
    assert GRID.max_angle_mrad == pytest.approx(GRID.angle_mrad[0, 4])


@pytest.mark.parametrize(
    "shape, extent, voltage",
    [
        ((12, 8), (5, 5), 200e3),
        ((1, 8), (5, 5), 200e3),
        ((8, 8, 8), (5, 5), 200e3),
        ((8, 8), (0, 5), 200e3),
        ((8, 8), (5,), 200e3),
        ((8, 8), (5, 5), 0),
    ],
)
def test_rejects_bad_grids(shape, extent, voltage):
    with pytest.raises(ValueError):
        Grid(shape, extent, voltage)


def test_rejects_bad_stages():
    with pytest.raises(ValueError, match="semiangle"):
        probe_wave(GRID, 1.01 * GRID.max_angle_mrad)
    with pytest.raises(ValueError, match="shape"):
        multislice(GRID, np.zeros((2, 8, 16)), 2.0)
    with pytest.raises(ValueError, match="finite"):
        multislice(GRID, np.full(GRID.shape, np.nan), 2.0)
    with pytest.raises(ValueError, match="slice_thickness"):
        multislice(GRID, np.zeros(GRID.shape), 0.0)
    with pytest.raises(ValueError, match="qubits"):
        simulate(plane_wave(Grid((8, 8), (5, 5), 200e3)), GRID)



