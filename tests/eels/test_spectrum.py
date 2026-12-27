import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.special import roots_chebyu

from quscope import get_backend
from quscope.eels import EELS, HubbardChain, MomentumEELS, angle_to_qa

MODEL = HubbardChain(4, U=2, inter_hopping=0.6, spacing_angstrom=2.5)


def test_single_spectrum_matches_zone_average():
    energy = np.linspace(0, 5, 67)
    spectrum = EELS(MODEL, algorithm="exact").run(energy_ev=energy)
    np.testing.assert_array_equal(spectrum.energy_ev, energy)
    result = spectrum.response
    expected = trapezoid(result.charge, result.qa, axis=0) / np.pi
    np.testing.assert_allclose(spectrum.intensity, expected, atol=1e-13)
    assert spectrum.standard_errors is None
    assert spectrum.resource_summary()["shots"] == 0
    assert spectrum.intensity.max() > 0.1
    # The user-facing momentum grid has no effect on the integral.
    coarse = MomentumEELS(MODEL, algorithm="exact").run(2, energy_ev=energy)
    np.testing.assert_allclose(coarse.spectrum().intensity, expected, atol=1e-13)


@pytest.mark.parametrize("reflect", [True, False])
def test_disk_collection_and_replay(reflect):
    settings = {
        "collection_mrad": 3.5,
        "voltage": 120e3,
        "reflect": reflect,
        "shots": 500,
    }
    exp = EELS(MODEL, backend=get_backend("simulator", seed=17), **settings)
    spectrum = exp.run()
    response = spectrum.response
    # A uniform disk projects onto the chain with a semicircular density.
    x, weights = roots_chebyu(64)
    radius = angle_to_qa(3.5, 120e3, MODEL.spacing_angstrom)
    expected = np.average(response.at_momenta(radius * x)[2], axis=0, weights=weights)
    np.testing.assert_allclose(spectrum.intensity, expected, atol=1e-13)
    replay = exp.replay(response.records)
    np.testing.assert_allclose(replay.intensity, spectrum.intensity)
    np.testing.assert_allclose(replay.standard_errors, spectrum.standard_errors)
    assert spectrum.standard_errors.shape == spectrum.energy_ev.shape
    assert spectrum.standard_errors[0] == 0 and spectrum.standard_errors.max() > 0
    assert spectrum.resource_summary()["shots"] == exp.resource_summary()["shots"]
    # Zone averaging cancels off-site terms. Reflected measurements count twice.
    from quscope.eels.instrument import sine_kernel

    kernel = sine_kernel(
        response.times_fs, response.energy_resolution, energy=response.energy_ev
    )
    var = np.zeros(len(response.times_fs))
    for j, cov in enumerate(response.covariance):
        indices = [j, j + MODEL.sites]
        var += cov[:, indices][:, :, indices].sum(axis=(1, 2))
    expected_error = np.sqrt(kernel**2 @ var) / len(response.covariance)
    np.testing.assert_allclose(
        response.spectrum().standard_errors, expected_error, atol=1e-13
    )


@pytest.mark.parametrize(
    "angle, voltage", [(0, 200e3), (-1, 200e3), (np.nan, 200e3), (2, 0)]
)
def test_geometry_rejected_before_execution(angle, voltage):
    with pytest.raises(ValueError):
        EELS(MODEL, collection_mrad=angle, voltage=voltage)
