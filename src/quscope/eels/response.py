"""Reprojectable time records and signed spectra."""

from dataclasses import dataclass

import numpy as np

from .algorithms.local_kick import Records
from .instrument import collection_matrix, sine_kernel
from .models import HubbardChain
from .operators import parity_weights, plane_waves, project
from .spatial_response import charge_coefficients, integrate

CHANNELS = ("parallel", "opposite", "charge", "magnetization")


@dataclass
class EELSResult:
    """The two spin-relative columns determine charge and longitudinal magnetization."""

    qa: np.ndarray
    energy_ev: np.ndarray
    times_fs: np.ndarray
    energy_resolution: float
    signal: np.ndarray
    resources: dict
    model: HubbardChain
    records: Records | None = None
    covariance: np.ndarray | None = None

    def resource_summary(self):
        return self.resources.copy()

    @property
    def q_rad_angstrom(self):
        """Angular transfer in radians per Angstrom."""
        return self.qa / self.model.spacing_angstrom

    @property
    def site_spectra(self):
        """Signed spin-relative response [spin, detector, source, energy]."""
        kernel = sine_kernel(
            self.times_fs, self.energy_resolution, energy=self.energy_ev
        )
        return self.signal @ kernel.T

    @property
    def site_response(self):
        """Charge response [detector, source, energy] including any nonreciprocity."""
        return self.site_spectra.sum(axis=0)

    def at_momenta(self, qa):
        """Return four channels [channel, qa, energy] from these same measurements."""
        qa = np.asarray(qa)
        if qa.ndim != 1 or not len(qa) or not np.isfinite(qa).all():
            raise ValueError("Expected a finite vector of momenta")
        w = plane_waves(self.signal.shape[1], qa)
        same, other = [project(s, w).real for s in self.site_spectra]
        return np.stack([same, other, same + other, same - other])

    @property
    def spectra(self):
        return self.at_momenta(self.qa)

    @property
    def charge(self):
        return self.spectra[2]

    def spectrum(self, *, collection_mrad=None, voltage=200e3):
        """One charge spectrum, averaged over the zone or a circular collection aperture."""
        matrix = collection_matrix(self.model, collection_mrad, voltage)
        kernel = sine_kernel(
            self.times_fs, self.energy_resolution, energy=self.energy_ev
        )
        signal = np.einsum("ji,ijt->t", matrix, self.signal.sum(axis=0))
        errors = None
        if self.covariance is not None:
            # Project shared shots before propagating uncertainty to each energy.
            coeff = charge_coefficients(matrix[None], len(self.covariance))[0]
            variance = np.einsum("ji,jtik,jk->t", coeff, self.covariance, coeff)
            errors = np.sqrt(np.maximum(0, (kernel**2) @ variance))
        return EELSSpectrum(self, kernel @ signal, errors, collection_mrad, voltage)

    def spatial_response(self, weights=None):
        if weights is None:
            weights = parity_weights(self.signal.shape[1])
        return project(self.site_response, weights).real

    def spatial_areas(self, window, weights=None):
        """Integrals with shared-shot error estimates, defaulting to qa=pi/2 even and odd."""
        if weights is None:
            weights = parity_weights(self.signal.shape[1])
        kernel = sine_kernel(self.times_fs, self.energy_resolution, window=window)
        return integrate(self.signal, self.covariance, weights, kernel)

    def momentum_areas(self, window):
        """Integrated charge and full momentum covariance for the sampled qa path."""
        return self.spatial_areas(window, plane_waves(self.model.sites, self.qa))

    def plot_dispersion(self, ax=None):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        charge = self.charge
        peak = max(np.max(np.abs(charge)), np.finfo(float).eps)
        mesh = ax.pcolormesh(
            self.qa / np.pi,
            self.energy_ev,
            charge.T,
            shading="auto",
            cmap="RdBu_r",
            vmin=-peak,
            vmax=peak,
        )
        ax.set(xlabel="Momentum qa / π", ylabel="Energy loss (eV)")
        ax.figure.colorbar(mesh, ax=ax, label="Signed charge response (1/eV)")
        return ax

    def plot_spin_contributions(self, index=-1, ax=None):
        return self._lines(
            self.spectra[:3, index],
            CHANNELS[:3],
            ax,
            f"Spin contributions at qa = {self.qa[index] / np.pi:.3g}π",
        )

    def plot_spatial_response(self, ax=None):
        return self._lines(
            self.spatial_response(), ("Even", "Odd"), ax, "Charge at qa = π/2"
        )

    def _lines(self, series, names, ax, title):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        for row, name in zip(series, names, strict=True):
            ax.plot(self.energy_ev, row, label=name)
        ax.set(xlabel="Energy loss (eV)", ylabel="Signed response (1/eV)", title=title)
        ax.legend()
        return ax


@dataclass
class EELSSpectrum:
    """One signed loss curve and its pointwise shot errors, retaining the original data."""

    response: EELSResult
    intensity: np.ndarray
    standard_errors: np.ndarray | None
    collection_mrad: float | None
    voltage: float

    @property
    def energy_ev(self):
        return self.response.energy_ev

    def resource_summary(self):
        return self.response.resource_summary()

    def plot(self, ax=None, *, label=None):
        """Plot the spectrum with a one-standard-error band for sampled data."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        if label is None:
            label = (
                "Full zone"
                if self.collection_mrad is None
                else f"{self.collection_mrad:g} mrad at {self.voltage / 1000:g} kV"
            )
        (line,) = ax.plot(self.energy_ev, self.intensity, label=label)
        if self.standard_errors is not None:
            ax.fill_between(
                self.energy_ev,
                self.intensity - self.standard_errors,
                self.intensity + self.standard_errors,
                color=line.get_color(),
                alpha=0.2,
            )
        ax.set(xlabel="Energy loss (eV)", ylabel="Signed charge response (1/eV)")
        ax.legend()
        return ax
