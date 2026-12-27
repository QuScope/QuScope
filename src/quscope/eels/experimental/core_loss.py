"""Classical hydrogenic K and L ionization edges for a parallel beam.

The generalized oscillator strengths and the L-shell correction tables follow
Egerton, Electron Energy-Loss Spectroscopy in the Electron Microscope, 3rd ed.
(Springer, 2011), Appendix B (SIGMAK3 and SIGMAL3). No quantum circuit is
involved. Energies are in eV, voltages in volts, angles in mrad and cross
sections in barn (1e-28 m^2).
"""

import numpy as np
from scipy.constants import physical_constants
from scipy.integrate import trapezoid

RYDBERG_EV = physical_constants["Rydberg constant times hc in eV"][0]
REST_ENERGY_EV = physical_constants["electron mass energy equivalent in MeV"][0] * 1e6
BOHR_AREA_BARN = 4 * np.pi * physical_constants["Bohr radius"][0] ** 2 * 1e28

# L-shell tables for Z = 13 (Al) to 36 (Kr): L3 and L1 thresholds in eV and
# the exponent of the empirical near-edge correction.
L_FIRST_Z = 13
L3_EDGE_EV = (
    73, 99, 135, 164, 200, 245, 294, 347, 402, 455, 513, 575,
    641, 710, 779, 855, 931, 1021, 1115, 1217, 1323, 1436, 1550, 1675,
)  # fmt: skip
L1_EDGE_EV = (
    118, 149, 189, 229, 270, 320, 377, 438, 500, 564, 628, 695,
    769, 846, 926, 1008, 1096, 1194, 1142, 1248, 1359, 1476, 1596, 1727,
)  # fmt: skip
L_EXPONENT = (
    0.52, 0.42, 0.30, 0.29, 0.22, 0.30, 0.22, 0.16, 0.12, 0.13, 0.13, 0.14,
    0.16, 0.18, 0.19, 0.22, 0.14, 0.11, 0.12, 0.12, 0.12, 0.10, 0.10, 0.10,
)  # fmt: skip


def _atomic_number(z, shell):
    if shell not in ("K", "L"):
        raise ValueError("shell must be 'K' or 'L'")
    last = L_FIRST_Z + len(L3_EDGE_EV) - 1
    low, high = (1, 118) if shell == "K" else (L_FIRST_Z, last)
    if (
        isinstance(z, bool)
        or not isinstance(z, int | np.integer)
        or not low <= z <= high
    ):
        raise ValueError(f"{shell}-shell model needs an integer Z from {low} to {high}")
    return int(z)


def _coulomb_factor(kh2, q, offset):
    """exp(-(2/k) atan(...)) / (1 - exp(-2 pi / k)), continued below threshold.

    The two branches meet smoothly at kh2 = 0. The floor on k only avoids 0/0.
    SIGMAK3 instead holds k at 0.1 there, which changes the K result by a few
    percent within about 1% of the hydrogenic threshold Zs^2 R.
    """
    k = np.maximum(np.sqrt(np.abs(kh2)), 1e-4)
    width = 2 * k if offset == 1 else k
    base = q - kh2 + offset
    with np.errstate(divide="ignore", invalid="ignore"):
        angle = np.arctan2(width, base)
        above = np.exp(-2 / k * angle) / (1 - np.exp(-2 * np.pi / k))
        below = ((base + width) / (base - width)) ** (-1 / k)
    return np.where(kh2 >= 0, above, below)


def hydrogenic_gos(z, shell, energy_ev, qa0_squared):
    """Generalized oscillator strength per atom, df/dE in 1/eV, on [energy, q].

    qa0_squared is (q a0)^2 with a0 the Bohr radius. It may be a vector or an
    array with one row per energy. The K shell counts both 1s electrons and
    the L shell all eight n=2 electrons. The L result includes Egerton's
    empirical correction, so it is not a pure hydrogenic quantity.
    """
    z = _atomic_number(z, shell)
    e = np.atleast_1d(np.asarray(energy_ev, dtype=float))[:, None]
    qa02 = np.asarray(qa0_squared, dtype=float)
    qa02 = qa02[None, :] if qa02.ndim == 1 else qa02
    if (
        e.ndim != 2
        or qa02.ndim != 2
        or qa02.shape[0] not in (1, len(e))
        or not np.isfinite(e).all()
        or not np.isfinite(qa02).all()
        or e.min() <= 0
        or qa02.min() < 0
    ):
        raise ValueError("Expected positive energies and nonnegative (q a0)^2")
    r = RYDBERG_EV
    if shell == "K":
        # One 1s electron screens the other.
        zs, electrons = (1.0, 1) if z == 1 else (z - 0.50, 2)
        q = qa02 / zs**2
        kh2 = e / (r * zs**2) - 1
        factor = _coulomb_factor(kh2, q, 1)
        denominator = ((q - kh2 + 1) ** 2 + 4 * kh2) ** 3
        return (
            128 * electrons * e / (r**2 * zs**4)
            * factor * (q + kh2 / 3 + 1 / 3) / denominator
        )  # fmt: skip
    index = z - L_FIRST_Z
    l3, l1, u = L3_EDGE_EV[index], L1_EDGE_EV[index], L_EXPONENT[index]
    zs = z - 0.35 * 7 - 1.7
    q = qa02 / zs**2
    kh2 = e / (r * zs**2) - 0.25
    factor = _coulomb_factor(kh2, q, 0.25)
    base = (q - kh2 + 0.25) ** 2 + kh2
    # 2p only below the L1 threshold, 2s and 2p above it.
    p_only = (
        2.25 * q**4
        - (0.75 + 3 * kh2) * q**3
        + (0.59375 - 0.75 * kh2 - 0.5 * kh2**2) * q**2
        + (0.11146 + 0.85417 * kh2 + 1.8833 * kh2**2 + kh2**3) * q
        + 0.0035807
        + kh2 / 21.333
        + kh2**2 / 4.5714
        + kh2**3 / 2.4
        + kh2**4 / 4
    ) / base**5
    both = (
        q**3
        - (5 / 3 * kh2 + 11 / 12) * q**2
        + (kh2**2 / 3 + 1.5 * kh2 + 65 / 48) * q
        + kh2**3 / 3
        + 0.75 * kh2**2
        + 23 / 48 * kh2
        + 5 / 64
    ) / base**4
    shape = np.where(e > l1, both, p_only)
    correction = (np.maximum(e + 0.1 - l3, 0) / (1.8 * z**2)) ** u
    # Transition metals keep white-line weight near threshold.
    if abs(z - 23) <= 5:
        correction = np.where(e - l3 <= 20, 1.0, correction)
    return correction * 32 * shape * factor * e / (r**2 * zs**4)


def core_loss_edge(
    z,
    shell,
    energy_ev,
    *,
    edge_ev=None,
    voltage=200e3,
    collection_mrad=10.0,
    q_points=129,
):
    """Single-scattering edge d(sigma)/dE in barn/eV for a collection semi-angle.

    The K edge needs its threshold edge_ev. The L edge defaults to the tabulated
    L3 threshold. The result is zero below threshold. It describes an isolated
    atom: no near-edge fine structure, white lines, plural scattering, beam
    convergence or channeling.
    """
    z = _atomic_number(z, shell)
    e = np.asarray(energy_ev, dtype=float)
    if edge_ev is None:
        if shell == "K":
            raise ValueError("Supply the K threshold edge_ev")
        edge_ev = L3_EDGE_EV[z - L_FIRST_Z]
    if (
        e.ndim != 1
        or not e.size
        or not np.isfinite(e).all()
        or e.min() <= 0
        or not np.isfinite([edge_ev, voltage, collection_mrad]).all()
        or min(edge_ev, voltage, collection_mrad) <= 0
        or not isinstance(q_points, int)
        or q_points < 3
    ):
        raise ValueError(
            "Expected positive energies, threshold, voltage and collection angle"
        )
    if e.max() >= voltage:
        raise ValueError("Energy loss must stay below the beam energy")
    gamma = 1 + voltage / REST_ENERGY_EV
    # T = m0 v^2 / 2 and (k0 a0)^2 for the incident electron.
    t = voltage * (1 + gamma) / (2 * gamma**2)
    k0_squared = gamma**2 * t / RYDBERG_EV
    r = RYDBERG_EV
    low = e**2 / (4 * r * t) + e**3 / (8 * gamma**3 * r * t**2)
    k1_squared = k0_squared - e / r * (gamma - e / (2 * REST_ENERGY_EV))
    high = (
        low
        + 4 * np.sqrt(k0_squared * k1_squared) * np.sin(collection_mrad * 0.5e-3) ** 2
    )
    log_q2 = np.linspace(np.log(low), np.log(high), q_points, axis=1)
    gos = hydrogenic_gos(z, shell, e, np.exp(log_q2))
    edge = BOHR_AREA_BARN * r**2 / (t * e) * trapezoid(gos, log_q2, axis=1)
    return np.where(e >= edge_ev, edge, 0.0)


def partial_cross_section(
    z,
    shell,
    window_ev,
    *,
    edge_ev=None,
    voltage=200e3,
    collection_mrad=10.0,
    energy_points=257,
    q_points=129,
):
    """Integrate the edge from threshold over window_ev. Returns barn per atom.

    Divide a background-subtracted edge integral by this value and by the
    low-loss integral over the same window to estimate an areal density,
    within the limits stated for core_loss_edge.
    """
    z = _atomic_number(z, shell)
    if edge_ev is None and shell == "L":
        edge_ev = L3_EDGE_EV[z - L_FIRST_Z]
    if (
        edge_ev is None
        or not np.isfinite([edge_ev, window_ev]).all()
        or min(edge_ev, window_ev) <= 0
        or not isinstance(energy_points, int)
        or energy_points < 3
    ):
        raise ValueError("Expected a positive threshold and integration window")
    # The edge falls roughly as a power law, so sample evenly in log energy.
    e = np.geomspace(edge_ev, edge_ev + window_ev, energy_points)
    edge = core_loss_edge(
        z,
        shell,
        e,
        edge_ev=edge_ev,
        voltage=voltage,
        collection_mrad=collection_mrad,
        q_points=q_points,
    )
    return float(trapezoid(edge, e))
