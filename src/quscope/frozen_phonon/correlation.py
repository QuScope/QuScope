"""Models of correlated thermal displacements in a periodic cell.

``exponential_correlation`` is a stress test and not a phonon model. ``harmonic_covariance``
gives the classical thermal covariance kT / K(k) of a cubic crystal with central springs.
A simulated cell only holds wavevectors commensurate with its periods, and those alone make
a narrow specimen vibrate like a rod. Each of them therefore carries the bulk covariance
averaged over the Brillouin-zone patch around it. Correlations longer than the cell cannot
be represented.
"""

import numpy as np

BOLTZMANN_EV = 8.617333262e-5
GPA_ANGSTROM = 6.241509074e-3  # GPa * Angstrom in eV/Angstrom^2


def unit_diagonal(covariance: np.ndarray) -> np.ndarray:
    """Correlation matrix of a covariance matrix."""
    scale = np.sqrt(np.diag(covariance))
    return covariance / np.outer(scale, scale)


def exponential_correlation(atoms, correlation_length: float) -> np.ndarray:
    """exp(-distance / correlation_length) summed over periodic images, for each axis."""
    if correlation_length <= 0:
        raise ValueError("the correlation length must be positive")
    lengths = atoms.cell.lengths()
    reach = np.ceil(12 * correlation_length / lengths).astype(int)
    images = (np.array(list(np.ndindex(*(2 * reach + 1)))) - reach) * lengths
    separation = (atoms.positions[None] - atoms.positions[:, None]) % lengths
    # A crystal has few distinct separations, so sum the images once for each.
    distinct, inverse = np.unique(
        np.round(separation / lengths, 9).reshape(-1, 3) % 1,
        axis=0,
        return_inverse=True,
    )
    sums = [
        np.exp(-np.linalg.norm(images + row, axis=1) / correlation_length).sum()
        for row in distinct * lengths
    ]
    kernel = np.array(sums)[inverse.ravel()].reshape(separation.shape[:2])
    return np.kron(unit_diagonal(kernel), np.eye(3))


def srtio3_springs(lattice: float = 3.905, sr_o_share: float = 0.5) -> list:
    """Central springs ``(Z1, Z2, length, stiffness)`` for SrTiO3 near room temperature.

    Ti-O, Sr-O and O-O springs reproduce C11 = 318 GPa and the mean of C12 = 103 and
    C44 = 124 GPa; central forces require C12 = C44. How the remaining stiffness divides
    between Sr-O and O-O is a free choice.
    """
    shared = (103.0 + 124.0) * lattice * GPA_ANGSTROM
    return [
        (22, 8, 0.5 * lattice, 2 * (318.0 * lattice * GPA_ANGSTROM - shared)),
        (38, 8, 0.5**0.5 * lattice, sr_o_share * shared),
        (8, 8, 0.5**0.5 * lattice, (1 - sr_o_share) * shared),
    ]


def _bonds(basis, numbers, lattice, springs):
    """Bonds of the infinite crystal from each basis atom: (i, j, vector, spring matrix)."""
    for i, j in np.ndindex(len(basis), len(basis)):
        for first, second, length, stiffness in springs:
            if sorted((int(numbers[i]), int(numbers[j]))) != sorted((first, second)):
                continue
            for image in np.ndindex(5, 5, 5):
                vector = basis[j] - basis[i] + (np.array(image) - 2) * lattice
                distance = np.linalg.norm(vector)
                if abs(distance - length) < 1e-6 * lattice:
                    unit = vector / distance
                    yield i, j, vector, stiffness * np.outer(unit, unit)


def harmonic_covariance(
    atoms, lattice: float, springs: list, temperature: float = 300.0, mesh: int = 32
) -> np.ndarray:
    """Thermal covariance [Angstrom^2] over (atom, axis), shape ``(3n, 3n)``.

    Args:
        atoms: undisplaced supercell of a simple cubic lattice with any basis.
        lattice: cubic lattice constant [Angstrom].
        springs: ``(Z1, Z2, bond length, stiffness [eV/Angstrom^2])`` for every bond type.
        temperature: in kelvin.
        mesh: wavevectors per axis of the Brillouin zone, rounded up to an even number per
            patch so that no point falls on the uniform translation.

    ``unit_diagonal`` turns the result into the correlation matrix for ``Displacements``.
    """
    positions, numbers, lengths = atoms.positions, atoms.numbers, atoms.cell.lengths()
    repeats = np.rint(lengths / lattice).astype(int)
    if not np.allclose(repeats * lattice, lengths, rtol=1e-6):
        raise ValueError("the cell must be a whole number of cubic unit cells")
    fractions = np.round((positions - positions[0]) / lattice % 1, 6) % 1
    sites, first, site = np.unique(
        fractions, axis=0, return_index=True, return_inverse=True
    )
    site = site.ravel()
    count = len(sites)
    if count * np.prod(repeats) != len(positions):
        raise ValueError("the atoms are not a complete undisplaced supercell")
    bonds = list(_bonds(sites * lattice, numbers[first], lattice, springs))
    per_patch = 2 * np.ceil(mesh / repeats / 2).astype(int)
    offsets = [(np.arange(m) + 0.5) / m - 0.5 for m in per_patch]
    patch = np.stack(np.meshgrid(*offsets, indexing="ij"), -1).reshape(-1, 3)
    # Covariance of every atom with one representative of each site. Translation gives the rest.
    columns = np.zeros((len(positions), 3, count, 3))
    for index in np.ndindex(*repeats):
        center = 2 * np.pi * np.array(index) / lengths
        wavevectors = center + 2 * np.pi * patch / lengths
        matrix = np.zeros((len(wavevectors), count, 3, count, 3), dtype=complex)
        for i, j, vector, spring in bonds:
            matrix[:, i, :, i, :] += spring
            matrix[:, i, :, j, :] -= (
                np.exp(1j * wavevectors @ vector)[:, None, None] * spring
            )
        inverse = np.linalg.inv(matrix.reshape(len(wavevectors), 3 * count, 3 * count))
        mean = inverse.mean(axis=0).reshape(count, 3, count, 3)
        phase = np.exp(-1j * positions @ center)
        columns += (
            phase[:, None, None, None] * mean[site] * phase[first].conj()[:, None]
        ).real
    cells = (
        np.rint((positions - positions[first][site]) / lattice).astype(int) % repeats
    )
    lookup = np.empty((count, *repeats), dtype=int)
    lookup[(site, *cells.T)] = np.arange(len(positions))
    covariance = np.empty((len(positions), 3, len(positions), 3))
    for atom, (kind, cell) in enumerate(zip(site, cells, strict=True)):
        moved = lookup[(site, *((cells - cell) % repeats).T)]
        covariance[:, :, atom] = columns[moved, :, kind]
    covariance = covariance.reshape(3 * len(positions), -1) / np.prod(repeats)
    return BOLTZMANN_EV * temperature * (covariance + covariance.T) / 2
