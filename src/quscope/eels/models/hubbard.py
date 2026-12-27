"""Open, half-filled chains. All couplings are in eV."""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class HubbardChain:
    """Alternating hoppings (uniform if inter_hopping is omitted), U and V n_i n_{i+1}."""

    sites: int
    hopping: float = 1.0
    U: float = 4.0
    V: float = 0.0
    inter_hopping: float | None = None
    spacing_angstrom: float = 1.0

    def __post_init__(self):
        if not isinstance(self.sites, int) or self.sites < 2 or self.sites % 2:
            raise ValueError("sites must be an even integer >= 2")
        inter = self.hopping if self.inter_hopping is None else self.inter_hopping
        if not np.isfinite(
            [self.U, self.V, self.spacing_angstrom, self.hopping, inter]
        ).all():
            raise ValueError("Model parameters must be finite")
        if self.hopping <= 0 or self.spacing_angstrom <= 0 or inter < 0:
            raise ValueError(
                "Require positive hopping and spacing, nonnegative inter_hopping"
            )

    @property
    def bonds(self):
        inter = self.hopping if self.inter_hopping is None else self.inter_hopping
        return (self.hopping, inter) * (self.sites // 2 - 1) + (self.hopping,)

    @property
    def wires(self):
        """Rows are up and down. The physical order alternates at successive sites."""
        sites = np.arange(self.sites)
        up = 2 * sites + sites % 2
        return np.stack([up, up ^ 1])

    def sector(self):
        """Return basis indices, occupations [state, spin, site] and sparse Hamiltonian."""
        if self.sites > 8:
            raise ValueError(
                "Reference sector construction supports at most eight sites"
            )
        halves = [
            [sum(1 << int(i) for i in c) for c in combinations(row, self.sites // 2)]
            for row in self.wires
        ]
        basis = np.array([a | b for a, b in product(*halves)])
        occ = (basis[:, None, None] >> self.wires) & 1
        density = occ.sum(axis=1)
        diagonal = self.U * (occ[:, 0] * occ[:, 1]).sum(axis=1)
        diagonal = diagonal + self.V * (density[:, :-1] * density[:, 1:]).sum(axis=1)
        index = {bits: i for i, bits in enumerate(basis)}
        rows = list(range(len(basis)))
        cols, values = rows.copy(), list(diagonal)
        for j, hopping in enumerate(self.bonds):
            for spin, wires in enumerate(self.wires):
                a, b = wires[j : j + 2]
                mask = (1 << b) - (1 << (a + 1))
                for i in np.flatnonzero(occ[:, spin, j] != occ[:, spin, j + 1]):
                    # Jordan-Wigner parity of occupied modes strictly between a and b.
                    parity = int(basis[i] & mask).bit_count() % 2
                    rows.append(i)
                    cols.append(index[basis[i] ^ (1 << a) ^ (1 << b)])
                    values.append(-hopping * (-1) ** parity)
        return basis, occ, coo_matrix((values, (rows, cols)), dtype=float).tocsr()

    def dimer_state(self):
        """Isolated two-site ground state, in Qiskit's little-endian wire order."""
        pair = HubbardChain(2, self.hopping, self.U, self.V)
        basis, _, h = pair.sector()
        state = np.zeros(16)
        state[basis] = np.linalg.eigh(h.toarray())[1][:, 0]
        return state
