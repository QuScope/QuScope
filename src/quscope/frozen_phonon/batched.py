"""Detector signals of many configurations at once, on a GPU with CuPy or with NumPy."""

import numpy as np

from .signal import DetectorSignal


class BatchedSignal:
    """Same model as ``DetectorSignal``; pass ``xp=cupy`` to run on a GPU.

    The wave stays in reciprocal space across slices that hold no atoms, which saves two
    transforms per empty slice.
    """

    def __init__(self, signal: DetectorSignal, xp=np):
        self.signal, self.xp = signal, xp
        self.factors = {z: xp.asarray(f) for z, f in signal.factors.items()}
        self.propagator = xp.asarray(signal.propagator)
        self.mask = xp.asarray(signal.mask, dtype=float)
        self.frequency = [xp.asarray(f) for f in signal.frequency]

    def _members(self, z):
        """Per slice and element: padded atom indices and weights over configurations."""
        index = self.signal.slice_index(z)
        slices = [[] for _ in range(self.signal.num_slices)]
        for number in self.factors:
            atoms = np.flatnonzero(self.signal.numbers == number)
            for t in np.unique(index[:, atoms]):
                here = index[:, atoms] == t
                width = here.sum(axis=1).max()
                # True sorts first, so occupied entries fill the leading columns.
                order = np.argsort(~here, axis=1, kind="stable")[:, :width]
                slices[t].append(
                    (number, atoms[order], np.take_along_axis(here, order, axis=1))
                )
        return slices

    def __call__(self, displacements: np.ndarray) -> np.ndarray:
        """Signals for displacements of shape ``(configurations, atoms, 3)``."""
        xp, signal = self.xp, self.signal
        positions = signal.positions + np.asarray(displacements, dtype=float)
        count = len(positions)
        rows = np.arange(count)[:, None]
        phases = [
            xp.exp(
                -2j
                * np.pi
                * xp.asarray(positions[:, :, axis, None])
                * self.frequency[axis]
            )
            for axis in (0, 1)
        ]
        # An incident plane wave of unit probability is one reciprocal-space pixel.
        wave = xp.zeros((count, *signal.shape), dtype=complex)
        wave[:, 0, 0] = 1
        pending = 0
        for t, members in enumerate(self._members(positions[:, :, 2])):
            pending += t > 0
            if not members:
                continue
            phase = xp.zeros((count, *signal.shape), dtype=complex)
            for number, atoms, weight in members:
                x = phases[0][rows, atoms] * xp.asarray(weight[:, :, None], dtype=float)
                phase += self.factors[number] * xp.matmul(
                    x.transpose(0, 2, 1), phases[1][rows, atoms]
                )
            if pending:
                wave = wave * self.propagator**pending
                pending = 0
            wave = xp.fft.fft2(
                xp.fft.ifft2(wave) * xp.exp(1j * xp.fft.ifft2(phase).real)
            )
        result = xp.sum((wave.real**2 + wave.imag**2) * self.mask, axis=(1, 2))
        return result if xp is np else xp.asnumpy(result)
