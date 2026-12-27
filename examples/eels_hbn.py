"""Benchmark with Liu et al. Figshare v1, doi:10.6084/m9.figshare.30960242.v1.

Usage: python examples/eels_hbn.py path/to/Figshare.zip
Adapted from q-resolved-eels (see src/quscope/eels/LICENSE).
"""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from qiskit.quantum_info import Statevector
from scipy.interpolate import interp1d

from quscope.eels.experimental import (
    HBN_ANCHORS,
    HBN_FWHM,
    calibrate_hbn,
    hadamard_test,
    phase_estimation,
)
from quscope.eels.instrument import HBAR_EV_FS, gaussian_lines

ARCHIVE_SHA256 = "c9beba0874a57840998d2bf8898d1e8fa7d2b417f2721830c4fcc29f05941ff3"


def table(archive, book, sheet, width):
    # The pinned workbooks have a single header row and contiguous numeric columns.
    prefix = "DataNaturePhysicstofigshare/SourceData_"
    with ZipFile(BytesIO(archive.read(prefix + book + ".xlsx"))) as workbook:
        names = [
            s.get("name")
            for s in ElementTree.fromstring(workbook.read("xl/workbook.xml")).findall(
                ".//{*}sheet"
            )
        ]
        xml = workbook.read(f"xl/worksheets/sheet{names.index(sheet) + 1}.xml")
        rows = ElementTree.fromstring(xml).findall(".//{*}row")
        return np.array(
            [[float(cell.findtext("{*}v")) for cell in row[:width]] for row in rows[1:]]
        )


def benchmark(filename):
    raw = Path(filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Expected Figshare 30960242 v1, file 60669488")
    with ZipFile(BytesIO(raw)) as archive:
        theory = table(archive, "EELS", "Theorydata", 32)
        branches = table(archive, "EELS", "Thoery_XB", 4)[:, 1:]
        path = table(archive, "calculations", "exciton_band_withupdate", 3)[:31, 0]
    energy, target = theory[:, 0], theory[:, 1:].T
    h = calibrate_hbn(path, energy, target, branches)
    levels, modes = np.linalg.eigh(h)
    model = np.stack(
        [
            gaussian_lines(energy, e, HBN_FWHM) @ abs(v[0]) ** 2
            for e, v in zip(levels, modes, strict=True)
        ]
    )
    anchors = list(HBN_ANCHORS)
    baseline = interp1d(
        path[anchors],
        target[anchors] / target[anchors].max(axis=1, keepdims=True),
        axis=0,
    )(path)
    held_out = np.setdiff1d(np.arange(len(path)), anchors)

    def normalize(array):
        rows = array[held_out][:, (energy >= 5.5) & (energy <= 8.5)]
        return rows / rows.max(axis=1, keepdims=True)

    for name, pred in (
        ("Eight-state model", model),
        ("Interpolated intensity", baseline),
    ):
        error = np.linalg.norm(normalize(pred) - normalize(target)) / np.linalg.norm(
            normalize(target)
        )
        print(f"{name} relative shape error on 14 held-out spectra {error:.2%}")

    # Gamma is an anchor. Check the circuits against the same calibrated Hamiltonian.
    gamma = 18
    exact = abs(modes[gamma, 0]) ** 2 @ np.exp(-1j * levels[gamma] / HBAR_EV_FS)
    for part in ("real", "imag"):
        circuit = hadamard_test(h[gamma], 1.0, part)
        prob = Statevector.from_instruction(circuit).probabilities([3])
        np.testing.assert_allclose(prob[0] - prob[1], getattr(exact, part), atol=1e-8)
    circuit, bins = phase_estimation(h[gamma], 7, (5.0, 9.0))
    prob = Statevector.from_instruction(circuit).probabilities(range(3, 10))
    estimated = gaussian_lines(energy, bins, HBN_FWHM) @ prob
    print(
        f"Gamma peak in eV, ideal QPE {energy[estimated.argmax()]:.3f}, exact model {energy[model[gamma].argmax()]:.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    benchmark(parser.parse_args().archive)
