# QuScope v0.4.1 · Quantum Algorithms for Electron Microscopy

[![PyPI version](https://badge.fury.io/py/quscope.svg)](https://badge.fury.io/py/quscope)
[![Documentation Status](https://readthedocs.org/projects/quscope/badge/?version=latest)](https://quscope.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Qiskit 2.x](https://img.shields.io/badge/Qiskit-2.x-purple.svg)](https://qiskit.org/)

**QuScope** is a Python package for applying quantum computing algorithms to Transmission Electron Microscopy (TEM) simulation. Built on Qiskit, it expresses the TEM image-formation pipeline as quantum circuits — the electron wavefunction is amplitude-encoded on qubits, and every optical element (phase grating, Fresnel propagation, objective lens) is a diagonal unitary conjugated by quantum Fourier transforms — validated against classical reference implementations to unit fidelity.

Version 0.4 adds electron spectroscopy to CTEM, STEM, diffraction
and frozen-phonon simulation. Browse the [notebooks by feature](notebooks/README.md).

**New in 0.4 · Quantum electron spectroscopy.** [EELS](docs/eels.md)
produces a single loss spectrum or a momentum-resolved map. Reuse one set of occupation
measurements to resolve spin contributions and check which spatial fluctuations a
state preparation misses. Try the [four-site notebook](notebooks/12_quantum_eels.ipynb)
from a checkout of this repository.

**Developed by** [Sean D. Lam](https://arxiv.org/search/quant-ph?searchtype=author&query=Lam,+S+D) and [Roberto dos Reis](https://arxiv.org/search/quant-ph?searchtype=author&query=Reis,+R+d) · Northwestern University

> **Papers**
> - S. D. Lam and R. dos Reis, [*QuScope: An Open-Source Python Framework for Quantum-Circuit Simulation of Transmission Electron Microscopy*](https://arxiv.org/abs/2608.02782), arXiv:2608.02782 [quant-ph], Aug 2026
> - S. D. Lam and R. dos Reis, [*Quantum Algorithm Framework for Phase-Contrast Transmission Electron Microscopy Image Simulation*](https://doi.org/10.1103/q66t-dmrf), APS Open Science (2026), doi:10.1103/q66t-dmrf ([arXiv:2602.13438](https://arxiv.org/abs/2602.13438))
>
> **Website**: https://quscope.github.io

---

## Quick Start

```bash
pip install quscope
```

```python
from quscope.quantum_ctem import (
    QuantumCTEMCircuit,
    QuantumCTEMParameters,
    QuantumClassicalValidator,
)
import numpy as np

# 8×8 grid (6 qubits), 200 kV, Scherzer condition
params = QuantumCTEMParameters(
    acceleration_voltage=200e3,
    grid_size=8,
    pixel_size=0.5,       # Å/pixel
    defocus=-659.7,       # Å  (Scherzer defocus)
    cs=1.3,               # mm
)
sim = QuantumCTEMCircuit(params)

# Simulate a random projected potential
V = np.random.rand(8, 8) * 100          # projected potential in V·Å

result = sim.simulate(V)
print("Image shape    :", result["intensity"].shape)   # (8, 8)
print("Intensity range:", result["intensity"].min(), "–", result["intensity"].max())

# Validate against classical implementation
validator = QuantumClassicalValidator(params)
comparison = validator.compare(V)
print(f"Quantum–classical fidelity: {comparison['fidelity']:.6f}")   # → 1.000000
```

---

## Available Modules

| Module | Technique | Quantum Engine |
|--------|-----------|----------------|
| `quantum_ctem_circuit` | CTEM bright-field imaging (WPOA + CTF) | Phase-grating DiagonalGate → QFT → CTF DiagonalGate → IQFT |
| `quantum_multislice_circuit` | CTEM multislice propagation | Alternating phase grating / Fresnel-propagator DiagonalGates + QFT |
| `quantum_stem` | STEM imaging (single-slice WPOA) | One quantum circuit per probe position |
| `quantum_stem_multislice` | STEM multislice propagation | Probe state through the multislice circuit per scan position |
| `quscope.diffraction` | SAED, CBED, 4D-STEM, precession, thermal diffuse scattering, Bloch waves | Incident wave → multislice → QFT to the detector; one shot is one electron |
| `quscope.eels` | Single spectra and momentum maps | Local density kicks, occupation measurements and classical controls |

Atomic potentials come from abTEM (`quscope.ctem.AtomicPotential`, "kirkland" or "lobato"); QuScope ships no scattering-factor tables.

Supporting infrastructure: `ctf_calculator` (aberration function), `hamiltonian` (TEM Hamiltonian), `momentum_space`, `quantum_encoding`, classical reference implementations (`classical_validation`, `ctem/`, `simulations/`), atomic potentials via abTEM (`ctem/atomic_potential`), materials workflows (MoS₂, MoSe₂, graphene), circuit optimization, and IBM Quantum backend wrappers.

### Quantum electron spectroscopy (development checkout)

Start with a single spectrum. The same measurements also give the momentum map.

```python
from quscope import get_backend
from quscope.eels import EELS, HubbardChain

model = HubbardChain(sites=4, hopping=1.0, inter_hopping=0.6, U=2.0)
spectrum = EELS(model, backend=get_backend("simulator", seed=17)).run()
spectrum.plot()

result = spectrum.response
print(result.resource_summary())
result.plot_dispersion()
result.plot_spin_contributions()
result.plot_spatial_response()
```

Use `MomentumEELS` for a custom momentum grid. Install with `pip install -e '.[viz]'` for plotting. The local-kick map is a signed,
energy-filtered response in model units. The [guide](docs/eels.md) covers the
positive-loss reference, finite momentum acceptance and experimental limits.

### STEM Detector Channels
| Channel | Inner (mrad) | Outer (mrad) | Contrast |
|---------|:---:|:---:|---------|
| HAADF | 60 | 200 | Z-contrast |
| ADF | 25 | 60 | Mixed |
| ABF | 10 | 25 | Light elements |
| BF | 0 | 10 | Phase |

### Roadmap

**Next.** Validate the correlated-electron EELS workflow across local simulation
and IBM Quantum execution. Finite-momentum molecular operators, the hBN
benchmark and spatially resolved loss projections remain experimental.

### Sister module: ptyqo
[**ptyqo**](https://github.com/QuScope/ptyqo) (QuScope project; in preparation, repository
currently private) builds quantum electron ptychography on QuScope's register, lens model, phase
grating and backends: STEM probe and multislice circuits validated against abTEM, electron
counting (one shot = one detected electron), quantum and classical Fisher information for dose
limits (including thermal vibrations as a configuration register). It targets beam-sensitive
specimens in general; gas and liquid cells are the demanding in-situ test cases. The v0.2.1 fixes above came
from that work.

---

## Installation

### From PyPI (recommended)
```bash
pip install quscope
```

### Development install
```bash
git clone https://github.com/QuScope/QuScope.git
cd QuScope
pip install -e ".[all]"
```

### IBM Quantum access (optional — for real hardware)
```bash
pip install -e '.[ibm]'
python examples/eels_ibm.py
```

The example defaults to local simulation. See the [execution guide](docs/eels.md)
for explicit submission and job retrieval with a saved Runtime account.

---

## Repository Structure

```
QuScope/
├── notebooks/                               # Feature-ordered gallery
├── src/quscope/
│   ├── diffraction/                        # Electron diffraction modes
│   ├── eels/                               # Electron energy-loss spectroscopy
│   ├── frozen_phonon/                      # Thermal averaging
│   ├── quantum_ctem/                        # Core quantum TEM modules
│   │   ├── quantum_ctem_circuit.py          # CTEM WPOA: QFT + CTF DiagonalGate
│   │   ├── quantum_multislice_circuit.py    # CTEM multislice: Fresnel + QFT
│   │   ├── quantum_stem.py                  # STEM WPOA (HAADF/ADF/ABF/BF/iDPC)
│   │   ├── quantum_stem_multislice.py       # STEM multislice
│   │   ├── quantum_encoding.py              # Amplitude encoding utilities
│   │   ├── quantum_simulation.py            # High-level simulation runner
│   │   ├── quantum_wave_function.py         # Wavefunction helper
│   │   ├── quantum_tomography.py            # Quantum state tomography
│   │   ├── ctf_calculator.py                # CTF + aberration function
│   │   ├── hamiltonian.py                   # Full TEM Hamiltonian
│   │   ├── momentum_space.py                # Reciprocal-space utilities
│   │   ├── classical_integration.py         # abTEM / Kirkland bridge
│   │   ├── classical_validation.py          # Classical reference implementations
│   │   ├── circuit_optimization.py          # Gate cancellation & transpilation
│   │   ├── performance_benchmarking.py      # Benchmark suite
│   │   ├── materials/                       # MoS₂, MoSe₂, Graphene structures
│   │   ├── mos2_workflow/                   # End-to-end MoS₂ orchestration
│   │   ├── workflows/                       # Reusable workflow base classes
│   │   └── backends/                        # IBM Quantum / Aer backend wrappers
│   ├── ctem/                                # Classical CTEM (reference)
│   ├── simulations/                         # Shared simulation utilities
│   ├── utils/                               # Physical constants
│   └── quantum_backend.py                   # IBM Quantum session manager
├── pyproject.toml
└── docs/                                    # Sphinx documentation source
    └── notebooks/                           # Link to the feature gallery
```

---

## Usage Examples

### 1. Quantum CTEM (bright-field imaging, WPOA)

```python
from quscope.quantum_ctem import QuantumCTEMCircuit, QuantumCTEMParameters
import numpy as np

params = QuantumCTEMParameters(
    acceleration_voltage=200e3,
    grid_size=16,
    pixel_size=0.25,
    defocus=-659.7,
    cs=1.3,
)
result = QuantumCTEMCircuit(params).simulate(np.random.rand(16, 16) * 50)
# result keys: circuit, psi_image, intensity, metrics, parameters
```

### 2. Quantum CTEM Multislice

```python
from quscope.quantum_ctem import (
    QuantumMultisliceCircuit,
    QuantumMultisliceParameters,
    QuantumClassicalMultisliceValidator,
)

params = QuantumMultisliceParameters(
    acceleration_voltage=200e3,
    grid_size=8,
    pixel_size=0.5,
    defocus=-500.0,
    cs=1.3,
    slice_thickness=2.0,   # Å per slice
)
potentials = [np.random.rand(8, 8) * 30 for _ in range(4)]   # 4-slice specimen
result = QuantumMultisliceCircuit(params).simulate(potentials)

# Validate against the classical multislice reference
cmp = QuantumClassicalMultisliceValidator(params).compare(potentials)
print(f"fidelity: {cmp['fidelity']:.6f}")   # → 1.000000
```

### 3. Quantum STEM (single-slice WPOA)

```python
from quscope.quantum_ctem import run_stem, STEMDetectors
import numpy as np

N, px = 16, 0.12                     # Nyquist must exceed detector angles:
V = np.random.rand(N, N) * 100       # k_max = 1/(2·px) vs θ/λ

result = run_stem(
    V, pixel_size=px, voltage=200e3,
    convergence_mrad=20.0,
    detectors=STEMDetectors(),       # default angular ranges
    scan_step_px=1,
)
# result["HAADF"], result["ADF"], result["ABF"], result["BF"]   (detector fractions of the incident beam)
# result["iDPC"]  integrated DPC phase image (rad); result["DPC_x"], result["DPC_y"]  centre-of-mass field (1/Å)
```

### 4. Quantum STEM Multislice

```python
from quscope.quantum_ctem import run_stem_multislice

result = run_stem_multislice(
    V, pixel_size=px, voltage=200e3,
    n_slices=4, slice_thickness=6.5,   # or pass a (n_slices, N, N) array
    convergence_mrad=20.0,
)
# Same detector channels as run_stem; per-position quantum multislice circuit
```

---

## Validated Results

Every quantum pipeline is validated against a classical twin implementation:

| Check | Result |
|-------|--------|
| Relativistic wavelength vs literature (100/200/300 kV) | exact (0.037014 / 0.025079 / 0.019687 Å) |
| Interaction constant σ vs literature | exact (e.g. 0.72884×10⁻³ rad V⁻¹Å⁻¹ at 200 kV) |
| CTF χ(k) and Fresnel propagator vs Kirkland closed forms | machine precision |
| Quantum vs classical multislice exit wave | fidelity 1.000000 |
| STEM multislice single-slice limit vs `run_stem` | correlation 1.0000 |

All simulations run on Qiskit `Statevector` (exact) and are ready for transpilation to IBM hardware.

---

## Examples

Start with the [feature gallery](notebooks/README.md). More applications are available in
[QuScope/examples-applications](https://github.com/QuScope/examples-applications).

---

## Circuit Architectures

### CTEM (WPOA)
```
|0⟩⊗n ─[H⊗n]─[DiagGate(exp(iσV))]─[QFT]─[DiagGate(exp(iχ))]─[QFT†]─ |ψ_image⟩
              phase grating           k-sp  lens CTF              image
```

### Multislice (Fresnel propagation)
```
|0⟩⊗n ─[H⊗n]─( [PhaseGrating(V_j)] ─ [QFT] ─ [FresnelProp(dz)] ─ [QFT†] )×N_slices─ |ψ⟩
```

### STEM (per probe position)
```
|probe(r_s)⟩ ─( [PhaseGrating(V_j)] ─ [QFT] ─ [FresnelProp(dz)] ─ [QFT†] )×N_slices─ → detector integrals
```

---

## API Reference

```python
from quscope.quantum_ctem import (
    # CTEM (WPOA)
    QuantumCTEMCircuit, QuantumCTEMParameters, QuantumClassicalValidator,
    # CTEM multislice
    QuantumMultisliceCircuit, QuantumMultisliceParameters,
    FresnelPropagatorCircuit, QuantumClassicalMultisliceValidator,
    # STEM
    STEMDetectors, run_stem,
    # STEM multislice
    run_stem_multislice, build_probe_circuit, fresnel_propagator_phase,
    # CTF
    CTFCalculator,
    # Hamiltonian
    TEMHamiltonian,
)
```

Full Sphinx documentation: [quscope.readthedocs.io](https://quscope.readthedocs.io)

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit with descriptive messages
4. Ensure `pytest` passes and coverage remains ≥ 80 %
5. Open a Pull Request to `main`

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Citation

If you use QuScope in your research, please cite:

```bibtex
@article{lam2026quscope,
  title     = {{QuScope: An Open-Source Python Framework for Quantum-Circuit Simulation
               of Transmission Electron Microscopy}},
  author    = {Lam, Sean D. and dos Reis, Roberto},
  journal   = {arXiv preprint},
  volume    = {arXiv:2608.02782},
  year      = {2026},
  url       = {https://arxiv.org/abs/2608.02782},
  doi       = {10.48550/arXiv.2608.02782}
}

@article{lam2026quantum,
  title     = {{Quantum Algorithm Framework for Phase-Contrast Transmission
               Electron Microscopy Image Simulation}},
  author    = {Lam, Sean D. and dos Reis, Roberto},
  journal   = {APS Open Science},
  year      = {2026},
  doi       = {10.1103/q66t-dmrf},
  url       = {https://doi.org/10.1103/q66t-dmrf},
  eprint    = {2602.13438},
  archivePrefix = {arXiv}
}
```
