# QuScope notebooks

Follow the numbered tutorials in order or choose a feature. Lettered notebooks are optional examples. The executed companion to 04 includes stored outputs.

From the checkout root, install with `pip install -e ".[viz]"` and launch `jupyter lab notebooks`. Hardware cells require the IBM extra and explicit opt-in.

## Setup and materials

- [01 · Getting started](01_getting_started.ipynb): Choose a backend and encode a wavefunction.
- [01a · Pixel encoding with Qiskit](01a_pixel_encoding.ipynb): Explore a standalone pixel circuit in Aer.
- [02 · Material workflows](02_material_workflows.ipynb): Compare MoS₂ and graphene workflows.
- [03 · MoS₂ showcase](03_mos2_showcase.ipynb): Build a crystal, compare potentials and inspect a CTEM circuit.

## CTEM and electron optics

- [04 · CTEM encoding and propagation](04_quantum_ctem_encoding.ipynb): Explore QFT, wave functions and the weak phase object approximation.
- [04 · CTEM encoding with saved results](04_quantum_ctem_encoding.executed.ipynb): Inspect the executed companion to 04.
- [05 · Contrast transfer and coherence](05_quantum_ctf_envelope.ipynb): Investigate envelopes, apertures and resolution.
- [06 · Quantum CTEM](06_quantum_ctem.ipynb): Compare single-slice and multislice images.
- [06a · CTEM circuit figure](06a_ctem_circuit_figure.ipynb): Draw the imaging circuit and its stages.
- [07 · CTEM phase and resources](07_ctem_phase_and_resources.ipynb): Explore through-focus images, phase discrimination and resource estimates.

## Multislice and STEM

- [08 · Multislice circuit validation](08_multislice_circuit.ipynb): Check Fresnel propagation and convergence with slice count.
- [09 · Si₃N₄ multislice](09_si3n4_multislice.ipynb): Compare with a classical reference. Hardware submission is optional.
- [10 · Quantum STEM](10_quantum_stem.ipynb): Scan a focused probe and compare detector channels.

## Diffraction and thermal scattering

- [11 · Quantum diffraction](11_quantum_diffraction.ipynb): Compare selected-area, convergent-beam and nanobeam patterns.
- [12 · Bloch waves and frozen phonons](12_bloch_wave_and_frozen_phonon.ipynb): Explore dynamical diffraction and thermal diffuse scattering.
- [13 · Advanced quantum TEM](13_advanced_quantum_tem.ipynb): Combine thermal models, phase estimation, diffraction and STEM.
- [13a · Quantum TEM development](13a_quantum_tem_development.ipynb): Research scratchpad with experimental implementations and figure generation.

## Electron spectroscopy

- [14 · Quantum EELS](14_quantum_eels.ipynb): Collect a loss spectrum and resolve momentum, spin and spatial correlations.
