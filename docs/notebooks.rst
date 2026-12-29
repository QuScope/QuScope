Notebook gallery
================

These pages render the notebooks from the checkout’s ``notebooks/`` directory.
The numbered tutorials follow the simulation workflow. Lettered entries are
optional examples.

Setup and materials
-------------------

:doc:`01 · Getting started <notebooks/01_getting_started>`
   Choose a backend and encode a wavefunction.

:doc:`01a · Pixel encoding with Qiskit <notebooks/01a_pixel_encoding>`
   Explore a standalone pixel circuit in Aer.

:doc:`02 · Material workflows <notebooks/02_material_workflows>`
   Compare MoS₂ and graphene workflows.

:doc:`03 · MoS₂ showcase <notebooks/03_mos2_showcase>`
   Build a crystal, compare potentials and inspect a CTEM circuit.


CTEM and electron optics
------------------------

:doc:`04 · CTEM encoding and propagation <notebooks/04_quantum_ctem_encoding>`
   Explore QFT, wave functions and the weak phase object approximation.

:doc:`04 · CTEM encoding with saved results <notebooks/04_quantum_ctem_encoding.executed>`
   Inspect the executed companion to 04.

:doc:`05 · Contrast transfer and coherence <notebooks/05_quantum_ctf_envelope>`
   Investigate envelopes, apertures and resolution.

:doc:`06 · Quantum CTEM <notebooks/06_quantum_ctem>`
   Compare single-slice and multislice images.

:doc:`06a · CTEM circuit figure <notebooks/06a_ctem_circuit_figure>`
   Draw the imaging circuit and its stages.

:doc:`07 · CTEM phase and resources <notebooks/07_ctem_phase_and_resources>`
   Explore through-focus images, phase discrimination and resource estimates.


Multislice and STEM
-------------------

:doc:`08 · Multislice circuit validation <notebooks/08_multislice_circuit>`
   Check Fresnel propagation and convergence with slice count.

:doc:`09 · Si₃N₄ multislice <notebooks/09_si3n4_multislice>`
   Compare with a classical reference. Hardware submission is optional.

:doc:`10 · Quantum STEM <notebooks/10_quantum_stem>`
   Scan a focused probe and compare detector channels.


Dynamical diffraction
---------------------

:doc:`11 · Bloch waves <notebooks/11_bloch_wave>`
   Evolve the diffracted beams of MoS₂ on a quantum register, read the Bloch-wave spectrum, and compare CTEM, SAED and CBED with multislice and abTEM.


Electron spectroscopy
---------------------

:doc:`12 · Quantum EELS <notebooks/12_quantum_eels>`
   Collect a loss spectrum and resolve momentum, spin and spatial correlations.

.. toctree::
   :hidden:
   :maxdepth: 1

   notebooks/README
   notebooks/01_getting_started
   notebooks/01a_pixel_encoding
   notebooks/02_material_workflows
   notebooks/03_mos2_showcase
   notebooks/04_quantum_ctem_encoding
   notebooks/04_quantum_ctem_encoding.executed
   notebooks/05_quantum_ctf_envelope
   notebooks/06_quantum_ctem
   notebooks/06a_ctem_circuit_figure
   notebooks/07_ctem_phase_and_resources
   notebooks/08_multislice_circuit
   notebooks/09_si3n4_multislice
   notebooks/10_quantum_stem
   notebooks/11_bloch_wave
   notebooks/12_quantum_eels
