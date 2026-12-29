==================
Repository Guide
==================

QuScope's work is split across a few branches and a companion repository.
This page explains what lives where, so you land in the right place the
first time.

Branches
========

.. list-table::
   :header-rows: 1
   :widths: 15 55 30

   * - Branch
     - What it has
     - Use it for
   * - ``main``
     - The 0.4 release: CTEM, STEM, diffraction and frozen-phonon simulation, plus
       single-spectrum and momentum-resolved :doc:`eels` and IBM Runtime execution.
     - Install and use the released pipelines and run the :doc:`notebooks`.
   * - ``dev``
     - Work for the next release, merged into ``main`` through pull requests.
     - Try changes before they are released.

The numbered notebooks live in ``notebooks/``. Sphinx reads the same files
through ``docs/notebooks``. Edit the source notebook once to update both views.

Related repositories
=====================

`QuScope/examples-applications <https://github.com/QuScope/examples-applications>`_
holds runnable example notebooks and end-to-end applications built on
QuScope. If you want to *run* something rather than read API docs, start
there.

Package layout
==============

The full directory tree is in the
`README <https://github.com/QuScope/QuScope#repository-structure>`_. At the
module level:

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Module
     - What it's for
     - API docs
   * - ``quscope.quantum_ctem``
     - The main module — quantum circuits for CTEM/STEM imaging, materials,
       workflows, backends.
     - :doc:`api/quscope.quantum_ctem`
   * - ``quscope.diffraction``
     - Diffraction patterns from circuits that end in the detector plane; CBED
       with multislice propagation.
     - :doc:`api/quscope.diffraction`
   * - ``quscope.eels``
     - Correlated models, energy spectra and spatial response.
     - :doc:`eels`
   * - ``quscope.ctem``
     - Classical reference implementations (abTEM atomic potentials, multislice,
       WPOA) used to validate the quantum circuits.
     - :doc:`api/quscope.ctem`
   * - ``quscope.simulations``
     - Lower-level classical simulation helpers shared by ``ctem`` and
       ``quantum_ctem``.
     - :doc:`api/quscope.simulations`
   * - ``quscope.utils``
     - Physical constants.
     - :doc:`api/quscope.utils`

I want to...
============

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Goal
     - Where to go
   * - Run a simulation for the first time
     - :doc:`quickstart`
   * - See a full worked example
     - `QuScope/examples-applications <https://github.com/QuScope/examples-applications>`_
   * - Understand a specific pipeline in depth
     - :doc:`tutorials/index`
   * - Look up a function or class
     - :doc:`api`
   * - Report a bug or contribute a fix
     - :doc:`contributing`
   * - Work on diffraction, Bloch-wave, or frozen-phonon features
     - The experimental ``quantum_diffraction``, ``quantum_frozen_phonon`` and
       ``quantum_bloch_wave`` modules, on a feature branch from ``main``
