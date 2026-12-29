quscope.diffraction
===================

Diffraction patterns from quantum circuits. Each circuit prepares the incident
wave, propagates it through the specimen by multislice and ends in the detector
plane, so one measured bit string is one electron on one detector pixel.

Phases follow abTEM and QuScope's STEM code: a lens applies ``exp(-i chi)``. The
CTEM circuits in ``quscope.quantum_ctem`` use the opposite sign for the lens, so
the same ``defocus`` and ``cs`` mean opposite aberrations there.

.. automodule:: quscope.diffraction.cbed
   :members:
   :show-inheritance:

.. automodule:: quscope.diffraction.circuits
   :members:
   :show-inheritance:

.. automodule:: quscope.diffraction.pattern
   :members:
   :show-inheritance:

.. automodule:: quscope.diffraction.saed
   :members:
   :show-inheritance:

.. automodule:: quscope.diffraction.scan4d
   :members:
   :show-inheritance:

.. automodule:: quscope.diffraction.precession
   :members:
   :show-inheritance:

.. automodule:: quscope.diffraction.thermal
   :members:
   :show-inheritance:

.. automodule:: quscope.diffraction.bloch
   :members:
   :show-inheritance:

.. automodule:: quscope.diffraction.validation
   :members:
   :show-inheritance:


