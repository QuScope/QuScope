"""Electron diffraction patterns from quantum circuits.

Every circuit prepares the incident wave, propagates it through the specimen and ends in the
detector plane. Each measured bit string is one electron on one detector pixel.

========================  ==========================================================
``simulate_saed``         parallel beam, optional tilt and area aperture
``simulate_cbed``         focused probe
``simulate_4dstem`` - in progress      focused probe at many positions
``simulate_precession`` - in progress   average over a cone of beam directions, in one circuit
``simulate_thermal``      elastic and thermal diffuse scattering, in one circuit
``simulate_beams``        Bloch waves: one basis state per diffracted beam
``bloch_spectrum``        Bloch wave eigenvalues by phase estimation
``abtem_pattern``         reference pattern from abTEM
========================  ==========================================================

"""
