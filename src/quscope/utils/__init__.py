"""
Utility module for TEM simulations

This module contains utility functions and constants for electron microscopy
simulations, including physical constants and common calculations. Atomic
potentials live in quscope.ctem.atomic_potential (abTEM parametrizations).

Modules:
- constants: Physical constants and common TEM calculations
"""

from quscope import __version__ as __version__

from quscope.utils.constants import PhysicalConstants

__all__ = ["PhysicalConstants"]
