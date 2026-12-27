"""Quantum electron energy-loss spectroscopy for small correlated systems.

Exploratory tools live in quscope.eels.experimental.
"""

from .instrument import angle_to_qa, collection_average
from .models import HubbardChain
from .operators import mixed_response, parity_weights, project
from .response import CHANNELS, EELSResult, EELSSpectrum
from .spectroscopy import EELS, MomentumEELS
from .validation import lehmann
