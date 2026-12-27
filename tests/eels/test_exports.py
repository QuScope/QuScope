"""The experimental namespace keeps same-named functions apart."""

from quscope.eels import experimental as exp
from quscope.eels.experimental import edge_interference, single_register


def test_interference_exports():
    assert exp.edge_interference_scan is edge_interference.interference_scan
    assert exp.register_interference_scan is single_register.interference_scan
    assert exp.interference_scan is exp.register_interference_scan
