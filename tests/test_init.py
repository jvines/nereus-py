"""Init stays intact on the wire; the loaded Julia model validates its names/dimensions."""
import json
import pytest
from astronereus import engines

INIT_ENGINES = (engines.PT, engines.PTEmcee, engines.Ensemble,
                engines.ESS, engines.NUTS, engines.MAP)

@pytest.mark.parametrize("cls", INIT_ENGINES)
@pytest.mark.parametrize("init", ([0.0, 1.0], {"gamma_X": 0.0, "sigma_X": 1.0},
                                 {"gamma_X": 0.0}))
def test_init_preserved_on_wire(cls, init):
    wire = cls(init=init).to_wire()
    assert wire["options"]["init"] == init
    assert json.loads(json.dumps(wire))["options"]["init"] == init
    assert "init" not in cls().options()

@pytest.mark.parametrize("cls", (engines.PT, engines.PTEmcee, engines.Ensemble))
def test_init_matrix_preserved_on_wire(cls):
    init = [[0.0, 1.0], [0.1, 1.1]]
    assert cls(init=init).to_wire()["options"]["init"] == init
