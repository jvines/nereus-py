from astronereus import engines, RV
from astronereus import _fit
from test_typed_api_gaps import _Session, _RV


def test_posterior_switch_engine_fields_and_default_wire():
    assert engines.TransdimPTEmcee().options() == {}
    posterior = {"AD": "ad/chains.nc", "GP-Rot": "gp/chains.nc"}
    assert engines.TransdimPTEmcee(
        noise_state_posterior=posterior, noise_state_posterior_weight=0.7
    ).options() == {"noise_state_posterior": posterior,
                    "noise_state_posterior_weight": 0.7}


def test_menu_and_explicit_initial_state_pass_through():
    session = _Session()
    menu = {"indicators": ["bis"], "init_state": "GP-Rot",
            "state_posterior": {"AD": "ad/chains.nc"},
            "state_posterior_weight": 0.5}
    _fit.fit_rv(RV(data=_RV), planets=1, session=session,
                transdim={"max_kplanet": 1}, noise_menu=menu)
    assert session.payload["noise_menu"] == menu
    initial = {"max_kplanet": 1, "noise_init_state": {"1": "AD", "2": "none"}}
    _fit.fit_rv(RV(data=_RV), planets=1, session=session, transdim=initial)
    assert session.payload["transdim"] == initial
