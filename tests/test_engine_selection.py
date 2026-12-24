"""What goes on the wire under `engine=`. No Julia, no daemon, no bundle.

The bug this exists for: `_run` used to send `engines.DEFAULT.to_wire()` when
the caller named no engine, so every payload carried the literal name
"pt_emcee". Julia's `fit_*` picks the sampler BY SHAPE when `engine === nothing`
-- pt_emcee fixed-dim, transdim_pt_emcee when a `transdim` block is present
(Nereus.jl src/api.jl:697) -- and naming one defeats that. Worse, api.jl then
attaches `td` to the named sampler's options and `run_engine` rejects options
the sampler does not declare, so every `fit_*(..., transdim=...)` from Python
died with "engine pt_emcee does not accept td" before sampling started.
"""
from __future__ import annotations

import pytest

from astronereus import _fit, engines


@pytest.mark.parametrize("mode", ["cold", "all", "none"])
def test_transdim_move_log_is_reachable(mode):
    assert engines.TransdimPTEmcee(move_log=mode).options() == {"move_log": mode}


class _Channel:
    def to_wire(self):
        return {"kind": "RV", "data": {}}


class _Session:
    """Captures the payload instead of talking to a daemon."""

    def __init__(self):
        self.payload = None

    def raw(self, op, payload, **kw):
        self.payload = payload
        return {"status": "ok", "summary": {}}


def _payload(**kw):
    s = _Session()
    _fit._run(s, "fit_rv", [_Channel()], planets=1, engine=kw.pop("engine", None),
              stopping=None, output_dir=None, **kw)
    return s.payload


def test_no_engine_means_no_engine_on_the_wire():
    assert _payload()["engine"] is None


def test_transdim_still_sends_no_engine():
    """The regression that mattered: asking for trans-dim must be enough."""
    p = _payload(transdim=True)
    assert p["engine"] is None
    assert p["transdim"] is True


def test_an_explicit_engine_is_sent_verbatim():
    p = _payload(engine=engines.PT(n_rounds=4, n_chains=6))
    assert p["engine"] == {"engine": "pt",
                           "options": {"n_rounds": 4, "n_chains": 6}}


@pytest.mark.parametrize("cls", [engines.PTEmcee, engines.TransdimPTEmcee])
def test_prune_stranded_is_reachable(cls):
    """Nereus v0.6.0's burn-in pruning is on by default; `False` is the
    documented way back to the old behaviour, and a field the client does not
    declare cannot be passed at all."""
    assert cls(prune_stranded=False).options() == {"prune_stranded": False}


@pytest.mark.parametrize("cls", [engines.PTEmcee, engines.TransdimPTEmcee,
                                 engines.PTWhitening])
def test_node_flip_is_reachable(cls):
    """Nereus v0.6.1's astrometric (Ω, ω) -> (Ω+π, ω+π) move is on by default
    at 0.1; `0` is the way back, and it is reachable from here only because
    all three PT ensembles declare the field."""
    assert cls(node_flip=0).options() == {"node_flip": 0}


def test_lambda_slide_is_reachable_and_transdim_only():
    """Nereus v0.7.0's mean-longitude slide is OFF by default (0.0), so the only
    way anyone turns it on is by passing it -- and a field the client does not
    declare cannot be passed at all.

    It is deliberately NOT on PTEmcee or PTWhitening: only
    sample_transdim_pt_emcee takes it in Julia, and declaring it elsewhere would
    produce an ArgumentError from run_engine rather than a useful fit."""
    assert engines.TransdimPTEmcee(lambda_slide=0.05).options() == {"lambda_slide": 0.05}
    assert engines.TransdimPTEmcee(lambda_slide_sigma=0.6).options() == {"lambda_slide_sigma": 0.6}
    for cls in (engines.PTEmcee, engines.PTWhitening):
        assert not hasattr(cls(), "lambda_slide")


@pytest.mark.parametrize("cls", [engines.PTEmcee, engines.TransdimPTEmcee,
                                 engines.PTWhitening, engines.Ensemble, engines.PA])
def test_de_move_is_reachable(cls):
    """The differential-evolution share of the ensemble samplers' within-rung
    moves is on by default in Julia; `0` is the way back to the stretch-only
    kernel, and a field the client does not declare cannot be passed at all."""
    assert cls(de_move=0).options() == {"de_move": 0}
    assert cls(de_move=0.3).options() == {"de_move": 0.3}
    assert cls().options() == {}


@pytest.mark.parametrize("cls", [engines.PTEmcee, engines.TransdimPTEmcee, engines.Ensemble])
def test_extend_burnin_is_opt_in_and_reachable(cls):
    """Burn-in that runs on while the cold rung is split is off by default in
    Julia; the client sends nothing unless asked, and both knobs reach run_job."""
    assert cls().options() == {}
    assert cls(extend_burnin=True).options() == {"extend_burnin": True}
    assert cls(extend_burnin=True, max_burnin=8000).options() == {
        "extend_burnin": True, "max_burnin": 8000}


def test_extend_burnin_not_offered_where_julia_rejects_it():
    """pt_whitening has no stranded-walker pruning to test the split with, and
    run_job rejects the keyword there."""
    assert not hasattr(engines.PTWhitening(), "extend_burnin")


@pytest.mark.parametrize("cls", [engines.PTEmcee, engines.TransdimPTEmcee,
                                 engines.PTWhitening, engines.Ensemble])
def test_trim_burnin_is_opt_in_and_reachable(cls):
    """The post-hoc burn-in trim is off by default in Julia; the client sends
    nothing unless asked."""
    assert cls().options() == {}
    assert cls(trim_burnin=True).options() == {"trim_burnin": True}


@pytest.mark.parametrize("cls", [engines.PT, engines.PTEmcee, engines.PTWhitening])
def test_informed_init_and_period_jumps_are_reachable(cls):
    """Fixed-k informed starts and periodogram period jumps (Nereus 0.9.14) are
    opt-in in Julia; the client must declare both fields to pass them."""
    o = cls(informed_init=True, period_jump_prob=0.05).options()
    assert o == {"informed_init": True, "period_jump_prob": 0.05}
    assert cls().options() == {}


def test_transdim_ladder_method_and_likelihood_off_are_reachable():
    """Nereus 0.9.15 transdim_pt_emcee options; undeclared fields cannot be passed."""
    o = engines.TransdimPTEmcee(ladder_adapt_method="vousden", likelihood_off=True).options()
    assert o == {"ladder_adapt_method": "vousden", "likelihood_off": True}


def test_pt_emcee_ladder_method_is_reachable():
    """Nereus 0.9.21: pt_emcee adapts its ladder like transdim_pt_emcee."""
    o = engines.PTEmcee(adapt_ladder=True, ladder_adapt_method="vousden").options()
    assert o == {"adapt_ladder": True, "ladder_adapt_method": "vousden"}
