"""priors= is checked client-side: a malformed prior raises here, not as a Julia MethodError."""
from __future__ import annotations

import math

import numpy as np
import pytest

from astronereus import _fit
from astronereus import priors as pr

from test_typed_api_gaps import _RV, _Session


def test_valid_shapes_pass_through():
    s = _Session()
    p = {"P_k1": pr.uniform(10, 15), "K_k1": 50.0, "e_k1": 0, "plx": None,
         "w_k1": np.float64(1.0), "cfg": {"type": "Uniform", "args": [0, 1]}}
    _fit.fit_rv(_RV, session=s, priors=p)
    assert s.payload["priors"] == p


def test_none_sends_empty():
    s = _Session()
    _fit.fit_rv(_RV, session=s)
    assert s.payload["priors"] == {}


@pytest.mark.parametrize("bad", [("uniform", 10, 15), [10, 15], "uniform", True])
def test_bad_value_raises_naming_the_key(bad):
    with pytest.raises(TypeError, match=r"priors\['P_k1'\]"):
        _fit.fit_rv(_RV, session=_Session(), priors={"P_k1": bad})


def test_dict_without_type_raises():
    with pytest.raises(TypeError, match="string \"type\""):
        _fit.fit_rv(_RV, session=_Session(), priors={"P_k1": {"lo": 10, "hi": 15}})


def test_nonfinite_fixed_raises():
    with pytest.raises(ValueError, match="finite"):
        _fit.fit_rv(_RV, session=_Session(), priors={"K_k1": math.nan})


def test_priors_not_a_mapping_raises():
    with pytest.raises(TypeError, match="dict of parameter name"):
        _fit.fit_rv(_RV, session=_Session(), priors=[("P_k1", pr.uniform(10, 15))])


def test_replot_checks_too():
    with pytest.raises(TypeError, match=r"priors\['P_k1'\]"):
        _fit.replot(session=_Session(), output_dir="out", plots=["corner"],
                    priors={"P_k1": ("uniform", 10, 15)})
