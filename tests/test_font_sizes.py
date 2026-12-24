"""Per-part font sizes: keywords of every fit_* and replot, sent as plot_kwargs."""
from __future__ import annotations

import pytest

from astronereus import _fit

from test_typed_api_gaps import _PH, _RV, _Session

_PARTS = ("labelsize", "ticklabelsize", "legendsize", "titlesize", "annotationsize")


def test_every_part_is_a_known_keyword():
    assert _fit._FONT_KW == _PARTS
    for k in _PARTS:
        assert k in _fit._MODEL_KW


def test_fit_sends_sizes_in_plot_kwargs_and_not_top_level():
    s = _Session()
    _fit.fit_rv(_RV, session=s, plots=["rv_phasefold"], labelsize=28,
                ticklabelsize=24, legendsize=20, titlesize=26, annotationsize=18)
    p = s.payload
    assert p["plot_kwargs"] == {"labelsize": 28.0, "ticklabelsize": 24.0,
                                "legendsize": 20.0, "titlesize": 26.0,
                                "annotationsize": 18.0}
    for k in _PARTS:
        assert k not in p


def test_sizes_merge_with_other_plot_kwargs():
    s = _Session()
    _fit.fit_transit(_PH, session=s, plot_kwargs={"subtract_gp": False},
                     annotationsize=15)
    assert s.payload["plot_kwargs"] == {"subtract_gp": False, "annotationsize": 15.0}


def test_no_sizes_sends_nothing():
    s = _Session()
    _fit.fit_rv(_RV, session=s)
    assert "plot_kwargs" not in s.payload


def test_unset_part_is_not_sent():
    s = _Session()
    _fit.fit_rv(_RV, session=s, labelsize=30, legendsize=None)
    assert s.payload["plot_kwargs"] == {"labelsize": 30.0}


@pytest.mark.parametrize("bad", [0, -3, float("nan"), float("inf"), True, "big"])
def test_bad_size_is_refused_before_sending(bad):
    s = _Session()
    with pytest.raises(ValueError, match="labelsize must be a positive number"):
        _fit.fit_rv(_RV, session=s, labelsize=bad)
    assert s.calls == []


def test_bad_size_in_plot_kwargs_is_refused():
    s = _Session()
    with pytest.raises(ValueError, match="legendsize"):
        _fit.fit_rv(_RV, session=s, plot_kwargs={"legendsize": -1})


def test_keyword_and_plot_kwargs_must_agree():
    s = _Session()
    with pytest.raises(ValueError, match="both as a keyword and in plot_kwargs"):
        _fit.fit_rv(_RV, session=s, labelsize=20, plot_kwargs={"labelsize": 30})
    _fit.fit_rv(_RV, session=s, labelsize=20, plot_kwargs={"labelsize": 20})
    assert s.payload["plot_kwargs"] == {"labelsize": 20.0}


def test_replot_sends_sizes_in_plot_kwargs():
    s = _Session()
    _fit.replot(output_dir="o", plots=["corner"], session=s,
                plot_kwargs={"bf_cutoff": 5.0}, ticklabelsize=22)
    assert s.payload["plot_kwargs"] == {"bf_cutoff": 5.0, "ticklabelsize": 22.0}
    for k in _PARTS:
        assert k not in s.payload


@pytest.mark.parametrize("call", [
    lambda s: _fit.fit_rm(_RV, phot=_PH, session=s, labelsize=25),
    lambda s: _fit.fit_binary(_RV, session=s, labelsize=25),
])
def test_config_route_fits_take_sizes(call):
    # fit_rm and fit_binary build a job config on the Julia side; the sizes
    # travel in plot_kwargs the same way.
    s = _Session()
    call(s)
    assert s.payload["plot_kwargs"] == {"labelsize": 25.0}
