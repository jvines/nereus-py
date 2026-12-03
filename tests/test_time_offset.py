"""Nereus takes full BJD_TDB: the client keeps times as read by default and
puts a declared reduced time on full BJD."""
import pytest

from astronereus import RV, Transit
from astronereus._ingest import resolve_time, time_offset_value


def test_auto_keeps_full_bjd():
    t = [2459000.25, 2459001.5]
    assert resolve_time(t) == t
    assert resolve_time(t, "auto") == t


def test_named_formats_reach_full_bjd():
    assert resolve_time([59000.0], "mjd") == [2459000.5]
    assert resolve_time([59000.0], "rjd") == [2459000.0]
    assert resolve_time([2000.0], "btjd") == [2459000.0]
    assert resolve_time([100.0], "BKJD") == [2454933.0]


def test_number_is_subtracted():
    assert resolve_time([2459000.5], 2400000.5) == [59000.0]
    assert time_offset_value(0) == 0.0


def test_unknown_format_refused():
    with pytest.raises(ValueError, match="time_offset"):
        time_offset_value("hjd")


def test_from_arrays_keeps_bjd_and_converts_mjd():
    r = RV.from_arrays([2459000.0, 2459001.0], [1.0, 2.0], [1.0, 1.0], instrument="H")
    assert r.data["H"]["t"] == [2459000.0, 2459001.0]
    r = RV.from_arrays([59000.0], [1.0], [1.0], instrument="H", time_offset="mjd")
    assert r.data["H"]["t"] == [2459000.5]
    tr = Transit.from_arrays([2000.0], [1.0], [0.001], instrument="TESS",
                             time_offset="btjd")
    assert tr.data["TESS"]["t"] == [2459000.0]
