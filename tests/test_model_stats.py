"""`JobResult.model_stats` reads the summary's model_stats block. No Julia."""
from __future__ import annotations

from astronereus._result import JobResult


def _block():
    return {"ln_L_max": -99.68, "k": 2, "n": 40, "BIC": 206.74, "AIC": 203.36,
            "chi2": 37.93, "dof": 38, "red_chi2": 0.998,
            "channels": {"rv/A": {"kind": "rv", "n": 40, "chi2": 37.93, "dof": 38,
                                  "red_chi2": 0.998, "n_marginalized": 0}},
            "ln_Z": None, "ln_Z_err": None, "evidence_reliable": None,
            "reasons": {"ln_Z": "the engine computes no evidence"}}


def test_model_stats_block():
    r = JobResult({"status": "ok", "model_stats": _block()})
    ms = r.model_stats
    assert ms["k"] == 2 and ms["n"] == 40
    assert ms["BIC"] == 206.74
    assert ms["channels"]["rv/A"]["n"] == 40
    assert ms["ln_Z"] is None and "ln_Z" in ms["reasons"]
    assert "BIC = 206.74" in r.summary_lines()


def test_model_stats_absent_in_old_summaries():
    r = JobResult({"status": "ok"})
    assert r.model_stats == {}
    assert "stats" not in r.summary_lines()
