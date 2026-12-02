"""Data channels — one class per observable, each carrying its own settings.

These exist so `fit_joint` can compose techniques without turning into a
function with ten optional keyword arguments. Each channel holds the data AND
the options that only make sense for that observable: limb darkening belongs to
Transit, jitter and systemic offsets to RV. Priors (plx, M_pri, per-planet)
are NOT channel fields -- they go in the fit's `priors` dict.

They mirror the Julia source flags in `src/model.jl` — RV_SOURCE, PM_SOURCE,
AS_SOURCE, RM_SOURCE, RM_R_SOURCE, RM_A_SOURCE, GD_SOURCE, TTV_SOURCE,
TTV_NB_SOURCE, SB_SOURCE — which compose into a `PlanetDataSources` set rather
than an enum of named combinations.
"""

from __future__ import annotations

import os
from dataclasses import InitVar, dataclass, field
from typing import Any, Literal, Mapping, Sequence


class Channel:
    source: str = ""

    def to_wire(self) -> dict[str, Any]:
        from dataclasses import asdict
        d = {k: v for k, v in asdict(self).items() if v is not None}
        d["source"] = self.source
        return d


def _load(action, payload, session=None):
    """Call a daemon loader op, on `session` or the process-wide one."""
    if session is None:
        from ._api import _shared_session
        session = _shared_session()
    return session.raw(action, payload)


def read_rv(path, *, session=None, format="auto", time_offset=2_400_000.5,
            rename=None, instrument_names=None,
            t_col="bjd", rv_col="rv", err_col="rv_err", inst_col="inst"):
    """Read an RV table into `{instrument: {t, rv, rv_err}}` -- the shape
    `RV(data=...)` wants -- using NEREUS'S OWN READER.

        rv = read_rv(".../gaia4_rv.dat")
        fit_joint(RV(data=rv), Astrometry(...), ...)

    This delegates to the exported Julia loaders (`load_vizier_rv`,
    `load_orvara_rv`); it does not parse anything in Python. That matters
    because Nereus already had these readers and no way to reach them, so every
    notebook grew its own parse loop.

    `format`:
      - `"auto"`    -- `.csv` -> vizier, anything else -> labeled
      - `"vizier"`  -- comma-delimited with a header; `t_col`/`rv_col`/
                       `err_col`/`inst_col` name the columns. Pass
                       `inst_col=None` for a single-instrument file.
      - `"orvara"`  -- whitespace, INTEGER instrument ids in column 4
      - `"labeled"` -- whitespace, STRING instrument labels in column 4

    `time_offset` is SUBTRACTED from the time column and applied identically
    for every format, so the readers cannot disagree about the time scale. The
    default converts BJD to MJD, which is what Nereus models in; pass 0 for
    times already in MJD.

    `rename` maps raw instrument labels to the names your priors use, e.g.
    `{"j": "HIRES", "lick": "Lick"}`. `instrument_names` replaces them
    positionally, which is how an orvara file's integer ids get real names.

    Needs a running session (it is the Julia reader doing the work); one is
    started lazily if you do not pass `session=`.
    """
    payload = {"path": str(path), "format": format, "time_offset": time_offset,
               "t_col": t_col, "rv_col": rv_col, "err_col": err_col,
               "inst_col": inst_col}
    if rename:
        payload["rename"] = dict(rename)
    if instrument_names:
        payload["instrument_names"] = list(instrument_names)
    return _load("load_rv", payload, session)["data"]


def read_photometry(path, *, session=None, instrument="TESS",
                    trim_window=None, time_offset=0.0):
    """Read a light curve into `{instrument: {t, flux, flux_err}}` for
    `Transit(data=...)`, via Nereus's exported `load_tess_lc`.

    `trim_window=(t_lo, t_hi)` keeps only points inside that window -- use it
    to pick a contiguous slab when a sector spans a downlink gap.
    """
    payload = {"path": str(path), "instrument": instrument,
               "time_offset": time_offset}
    if trim_window is not None:
        payload["trim_window"] = [float(trim_window[0]), float(trim_window[1])]
    return _load("load_photometry", payload, session)["data"]


def read_relastrom(path, *, session=None):
    """Read an orvara-format relative-astrometry file via Nereus's exported
    `load_orvara_relast`, returning the `values` block `Astrometry(relast=...)`
    takes: t (MJD), ra_off/dec_off (mas), ra_err/dec_err, corr, planet_idx.

    The (sep, PA) -> (dRA, ddec) transform and its full error propagation
    happen in Julia; nothing is recomputed here.
    """
    d = _load("load_relastrom", {"path": str(path)}, session)
    return {k: v for k, v in d.items() if k not in ("path", "n")}


@dataclass
class RV(Channel):
    """Radial velocities, per instrument.

    `data` maps instrument name -> {t, rv, rv_err}. Each instrument gets its own
    systemic offset and jitter unless shared via `share`.

    Every option below reaches the model (`fit_rv`, `fit_joint`, `replot`), or
    raises: nothing is accepted and ignored.

    - `jitter`: "default" (the default prior on `sigma_<instrument>`), a number
      (fixed, m/s), a prior dict, or `{instrument: ...}`. Giving the same
      `sigma_<instrument>` in the fit's `priors` as well is an error.
    - `trend_order`: polynomial RV trend (1 = `dvdt`, 2 adds `d2vdt2`).
    - `gamma_per_instrument=False`: one offset shared by every instrument.
    - `share`: sharing groups, `{"gamma": [["HARPS", "HARPS-N"]], "sigma":
      [...]}`; merged with the fit's `sharing=`, the same category in both is
      an error.
    - `marginalize_gamma=True`: integrate the offsets out analytically instead
      of sampling them.
    - `indicators` and `indicator_cols`: activity indicators, which the noise
      models (`noise_models=`, `noise_menu=` on the fit) read.
      `indicators={instrument: {name: values, name_err: values}}` supplies them
      per instrument, each as long as that instrument's data; `name_err` is that
      indicator's 1-sigma. `indicator_cols=[name, ...]` names the columns to use
      (default: every name in `indicators`); with it alone they are read from
      extra columns of `data[instrument]`, the way a job config's RV block
      carries them. Every instrument needs every named column.

    `RV.from_file(path, **kw)` builds that mapping from a table; see `read_rv`.
    """
    source = "RV"
    data: Mapping[str, Mapping[str, Sequence[float]]] = field(default_factory=dict)
    jitter: Any = "default"
    trend_order: int = 0
    gamma_per_instrument: bool = True
    share: Mapping[str, Sequence[Sequence[str]]] | None = None
    marginalize_gamma: bool = False
    indicators: Mapping[str, Mapping[str, Sequence[float]]] | None = None
    indicator_cols: Sequence[str] | None = None

    def __post_init__(self):
        if self.indicators is not None:
            if not isinstance(self.indicators, Mapping) or not all(
                    isinstance(v, Mapping) for v in self.indicators.values()):
                raise ValueError(
                    "RV(indicators=...) maps an instrument to its columns: "
                    "{instrument: {name: values, name_err: values}}")
            bad = sorted(set(self.indicators) - set(self.data))
            if bad:
                raise ValueError(f"RV(indicators=...) names {bad}, not among "
                                 f"the instruments in its data {sorted(self.data)}")
        if self.indicator_cols is not None:
            if isinstance(self.indicator_cols, str):
                self.indicator_cols = [self.indicator_cols]
            self.indicator_cols = [str(c) for c in self.indicator_cols]
        if (isinstance(self.trend_order, bool)
                or not isinstance(self.trend_order, int) or self.trend_order < 0):
            raise ValueError("RV(trend_order=...) must be a non-negative integer; "
                             f"got {self.trend_order!r}")

    @classmethod
    def from_file(cls, path, *, jitter="default", trend_order=0,
                  gamma_per_instrument=True, share=None,
                  marginalize_gamma=False, indicators=None, indicator_cols=None,
                  **read_kw):
        """`RV` straight from a table. Channel options pass through; the rest
        goes to `read_rv` (`format=`, `rename=`, `time_offset=`, `session=`)."""
        return cls(data=read_rv(path, **read_kw), jitter=jitter,
                   trend_order=trend_order,
                   gamma_per_instrument=gamma_per_instrument, share=share,
                   marginalize_gamma=marginalize_gamma, indicators=indicators,
                   indicator_cols=indicator_cols)

    @classmethod
    def from_table(cls, table, *, jitter="default", trend_order=0,
                   gamma_per_instrument=True, share=None,
                   marginalize_gamma=False, indicators=None,
                   indicator_cols=None, **kw):
        """`RV` from a table you already have in Python -- a pandas
        DataFrame, an astropy Table, a numpy structured array, or a dict of
        columns.

            RV.from_table(df, time="bjd", rv="rv", rv_err="rv_error",
                          instrument="inst")

        Column names are guessed from the usual spellings when not given.
        `time_offset="auto"` (the default) converts full Julian Dates to MJD
        and leaves MJD alone; BTJD/BKJD need an explicit offset.
        """
        from ._ingest import rv_from_table
        return cls(data=rv_from_table(table, **kw), jitter=jitter,
                   trend_order=trend_order,
                   gamma_per_instrument=gamma_per_instrument, share=share,
                   marginalize_gamma=marginalize_gamma, indicators=indicators,
                   indicator_cols=indicator_cols)

    @classmethod
    def from_arrays(cls, t, rv, rv_err, *, instrument="INST",
                    time_offset="auto", rename=None, jitter="default",
                    trend_order=0, gamma_per_instrument=True, share=None,
                    marginalize_gamma=False, indicators=None,
                    indicator_cols=None):
        """`RV` from three bare arrays. `instrument` is one label for every
        row, or a per-row sequence of labels."""
        from ._ingest import group_by_instrument, resolve_time
        data = group_by_instrument(resolve_time(t, time_offset), rv, rv_err,
                                   instrument, "rv", "rv_err", rename=rename)
        return cls(data=data, jitter=jitter, trend_order=trend_order,
                   gamma_per_instrument=gamma_per_instrument, share=share,
                   marginalize_gamma=marginalize_gamma, indicators=indicators,
                   indicator_cols=indicator_cols)

    @classmethod
    def from_vizier(cls, catalogue, *, jitter="default", trend_order=0,
                    gamma_per_instrument=True, share=None,
                    marginalize_gamma=False, indicators=None,
                    row_limit=-1, columns=None, constraints=None, **kw):
        """`RV` straight from a VizieR catalogue (needs `astroquery`).

            RV.from_vizier("J/AJ/169/107/table5",
                           time="BJD", rv="RV", rv_err="e_RV",
                           instrument="Inst")

        All rows and all columns are fetched -- VizieR's own defaults truncate
        both. `constraints` is a dict of column filters.
        """
        from ._ingest import vizier_table, rv_from_table
        tab = vizier_table(catalogue, row_limit=row_limit, columns=columns,
                           **(constraints or {}))
        return cls(data=rv_from_table(tab, **kw), jitter=jitter,
                   trend_order=trend_order,
                   gamma_per_instrument=gamma_per_instrument, share=share,
                   marginalize_gamma=marginalize_gamma, indicators=indicators,
                   indicator_cols=indicator_cols)


@dataclass
class Transit(Channel):
    """Transit photometry.

    Every option below reaches the model (`fit_transit`, `fit_joint`, and
    `fit_rm` for `exposure_time`), or raises: nothing is accepted and ignored.

    - `exposure_time` (seconds; one value, or `{instrument: seconds}`) turns on
      finite-exposure supersampling, for cadences longer than 3 minutes (the
      sub-sample count follows from it, one per minute up to 30). Left unset the
      model is instantaneous, which is right for 2-minute data and wrong for
      30-minute data.
    - `dilution` (`{instrument: D}`, D the third-light fraction; a number is a
      fixed value, a prior dict a sampled one) and `jitter` (a number or prior
      dict for every instrument, or `{instrument: ...}`) set the priors on
      `dilution_<instrument>` and `jitter_<instrument>`. Left at the defaults
      (no third light, a modified-Jeffreys jitter) they change nothing; giving
      the same parameter in the fit's `priors` as well is an error.
    - `limb_darkening` is "quadratic" or "kipping": one model, sampled in
      Kipping's (q1, q2). The other laws do not exist in Nereus and raise.
    - `gravity_darkening=True` fits the gravity-darkened transit (planet mode
      `PM_GD`, or `RVPM_GD` with an RV channel in `fit_joint`), which constrains
      i-star separately from lambda; other modes are the fit's `planet_modes=`.
      `supersample` (an explicit sub-sample count) is not implemented and
      raises; `exposure_time` sets the supersampling.
    """
    source = "PM"
    data: Mapping[str, Mapping[str, Sequence[float]]] = field(default_factory=dict)
    limb_darkening: Literal["quadratic", "kipping"] = "quadratic"
    gravity_darkening: bool = False
    supersample: int | None = None
    exposure_time: float | Mapping[str, float] | None = None
    jitter: Any = "default"
    dilution: Mapping[str, Any] | None = None
    # REMOVED, kept only so passing them is an error rather than a silent no-op.
    # `use_rho_s` (default True here) and `rho_star` were carried to the daemon
    # and never read by Nereus, so they changed nothing. The stellar density is a
    # property of the fit, not of one light curve: `fit_joint(..., use_rho_s=True,
    # priors={"rho_s": ...})` or `fit_transit(...)` with the same keywords. An
    # InitVar is not a field, so it never reaches `to_wire`.
    rho_star: InitVar[Any] = None
    use_rho_s: InitVar[Any] = None

    def __post_init__(self, rho_star, use_rho_s):
        if rho_star is not None or use_rho_s is not None:
            raise TypeError(
                "Transit no longer takes `use_rho_s` or `rho_star`: they were "
                "accepted and never read. Sample the stellar density with "
                "`fit_joint(..., use_rho_s=True)` or `fit_transit(..., "
                "use_rho_s=True)` and put its prior (solar units) in "
                "`priors={\"rho_s\": {\"type\": \"normal\", \"mu\": ..., "
                "\"sigma\": ..., \"lo\": ..., \"hi\": ...}}`.")
        if self.limb_darkening not in ("quadratic", "kipping"):
            raise ValueError(
                f"Transit(limb_darkening={self.limb_darkening!r}): the transit "
                "model is quadratic, sampled in Kipping's (q1, q2); \"quadratic\" "
                "and \"kipping\" are the same model. Other laws are not "
                "implemented.")
        if not isinstance(self.gravity_darkening, bool):
            raise ValueError("Transit(gravity_darkening=...) must be True or False")
        if self.supersample is not None:
            raise ValueError(
                "Transit(supersample=...): there is no explicit sub-sample "
                "count. Set exposure_time (seconds) and the count follows from "
                "it.")
        ex = self.exposure_time
        if ex is not None:
            vals = ex.values() if isinstance(ex, Mapping) else [ex]
            if not all(isinstance(v, (int, float)) and v > 0 for v in vals):
                raise ValueError("Transit(exposure_time=...) must be positive "
                                 "seconds, one number or {instrument: seconds}")

    @classmethod
    def from_file(cls, path, *, limb_darkening="quadratic", rho_star=None,
                  use_rho_s=None, gravity_darkening=False, supersample=None,
                  exposure_time=None, jitter="default", dilution=None,
                  **read_kw):
        """`Transit` straight from a light curve; see `read_photometry`."""
        return cls(data=read_photometry(path, **read_kw),
                   limb_darkening=limb_darkening, rho_star=rho_star,
                   use_rho_s=use_rho_s, gravity_darkening=gravity_darkening,
                   supersample=supersample, exposure_time=exposure_time,
                   jitter=jitter, dilution=dilution)

    _CH = ("limb_darkening", "rho_star", "use_rho_s", "gravity_darkening",
           "supersample", "exposure_time", "jitter", "dilution")

    @classmethod
    def _with(cls, data, ch):
        return cls(data=data, **{k: ch[k] for k in cls._CH if k in ch})

    @classmethod
    def from_table(cls, table, *, limb_darkening="quadratic", rho_star=None,
                   use_rho_s=None, gravity_darkening=False, supersample=None,
                   exposure_time=None, jitter="default", dilution=None, **kw):
        """`Transit` from an in-memory table; see `RV.from_table`. Pass
        `normalize=True` for a light curve still in electrons per second."""
        from ._ingest import phot_from_table
        return cls._with(phot_from_table(table, **kw), locals())

    @classmethod
    def from_arrays(cls, t, flux, flux_err, *, instrument="TESS",
                    time_offset="auto", rename=None, limb_darkening="quadratic",
                    rho_star=None, use_rho_s=None, gravity_darkening=False,
                    supersample=None, exposure_time=None, jitter="default",
                    dilution=None):
        """`Transit` from three bare arrays."""
        from ._ingest import group_by_instrument, resolve_time
        data = group_by_instrument(resolve_time(t, time_offset), flux, flux_err,
                                   instrument, "flux", "flux_err", rename=rename)
        return cls._with(data, locals())

    @classmethod
    def from_lightkurve(cls, lc, *, normalize=True, per_sector=True,
                        instrument=None, limb_darkening="quadratic",
                        rho_star=None, use_rho_s=None, gravity_darkening=False,
                        supersample=None, exposure_time=None, jitter="default",
                        dilution=None):
        """`Transit` from a lightkurve `LightCurve` or `LightCurveCollection`.

            lc = lk.search_lightcurve("TOI-700", mission="TESS").download_all()
            Transit.from_lightkurve(lc)

        Times come off `lc.time.jd`, so TESS's BTJD and Kepler's BKJD epoch
        offsets are resolved by astropy instead of guessed. NaN cadences are
        dropped. `per_sector=True` gives each sector its own instrument name,
        hence its own jitter and dilution -- sectors differ in crowding, and
        pooling them under one label hides that.
        """
        from ._ingest import phot_from_lightkurve
        data = phot_from_lightkurve(lc, normalize=normalize,
                                    per_sector=per_sector, instrument=instrument)
        return cls._with(data, locals())


@dataclass
class Astrometry(Channel):
    """Absolute astrometry: Hipparcos IAD, Gaia epoch abscissae, HGCA, GOST.

    `plx` and `M_pri` are PRIORS and go in the fit's `priors` dict, not here.
    `priors["plx"]` must be informative: the abscissae constrain a0 ∝ M_sec·ϖ,
    so mass and parallax are degenerate without it.

    `hgca` and `gost` take the same blocks as a run_job config, or what the
    session's loaders return (Nereus >= 0.8.8):

        hgca={"hip_id": 85653}                          # fetch the Brandt eDR3 row
        hgca={"fits": "HGCA_vEDR3.fits", "hip_id": 85653}
        hgca=s.load_hgca(path="HGCA_vEDR3.fits", hip=85653)
        hgca={"values": {"t": ..., "pmra": ..., "pmdec": ..., "cov_ep": ...,
                         "plx": ..., "plx_err": ..., "hip_id": ...}}

        gost={"ra_deg": 263.09, "dec_deg": 8.91}        # fetch the scan plan
        gost=s.load_gost(path="gost.csv")
        gost={"values": {"t": ..., "psi": ..., "parallax_factor": ...}}

    RV + HGCA is `fit_joint(RV(...), Astrometry(hgca=..., gost=...), ...)`.

    `hip_scans` is the Hipparcos scan geometry the HGCA Hipparcos proper
    motion, and the Hipparcos position in its Hipparcos-Gaia difference, are
    fitted through, as the catalogue measured them. Left as None, Nereus uses
    the IAD's own scans when `iad` holds Hipparcos data, and otherwise fetches
    them by the HGCA row's `hip_id` (cached; a ~350 MB bundle on first use):

        hip_scans=False                  # none: instantaneous reflex, warned
        hip_scans={"hip_id": 85653}
        hip_scans={"values": {"t": ..., "psi": ..., "parallax_factor": ...,
                              "abscissa_err": ...}}
    """
    source = "AS"
    iad: Any = None
    hgca: Any = None
    gost: Any = None
    relast: Any = None
    hip_scans: Any = None

    @classmethod
    def from_relast_file(cls, path, *, iad=None, hgca=None, gost=None,
                         **read_kw):
        """`Astrometry` carrying relative astrometry read from an
        orvara-format file; see `read_relastrom`."""
        return cls(iad=iad, hgca=hgca, gost=gost,
                   relast={"values": read_relastrom(path, **read_kw)})


class GaiaDR4(Channel):
    """Gaia DR4 epoch data of one source: epoch RVs and/or epoch astrometry,
    fetched at run time (archive, cache or local files).

        GaiaDR4(4912062772547406976)                       # both products
        GaiaDR4(4912062772547406976, epoch_astrometry=False)   # RVs only
        GaiaDR4(dr3_source_id=4912062772547406976, offline=True,
                local_dir="~/dr4")

    It is the `data.gaia_dr4` block of a `run_job` config, read by the same code:
    the epoch RVs join the fit as the RV instrument `GAIA_RVS` (own
    `gamma_GAIA_RVS`, `sigma_GAIA_RVS`), the astrometry as the intermediate-
    astrometry instrument `GaiaDR4_<id>`, and the fetch provenance is in the
    result summary under `gaia_dr4`. Give it to `fit_joint`, alone or with other
    channels. Exactly one of `source_id` (DR4) and `dr3_source_id`.

    Options: `instrument`, `rv_instrument`, `jitter`, `clip_outliers`,
    `drop_rv_outliers`, `offline`, `refresh`, `cache_dir`, `data_structure`,
    `local_dir`, `epoch_astrometry_path`, `epoch_rv_path`, `manifest`.

    With an `Astrometry(iad=[{"catalogue": "gaia_dr4", ...}])` entry for the same
    star, pass `epoch_astrometry=False`: the same transits would be counted twice.
    """
    source = "GAIA_DR4"
    OPTIONS = ("instrument", "rv_instrument", "jitter", "clip_outliers",
               "drop_rv_outliers", "offline", "refresh", "cache_dir",
               "data_structure", "local_dir", "epoch_astrometry_path",
               "epoch_rv_path", "manifest")

    def __init__(self, source_id=None, *, dr3_source_id=None, epoch_rv=True,
                 epoch_astrometry=True, **options):
        if (source_id is None) == (dr3_source_id is None):
            raise ValueError("GaiaDR4 needs exactly one of source_id (the Gaia "
                             "DR4 id) and dr3_source_id")
        bad = sorted(set(options) - set(self.OPTIONS))
        if bad:
            raise TypeError(f"GaiaDR4: unknown option(s) {bad}. Known: "
                            f"source_id, dr3_source_id, epoch_rv, epoch_astrometry, "
                            f"{', '.join(self.OPTIONS)}")
        if not (epoch_rv or epoch_astrometry):
            raise ValueError("GaiaDR4 asks for neither epoch_rv nor epoch_astrometry")
        self.source_id = None if source_id is None else int(source_id)
        self.dr3_source_id = None if dr3_source_id is None else int(dr3_source_id)
        self.epoch_rv = bool(epoch_rv)
        self.epoch_astrometry = bool(epoch_astrometry)
        self.options = dict(options)

    def to_wire(self) -> dict[str, Any]:
        d: dict[str, Any] = {"epoch_rv": self.epoch_rv,
                             "epoch_astrometry": self.epoch_astrometry}
        if self.source_id is not None:
            d["source_id"] = self.source_id
        if self.dr3_source_id is not None:
            d["dr3_source_id"] = self.dr3_source_id
        for k, v in self.options.items():
            if v is not None:
                if k in ("cache_dir", "local_dir", "epoch_astrometry_path",
                         "epoch_rv_path", "manifest"):
                    # Paths may be str or os.PathLike; local_dir may also be a list.
                    v = (os.fspath(v) if isinstance(v, (str, os.PathLike))
                         else [os.fspath(x) for x in v])
                d[k] = v
        return d

    def __repr__(self):
        return f"GaiaDR4({self.to_wire()})"


@dataclass
class RM(Channel):
    """Rossiter-McLaughlin in radial velocity.

    `flavour` picks the kernel: "reloaded" (RM_R_SOURCE) or "arome"
    (RM_A_SOURCE). Plain "rm" (RM_SOURCE) is the legacy flux-weighted-mean
    model, which carries known amplitude and shape error at high vsini/beta.

    `vsini` (m/s), `lambda_prior` (radians) and `beta` (m/s) are priors -- a
    number is fixed, a prior dict sampled -- on the model's `v_sin_i_star`,
    `lambda_k1` and, for "arome" only, the local line width `beta_p`. Giving the
    same parameter in the fit's `priors` as well is an error.
    """
    source = "RM"
    data: Mapping[str, Mapping[str, Sequence[float]]] = field(default_factory=dict)
    flavour: Literal["rm", "reloaded", "arome"] = "reloaded"
    vsini: Any = None
    beta: Any = None
    lambda_prior: Any = None

    def __post_init__(self):
        self.source = {"rm": "RM", "reloaded": "RM_R", "arome": "RM_A"}[self.flavour]
        if self.beta is not None and self.flavour != "arome":
            raise ValueError(
                f"RM(beta=...) is the ARoME local line width beta_p; the "
                f"{self.flavour!r} kernel has no such parameter")


@dataclass
class Night:
    """One transit night of line profiles, for `fit_tomography`.

    NOT a Channel: tomography has no source flag and cannot enter `fit_joint`.
    There is no tomographic likelihood to add to the others -- the estimator is
    a matched filter, so it composes with nothing.

    `Tc` is this night's own measured mid-transit time. Pooling several
    transits folded on a single ephemeris smears the shadow away, which is why
    it is per night and required.

    `bervs` is required in practice for anything pooled across weeks: nights a
    month apart differ by ~13 km/s in barycentric velocity, a sizeable fraction
    of v sin i, so without it the tracks do not line up and the pooled peak is
    spurious.

    Every night's profiles must share a sign convention. A DRS CCF is a dip
    (`ccf/continuum`) while a mask-CCF built by accumulating line depth peaks;
    mixing the two makes one night subtract from the others.
    """
    profiles: Any = None            # n_time x n_velocity
    vgrid: Sequence[float] | None = None
    times: Sequence[float] | None = None
    Tc: float | None = None
    bervs: Sequence[float] | None = None

    def to_wire(self) -> dict[str, Any]:
        from dataclasses import asdict
        return {k: v for k, v in asdict(self).items() if v is not None}


def _transit_time_blocks(tt: Any) -> Any:
    """`transit_times` as the runtime reads it: a list of per-planet blocks
    `{"planet", "time_system", "values": {"epoch", "tc", "tc_err", "source"?}}`
    (the job-config format). A block or a list of them passes through; a table
    with `epoch`, `tc` and `tc_err` columns (a dict of arrays or a DataFrame,
    `source` optional) becomes planet 1's block in BJD_TDB."""
    if tt is None:
        return None
    if isinstance(tt, Mapping) and "values" in tt:
        return [dict(tt)]
    if isinstance(tt, (list, tuple)) and all(isinstance(b, Mapping) for b in tt):
        return [dict(b) for b in tt]
    cols = getattr(tt, "columns", None)
    keys = set(cols) if cols is not None else (set(tt) if isinstance(tt, Mapping) else set())
    if {"epoch", "tc", "tc_err"} <= keys:
        values = {"epoch": [int(v) for v in tt["epoch"]],
                  "tc": [float(v) for v in tt["tc"]],
                  "tc_err": [float(v) for v in tt["tc_err"]]}
        if "source" in keys:
            values["source"] = [str(v) for v in tt["source"]]
        return [{"planet": 1, "time_system": "BJD_TDB", "values": values}]
    raise TypeError(
        "transit_times: give the per-planet data.transit_times blocks "
        "([{'planet': 1, 'time_system': 'BJD_TDB', 'values': {'epoch': [...], "
        "'tc': [...], 'tc_err': [...]}}]), or one planet's table with epoch, tc "
        "and tc_err columns (BJD_TDB, days)")


@dataclass
class TTV(Channel):
    """Transit timing variations: one free time offset per transit.

    `transit_times`: measured mid-transit times, as the per-planet blocks of
    `data.transit_times` or one planet's table with `epoch`, `tc` and `tc_err`
    columns (BJD_TDB, days; `source` optional)."""
    source = "TTV"
    transit_times: Any = None

    def __post_init__(self):
        self.transit_times = _transit_time_blocks(self.transit_times)


@dataclass
class SB2(Channel):
    """Double-lined spectroscopic binary: both components' velocities.

    `primary` and `secondary` are instrument maps (`{instrument: {t, rv, rv_err}}`)
    or `RV` channels, whose map is taken; the runtime fits the velocities only, so
    an `RV` with options set (jitter, trend, sharing, ...) is refused rather than
    sent without them."""
    source = "SB"
    primary: Any = None
    secondary: Any = None

    def __post_init__(self):
        self.primary = _sb_velocities(self.primary, "primary")
        self.secondary = _sb_velocities(self.secondary, "secondary")


def _sb_velocities(v: Any, which: str) -> Any:
    if not isinstance(v, RV):
        return v
    default = RV()
    set_ = [f for f in ("jitter", "trend_order", "gamma_per_instrument", "share",
                        "marginalize_gamma", "indicators")
            if getattr(v, f) != getattr(default, f)]
    if set_:
        raise TypeError(
            f"fit_binary {which}: the RV channel sets {', '.join(set_)}, which the "
            "binary fit does not take; pass its velocities only, or use run_job")
    return dict(v.data)


__all__ = ["Channel", "RV", "Transit", "Astrometry", "GaiaDR4", "RM", "Night",
           "TTV", "SB2", "read_rv", "read_photometry", "read_relastrom"]
