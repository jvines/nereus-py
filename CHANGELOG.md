# Changelog

## Unreleased

- `priors=` is checked before anything is sent. Each value must be a prior from `astronereus.priors` (a dict with a string `"type"`), a number (fixed) or None. Anything else, such as a tuple `("uniform", 10, 15)`, raises a `TypeError` naming the parameter instead of failing in Julia with a `MethodError` from `_as_prior`.

## 0.4.60

- Runs against Nereus 0.9.21. pt_emcee now adapts the temperature ladder it builds by default (`PTEmcee(adapt_ladder=False)` keeps the fixed geometric ladder; explicit `betas` stay fixed); `external_priors` take `"K"` and `"q"` per planet.
- `PTEmcee(ladder_adapt_method=...)` and `TransdimPTEmcee(ladder_adapt_method=...)`: `"barrier"` (the default) or `"vousden"`.
- Font sizes per part of a figure: every `fit_*` and `replot` take `labelsize`, `ticklabelsize`, `legendsize`, `titlesize` and `annotationsize` (points). They apply to every figure the call draws, `ppc.png` and `detection_limits.png` included; a part not given keeps the figure's own size. A size that is not a positive number raises `ValueError` before anything is sent. Needs Nereus 0.9.21.

## 0.4.59

- Runs against Nereus 0.9.20.
- `fit_rv` and `fit_transit` refuse `gaia_id` and `name`: a single-technique fit has no astrometric planet to look them up for. Other stellar options still reach Julia.
- Sampler `init` accepts a name -> value dict as well as a positional vector.
- `TransdimPTEmcee(move_log=...)` (`"cold"`, `"all"` or `"none"`); noise-menu `state_posterior` / `init_state` and trans-dim `noise_init_state` fields.

## 0.4.58

- TSM and ESM are standard dimensionless derived results when the planet and stellar inputs are available. Nereus fills missing `J_mag` / `K_mag` from cached 2MASS J / Ks photometry; explicit values win. Fit keywords accept `gaia_id`, `name`, `hip_id`, `ra_deg`, `dec_deg` and `photometry_offline=True` for cache-only lookup. Magnitude sources are in `result.raw["run_info"]["photometry"]`. The additive changes retain `PY_API_VERSION = 4`.

- `omega_p_deg` is gone from the derived rows (Nereus no longer reports it: it was `omega_deg` + 180°). `omega_deg` is the star's argument of periastron; the companion's is ω + 180°.

### Removed

- Companion position angle `pa_deg` from derived-parameter reporting metadata. Companion separation `sep_mas` remains available in mas.

## 0.4.57

### Changed (Gaia DR4)

- The Gaia DR4 epoch RVs from `RV(gaia_dr4=...)` are the instrument `Gaia` (`gamma_Gaia`, `sigma_Gaia`), the name Nereus 0.9.18 gives them; it was `GAIA_RVS`.

### Changed (time base)

- **Times stay on full BJD_TDB.** Nereus 0.9.18 takes one time format, full BJD_TDB, and refuses anything else rather than guess its base. `read_rv` no longer converts BJD to MJD (its default was `time_offset=2400000.5`), and `time_offset="auto"` keeps times as read instead of subtracting 2400000.5 from full JDs. `Transit.from_lightkurve` returns full JD. A reduced time is declared by name: `time_offset="mjd"`, `"rjd"`, `"btjd"` or `"bkjd"` adds the format's offset; a number is still subtracted as given.

- `TransdimPTEmcee` accepts `noise_state_posterior` and its fixed mixture weight.
  Menu dictionaries pass `state_posterior`, `state_posterior_weight`, and
  `init_state`; explicit transdim dictionaries accept `noise_init_state`.

- **Plots do not bin by default.** `bin_plots=True` (with `bin_target=`, `bin_gap=`) turns
  display binning on for the figures that can bin; it reaches Nereus as
  `output.bin_plots` / `output.bin_target` / `output.bin_gap`, in the fits and in `replot`.
  Needs the Nereus release that reads those keys.

## 0.4.56
- **`GaiaDR4` channel**: Gaia DR4 epoch RVs and epoch astrometry in the typed fits.
  `fit_joint(rv, ast, GaiaDR4(source_id, epoch_astrometry=False), ...)`, or
  `fit_joint(GaiaDR4(source_id))` for both products. The RVs join as the instrument
  `GAIA_RVS` (`gamma_GAIA_RVS`, `sigma_GAIA_RVS`), the astrometry as `GaiaDR4_<id>`,
  and the provenance is in the summary under `gaia_dr4`. Options are those of a job
  config's `data.gaia_dr4` block (`offline`, `local_dir`, `cache_dir`, ...). Needs a
  runtime with the `gaia_dr4` keyword (next Nereus release). With an `iad` entry for
  the same star, give `epoch_astrometry=False`; otherwise it is refused as double
  counting.
Runs on the Nereus 0.9.17 runtime (typed `gaia_dr4` on the fits; burn-in guards).

- **Gaia DR4 epoch RVs in the RV channel**: `RV(data=..., gaia_dr4=<DR4 source_id>)`, or
  `gaia_dr4={...}` with the options of a job config's `data.gaia_dr4` block (`dr3_source_id`,
  `offline`, `local_dir`, `epoch_rv_path`, ...; paths may be `pathlib.Path`). The RVs join as
  `GAIA_RVS` (`gamma_GAIA_RVS`, `sigma_GAIA_RVS`) on the channel's time base; the provenance is in
  the summary under `gaia_dr4`. The epoch astrometry stays an `Astrometry` `iad` entry.
- `RV.from_vizier` raised NameError (it passed an undefined `indicator_cols`); it now takes
  `indicator_cols`.

## 0.4.55

Runs on the Nereus 0.9.16 runtime: Gaia DR4 epoch astrometry and epoch RVs at run
time (`data.gaia_dr4` in a `run_job` config: archive, cache or local files), `iad`
references to a DR4 `source_id` read from the released products, shared RV jitter
across series of one instrument (`model.sharing.sigma`), the tempered evidence
refused while the rungs settle, and faster trans-dim BLS scans.

## 0.4.54

Runs on the Nereus 0.9.15 runtime (fit-quality statistics, phase-lag activity
decorrelation, model averaging over noise models, pointwise LOO, PPC χ² fixes).

### Added

- `JobResult.model_stats`: the fit-quality block a Nereus run writes (ln L at the
  maximum-likelihood draw, k, n, BIC, AIC, χ² and reduced χ² per channel and in total,
  ln Z with its error and `evidence_reliable`; `reasons` says why a quantity is None).
  Empty for runs on a runtime that does not write it. `print(result)` shows a one-line
  digest when it is there.
- `TransdimPTEmcee` takes `ladder_adapt_method` ("barrier" or "vousden") and
  `likelihood_off`.

## 0.4.53

- Runs on the Nereus 0.9.14 runtime: trans-dim runs report their prior on k,
  occupancy health, accepted k transitions, adjacent ln B and the mixture evidence;
  a warning when P(k = max_kplanet) > 0.5 and when the evidence comes from a
  non-converged run (`evidence_reliable`); one convergence verdict across all fields.
- `PT`, `PTEmcee` and `PTWhitening` take `informed_init` and `period_jump_prob`
  (opt-in): periodogram-informed period starts and period jumps for fixed-k runs.

## 0.4.52

- Runs on the Nereus 0.9.13 runtime: new default `rv_activity_corr` plot, 3:2 phase
  folds that frame what they draw, instrument colors in RV, RM, PPC and activity-GP
  plots come from pastelised samples of the cool colormap, spread over the number of
  instruments; the RV phase fold colors by instrument. No client changes.

## 0.4.51

- Runs on the Nereus 0.9.12 runtime: zero-planet `run_job` from JSON, phase folds
  without the baseline trend, Ctrl-C in `pt_emcee` stops as an interrupt, missing
  activity-indicator values are masked, trans-dim occupancy calibration. No client
  changes.

## 0.4.50

- **Every engine carries every keyword its Julia sampler declares** (the field
  lists were read out of `Base.kwarg_decl`). Added, all defaulting to not sent:
  `PTEmcee` `checkpoint`, `checkpoint_interval`, `resume`, `burnin_hold`,
  `burnin_hold_frac`, `progress_log`, `swap_min`, `evidence_postfit`;
  `TransdimPTEmcee` `swap_min`, `burnin_hold`, `burnin_hold_frac`, `checkpoint`,
  `checkpoint_interval`, `resume`; `PTWhitening` `burnin_hold`, `burnin_hold_frac`,
  `checkpoint*`, `resume`, `swap_min`; and the checkpoint / `n_scouts` /
  `show_progress` / evidence keywords of `PT`, `PTHMC`, `Ensemble`, `ESS`, `MoMS`,
  `RJMCMC`, `NUTS` (also `seed`), `Nested*`, `Daedalus` and `PA`. Only `init`
  (a Julia vector), `td` and `rng` are not exposed.
- `ttv_epochs` is accepted by `fit_joint` and the other fits (it was missing from
  the keyword whitelist).
- **`fit_ttv(transit_times=None, *, phot=, rv=, nbody=)`**: transit times,
  photometry, or both; `rv` selects RVPM_TTV and `nbody=True` the N-body model.
- **`config_overrides: dict | None` on every `fit_*`** (not `fit_tomography`): a
  dict in a job config's shape applied last. Deep-merged into the config for
  `fit_rm`, `fit_ttv`, `fit_binary`; read block by block (`star`, `model`,
  `priors`, ...) for `fit_rv`, `fit_transit`, `fit_astrometry`, `fit_joint`.
- **`noise_models`, `noise_menu`, `planet_modes`, `indicator_cols` on every
  `fit_*`**, with `RV(indicators=..., indicator_cols=...)` for the activity
  columns. `Transit(gravity_darkening=True)` and `fit_transit(gravity_darkening=
  True)` fit the gravity-darkened transit instead of raising.
- **Operations on a result.** `s.evidence`, `s.detection_limits`,
  `s.diagnostics.loo / ppc / fit_health` take `result=`: they return the block
  the fit wrote, or with `recompute=True` evaluate again from its chains by
  replaying the fit's request. `s.diagnostics.label_switching(result=)`,
  `s.select_planets(result=)` (trans-dim chains) and `s.select_noise(result=)`
  read the chains. `s.select_planets(*channels, candidates=)` and
  `s.select_noise(*channels, candidates={name: noise})` run one fit per candidate
  and tabulate log Z. `s.pre_white(...)` prewhitens a series;
  `s.detect.lc_periodogram(...)` is a GLS periodogram of a light curve. These
  need a runtime with the matching Nereus.jl changes; `PY_API_VERSION` is unchanged
  (no payload changed shape).
- `planets=[1, 2]` (a range) or a trans-dim engine now sets up trans-dim mode on
  its own for `fit_rv`, `fit_transit`, `fit_astrometry` and `fit_joint`; it used
  to crash with `td not assigned` unless `transdim=True` was also given.
  `transdim=False` with either raises. Operations on a `fit_rm`, `fit_ttv` or
  `fit_binary` result (`recompute=True`) replay from the job config Julia wrote
  beside the chains. `select_planets(candidates=(0, 1, 2))` runs the
  zero-planet fit.
- `astronereus.priors`: constructors for every prior the typed route accepts
  (`modjeffreys`, `beta`, bounded `normal`, ...), with client-side checks.
  They return the same dicts as before.

## 0.4.49

- Every entry of a fit's `params` block now carries the unit Julia resolved for
  it, from the instrument's channel, so a photometric `gamma_`/`sigma_` is no
  longer read as m/s. The client uses that unit, `""` included, and falls back
  to its own name map only for an entry that carries none (a runtime that
  predates per-entry units). The raw chain unit is shown as sent: an angle in
  `rad` gets its degree reading from the unit, not from the name.
- Derived rows carry their unit from Julia too. The fallback map knows the new
  rows (`trend_P_min` in d, `trend_K_min` in m/s, `trend_Msini_min` and
  `trend_Mc_min_torres` in M_jup, `M_s_rho` in M_sun, `logg_s` in dex,
  `sep_mas` in mas, `omega_p_deg` in deg).

## 0.4.48

- Unit labels now mirror Nereus.jl's explicit unit rules: `rho_s` is in
  rho_sun, `T14`/`T23` in hr, `sigma_tt_k*` in d, `sigma_as_*`/`sigma_iad_*` in
  mas, and `dvdt`, `d2vdt2`, `i_star`, `v_sin_i_star`, the CCF and tomography
  slots, the instrument-independent noise hyperparameters and the derived
  columns (`mass_jup`, `radius_*`, `depth_ppm`, `Tsec`, `g_p`, ...) have units.
- A summary entry that carries a `unit` field is trusted even when it is `""`
  (dimensionless); name rules apply only to entries without one.

### Fixed

- **`fit_rv` channel options reach the model.** The daemon passed Julia's
  `fit_rv` the RV channel's `data` alone, so every option on it was dropped:
  `fit_rv(rv, trend_order=1)` fitted no trend (no `dvdt` in the result), and
  `jitter`, `gamma_per_instrument`, `share` and `marginalize_gamma` were
  ignored the same way. The whole channel is sent now and each option changes
  the model; `RV(indicators=...)`, which the typed fits cannot build, raises.
  Needs a runtime speaking API v4 (`PY_API_VERSION` 4).
- `RM(vsini=..., lambda_prior=..., beta=...)` were carried to the daemon and
  never read. They are priors on `v_sin_i_star` (m/s), `lambda_k1` (rad) and,
  for `flavour="arome"`, `beta_p` (m/s); `beta` with another kernel raises, as
  does the same parameter given in `priors` too.
- `fit_rv(RV(...), trend_order=...)` / `jitter=...` and
  `fit_transit(Transit(...), limb_darkening=...)` / `gravity_darkening=...`
  ignored the keyword next to the channel; they raise now.
- `fit_joint` with an `RM`, `TTV` or `SB2` channel fitted the other channels
  and dropped that one without a word; it raises now.
