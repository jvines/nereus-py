"""Sampling engines, one class per Julia sampler.

An engine carries the hyperparameters of ONE sampler. This exists because the
18 samplers take genuinely different arguments — `Nested` has `dlogz` and
`n_live`, `PTEmcee` has `n_temps`/`n_walkers`/`n_burnin`, `MAP` has `n_starts`
— and a single `fit(..., **kwargs)` would silently swallow the twelve that
don't apply to whichever sampler you picked.

EVERY FIELD DEFAULTS TO None, AND `options()` DROPS None. That is deliberate:
an unset field is not sent, so the Julia definition supplies the default. The
previous version restated Julia's defaults here and they drifted. Nothing is
duplicated now, so nothing can drift.

NO CLASS INHERITS ANOTHER'S FIELDS. `run_engine` (src/api.jl:85-89) validates
every option name against `Base.kwarg_decl` of the sampler and throws on the
first unknown one. `pt_hmc` shares no keyword but `seed` with `pt`, so a
`PTHMC(PT)` sent eight arguments `pt_hmc` rejects. The field lists below were
read out of Julia with `Base.kwarg_decl`; keep them that way.

Trans-dim: `td` is accepted by pt/moms/daedalus/rjmcmc/transdim_pt_emcee
but is a Julia `TransDimConfig`, not JSON. It is deliberately not exposed —
trans-dim is selected by the `planets` argument to the fit_* entry points.

    fit_rv(rv, planets=2, engine=engines.PT(n_rounds=12, n_chains=8))
    fit_rv(rv, planets=2, engine=engines.Nested(n_live=500, dlogz=0.3))
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Literal, Sequence


class Engine:
    """Base. `name` is the Julia sampler; `options()` its keyword arguments.

    On init-capable engines, prefer ``init={"P_k1": 12.3, ...}`` to a
    positional vector. Nereus validates against the loaded model's unfrozen
    parameter names and prior support, fills omitted names normally and logs
    them. Positional dimensions are checked in Julia before sampling.
    Named values are physical; MAP's positional vector keeps its historical
    unconstrained convention. PT matrices are parameters x chains; PTEmcee
    and Ensemble matrices are walkers x parameters.
    """

    name: str = ""
    # The `init_strategy` values the Julia sampler implements, for the engines
    # that have the field, and the spellings this client translates. A value
    # outside them used to cross the wire and fall through to the prior draw:
    # `PTEmcee(init_strategy="map")` ran exactly the "prior" fit, silently.
    _init_strategies: tuple[str, ...] = ()
    _init_aliases: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        self._init_strategy()

    def _init_strategy(self) -> str | None:
        v = getattr(self, "init_strategy", None)
        if v is None:
            return None
        aliases = dict(self._init_aliases)
        if v in aliases:
            return aliases[v]
        if v in self._init_strategies:
            return v
        valid = ", ".join(repr(x) for x in self._init_strategies)
        also = "".join(f" ({a!r} is {b!r})" for a, b in self._init_aliases)
        raise ValueError(
            f"{type(self).__name__}: init_strategy={v!r} is not implemented by "
            f"{self.name}; use one of {valid}{also}")

    def options(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if v is not None}
        if "init_strategy" in d:
            d["init_strategy"] = self._init_strategy()
        return d

    def to_wire(self) -> dict[str, Any]:
        return {"engine": self.name, "options": self.options()}


# --- parallel tempering ------------------------------------------------------

@dataclass
class PT(Engine):
    """Parallel tempering. The default for fixed-dim evidence.

    `n_rounds` is a doubling schedule: total scans = 2^n_rounds, so 12 is 4096
    and 15 is 32768. Cost roughly doubles per round.
    """
    name = "pt"
    init: Sequence[float] | Sequence[Sequence[float]] | dict[str, float] | None = None
    _init_strategies = ("prior", "pathfinder")
    n_rounds: int | None = None
    n_chains: int | None = None
    seed: int | None = None
    within_model: Literal["slice", "rwm"] | None = None
    init_strategy: Literal["prior", "pathfinder"] | None = None
    n_pathfinder_runs: int | None = None
    n_pathfinder_draws: int | None = None
    early_stop_thresh: float | None = None
    early_stop_min_rounds: int | None = None
    show_report: bool | None = None
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None
    swap_min: float | None = None
    n_warmup_rounds: int | None = None
    informed_init: bool | None = None        # Nereus 0.9.14 and later; see PTEmcee
    period_jump_prob: float | None = None    # Nereus 0.9.14 and later; see PTEmcee


@dataclass
class PTHMC(Engine):
    """NUTS-within-PT. Fixed-dim, differentiable models only."""
    name = "pt_hmc"
    n_temps: int | None = None
    n_walkers_per_temp: int | None = None
    n_sweeps: int | None = None
    n_warmup: int | None = None
    swap_interval: int | None = None
    target_accept: float | None = None
    betas: Sequence[float] | None = None
    adapt_ladder: bool | None = None
    warm_start: bool | None = None
    seed: int | None = None
    progress: bool | None = None
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None
    swap_min: float | None = None
    beta_min: float | None = None
    bridge_n: int | None = None
    evidence_tol: float | None = None
    laplace_switch_tol: float | None = None
    n_pilot: int | None = None
    n_scouts: int | None = None


@dataclass
class PTWhitening(Engine):
    """Normalising-flow-coupled PT; better swap acceptance on multimodal posteriors."""
    name = "pt_whitening"
    _init_strategies = ("prior",)
    n_temps: int | None = None
    n_walkers: int | None = None
    n_steps: int | None = None
    n_burnin: int | None = None
    thin: int | None = None
    stretch_a: float | None = None
    proposal_scale: float | None = None
    warmup_swaps: int | None = None
    whiten_window: int | None = None
    trim_burnin: bool | None = None          # Nereus 0.9.2 and later; see PTEmcee
    whiten_refresh: int | None = None
    betas: Sequence[float] | None = None
    # pt_whitening draws every walker from the prior; it took "pathfinder" and
    # ignored it. "prior" is the only value.
    init_strategy: Literal["prior"] | None = None
    seed: int | None = None
    node_flip: float | None = None           # Nereus >= 0.6.1; see PTEmcee
    de_move: float | None = None             # Nereus 0.9.0 and later; see PTEmcee
    informed_init: bool | None = None        # Nereus 0.9.14 and later; see PTEmcee
    period_jump_prob: float | None = None    # Nereus 0.9.14 and later; see PTEmcee
    show_progress: bool | None = None
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None
    swap_min: float | None = None
    burnin_hold: bool | dict[str, float] | None = None
    burnin_hold_frac: float | None = None


@dataclass
class PTEmcee(Engine):
    """Affine-invariant parallel-tempered ensemble. Robust on multimodal RV.

    NOTE `init_strategy="prior"` matters for weak signals — prior-distributed
    walkers across chains and temperatures is what recovers low-K planets.

    `init_strategy` is "prior" (Julia's default), "pathfinder" or
    "map_scatter" (the MAP plus a small scatter); "map" is sent as
    "map_scatter". Anything else is a ValueError.
    """
    name = "pt_emcee"
    init: Sequence[float] | Sequence[Sequence[float]] | dict[str, float] | None = None
    _init_strategies = ("prior", "pathfinder", "map_scatter")
    # This field was typed Literal["prior", "ball", "map"]: neither of the last
    # two was ever implemented, and both ran the prior draw. "map" meant the MAP
    # start, which Julia calls "map_scatter"; "ball" named nothing.
    _init_aliases = (("map", "map_scatter"),)
    n_temps: int | None = None
    n_walkers: int | None = None
    n_steps: int | None = None
    n_burnin: int | None = None
    min_steps: int | None = None
    stretch_a: float | None = None
    init_strategy: Literal["prior", "pathfinder", "map_scatter", "map"] | None = None
    thin: int | None = None
    seed: int | None = None
    pf_n_runs: int | None = None
    convergence_stop: bool | None = None
    betas: Sequence[float] | None = None
    beta_min: float | None = None
    adapt_ladder: bool | None = None
    ladder_adapt_window: int | None = None
    ladder_adapt_ν0: float | None = None
    ladder_adapt_K: float | None = None
    # Nereus 0.9.21 and later. How adapt_ladder moves the rungs: "barrier" (the
    # Julia default, by the swap-rejection barrier) or "vousden".
    ladder_adapt_method: Literal["barrier", "vousden"] | None = None
    science_params: Sequence[str] | None = None
    rhat_threshold: float | None = None
    tail_ess_threshold: float | None = None
    n_converged_checks: int | None = None
    diag_every: int | None = None
    laplace_switch_tol: float | None = None
    bridge_headline: bool | None = None
    bridge_n: int | None = None
    bridge_warn_tol: float | None = None
    untemper_transit: bool | None = None
    # Nereus >= 0.6.0. Burn-in only: walkers stranded on a region whose total
    # posterior mass is bounded below e^-10 of the mode's are moved onto it.
    # On by default in Julia; `False` restores the pre-0.6.0 behaviour.
    prune_stranded: bool | None = None
    # Nereus >= 0.6.1. Probability per walker and step of proposing the mirror
    # (Ω, ω) -> (Ω+π, ω+π) of an astrometry-only planet, accepted with the
    # tempered M-H ratio. Astrometry alone cannot tell the two apart, and the
    # stretch move cannot cross between them: Gaia-4 came back 61/39 where the
    # symmetry demands 50/50, and R-hat saw nothing. 0.1 in Julia; `0`
    # restores the pre-0.6.1 behaviour. Never offered to a planet with RV or
    # transit data, so it costs nothing on those fits.
    node_flip: float | None = None
    # Nereus 0.9.0 and later. Probability per walker and step of a differential-
    # evolution move, x' = x + γ(x_j − x_k) + ε, in place of the stretch move.
    # The stretch move proposes along chords, which leave a thin curved ridge,
    # so walkers burn-in leaves on one stay: one transit-only seed in six kept
    # 47% of its draws on the constant-duration ridge (nested sampling: 1.4%)
    # with R-hat at 1.0002.
    # 0.5 by default in Julia; `0` restores the stretch-only kernel draw for draw.
    de_move: float | None = None
    # Nereus 0.9.14 and later, opt-in. Fixed-k runs: each walker starts each
    # planet's period on a residual-periodogram peak (with the phase that peak
    # implies) instead of the prior draw.
    informed_init: bool | None = None
    # Nereus 0.9.14 and later, opt-in (0.0 in Julia). Per walker, step and planet,
    # the probability of a period jump: 3/4 an independence draw from the
    # residual-periodogram mixture, 1/4 a harmonic jump P -> rP with
    # r in {2, 1/2, 3, 1/3, 3/2, 2/3}; Metropolis-Hastings corrected.
    period_jump_prob: float | None = None
    # Nereus 0.9.2 and later, opt-in. At the end of burn-in, if the stranded-walker
    # pruning would still move a beta = 1 walker (the cold rung is split between
    # modes, e.g. most walkers in a 2P alias and a few at P), burn-in goes on in
    # 50-step passes with the pruning running, and recording starts once the
    # rung is in one mode. Steps come out of n_steps, as n_burnin's do; burn-in
    # stops at `max_burnin` (default n_burnin + (n_steps - n_burnin) // 2) and
    # warns if still split. summary["n_burnin_used"] says where it ended.
    extend_burnin: bool | None = None
    max_burnin: int | None = None
    # Nereus 0.9.2 and later, opt-in. Every run tests whether its beta = 1 walkers
    # were still settling into the main mode during the recorded run and warns
    # if so (summary["burnin_trim"], fit_health "burnin_settling"). True drops
    # the recorded steps before the last walker reached the main mode and
    # recomputes the draws, diagnostics and evidence on the rest. Refused, with
    # a warning, if walkers are still split at the end or the cut would leave
    # under a quarter of the recorded steps.
    trim_burnin: bool | None = None
    # Ending production early without losing the draws (Nereus 0.9.0 and later; see
    # `Stopping`). `convergence_stop` and its thresholds are above.
    max_seconds: float | None = None
    max_evals: int | None = None
    # A file whose appearance stops the run at the last recorded step. Left
    # unset, a fit with an output_dir watches <output_dir>/STOP.
    stop_file: str | None = None
    show_progress: bool | None = None


# --- nested sampling ---------------------------------------------------------
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None
    swap_min: float | None = None
    burnin_hold: bool | dict[str, float] | None = None
    burnin_hold_frac: float | None = None
    progress_log: str | None = None
    evidence_postfit: bool | None = None


@dataclass
class Nested(Engine):
    """Nested sampling. Gives log Z directly.

    `proposal="rslice"` under-mixes on thin curved ridges (the e-w-Mo
    degeneracy in eccentric RV); prefer PT + thermodynamic integration there.
    """
    name = "nested"
    n_live: int | None = None
    bounds: Literal["multi", "single", "mlfriends", "none"] | None = None
    proposal: Literal["rwalk", "rstagger", "slice", "rslice",
                      "unif", "hslice"] | None = None
    dlogz: float | None = None
    enlarge: float | None = None
    walk_scale: float | None = None
    n_walks: int | None = None
    slices: int | None = None
    batch_size: int | None = None
    parallel: bool | None = None
    seed: int | None = None
    seam_pilot: bool | None = None
    show_progress: bool | None = None


@dataclass
class NestedINS(Engine):
    """Importance nested sampling. Narrower proposal menu than `Nested`."""
    name = "nested_ins"
    n_live: int | None = None
    bounds: Literal["multi", "single", "mlfriends", "none"] | None = None
    proposal: Literal["rwalk", "slice", "unif"] | None = None
    dlogz: float | None = None
    enlarge: float | None = None
    walk_scale: float | None = None
    n_walks: int | None = None
    max_iter: int | None = None
    min_X_shrinkage: float | None = None
    bound_update_interval: int | None = None
    seed: int | None = None
    verbose: bool | None = None
    show_progress: bool | None = None


@dataclass
class NestedDynamic(Engine):
    """Dynamic nested sampling — reallocates live points toward the posterior.

    Live points are split init/batch, so there is no single `n_live`, and the
    stopping tolerance is likewise split into `dlogz_init`/`dlogz_batch`.
    """
    name = "nested_dynamic"
    n_live_init: int | None = None
    n_live_batch: int | None = None
    dlogz_init: float | None = None
    dlogz_batch: float | None = None
    bounds: Literal["multi", "single"] | None = None
    proposal: Literal["rwalk", "slice", "unif"] | None = None
    enlarge: float | None = None
    walk_scale: float | None = None
    n_walks: int | None = None
    max_iter: int | None = None
    maxfrac: float | None = None
    pfrac: float | None = None
    pad: int | None = None
    bound_update_interval: int | None = None
    seed: int | None = None
    verbose: bool | None = None


# --- trans-dimensional -------------------------------------------------------
    show_progress: bool | None = None


@dataclass
class MoMS(Engine):
    """Model-mixing variable selection. Trans-dim WITHOUT reversible jump.

    `informed_birth_fraction` around 0.7 is what makes it recover planets on
    real targets; the Julia default 0.0 is deliberately conservative.
    """
    name = "moms"
    n_samples: int | None = None
    n_warmup: int | None = None
    n_chains: int | None = None
    init_scale: float | None = None
    target_birth_accept: float | None = None
    inclusion_prior: float | None = None
    informed_birth_fraction: float | None = None
    within_model: Literal["slice", "rwm"] | None = None
    progress_every: int | None = None
    seed: int | None = None
    show_progress: bool | None = None
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None
    n_scouts: int | None = None


@dataclass
class Daedalus(Engine):
    """MoMS + nested sampling: trans-dim posterior AND evidence in one run.

    A nested run, not an MCMC one: it has `n_live`/`dlogz`, not
    `n_samples`/`n_warmup`.
    """
    name = "daedalus"
    n_live: int | None = None
    dlogz: float | None = None
    n_mcmc: int | None = None
    max_iter: int | None = None
    batch_size: int | None = None
    init_scale: float | None = None
    inclusion_prior: float | None = None
    informed_birth_fraction: float | None = None
    warm_start_points: Any = None
    progress_every: int | None = None
    seed: int | None = None
    show_progress: bool | None = None
    decorrelation: float | None = None


@dataclass
class RJMCMC(Engine):
    """Reversible-jump MCMC over planet count."""
    name = "rjmcmc"
    n_samples: int | None = None
    n_warmup: int | None = None
    n_chains: int | None = None
    initial_scale: float | None = None
    target_accept: float | None = None
    within_model: Literal["slice", "rwm"] | None = None
    noise_swap_rate: float | None = None
    progress_every: int | None = None
    seed: int | None = None
    show_progress: bool | None = None
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None
    n_scouts: int | None = None


@dataclass
class TransdimPTEmcee(Engine):
    """Trans-dim parallel-tempered ensemble. The blind-search workhorse."""
    name = "transdim_pt_emcee"
    # Default in Julia is cold (beta=1); all opts into every temperature.
    move_log: Literal["cold", "all", "none"] | None = None
    n_temps: int | None = None
    n_walkers: int | None = None
    n_steps: int | None = None
    n_burnin: int | None = None
    thin: int | None = None
    stretch_a: float | None = None
    betas: Sequence[float] | None = None
    beta_min: float | None = None
    adapt_ladder: bool | None = None
    ladder_adapt_window: int | None = None
    ladder_adapt_ν0: float | None = None
    ladder_adapt_K: float | None = None
    prune_stranded: bool | None = None       # Nereus >= 0.6.0; see PTEmcee
    node_flip: float | None = None           # Nereus >= 0.6.1; see PTEmcee
    de_move: float | None = None             # Nereus 0.9.0 and later; see PTEmcee
    extend_burnin: bool | None = None        # Nereus 0.9.2 and later; see PTEmcee
    max_burnin: int | None = None            # Nereus 0.9.2 and later; see PTEmcee
    trim_burnin: bool | None = None          # Nereus 0.9.2 and later; see PTEmcee
    # Nereus >= 0.7.0, and trans-dim only -- pt_emcee and pt_whitening do not
    # take it. Tempered probability, per walker, planet and step, of proposing
    # the (Mo, omega) -> (Mo + d, omega - d) slide along the mean-longitude
    # ridge. At low e the data pin lambda = Mo + omega rather than either angle,
    # and under (:Mo, :sesinw) that ridge is a helix the linear stretch can only
    # cut chords across, so walkers freeze on their own arc. It acts only under
    # time_anchor="Mo": the default anchor, the transit phase phic, is close to
    # lambda at low e and has no ridge to slide along.
    #
    # OFF BY DEFAULT IN JULIA (0.0) and that is deliberate: at the ensemble
    # level it trades median throughput for tail risk. Over 16 seeds, nine
    # improved 10-26 % and five collapsed. Declared here because a field the
    # client does not declare cannot be passed at all -- turning it ON has to be
    # reachable for anyone who wants to reproduce the measurement.
    lambda_slide: float | None = None
    lambda_slide_sigma: float | None = None
    inclusion_prior: float | None = None
    informed_birth_fraction: float | None = None
    moms_init_scale: float | None = None
    target_birth_accept: float | None = None
    n_birth_tries: int | None = None
    n_birth_refine: int | None = None
    noise_swap: bool | None = None
    noise_swap_rate: float | None = None
    noise_state_posterior: dict[str, str] | None = None
    noise_state_posterior_weight: float | None = None
    n_noise_bridge: int | None = None
    n_noise_relax: int | None = None
    untemper_transit: bool | None = None
    # Nereus 0.9.15 and later. How the ladder adapts during burn-in: "barrier"
    # (the Julia default, by the swap-rejection barrier) or "vousden".
    ladder_adapt_method: Literal["barrier", "vousden"] | None = None
    # Nereus 0.9.15 and later. A check of the sampler, not a fit: every state the
    # likelihood can evaluate scores 0, so the run samples the prior on k.
    likelihood_off: bool | None = None
    seed: int | None = None
    # Run until converged, as for `PTEmcee` (Nereus 0.9.0 and later). The gating set
    # is the model index (`n_planets`), the planet-slot parameters (assessed
    # over the draws where the slot is active, slots relabelled in period
    # order) and `rho_s`; `science_params` replaces the slot part. Off by
    # default. The progress bar's Rhat / ESS readout runs either way.
    convergence_stop: bool | None = None
    rhat_threshold: float | None = None
    tail_ess_threshold: float | None = None
    n_converged_checks: int | None = None
    min_steps: int | None = None
    diag_every: int | None = None
    science_params: Sequence[str] | None = None
    max_seconds: float | None = None
    max_evals: int | None = None
    stop_file: str | None = None
    show_progress: bool | None = None


# --- gradient-based / point estimates ---------------------------------------
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None
    swap_min: float | None = None
    burnin_hold: bool | dict[str, float] | None = None
    burnin_hold_frac: float | None = None


@dataclass
class NUTS(Engine):
    """No-U-Turn HMC. Fixed-dim, differentiable.

    `ad_backend="ForwardDiff"` is ~4x faster below ~15 parameters; switch to
    "Enzyme" for high-dimensional or GP-heavy models.
    """
    name = "nuts"
    init: Sequence[float] | dict[str, float] | None = None
    n_samples: int | None = None
    n_warmup: int | None = None
    n_chains: int | None = None
    target_accept: float | None = None
    ad_backend: Literal["ForwardDiff", "Enzyme", "ReverseDiff"] | None = None
    compile_tape: bool | None = None
    warm_start: bool | None = None
    warm_temps: int | None = None
    warm_walkers: int | None = None
    warm_steps: int | None = None
    warm_burnin: int | None = None
    progress: bool | None = None
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None
    n_scouts: int | None = None
    seed: int | None = None


@dataclass
class MAP(Engine):
    """Multi-start MAP. A fail-loud point estimator, NOT a global search.

    Reports `railed` and `converged`; treat a railed result as a failure, not
    a fit.
    """
    name = "map"
    init: Sequence[float] | dict[str, float] | None = None
    method: Literal["LBFGS", "NelderMead", "BFGS"] | None = None
    n_starts: int | None = None
    maxiter: int | None = None
    g_tol: float | None = None
    basin_rtol: float | None = None
    bound_rtol: float | None = None
    dom_margin: float | None = None
    seed: int | None = None


@dataclass
class SMC(Engine):
    """Sequential Monte Carlo over a temperature ladder.

    The Julia sampler takes exactly one keyword: the ladder itself.
    """
    name = "smc"
    betas: Sequence[float] | None = None


@dataclass
class Ensemble(Engine):
    """Plain affine-invariant ensemble (single temperature)."""
    name = "ensemble"
    init: Sequence[float] | Sequence[Sequence[float]] | dict[str, float] | None = None
    n_walkers: int | None = None
    n_steps: int | None = None
    n_burnin: int | None = None
    n_chains: int | None = None
    thinning: int | None = None
    seed: int | None = None
    de_move: float | None = None             # Nereus 0.9.0 and later; see PTEmcee
    extend_burnin: bool | None = None        # Nereus 0.9.2 and later; see PTEmcee
    max_burnin: int | None = None            # in saved draws, like n_burnin
    trim_burnin: bool | None = None          # Nereus 0.9.2 and later; see PTEmcee
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None
    n_scouts: int | None = None
    prune_stranded: bool | None = None
    show_progress: bool | None = None


@dataclass
class ESS(Engine):
    """Elliptical slice sampling — Gaussian-prior latent models."""
    name = "ess"
    init: Sequence[float] | dict[str, float] | None = None
    n_samples: int | None = None
    n_burnin: int | None = None
    n_chains: int | None = None
    seed: int | None = None
    checkpoint: str | None = None
    checkpoint_interval: float | None = None
    resume: bool | None = None


@dataclass
class PA(Engine):
    """Particle annealing. Known to collapse above ~20 dimensions."""
    name = "pa"
    n_replicas: int | None = None
    n_mcmc: int | None = None
    max_steps: int | None = None
    max_mcmc_mult: int | None = None
    mcmc_target_moves: float | None = None
    ess_target: float | None = None
    step_scale: float | None = None
    stretch_a: float | None = None
    # Nereus 0.9.0 and later, `mutation_kernel="stretch"` only; see PTEmcee.
    de_move: float | None = None
    mutation_kernel: Literal["stretch", "rwm", "adaptive_cov"] | None = None
    seed: int | None = None
    show_progress: bool | None = None
    decorrelation: float | None = None
    resample_ess: float | None = None


@dataclass
class OFTI(Engine):
    """Orbits For The Impatient: rejection sampling for relative astrometry.

    Not an MCMC sampler -- it draws and rejects, so there are no chain
    diagnostics and no evidence. Suited to short-arc visual orbits where a
    chain would not mix.
    """
    name = "ofti"
    n_attempts: int | None = None
    n_calibrate: int | None = None
    planet_idx: int | None = None
    epoch_idx: int | None = None
    buffer: int | None = None
    seed: int | None = None
    show_progress: bool | None = None


# What you get when you pass no `engine=`. NOTHING IS SENT: `_fit._run` omits
# the engine entirely, and Julia picks by SHAPE -- pt_emcee for a fixed-dim
# fit, transdim_pt_emcee when a `transdim` block is present (src/api.jl:697,
# src/runner.jl:1321). This object only documents the fixed-dim half of that,
# so `engines.DEFAULT` still names something you can inspect and copy.
#
# It carries no values for the same reason nothing else in this file does.
# Until 0.4.23 it hard-coded n_temps=16, n_walkers=100, n_steps=1500,
# n_burnin=750, init_strategy="prior" -- a "quick exploratory" half-budget.
# Three of those merely restated Julia's own defaults, and the budget DRIFTED:
# Nereus v0.6.0 raised pt_emcee to 3000/2000 because 2000/1000 left 1 run in 8
# non-convergent, and this line went on overriding it back down to 1500/750,
# which fails R-hat (1.33-1.77) on the very target that release fixed. It is
# called out by name in the v0.6.0 release notes.
#
# Sending nothing also fixes trans-dim, which was broken outright: an explicit
# engine name makes api.jl attach `td` to that sampler's options, and
# `run_engine` rejects options the sampler does not declare -- so every
# `fit_*(..., transdim=...)` from Python died with "engine pt_emcee does not
# accept td" before sampling. Asking for trans-dim is now enough, as it is
# from Julia.
#
# pt_emcee, not pt, remains the right fixed-dim default: on the repo's own
# astrometry validation set pt is 14-20s faster and gets the answer wrong on
# one of the two systems (HD 159062: e=0.359 against a true 0.11), while
# pt_emcee recovers both. See test/astrometry/menu_HD159062_results.txt and
# menu_HD4747_results.txt. pt is also silent when it fails -- no swap
# acceptance, no R-hat -- whereas pt_emcee says when it is struggling. The
# trans-dim counterpart is transdim_pt_emcee for the same reasons; pt's
# coordinate-wise slice explorer has the same axis-aligned limitation there,
# with birth/death moves layered on top.
DEFAULT = PTEmcee()

__all__ = ["Engine", "PT", "PTHMC", "PTWhitening", "PTEmcee",
           "Nested", "NestedINS", "NestedDynamic", "MoMS", "Daedalus", "RJMCMC",
           "TransdimPTEmcee", "NUTS", "MAP", "SMC", "Ensemble", "ESS", "PA", "OFTI",
           "DEFAULT"]
