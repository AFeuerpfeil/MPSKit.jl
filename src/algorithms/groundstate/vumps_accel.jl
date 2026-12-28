# Stagnation detection, tolerance schedule, and staged acceleration/fallback for `VUMPS`.
#
# `AcceleratedVUMPS` wraps an upstream-shaped `VUMPS` algorithm with:
# - `ToleranceSchedule` (resolved at construction, zero global `Defaults` reads inside step functions)
# - `VUMPSStagnation` (rolling-window detection with optional sequential switch and L-BFGS hand-off)
# - execution/storage/preparation policies (`parallel`, `sequential`, `disk_environments`, `prepare`)
#
# When `VUMPS` stops making meaningful progress on the Galerkin error over a rolling window,
# it can escalate cleanly through up to two low-overhead stages (controlled by the `stagnation`
# keyword of `VUMPS`/`AcceleratedVUMPS` and `MPSKIT_VUMPS_STAGNATION=auto|off`):
#
#   Stage 0 (default): normal parallel `VUMPS` — bit-identical to upstream behavior whenever
#       stagnation is not triggered.
#   Stage 1 (multi-site only, `length(eachsite(mps)) > 1 && !sequential`): switch from parallel
#       simultaneous site updates to sequential site-by-site updates (`sequential = true`).
#       Zero extra device memory beyond a single site update.
#   Stage 2 (`InfiniteMPS` ground-state solves): hand off the remaining iteration budget to
#       `GradientGrassmann(; method = LBFGS(lbfgs_m; ...))`.
#       Extra memory: `2 * lbfgs_m` tangent vectors of size `AC` (plus `g`, `gprev`, `ηprev`, `Pg`),
#       all freed when `GradientGrassmann` returns.

"""
    ToleranceSchedule(; kwargs...)

Subproblem tolerance floor schedule for [`AcceleratedVUMPS`](@ref), resolved at construction
time (from `MPSKIT_VUMPS_TOL_SCHEDULE` / `Defaults.vumps_tol_schedule[]`) so no global
configuration reads occur inside solver step functions.

# Fields

$(TYPEDFIELDS)
"""
@kwdef struct ToleranceSchedule
    "enable coarse-transient subproblem tolerance floors (`:auto` vs `:legacy`)"
    enabled::Bool = true
    "skip the redundant initial `recalculate!` when `VUMPS` constructs fresh environments internally"
    skip_initial_recalculate::Bool = true
    "global error threshold above which gauge tolerance floor applies"
    gauge_cutoff::Float64 = 1.0e-2
    "factor on `g_global` for gauge tolerance floor"
    gauge_factor::Float64 = 1.0e-4
    "upper cap on gauge tolerance floor"
    gauge_cap::Float64 = 1.0e-6
    "global error threshold above which eigensolver tolerance floor applies"
    eigs_cutoff::Float64 = 1.0e-2
    "factor on `g_global` for eigensolver tolerance floor"
    eigs_factor::Float64 = 1.0e-2
    "upper cap on eigensolver tolerance floor"
    eigs_cap::Float64 = 1.0e-4
    "global error threshold above which environment tolerance floor applies"
    envs_cutoff::Float64 = 1.0e-2
    "factor on `g_global` for environment tolerance floor"
    envs_factor::Float64 = 1.0e-2
    "upper cap on environment tolerance floor"
    envs_cap::Float64 = 1.0e-4

    function ToleranceSchedule(
            enabled::Bool, skip_initial_recalculate::Bool,
            gauge_cutoff::Float64, gauge_factor::Float64, gauge_cap::Float64,
            eigs_cutoff::Float64, eigs_factor::Float64, eigs_cap::Float64,
            envs_cutoff::Float64, envs_factor::Float64, envs_cap::Float64,
        )
        (gauge_cutoff >= 0 && gauge_factor >= 0 && gauge_cap >= 0) ||
            throw(ArgumentError("gauge schedule parameters must be non-negative"))
        (eigs_cutoff >= 0 && eigs_factor >= 0 && eigs_cap >= 0) ||
            throw(ArgumentError("eigs schedule parameters must be non-negative"))
        (envs_cutoff >= 0 && envs_factor >= 0 && envs_cap >= 0) ||
            throw(ArgumentError("envs schedule parameters must be non-negative"))
        return new(
            enabled, skip_initial_recalculate,
            gauge_cutoff, gauge_factor, gauge_cap,
            eigs_cutoff, eigs_factor, eigs_cap,
            envs_cutoff, envs_factor, envs_cap,
        )
    end
end

"""
    resolve_tolerance_schedule(setting) -> ToleranceSchedule

Normalize the `tol_schedule` / `vumps_tol_schedule` keyword argument of [`AcceleratedVUMPS`](@ref):
- `:auto` or `nothing`: resolve `Defaults.vumps_tol_schedule_mode()` (`:auto` or `:legacy`).
- `:legacy`, `:off`, or `false`: disabled `ToleranceSchedule(; enabled = false, skip_initial_recalculate = false)`.
- `true`: enabled default `ToleranceSchedule()`.
- `ToleranceSchedule`: returned as-is.
"""
function resolve_tolerance_schedule(setting)::ToleranceSchedule
    setting isa ToleranceSchedule && return setting
    setting === true && return ToleranceSchedule()
    (setting === false || setting === :legacy || setting === :off) &&
        return ToleranceSchedule(; enabled = false, skip_initial_recalculate = false)
    if setting === :auto || setting === nothing
        mode = Defaults.vumps_tol_schedule_mode()
        return mode === :auto ? ToleranceSchedule() :
            ToleranceSchedule(; enabled = false, skip_initial_recalculate = false)
    end
    throw(
        ArgumentError(
            "invalid `tol_schedule` setting $(repr(setting)), expected `:auto`, `:legacy`, `:off`, `Bool`, or `ToleranceSchedule`"
        )
    )
end

@inline function _vumps_gauge_tol_floor(
        sched::ToleranceSchedule, g_global::Real, ::Type{T}
    )::Float64 where {T <: Number}
    prec_floor = real(T) === Float64 ? 0.0 : Defaults.default_tol_min(T)
    sched.enabled || return prec_floor
    g = Float64(g_global)
    (isfinite(g) && g > 0) || return prec_floor
    # Keep exact legacy behavior once `g < gauge_cutoff` (tail), matching `eigs` and `envs`:
    # only avoid over-solving in the coarse transient (`g >= gauge_cutoff`).
    g >= sched.gauge_cutoff || return prec_floor
    tol_min = Defaults.default_tol_min(T)
    return max(prec_floor, clamp(sched.gauge_factor * g, tol_min, max(tol_min, sched.gauge_cap)))
end

@inline function _vumps_eigs_tol_floor(
        sched::ToleranceSchedule, g_global::Real, ::Type{T}
    )::Float64 where {T <: Number}
    prec_floor = real(T) === Float64 ? 0.0 : Defaults.default_tol_min(T)
    sched.enabled || return prec_floor
    g = Float64(g_global)
    (isfinite(g) && g > 0) || return prec_floor
    # E5a showed aggressive loosening (eigs=1e-1) worsens the tail on frustrated YC4.
    # Keep exact legacy behavior once `g < eigs_cutoff` (tail), and only avoid over-solving in
    # the very coarse transient (`g >= eigs_cutoff`).
    g >= sched.eigs_cutoff || return prec_floor
    tol_min = Defaults.default_tol_min(T)
    return max(prec_floor, clamp(sched.eigs_factor * g, tol_min, max(tol_min, sched.eigs_cap)))
end

@inline function _vumps_envs_tol_floor(
        sched::ToleranceSchedule, g_global::Real, ::Type{T}
    )::Float64 where {T <: Number}
    prec_floor = real(T) === Float64 ? 0.0 : Defaults.default_tol_min(T)
    sched.enabled || return prec_floor
    g = Float64(g_global)
    (isfinite(g) && g > 0) || return prec_floor
    g >= sched.envs_cutoff || return prec_floor
    tol_min = Defaults.default_tol_min(T)
    return max(prec_floor, clamp(sched.envs_factor * g, tol_min, max(tol_min, sched.envs_cap)))
end

# 2-arg convenience wrappers for tests inspecting `Defaults.vumps_tol_schedule_mode()`.
@inline _vumps_gauge_tol_floor(g_global::Real, ::Type{T}) where {T <: Number} =
    _vumps_gauge_tol_floor(resolve_tolerance_schedule(:auto), g_global, T)
@inline _vumps_eigs_tol_floor(g_global::Real, ::Type{T}) where {T <: Number} =
    _vumps_eigs_tol_floor(resolve_tolerance_schedule(:auto), g_global, T)
@inline _vumps_envs_tol_floor(g_global::Real, ::Type{T}) where {T <: Number} =
    _vumps_envs_tol_floor(resolve_tolerance_schedule(:auto), g_global, T)

"""
    VUMPSStagnation(; kwargs...)

Configuration for automatic stagnation detection and staged acceleration in [`VUMPS`](@ref).

When `enabled = true` (default via `MPSKIT_VUMPS_STAGNATION=auto`), [`VUMPS`](@ref) tracks the
best Galerkin error seen in the current stage. If the error fails to decrease by at least a factor
of `factor` (i.e. `ϵ_best_recent > factor * ϵ_ref`) over `window` consecutive iterations, the
solver escalates:

1. **Sequential fallback** (`enable_sequential = false` by default; opt-in for multi-site unit
   cells when starting with `sequential = false`): switches to site-by-site updates with regauging
   and environment recalculation after each site. Adds zero persistent memory, at ~2–3× cost per
   iteration.
2. **Grassmann L-BFGS hand-off** (`enable_lbfgs = true`, `find_groundstate` on `InfiniteMPS`):
   transfers the remaining iteration budget to [`GradientGrassmann`](@ref) using
   `OptimKit.LBFGS(lbfgs_m; ...)`. Uses `2 * lbfgs_m` tangent vectors of size `AC` (plus 4
   working tangents), freed on exit.

# Keyword Arguments

- `window::Int = 5`: consecutive iterations without sufficient improvement before escalating.
- `factor::Float64 = 0.7`: required multiplicative drop (`ϵ < factor * ϵ_ref`) to reset the stall counter.
- `min_iter::Int = 8`: do not trigger stagnation detection before this iteration index.
- `enable_sequential::Bool = false`: allow Stage 1 (parallel → sequential site updates; opt-in).
- `enable_lbfgs::Bool = true`: allow Stage 2 (hand-off to `GradientGrassmann(; method = LBFGS(lbfgs_m))`).
- `lbfgs_m::Int = 4`: L-BFGS history size for Stage 2 (`(2m + 4) * sizeof(AC)` working memory).
- `lbfgs_max_ls::Int = 10`: maximum line-search iterations per L-BFGS step.
- `lbfgs_maxfg::Int = 20`: maximum function/gradient evaluations per L-BFGS line search.
- `enabled::Bool = true`: master switch; `false` disables detection and leaves `VUMPS` bit-identical.
"""
@kwdef struct VUMPSStagnation
    window::Int = 5
    factor::Float64 = 0.7
    min_iter::Int = 8
    enable_sequential::Bool = false
    enable_lbfgs::Bool = true
    lbfgs_m::Int = 4
    lbfgs_max_ls::Int = 10
    lbfgs_maxfg::Int = 20
    enabled::Bool = true

    function VUMPSStagnation(
            window::Int, factor::Float64, min_iter::Int,
            enable_sequential::Bool, enable_lbfgs::Bool,
            lbfgs_m::Int, lbfgs_max_ls::Int, lbfgs_maxfg::Int,
            enabled::Bool
        )
        window >= 1 || throw(ArgumentError("`window` must be >= 1, got $window"))
        (0.0 < factor <= 1.0) ||
            throw(ArgumentError("`factor` must be in (0, 1], got $factor"))
        min_iter >= 0 || throw(ArgumentError("`min_iter` must be >= 0, got $min_iter"))
        lbfgs_m >= 1 || throw(ArgumentError("`lbfgs_m` must be >= 1, got $lbfgs_m"))
        lbfgs_max_ls >= 1 || throw(ArgumentError("`lbfgs_max_ls` must be >= 1, got $lbfgs_max_ls"))
        lbfgs_maxfg >= 1 || throw(ArgumentError("`lbfgs_maxfg` must be >= 1, got $lbfgs_maxfg"))
        return new(
            window, factor, min_iter, enable_sequential, enable_lbfgs,
            lbfgs_m, lbfgs_max_ls, lbfgs_maxfg, enabled
        )
    end
end

"""
    resolve_vumps_stagnation(setting) -> VUMPSStagnation

Normalize the `stagnation` keyword argument of [`VUMPS`](@ref):
- `:auto` or `nothing`: read `ENV["MPSKIT_VUMPS_STAGNATION"]` (`"auto"` default, or `"off"`).
- `:off` or `false`: disabled `VUMPSStagnation(; enabled = false)`.
- `true`: enabled default `VUMPSStagnation()`.
- `VUMPSStagnation`: returned as-is.
"""
function resolve_vumps_stagnation(setting)::VUMPSStagnation
    setting isa VUMPSStagnation && return setting
    setting === true && return VUMPSStagnation()
    setting === false && return VUMPSStagnation(; enabled = false)
    if setting === :off
        return VUMPSStagnation(; enabled = false)
    elseif setting === :auto || setting === nothing
        ov = Defaults._current_config_override(:vumps_stagnation)
        if ov !== nothing
            return ov === :auto ? VUMPSStagnation() : VUMPSStagnation(; enabled = false)
        end
        env = lowercase(strip(get(ENV, "MPSKIT_VUMPS_STAGNATION", "auto")))
        if isempty(env) || env in ("auto", "on", "true", "1")
            return VUMPSStagnation()
        elseif env in ("off", "false", "0")
            return VUMPSStagnation(; enabled = false)
        else
            throw(
                ArgumentError(
                    "invalid `MPSKIT_VUMPS_STAGNATION` value $(repr(env)), expected `auto` or `off`"
                )
            )
        end
    end
    throw(
        ArgumentError(
            "invalid `stagnation` setting $(repr(setting)), expected `:auto`, `:off`, `Bool`, or `VUMPSStagnation`"
        )
    )
end

# Mutable tracker holding only a few scalars (O(1) memory, zero tensor references).
mutable struct _VUMPSStagnationTracker
    best_ϵ::Float64
    ref_ϵ::Float64
    stall_count::Int
    stage::Symbol # :parallel | :sequential | :lbfgs
    last_trigger_iter::Int
    function _VUMPSStagnationTracker(initial_ϵ::Real, initial_stage::Symbol)
        e = Float64(initial_ϵ)
        return new(e, e, 0, initial_stage, 0)
    end
end

@inline function _vumps_reset_tracker!(tr::_VUMPSStagnationTracker, ϵ::Real, stage::Symbol, iter::Int)
    e = Float64(ϵ)
    tr.best_ϵ = e
    tr.ref_ϵ = e
    tr.stall_count = 0
    tr.stage = stage
    tr.last_trigger_iter = iter
    return tr
end

# Record iteration error `ϵ` and return `true` if stagnation threshold is reached.
# Non-finite errors do not count as progress and increment the stall counter.
function _vumps_observe_error!(
        tr::_VUMPSStagnationTracker, cfg::VUMPSStagnation, iter::Int, ϵ::Real
    )::Bool
    cfg.enabled || return false
    e = Float64(ϵ)
    if isfinite(e) && e < tr.best_ϵ
        tr.best_ϵ = e
    end
    # Wait until `min_iter` before counting stalls, keeping `ref_ϵ` anchored at the best so far.
    if iter < cfg.min_iter
        if isfinite(e) && e < tr.ref_ϵ
            tr.ref_ϵ = e
        end
        tr.stall_count = 0
        return false
    end
    if isfinite(e) && isfinite(tr.ref_ϵ) && e < cfg.factor * tr.ref_ϵ
        tr.ref_ϵ = tr.best_ϵ
        tr.stall_count = 0
        return false
    end
    tr.stall_count += 1
    return tr.stall_count >= cfg.window
end

# Estimate resident bytes of one `AC` vector across the unit cell (for logging/diagnostics).
# Reuses `_tensor_storage_bytes` defined in `src/algorithms/derivatives/mpo_derivatives.jl`.
function _vumps_ac_bytes(mps)::Int
    total = 0
    ACs = mps isa Multiline ? eachcol(mps.AC) : mps.AC
    for ac in ACs
        total += _tensor_storage_bytes(ac)
    end
    return total
end

# Estimate resident bytes of one `InfiniteMPS` state (`AL`, `AR`, `AC`, `C`) across the unit cell.
function _vumps_state_bytes(mps)::Int
    total = 0
    for fld in (:AL, :AR, :AC, :C)
        hasproperty(mps, fld) || continue
        arr = getproperty(mps, fld)
        tensors = mps isa Multiline ? eachcol(arr) : arr
        for t in tensors
            total += _tensor_storage_bytes(t)
        end
    end
    return total
end

# Run the Stage 2 `GradientGrassmann(; method = LBFGS(...))` hand-off using the remaining
# iteration budget. Returns `(mps, envs, info)` matching `VUMPS`'s return contract.
function _vumps_lbfgs_handoff(
        mps, operator, envs, alg, cfg::VUMPSStagnation,
        iter_used::Int, ϵ_vumps::Float64, scratch, prev_stages::Symbol
    )
    st = environment_storage(envs)
    base = _vumps_base(alg)
    preserve_disk = _vumps_disk_environments(alg) || _vumps_sequential(alg) ||
        st isa Union{DiskStorage, HostEnvStorage}
    remaining = max(base.maxiter - iter_used, 0)
    if remaining == 0
        return mps, envs, AlgorithmInfo(;
            converged = false, galerkin = ϵ_vumps, numiter = iter_used,
            stagnated = true, stagnation_stage = prev_stages
        )
    end

    # Use conservative `tol` for gradient norm (galerkin and gradient norm are within ~O(1) factor
    # of each other near convergence, verified on frustrated cylinder models).
    gradtol = base.tol
    method_verbosity = max(base.verbosity - 2, 0)
    ls = OptimKit.HagerZhangLineSearch(;
        verbosity = max(method_verbosity - 2, 0),
        maxiter = cfg.lbfgs_max_ls,
        maxfg = cfg.lbfgs_maxfg,
    )
    method = OptimKit.LBFGS(
        cfg.lbfgs_m; maxiter = remaining, gradtol, verbosity = method_verbosity, linesearch = ls
    )
    gg_alg = GradientGrassmann(; method, backend = base.backend, disk_environments = preserve_disk)

    if base.verbosity >= 2
        est_mib = vumps_lbfgs_memory_bytes(mps; m = cfg.lbfgs_m) / (1024^2)
        @info "VUMPS stagnation detected at iter $iter_used (galerkin = $(round(ϵ_vumps; sigdigits = 3))); handing off to GradientGrassmann(LBFGS($(cfg.lbfgs_m))) for $remaining iters (est. memory ≈ $(round(est_mib; digits = 1)) MiB)" _group = :mpskit_convergence
    end

    _release_vumps_device_caches!(envs, scratch)
    mps_out, envs_out, gg_info = find_groundstate(mps, operator, gg_alg, envs)

    # Recompute exact Galerkin error at the final point so `info.galerkin` matches VUMPS's contract.
    ϵ_final = try
        calc_galerkin(mps_out, operator, mps_out, envs_out; base.backend, allocator = scratch.serial)
    finally
        _clear_env_dev_caches!(envs_out)
    end
    total_iter = iter_used + gg_info.numiter
    converged = gg_info.converged || ϵ_final <= base.tol
    return mps_out, envs_out, AlgorithmInfo(;
        converged,
        galerkin = Float64(ϵ_final),
        gradientnorm = Float64(gg_info.gradientnorm),
        numiter = total_iter,
        stagnated = true,
        stagnation_stage = :lbfgs,
        vumps_iter = iter_used,
        lbfgs_iter = gg_info.numiter,
    )
end

# Device-backed states use MPSKit's scalar-indexing-free Grassmann retraction
# (`GrassmannMPS._grassmann_retract_device`), so Stage 2 L-BFGS hand-off is supported on both host and device.
@inline function _supports_lbfgs_handoff(mps, operator, which::Symbol)::Bool
    which === :SR || return false
    mps isa InfiniteMPS || return false
    operator isa Union{InfiniteMPOHamiltonian, LazySum{<:InfiniteMPOHamiltonian}} || return false
    return true
end

# Also provide `vumps_lbfgs_memory_bytes(mps; m = 4)` for users estimating GPU VRAM overhead.
"""
    vumps_lbfgs_memory_bytes(mps; m::Int = 4) -> Int

Estimate the extra resident memory (in bytes) required by the Stage 2
`GradientGrassmann(LBFGS(m))` hand-off on `mps`:
- `2m` stored `(s, y)` `GrassmannTangent` pairs plus 5 working tangents
  `(g, gprev, ηprev, Pg, ξ)` (each of size `AC`, plus cached `U, S, V` SVD factors on the
  active search direction `η` ≈ `2 * sizeof(AC)`);
- 2 extra `InfiniteMPS` trial/previous states (`xprev`, line-search trial `x`) held alongside
  the current state during `HagerZhangLineSearch`.

Note: on CUDA devices, the observed high-water mark also includes transient un-GC'd device
allocations from repeated `retract`/`transport!`/line-search steps and cuTENSOR/cuSOLVER
workspaces, which are reclaimed on exit (`retained_after_exit ≈ 0`).
"""
function vumps_lbfgs_memory_bytes(mps; m::Int = 4)::Int
    return (2 * m + 7) * _vumps_ac_bytes(mps) + 2 * _vumps_state_bytes(mps)
end

"""
$(TYPEDEF)

Accelerated wrapper around [`VUMPS`](@ref) adding construction-time-resolved
[`ToleranceSchedule`](@ref), staged stagnation detection and escalation ([`VUMPSStagnation`](@ref)),
sequential site updates, environment storage control, and operator-preparation policy.

In this fork, calling `VUMPS(; kwargs...)` with the default `preset = :fork` returns an
`AcceleratedVUMPS` instance. Pass `VUMPS(; preset = :upstream, ...)` (or construct `VUMPS`
positionally) for a plain unaccelerated `VUMPS` algorithm.

# Environments in `DiskStorage`

The environments of all sites are in use at once, both when the sites are updated in parallel
(`sequential = false`, the default) and when only the eigensolves run one after the other
(`parallel = false`). Memory-mapped environments only add overhead there, so by default environments
that are passed in as [`DiskStorage`](@ref MPSKit.DiskStorage) are copied once into
[`MemoryStorage`](@ref MPSKit.MemoryStorage) at the start of the algorithm (and a note is logged at
`verbosity ≥ 2`). The environments that were passed in are not modified, and the environments that
are returned are the in-memory ones; note that the caller's `DiskStorage` handle stays alive
alongside the in-memory copy for the duration of the run (up to `2E` resident memory). Set
`disk_environments = true` to keep them on disk. With
`sequential = true` the storage is always kept, since only one site is in use at a time. Since
`environments` constructs `DiskStorage` by default, environments that you create yourself are
affected by this; the default environments that `VUMPS` creates itself are in `MemoryStorage`,
unless `sequential = true`, where they are in the default storage of `environments`.

# Fields

$(TYPEDFIELDS)

# See also

[`VUMPS`](@ref), [`VUMPSStagnation`](@ref), [`ToleranceSchedule`](@ref), [`find_groundstate`](@ref), [`leading_boundary`](@ref)
"""
struct AcceleratedVUMPS{A <: VUMPS, S, T} <: AbstractVUMPS
    "underlying [`VUMPS`](@ref) algorithm"
    alg::A

    "stagnation detection and staged acceleration policy"
    stagnation::S

    "subproblem tolerance schedule resolved at construction"
    tol_schedule::T

    "run the `AC` and `C` fixed-point (eigensolver) steps of each site in parallel"
    parallel::Bool

    "update the sites one at a time, regauging the MPS and recalculating the environments after each site"
    sequential::Bool

    "keep user-supplied environments in `DiskStorage` even though all sites are used at once, see the docstring"
    disk_environments::Bool

    "operator-preparation policy (`:auto`, `:never`, or `:always`), defaulting to [`Defaults.prepare`](@ref)"
    prepare::Symbol

    function AcceleratedVUMPS(
            alg::A;
            stagnation = :auto,
            tol_schedule = :auto,
            vumps_tol_schedule = nothing,
            parallel = true,
            sequential = false,
            disk_environments = false,
            prepare = Defaults.prepare_mode(),
        ) where {A <: VUMPS}
        prepare_sym = Symbol(prepare)
        Defaults._parse_prepare_mode(prepare_sym, "prepare")
        stag = resolve_vumps_stagnation(stagnation)
        sched_arg = if vumps_tol_schedule === nothing
            tol_schedule
        elseif tol_schedule === :auto
            vumps_tol_schedule
        elseif vumps_tol_schedule == tol_schedule
            tol_schedule
        else
            throw(ArgumentError("conflicting `tol_schedule` and `vumps_tol_schedule` keywords"))
        end
        sched = resolve_tolerance_schedule(sched_arg)
        return new{A, typeof(stag), typeof(sched)}(
            alg, stag, sched, parallel, sequential, disk_environments, prepare_sym
        )
    end
end

function AcceleratedVUMPS(;
        tol = Defaults.tol,
        maxiter = Defaults.maxiter,
        miniter = 1,
        verbosity = Defaults.verbosity,
        alg_gauge = Defaults.alg_gauge(),
        alg_eigsolve = Defaults.alg_eigsolve(),
        alg_environments = Defaults.alg_environments(),
        finalize = Defaults._finalize,
        backend = Defaults.backend(),
        stagnation = :auto,
        tol_schedule = :auto,
        vumps_tol_schedule = nothing,
        parallel = true,
        sequential = false,
        disk_environments = false,
        prepare = Defaults.prepare_mode(),
    )
    base = VUMPS(
        tol, maxiter, miniter, verbosity,
        alg_gauge, alg_eigsolve, alg_environments, finalize, backend,
    )
    return AcceleratedVUMPS(
        base;
        stagnation, tol_schedule, vumps_tol_schedule,
        parallel, sequential, disk_environments, prepare,
    )
end

function VUMPS(;
        tol = Defaults.tol,
        maxiter = Defaults.maxiter,
        miniter = 1,
        verbosity = Defaults.verbosity,
        alg_gauge = Defaults.alg_gauge(),
        alg_eigsolve = Defaults.alg_eigsolve(),
        alg_environments = Defaults.alg_environments(),
        finalize = Defaults._finalize,
        backend = Defaults.backend(),
        preset::Symbol = :fork,
        parallel = true,
        sequential = false,
        disk_environments = false,
        prepare::Union{Nothing, Symbol} = nothing,
        stagnation = :auto,
        tol_schedule = :auto,
        vumps_tol_schedule = nothing,
    )
    base = VUMPS(
        tol, maxiter, miniter, verbosity,
        alg_gauge, alg_eigsolve, alg_environments, finalize, backend,
    )
    if preset === :upstream
        if !parallel || sequential || disk_environments || prepare !== nothing ||
                stagnation !== :auto || tol_schedule !== :auto || vumps_tol_schedule !== nothing
            throw(
                ArgumentError(
                    "`preset = :upstream` returns a plain `VUMPS` without acceleration options; " *
                    "use `AcceleratedVUMPS` or `preset = :fork` to set acceleration/storage keywords"
                )
            )
        end
        return base
    elseif preset === :fork
        eff_prepare = prepare === nothing ? Defaults.prepare_mode() : prepare
        return AcceleratedVUMPS(
            base;
            stagnation, tol_schedule, vumps_tol_schedule,
            parallel, sequential, disk_environments, prepare = eff_prepare,
        )
    else
        throw(ArgumentError("invalid `VUMPS` `preset` $(repr(preset)), expected `:fork` or `:upstream`"))
    end
end

Base.propertynames(alg::AcceleratedVUMPS) = (fieldnames(AcceleratedVUMPS)..., fieldnames(VUMPS)...)

@inline function Base.getproperty(alg::AcceleratedVUMPS, name::Symbol)
    if name === :alg
        return getfield(alg, :alg)
    elseif name === :stagnation
        return getfield(alg, :stagnation)
    elseif name === :tol_schedule
        return getfield(alg, :tol_schedule)
    elseif name === :parallel
        return getfield(alg, :parallel)
    elseif name === :sequential
        return getfield(alg, :sequential)
    elseif name === :disk_environments
        return getfield(alg, :disk_environments)
    elseif name === :prepare
        return getfield(alg, :prepare)
    else
        return getproperty(getfield(alg, :alg), name)
    end
end

function Accessors.ConstructionBase.setproperties(alg::AcceleratedVUMPS, patch::NamedTuple)
    vumps_names = fieldnames(VUMPS)
    accel_names = (:stagnation, :tol_schedule, :parallel, :sequential, :disk_environments, :prepare)
    if haskey(patch, :alg)
        length(patch) == 1 || throw(
            ArgumentError("Cannot patch `:alg` alongside other fields in `setproperties(::AcceleratedVUMPS, ...)`")
        )
        return AcceleratedVUMPS(
            patch.alg;
            stagnation = getfield(alg, :stagnation),
            tol_schedule = getfield(alg, :tol_schedule),
            parallel = getfield(alg, :parallel),
            sequential = getfield(alg, :sequential),
            disk_environments = getfield(alg, :disk_environments),
            prepare = getfield(alg, :prepare),
        )
    end
    vumps_keys = Symbol[]
    vumps_vals = Any[]
    accel_keys = Symbol[]
    accel_vals = Any[]
    for (k, v) in pairs(patch)
        if k in vumps_names
            push!(vumps_keys, k)
            push!(vumps_vals, v)
        elseif k in accel_names
            push!(accel_keys, k)
            push!(accel_vals, v)
        else
            throw(ArgumentError("AcceleratedVUMPS has no property `$k`"))
        end
    end
    base = isempty(vumps_keys) ? getfield(alg, :alg) :
        Accessors.ConstructionBase.setproperties(
            getfield(alg, :alg), NamedTuple{Tuple(vumps_keys)}(Tuple(vumps_vals))
        )
    accel_nt = NamedTuple{Tuple(accel_keys)}(Tuple(accel_vals))
    return AcceleratedVUMPS(
        base;
        stagnation = get(accel_nt, :stagnation, getfield(alg, :stagnation)),
        tol_schedule = get(accel_nt, :tol_schedule, getfield(alg, :tol_schedule)),
        parallel = get(accel_nt, :parallel, getfield(alg, :parallel)),
        sequential = get(accel_nt, :sequential, getfield(alg, :sequential)),
        disk_environments = get(accel_nt, :disk_environments, getfield(alg, :disk_environments)),
        prepare = get(accel_nt, :prepare, getfield(alg, :prepare)),
    )
end

function Base.show(io::IO, ::MIME"text/plain", alg::AcceleratedVUMPS)
    if get(io, :compact, false)
        print(io, typeof(alg), "(...)")
        return nothing
    end
    println(io, typeof(alg), ":")
    iocompact = IOContext(io, :compact => true)
    base = getfield(alg, :alg)
    for f in fieldnames(VUMPS)
        println(iocompact, " * ", f, ": ", getfield(base, f))
    end
    for f in (:parallel, :sequential, :disk_environments, :prepare, :stagnation, :tol_schedule)
        println(iocompact, " * ", f, ": ", getfield(alg, f))
    end
    return nothing
end

IterativeLoggers.IterLog(alg::AcceleratedVUMPS) = IterLog(getfield(alg, :alg))

@inline _vumps_base(alg::AcceleratedVUMPS) = getfield(alg, :alg)
@inline _vumps_parallel(alg::AcceleratedVUMPS)::Bool = getfield(alg, :parallel)
@inline _vumps_sequential(alg::AcceleratedVUMPS)::Bool = getfield(alg, :sequential)
@inline _vumps_can_sequential(::AcceleratedVUMPS)::Bool = true
@inline _vumps_disk_environments(alg::AcceleratedVUMPS)::Bool = getfield(alg, :disk_environments)
@inline _vumps_prepare(alg::AcceleratedVUMPS)::Symbol = getfield(alg, :prepare)
@inline _vumps_skip_initial_recalculate(alg::AcceleratedVUMPS)::Bool =
    getfield(alg, :tol_schedule).skip_initial_recalculate
@inline _vumps_tol_min_floor(::AcceleratedVUMPS, ::Type{T}) where {T <: Number} =
    real(T) === Float64 ? 0.0 : Defaults.default_tol_min(T)
@inline _vumps_gauge_tol_floor(alg::AcceleratedVUMPS, g_global::Real, ::Type{T}) where {T <: Number} =
    _vumps_gauge_tol_floor(getfield(alg, :tol_schedule), g_global, T)
@inline _vumps_eigs_tol_floor(alg::AcceleratedVUMPS, g_global::Real, ::Type{T}) where {T <: Number} =
    _vumps_eigs_tol_floor(getfield(alg, :tol_schedule), g_global, T)
@inline _vumps_envs_tol_floor(alg::AcceleratedVUMPS, g_global::Real, ::Type{T}) where {T <: Number} =
    _vumps_envs_tol_floor(getfield(alg, :tol_schedule), g_global, T)

# Update the sites one by one, regauging the MPS and recalculating the environments
# after each site before moving on to the next one.
function sequential_step!(it::IterativeSolver{<:AcceleratedVUMPS}, state)
    timeroutput = state.timeroutput
    mps, envs = state.mps, state.envs
    for site in eachsite(mps)
        substate = VUMPSState(
            mps, state.operator, envs, state.iter, state.ϵ, state.which, timeroutput,
            state.scratch, true
        )
        ACs = @timeit timeroutput "localupdate" localupdate_step!(
            it, substate; sites = (site,)
        )
        mps = @timeit timeroutput "gauge" gauge_step!(it, substate, ACs)
        envs = @timeit timeroutput "envs" envs_step!(it, substate, mps)
    end
    return mps, envs
end

# Isolate the cold-path L-BFGS stagnation escalation behind a non-specialized
# `Base.inferencebarrier` so Julia's type inference does not eagerly pull
# `GradientGrassmann` + `OptimKit` into every `AcceleratedVUMPS` / `leading_boundary`
# specialization (especially `MultilineMPS`, where `_supports_lbfgs_handoff` is runtime `false`).
@noinline function _vumps_lbfgs_handoff_barrier(
        @nospecialize(mps), @nospecialize(operator), @nospecialize(envs),
        @nospecialize(alg), stag_cfg, iter, ϵ, @nospecialize(scratch), stage
    )
    return Base.inferencebarrier(_vumps_lbfgs_handoff)(
        mps, operator, envs, alg, stag_cfg, iter, ϵ, scratch, stage
    )
end

@noinline function _vumps_run_loop(
        it, alg::AcceleratedVUMPS, log, timeroutput, scratch,
        stag_cfg::VUMPSStagnation, initial_stage::Symbol,
        tracker::_VUMPSStagnationTracker,
        can_sequential::Bool, can_lbfgs::Bool,
        mps0, operator, envs0, ϵ0,
    )
    base = getfield(alg, :alg)
    @log_initialization loginit!(log, ϵ0, vumps_objective(mps0, operator, envs0))

    while true
        next = iterate(it, it.state)
        isnothing(next) && break
        (cur_mps, cur_envs, cur_ϵ), _ = next
        if cur_ϵ ≤ base.tol && it.iter ≥ base.miniter
            @info TimerReport(timeroutput) _group = :mpskit_timing
            @log_convergence logfinish!(log, it.iter, cur_ϵ, vumps_objective(cur_mps, operator, cur_envs))
            if tracker.stage !== initial_stage
                return cur_mps, cur_envs, AlgorithmInfo(;
                    converged = true, galerkin = cur_ϵ, numiter = it.iter,
                    stagnated = true, stagnation_stage = tracker.stage,
                )
            end
            return cur_mps, cur_envs, AlgorithmInfo(; converged = true, galerkin = cur_ϵ, numiter = it.iter)
        end
        if it.iter ≥ base.maxiter
            @info TimerReport(timeroutput) _group = :mpskit_timing
            @log_nonconvergence logcancel!(log, it.iter, cur_ϵ, vumps_objective(cur_mps, operator, cur_envs))
            if tracker.stage !== initial_stage
                return cur_mps, cur_envs, AlgorithmInfo(;
                    converged = false, galerkin = cur_ϵ, numiter = it.iter,
                    stagnated = true, stagnation_stage = tracker.stage,
                )
            end
            return cur_mps, cur_envs, AlgorithmInfo(; converged = false, galerkin = cur_ϵ, numiter = it.iter)
        end
        if stag_cfg.enabled && _vumps_observe_error!(tracker, stag_cfg, it.iter, cur_ϵ)
            if tracker.stage === :parallel && can_sequential
                @log_iteration logiter!(log, it.iter, cur_ϵ, vumps_objective(cur_mps, operator, cur_envs))
                base.verbosity >= 2 && @info "VUMPS stagnation detected at iter $(it.iter) (galerkin = $(round(cur_ϵ; sigdigits = 3))); switching from parallel to sequential site updates" _group = :mpskit_convergence
                st = it.state
                it.state = VUMPSState(
                    st.mps, st.operator, st.envs, st.iter, st.ϵ, st.which,
                    st.timeroutput, st.scratch, true
                )
                _vumps_reset_tracker!(tracker, cur_ϵ, :sequential, it.iter)
                continue
            elseif can_lbfgs && it.iter ≥ base.miniter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                return _vumps_lbfgs_handoff_barrier(
                    cur_mps, operator, cur_envs, alg, stag_cfg, it.iter, Float64(cur_ϵ), scratch, tracker.stage
                )
            end
        end
        @log_iteration logiter!(log, it.iter, cur_ϵ, vumps_objective(cur_mps, operator, cur_envs))
    end

    # this should never be reached
    return it.state.mps, it.state.envs, it.state.ϵ
end

function _vumps_start_run(
        it, alg::AcceleratedVUMPS, log, timeroutput, scratch, mps, operator, envs, ϵ
    )
    base = getfield(alg, :alg)
    stag_cfg = getfield(alg, :stagnation)
    initial_stage = getfield(alg, :sequential) ? :sequential : :parallel
    tracker = _VUMPSStagnationTracker(ϵ, initial_stage)
    can_sequential = stag_cfg.enable_sequential && !getfield(alg, :sequential) && length(eachsite(mps)) > 1
    can_lbfgs = stag_cfg.enable_lbfgs && _supports_lbfgs_handoff(mps, operator, it.state.which)
    return with_verbosity(; base.verbosity) do
        _vumps_run_loop(
            it, alg, log, timeroutput, scratch,
            stag_cfg, initial_stage, tracker,
            can_sequential, can_lbfgs,
            mps, operator, envs, ϵ,
        )
    end
end
