# Stagnation detection and staged acceleration/fallback for `VUMPS`.
#
# When `VUMPS` stops making meaningful progress on the Galerkin error over a rolling window,
# it can escalate cleanly through up to two low-overhead stages (controlled by the `stagnation`
# keyword of `VUMPS` and `MPSKIT_VUMPS_STAGNATION=auto|off`):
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
    remaining = max(alg.maxiter - iter_used, 0)
    if remaining == 0
        return mps, envs, AlgorithmInfo(;
            converged = false, galerkin = ϵ_vumps, numiter = iter_used,
            stagnated = true, stagnation_stage = prev_stages
        )
    end

    # Use conservative `tol` for gradient norm (galerkin and gradient norm are within ~O(1) factor
    # of each other near convergence, verified on frustrated cylinder models).
    gradtol = alg.tol
    method_verbosity = max(alg.verbosity - 2, 0)
    ls = OptimKit.HagerZhangLineSearch(;
        verbosity = max(method_verbosity - 2, 0),
        maxiter = cfg.lbfgs_max_ls,
        maxfg = cfg.lbfgs_maxfg,
    )
    method = OptimKit.LBFGS(
        cfg.lbfgs_m; maxiter = remaining, gradtol, verbosity = method_verbosity, linesearch = ls
    )
    st = environment_storage(envs)
    preserve_disk = alg.disk_environments || alg.sequential ||
        st isa Union{DiskStorage, HostEnvStorage}
    gg_alg = GradientGrassmann(; method, backend = alg.backend, disk_environments = preserve_disk)

    if alg.verbosity >= 2
        est_mib = vumps_lbfgs_memory_bytes(mps; m = cfg.lbfgs_m) / (1024^2)
        @info "VUMPS stagnation detected at iter $iter_used (galerkin = $(round(ϵ_vumps; sigdigits = 3))); handing off to GradientGrassmann(LBFGS($(cfg.lbfgs_m))) for $remaining iters (est. memory ≈ $(round(est_mib; digits = 1)) MiB)" _group = :mpskit_convergence
    end

    mps_out, envs_out, gg_info = find_groundstate(mps, operator, gg_alg, envs)

    # Recompute exact Galerkin error at the final point so `info.galerkin` matches VUMPS's contract.
    ϵ_final = try
        calc_galerkin(mps_out, operator, mps_out, envs_out; alg.backend, allocator = scratch.serial)
    finally
        _clear_env_dev_caches!(envs_out)
    end
    total_iter = iter_used + gg_info.numiter
    converged = gg_info.converged || ϵ_final <= alg.tol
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

# Check whether an environment / operator / state pair supports the Stage 2 `GradientGrassmann` hand-off.
# Device-backed states use MPSKit's scalar-indexing-free Grassmann retraction (`GrassmannMPS._grassmann_retract_device`).
@inline _supports_device_grassmann()::Bool = true

@inline function _supports_lbfgs_handoff(mps, operator, which::Symbol)::Bool
    which === :SR || return false
    mps isa InfiniteMPS || return false
    operator isa Union{InfiniteMPOHamiltonian, LazySum{<:InfiniteMPOHamiltonian}} || return false
    if _is_device_storage(TensorKit.storagetype(mps)) && !_supports_device_grassmann()
        return false
    end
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
