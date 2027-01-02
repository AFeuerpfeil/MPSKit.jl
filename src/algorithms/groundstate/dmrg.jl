# whether the gauge algorithm truncates the bond (SVD-based) or preserves it (QR-based, a plain
# center-move as in textbook single-site DMRG)
_truncates(::MatrixAlgebraKit.AbstractAlgorithm) = false
_truncates(::MatrixAlgebraKit.TruncatedAlgorithm) = true
_truncates(alg::DMRG3S) = _truncates(alg.alg_gauge)

# a no-truncation `trunc` selects a (bond-preserving) QR gauge, anything else a truncated SVD
_build_inner_gauge(trunc, alg_svd, alg_orth) =
    trunc isa MatrixAlgebraKit.NoTruncation ? alg_orth :
    MatrixAlgebraKit.TruncatedAlgorithm(alg_svd, trunc)

_expands(alg) = false
_expands(::DMRG3S) = true

"""
$(TYPEDEF)

Density Matrix Renormalization Group algorithm for finding the dominant eigenvector.

Each site update is, in order: (1) an optional bond expansion (`alg_expand`), (2) a single-site
eigensolve, and (3) a gauge step (`alg_gauge`). With the defaults (`alg_expand = nothing` and
`alg_gauge = nothing`, a non-truncating QR gauge derived from `trunc = notrunc()`) this is
textbook single-site DMRG, which cannot change the bond dimension. Setting `alg_expand` to a
bond-expansion algorithm (e.g. [`OptimalExpand`](@ref), [`RandExpand`](@ref), [`SketchedExpand`](@ref))
expands the bond with directions orthogonal to the current state ahead of each eigensolve,
recovering Controlled Bond Expansion (CBE) DMRG. Setting `alg_gauge` to a bond-expanding gauge
algorithm (e.g. [`DMRG3S`](@ref)) instead expands the bond as part of the gauge step, after the
eigensolve. Either way, a truncating gauge (see below) is then desirable to cut the enlarged
bond back down.

# Choosing the gauge

By default, `alg_gauge` is built for you from `trunc`/`alg_svd`/`alg_orth`: `trunc =
notrunc()` (the default) gives a QR decomposition (`alg_orth`, [`Householder`](@extref
MatrixAlgebraKit.Householder) by default), any other `trunc` gives a truncated SVD (`alg_svd`
with that `trunc`).

```julia
DMRG()                            # QR gauge, no truncation
DMRG(; trunc = truncdim(50))   # truncated SVD gauge
```

To use a bond-expanding gauge such as [`DMRG3S`](@ref), pass it directly as `alg_gauge`; `trunc`
etc. are still routed through to build the *inner* gauge it wraps, exactly as above:

```julia
DMRG(; alg_gauge = DMRG3S(0.1, ExponentialDecay(0.7)), trunc = truncdim(50))
```

If `alg_gauge` is instead given with its inner gauge already set (e.g. `DMRG3S(0.1, sched,
some_gauge)`), `trunc`/`alg_svd`/`alg_orth` must be left at their defaults — passing both is an
error, since it leaves two conflicting sources for the same setting.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref) and [`approximate`](@ref).
"""
struct DMRG{A, F, E, G, B} <: Algorithm
    "convergence tolerance on the Galerkin error, see [Ground state accuracy](@ref)"
    tol::Float64

    "maximal amount of iterations"
    maxiter::Int

    "minimal amount of iterations"
    miniter::Int

    "setting for how much information is displayed"
    verbosity::Int

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve::A

    "callback function applied after each iteration, of signature `finalize(iter, ψ, H, envs) -> ψ, envs`"
    finalize::F

    "algorithm used to expand the bond ahead of each local update, or `nothing` for none"
    alg_expand::E

    "gauge algorithm applied after each local update: `NoExpand` for a plain gauge step (a QR
    algorithm with no truncation, or a truncated SVD), or an algorithm that additionally expands
    the bond beforehand (e.g. [`DMRG3S`](@ref))"
    alg_gauge::G

    "backend for tensor contractions and index manipulations"
    backend::B

    "operator-preparation policy (`:auto`, `:never`, or `:always`), defaulting to [`Defaults.prepare`](@ref). Applies when building `AC` derivative operators before `fixedpoint`"
    prepare::Symbol

    function DMRG(
            tol, maxiter, miniter, verbosity, alg_eigsolve::A, finalize::F, alg_expand::E,
            alg_gauge::G, backend::B, prepare::Symbol = Defaults.prepare_mode()
        ) where {A, F, E, G, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        Defaults._parse_prepare_mode(prepare, "prepare")
        return new{A, F, E, G, B}(
            tol, maxiter, miniter, verbosity, alg_eigsolve, finalize, alg_expand, alg_gauge,
            backend, prepare
        )
    end
end
function DMRG(;
        tol = Defaults.tol, maxiter = Defaults.maxiter, miniter = 1, alg_eigsolve = (;),
        verbosity = Defaults.verbosity, finalize = Defaults._finalize,
        alg_expand = nothing, alg_gauge = nothing, trunc = nothing,
        alg_svd = Defaults.alg_svd(), alg_orth = Defaults.alg_orth(),
        backend = Defaults.backend(), prepare::Symbol = Defaults.prepare_mode()
    )
    # single-site DMRG defaults to the per-bond adaptive controller (`AdaptiveKrylov`); pass
    # `alg_eigsolve = (; adaptive = false, ...)` to opt out (the splat overrides the default).
    alg_eigsolve′ = alg_eigsolve isa NamedTuple ?
        Defaults.alg_eigsolve(; adaptive = true, alg_eigsolve...) : alg_eigsolve

    if isnothing(alg_gauge) || isnothing(alg_gauge.alg_gauge)
        trunc = something(trunc, notrunc()) # enforce trunc default here
        inner_gauge = _build_inner_gauge(trunc, alg_svd, alg_orth)
        alg_gauge = set_alg_gauge(alg_gauge, inner_gauge)
    else
        isnothing(trunc) || throw(
            ArgumentError(
                "`trunc` was given together with an `alg_gauge` that already carries its own " *
                    "gauge algorithm (e.g. `DMRG3S(noise, schedule, some_gauge)`); set the truncation " *
                    "via one or the other, not both."
            )
        )
    end

    if (!isnothing(alg_expand) || _expands(alg_gauge)) && !_truncates(alg_gauge)
        @warn "DMRG with a bond-expanding `alg_expand` and/or `alg_gauge` but no truncation (`trunc = notrunc()`): the bond dimension will grow unboundedly each sweep."
    end
    return DMRG(
        tol, maxiter, miniter, verbosity, alg_eigsolve′, finalize, alg_expand, alg_gauge,
        backend, prepare
    )
end

function _update_decay_rate(normres::Real, ϵ_local::Real, numops::Integer)
    (ϵ_local > 0 && isfinite(ϵ_local) && isfinite(normres)) || return 0.0
    return clamp((normres / ϵ_local)^(1 / max(1, numops)), 1.0e-3, 0.999)
end

function local_update!(
        site, direction,
        ψ, O, alg::DMRG, envs,
        ϵ_global, ϵ_trunc, decay_rate,
        iter, timeroutput, allocator
    )
    # 1. expand
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    ϵ_local = @timeit timeroutput "expand" @phase :dmrg_expand iter=iter site=site state=ψ envs=envs begin
        galerkin_expand!(
            site, direction, ψ, O, alg.alg_expand, envs; alg.backend, allocator, alg.prepare
        )
    end

    # 2. local update
    tol_floor = real(scalartype(ψ)) === Float64 ? Float64(10 * eps(Float64)) : Float64(100 * eps(real(scalartype(ψ))))
    alg_eigsolve = adapt_solver(
        alg.alg_eigsolve; decay_rate, g_local = ϵ_local, g_global = ϵ_global,
        eps_trunc = ϵ_trunc, tol_floor
    )
    ac_old = ψ.AC[site]
    λ, AC′, info = @timeit timeroutput "AC_eigsolve" @phase :dmrg_ac iter=iter site=site state=ψ envs=envs begin
        H_effective = AC_hamiltonian(site, ψ, O, ψ, envs; alg.prepare, alg.backend, allocator)
        with_prepared(H_effective, envs, ac_old, is_dev) do H_eff
            fixedpoint(H_eff, ac_old, :SR, alg_eigsolve, allocator)
        end
    end
    is_dev && _free_convhist_residual!(info, AC′, ac_old)

    alg_gauge = _update_alg_gauge(alg.alg_gauge, iter, ϵ_global)

    # 3. gauge (`AC′` is freshly owned solver output and unused afterwards)
    ψ, ϵ_trunc = @timeit timeroutput "gauge" gauge!(
        ψ, site, direction, O, envs, AC′, alg_gauge;
        normalize = true, destroy = true, alg.backend, allocator
    )

    # 4. bookkeeping: measured contraction factor per matvec, kept a strict contraction in (0, 1)
    decay_rate = _update_decay_rate(first(info.normres), ϵ_local, info.numops)

    @debug "DMRG local update" site direction numops = info.numops normres = first(info.normres) krylovdim = alg_eigsolve.krylovdim maxiter = alg_eigsolve.maxiter tol = alg_eigsolve.tol decay_rate ϵ_local

    return ψ, ϵ_local, ϵ_trunc, decay_rate
end

"""
    galerkin_expand!(site, direction, ψ, O, alg_expand, envs; backend, allocator) -> ϵ

Return the Galerkin error at `site`, then expand the bond of `site` in `direction` with
`alg_expand` (if any).
"""
function galerkin_expand!(
        site, direction, ψ, O, alg_expand, envs;
        backend, allocator, prepare::Union{Bool, Symbol} = Defaults.prepare_mode()
    )
    # an expansion leaves the halves at `site` stale, so preparing them only pays off without one
    do_prepare, _ = _resolve_prepare_flag(prepare)
    use_prepare = do_prepare && isnothing(alg_expand)
    ϵ = calc_galerkin(site, ψ, O, ψ, envs; prepare = use_prepare, backend, allocator)
    isnothing(alg_expand) || changebond!(site, direction, ψ, O, alg_expand, envs; allocator)
    return ϵ
end
# the single-site derivative is the two-site projection that the expansion forms anyway,
# contracted with the isometry on the other site of the bond
function galerkin_expand!(
        site, direction, ψ, O, alg_expand::OptimalExpand, envs;
        backend, allocator, prepare::Union{Bool, Symbol} = Defaults.prepare_mode()
    )
    bond = direction === Val(:right) ? site : site - 1
    return with_temp_scope(_is_device_storage(TensorKit.storagetype(ψ))) do ts
        AC2 = _track!(ts, AC2_projection(bond, ψ, O, ψ, envs; alg_expand.backend, allocator))
        AC´_raw = nothing
        AC´ = if direction === Val(:right)
            _track!(ts, AC2 * adjoint(_transpose_tail(ψ.AR[site + 1])))
        else
            AC´_raw = _track!(ts, adjoint(ψ.AL[site - 1]) * AC2)
            _track!(ts, _transpose_front(AC´_raw))
        end
        ϵ = _galerkin_complement_norm(AC´, ψ.AL[site]; backend, allocator)
        _free_now!(ts, AC´)
        _free_now!(ts, AC´_raw)
        expand_from_projection!(site, direction, ψ, AC2, alg_expand)
        return ϵ
    end
end

"""
$(TYPEDEF)

Two-site DMRG algorithm for finding the dominant eigenvector.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref) and [`approximate`](@ref).
"""
struct DMRG2{A, G, F, B} <: Algorithm
    "convergence tolerance on the Galerkin error, see [Ground state accuracy](@ref)"
    tol::Float64

    "maximal amount of iterations"
    maxiter::Int

    "minimal amount of iterations"
    miniter::Int

    "setting for how much information is displayed"
    verbosity::Int

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve::A

    "factorization used for the post-update gauge: a truncated SVD (`alg_svd` with `trunc`)"
    alg_gauge::G

    "callback function applied after each iteration, of signature `finalize(iter, ψ, H, envs) -> ψ, envs`"
    finalize::F

    "backend for tensor contractions and index manipulations"
    backend::B

    "operator-preparation policy (`:auto`, `:never`, or `:always`), defaulting to [`Defaults.prepare`](@ref). Applies when building `AC2` derivative operators before `fixedpoint`"
    prepare::Symbol

    function DMRG2(
            tol, maxiter, miniter, verbosity, alg_eigsolve::A, alg_gauge::G, finalize::F,
            backend::B, prepare::Symbol = Defaults.prepare_mode()
        ) where {A, G, F, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        Defaults._parse_prepare_mode(prepare, "prepare")
        return new{A, G, F, B}(
            tol, maxiter, miniter, verbosity, alg_eigsolve, alg_gauge, finalize, backend, prepare
        )
    end
end
# TODO: find better default truncation
function DMRG2(;
        tol = Defaults.tol, maxiter = Defaults.maxiter, miniter = 1,
        verbosity = Defaults.verbosity,
        alg_eigsolve = (;), alg_svd = Defaults.alg_svd(), trunc,
        finalize = Defaults._finalize,
        backend = Defaults.backend(), prepare::Symbol = Defaults.prepare_mode()
    )
    # two-site DMRG defaults to the per-bond adaptive controller (`AdaptiveKrylov`); pass
    # `alg_eigsolve = (; adaptive = false, ...)` to opt out (the splat overrides the default).
    alg_eigsolve′ = alg_eigsolve isa NamedTuple ?
        Defaults.alg_eigsolve(; adaptive = true, alg_eigsolve...) : alg_eigsolve
    # two-site DMRG always truncates the enlarged bond back down, so the gauge is a truncated SVD
    alg_gauge = MatrixAlgebraKit.TruncatedAlgorithm(alg_svd, trunc)
    return DMRG2(tol, maxiter, miniter, verbosity, alg_eigsolve′, alg_gauge, finalize, backend, prepare)
end

function local_update!(
        pos, direction,
        ψ, O, alg::DMRG2, envs,
        ϵ_global, ϵ_trunc, decay_rate,
        iter, timeroutput, allocator
    )
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    Heff = @timeit timeroutput "AC2_hamiltonian" AC2_hamiltonian(
        pos, ψ, O, ψ, envs; alg.prepare, alg.backend, allocator
    )

    kind = direction === Val(:right) ? :ACAR : :ALAC
    ac2 = AC2(ψ, pos; kind)
    solve_step = () -> with_prepared(Heff, envs, ac2, is_dev) do H_eff
        Heff_cached = _with_cached_cutensor(H_eff, ac2)
        ϵ_loc = with_scratch(allocator) do
            al_pos = ψ.AL[pos]
            if allocator isa BufferAllocator
                AC2′ = apply_into_scratch(Heff_cached, ac2, allocator)
                return _galerkin_complement_norm(AC2′, al_pos; alg.backend, allocator)
            end
            AC2′ = Heff_cached * ac2
            return try
                _galerkin_complement_norm(AC2′, al_pos; alg.backend, allocator)
            finally
                _free_non_aliasing_tensor!(AC2′, allocator, ac2, al_pos)
            end
        end

        # 1. local two-site update
        tol_floor = real(scalartype(ψ)) === Float64 ? Float64(10 * eps(Float64)) : Float64(100 * eps(real(scalartype(ψ))))
        alg_es = adapt_solver(
            alg.alg_eigsolve; decay_rate, g_local = ϵ_loc, g_global = ϵ_global,
            eps_trunc = ϵ_trunc, tol_floor
        )
        ac2_res, sol_info = @timeit timeroutput "AC2_eigsolve" @phase :dmrg2_ac2 iter=iter site=pos state=ψ envs=envs begin
            _, ac2_sol, sol_info_inner = fixedpoint(H_eff, ac2, :SR, alg_es, allocator)
            (ac2_sol, sol_info_inner)
        end
        return ac2_res, sol_info, ϵ_loc, alg_es.krylovdim, alg_es.maxiter, alg_es.tol
    end
    newA2center, info, ϵ_local, krylovdim_dbg, maxiter_dbg, tol_dbg = if is_dev
        try
            solve_step()
        catch
            _free_temp_gpu_tensor!(ac2)
            rethrow()
        end
    else
        solve_step()
    end
    if is_dev
        res = info.residual isa Missing ? nothing : info.residual
        _free_temp_tensors!((ac2, res), (newA2center,), DefaultAllocator())
    end

    alg_gauge = _update_alg_gauge(alg.alg_gauge, iter, ϵ_global)

    # 2. gauge: truncated SVD split back into single-site tensors and install;
    #           the norm of the discarded singular values is the truncation error
    ψ, ϵ_trunc = @timeit timeroutput "gauge" gauge2!(
        ψ, pos, direction, O, envs, newA2center, alg_gauge; normalize = true
    )
    is_dev && _free_gpu_if_unaliased!(newA2center, ψ.AL[pos], ψ.C[pos], ψ.AR[pos + 1])

    # 3. bookkeeping: measured contraction factor per matvec, kept a strict contraction in (0, 1)
    decay_rate = _update_decay_rate(first(info.normres), ϵ_local, info.numops)

    @debug "DMRG2 local update" pos direction numops = info.numops normres = first(info.normres) krylovdim = krylovdim_dbg maxiter = maxiter_dbg tol = tol_dbg decay_rate ϵ_local ϵ_trunc

    return ψ, ϵ_local, ϵ_trunc, decay_rate
end

sweep_sites(::DMRG) = 1
sweep_sites(::DMRG2) = 2

# single-site slot `pos` holds the backward cut of bond `pos - 1`, which is the last one made there
bond_truncation_errors(alg, ϵ_truncs) = sweep_sites(alg) == 1 ? ϵ_truncs[2:end] : copy(ϵ_truncs)

inner_alg_gauge(alg::Union{DMRG, DMRG2}) = alg_gauge(alg.alg_gauge)

"""
    find_groundstate!(ψ, H, algorithm, [environments]) -> (ψ, environments, info)

In-place version of [`find_groundstate`](@ref): optimize the finite MPS `ψ` for the
Hamiltonian `H`, overwriting the input state instead of working on a copy.
Currently supported for the finite-system algorithms [`DMRG`](@ref) and [`DMRG2`](@ref).

# Arguments

- `ψ::AbstractFiniteMPS`: initial guess, mutated in place
- `H`: operator for which to find the ground state
- `algorithm`: optimization algorithm
- `[environments]`: MPS environment manager

# Returns

- `ψ::AbstractFiniteMPS`: converged ground state
- `environments`: environments corresponding to the converged state
- `info::AlgorithmInfo`: how the algorithm terminated. `info.galerkin` is the Galerkin error (also
    reachable as [`convergence_measure`](@ref)) and `info.converged` whether it met the
    stopping test. `info.truncation_errors` holds, per bond, what the last cut there discarded
    (all zero for a gauge that does not truncate). See [`AlgorithmInfo`](@ref).
"""
function find_groundstate!(
        ψ::AbstractFiniteMPS, H, alg::Union{DMRG, DMRG2}, envs = _default_dmrg_envs(ψ, H)
    )
    # the sweep is serial, so a single allocator serves all local updates
    allocator = default_allocator(ψ, SerialScheduler())

    name = string(nameof(typeof(alg)))
    timeroutput = alg.verbosity > 3 ? TimerOutput(name) : NoTimerOutput()

    return try
        find_groundstate_sweep!(ψ, H, alg, envs, allocator, timeroutput)
    finally
        _release_allocator!(allocator)
    end
end
# Pass `nothing` (matching `above === below` inside `initialize_environments`) for finite
# MPO / MPOHamiltonian so `envs.above` has concrete type `Nothing` instead of a 2-way `Union`.
_default_dmrg_envs(ψ::FiniteMPS, H::Union{FiniteMPO, FiniteMPOHamiltonian}) =
    environments(ψ, H, nothing)
_default_dmrg_envs(ψ, H) = environments(ψ, H, ψ)

struct DMRGState{S, O, E, R, V, D, T, A}
    mps::S
    operator::O
    envs::E
    iter::Int
    ϵ::R
    local_errors::V
    truncation_errors::V
    decay_rates::D
    timeroutput::T
    allocator::A
end

function DMRGState(ψ, H, alg::Union{DMRG, DMRG2}, envs, allocator, timeroutput)
    Tr = real(scalartype(ψ))
    n = num_updates(alg, ψ)
    local_errors = ones(Tr, n)
    return DMRGState(
        ψ, H, envs, 0, maximum(local_errors), local_errors, zeros(Tr, n),
        zeros(n), timeroutput, allocator,
    )
end

function sweep!(it::IterativeSolver{<:Union{DMRG, DMRG2}}, state::DMRGState, direction, iter)
    fwd, bwd = sweep_ranges(it.alg, state.mps)
    sites = direction === Val(:right) ? fwd : bwd
    ψ, ϵ = state.mps, state.ϵ
    for pos in sites
        ψ, state.local_errors[pos], state.truncation_errors[pos], state.decay_rates[pos] =
            local_update!(
            pos, direction, ψ, state.operator, it.alg, state.envs,
            ϵ, state.truncation_errors[pos], state.decay_rates[pos],
            iter, state.timeroutput, state.allocator,
        )
        release_outdated_halves!(state.envs, ψ, direction, pos)
        # The next local solver uses the errors accumulated so far in this sweep.
        ϵ = maximum(state.local_errors)
    end
    return setproperties(state; mps = ψ, ϵ)
end

function Base.iterate(it::IterativeSolver{<:Union{DMRG, DMRG2}}, state::DMRGState)
    iter = state.iter + 1
    timeroutput = state.timeroutput
    state = @timeit timeroutput "sweep" begin
        state = sweep!(it, state, Val(:right), iter)
        sweep!(it, state, Val(:left), iter)
    end
    compact_environments!(
        state.envs;
        release_retired = environment_storage(state.envs) isa Union{DiskStorage, HostEnvStorage{DiskStorage}},
    )
    ψ, envs = @timeit timeroutput "finalize" it.finalize(
        iter, state.mps, state.operator, state.envs
    )::Tuple{typeof(state.mps), typeof(state.envs)}
    it.state = setproperties(state; mps = ψ, envs, iter)
    return (ψ, envs, state.ϵ), it.state
end

# Truncation sets the attainable floor of the Galerkin error.
sweep_converged(alg, state::DMRGState) =
    state.ϵ <= max(alg.tol, maximum(state.truncation_errors))

function find_groundstate_sweep!(
        ψ::AbstractFiniteMPS, H, alg::Union{DMRG, DMRG2}, envs, allocator, timeroutput
    )
    return _with_decision_log_scope() do
        _with_verbosity_hint(alg.verbosity) do
            _find_groundstate_sweep_impl!(ψ, H, alg, envs, allocator, timeroutput)
        end
    end
end

function _find_groundstate_sweep_impl!(
        ψ::AbstractFiniteMPS, H, alg::Union{DMRG, DMRG2}, envs, allocator, timeroutput
    )
    log = IterLog(alg)
    it = IterativeSolver(alg, DMRGState(ψ, H, alg, envs, allocator, timeroutput))

    with_verbosity(; alg.verbosity) do
        @log_initialization loginit!(log, Float64(it.ϵ), expectation_value(ψ, H, envs))
        for (ψ, envs, ϵ) in Iterators.take(it, alg.maxiter)
            if sweep_converged(alg, it.state) && it.iter >= alg.miniter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_convergence logfinish!(log, it.iter, Float64(ϵ), expectation_value(ψ, H, envs))
                break
            elseif it.iter == alg.maxiter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_nonconvergence logcancel!(log, it.iter, Float64(ϵ), expectation_value(ψ, H, envs))
            else
                @log_iteration logiter!(log, it.iter, Float64(ϵ), expectation_value(ψ, H, envs))
            end
        end
    end

    state = it.state
    info = AlgorithmInfo(;
        converged = sweep_converged(alg, state), galerkin = state.ϵ,
        truncation_errors = bond_truncation_errors(alg, state.truncation_errors),
        numiter = state.iter,
    )
    return state.mps, state.envs, info
end

function find_groundstate(ψ, H, alg::Union{DMRG, DMRG2}, envs...; kwargs...)
    return find_groundstate!(copy(ψ), H, alg, envs...; kwargs...)
end
