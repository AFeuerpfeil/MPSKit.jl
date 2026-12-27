"""
$(TYPEDEF)

Variational optimization algorithm for uniform matrix product states, based on the combination of DMRG with matrix product state tangent space concepts.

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

Used as the `algorithm` argument of [`find_groundstate`](@ref) and [`leading_boundary`](@ref).

# References

* [Zauner-Stauber et al. Phys. Rev. B 97 (2018)](@cite zauner-stauber2018)
* [Vanderstraeten et al. SciPost Phys. Lect. Notes 7 (2019)](@cite vanderstraeten2019)
"""
@kwdef struct VUMPS{F, B} <: Algorithm
    "convergence tolerance on the Galerkin error, see [Ground state accuracy](@ref)"
    tol::Float64 = Defaults.tol

    "maximal amount of iterations"
    maxiter::Int = Defaults.maxiter

    "minimal amount of iterations"
    miniter::Int = 1

    "setting for how much information is displayed"
    verbosity::Int = Defaults.verbosity

    "algorithm used for gauging the `InfiniteMPS`"
    alg_gauge = Defaults.alg_gauge()

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve = Defaults.alg_eigsolve()

    "algorithm used for the MPS environments (defaults to `krylovdim = 30` on CPU, `krylovdim = 10` on device-backed states, and `OrthonormalBasisSpec()` on both; opt in to `StridedBasisSpec()` on device-backed states via `MPSKIT_DEVICE_KRYLOV_BASIS=strided` / [`Defaults.set_device_krylov_basis!`](@ref MPSKit.Defaults.set_device_krylov_basis!). Pass `alg_environments = Defaults.alg_environments(; krylovdim = K, basis = B)` so VUMPS rebuilds honor your choice. For pinned-host basis offloading, use `storage = HostEnvStorage(...)` together with `MPSKIT_KRYLOV_BASIS_STORAGE=1` / [`Defaults.set_krylov_basis_storage!`](@ref MPSKit.Defaults.set_krylov_basis_storage!)—the default `DiskStorage` selects `MmapBasisSpec`, which falls back to `OrthonormalBasisSpec` on device vectors)"
    alg_environments = Defaults.alg_environments()

    "callback function applied after each iteration, of signature `finalize(iter, ψ, H, envs) -> ψ, envs`"
    finalize::F = Defaults._finalize

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()

    "run the `AC` and `C` fixed-point (eigensolver) steps of each site in parallel"
    parallel::Bool = true

    "update the sites one at a time, regauging the MPS and recalculating the environments after each site"
    sequential::Bool = false

    "keep user-supplied environments in `DiskStorage` even though all sites are used at once, see the docstring"
    disk_environments::Bool = false

    "operator-preparation policy (`:auto`, `:never`, or `:always`), defaulting to [`Defaults.prepare`](@ref). Applies when building `AC`/`C` derivative operators before `fixedpoint`"
    prepare::Symbol = Defaults.prepare_mode()

    "stagnation detection and staged acceleration policy (`:auto`, `:off`, `Bool`, or [`VUMPSStagnation`](@ref)). Defaults to `:auto` (honors `MPSKIT_VUMPS_STAGNATION=auto|off`), which leaves converging runs bit-identical and escalates on stagnation directly to `GradientGrassmann(LBFGS(4))` (with optional `enable_sequential = true` intermediate stage)"
    stagnation::VUMPSStagnation = resolve_vumps_stagnation(:auto)

    function VUMPS(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, alg_environments,
            finalize::F, backend::B, parallel = true, sequential = false,
            disk_environments = false, prepare::Symbol = Defaults.prepare_mode(),
            stagnation = :auto
        ) where {F, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        Defaults._parse_prepare_mode(prepare, "prepare")
        stag = resolve_vumps_stagnation(stagnation)
        return new{F, B}(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, alg_environments,
            finalize, backend, parallel, sequential, disk_environments, prepare, stag
        )
    end
end

# Internal state of the VUMPS algorithm
struct VUMPSState{S, O, E, T, A}
    mps::S
    operator::O
    envs::E
    iter::Int
    ϵ::Float64
    which::Symbol
    timeroutput::T
    scratch::A # see `vumps_scratch`
    sequential::Bool
end
function VUMPSState(mps, operator, envs, iter, ϵ, which, timeroutput, scratch)
    return VUMPSState(mps, operator, envs, iter, ϵ, which, timeroutput, scratch, false)
end

# Scratch allocators that persist across iterations, such that their buffers are sized by the
# first solves and then reused. A local update takes a pair, for its `AC` and `C` solves, out of
# the pool, and there are only as many pairs as there can be sites that are updated at the same
# time, which bounds the memory that is held on to. One more allocator serves the serial work
# (gauging and the error estimate).
function vumps_scratch(alg::VUMPS, mps, scheduler = Defaults.scheduler[])
    nsites = alg.sequential || scheduler isa SerialScheduler ? 1 :
        min(length(eachsite(mps)), Threads.nthreads())
    new_pair() = (
        default_allocator(mps, SerialScheduler()), default_allocator(mps, SerialScheduler()),
    )
    pairs = Channel{typeof(new_pair())}(nsites)
    foreach(_ -> put!(pairs, new_pair()), 1:nsites)
    return (; pairs, serial = default_allocator(mps, SerialScheduler()))
end

function find_groundstate(
        mps::InfiniteMPS, operator, alg::VUMPS, envs...
    )
    return dominant_eigsolve(operator, mps, alg, envs...; which = :SR)
end

# logged value: the energy for `find_groundstate`, the eigenvalue for `leading_boundary`
vumps_objective(mps, operator, envs) = expectation_value(mps, operator, envs)
vumps_objective(mps::MultilineMPS, operator, envs) = leading_eigenvalue(mps, operator, envs)

function dominant_eigsolve(
        operator, mps, alg::VUMPS, envs = nothing;
        which
    )
    return _with_decision_log_scope() do
        _with_verbosity_hint(alg.verbosity) do
            envs_fresh = isnothing(envs)
            envs_eff = if envs_fresh
                is_dev = _is_device_storage(TensorKit.storagetype(mps))
                _with_memlog(
                    :vumps_env_init; iter = 0, is_dev,
                    v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(nothing, mps) : Int64(0),
                ) do
                    environments(
                        mps, operator, mps, alg.alg_environments;
                        storage = alg.sequential ? default_storage(mps, operator, mps) : MemoryStorage(),
                        alg.backend
                    )
                end
            else
                envs
            end
            # all sites are used at once: convert disk-backed environments (a fresh binding keeps `envs` unboxed)
            envs_in = alg.sequential ? envs_eff : with_verbosity(; alg.verbosity) do
                in_memory_environments(
                    envs_eff, alg.disk_environments, "VUMPS",
                    "all sites are updated at the same time (`sequential = false`)"
                )
            end
            return _dominant_eigsolve_impl(operator, mps, alg, envs_in; which, envs_fresh)
        end
    end
end

@inline function _vumps_gauge_tol_floor(g_global::Real, ::Type{T}) where {T <: Number}
    prec_floor = real(T) === Float64 ? 0.0 : Defaults.default_tol_min(T)
    Defaults.vumps_tol_schedule_mode() === :auto || return prec_floor
    g = Float64(g_global)
    (isfinite(g) && g > 0) || return prec_floor
    tol_min = Defaults.default_tol_min(T)
    return max(prec_floor, clamp(1.0e-4 * g, tol_min, max(tol_min, 1.0e-6)))
end

@inline function _vumps_eigs_tol_floor(g_global::Real, ::Type{T}) where {T <: Number}
    prec_floor = real(T) === Float64 ? 0.0 : Defaults.default_tol_min(T)
    Defaults.vumps_tol_schedule_mode() === :auto || return prec_floor
    g = Float64(g_global)
    (isfinite(g) && g > 0) || return prec_floor
    # E5a showed aggressive loosening (eigs=1e-1) worsens the tail on frustrated YC4.
    # Keep exact legacy behavior once `g < 1e-2` (tail), and only avoid 3000× over-solving in
    # the very coarse transient (`g >= 1e-2`, floor = min(1e-2 * g, 1e-4) -> capped at 1e-4).
    g >= 1.0e-2 || return prec_floor
    tol_min = Defaults.default_tol_min(T)
    return max(prec_floor, clamp(1.0e-2 * g, tol_min, max(tol_min, 1.0e-4)))
end

@inline function _vumps_envs_tol_floor(g_global::Real, ::Type{T}) where {T <: Number}
    prec_floor = real(T) === Float64 ? 0.0 : Defaults.default_tol_min(T)
    Defaults.vumps_tol_schedule_mode() === :auto || return prec_floor
    g = Float64(g_global)
    (isfinite(g) && g > 0) || return prec_floor
    g >= 1.0e-2 || return prec_floor
    tol_min = Defaults.default_tol_min(T)
    return max(prec_floor, clamp(1.0e-2 * g, tol_min, max(tol_min, 1.0e-4)))
end

function _dominant_eigsolve(operator, mps, alg::VUMPS, envs; which, envs_fresh::Bool = false)
    return _with_decision_log_scope() do
        _with_verbosity_hint(alg.verbosity) do
            _dominant_eigsolve_impl(operator, mps, alg, envs; which, envs_fresh)
        end
    end
end

function _dominant_eigsolve_impl(operator, mps, alg::VUMPS, envs; which, envs_fresh::Bool = false)
    log = IterLog(alg)
    timeroutput = alg.verbosity > 3 ? TimerOutput("VUMPS") : NoTimerOutput()
    iter = 0

    mps = copy(mps)
    scratch = vumps_scratch(alg, mps, _env_scheduler(envs, mps, Defaults.scheduler[]))
    is_dev = _is_device_storage(TensorKit.storagetype(mps))
    if !issamespace(envs, mps, operator, mps)
        alg_env0 = adapt_solver(
            alg.alg_environments; iter, g_global = one(real(scalartype(mps))),
            tol_floor = real(scalartype(mps)) === Float64 ? 0.0 : Defaults.default_tol_min(scalartype(mps)),
        )
        # When `envs_fresh`, `:vumps_env_init` was already emitted around `environments(...)`.
        if envs_fresh
            recalculate!(envs, mps, operator, mps, alg_env0; timeroutput, alg.backend)
        else
            _with_memlog(:vumps_env_init; iter, is_dev, v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(envs, mps) : Int64(0)) do
                recalculate!(
                    envs, mps, operator, mps, alg_env0;
                    timeroutput, alg.backend
                )
            end
        end
        ϵ = try
            calc_galerkin(mps, operator, mps, envs; alg.backend, allocator = scratch.serial)
        finally
            _clear_env_dev_caches!(envs)
        end
    else
        ϵ = try
            calc_galerkin(mps, operator, mps, envs; alg.backend, allocator = scratch.serial)
        finally
            _clear_env_dev_caches!(envs)
        end
        # Skip the redundant initial `recalculate!` when `VUMPS` just built `envs` internally
        # (unless `MPSKIT_VUMPS_TOL_SCHEDULE=legacy` is explicitly requested).
        if !(envs_fresh && Defaults.vumps_tol_schedule_mode() === :auto)
            alg_environments = adapt_solver(
                alg.alg_environments; iter, g_global = ϵ,
                tol_floor = real(scalartype(mps)) === Float64 ? 0.0 : Defaults.default_tol_min(scalartype(mps)),
            )
            # When `envs_fresh`, `:vumps_env_init` was already emitted around `environments(...)`.
            if envs_fresh
                recalculate!(envs, mps, operator, mps, alg_environments; timeroutput, alg.backend)
            else
                _with_memlog(:vumps_env_init; iter, is_dev, v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(envs, mps) : Int64(0)) do
                    recalculate!(
                        envs, mps, operator, mps, alg_environments;
                        timeroutput, alg.backend
                    )
                end
            end
        end
    end

    state = VUMPSState(mps, operator, envs, iter, Float64(ϵ), which, timeroutput, scratch, alg.sequential)
    it = IterativeSolver(alg, state)
    stag_cfg = alg.stagnation
    initial_stage = alg.sequential ? :sequential : :parallel
    tracker = _VUMPSStagnationTracker(ϵ, initial_stage)
    can_sequential = stag_cfg.enable_sequential && !alg.sequential && length(eachsite(mps)) > 1
    can_lbfgs = stag_cfg.enable_lbfgs && _supports_lbfgs_handoff(mps, operator, which)

    result = with_verbosity(; alg.verbosity) do
        @log_initialization loginit!(log, ϵ, vumps_objective(mps, operator, envs))

        while true
            next = iterate(it, it.state)
            isnothing(next) && break
            (mps, envs, ϵ), _ = next
            if ϵ ≤ alg.tol && it.iter ≥ alg.miniter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_convergence logfinish!(log, it.iter, ϵ, vumps_objective(mps, operator, envs))
                if tracker.stage !== initial_stage
                    return mps, envs, AlgorithmInfo(;
                        converged = true, galerkin = ϵ, numiter = it.iter,
                        stagnated = true, stagnation_stage = tracker.stage,
                    )
                end
                return mps, envs, AlgorithmInfo(; converged = true, galerkin = ϵ, numiter = it.iter)
            end
            if it.iter ≥ alg.maxiter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_nonconvergence logcancel!(log, it.iter, ϵ, vumps_objective(mps, operator, envs))
                if tracker.stage !== initial_stage
                    return mps, envs, AlgorithmInfo(;
                        converged = false, galerkin = ϵ, numiter = it.iter,
                        stagnated = true, stagnation_stage = tracker.stage,
                    )
                end
                return mps, envs, AlgorithmInfo(; converged = false, galerkin = ϵ, numiter = it.iter)
            end
            if stag_cfg.enabled && _vumps_observe_error!(tracker, stag_cfg, it.iter, ϵ)
                if tracker.stage === :parallel && can_sequential
                    @log_iteration logiter!(log, it.iter, ϵ, vumps_objective(mps, operator, envs))
                    alg.verbosity >= 2 && @info "VUMPS stagnation detected at iter $(it.iter) (galerkin = $(round(ϵ; sigdigits = 3))); switching from parallel to sequential site updates" _group = :mpskit_convergence
                    st = it.state
                    it.state = VUMPSState(
                        st.mps, st.operator, st.envs, st.iter, st.ϵ, st.which,
                        st.timeroutput, st.scratch, true
                    )
                    _vumps_reset_tracker!(tracker, ϵ, :sequential, it.iter)
                    continue
                elseif can_lbfgs && it.iter ≥ alg.miniter
                    @info TimerReport(timeroutput) _group = :mpskit_timing
                    return _vumps_lbfgs_handoff(
                        mps, operator, envs, alg, stag_cfg, it.iter, Float64(ϵ), scratch, tracker.stage
                    )
                elseif stag_cfg.enable_lbfgs && _is_device_storage(TensorKit.storagetype(mps)) &&
                        !_supports_device_grassmann()
                    @warn "VUMPS stagnation detected on device-backed state at iter $(it.iter) (galerkin = $(round(ϵ; sigdigits = 3))), but GPU Grassmann L-BFGS hand-off is unavailable; continuing plain VUMPS (pass `VUMPSStagnation(; enable_sequential = true)` to opt in to sequential fallback)." maxlog = 1 _group = :mpskit_convergence
                end
            end
            @log_iteration logiter!(log, it.iter, ϵ, vumps_objective(mps, operator, envs))
        end

        # this should never be reached
        return it.state.mps, it.state.envs, it.state.ϵ
    end

    return result
end

function Base.iterate(it::IterativeSolver{<:VUMPS}, state::VUMPSState)
    timeroutput = state.timeroutput
    iter = state.iter
    operator = state.operator
    which = state.which
    scratch = state.scratch
    if state.sequential
        mps, envs = sequential_step!(it, state)
    else
        ACs = @timeit timeroutput "localupdate (parallel)" localupdate_step!(it, state)
        mps = @timeit timeroutput "gauge" gauge_step!(it, state, ACs)
        envs = @timeit timeroutput "envs (parallel)" envs_step!(it, state, mps)
    end

    # finalize
    mps, envs = @timeit timeroutput "finalize" it.finalize(
        iter, mps, operator, envs
    )::typeof((mps, envs))

    # rebuild environments if finalize released or mismatched them (e.g. `envs_policy = :none`)
    if !issamespace(envs, mps, operator, mps)
        alg_env_fin = adapt_solver(
            it.alg_environments; iter, g_global = one(real(scalartype(mps))),
            tol_floor = real(scalartype(mps)) === Float64 ? 0.0 : Defaults.default_tol_min(scalartype(mps)),
        )
        is_dev = _is_device_storage(TensorKit.storagetype(mps))
        envs = @timeit timeroutput "envs (finalize rebuild)" _with_memlog(
            :vumps_env_finalize; iter, is_dev,
            v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(envs, mps) : Int64(0),
        ) do
            recalculate!(
                envs, mps, operator, mps, alg_env_fin;
                timeroutput, it.backend
            )
        end
    end

    # error criterion
    ϵ = @timeit timeroutput "calc_galerkin" try
        calc_galerkin(
            mps, operator, mps, envs; it.backend, allocator = scratch.serial
        )
    finally
        _clear_env_dev_caches!(envs)
        if Defaults.cpu_buffer_trim_mode() === :auto
            _release_allocator!(scratch.serial)
            npairs = Base.n_avail(scratch.pairs)
            for _ in 1:npairs
                pair = take!(scratch.pairs)
                try
                    _release_allocator!(pair[1])
                    _release_allocator!(pair[2])
                finally
                    put!(scratch.pairs, pair)
                end
            end
            if hasproperty(envs, :scratch) && !isnothing(envs.scratch.halves)
                foreach(_release_allocator!, envs.scratch.halves)
            end
        end
    end
    _maybe_host_gc_trim!()

    # update state
    it.state = VUMPSState(
        mps, operator, envs, iter + 1, Float64(ϵ), which, timeroutput, scratch, state.sequential
    )

    return (mps, envs, ϵ), it.state
end

# Update the sites one by one, regauging the MPS and recalculating the environments
# after each site before moving on to the next one.
function sequential_step!(it::IterativeSolver{<:VUMPS}, state)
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

function localupdate_step!(
        it::IterativeSolver{<:VUMPS}, state, scheduler = Defaults.scheduler[];
        sites = eachsite(state.mps)
    )
    g_floor = _vumps_gauge_tol_floor(state.ϵ, scalartype(state.mps))
    e_floor = _vumps_eigs_tol_floor(state.ϵ, scalartype(state.mps))
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ, tol_floor = g_floor)
    alg_eigsolve = adapt_solver(it.alg_eigsolve; iter = state.iter, g_global = state.ϵ, tol_floor = e_floor)
    alg_orth = alg_gauge.alg_orth

    mps = state.mps
    src_Cs = mps isa Multiline ? eachcol(mps.C) : mps.C
    src_ACs = mps isa Multiline ? eachcol(mps.AC) : mps.AC
    ACs = mps.AL
    dst_ACs = mps isa Multiline ? eachcol(ACs) : ACs

    tree_point = timer_treepoint(state.timeroutput)
    pairs = state.scratch.pairs
    sites = collect(sites)
    sched_eff = _env_scheduler(state.envs, mps, scheduler)
    tforeach(eachindex(sites); scheduler = sched_eff) do k
        site = sites[k]
        sub_timeroutput = subtimer(state.timeroutput)
        pair = take!(pairs) # waits if all pairs are in use, see `vumps_scratch`
        try
            dst_ACs[site] = _localupdate_vumps_step!(
                site, mps, state.operator, state.envs, src_ACs[site], src_Cs[site];
                alg_orth, state.which, alg_eigsolve,
                timeroutput = sub_timeroutput, it.backend,
                allocator = pair[1], c_allocator = pair[2],
                parallel = it.parallel && !(sched_eff isa SerialScheduler),
                scheduler = sched_eff, prepare = it.prepare,
                iter = state.iter,
            )
        finally
            put!(pairs, pair)
        end
        merge_subtimer!(state.timeroutput, sub_timeroutput; tree_point)
    end

    return ACs
end

@inline function _vumps_cleanup_prepared!(H, envs, x₀, x, is_dev::Bool)
    is_dev || return nothing
    envs isa InfiniteEnvironments || return nothing
    try
        # Only allow freeing `leftenv`/`rightenv` on `MemoryStorage` device envs where
        # `envs.GLs`/`envs.GRs` slots are directly visible to `_may_alias_conservative`
        # (never on `HostEnvStorage`, whose staged device caches are managed separately).
        free_lr = envs.storage isa MemoryStorage
        _free_prepared!(H, free_lr, envs.GLs, envs.GRs, x₀, x)
    catch err
        @warn "Failed to eagerly free prepared VUMPS derivative operator" exception = (err, catch_backtrace()) _group = :mpskit_warning
    end
    return nothing
end

function _localupdate_vumps_step!(
        site, mps, operator, envs, AC₀, C₀;
        alg_orth = Defaults.alg_orth(),
        alg_eigsolve = Defaults.eigsolver, which,
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        c_allocator = allocator, parallel::Bool = true, scheduler = Defaults.scheduler[],
        prepare::Union{Bool, Symbol} = Defaults.prepare_mode(),
        iter::Int = -1,
    )
    is_dev = _is_device_tensor(AC₀) || _is_device_tensor(C₀)
    v_b = Defaults.memlog_enabled() ? _memlog_v_bytes(envs, mps) : Int64(0)
    function AC_step(timeroutput, allocator)
        return @timeit timeroutput "AC_eigsolve" _with_memlog(:vumps_ac; iter, site, is_dev, v_bytes = v_b) do
            Hac = AC_hamiltonian(site, mps, operator, mps, envs; prepare, backend, allocator)
            local AC_out = nothing
            try
                _, AC_out = fixedpoint(Hac, AC₀, which, alg_eigsolve, allocator)
                return AC_out
            finally
                _vumps_cleanup_prepared!(Hac, envs, AC₀, AC_out, is_dev)
                if is_dev && !parallel
                    _clear_env_dev_caches!(envs)
                end
            end
        end
    end
    function C_step(timeroutput, allocator)
        return @timeit timeroutput "C_eigsolve" _with_memlog(:vumps_c; iter, site, is_dev, v_bytes = v_b) do
            Hc = C_hamiltonian(site, mps, operator, mps, envs; prepare, backend, allocator)
            local C_out = nothing
            try
                _, C_out = fixedpoint(Hc, C₀, which, alg_eigsolve, allocator)
                return C_out
            finally
                _vumps_cleanup_prepared!(Hc, envs, C₀, C_out, is_dev)
                if is_dev && !parallel
                    _clear_env_dev_caches!(envs)
                end
            end
        end
    end

    if parallel
        # the two solves run concurrently, so they cannot share a (non-thread-safe) buffer
        tree_point = timer_treepoint(timeroutput)
        sub_timeroutputs = (subtimer(timeroutput), subtimer(timeroutput))
        results = Vector{Any}(undef, 2)
        # a shared allocator is only safe if it is stateless
        c_alloc = c_allocator === allocator ? default_allocator(mps, scheduler) : c_allocator
        try
            tforeach(1:2; scheduler) do i
                results[i] = i == 1 ? AC_step(sub_timeroutputs[1], allocator) :
                    C_step(sub_timeroutputs[2], c_alloc)
            end
        finally
            is_dev && _clear_env_dev_caches!(envs)
        end
        foreach(sub -> merge_subtimer!(timeroutput, sub; tree_point), sub_timeroutputs)
        AC, C = results
    else
        AC = AC_step(timeroutput, allocator)
        C = C_step(timeroutput, c_allocator)
    end
    if !_is_device_tensor(C)
        return regauge!(AC, C; alg = alg_orth)
    end
    res = nothing
    try
        res = regauge!(AC, C; alg = alg_orth)
        return res
    finally
        try
            # `C` is a freshly returned eigsolve output consumed by `regauge!`; never free `C₀`
            # (owned by `mps`) or anything aliased by the returned `res`.
            _free_gpu_if_unaliased!(C, C₀, res)
            # On exception `AC` is not returned; free it iff distinct from `AC₀` and `res`.
            if isnothing(res)
                _free_gpu_if_unaliased!(AC, AC₀, C₀)
            end
        catch err
            @warn "Failed to eagerly free VUMPS local-update tensors" exception = (err, catch_backtrace()) _group = :mpskit_warning
        end
    end
end

function gauge_step!(it::IterativeSolver{<:VUMPS}, state, ACs::AbstractVector)
    is_dev = _is_device_storage(TensorKit.storagetype(state.mps))
    return _with_memlog(
        :vumps_gauge; iter = state.iter, is_dev,
        v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(state.envs, state.mps) : Int64(0),
    ) do
        tol_floor = _vumps_gauge_tol_floor(state.ϵ, scalartype(state.mps))
        alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ, tol_floor)
        # the gauge sweep is serial, so it uses the serial slot of the scratch pool
        allocator = state.scratch.serial
        mps = gaugefix!(
            state.mps, ACs, state.mps.C[end];
            order = :R, timeroutput = state.timeroutput, it.backend, allocator, alg_gauge...,
        )
        mul!.(mps.AC, mps.AL, mps.C)
        return mps
    end
end
function gauge_step!(it::IterativeSolver{<:VUMPS}, state, ACs::AbstractMatrix)
    tol_floor = _vumps_gauge_tol_floor(state.ϵ, scalartype(state.mps))
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ, tol_floor)
    return MultilineMPS(ACs, @view(state.mps.C[:, end]); alg_gauge.tol, alg_gauge.maxiter, alg_gauge.alg_orth)
end

function envs_step!(it::IterativeSolver{<:VUMPS}, state, mps)
    is_dev = _is_device_storage(TensorKit.storagetype(mps))
    return _with_memlog(
        :vumps_env; iter = state.iter, is_dev,
        v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(state.envs, mps) : Int64(0),
    ) do
        n_floor = _vumps_envs_tol_floor(state.ϵ, scalartype(mps))
        alg_environments = adapt_solver(
            it.alg_environments; iter = state.iter, g_global = state.ϵ, tol_floor = n_floor
        )
        return recalculate!(
            state.envs, mps, state.operator, mps, alg_environments;
            state.timeroutput, it.backend
        )
    end
end
