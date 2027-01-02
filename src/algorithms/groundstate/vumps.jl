abstract type AbstractVUMPS <: Algorithm end

"""
$(TYPEDEF)

Variational optimization algorithm for uniform matrix product states, based on the combination of DMRG with matrix product state tangent space concepts.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref) and [`leading_boundary`](@ref).
For stagnation escalation, subproblem tolerance scheduling, sequential site updates, and
environment storage/preparation policies, see [`AcceleratedVUMPS`](@ref).

# References

* [Zauner-Stauber et al. Phys. Rev. B 97 (2018)](@cite zauner-stauber2018)
* [Vanderstraeten et al. SciPost Phys. Lect. Notes 7 (2019)](@cite vanderstraeten2019)
"""
struct VUMPS{G, E, N, F, B} <: AbstractVUMPS
    "convergence tolerance on the Galerkin error, see [Ground state accuracy](@ref)"
    tol::Float64

    "maximal amount of iterations"
    maxiter::Int

    "minimal amount of iterations"
    miniter::Int

    "setting for how much information is displayed"
    verbosity::Int

    "algorithm used for gauging the `InfiniteMPS`"
    alg_gauge::G

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve::E

    "algorithm used for the MPS environments"
    alg_environments::N

    "callback function applied after each iteration, of signature `finalize(iter, ψ, H, envs) -> ψ, envs`"
    finalize::F

    "backend for tensor contractions and index manipulations"
    backend::B

    function VUMPS(
            tol, maxiter, miniter, verbosity, alg_gauge::G, alg_eigsolve::E, alg_environments::N,
            finalize::F, backend::B
        ) where {G, E, N, F, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        return new{G, E, N, F, B}(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, alg_environments,
            finalize, backend
        )
    end
end

@inline _vumps_base(alg::VUMPS) = alg
@inline _vumps_parallel(::VUMPS)::Bool = true
@inline _vumps_sequential(::VUMPS)::Bool = false
@inline _vumps_can_sequential(::VUMPS)::Bool = false
@inline _vumps_disk_environments(::VUMPS)::Bool = false
@inline _vumps_prepare(::VUMPS)::Symbol = :auto
@inline _vumps_skip_initial_recalculate(::VUMPS)::Bool = false
@inline _vumps_tol_min_floor(::VUMPS, ::Type{T}) where {T <: Number} = 0.0
@inline _vumps_gauge_tol_floor(::VUMPS, g_global::Real, ::Type{T}) where {T <: Number} = 0.0
@inline _vumps_eigs_tol_floor(::VUMPS, g_global::Real, ::Type{T}) where {T <: Number} = 0.0
@inline _vumps_envs_tol_floor(::VUMPS, g_global::Real, ::Type{T}) where {T <: Number} = 0.0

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
function vumps_scratch(alg::AbstractVUMPS, mps, scheduler = Defaults.scheduler[])
    nsites = _vumps_sequential(alg) || scheduler isa SerialScheduler ? 1 :
        min(length(eachsite(mps)), Threads.nthreads())
    new_pair() = (
        default_allocator(mps, SerialScheduler()), default_allocator(mps, SerialScheduler()),
    )
    first_pair = new_pair()
    pairs = Channel{typeof(first_pair)}(nsites)
    if nsites > 0
        put!(pairs, first_pair)
        foreach(_ -> put!(pairs, new_pair()), 2:nsites)
    end
    return (; pairs, serial = default_allocator(mps, SerialScheduler()))
end

function _release_vumps_scratch!(scratch::NamedTuple)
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
    return nothing
end

function find_groundstate(
        mps::InfiniteMPS, operator, alg::AbstractVUMPS, envs...
    )
    return dominant_eigsolve(operator, mps, alg, envs...; which = :SR)
end

# logged value: the energy for `find_groundstate`, the eigenvalue for `leading_boundary`
vumps_objective(mps, operator, envs) = expectation_value(mps, operator, envs)
vumps_objective(mps::MultilineMPS, operator, envs) = leading_eigenvalue(mps, operator, envs)

function dominant_eigsolve(
        operator, mps, alg::AbstractVUMPS, envs = nothing;
        which
    )
    base = _vumps_base(alg)
    seq = _vumps_sequential(alg)
    disk_envs = _vumps_disk_environments(alg)
    return _with_decision_log_scope() do
        _with_verbosity_hint(base.verbosity) do
            envs_fresh = isnothing(envs)
            envs_eff = if envs_fresh
                is_dev = _is_device_storage(TensorKit.storagetype(mps))
                _with_memlog(
                    :vumps_env_init; iter = 0, is_dev,
                    v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(nothing, mps) : Int64(0),
                ) do
                    environments(
                        mps, operator, mps, base.alg_environments;
                        storage = seq ? default_storage(mps, operator, mps) : MemoryStorage(),
                        base.backend
                    )
                end
            else
                envs
            end
            # all sites are used at once: convert disk-backed environments (a fresh binding keeps `envs` unboxed)
            envs_in = seq ? envs_eff : with_verbosity(; base.verbosity) do
                in_memory_environments(
                    envs_eff, disk_envs, "VUMPS",
                    "all sites are updated at the same time (`sequential = false`)"
                )
            end
            return _dominant_eigsolve_impl(operator, mps, alg, envs_in; which, envs_fresh)
        end
    end
end

function _dominant_eigsolve(
        operator, mps, alg::AbstractVUMPS, envs;
        which, envs_fresh::Bool = false
    )
    base = _vumps_base(alg)
    return _with_decision_log_scope() do
        _with_verbosity_hint(base.verbosity) do
            _dominant_eigsolve_impl(operator, mps, alg, envs; which, envs_fresh)
        end
    end
end

# Outlined so `with_verbosity`'s closure does not capture and rebind `mps`, `envs`, and `ϵ`
# into `Core.Box` (`Any`) slots — which otherwise floods Julia 1.13's `append_edges!` with
# multi-entry backedges and stalls inference for >30 min on `MultilineMPS`.
@noinline function _vumps_run_loop(
        it, alg::VUMPS, log, timeroutput, mps0, operator, envs0, ϵ0
    )
    @log_initialization loginit!(log, ϵ0, vumps_objective(mps0, operator, envs0))

    while true
        next = iterate(it, it.state)
        isnothing(next) && break
        (cur_mps, cur_envs, cur_ϵ), _ = next
        if cur_ϵ ≤ alg.tol && it.iter ≥ alg.miniter
            @info TimerReport(timeroutput) _group = :mpskit_timing
            @log_convergence logfinish!(log, it.iter, cur_ϵ, vumps_objective(cur_mps, operator, cur_envs))
            return cur_mps, cur_envs, AlgorithmInfo(; converged = true, galerkin = cur_ϵ, numiter = it.iter)
        end
        if it.iter ≥ alg.maxiter
            @info TimerReport(timeroutput) _group = :mpskit_timing
            @log_nonconvergence logcancel!(log, it.iter, cur_ϵ, vumps_objective(cur_mps, operator, cur_envs))
            return cur_mps, cur_envs, AlgorithmInfo(; converged = false, galerkin = cur_ϵ, numiter = it.iter)
        end
        @log_iteration logiter!(log, it.iter, cur_ϵ, vumps_objective(cur_mps, operator, cur_envs))
    end

    # this should never be reached
    return it.state.mps, it.state.envs, it.state.ϵ
end

function _vumps_start_run(
        it, alg::VUMPS, log, timeroutput, scratch, mps, operator, envs, ϵ
    )
    return with_verbosity(; alg.verbosity) do
        _vumps_run_loop(it, alg, log, timeroutput, mps, operator, envs, ϵ)
    end
end

function _dominant_eigsolve_impl(
        operator, mps, alg::AbstractVUMPS, envs;
        which, envs_fresh::Bool = false
    )
    log = IterLog(alg)
    base = _vumps_base(alg)
    # Function barrier over `timeroutput` and `scheduler` so `VUMPSState` / `IterativeSolver`
    # and `scratch` do not carry `Union{TimerOutput, NoTimerOutput}` or abstract `Scheduler`.
    sched_eff = _env_scheduler(envs, mps, Defaults.scheduler[])
    if base.verbosity > 3
        return _dominant_eigsolve_typed(operator, mps, alg, envs, log, TimerOutput("VUMPS"), which, envs_fresh, sched_eff)
    else
        return _dominant_eigsolve_typed(operator, mps, alg, envs, log, NoTimerOutput(), which, envs_fresh, sched_eff)
    end
end

function _dominant_eigsolve_typed(
        operator, mps, alg::AbstractVUMPS, envs, log, timeroutput, which, envs_fresh::Bool,
        scheduler::Scheduler
    )
    iter = 0
    base = _vumps_base(alg)
    tol_min_floor = _vumps_tol_min_floor(alg, scalartype(mps))

    mps = copy(mps)
    scratch = vumps_scratch(alg, mps, scheduler)
    return try
        is_dev = _is_device_storage(TensorKit.storagetype(mps))
        if !issamespace(envs, mps, operator, mps)
            alg_env0 = adapt_solver(
                base.alg_environments; iter, g_global = one(real(scalartype(mps))),
                tol_floor = tol_min_floor,
            )
            # When `envs_fresh`, `:vumps_env_init` was already emitted around `environments(...)`.
            if envs_fresh
                recalculate!(envs, mps, operator, mps, alg_env0; timeroutput, base.backend)
            else
                _with_memlog(:vumps_env_init; iter, is_dev, v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(envs, mps) : Int64(0)) do
                    recalculate!(
                        envs, mps, operator, mps, alg_env0;
                        timeroutput, base.backend
                    )
                end
            end
            ϵ = try
                calc_galerkin(mps, operator, mps, envs; base.backend, allocator = scratch.serial)
            finally
                _clear_env_dev_caches!(envs)
            end
        else
            ϵ = try
                calc_galerkin(mps, operator, mps, envs; base.backend, allocator = scratch.serial)
            finally
                _clear_env_dev_caches!(envs)
            end
            # Skip the redundant initial `recalculate!` when `AcceleratedVUMPS` just built `envs` internally
            # and the resolved `ToleranceSchedule` requests it.
            if !(envs_fresh && _vumps_skip_initial_recalculate(alg))
                alg_environments = adapt_solver(
                    base.alg_environments; iter, g_global = ϵ,
                    tol_floor = tol_min_floor,
                )
                # When `envs_fresh`, `:vumps_env_init` was already emitted around `environments(...)`.
                if envs_fresh
                    recalculate!(envs, mps, operator, mps, alg_environments; timeroutput, base.backend)
                else
                    _with_memlog(:vumps_env_init; iter, is_dev, v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(envs, mps) : Int64(0)) do
                        recalculate!(
                            envs, mps, operator, mps, alg_environments;
                            timeroutput, base.backend
                        )
                    end
                end
            end
        end

        state = VUMPSState(mps, operator, envs, iter, Float64(ϵ), which, timeroutput, scratch, _vumps_sequential(alg))
        it = IterativeSolver(alg, state)
        _vumps_start_run(it, alg, log, timeroutput, scratch, mps, operator, envs, ϵ)
    finally
        _release_vumps_scratch!(scratch)
    end
end

function Base.iterate(it::IterativeSolver{<:AbstractVUMPS}, state::VUMPSState)
    timeroutput = state.timeroutput
    iter = state.iter
    operator = state.operator
    which = state.which
    scratch = state.scratch
    base = _vumps_base(it.alg)
    if _vumps_can_sequential(it.alg) && state.sequential
        mps, envs = sequential_step!(it, state)
    else
        ACs = @timeit timeroutput "localupdate (parallel)" localupdate_step!(it, state)
        mps = @timeit timeroutput "gauge" gauge_step!(it, state, ACs)
        envs = @timeit timeroutput "envs (parallel)" envs_step!(it, state, mps)
    end

    # finalize
    mps, envs = @timeit timeroutput "finalize" base.finalize(
        iter, mps, operator, envs
    )::typeof((mps, envs))

    # rebuild environments if finalize released or mismatched them (e.g. `envs_policy = :none`)
    if !issamespace(envs, mps, operator, mps)
        alg_env_fin = adapt_solver(
            base.alg_environments; iter, g_global = one(real(scalartype(mps))),
            tol_floor = _vumps_tol_min_floor(it.alg, scalartype(mps)),
        )
        is_dev = _is_device_storage(TensorKit.storagetype(mps))
        envs = @timeit timeroutput "envs (finalize rebuild)" _with_memlog(
            :vumps_env_finalize; iter, is_dev,
            v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(envs, mps) : Int64(0),
        ) do
            recalculate!(
                envs, mps, operator, mps, alg_env_fin;
                timeroutput, base.backend
            )
        end
    end

    # error criterion
    ϵ = @timeit timeroutput "calc_galerkin" try
        calc_galerkin(
            mps, operator, mps, envs; base.backend, allocator = scratch.serial
        )
    finally
        _clear_env_dev_caches!(envs)
        if Defaults.cpu_buffer_trim_mode() === :auto
            _release_vumps_scratch!(scratch)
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

function localupdate_step!(
        it::IterativeSolver{<:AbstractVUMPS}, state, scheduler = Defaults.scheduler[];
        sites = eachsite(state.mps)
    )
    base = _vumps_base(it.alg)
    g_floor = _vumps_gauge_tol_floor(it.alg, state.ϵ, scalartype(state.mps))
    e_floor = _vumps_eigs_tol_floor(it.alg, state.ϵ, scalartype(state.mps))
    alg_gauge = adapt_solver(base.alg_gauge; iter = state.iter, g_global = state.ϵ, tol_floor = g_floor)
    alg_eigsolve = adapt_solver(base.alg_eigsolve; iter = state.iter, g_global = state.ϵ, tol_floor = e_floor)
    alg_orth = alg_gauge.alg_orth

    mps = state.mps
    src_Cs = mps isa Multiline ? eachcol(mps.C) : mps.C
    src_ACs = mps isa Multiline ? eachcol(mps.AC) : mps.AC
    ACs = mps.AL
    dst_ACs = mps isa Multiline ? eachcol(ACs) : ACs

    tree_point = timer_treepoint(state.timeroutput)
    pairs = state.scratch.pairs
    sites_arr = sites isa AbstractArray ? sites : collect(sites)
    sched_eff = _env_scheduler(state.envs, mps, scheduler)
    parallel = _vumps_parallel(it.alg) && !(sched_eff isa SerialScheduler)
    prepare = _vumps_prepare(it.alg)
    tforeach(sites_arr; scheduler = sched_eff) do site
        sub_timeroutput = subtimer(state.timeroutput)
        pair = take!(pairs) # waits if all pairs are in use, see `vumps_scratch`
        try
            dst_ACs[site] = _localupdate_vumps_step!(
                site, mps, state.operator, state.envs, src_ACs[site], src_Cs[site];
                alg_orth, state.which, alg_eigsolve,
                timeroutput = sub_timeroutput, base.backend,
                allocator = pair[1], c_allocator = pair[2],
                parallel, scheduler = sched_eff, prepare,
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

@noinline function _vumps_ac_step(
        site, mps, operator, envs, AC₀, which, alg_eigsolve,
        timeroutput, backend, allocator, prepare, parallel::Bool,
        iter::Int, is_dev::Bool, v_b::Int64,
    )
    return @timeit timeroutput "AC_eigsolve" _with_memlog(:vumps_ac; iter, site, is_dev, v_bytes = v_b) do
        Hac = AC_hamiltonian(site, mps, operator, mps, envs; prepare, backend, allocator)
        local AC_out = nothing
        try
            _, AC_out, info = fixedpoint(Hac, AC₀, which, alg_eigsolve, allocator)
            is_dev && _free_convhist_residual!(info, AC_out, AC₀)
            return AC_out
        finally
            _vumps_cleanup_prepared!(Hac, envs, AC₀, AC_out, is_dev)
            if is_dev && !parallel
                _clear_env_dev_caches!(envs)
            end
        end
    end
end

@noinline function _vumps_c_step(
        site, mps, operator, envs, C₀, which, alg_eigsolve,
        timeroutput, backend, allocator, prepare, parallel::Bool,
        iter::Int, is_dev::Bool, v_b::Int64,
    )
    return @timeit timeroutput "C_eigsolve" _with_memlog(:vumps_c; iter, site, is_dev, v_bytes = v_b) do
        Hc = C_hamiltonian(site, mps, operator, mps, envs; prepare, backend, allocator)
        local C_out = nothing
        try
            _, C_out, info = fixedpoint(Hc, C₀, which, alg_eigsolve, allocator)
            is_dev && _free_convhist_residual!(info, C_out, C₀)
            return C_out
        finally
            _vumps_cleanup_prepared!(Hc, envs, C₀, C_out, is_dev)
            if is_dev && !parallel
                _clear_env_dev_caches!(envs)
            end
        end
    end
end

@inline _vumps_result_ref(x::AbstractTensorMap) = Ref{typeof(x)}()
@inline _vumps_result_ref(::Any) = Ref{Any}()

function _vumps_parallel_ac_c(
        site, mps, operator, envs, AC₀, C₀, which, alg_eigsolve,
        timeroutput, backend, allocator, c_alloc, prepare, scheduler,
        iter::Int, is_dev::Bool, v_b::Int64,
    )
    # the two solves run concurrently, so they cannot share a (non-thread-safe) buffer
    tree_point = timer_treepoint(timeroutput)
    sub_timeroutputs = (subtimer(timeroutput), subtimer(timeroutput))
    # Use concrete `Ref{typeof(AC₀)}` / `Ref{typeof(C₀)}` on `InfiniteMPS` (`AbstractTensorMap`)
    # so `_vumps_regauge_finish` is statically typed; fall back to `Ref{Any}()` on `MultilineMPS`,
    # where `AC₀`/`C₀` is a `SubArray` column view and `fixedpoint` returns a materialized vector.
    ac_ref = _vumps_result_ref(AC₀)
    c_ref = _vumps_result_ref(C₀)
    try
        tforeach(1:2; scheduler) do i
            if i == 1
                ac_ref[] = _vumps_ac_step(
                    site, mps, operator, envs, AC₀, which, alg_eigsolve,
                    sub_timeroutputs[1], backend, allocator, prepare, true, iter, is_dev, v_b,
                )
            else
                c_ref[] = _vumps_c_step(
                    site, mps, operator, envs, C₀, which, alg_eigsolve,
                    sub_timeroutputs[2], backend, c_alloc, prepare, true, iter, is_dev, v_b,
                )
            end
            return nothing
        end
    finally
        is_dev && _clear_env_dev_caches!(envs)
    end
    foreach(sub -> merge_subtimer!(timeroutput, sub; tree_point), sub_timeroutputs)
    return ac_ref[], c_ref[]
end

function _vumps_regauge_finish(AC, C, AC₀, C₀, alg_orth)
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
    if parallel
        # a shared allocator is only safe if it is stateless
        c_alloc = c_allocator === allocator ? default_allocator(mps, scheduler) : c_allocator
        AC, C = _vumps_parallel_ac_c(
            site, mps, operator, envs, AC₀, C₀, which, alg_eigsolve,
            timeroutput, backend, allocator, c_alloc, prepare, scheduler,
            iter, is_dev, v_b,
        )
    else
        AC = _vumps_ac_step(
            site, mps, operator, envs, AC₀, which, alg_eigsolve,
            timeroutput, backend, allocator, prepare, false, iter, is_dev, v_b,
        )
        C = _vumps_c_step(
            site, mps, operator, envs, C₀, which, alg_eigsolve,
            timeroutput, backend, c_allocator, prepare, false, iter, is_dev, v_b,
        )
    end
    return _vumps_regauge_finish(AC, C, AC₀, C₀, alg_orth)
end

function gauge_step!(it::IterativeSolver{<:AbstractVUMPS}, state, ACs::AbstractVector)
    base = _vumps_base(it.alg)
    is_dev = _is_device_storage(TensorKit.storagetype(state.mps))
    return _with_memlog(
        :vumps_gauge; iter = state.iter, is_dev,
        v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(state.envs, state.mps) : Int64(0),
    ) do
        tol_floor = _vumps_gauge_tol_floor(it.alg, state.ϵ, scalartype(state.mps))
        alg_gauge = adapt_solver(base.alg_gauge; iter = state.iter, g_global = state.ϵ, tol_floor)
        # the gauge sweep is serial, so it uses the serial slot of the scratch pool
        allocator = state.scratch.serial
        mps = gaugefix!(
            state.mps, ACs, state.mps.C[end];
            order = :R, timeroutput = state.timeroutput, base.backend, allocator, alg_gauge...,
        )
        mul!.(mps.AC, mps.AL, mps.C)
        return mps
    end
end
function gauge_step!(it::IterativeSolver{<:AbstractVUMPS}, state, ACs::AbstractMatrix)
    base = _vumps_base(it.alg)
    tol_floor = _vumps_gauge_tol_floor(it.alg, state.ϵ, scalartype(state.mps))
    alg_gauge = adapt_solver(base.alg_gauge; iter = state.iter, g_global = state.ϵ, tol_floor)
    return MultilineMPS(ACs, @view(state.mps.C[:, end]); alg_gauge.tol, alg_gauge.maxiter, alg_gauge.alg_orth)
end

function envs_step!(it::IterativeSolver{<:AbstractVUMPS}, state, mps)
    base = _vumps_base(it.alg)
    is_dev = _is_device_storage(TensorKit.storagetype(mps))
    return _with_memlog(
        :vumps_env; iter = state.iter, is_dev,
        v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(state.envs, mps) : Int64(0),
    ) do
        n_floor = _vumps_envs_tol_floor(it.alg, state.ϵ, scalartype(mps))
        alg_environments = adapt_solver(
            base.alg_environments; iter = state.iter, g_global = state.ϵ, tol_floor = n_floor
        )
        return recalculate!(
            state.envs, mps, state.operator, mps, alg_environments;
            state.timeroutput, base.backend
        )
    end
end
