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

    "algorithm used for the MPS environments (defaults to `krylovdim = 30` and `OrthonormalBasisSpec()` on CPU, and `krylovdim = 10` and `StridedBasisSpec()` on device-backed states; opt out via `MPSKIT_DEVICE_KRYLOV_BASIS=orthonormal` / [`Defaults.set_device_krylov_basis!`](@ref MPSKit.Defaults.set_device_krylov_basis!). Pass `alg_environments = Defaults.alg_environments(; krylovdim = K, basis = B)` so VUMPS rebuilds honor your choice. For pinned-host basis offloading, use `storage = HostEnvStorage(...)` together with `MPSKIT_KRYLOV_BASIS_STORAGE=1` / [`Defaults.set_krylov_basis_storage!`](@ref MPSKit.Defaults.set_krylov_basis_storage!)—the default `DiskStorage` selects `MmapBasisSpec`, which falls back to `OrthonormalBasisSpec` on device vectors)"
    alg_environments = Defaults.alg_environments()

    "callback function applied after each iteration, of signature `finalize(iter, ψ, H, envs) -> ψ, envs`; VUMPS drops its own duplicate reference to the pre-finalize `envs` before calling the callback and clears transient device caches on any replaced `envs` (do not assume VUMPS keeps old `envs` alive after `finalize` returns, and treat replaced `envs` as owned by the caller if retained)"
    finalize::F = Defaults._finalize

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()

    "run the `AC` and `C` fixed-point (eigensolver) steps of each site in parallel"
    parallel::Bool = true

    "update the sites one at a time, regauging the MPS and recalculating the environments after each site"
    sequential::Bool = false

    "keep user-supplied environments in `DiskStorage` even though all sites are used at once, see the docstring"
    disk_environments::Bool = false

    function VUMPS(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, alg_environments,
            finalize::F, backend::B, parallel = true, sequential = false,
            disk_environments = false
        ) where {F, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        return new{F, B}(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, alg_environments,
            finalize, backend, parallel, sequential, disk_environments
        )
    end
end

# Internal state of the VUMPS algorithm (mutable so `Base.iterate` can drop the duplicate
# reference to pre-finalize `envs` before invoking `it.finalize`).
mutable struct VUMPSState{S, O, E, T, A}
    mps::S
    operator::O
    envs::Union{Nothing, E}
    iter::Int
    ϵ::Float64
    which::Symbol
    timeroutput::T
    scratch::A # see `vumps_scratch`
end
function VUMPSState(
        mps::S, operator::O, envs::E, iter::Int, ϵ::Float64, which::Symbol,
        timeroutput::T, scratch::A
    ) where {S, O, E, T, A}
    return VUMPSState{S, O, E, T, A}(mps, operator, envs, iter, ϵ, which, timeroutput, scratch)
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

function dominant_eigsolve(operator, mps, alg::VUMPS; which)
    storage = alg.sequential ? default_storage(mps, operator, mps) : MemoryStorage()
    envs = environments(mps, operator, mps, alg.alg_environments; storage, alg.backend)
    return _dominant_eigsolve(operator, mps, alg, envs; which, envs_fresh = true)
end
function dominant_eigsolve(operator, mps, alg::VUMPS, envs; which)
    # all sites are used at once: convert disk-backed environments (a fresh binding keeps `envs` unboxed)
    envs_in = alg.sequential ? envs : with_verbosity(; alg.verbosity) do
        in_memory_environments(
            envs, alg.disk_environments, "VUMPS",
            "all sites are updated at the same time (`sequential = false`)"
        )
    end
    return _dominant_eigsolve(operator, mps, alg, envs_in; which, envs_fresh = false)
end

function _dominant_eigsolve(operator, mps, alg::VUMPS, envs; which, envs_fresh::Bool = false)
    log = IterLog(alg)
    timeroutput = alg.verbosity > 3 ? TimerOutput("VUMPS") : NoTimerOutput()
    iter = 0

    mps = copy(mps)
    scratch = vumps_scratch(alg, mps, _env_scheduler(envs, mps, Defaults.scheduler[]))
    ϵ = try
        calc_galerkin(mps, operator, mps, envs; alg.backend, allocator = scratch.serial)
    finally
        _clear_env_dev_caches!(envs)
    end
    alg_environments = adapt_solver(alg.alg_environments; iter, g_global = ϵ)
    # When `envs` was just constructed by `dominant_eigsolve` using `alg.alg_environments`
    # and `adapt_solver` returned the exact same solver, recalculating again at `iter = 0`
    # is redundant and doubles peak build cost; skip it for bit-identical results.
    if !(envs_fresh && alg_environments === alg.alg_environments)
        recalculate!(
            envs, mps, operator, mps, alg_environments;
            timeroutput, alg.backend
        )
    end

    state = VUMPSState(mps, operator, envs, iter, Float64(ϵ), which, timeroutput, scratch)
    it = IterativeSolver(alg, state)

    result = with_verbosity(; alg.verbosity) do
        @log_initialization loginit!(log, ϵ, vumps_objective(mps, operator, envs))

        for (mps, envs, ϵ) in it
            if ϵ ≤ alg.tol && it.iter ≥ alg.miniter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_convergence logfinish!(log, it.iter, ϵ, vumps_objective(mps, operator, envs))
                return mps, envs, AlgorithmInfo(; converged = true, galerkin = ϵ, numiter = it.iter)
            end
            if it.iter ≥ alg.maxiter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_nonconvergence logcancel!(log, it.iter, ϵ, vumps_objective(mps, operator, envs))
                return mps, envs, AlgorithmInfo(; converged = false, galerkin = ϵ, numiter = it.iter)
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
    if it.sequential
        mps, envs = sequential_step!(it, state)
    else
        ACs = @timeit timeroutput "localupdate (parallel)" localupdate_step!(it, state)
        mps = @timeit timeroutput "gauge" gauge_step!(it, state, ACs)
        envs = @timeit timeroutput "envs (parallel)" envs_step!(it, state, mps)
    end

    # Drop duplicate `state.envs` / `it.state.envs` references before calling `finalize`
    # so a replacing callback (e.g. `changebonds(..., OptimalExpand(...), envs)`) does not
    # compete with a pinned copy in `VUMPSState`. Do not destructively free `old_envs`
    # buffers because a caller may have passed `envs` in or retained it inside `finalize`.
    old_envs = envs
    prev_it_state = it.state
    state.envs = nothing
    if prev_it_state !== state && prev_it_state isa VUMPSState
        prev_it_state.envs = nothing
    end
    mps, envs = try
        @timeit timeroutput "finalize" it.finalize(
            iter, mps, operator, old_envs
        )::typeof((mps, old_envs))
    catch
        state.envs = old_envs
        if prev_it_state !== state && prev_it_state isa VUMPSState
            prev_it_state.envs = old_envs
        end
        rethrow()
    end
    if envs !== old_envs
        _clear_env_dev_caches!(old_envs)
    end
    old_envs = nothing
    prev_it_state = nothing

    # error criterion
    ϵ = @timeit timeroutput "calc_galerkin" try
        calc_galerkin(
            mps, operator, mps, envs; it.backend, allocator = scratch.serial
        )
    finally
        _clear_env_dev_caches!(envs)
    end

    # update state
    it.state = VUMPSState(
        mps, operator, envs, iter + 1, Float64(ϵ), which, timeroutput, scratch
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
            state.scratch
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
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ)
    alg_eigsolve = adapt_solver(it.alg_eigsolve; iter = state.iter, g_global = state.ϵ)
    alg_orth = alg_gauge.alg_orth

    mps = state.mps
    src_Cs = mps isa Multiline ? eachcol(mps.C) : mps.C
    src_ACs = mps isa Multiline ? eachcol(mps.AC) : mps.AC
    ACs = mps.AL
    dst_ACs = mps isa Multiline ? eachcol(ACs) : ACs

    tree_point = timer_treepoint(state.timeroutput)
    pairs = state.scratch.pairs
    sites = collect(sites)
    envs = state.envs
    isnothing(envs) && throw(ArgumentError("VUMPSState environments were already released"))
    sched_eff = _env_scheduler(envs, mps, scheduler)
    tforeach(eachindex(sites); scheduler = sched_eff) do k
        site = sites[k]
        sub_timeroutput = subtimer(state.timeroutput)
        pair = take!(pairs) # waits if all pairs are in use, see `vumps_scratch`
        try
            dst_ACs[site] = _localupdate_vumps_step!(
                site, mps, state.operator, envs, src_ACs[site], src_Cs[site];
                alg_orth, state.which, alg_eigsolve,
                timeroutput = sub_timeroutput, it.backend,
                allocator = pair[1], c_allocator = pair[2],
                parallel = it.parallel && !(sched_eff isa SerialScheduler),
                scheduler = sched_eff,
            )
        finally
            put!(pairs, pair)
        end
        merge_subtimer!(state.timeroutput, sub_timeroutput; tree_point)
    end

    return ACs
end

function _localupdate_vumps_step!(
        site, mps, operator, envs, AC₀, C₀;
        alg_orth = Defaults.alg_orth(),
        alg_eigsolve = Defaults.eigsolver, which,
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        c_allocator = allocator, parallel::Bool = true, scheduler = Defaults.scheduler[],
    )
    function AC_step(timeroutput, allocator)
        local AC = nothing
        @timeit timeroutput "AC_eigsolve" begin
            Hac = AC_hamiltonian(site, mps, operator, mps, envs; backend, allocator)
            try
                _, AC = fixedpoint(Hac, AC₀, which, alg_eigsolve, allocator)
            finally
                # `Hac` is exclusively constructed for this local solve; free its prepared
                # device tensors (`PrecomputedACDerivative`, `B`, `C`, `_C_perm`) before
                # clearing HostEnvStorage staging caches.
                _free_prepared!(Hac, envs.GLs, envs.GRs, AC₀, AC)
                parallel || _clear_env_dev_caches!(envs)
            end
        end
        return AC
    end
    function C_step(timeroutput, allocator)
        local C = nothing
        @timeit timeroutput "C_eigsolve" begin
            Hc = C_hamiltonian(site, mps, operator, mps, envs; backend, allocator)
            try
                _, C = fixedpoint(Hc, C₀, which, alg_eigsolve, allocator)
            finally
                _free_prepared!(Hc, envs.GLs, envs.GRs, C₀, C)
                parallel || _clear_env_dev_caches!(envs)
            end
        end
        return C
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
            _clear_env_dev_caches!(envs)
        end
        foreach(sub -> merge_subtimer!(timeroutput, sub; tree_point), sub_timeroutputs)
        AC, C = results
    else
        AC = AC_step(timeroutput, allocator)
        C = C_step(timeroutput, c_allocator)
    end
    if !_is_device_storage(storagetype(C))
        return regauge!(AC, C; alg = alg_orth)
    end
    res = nothing
    try
        res = regauge!(AC, C; alg = alg_orth)
        return res
    finally
        # `C` is a freshly returned eigsolve output consumed by `regauge!`; never free `C₀`
        # (owned by `mps`) or anything aliased by the returned `res`.
        (_may_alias_tensor(C₀, C) || _may_alias_tensor(res, C)) || _free_temp_gpu_tensor!(C)
        # On exception `AC` is not returned; free it iff distinct from `AC₀` and `res`.
        if isnothing(res) && !_may_alias_tensor(AC₀, AC)
            _free_temp_gpu_tensor!(AC)
        end
    end
end

function gauge_step!(it::IterativeSolver{<:VUMPS}, state, ACs::AbstractVector)
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ)
    # the gauge sweep is serial, so it uses the serial slot of the scratch pool
    allocator = state.scratch.serial
    mps = gaugefix!(
        state.mps, ACs, state.mps.C[end];
        order = :R, timeroutput = state.timeroutput, it.backend, allocator, alg_gauge...,
    )
    mul!.(mps.AC, mps.AL, mps.C)
    return mps
end
function gauge_step!(it::IterativeSolver{<:VUMPS}, state, ACs::AbstractMatrix)
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ)
    return MultilineMPS(ACs, @view(state.mps.C[:, end]); alg_gauge.tol, alg_gauge.maxiter, alg_gauge.alg_orth)
end

function envs_step!(it::IterativeSolver{<:VUMPS}, state, mps)
    envs = state.envs
    isnothing(envs) && throw(ArgumentError("VUMPSState environments were already released"))
    alg_environments = adapt_solver(it.alg_environments; iter = state.iter, g_global = state.ϵ)
    return recalculate!(
        envs, mps, state.operator, mps, alg_environments;
        state.timeroutput, it.backend
    )
end
