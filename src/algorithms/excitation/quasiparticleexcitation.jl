#=
    an excitation tensor has 4 legs (1,2),(3,4)
    the first and the last are virtual, the second is physical, the third is the utility leg
=#
"""
$(TYPEDEF)

Optimization algorithm for quasi-particle excitations on top of MPS groundstates.

# Constructors

    QuasiparticleAnsatz()
    QuasiparticleAnsatz(; kwargs...)
    QuasiparticleAnsatz(alg)

Create a `QuasiparticleAnsatz` algorithm with the given eigensolver, or by passing the
keyword arguments to [`Arnoldi`](@extref KrylovKit.Arnoldi).

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`excitations`](@ref).

# References

* [Haegeman et al. Phys. Rev. Let. 111 (2013)](@cite haegeman2013)
"""
struct QuasiparticleAnsatz{A, E, B} <: Algorithm
    "algorithm used for the eigenvalue solvers"
    alg::A

    "algorithm used for the quasiparticle environments"
    alg_environments::E

    "backend for tensor contractions and index manipulations"
    backend::B
end
QuasiparticleAnsatz(alg, alg_environments) =
    QuasiparticleAnsatz(alg, alg_environments, Defaults.backend())
function QuasiparticleAnsatz(;
        alg_environments = Defaults.alg_environments(; dynamic_tols = false),
        backend = Defaults.backend(),
        kwargs...
    )
    alg = Defaults.alg_eigsolve(; dynamic_tols = false, kwargs...)
    return QuasiparticleAnsatz(alg, alg_environments, backend)
end

################################################################################
#                           Infinite Excitations                               #
################################################################################

function excitations(
        H, alg::QuasiparticleAnsatz, ϕ₀::InfiniteQP, lenvs, renvs;
        num::Int = 1, storage::EnvironmentStorage = environment_storage((lenvs, renvs))
    )
    Defaults._refresh_config_if_env_changed!()
    E = effective_excitation_renormalization_energy(H, ϕ₀, lenvs, renvs)
    H_eff = EffectiveExcitationHamiltonian(H, lenvs, renvs, E; storage)
    op_k, ϕ₀_k = _wrap_krylov_problem(ϕ -> H_eff(ϕ, alg.alg_environments; alg.backend), ϕ₀)
    Es, ϕs_k, convhist = try
        @phase :qp_eigsolve state=ϕ₀.left_gs envs=lenvs begin
            eigsolve(op_k, ϕ₀_k, num, :SR, alg.alg)
        end
    finally
        release!(H_eff)
    end
    ϕs = _unwrap_krylov_vec(ϕs_k)
    convhist.converged < num &&
        @warn "excitation failed to converge: normres = $(convhist.normres)"

    return Es, ϕs
end
function excitations(H, alg::QuasiparticleAnsatz, ϕ₀::InfiniteQP, lenvs; num = 1, kwargs...)
    # Infer `renvs` in function body as it depends on `solver`.
    renvs = !istopological(ϕ₀) ? lenvs : environments(ϕ₀.right_gs, H, ϕ₀.right_gs; storage = MemoryStorage(), kwargs...)
    return excitations(H, alg, ϕ₀, lenvs, renvs; num, kwargs...)
end
function excitations(H, alg::QuasiparticleAnsatz, ϕ₀::InfiniteQP; num = 1, kwargs...)
    # Infer `lenvs` in function body as it depends on `solver`.
    lenvs = environments(ϕ₀.left_gs, H, ϕ₀.left_gs; storage = MemoryStorage(), kwargs...)
    return excitations(H, alg, ϕ₀, lenvs; num, kwargs...)
end

"""
    excitations(
            H, algorithm::QuasiparticleAnsatz, momentum::Union{Number, Vector{<:Number}},
            left_ψ::InfiniteMPS, [left_environment],
            [right_ψ::InfiniteMPS], [right_environment];
            kwargs...
        ) -> (energies, states)

Create and optimize infinite quasiparticle states.

# Arguments

- `H::AbstractMPO`: operator for which to find the excitations
- `algorithm::QuasiparticleAnsatz`: optimization algorithm
- `momentum::Union{Number, Vector{<:Number}}`: momentum or list of momenta
- `left_ψ::InfiniteMPS`: left ground state
- `[left_environment]`: left ground state environment
- `[right_ψ::InfiniteMPS]`: right ground state
- `[right_environment]`: right ground state environment

# Keyword Arguments

- `num::Int`: number of excited states to compute
- `solver`: algorithm for the linear solver of the quasiparticle environments
- `sector = leftunit(left_ψ)`: charge of the quasiparticle state
- `parallel = true`: enable multi-threading over different momenta
- `storage`: [`EnvironmentStorage`](@ref MPSKit.EnvironmentStorage) of the quasiparticle
  environments, which is that of the ground state environments by default: they are kept in
  [`DiskStorage`](@ref) if these are, and never touch the disk otherwise
"""
function excitations(
        H, alg::QuasiparticleAnsatz, momentum::Number, lmps::Union{InfiniteMPS, MultilineMPS},
        lenvs = environments(lmps, H, lmps; storage = MemoryStorage()), rmps = lmps,
        renvs = lmps === rmps ? lenvs : environments(rmps, H, rmps; storage = MemoryStorage());
        sector = leftunit(lmps), kwargs...
    )
    H′, ϕ₀, lenvs′, renvs′ = quasiparticle_problem(H, momentum, lmps, lenvs, rmps, renvs; sector)
    return excitations(H′, alg, ϕ₀, lenvs′, renvs′; kwargs...)
end
function excitations(
        H, alg::QuasiparticleAnsatz, momenta, lmps,
        lenvs = environments(lmps, H, lmps; storage = MemoryStorage()), rmps = lmps,
        renvs = lmps === rmps ? lenvs : environments(rmps, H, rmps; storage = MemoryStorage());
        verbosity = Defaults.verbosity, num = 1,
        sector = leftunit(lmps), parallel = true, kwargs...
    )
    # a single quasiparticle serves as the initial guess for every momentum
    H′, ϕ₀, lenvs′, renvs′ =
        quasiparticle_problem(H, first(momenta), lmps, lenvs, rmps, renvs; sector)

    # The type of the solutions is spelled out, since inferring it means inferring the entire
    # solve, which is extremely slow. Arnoldi returns complex eigenpairs, Lanczos real eigenvalues.
    S = scalartype(ϕ₀)
    TE, Tϕ = alg.alg isa KrylovKit.Lanczos ? (real(S), typeof(ϕ₀)) :
        (complex(S), typeof(zerovector(ϕ₀, complex(S))))
    results = similar(momenta, Tuple{Vector{TE}, Vector{Tϕ}})

    scheduler = (parallel && !_is_device_storage(storagetype(lmps))) ? :greedy : :serial
    tmap!(results, momenta; scheduler) do momentum
        ϕ = with_momentum(ϕ₀, momentum)
        E, ϕs = excitations(H′, alg, ϕ, lenvs′, renvs′; num, kwargs...)
        verbosity ≥ VERBOSE_CONV && @info "Found excitations for momentum = $(momentum)"
        return E, ϕs
    end

    Ep = permutedims(reduce(hcat, map(x -> x[1][1:num], results)))
    Bp = permutedims(reduce(hcat, map(x -> x[2][1:num], results)))

    return Ep, Bp
end

# The operator, initial quasiparticle and environments for the excitations at `momentum`.
# Infinite MPOs are solved as multiline problems.
function quasiparticle_problem(H, momentum, lmps, lenvs, rmps, renvs; sector)
    return H, LeftGaugedQP(rand, lmps, rmps; sector, momentum), lenvs, renvs
end
function quasiparticle_problem(
        H::MPO, momentum, lmps::InfiniteMPS, lenvs, rmps::InfiniteMPS, renvs; sector
    )
    multiline_H = convert(MultilineMPO, H)
    multiline_lmps = convert(MultilineMPS, lmps)
    lenvs′ = Multiline([lenvs])
    if lmps === rmps
        multiline_rmps = multiline_lmps
        renvs′ = lenvs′
    else
        multiline_rmps = convert(MultilineMPS, rmps)
        renvs′ = Multiline([renvs])
    end
    return quasiparticle_problem(
        multiline_H, momentum, multiline_lmps, lenvs′, multiline_rmps, renvs′; sector
    )
end
function quasiparticle_problem(
        H::MultilineMPO, momentum, lmps::MultilineMPS, lenvs, rmps, renvs; sector
    )
    return H, LeftGaugedQP(randn, lmps, rmps; sector, momentum), lenvs, renvs
end

################################################################################
#                           Finite Excitations                                 #
################################################################################

function excitations(
        H, alg::QuasiparticleAnsatz, ϕ₀::FiniteQP,
        lenvs = environments(ϕ₀.left_gs, H, ϕ₀.left_gs; storage = MemoryStorage()),
        renvs = !istopological(ϕ₀) ? lenvs : environments(ϕ₀.right_gs, H, ϕ₀.right_gs; storage = MemoryStorage());
        num = 1, storage::EnvironmentStorage = environment_storage((lenvs, renvs))
    )
    Defaults._refresh_config_if_env_changed!()
    E = effective_excitation_renormalization_energy(H, ϕ₀, lenvs, renvs)
    H_eff = EffectiveExcitationHamiltonian(H, lenvs, renvs, E; storage)
    op_k, ϕ₀_k = _wrap_krylov_problem(ϕ -> H_eff(ϕ, alg.alg_environments; alg.backend), ϕ₀)
    Es, ϕs_k, convhist = try
        @phase :qp_eigsolve state=ϕ₀.left_gs envs=lenvs begin
            eigsolve(op_k, ϕ₀_k, num, :SR, alg.alg)
        end
    finally
        release!(H_eff)
    end
    ϕs = _unwrap_krylov_vec(ϕs_k)

    convhist.converged < num &&
        @warn "excitation failed to converge: normres = $(convhist.normres)"

    return Es, ϕs
end

"""
    excitations(
            H, algorithm::QuasiparticleAnsatz, left_ψ::FiniteMPS, [left_environment],
            [right_ψ::FiniteMPS], [right_environment]; kwargs...
        ) -> (energies, states)

Create and optimize finite quasiparticle states.

# Arguments

- `H::AbstractMPO`: operator for which to find the excitations
- `algorithm::QuasiparticleAnsatz`: optimization algorithm
- `left_ψ::FiniteMPS`: left ground state
- `[left_environment]`: left ground state environment
- `[right_ψ::FiniteMPS]`: right ground state
- `[right_environment]`: right ground state environment

# Keyword Arguments

- `num::Int`: number of excited states to compute
- `sector = leftunit(lmps)`: charge of the quasiparticle state
- `storage`: storage of the quasiparticle environments, by default that of the ground state
  environments, see the infinite case
"""
function excitations(
        H, alg::QuasiparticleAnsatz, lmps::FiniteMPS,
        lenvs = environments(lmps, H, lmps; storage = MemoryStorage()), rmps::FiniteMPS = lmps,
        renvs = lmps === rmps ? lenvs : environments(rmps, H, rmps; storage = MemoryStorage());
        sector = leftunit(lmps), num = 1, kwargs...
    )
    ϕ₀ = LeftGaugedQP(rand, lmps, rmps; sector)
    return excitations(H, alg, ϕ₀, lenvs, renvs; num, kwargs...)
end

################################################################################
#                           Statmech Excitations                               #
################################################################################

function excitations(
        H::MultilineMPO, alg::QuasiparticleAnsatz, ϕ₀::MultilineQP, lenvs, renvs;
        num = 1, storage::EnvironmentStorage = environment_storage((lenvs, renvs))
    )
    H_effs = map(parent(H), parent(ϕ₀), parent(lenvs), parent(renvs)) do h, ϕ, lenv, renv
        E₀ = effective_excitation_renormalization_energy(h, ϕ, lenv, renv)
        return EffectiveExcitationHamiltonian(h, lenv, renv, E₀; storage)
    end
    H_eff = Multiline(H_effs)

    op_k, ϕ₀_k = _wrap_krylov_problem(ϕ -> H_eff(ϕ, alg.alg_environments; alg.backend), ϕ₀)
    Es, ϕs_k, convhist = try
        eigsolve(op_k, ϕ₀_k, num, :LM, alg.alg)
    finally
        foreach(release!, parent(H_eff))
    end
    ϕs = _unwrap_krylov_vec(ϕs_k)
    convhist.converged < num &&
        @warn "excitation failed to converge: normres = $(convhist.normres)"

    return Es, ϕs
end

function excitations(
        H::InfiniteMPO, alg::QuasiparticleAnsatz, ϕ₀::InfiniteQP, lenvs, renvs;
        num = 1, storage::EnvironmentStorage = environment_storage((lenvs, renvs))
    )
    E = effective_excitation_renormalization_energy(H, ϕ₀, lenvs, renvs)
    H_eff = EffectiveExcitationHamiltonian(H, lenvs, renvs, E; storage)
    op_k, ϕ₀_k = _wrap_krylov_problem(ϕ -> H_eff(ϕ, alg.alg_environments; alg.backend), ϕ₀)
    Es, ϕs_k, convhist = try
        eigsolve(op_k, ϕ₀_k, num, :LM, alg.alg)
    finally
        release!(H_eff)
    end
    ϕs = _unwrap_krylov_vec(ϕs_k)
    convhist.converged < num &&
        @warn "excitation failed to converge: normres = $(convhist.normres)"

    return Es, ϕs
end

function excitations(
        H::MultilineMPO, alg::QuasiparticleAnsatz, ϕ₀::MultilineQP, lenvs;
        kwargs...
    )
    # Infer `renvs` in function body as it depends on `solver`.
    renvs = !istopological(ϕ₀) ? lenvs : environments(ϕ₀.right_gs, H, ϕ₀.right_gs; storage = MemoryStorage(), kwargs...)
    return excitations(H, alg, ϕ₀, lenvs, renvs; kwargs...)
end
function excitations(
        H::MultilineMPO, alg::QuasiparticleAnsatz, ϕ₀::MultilineQP;
        num = 1, kwargs...
    )
    # Infer `lenvs` in function body as it depends on `solver`.
    lenvs = environments(ϕ₀.left_gs, H, ϕ₀.left_gs; storage = MemoryStorage(), kwargs...)
    return excitations(H, alg, ϕ₀, lenvs; num, kwargs...)
end

################################################################################
#                                H_eff                                         #
################################################################################

"""
    ExcitationScratch

Memory that an [`EffectiveExcitationHamiltonian`](@ref) keeps between its applications, which
are the matrix-vector products of the excitation eigensolver: the scratch allocators of the two
environment halves and of the local applications (one per site, as the sites are handled
concurrently), and the right quasiparticle environments of the previous application, which are
refreshed rather than allocated anew. If the ground state environments live in
[`DiskStorage`](@ref), the left quasiparticle environments of all sites are kept as well, in a
storage of their own, so that none of the environments of the effective Hamiltonian is on the
heap. The allocators are created on first use, from
the ground state they will serve.
"""
mutable struct ExcitationScratch
    halves::Any
    sites::Any
    envs::Any
    left::Any # the left quasiparticle environments of the sites, only kept in `DiskStorage`
    key::Any # the ground states and auxiliary space the cached environments belong to
end
ExcitationScratch() = ExcitationScratch(nothing, nothing, nothing, nothing, nothing)

function excitation_scratch!(s::ExcitationScratch, ϕ::QP)
    if isnothing(s.halves) || length(s.sites) != length(ϕ)
        isnothing(s.halves) || foreach(_release_allocator!, s.halves)
        isnothing(s.sites) || foreach(_release_allocator!, s.sites)
        gs = ϕ.left_gs
        s.halves = (default_allocator(gs, SerialScheduler()), default_allocator(gs, SerialScheduler()))
        s.sites = [default_allocator(gs, SerialScheduler()) for _ in 1:length(ϕ)]
    end
    return s
end

# Default (CPU): keep persistent per-H_eff allocators on `ExcitationScratch`.
# Overridden in `MPSKitCUDAExt` to check out 2 pooled `CUDABufferAllocator`s and return them
# cleanly on exit instead of retaining `2 + L` device buffers per `EffectiveExcitationHamiltonian`.
function _acquire_excitation_allocators!(s::ExcitationScratch, ϕ::QP, ::Type, scheduler)
    excitation_scratch!(s, ϕ)
    return s.halves, s.sites, nothing
end
@inline _release_excitation_allocators!(::ExcitationScratch, ::Nothing) = nothing

function release!(s::ExcitationScratch)
    if !isnothing(s.halves)
        for a in s.halves
            _release_allocator!(a)
        end
        s.halves = nothing
    end
    if !isnothing(s.sites)
        for a in s.sites
            _release_allocator!(a)
        end
        s.sites = nothing
    end
    if !isnothing(s.envs) && environment_storage(s.envs) isa HostEnvStorage
        compact_environments!(
            s.envs;
            release_retired = environment_storage(s.envs) isa HostEnvStorage{DiskStorage},
        )
    end
    if !isnothing(s.left) && s.left.storage isa HostEnvStorage
        compact!(
            s.left.storage, tensor_slots(s.left.slots);
            release_retired = s.left.storage isa HostEnvStorage{DiskStorage},
        )
    end
    s.envs = nothing
    s.left = nothing
    s.key = nothing
    return s
end

# the previous environments are only reused for an excitation of the same structure
function cached_excitation_envs(s::ExcitationScratch, ϕ::QP)
    key = (ϕ.left_gs, ϕ.right_gs, auxiliaryspace(ϕ))
    isnothing(s.key) && return nothing
    (s.key[1] === key[1] && s.key[2] === key[2] && s.key[3] == key[3]) || return nothing
    return s.envs
end
function cache_excitation_envs!(s::ExcitationScratch, ϕ::QP, envs, left = nothing)
    s.key = (ϕ.left_gs, ϕ.right_gs, auxiliaryspace(ϕ))
    s.envs = envs
    s.left = left
    return s
end
# the left environments that go with `cached_excitation_envs`
cached_left_envs(s::ExcitationScratch, ϕ::QP) =
    isnothing(cached_excitation_envs(s, ϕ)) ? nothing : s.left

# the sites of the left quasiparticle environments, in a storage of their own
function left_qp_slots(exci::QP, H, storage::Union{DiskStorage, HostEnvStorage}, cached)
    isnothing(cached) || return cached
    storage = owned_storage(storage)
    slots = PeriodicVector(
        [allocate_GBL(storage, exci, H, exci, i) for i in 1:length(exci)]
    )
    return (; slots, storage)
end

"""
    EffectiveExcitationHamiltonian(operator, lenvs, renvs, energy; storage)

The effective Hamiltonian of a quasiparticle ansatz, which is applied to a quasiparticle state
by calling it. The quasiparticle environments that it builds for this are placed in `storage`,
which by default is the [`EnvironmentStorage`](@ref MPSKit.EnvironmentStorage) of the ground state
environments `lenvs` and `renvs`: [`DiskStorage`](@ref) if these are, and the heap otherwise.
Applying it repeatedly refreshes the environments in place and compacts them, so that the disk
space does not grow with the number of applications.

For `HostEnvStorage` / device-backed environments, tensors returned by `getslot` are borrowed
views valid only until the next slot mutation or cache eviction; callers must not hold them across
`setslot!` / `_add_to_slot!` calls, and device sweeps execute serially via `_excitation_scheduler`
so no concurrent reader observes an evicted or freed slot.
"""
struct EffectiveExcitationHamiltonian{TO, TGL, TGR, E, S <: EnvironmentStorage}
    operator::TO
    lenvs::TGL
    renvs::TGR
    energy::E
    storage::S
    scratch::ExcitationScratch
end
function EffectiveExcitationHamiltonian(
        operator, lenvs, renvs, energy; storage = environment_storage((lenvs, renvs))
    )
    return EffectiveExcitationHamiltonian(
        operator, lenvs, renvs, energy, storage, ExcitationScratch()
    )
end
# to allow Multiline checks
Base.length(H::EffectiveExcitationHamiltonian) = length(H.operator)
release!(H::EffectiveExcitationHamiltonian) = (release!(H.scratch); H)



function _run_qp_halves(f_left::FL, f_right::FR, scheduler) where {FL, FR}
    scheduler isa SerialScheduler && return (f_left(), f_right())
    # Run the left sweep on a spawned task and the right environments inline on the calling
    # task: avoids `Vector{Any}` and avoids `Base.promote_op` runtime inference overhead.
    # Wait on `left_task` on error so the caller never resets `halves_alloc[1]` while live.
    left_task = Defaults._spawn_with_config(f_left)
    right_res = try
        f_right()
    catch err
        try
            wait(left_task)
        catch
        end
        rethrow(err)
    end
    return (fetch(left_task), right_res)
end

function _sweep_batch_size(scheduler, L::Int)::Int
    nt = if hasfield(typeof(scheduler), :ntasks)
        raw = getfield(scheduler, :ntasks)
        raw isa Integer && raw > 0 ? Int(raw) : Threads.nthreads()
    elseif hasfield(typeof(scheduler), :chunking_args)
        ca = getfield(scheduler, :chunking_args)
        raw = hasfield(typeof(ca), :n) ? getfield(ca, :n) : nothing
        raw isa Integer && raw > 0 ? Int(raw) : Threads.nthreads()
    else
        Threads.nthreads()
    end
    return clamp(nt, 1, max(1, L))
end

function (H::EffectiveExcitationHamiltonian)(
        ϕ::QP, alg_environments = DefaultAlgorithm();
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[]
    )
    sched_eff = _excitation_scheduler(ϕ, scheduler)
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, ϕ.left_gs.AL[1]) : backend
    scratch = H.scratch
    halves_alloc, sites_alloc, alloc_token = _acquire_excitation_allocators!(
        scratch, ϕ, storagetype(ϕ), sched_eff
    )
    return try
        # a finite chain is swept serially, and fills the caches of the ground state environments
        # before the sites access them concurrently
        if ϕ isa FiniteQP
            leftenv(H.lenvs, length(ϕ), ϕ.left_gs; backend = backend_eff)
            rightenv(H.renvs, 1, ϕ.right_gs; backend = backend_eff)
        end

        # Only the right quasiparticle environments are stored: the sites are visited from left to
        # right, so the left ones can be generated on the way.
        # With `DiskStorage` the left environments are kept in a storage of their own, such that the
        # two halves never compact the same buffer, and the sweep refreshes them in place.
        cached = cached_excitation_envs(scratch, ϕ)
        left = H.storage isa DiskStorage ?
            left_qp_slots(ϕ, H.operator, H.storage, cached_left_envs(scratch, ϕ)) : nothing
        cp_left = allocator_checkpoint!(halves_alloc[1])
        cp_right = allocator_checkpoint!(halves_alloc[2])
        try
            halves_sched = ϕ isa FiniteQP ? SerialScheduler() : sched_eff
            f_left = () -> left_qp_sweep(
                ϕ, H.operator, alg_environments; lenvs = H.lenvs, backend = backend_eff,
                allocator = halves_alloc[1], left
            )
            f_right = () -> try
                right_qp_environments(
                    ϕ, H.operator, alg_environments; lenvs = H.lenvs, renvs = H.renvs,
                    backend = backend_eff, allocator = halves_alloc[2], envs = cached,
                    storage = H.storage
                )
            finally
                allocator_reset!(halves_alloc[2], cp_right)
            end
            left_res, qp_envs = _run_qp_halves(f_left, f_right, halves_sched)
            GBL, step = left_res
            cache_excitation_envs!(scratch, ϕ, qp_envs, left)

            ϕ′ = _excitation_sweep(
                H.operator, ϕ, H.energy, GBL, step, qp_envs, sched_eff;
                backend = backend_eff, allocators = sites_alloc, free_gbl = isnothing(left)
            )
            # all sites are done with the left environments, so they can be moved
            isnothing(left) || compact!(
                left.storage, tensor_slots(left.slots);
                release_retired = left.storage isa Union{DiskStorage, HostEnvStorage{DiskStorage}},
            )
            ϕ′
        finally
            allocator_reset!(halves_alloc[2], cp_right)
            allocator_reset!(halves_alloc[1], cp_left)
        end
    finally
        _release_excitation_allocators!(scratch, alloc_token)
    end
end

# Apply the effective Hamiltonian from left to right, where `GBL` is the left quasiparticle
# environment of the first site and `step` advances it. Only the sites that are being worked on
# hold on to their `GBL`.
function _excitation_sweep(
        H, ϕ, E, GBL, step, envs, scheduler; backend, allocators, free_gbl::Bool = false
    )
    ϕ′ = similar(ϕ)
    n_alloc = length(allocators)
    function apply(site, GBL)
        # Serialized device-backed sweeps pass a 1-tuple `(a2,)` so every site reuses one
        # pooled `CUDABufferAllocator` instead of retaining `L` per-site device buffers.
        alloc = allocators[n_alloc == 1 ? 1 : site]
        cp = allocator_checkpoint!(alloc)
        return try
            B′ = _effective_excitation_local_apply(
                site, ϕ, H, E[site], GBL, envs;
                backend, allocator = alloc, out_allocator = alloc
            )
            _qp_setindex!(ϕ′, B′, site, backend, alloc)
            alloc isa BufferAllocator && TensorOperations.tensorfree!(B′, alloc)
            return nothing
        finally
            allocator_reset!(alloc, cp)
        end
    end
    if scheduler isa SerialScheduler
        try
            for site in 1:length(ϕ)
                apply(site, GBL)
                if site < length(ϕ)
                    GBL_old = GBL
                    GBL = step(GBL_old, site)
                    free_gbl && _free_non_aliasing_gpu_tensor!(GBL_old, GBL)
                end
            end
        finally
            free_gbl && _free_non_aliasing_gpu_tensor!(GBL)
        end
    else
        # Process sites in bounded batches via the configured OhMyThreads scheduler so at most
        # `n_inflight` left environments are held live at once while honoring `scheduler`.
        L = length(ϕ)
        n_inflight = _sweep_batch_size(scheduler, L)
        batch_gbls = Vector{typeof(GBL)}(undef, n_inflight)
        batch_start = 1
        while batch_start <= L
            batch_end = min(L, batch_start + n_inflight - 1)
            nbatch = batch_end - batch_start + 1
            for j in 1:nbatch
                @inbounds batch_gbls[j] = GBL
                site = batch_start + j - 1
                site < L && (GBL = step(GBL, site))
            end
            let bs = batch_start
                tforeach(1:nbatch; scheduler) do j
                    apply(bs + j - 1, @inbounds batch_gbls[j])
                end
            end
            batch_start = batch_end + 1
        end
    end
    return ϕ′
end
function (H::Multiline{T})(
        ϕ::MultilineQP, alg_environments = DefaultAlgorithm(); kwargs...
    ) where {T <: EffectiveExcitationHamiltonian}
    return Multiline(map((x, y) -> x(y, alg_environments; kwargs...), parent(H), parent(ϕ)))
end

function effective_excitation_hamiltonian(H, ϕ, envs = environments(ϕ, H; storage = MemoryStorage()))
    E₀ = effective_excitation_renormalization_energy(H, ϕ, envs.leftenvs, envs.rightenvs)
    return effective_excitation_hamiltonian(H, ϕ, envs, E₀)
end
function effective_excitation_hamiltonian(
        H, ϕ, qp_envs, E, scheduler = Defaults.scheduler[];
        backend::AbstractBackend = DefaultBackend(), allocators = nothing
    )
    sched_eff = _excitation_scheduler(ϕ, scheduler)
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, ϕ.left_gs.AL[1]) : backend
    ϕ′ = similar(ϕ)
    # This is the site that fans out, so it is the one that reads the scheduler and derives
    # the allocator from it, unless every site brings its own (persistent) allocator
    shared = isnothing(allocators) ? default_allocator(ϕ.left_gs, sched_eff) : nothing
    cp_shared = isnothing(shared) ? nothing : allocator_checkpoint!(shared)
    try
        tforeach(1:length(ϕ); scheduler = sched_eff) do loc
            allocator = isnothing(allocators) ? shared : allocators[loc]
            cp_loc = isnothing(allocators) ? nothing : allocator_checkpoint!(allocator)
            try
                B′ = _effective_excitation_local_apply(
                    loc, ϕ, H, E[loc],
                    getslot(environment_storage(qp_envs), qp_envs.leftBenvs, loc, ϕ), qp_envs;
                    backend = backend_eff, allocator, out_allocator = allocator
                )
                _qp_setindex!(ϕ′, B′, loc, backend_eff, allocator)
                allocator isa BufferAllocator && TensorOperations.tensorfree!(B′, allocator)
            finally
                isnothing(allocators) || allocator_reset!(allocator, cp_loc)
            end
            return nothing
        end
    finally
        isnothing(shared) || allocator_reset!(shared, cp_shared)
        isnothing(shared) || _release_allocator!(shared)
    end
    return ϕ′
end

function effective_excitation_hamiltonian(
        H::MultilineMPO, ϕ::MultilineQP, envs = environments(ϕ, H; storage = MemoryStorage())
    )
    E₀ = map(
        effective_excitation_renormalization_energy, parent(H), parent(ϕ),
        parent(envs).leftenvs, parent(envs).rightenvs
    )
    return effective_excitation_hamiltonian(H, ϕ, envs, E₀)
end
function effective_excitation_hamiltonian(H::MultilineMPO, ϕ::MultilineQP, envs, E)
    return Multiline(
        map(effective_excitation_hamiltonian, parent(H), parent(ϕ), parent(envs), E)
    )
end

# Factorized Bosonic Jordan local application for `_effective_excitation_local_apply`:
# fuses Term 1 (`GL * B`) + Term 2 (`GBL * AR`) per active source channel `s`, applies
# `W.scalars` with zero contractions / zero `BraidingTensor` materialization and `W.tensors`
# at O(χ² d²), and contracts multi-edge destination accumulators `acc[k]` with `GR[k]` once
# per channel `k`; then handles Term 3 (`GL * AL * W * GBR`) identically.
# All 7 binary contractions are `@noinline` direct `TO.tensorcontract!` calls (matching
# `jordan_transfer.jl`) to avoid `@tensor` macro inference bloat on non-precompiled types.
@noinline function _jqp_contract_GL_B!(T_s, GL_s, B, backend, allocator)
    return TensorOperations.tensorcontract!(
        T_s, GL_s, ((1, 2), (3,)), false, B, ((1,), (2, 3, 4)), false,
        ((1, 2, 3), (4, 5)), One(), Zero(), backend, allocator
    )
end
@noinline function _jqp_contract_GBL_AR!(T_s, GBL_s, AR, backend, allocator)
    return TensorOperations.tensorcontract!(
        T_s, GBL_s, ((1, 2, 3), (4,)), false, AR, ((1,), (2, 3)), false,
        ((1, 2, 4), (3, 5)), One(), One(), backend, allocator
    )
end
@noinline function _jqp_contract_T_o!(dst, T_s, o, β, backend, allocator)
    return TensorOperations.tensorcontract!(
        dst, T_s, ((1, 4, 5), (2, 3)), false, o, ((1, 3), (2, 4)), false,
        ((1, 5, 4), (2, 3)), One(), β, backend, allocator
    )
end
@noinline function _jqp_contract_T_GR!(B′, src, GR_k, α, backend, allocator)
    return TensorOperations.tensorcontract!(
        B′, src, ((1, 3, 4), (5, 2)), false, GR_k, ((1, 2), (3,)), false,
        ((1, 2), (3, 4)), α, One(), backend, allocator
    )
end
@noinline function _jqp_contract_GL_AL!(U_s, GL_s, AL, backend, allocator)
    return TensorOperations.tensorcontract!(
        U_s, GL_s, ((1, 2), (3,)), false, AL, ((1,), (2, 3)), false,
        ((1, 2, 3), (4,)), One(), Zero(), backend, allocator
    )
end
@noinline function _jqp_contract_U_o!(dst, U_s, o, β, backend, allocator)
    return TensorOperations.tensorcontract!(
        dst, U_s, ((1, 4), (2, 3)), false, o, ((1, 3), (2, 4)), false,
        ((1, 4, 3), (2,)), One(), β, backend, allocator
    )
end
@noinline function _jqp_contract_U_GBR!(B′, src, GBR_k, α, backend, allocator)
    return TensorOperations.tensorcontract!(
        B′, src, ((1, 3), (4, 2)), false, GBR_k, ((1, 2), (3, 4)), false,
        ((1, 2), (3, 4)), α, One(), backend, allocator
    )
end

@noinline function _jordan_qp_edge_apply_left!(
        B′, T_s, o, GR_k, k::Int, accs, acc_written, in_count, ::Type{TT_acc}, backend, allocator
    ) where {TT_acc}
    if @inbounds(in_count[k]) == 1
        V_tmp = (space(T_s, 1) ⊗ space(GR_k, 2)' ⊗ space(B′, 2)) ← (domain(T_s)[1] ⊗ domain(T_s)[2])
        tmp = TensorOperations.tensoralloc(TT_acc, V_tmp, Val(true), allocator)
        try
            _jqp_contract_T_o!(tmp, T_s, o, Zero(), backend, allocator)
            _jqp_contract_T_GR!(B′, tmp, GR_k, One(), backend, allocator)
        finally
            TensorOperations.tensorfree!(tmp, allocator)
        end
    else
        acc = (@inbounds accs[k])::TT_acc
        β = @inbounds(acc_written[k]) ? One() : Zero()
        _jqp_contract_T_o!(acc, T_s, o, β, backend, allocator)
        @inbounds acc_written[k] = true
    end
    return nothing
end

@noinline function _jordan_qp_scalar_apply_left!(
        B′, T_s, c, GR_k, k::Int, accs, acc_written, in_count, ::Type{TT_acc}, backend, allocator
    ) where {TT_acc}
    if @inbounds(in_count[k]) == 1
        _jqp_contract_T_GR!(B′, T_s, GR_k, c, backend, allocator)
    else
        acc = (@inbounds accs[k])::TT_acc
        if @inbounds acc_written[k]
            _add_tensor!(acc, T_s, c)
        else
            isone(c) ? copy!(acc, T_s) : _scale_tensor!(acc, T_s, c)
            @inbounds acc_written[k] = true
        end
    end
    return nothing
end

@noinline function _jordan_qp_edge_apply_right!(
        B′, U_s, o, GBR_k, k::Int, accs, acc_written, in_count, ::Type{TT_acc}, backend, allocator
    ) where {TT_acc}
    if @inbounds(in_count[k]) == 1
        V_tmp = (space(U_s, 1) ⊗ space(GBR_k, 2)' ⊗ space(B′, 2)) ← domain(U_s)[1]
        tmp = TensorOperations.tensoralloc(TT_acc, V_tmp, Val(true), allocator)
        try
            _jqp_contract_U_o!(tmp, U_s, o, Zero(), backend, allocator)
            _jqp_contract_U_GBR!(B′, tmp, GBR_k, One(), backend, allocator)
        finally
            TensorOperations.tensorfree!(tmp, allocator)
        end
    else
        acc = (@inbounds accs[k])::TT_acc
        β = @inbounds(acc_written[k]) ? One() : Zero()
        _jqp_contract_U_o!(acc, U_s, o, β, backend, allocator)
        @inbounds acc_written[k] = true
    end
    return nothing
end

@noinline function _jordan_qp_scalar_apply_right!(
        B′, U_s, c, GBR_k, k::Int, accs, acc_written, in_count, ::Type{TT_acc}, backend, allocator
    ) where {TT_acc}
    if @inbounds(in_count[k]) == 1
        _jqp_contract_U_GBR!(B′, U_s, GBR_k, c, backend, allocator)
    else
        acc = (@inbounds accs[k])::TT_acc
        if @inbounds acc_written[k]
            _add_tensor!(acc, U_s, c)
        else
            isone(c) ? copy!(acc, U_s) : _scale_tensor!(acc, U_s, c)
            @inbounds acc_written[k] = true
        end
    end
    return nothing
end

function _jordan_qp_apply_edges_left!(
        B′, T_s, s::Int, W::JordanMPOTensor, GR, scalar_edges::Vector{UInt64}, tensor_edges::Vector{UInt64},
        accs, acc_written, in_count, ::Type{TT_acc}, backend, allocator
    ) where {TT_acc}
    m = @inbounds scalar_edges[s]
    while m != 0
        k = trailing_zeros(m) + 1
        m &= m - UInt64(1)
        _jordan_qp_scalar_apply_left!(
            B′, T_s, W.scalars[CartesianIndex(s, 1, 1, k)], GR[k], k,
            accs, acc_written, in_count, TT_acc, backend, allocator
        )
    end
    m = @inbounds tensor_edges[s]
    while m != 0
        k = trailing_zeros(m) + 1
        m &= m - UInt64(1)
        _jordan_qp_edge_apply_left!(
            B′, T_s, W.tensors[CartesianIndex(s, 1, 1, k)], GR[k], k,
            accs, acc_written, in_count, TT_acc, backend, allocator
        )
    end
    return nothing
end
function _jordan_qp_apply_edges_left!(
        B′, T_s, s::Int, ::JordanMPOTensor, GR, scalar_edges::Vector{<:Vector}, tensor_edges::Vector{<:Vector},
        accs, acc_written, in_count, ::Type{TT_acc}, backend, allocator
    ) where {TT_acc}
    for (k, c) in @inbounds scalar_edges[s]
        _jordan_qp_scalar_apply_left!(B′, T_s, c, GR[k], k, accs, acc_written, in_count, TT_acc, backend, allocator)
    end
    for (k, o) in @inbounds tensor_edges[s]
        _jordan_qp_edge_apply_left!(B′, T_s, o, GR[k], k, accs, acc_written, in_count, TT_acc, backend, allocator)
    end
    return nothing
end

function _jordan_qp_apply_edges_right!(
        B′, U_s, s::Int, W::JordanMPOTensor, GBR, scalar_edges::Vector{UInt64}, tensor_edges::Vector{UInt64},
        accs, acc_written, in_count, ::Type{TT_acc}, backend, allocator
    ) where {TT_acc}
    m = @inbounds scalar_edges[s]
    while m != 0
        k = trailing_zeros(m) + 1
        m &= m - UInt64(1)
        _jordan_qp_scalar_apply_right!(
            B′, U_s, W.scalars[CartesianIndex(s, 1, 1, k)], GBR[k], k,
            accs, acc_written, in_count, TT_acc, backend, allocator
        )
    end
    m = @inbounds tensor_edges[s]
    while m != 0
        k = trailing_zeros(m) + 1
        m &= m - UInt64(1)
        _jordan_qp_edge_apply_right!(
            B′, U_s, W.tensors[CartesianIndex(s, 1, 1, k)], GBR[k], k,
            accs, acc_written, in_count, TT_acc, backend, allocator
        )
    end
    return nothing
end
function _jordan_qp_apply_edges_right!(
        B′, U_s, s::Int, ::JordanMPOTensor, GBR, scalar_edges::Vector{<:Vector}, tensor_edges::Vector{<:Vector},
        accs, acc_written, in_count, ::Type{TT_acc}, backend, allocator
    ) where {TT_acc}
    for (k, c) in @inbounds scalar_edges[s]
        _jordan_qp_scalar_apply_right!(B′, U_s, c, GBR[k], k, accs, acc_written, in_count, TT_acc, backend, allocator)
    end
    for (k, o) in @inbounds tensor_edges[s]
        _jordan_qp_edge_apply_right!(B′, U_s, o, GBR[k], k, accs, acc_written, in_count, TT_acc, backend, allocator)
    end
    return nothing
end

@noinline function _jordan_qp_local_apply_left!(
        B′::TensorMap{TB, S, 2, 2},
        B::TensorMap{<:Any, S, 2, 2},
        GL::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        GR::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        W::JordanMPOTensor{<:Any, S},
        GBL::BlockTensorMap{<:TensorMap, <:Any, S, 2, 2},
        AR::TensorMap{<:Any, S, 2, 1},
        has_left::Bool,
        in_count::Vector{Int}, tensor_edges, scalar_edges,
        backend, allocator
    ) where {TB, S}
    n_src, n_dst = size(W, 1), size(W, 4)
    T_left = promote_type(
        TB, scalartype(GL), scalartype(B), scalartype(W), scalartype(GBL), scalartype(AR)
    )
    M_left = TensorKit.similarstoragetype(storagetype(B′), T_left)
    TT_left = tensormaptype(S, 3, 2, M_left)

    cp1 = allocator_checkpoint!(allocator)
    accs_l = Vector{Union{Nothing, TT_left}}(nothing, n_dst)
    written_l = falses(n_dst)
    try
        for k in 1:n_dst
            if @inbounds(in_count[k]) >= 2
                V_acc = (space(B′, 1) ⊗ space(GR[k], 2)' ⊗ space(B′, 2)) ← (domain(B)[1] ⊗ domain(B)[2])
                @inbounds accs_l[k] = TensorOperations.tensoralloc(TT_left, V_acc, Val(true), allocator)
            end
        end
        for s in 1:n_src
            _has_active_edges(s, tensor_edges, scalar_edges) || continue
            cp_s = allocator_checkpoint!(allocator)
            GL_s = GL[s]
            V_Ts = (space(GL_s, 1) ⊗ space(GL_s, 2) ⊗ space(B, 2)) ← (domain(B)[1] ⊗ domain(B)[2])
            T_s = TensorOperations.tensoralloc(TT_left, V_Ts, Val(true), allocator)
            try
                _jqp_contract_GL_B!(T_s, GL_s, B, backend, allocator)
                has_left && _jqp_contract_GBL_AR!(T_s, GBL[s], AR, backend, allocator)
                _jordan_qp_apply_edges_left!(
                    B′, T_s, s, W, GR, scalar_edges, tensor_edges,
                    accs_l, written_l, in_count, TT_left, backend, allocator
                )
            finally
                TensorOperations.tensorfree!(T_s, allocator)
                allocator_reset!(allocator, cp_s)
            end
        end
        for k in 1:n_dst
            if @inbounds(in_count[k]) >= 2 && @inbounds(written_l[k])
                acc = (@inbounds accs_l[k])::TT_left
                cp_k = allocator_checkpoint!(allocator)
                try
                    _jqp_contract_T_GR!(B′, acc, GR[k], One(), backend, allocator)
                finally
                    allocator_reset!(allocator, cp_k)
                end
            end
        end
    finally
        for k in 1:n_dst
            acc = @inbounds accs_l[k]
            acc === nothing || TensorOperations.tensorfree!(acc, allocator)
        end
        allocator_reset!(allocator, cp1)
    end
    return B′
end

@noinline function _jordan_qp_local_apply_right!(
        B′::TensorMap{TB, S, 2, 2},
        GL::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        W::JordanMPOTensor{<:Any, S},
        GBR::BlockTensorMap{<:TensorMap, <:Any, S, 2, 2},
        AL::TensorMap{<:Any, S, 2, 1},
        in_count::Vector{Int}, tensor_edges, scalar_edges,
        backend, allocator
    ) where {TB, S}
    n_src, n_dst = size(W, 1), size(W, 4)
    T_right = promote_type(TB, scalartype(GL), scalartype(AL), scalartype(W))
    M_right = TensorKit.similarstoragetype(storagetype(B′), T_right)
    TT_right = tensormaptype(S, 3, 1, M_right)

    cp3 = allocator_checkpoint!(allocator)
    accs_r = Vector{Union{Nothing, TT_right}}(nothing, n_dst)
    written_r = falses(n_dst)
    try
        for k in 1:n_dst
            if @inbounds(in_count[k]) >= 2
                V_acc = (space(B′, 1) ⊗ space(GBR[k], 2)' ⊗ space(B′, 2)) ← domain(AL)[1]
                @inbounds accs_r[k] = TensorOperations.tensoralloc(TT_right, V_acc, Val(true), allocator)
            end
        end
        for s in 1:n_src
            _has_active_edges(s, tensor_edges, scalar_edges) || continue
            cp_s = allocator_checkpoint!(allocator)
            GL_s = GL[s]
            V_Us = (space(GL_s, 1) ⊗ space(GL_s, 2) ⊗ space(AL, 2)) ← domain(AL)[1]
            U_s = TensorOperations.tensoralloc(TT_right, V_Us, Val(true), allocator)
            try
                _jqp_contract_GL_AL!(U_s, GL_s, AL, backend, allocator)
                _jordan_qp_apply_edges_right!(
                    B′, U_s, s, W, GBR, scalar_edges, tensor_edges,
                    accs_r, written_r, in_count, TT_right, backend, allocator
                )
            finally
                TensorOperations.tensorfree!(U_s, allocator)
                allocator_reset!(allocator, cp_s)
            end
        end
        for k in 1:n_dst
            if @inbounds(in_count[k]) >= 2 && @inbounds(written_r[k])
                acc = (@inbounds accs_r[k])::TT_right
                cp_k = allocator_checkpoint!(allocator)
                try
                    _jqp_contract_U_GBR!(B′, acc, GBR[k], One(), backend, allocator)
                finally
                    allocator_reset!(allocator, cp_k)
                end
            end
        end
    finally
        for k in 1:n_dst
            acc = @inbounds accs_r[k]
            acc === nothing || TensorOperations.tensorfree!(acc, allocator)
        end
        allocator_reset!(allocator, cp3)
    end
    return B′
end

function _jordan_qp_local_apply!(B′, B, GL, GR, W::JordanMPOTensor, GBL, AR, has_left::Bool, GBR, AL, has_right::Bool, backend, allocator)
    if size(W, 4) <= 64
        in_count, tensor_edges, scalar_edges = _jordan_edge_plan_mask(W, Val(:left))
        _jordan_qp_local_apply_left!(B′, B, GL, GR, W, GBL, AR, has_left, in_count, tensor_edges, scalar_edges, backend, allocator)
        has_right && _jordan_qp_local_apply_right!(B′, GL, W, GBR, AL, in_count, tensor_edges, scalar_edges, backend, allocator)
    else
        in_count, tensor_edges, scalar_edges = _jordan_edge_plan_adj(W, Val(:left))
        _jordan_qp_local_apply_left!(B′, B, GL, GR, W, GBL, AR, has_left, in_count, tensor_edges, scalar_edges, backend, allocator)
        has_right && _jordan_qp_local_apply_right!(B′, GL, W, GBR, AL, in_count, tensor_edges, scalar_edges, backend, allocator)
    end
    return B′
end

function _local_apply_hamiltonian_terms!(
        ::Bosonic,
        B′::TensorMap{<:Any, S, 2, 2},
        B::TensorMap{<:Any, S, 2, 2},
        GL::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        GR::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        W::JordanMPOTensor{<:Any, S},
        GBL::BlockTensorMap{<:TensorMap, <:Any, S, 2, 2},
        AR::TensorMap{<:Any, S, 2, 1},
        has_left::Bool,
        GBR::BlockTensorMap{<:TensorMap, <:Any, S, 2, 2},
        AL::TensorMap{<:Any, S, 2, 1},
        has_right::Bool,
        backend, allocator
    ) where {S}
    return _jordan_qp_local_apply!(
        B′, B, GL, GR, W, GBL, AR, has_left, GBR, AL, has_right, backend, allocator
    )
end

@noinline function _local_apply_hamiltonian_terms!(
        ::Bosonic, B′, B, GL, GR, W, GBL, AR, has_left::Bool, GBR, AL, has_right::Bool,
        backend, allocator
    )
    @tensor backend = backend allocator = allocator B′[-1 -2; -3 -4] += GL[-1 5; 4] * B[4 2; -3 1] * W[5 -2; 2 3] * GR[1 3; -4]
    if has_left
        @tensor backend = backend allocator = allocator B′[-1 -2; -3 -4] += GBL[-1 4; -3 5] * AR[5 2; 1] * W[4 -2; 2 3] * GR[1 3; -4]
    end
    if has_right
        @tensor backend = backend allocator = allocator B′[-1 -2; -3 -4] += GL[-1 2; 1] * AL[1 3; 4] * W[2 -2; 3 5] * GBR[4 5; -3 -4]
    end
    return B′
end

@noinline function _local_apply_hamiltonian_terms!(
        ::BraidingStyle, B′, B, GL, GR, W, GBL, AR, has_left::Bool, GBR, AL, has_right::Bool,
        backend, allocator
    )
    @plansor backend = backend allocator = allocator B′[-1 -2; -3 -4] += GL[-1 5; 4] * B[4 2; -3 1] * W[5 -2; 2 3] * GR[1 3; -4]
    if has_left
        @plansor backend = backend allocator = allocator B′[-1 -2; -3 -4] += GBL[-1 4; -3 5] * AR[5 2; 1] * W[4 -2; 2 3] * GR[1 3; -4]
    end
    if has_right
        @plansor backend = backend allocator = allocator B′[-1 -2; -3 -4] += GL[-1 2; 1] * AL[1 3; 4] * W[2 -2; 3 5] * GBR[4 5; -3 -4]
    end
    return B′
end

function _effective_excitation_local_apply(
        site, ϕ, H::MPOHamiltonian, E::Number, GBL, envs;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        out_allocator = DefaultAllocator()
    )
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, ϕ.left_gs.AL[site]) : backend
    GL = leftenv(envs.leftenvs, site, ϕ.left_gs; backend = backend_eff, allocator)
    GR = rightenv(envs.rightenvs, site, ϕ.right_gs; backend = backend_eff, allocator)

    # Allocate `B` in scratch when possible, then materialize destination `B′` in `out_allocator`.
    B = _qp_getindex(ϕ, site, backend_eff, allocator)
    B′ = try
        T_out = VectorInterface.promote_scale(B, -E)
        M_out = TensorKit.similarstoragetype(storagetype(B), T_out)
        TT_out = tensormaptype(spacetype(B), numout(B), numin(B), M_out)
        dst = out_allocator isa BufferAllocator ?
            TensorOperations.tensoralloc(TT_out, space(B), Val(true), out_allocator) :
            TT_out(undef, space(B))
        _scale_tensor!(dst, B, -E)
    catch
        allocator isa BufferAllocator && TensorOperations.tensorfree!(B, allocator)
        rethrow()
    end

    W = H[site]
    has_left = site > 1 || ϕ isa InfiniteQP
    has_right = site < length(ϕ.left_gs) || ϕ isa InfiniteQP
    AR = ϕ.right_gs.AR[site]
    AL = ϕ.left_gs.AL[site]
    GBR = getslot(environment_storage(envs), envs.rightBenvs, site, ϕ)

    try
        _local_apply_hamiltonian_terms!(
            BraidingStyle(sectortype(B)), B′, B, GL, GR, W, GBL, AR, has_left, GBR, AL, has_right,
            backend_eff, allocator
        )
    finally
        allocator isa BufferAllocator && TensorOperations.tensorfree!(B, allocator)
    end

    return B′
end

@noinline function _local_apply_mpo_terms(
        ::Bosonic, B, GL, GR, W, GBL, AR, AL, GBR, backend, allocator
    )
    @tensor backend = backend allocator = allocator Tloc[-1 -2; -3 -4] := GL[-1 5; 4] * B[4 2; -3 1] * W[5 -2; 2 3] * GR[1 3; -4]
    @tensor backend = backend allocator = allocator Tloc[-1 -2; -3 -4] += GBL[-1 4; -3 5] * AR[5 2; 1] * W[4 -2; 2 3] * GR[1 3; -4]
    @tensor backend = backend allocator = allocator Tloc[-1 -2; -3 -4] += GL[-1 2; 1] * AL[1 3; 4] * W[2 -2; 3 5] * GBR[4 5; -3 -4]
    return Tloc
end

@noinline function _local_apply_mpo_terms(
        ::BraidingStyle, B, GL, GR, W, GBL, AR, AL, GBR, backend, allocator
    )
    @plansor backend = backend allocator = allocator Tloc[-1 -2; -3 -4] := GL[-1 5; 4] * B[4 2; -3 1] * W[5 -2; 2 3] * GR[1 3; -4]
    @plansor backend = backend allocator = allocator Tloc[-1 -2; -3 -4] += GBL[-1 4; -3 5] * AR[5 2; 1] * W[4 -2; 2 3] * GR[1 3; -4]
    @plansor backend = backend allocator = allocator Tloc[-1 -2; -3 -4] += GL[-1 2; 1] * AL[1 3; 4] * W[2 -2; 3 5] * GBR[4 5; -3 -4]
    return Tloc
end

function _effective_excitation_local_apply(
        site, ϕ, H::MPO, E::Number, GBL, envs;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        out_allocator = DefaultAllocator()
    )
    left_gs = ϕ.left_gs
    right_gs = ϕ.right_gs
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, left_gs.AL[site]) : backend

    B = _qp_getindex(ϕ, site, backend_eff, allocator)
    GL = leftenv(envs.leftenvs, site, ϕ.left_gs; backend = backend_eff, allocator)
    GR = rightenv(envs.rightenvs, site, ϕ.right_gs; backend = backend_eff, allocator)

    T = try
        _local_apply_mpo_terms(
            BraidingStyle(sectortype(B)), B, GL, GR, H[site], GBL,
            right_gs.AR[site], left_gs.AL[site],
            getslot(environment_storage(envs), envs.rightBenvs, site, ϕ),
            backend_eff, allocator
        )
    finally
        allocator isa BufferAllocator && TensorOperations.tensorfree!(B, allocator)
    end

    if out_allocator isa BufferAllocator
        dst = TensorOperations.tensoralloc(typeof(T), space(T), Val(true), out_allocator)
        _scale_tensor!(dst, T, inv(E))
        _free_non_aliasing_gpu_tensor!(T, dst)
        return dst
    end
    return _scale_tensor!(T, inv(E))
end

function effective_excitation_renormalization_energy(H, ϕ, lenvs, renvs)
    ψ_left = ϕ.left_gs
    ψ_right = ϕ.right_gs
    backend_eff = _with_cached_cutensor(DefaultBackend(), ψ_left.AC[1])
    E = Vector{promote_type(scalartype(ϕ), scalartype(H))}(undef, length(ϕ))
    for i in eachindex(E)
        E[i] = contract_mpo_expval(
            ψ_left.AC[i], leftenv(lenvs, i, ψ_left; backend = backend_eff), H[i],
            rightenv(lenvs, i, ψ_left; backend = backend_eff); backend = backend_eff
        )
        if istopological(ϕ)
            E[i] += contract_mpo_expval(
                ψ_right.AC[i], leftenv(renvs, i, ψ_right; backend = backend_eff), H[i],
                rightenv(renvs, i, ψ_right; backend = backend_eff); backend = backend_eff
            )
            E[i] /= 2
        end
    end
    return E
end
