"""
    InfiniteEnvironments <: AbstractMPSEnvironments

Environments for an infinite MPS-MPO-MPS combination. These solve the corresponding fixedpoint equations:
```math
GLs[i] * T_LL[i] = λ GLs[i + 1]
T_RR[i] * GRs[i] = λ GRs[i - 1]
```
where `T_LL` and `T_RR` are the (regularized) transfer matrix operators on a give site for `AL-O-AL` and `AR-O-AR` respectively.
"""
struct InfiniteEnvironments{V <: GenericMPSTensor, S <: EnvironmentStorage} <: AbstractMPSEnvironments
    GLs::PeriodicVector{V}
    GRs::PeriodicVector{V}

    storage::S # where `GLs` and `GRs` live
    scratch::EnvironmentScratch # reused between recalculations
end
function InfiniteEnvironments(GLs, GRs, storage::EnvironmentStorage = MemoryStorage())
    storage = owned_storage(storage)
    _log_env_storage(:infinite, storage)
    stored(Gs) = PeriodicVector([instorage(storage, Gs[i]) for i in eachindex(Gs)])
    return InfiniteEnvironments(stored(GLs), stored(GRs), storage, EnvironmentScratch())
end

environment_storage(envs::InfiniteEnvironments) = envs.storage

function compact_environments!(envs::InfiniteEnvironments; kwargs...)
    return compact!(envs.storage, tensor_slots(envs.GLs, envs.GRs); kwargs...)
end

function release_environments!(envs::InfiniteEnvironments)
    return release_storage!(envs.storage, envs.scratch, envs.GLs, envs.GRs)
end

function memory_environments(envs::InfiniteEnvironments)
    _is_host_mem_copy(envs.storage) || return envs
    heap(Gs) = PeriodicVector(eltype(Gs)[copy(Gs[i]) for i in eachindex(Gs)])
    return InfiniteEnvironments(heap(envs.GLs), heap(envs.GRs), MemoryStorage(), EnvironmentScratch())
end

Base.length(envs::InfiniteEnvironments) = length(envs.GLs)

@inline function _check_slots_live(Gs)
    isempty(parent(Gs)) && throw(
        ArgumentError(
            "environments have been released (e.g. by release_environments! or changebonds envs_policy=:none); call recalculate!(envs, ψ, H, ψ) first"
        )
    )
    return nothing
end

# `backend`/`allocator` are accepted and ignored here: these environments are already
# materialised, so there is nothing to contract. They exist so that callers which do have an
# allocator (the derivatives) can pass it uniformly, without dispatching on environment type.
function leftenv(envs::InfiniteEnvironments, site::Int, state; kwargs...)
    _check_slots_live(envs.GLs)
    return getslot(envs.storage, envs.GLs, site, state)
end
function rightenv(envs::InfiniteEnvironments, site::Int, state; kwargs...)
    _check_slots_live(envs.GRs)
    return getslot(envs.storage, envs.GRs, site, state)
end

function environments(
        below::InfiniteMPS, operator::Union{InfiniteMPO, InfiniteMPOHamiltonian}, above;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        storage::EnvironmentStorage = default_storage(below, operator, above), kwargs...
    )
    # `backend`, `scheduler` and `storage` are named explicitly so that they are not swept into
    # `environment_alg`'s keyword arguments, which describe the linear solver.
    # Pass `DefaultAlgorithm(; kwargs...)` rather than pre-resolving so `recalculate!` resolves
    # once and preserves an explicit `basis = OrthonormalBasisSpec()` under `MPSKIT_KRYLOV_BASIS_STORAGE=1`.
    return environments(below, operator, above, DefaultAlgorithm(; kwargs...); timeroutput, backend, scheduler, storage)
end
function environments(
        below::InfiniteMPS, operator::Union{InfiniteMPO, InfiniteMPOHamiltonian}, above,
        alg;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        storage::EnvironmentStorage = default_storage(below, operator, above)
    )
    storage = owned_storage(storage)
    _log_env_storage(:infinite, storage)
    GLs, GRs = initialize_environments(below, operator, above; storage)
    envs = InfiniteEnvironments(GLs, GRs, storage, EnvironmentScratch())
    return recalculate!(envs, below, operator, above, alg; timeroutput, backend, scheduler)
end

function issamespace(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::Union{InfiniteMPO, InfiniteMPOHamiltonian}, above::InfiniteMPS
    )
    L = check_length(below, operator, above)
    (length(envs.GLs) == L && length(envs.GRs) == L) || return false
    for i in 1:L
        isassigned(parent(envs.GLs), i) && isassigned(parent(envs.GRs), i) || return false
        space(envs.GLs[i]) ==
            (
            left_virtualspace(below, i) ⊗ left_virtualspace(operator, i)' ←
                left_virtualspace(above, i)
        ) || return false
        space(envs.GRs[i]) ==
            (
            right_virtualspace(above, i) ⊗ right_virtualspace(operator, i) ←
                right_virtualspace(below, i)
        ) || return false
    end
    return true
end

function recalculate!(
        envs::InfiniteEnvironments, below,
        operator::Union{InfiniteMPO, InfiniteMPOHamiltonian}, above = below;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        kwargs...
    )
    # `backend` and `scheduler` are named explicitly so that they are not swept into
    # `environment_alg`'s keyword arguments, which describe the linear solver.
    return recalculate!(
        envs, below, operator, above, DefaultAlgorithm(; kwargs...); timeroutput, backend, scheduler
    )
end
function recalculate!(
        envs::InfiniteEnvironments, below::InfiniteMPS,
        operator::Union{InfiniteMPO, InfiniteMPOHamiltonian},
        above::InfiniteMPS, alg;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
    )
    Defaults._refresh_config_if_env_changed!()
    is_dev = is_device(TensorKit.storagetype(below)) || is_device(TensorKit.storagetype(above))
    return _with_memlog(:recalculate; is_dev, v_bytes = Defaults.memlog_enabled() ? _memlog_v_bytes(envs, below) : Int64(0)) do
        _recalculate_impl!(envs, below, operator, above, alg; timeroutput, backend, scheduler)
    end
end

function _recalculate_impl!(
        envs::InfiniteEnvironments, below::InfiniteMPS,
        operator::Union{InfiniteMPO, InfiniteMPOHamiltonian},
        above::InfiniteMPS, alg;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
    )
    alg = resolve_environment_solver(alg, below, operator, above; storage = envs.storage)
    if !issamespace(envs, below, operator, above)
        # Release old slots (and HostEnvStorage caches) before allocating new tensors so
        # we never hold 2× environment memory during a bond-dimension change (M12).
        # `release_environments!` empties `GLs`/`GRs`, leaving `envs` cleanly invalid
        # (`issamespace == false`) if `initialize_environments` throws.
        release_environments!(envs)
        GLs, GRs = initialize_environments(below, operator, above; storage = envs.storage)
        append!(parent(envs.GLs), parent(GLs))
        append!(parent(envs.GRs), parent(GRs))
    end

    backend = (backend isa DefaultBackend && !isempty(below.AL)) ?
        _with_cached_cutensor(backend, below.AL[1]) : backend
    tree_point = timer_treepoint(timeroutput)
    # concurrency depends on scheduler, but each half takes its own dedicated scratch allocator
    sched_eff = _env_scheduler(envs, below, scheduler)
    release_scratch = needs_eager_release(envs.storage, below, above)
    allocators = half_allocators!(envs.scratch, below, envs.storage)
    _recalculate_halves!(
        envs, below, operator, above, alg, allocators, sched_eff, release_scratch,
        backend, timeroutput, tree_point
    )
    finalize_sweep!(envs.storage, envs)

    return envs
end

function _recalculate_halves!(
        envs::InfiniteEnvironments, below::InfiniteMPS,
        operator::Union{InfiniteMPO, InfiniteMPOHamiltonian},
        above::InfiniteMPS, alg, allocators::Tuple{A1, A2}, sched_eff,
        release_scratch::Bool, backend::AbstractBackend, timeroutput, tree_point
    ) where {A1, A2}
    try
        tforeach(1:2; scheduler = sched_eff) do half
            allocator = allocators[half]
            sub_timeroutput = subtimer(timeroutput)
            try
                if isone(half)
                    @timeit sub_timeroutput "left_envs" compute_leftenvs!(
                        envs, below, operator, above, alg; backend, allocator
                    )
                else
                    @timeit sub_timeroutput "right_envs" compute_rightenvs!(
                        envs, below, operator, above, alg; backend, allocator
                    )
                end
            finally
                (release_scratch || Defaults.cpu_buffer_trim_mode() === :auto) &&
                    _release_allocator!(allocator)
            end
            merge_subtimer!(timeroutput, sub_timeroutput; tree_point)
        end
        normalize!(envs, below, operator, above; backend, allocator = allocators[1])
    finally
        if release_scratch || Defaults.cpu_buffer_trim_mode() === :auto
            foreach(_release_allocator!, allocators)
        end
    end
    return envs
end

# InfiniteMPO environments
# ------------------------
function initialize_environments(
        below::InfiniteMPS, operator::InfiniteMPO, above::InfiniteMPS = below;
        storage::EnvironmentStorage = MemoryStorage()
    )
    L = check_length(below, operator, above)
    GLs = PeriodicVector([randomize!(allocate_GL(storage, below, operator, above, i)) for i in 1:L])
    GRs = PeriodicVector([randomize!(allocate_GR(storage, below, operator, above, i)) for i in 1:L])
    return GLs, GRs
end

function compute_leftenvs!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPO, above::InfiniteMPS,
        alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    local λ
    with_solve_scope(envs.storage) do
        try
            # compute eigenvector
            T = TransferMatrix(above.AL, operator, below.AL; backend, allocator)
            is_dev = is_device(TensorKit.storagetype(below)) || is_device(TensorKit.storagetype(above))
            _check_slots_live(envs.GLs)
            GL_init = getslot(envs.storage, envs.GLs, 1, below)
            λ, GL, info = fixedpoint(flip(T), GL_init, :LM, alg, allocator)
            _store_slot_with_residuals!(envs.storage, envs.GLs, 1, GL, info, (GL, GL_init), is_dev)
            # push through unitcell
            for i in 2:length(operator)
                Tᵢ = TransferMatrix(above.AL[i - 1], operator[i - 1], below.AL[i - 1]; backend, allocator)
                update_slot!(envs.storage, envs.GLs, i, flip(Tᵢ), getslot(envs.storage, envs.GLs, i - 1, below))
            end
        finally
            trim_cache!(envs.storage, tensor_slots(envs.GLs))
        end
    end
    return λ, envs
end

function compute_rightenvs!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPO, above::InfiniteMPS,
        alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    local λ
    with_solve_scope(envs.storage) do
        try
            # compute eigenvector
            T = TransferMatrix(above.AR, operator, below.AR; backend, allocator)
            is_dev = is_device(TensorKit.storagetype(below)) || is_device(TensorKit.storagetype(above))
            _check_slots_live(envs.GRs)
            GR_init = getslot(envs.storage, envs.GRs, lastindex(envs.GRs), below)
            λ, GR, info = fixedpoint(T, GR_init, :LM, alg, allocator)
            _store_slot_with_residuals!(
                envs.storage, envs.GRs, lastindex(envs.GRs), GR, info, (GR, GR_init), is_dev
            )
            # push through unitcell
            for i in reverse(1:(length(operator) - 1))
                Tᵢ = TransferMatrix(above.AR[i + 1], operator[i + 1], below.AR[i + 1]; backend, allocator)
                update_slot!(envs.storage, envs.GRs, i, Tᵢ, getslot(envs.storage, envs.GRs, i + 1, below))
            end
        finally
            trim_cache!(envs.storage, tensor_slots(envs.GRs))
        end
    end
    return λ, envs
end

# normalization convention of the environments:
# - normalize the right environment to have norm 1
# - normalize the left environment to have overlap 1
# this avoids catastrophic blow-up of norms, while keeping the total normalized
# and does not lead to issues for negative overlaps and real entries.
function TensorKit.normalize!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPO, above::InfiniteMPS;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    if !isempty(operator)
        _check_slots_live(envs.GLs)
        _check_slots_live(envs.GRs)
    end
    for i in 1:length(operator)
        GR = getslot(envs.storage, envs.GRs, i, below)
        normalize!(GR)
        set_slot_block!(envs.storage, envs.GRs, i, 0, GR)
        λ = dot(below.C[i], C_projection(i, below, operator, above, envs; backend, allocator))
        GL = getslot(envs.storage, envs.GLs, i + 1, below)
        scale!(GL, inv(λ))
        set_slot_block!(envs.storage, envs.GLs, i + 1, 0, GL)
    end
    return envs
end

# InfiniteMPOHamiltonian environments
# -----------------------------------
function initialize_environments(
        below::InfiniteMPS, operator::InfiniteMPOHamiltonian, above::InfiniteMPS = below;
        storage::EnvironmentStorage = MemoryStorage()
    )
    L = check_length(above, operator, below)
    GLs = PeriodicVector([allocate_GL(storage, below, operator, above, i) for i in 1:L])
    GRs = PeriodicVector([allocate_GR(storage, below, operator, above, i) for i in 1:L])

    # GL = (1, 0, 0)
    GL = first(GLs)
    for i in 1:length(GL)
        if i == 1
            copy!(GL[i], isomorphism(storagetype(GL), space(GL[i])))
        else
            fill!(GL[i], zero(scalartype(GL)))
        end
    end

    # GR = (0, 0, 1)^T
    GR = last(GRs)
    for i in 1:length(GR)
        if i == length(GR)
            copy!(GR[i], isomorphism(storagetype(GR), space(GR[i])))
        else
            fill!(GR[i], zero(scalartype(GR)))
        end
    end

    return GLs, GRs
end

# The diagonal MPO entries `operator[site][i, 1, 1, i]` over the unit cell, for the transfer
# matrix of the linear problem of level `i`. Scalar multiples of the identity are kept as
# `BraidingTensor`s, and their scalars are factored out of the (linear) product transfer matrix
# into `λ`, such that `TransferMatrix(A, diag, A) * λ` is the transfer matrix of the diagonal.
@inline _diagonal_entry(W, K::CartesianIndex{4}) =
    haskey(W, K) ? _jordan_entry(W, K) : (W[K], One())

function _fill_diagonal_entries!(diag, operator::InfiniteMPOHamiltonian, K::CartesianIndex{4}, λ, start::Int)
    for site in start:length(operator)
        O, c = _diagonal_entry(operator[site], K)
        λ *= c
        if !(O isa eltype(diag))
            T = Base.promote_typejoin(eltype(diag), typeof(O))
            diag′ = Vector{T}(undef, length(operator))
            copyto!(diag′, 1, diag, 1, site - 1)
            diag′[site] = O
            return _fill_diagonal_entries!(diag′, operator, K, λ, site + 1)
        end
        diag[site] = O
    end
    return diag, λ
end

function _diagonal_entries(operator::InfiniteMPOHamiltonian, i::Int)
    K = CartesianIndex(i, 1, 1, i)
    λ = one(scalartype(operator))
    isempty(operator) && return Any[], λ
    O₁, c₁ = _diagonal_entry(operator[1], K)
    λ *= c₁
    diag = Vector{typeof(O₁)}(undef, length(operator))
    diag[1] = O₁
    return _fill_diagonal_entries!(diag, operator, K, λ, 2)
end

function _solve_env_level!(
        storage::EnvironmentStorage, slots, site::Int, level::Int, G_site,
        T, prev, alg, a₀, a₁, level_allocator, is_dev::Bool
    )
    # Publish a task-local reservation when the Krylov basis grows lazily on device so
    # downstream memory-aware selectors (e.g. blockwise transfer) can account for it.
    basis_reserve = (is_dev && hasproperty(alg, :basis) && alg.basis isa KrylovKit.OrthonormalBasisSpec) ?
        _krylov_basis_reserved_bytes(alg, _memlog_tensor_bytes(prev)) : Int64(0)
    return with_solve_scope(storage, slots, site, level, G_site, prev, is_dev) do rhs
        _with_krylov_basis_reservation(basis_reserve) do
            linsolve_scratch(T, rhs, prev, alg, a₀, a₁, level_allocator)
        end
    end
end

# Propagate only the boundary update `Δ = G_new - G_old` (with `G_old = 0` at the seed site
# after pass 1) along the diagonal `(index, 1, 1, index)` of `H`, accumulating into `G[site ± 1][index]`.
# Because all off-diagonal terms `j ≠ index` were already accumulated during pass 1, this produces
# the exact same environments as a second full `left_cyclethrough!`/`right_cyclethrough!` while:
# - stopping at the first site missing `(index, 1, 1, index)` (often 0 sites for sparse Jordan levels),
# - never overwriting the seed site (`site = L` for left, `site = 1` for right), and
# - performing zero off-diagonal MPO contractions (even on identity levels `index == vsize` / `1`).
function _left_cyclethrough_delta!(
        index::Int, GL,
        below::InfiniteMPS, H::InfiniteMPOHamiltonian, above::InfiniteMPS = below;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        storage::EnvironmentStorage = MemoryStorage(), is_dev::Bool = false,
    )
    L = length(GL)
    L > 1 || return GL
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, above.AL[1]) : backend
    K = CartesianIndex(index, 1, 1, index)
    haskey(H[1], K) || return GL
    with_solve_scope(storage) do
        src1 = getslot(storage, GL, 1, above)
        Δ = copy(src1[index])
        try
            for site in 1:(L - 1)
                W = H[site]
                haskey(W, K) || break
                O, c = _jordan_entry(W, K)
                dst_full = getslot(storage, GL, site + 1, above)
                if site < L - 1 && haskey(H[site + 1], K)
                    Δ_next = similar(dst_full[index])
                    try
                        transfer_left!(
                            Δ_next, Δ, O, above.AL[site], below.AL[site], c, Zero();
                            backend, allocator
                        )
                        add!(dst_full[index], Δ_next)
                        set_slot_block!(storage, GL, site + 1, index, dst_full[index])
                    catch
                        is_dev && _free_temp_gpu_tensor!(Δ_next)
                        rethrow()
                    end
                    is_dev && _free_temp_gpu_tensor!(Δ)
                    Δ = Δ_next
                else
                    # Final active site: accumulate directly into destination with no extra buffer.
                    transfer_left!(
                        dst_full[index], Δ, O, above.AL[site], below.AL[site], c, One();
                        backend, allocator
                    )
                    set_slot_block!(storage, GL, site + 1, index, dst_full[index])
                    break
                end
            end
        finally
            is_dev && _free_temp_gpu_tensor!(Δ)
        end
    end
    return GL
end

function _right_cyclethrough_delta!(
        index::Int, GR,
        below::InfiniteMPS, H::InfiniteMPOHamiltonian, above::InfiniteMPS = below;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        storage::EnvironmentStorage = MemoryStorage(), is_dev::Bool = false,
    )
    L = length(GR)
    L > 1 || return GR
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, above.AR[1]) : backend
    K = CartesianIndex(index, 1, 1, index)
    haskey(H[L], K) || return GR
    with_solve_scope(storage) do
        srcL = getslot(storage, GR, L, above)
        Δ = copy(srcL[index])
        try
            for site in L:-1:2
                W = H[site]
                haskey(W, K) || break
                O, c = _jordan_entry(W, K)
                dst_full = getslot(storage, GR, site - 1, above)
                if site > 2 && haskey(H[site - 1], K)
                    Δ_next = similar(dst_full[index])
                    try
                        transfer_right!(
                            Δ_next, Δ, O, above.AR[site], below.AR[site], c, Zero();
                            backend, allocator
                        )
                        add!(dst_full[index], Δ_next)
                        set_slot_block!(storage, GR, site - 1, index, dst_full[index])
                    catch
                        is_dev && _free_temp_gpu_tensor!(Δ_next)
                        rethrow()
                    end
                    is_dev && _free_temp_gpu_tensor!(Δ)
                    Δ = Δ_next
                else
                    # Final active site: accumulate directly into destination with no extra buffer.
                    transfer_right!(
                        dst_full[index], Δ, O, above.AR[site], below.AR[site], c, One();
                        backend, allocator
                    )
                    set_slot_block!(storage, GR, site - 1, index, dst_full[index])
                    break
                end
            end
        finally
            is_dev && _free_temp_gpu_tensor!(Δ)
        end
    end
    return GR
end

function compute_leftenvs!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPOHamiltonian, above::InfiniteMPS,
        alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    L = check_length(below, above, operator)
    GLs = envs.GLs
    _check_slots_live(GLs)
    vsize = length(first(GLs))

    @assert above === below "not implemented"

    ρ_left = l_LL(above)
    ρ_right = r_LL(above)

    # the start element
    # TODO: check if this is necessary
    # leftutil = similar(above.AL[1], space(GL[1], 2)[1])
    # fill_data!(leftutil, one)
    # @plansor backend = backend allocator = allocator GL[1][1][-1 -2; -3] = ρ_left[-1; -3] * leftutil[-2]

    with_solve_scope(envs.storage) do
        try
            (L > 1) && left_cyclethrough!(1, GLs, below, operator, above; backend, allocator, storage = envs.storage)
            is_dev = is_device(TensorKit.storagetype(below)) || is_device(TensorKit.storagetype(above))

            for i in 2:vsize
                GL1_init = getslot(envs.storage, GLs, 1, below)
                is_id = isidentitylevel(operator, i)
                level_allocator = (is_id && allocator isa BufferAllocator && is_dev) ?
                    DefaultAllocator() : allocator
                with_scratch_copy(GL1_init[i], level_allocator) do prev
                    zerovector!(GL1_init[i])
                    zero_slot_block!(envs.storage, GLs, 1, i, GL1_init)
                    left_cyclethrough!(i, GLs, below, operator, above; backend, allocator = level_allocator, storage = envs.storage)
                    GL1 = getslot(envs.storage, GLs, 1, below)

                    if is_id # identity matrices; do the hacky renormalization
                        T = regularize(TransferMatrix(above.AL, below.AL; backend, allocator = level_allocator), ρ_left, ρ_right)
                        convhist = _solve_env_level!(
                            envs.storage, GLs, 1, i, GL1, flip(T), prev, alg, 1, -1, level_allocator, is_dev
                        )
                        convhist.converged == 0 &&
                            @warn "GL$i failed to converge: normres = $(convhist.normres)"

                        (L > 1) && _left_cyclethrough_delta!(
                            i, GLs, below, operator, above;
                            backend, allocator = level_allocator, storage = envs.storage, is_dev
                        )

                        # go through the unitcell, again subtracting fixpoints
                        for site in 1:L
                            GL_s = getslot(envs.storage, GLs, site, above)
                            @plansor backend = backend allocator = level_allocator GL_s[i][-1 -2; -3] -= GL_s[i][1 -2; 2] *
                                r_LL(above, site - 1)[2; 1] * l_LL(above, site)[-1; -3]
                            set_slot_block!(envs.storage, GLs, site, i, GL_s[i])
                        end

                    else
                        if !isemptylevel(operator, i)
                            diag, λ = _diagonal_entries(operator, i)
                            T = TransferMatrix(above.AL, diag, below.AL; backend, allocator = level_allocator)
                            convhist = _solve_env_level!(
                                envs.storage, GLs, 1, i, GL1, flip(T), prev, alg, 1, -λ, level_allocator, is_dev
                            )
                            convhist.converged == 0 &&
                                @warn "GL$i failed to converge: normres = $(convhist.normres)"
                        end
                        (L > 1) && _left_cyclethrough_delta!(
                            i, GLs, below, operator, above;
                            backend, allocator = level_allocator, storage = envs.storage, is_dev
                        )
                    end
                end
            end
        finally
            trim_cache!(envs.storage, tensor_slots(GLs))
        end
    end

    return GLs
end

function left_cyclethrough!(
        index::Int, GL,
        below::InfiniteMPS, H::InfiniteMPOHamiltonian, above::InfiniteMPS = below;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        storage::EnvironmentStorage = MemoryStorage(),
    )
    # GL[site + 1][index] = ∑_{j ≤ index} GL[site][j] * T(AL, H[site][j, 1, 1, index], AL),
    # accumulated in place into the existing destination block, visiting only the nonzero
    # MPO entries and without materializing identities or slices of the environments
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, above.AL[1]) : backend
    with_solve_scope(storage) do
        for site in eachindex(GL)
            W = H[site]
            src = getslot(storage, GL, site, above)
            # for a single-site unit cell the destination is one of the sources
            dst_full = length(GL) == 1 ? src : getslot(storage, GL, site + 1, above)
            dst = length(GL) == 1 ? similar(src[index]) : dst_full[index]
            written = false
            for j in 1:index
                K = CartesianIndex(j, 1, 1, index)
                haskey(W, K) || continue
                O, c = _jordan_entry(W, K)
                transfer_left!(
                    dst, src[j], O, above.AL[site], below.AL[site], c, written ? One() : Zero();
                    backend, allocator
                )
                written = true
            end
            written || zerovector!(dst)
            if length(GL) == 1
                copy!(src[index], dst)
                _free_temp_gpu_tensor!(dst)
                set_slot_block!(storage, GL, site + 1, index, src[index])
            else
                set_slot_block!(storage, GL, site + 1, index, dst_full[index])
            end
        end
    end
    return GL
end

function compute_rightenvs!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPOHamiltonian, above::InfiniteMPS,
        alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    L = check_length(above, operator, below)
    GRs = envs.GRs
    _check_slots_live(GRs)
    vsize = length(last(GRs))

    @assert above === below "not implemented"

    ρ_left = l_RR(above)
    ρ_right = r_RR(above)

    # the start element
    # TODO: check if this is necessary
    # rightutil = similar(state.AL[1], space(GR[end], 2)[end])
    # fill_data!(rightutil, one)
    # @plansor backend = backend allocator = allocator GR[end][end][-1 -2; -3] = r_RR(state)[-1; -3] * rightutil[-2]

    with_solve_scope(envs.storage) do
        try
            (L > 1) && right_cyclethrough!(vsize, GRs, below, operator, above; backend, allocator, storage = envs.storage) # populate other sites
            is_dev = is_device(TensorKit.storagetype(below)) || is_device(TensorKit.storagetype(above))

            for i in (vsize - 1):-1:1
                GRend_init = getslot(envs.storage, GRs, lastindex(GRs), below)
                is_id = isidentitylevel(operator, i)
                level_allocator = (is_id && allocator isa BufferAllocator && is_dev) ?
                    DefaultAllocator() : allocator
                with_scratch_copy(GRend_init[i], level_allocator) do prev
                    zerovector!(GRend_init[i])
                    zero_slot_block!(envs.storage, GRs, lastindex(GRs), i, GRend_init)
                    right_cyclethrough!(i, GRs, below, operator, above; backend, allocator = level_allocator, storage = envs.storage)
                    GRend = getslot(envs.storage, GRs, lastindex(GRs), below)

                    if is_id # identity matrices; do the hacky renormalization
                        # subtract fixpoints
                        T = regularize(TransferMatrix(above.AR, below.AR; backend, allocator = level_allocator), ρ_left, ρ_right)
                        convhist = _solve_env_level!(
                            envs.storage, GRs, lastindex(GRs), i, GRend, T, prev, alg, 1, -1, level_allocator, is_dev
                        )
                        convhist.converged == 0 &&
                            @warn "GR$i failed to converge: normres = $(convhist.normres)"

                        L > 1 && _right_cyclethrough_delta!(
                            i, GRs, below, operator, above;
                            backend, allocator = level_allocator, storage = envs.storage, is_dev
                        )

                        # go through the unitcell, again subtracting fixpoints
                        for site in 1:L
                            GR_s = getslot(envs.storage, GRs, site, above)
                            @plansor backend = backend allocator = level_allocator GR_s[i][-1 -2; -3] -= GR_s[i][1 -2; 2] *
                                l_RR(above, site + 1)[2; 1] * r_RR(above, site)[-1; -3]
                            set_slot_block!(envs.storage, GRs, site, i, GR_s[i])
                        end
                    else
                        if !isemptylevel(operator, i)
                            diag, λ = _diagonal_entries(operator, i)
                            T = TransferMatrix(above.AR, diag, below.AR; backend, allocator = level_allocator)
                            convhist = _solve_env_level!(
                                envs.storage, GRs, lastindex(GRs), i, GRend, T, prev, alg, 1, -λ, level_allocator, is_dev
                            )
                            convhist.converged == 0 &&
                                @warn "GR$i failed to converge: normres = $(convhist.normres)"
                        end

                        (L > 1) && _right_cyclethrough_delta!(
                            i, GRs, below, operator, above;
                            backend, allocator = level_allocator, storage = envs.storage, is_dev
                        )
                    end
                end
            end
        finally
            trim_cache!(envs.storage, tensor_slots(GRs))
        end
    end

    return GRs
end

function right_cyclethrough!(
        index::Int, GR,
        below::InfiniteMPS, operator::InfiniteMPOHamiltonian, above::InfiniteMPS = below;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        storage::EnvironmentStorage = MemoryStorage(),
    )
    # GR[site - 1][index] = ∑_{j ≥ index} T(AR, H[site][index, 1, 1, j], AR) * GR[site][j],
    # accumulated in place (see `left_cyclethrough!`)
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, above.AR[1]) : backend
    with_solve_scope(storage) do
        for site in reverse(eachindex(GR))
            W = operator[site]
            src = getslot(storage, GR, site, above)
            dst_full = length(GR) == 1 ? src : getslot(storage, GR, site - 1, above)
            dst = length(GR) == 1 ? similar(src[index]) : dst_full[index]
            written = false
            for j in index:length(src)
                K = CartesianIndex(index, 1, 1, j)
                haskey(W, K) || continue
                O, c = _jordan_entry(W, K)
                transfer_right!(
                    dst, src[j], O, above.AR[site], below.AR[site], c, written ? One() : Zero();
                    backend, allocator
                )
                written = true
            end
            written || zerovector!(dst)
            if length(GR) == 1
                copy!(src[index], dst)
                _free_temp_gpu_tensor!(dst)
                set_slot_block!(storage, GR, site - 1, index, src[index])
            else
                set_slot_block!(storage, GR, site - 1, index, dst_full[index])
            end
        end
    end
    return GR
end

# no normalization necessary -- for consistant interface
function TensorKit.normalize!(
        envs::InfiniteEnvironments, below::InfiniteMPS,
        operator::InfiniteMPOHamiltonian, above::InfiniteMPS;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    return envs
end

# Transfer operations
# -------------------

function transfer_leftenv!(
        envs::InfiniteEnvironments, below, operator, above, site::Int;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    _check_slots_live(envs.GLs)
    T = TransferMatrix(
        above.AL[site - 1], operator[site - 1], below.AL[site - 1]; backend, allocator
    )
    update_slot!(envs.storage, envs.GLs, site, flip(T), getslot(envs.storage, envs.GLs, site - 1, below))
    return envs
end

function transfer_rightenv!(
        envs::InfiniteEnvironments, below, operator, above, site::Int;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    _check_slots_live(envs.GRs)
    T = TransferMatrix(
        above.AR[site + 1], operator[site + 1], below.AR[site + 1]; backend, allocator
    )
    update_slot!(envs.storage, envs.GRs, site, T, getslot(envs.storage, envs.GRs, site + 1, below))
    return envs
end
