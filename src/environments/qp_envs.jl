# environments that hold the right quasiparticle environments, i.e. `rightBenvs`, `rightenvs`
# and `storage`
abstract type AbstractRightQPEnvironments <: AbstractMPSEnvironments end

"""
    RightQPEnvironments <: AbstractRightQPEnvironments

The part of [`InfiniteQPEnvironments`](@ref) that has to be stored for applying the effective
Hamiltonian, which visits the sites from left to right and generates the left quasiparticle
environments on the way. See [`environments`](@ref) for the full set.
"""
struct RightQPEnvironments{A, B, S <: EnvironmentStorage} <: AbstractRightQPEnvironments
    rightBenvs::PeriodicVector{A}
    leftenvs::B
    rightenvs::B
    storage::S
end

compact_environments!(envs::RightQPEnvironments; kwargs...) =
    compact!(envs.storage, tensor_slots(envs.rightBenvs); kwargs...)

"""
    InfiniteQPEnvironments <: AbstractRightQPEnvironments

Environments for an infinite QP-MPO-QP combination. These solve the corresponding fixedpoint equations:
```math
GLs[i] * T_BL[i] + GBLs[i] * T_RL[i] = GBLs[i + 1]
T_BR[i] * GRs[i] + T_LR[i] * GBRs[i] = GBRs[i - 1]
```
where `T_BL`, `T_BR`, `T_RL` and `T_LR` are the (regularized) transfer matrix operators on a given site for `B-O-AL`, `B-O-AR`, `AR-O-AL` and `AL-O-AR` respectively.
"""
struct InfiniteQPEnvironments{A, B, S <: EnvironmentStorage} <: AbstractRightQPEnvironments
    leftBenvs::PeriodicVector{A}
    rightBenvs::PeriodicVector{A}

    leftenvs::B
    rightenvs::B

    storage::S # where `leftBenvs` and `rightBenvs` live
end
InfiniteQPEnvironments(leftBenvs, rightBenvs, leftenvs, rightenvs) =
    InfiniteQPEnvironments(leftBenvs, rightBenvs, leftenvs, rightenvs, MemoryStorage())

environment_storage(envs::Union{RightQPEnvironments, InfiniteQPEnvironments}) = envs.storage

function compact_environments!(envs::InfiniteQPEnvironments; kwargs...)
    # `leftenvs` and `rightenvs` own their storage
    return compact!(envs.storage, tensor_slots(envs.leftBenvs, envs.rightBenvs); kwargs...)
end

Base.length(envs::InfiniteQPEnvironments) = length(envs.leftenvs)

function leftenv(envs::InfiniteQPEnvironments, site::Int, state; kwargs...)
    return leftenv(envs.leftenvs, site, state; kwargs...)
end
function rightenv(envs::InfiniteQPEnvironments, site::Int, state; kwargs...)
    return rightenv(envs.rightenvs, site, state; kwargs...)
end

# Quasiparticle environments follow the ground state in whether they can be held by a `DiskStorage`
supports_diskstorage(x::QP) = supports_diskstorage(x.left_gs)
supports_diskstorage(x::MultilineQP) = supports_diskstorage(x.data[1])

function environments(
        exci::Union{InfiniteQP, MultilineQP}, operator::Union{InfiniteMPO, InfiniteMPOHamiltonian, MultilineMPO}, above = exci;
        lenvs = environments(exci.left_gs, operator, exci.left_gs; storage = MemoryStorage()),
        renvs = istopological(exci) ? environments(exci.right_gs, operator, exci.right_gs; storage = MemoryStorage()) : lenvs,
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        storage::EnvironmentStorage = default_storage(exci, operator, above), kwargs...
    )
    # `backend` and `scheduler` are named explicitly so that they are not swept into
    # `environment_alg`'s keyword arguments, which describe the linear solver. Same
    # convention as `recalculate!`. Pass `DefaultAlgorithm` through so the inner overload
    # calls `resolve_environment_solver` exactly once (preserving explicit `basis` specs).
    alg = DefaultAlgorithm(; kwargs...)
    return environments(exci, operator, above, alg; lenvs, renvs, backend, scheduler, storage)
end

function environments(
        qp::MultilineQP, operator::MultilineMPO, above, alg; lenvs, renvs = lenvs,
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        storage::EnvironmentStorage = default_storage(qp, operator, above)
    )
    (rows = size(qp, 1)) == size(operator, 1) || throw(ArgumentError("Incompatible sizes"))
    envs = map(1:rows) do row
        return environments(
            qp[row], operator[row], qp[row], alg; lenvs = lenvs[row], renvs = renvs[row],
            backend, scheduler, storage
        )
    end
    return Multiline(PeriodicVector(envs))
end

# `envs`: environments of a previous excitation of the same structure, whose storage is reused
# `allocators`: a dedicated scratch allocator for each of the two halves, kept by the caller
function _qp_benvs(exci, H, lenvs, renvs, envs, storage)
    if isnothing(envs)
        storage = owned_storage(storage)
        _log_env_storage(:qp, storage)
        lBs = PeriodicVector(
            [allocate_GBL(storage, exci, H, exci, i) for i in 1:length(exci)]
        )
        rBs = PeriodicVector(
            [allocate_GBR(storage, exci, H, exci, i) for i in 1:length(exci)]
        )
        return InfiniteQPEnvironments(lBs, rBs, lenvs, renvs, storage)
    end
    return InfiniteQPEnvironments(envs.leftBenvs, envs.rightBenvs, lenvs, renvs, envs.storage)
end
# the right environments only, reusing the storage of `envs` if given
function right_qp_environments(
        exci::QP, H, alg = DefaultAlgorithm(); lenvs, renvs, envs = nothing,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        storage::EnvironmentStorage = MemoryStorage()
    )
    if isnothing(envs)
        storage = owned_storage(storage)
        _log_env_storage(:right_qp, storage)
        rBs = PeriodicVector(
            [allocate_GBR(storage, exci, H, exci, i) for i in 1:length(exci)]
        )
    else
        rBs, storage = envs.rightBenvs, envs.storage
    end
    exci isa InfiniteQP && H isa InfiniteMPO && istopological(exci) &&
        @warn "there is a phase ambiguity in topologically nontrivial statmech excitations"
    envs = RightQPEnvironments(rBs, lenvs, renvs, storage)
    solver = exci isa InfiniteQP ?
        resolve_environment_solver(alg, exci, H, exci; storage = envs.storage) : nothing
    compute_rightenvs!(envs, exci, H, exci, solver; backend, allocator)
    compact_environments!(
        envs;
        release_retired = envs.storage isa Union{DiskStorage, HostEnvStorage{DiskStorage}},
    )
    return envs
end

# the left environment on the first site and the function that advances it, see `_left_sweep`
# If `left = (; slots, storage)` is given, the environments of all sites are written into `slots`
# as they are generated, and it is these tensors that are returned. The caller has to compact
# `storage` after they are done with them.
function left_qp_sweep(
        exci::QP, H, alg = DefaultAlgorithm(); lenvs, left = nothing,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    storage = isnothing(left) ? environment_storage(lenvs) : left.storage
    solver = exci isa InfiniteQP ?
        resolve_environment_solver(alg, exci, H, exci; storage) : nothing
    GBL₀ = allocate_GBL(exci, H, exci, 1)
    GBL, step = _left_sweep(exci, H, lenvs, solver, GBL₀; backend, allocator)
    isnothing(left) && return GBL, step
    (; slots, storage) = left
    stored_step(GBL, pos) = _setslot_free_old!(storage, slots, pos + 1, step(GBL, pos))
    return _setslot_free_old!(storage, slots, 1, GBL), stored_step
end

_half_allocator(exci, ::Nothing, half) = default_allocator(exci.left_gs, SerialScheduler())
_half_allocator(exci, allocators, half) = allocators[half]

function environments(
        exci::InfiniteQP, H::InfiniteMPOHamiltonian, above, alg; lenvs, renvs = lenvs,
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        allocators = nothing, envs = nothing, storage::EnvironmentStorage = default_storage(exci, H, above)
    )
    envs = _qp_benvs(exci, H, lenvs, renvs, envs, storage)
    solver = resolve_environment_solver(alg, exci, H, exci; storage = envs.storage)

    # concurrency depends on scheduler, but each half takes its own dedicated scratch allocator
    sched_eff = _excitation_scheduler(exci, scheduler)
    tforeach(1:2; scheduler = sched_eff) do half
        allocator = _half_allocator(exci, allocators, half)
        if isone(half)
            compute_leftenvs!(envs, exci, H, above, solver; backend, allocator)
        else
            compute_rightenvs!(envs, exci, H, above, solver; backend, allocator)
        end
        return nothing
    end
    compact_environments!(
        envs;
        release_retired = envs.storage isa Union{DiskStorage, HostEnvStorage{DiskStorage}},
    )

    return envs
end

# regularization of trivial excitations
function regularize_GBL!(GBL, exci::InfiniteQP, ids, pos::Int; allocator = DefaultAllocator())
    (istrivial(exci) && !isempty(ids)) || return GBL
    ρ_left = l_RL(exci.left_gs, pos + 1)
    ρ_right = r_RL(exci.left_gs, pos)
    reg_alloc = _has_device_storage(GBL) ? allocator : DefaultAllocator()
    for i in ids
        regularize!(GBL[i], ρ_right, ρ_left; allocator = reg_alloc)
    end
    return GBL
end
function regularize_GBR!(GBR, exci::InfiniteQP, ids, pos::Int; allocator = DefaultAllocator())
    (istrivial(exci) && !isempty(ids)) || return GBR
    ρ_left = l_LR(exci.left_gs, pos)
    ρ_right = r_LR(exci.left_gs, pos - 1)
    reg_alloc = _has_device_storage(GBR) ? allocator : DefaultAllocator()
    for i in ids
        regularize!(GBR[i], ρ_left, ρ_right; allocator = reg_alloc)
    end
    return GBR
end

# Free a temporary residual tensor inside `KrylovKit.ConvergenceInfo` once its norm has been checked.
@inline function _free_convhist_residual!(convhist, protected...)
    (isnothing(convhist) || !hasproperty(convhist, :residual)) && return nothing
    r = getproperty(convhist, :residual)
    isnothing(r) && return nothing
    _free_non_aliasing_gpu_tensor!(r, protected...)
    return nothing
end

# Store `x` in `slots[idx]` and free `x` when the storage copied/staged it instead of storing `x`
# (and it does not alias `stored` or `keep`). For `MemoryStorage`, `slots[idx]` becomes `x` itself,
# so the *previous* slot tensor (when non-aliasing with `stored` and `keep`) is freed instead.
function _setslot_free_old!(storage::EnvironmentStorage, slots, idx, x; free_x::Bool = true, keep = nothing)
    old = storage isa MemoryStorage ? (@inbounds slots[idx]) : nothing
    stored = setslot!(storage, slots, idx, x)
    if storage isa MemoryStorage
        if !isnothing(old)
            _free_non_aliasing_gpu_tensor!(old, stored, keep)
        end
    elseif free_x
        _free_non_aliasing_gpu_tensor!(x, stored, keep)
    end
    return stored
end

# Shared canonical QP transfer steps (propagating env with β=Zero() + kicked-bond source with β=One())
function _qp_alloc_out(ref, V, T_out)
    M = TensorKit.similarstoragetype(storagetype(ref), T_out)
    return _transfer_tensortype(V, M)(undef, V)
end

function _qp_transfer_left(GBL, GL, O, A_prop, B, Ab, α; backend, allocator)
    V = _transfer_left_space(space(GBL), O, A_prop, Ab)
    if !isnothing(V) && _transfer_left_space(space(GL), O, B, Ab) == V
        T_out = promote_type(
            _transfer_scalartype(GBL, O, A_prop, Ab),
            _transfer_scalartype(GL, O, B, Ab),
            typeof(α),
        )
        GBL′ = _qp_alloc_out(GBL, V, T_out)
        transfer_left!(GBL′, GBL, O, A_prop, Ab, α, Zero(); backend, allocator)
        transfer_left!(GBL′, GL, O, B, Ab, α, One(); backend, allocator)
        return GBL′
    end
    t1 = GBL * TransferMatrix(A_prop, O, Ab; backend, allocator) * α
    GBL′ = nothing
    GBL′ = try
        t2 = GL * TransferMatrix(B, O, Ab; backend, allocator) * α
        try
            GBL′ = t1 + t2
        finally
            _free_non_aliasing_gpu_tensor!(t2, GBL′)
        end
    finally
        _free_non_aliasing_gpu_tensor!(t1, GBL′)
    end
    res = nothing
    return try
        res = convert(typeof(GBL), GBL′)
    finally
        _free_non_aliasing_gpu_tensor!(GBL′, res)
    end
end

function _qp_transfer_right(GBR, GR, O, A_prop, B, Ab, α; backend, allocator)
    V = _transfer_right_space(space(GBR), O, A_prop, Ab)
    if !isnothing(V) && _transfer_right_space(space(GR), O, B, Ab) == V
        T_out = promote_type(
            _transfer_scalartype(GBR, O, A_prop, Ab),
            _transfer_scalartype(GR, O, B, Ab),
            typeof(α),
        )
        GBR′ = _qp_alloc_out(GBR, V, T_out)
        transfer_right!(GBR′, GBR, O, A_prop, Ab, α, Zero(); backend, allocator)
        transfer_right!(GBR′, GR, O, B, Ab, α, One(); backend, allocator)
        return GBR′
    end
    t1 = TransferMatrix(A_prop, O, Ab; backend, allocator) * GBR * α
    GBR′ = nothing
    GBR′ = try
        t2 = TransferMatrix(B, O, Ab; backend, allocator) * GR * α
        try
            GBR′ = t1 + t2
        finally
            _free_non_aliasing_gpu_tensor!(t2, GBR′)
        end
    finally
        _free_non_aliasing_gpu_tensor!(t1, GBR′)
    end
    res = nothing
    return try
        res = convert(typeof(GBR), GBR′)
    finally
        _free_non_aliasing_gpu_tensor!(GBR′, res)
    end
end

function _update_qp_right_slot!(
        storage::HostEnvStorage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α;
        backend, allocator
    )
    if _is_device_storage(TensorKit.storagetype(GBR))
        return _update_qp_right_dev_slot!(
            storage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α; backend, allocator
        )
    end
    _invalidate_host_env_dev_slot!(slots, dst_idx)
    return _update_qp_right_slot!(
        storage.backing, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α; backend, allocator
    )
end
function _update_qp_right_slot!(
        storage::EnvironmentStorage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α;
        backend, allocator
    )
    if (storage isa DiskStorage || storage isa MemoryStorage) && GBR isa Union{TensorMap, BlockTensorMap}
        V = _transfer_right_space(space(GBR), O, A_prop, Ab)
        if !isnothing(V) && _transfer_right_space(space(GR), O, B, Ab) == V
            T_out = promote_type(
                _transfer_scalartype(GBR, O, A_prop, Ab),
                _transfer_scalartype(GR, O, B, Ab),
                typeof(α),
            )
            y = slots[dst_idx]
            if y !== GBR && space(y) == V && promote_type(scalartype(y), T_out) === scalartype(y)
                transfer_right!(y, GBR, O, A_prop, Ab, α, Zero(); backend, allocator)
                transfer_right!(y, GR, O, B, Ab, α, One(); backend, allocator)
                return y
            end
            if storage isa DiskStorage
                TT = _transfer_tensortype(V, TensorKit.similarstoragetype(storagetype(GBR), T_out))
                if space(y) != V && TT <: eltype(slots) && TensorKit.storagetype(TT) <: Vector && isbitstype(T_out)
                    y′ = allocate_tensor(storage, TT, V)
                    transfer_right!(y′, GBR, O, A_prop, Ab, α, Zero(); backend, allocator)
                    transfer_right!(y′, GR, O, B, Ab, α, One(); backend, allocator)
                    return (slots[dst_idx] = y′)
                end
            end
        end
    end
    GBR′ = _qp_transfer_right(GBR, GR, O, A_prop, B, Ab, α; backend, allocator)
    return _setslot_free_old!(storage, slots, dst_idx, GBR′; keep = GBR)
end

function _with_qp_site(f::F, exci::QP, pos::Int, backend, allocator) where {F}
    cp_b = allocator_checkpoint!(allocator)
    B = _qp_getindex(exci, pos, backend, allocator)
    return try
        f(B)
    finally
        allocator isa BufferAllocator && TensorOperations.tensorfree!(B, allocator)
        allocator_reset!(allocator, cp_b)
    end
end

# Precondition for `HostEnvStorage`: `dst` returned by `getslot` is cache-resident and
# `setslot!` writes through without racing concurrent threads (GPU sweeps run serially via
# `_excitation_scheduler`).
function _add_to_slot!(storage::EnvironmentStorage, slots, idx, delta)
    dst = getslot(storage, slots, idx, delta)
    if promote_type(scalartype(dst), scalartype(delta)) === scalartype(dst)
        _add_tensor!(dst, delta, One())
        return storage isa HostEnvStorage ? setslot!(storage, slots, idx, dst) : dst
    end
    sum_t = dst + delta
    return try
        _setslot_free_old!(storage, slots, idx, sum_t; keep = delta)
    catch
        _free_non_aliasing_gpu_tensor!(sum_t, dst, delta)
        rethrow()
    end
end

# The left environments are generated by a sweep: `_left_sweep` returns the environment on the
# first site, together with the function that obtains the one on site `pos + 1` from the one on
# site `pos`. Users that traverse the unit cell from left to right therefore never need to hold
# on to more than one of them.
function _left_sweep(
        exci::InfiniteQP, H::InfiniteMPOHamiltonian, lenvs, alg, GBL₀;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    ids = findall(Base.Fix1(isidentitylevel, H), 2:(size(H[1], 1) - 1)) .+ 1
    AL, AR = exci.left_gs.AL, exci.right_gs.AR
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, AL[1]) : backend
    phase = cis(-exci.momentum)

    function step(GBL, pos)
        GL = leftenv(lenvs, pos, exci.left_gs; backend = backend_eff, allocator)
        GBL′ = _with_qp_site(exci, pos, backend_eff, allocator) do B
            _qp_transfer_left(GBL, GL, H[pos], AR[pos], B, AL[pos], phase; backend = backend_eff, allocator)
        end
        return regularize_GBL!(GBL′, exci, ids, pos; allocator)
    end

    # push through unitcell to obtain the inhomogeneity (free intermediate step tensors on GPU)
    GBL = zerovector!(GBL₀)
    GBL₁ = nothing
    GBL₁ = try
        for pos in 1:length(exci)
            GBL_next = step(GBL, pos)
            _free_non_aliasing_gpu_tensor!(GBL, GBL_next)
            GBL = GBL_next
        end
        # solve the fixed point equation
        GBL₁ = left_excitation_transfer_system(GBL, H, exci; solver = alg, backend = backend_eff, allocator)
    finally
        _free_non_aliasing_gpu_tensor!(GBL, GBL₁)
    end

    return GBL₁, step
end

function compute_leftenvs!(
        envs::InfiniteQPEnvironments, exci::InfiniteQP, H, above, alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    lBs = envs.leftBenvs
    GBL, step = _left_sweep(exci, H, envs.leftenvs, alg, allocate_GBL(exci, H, exci, 1); backend, allocator)
    try
        _setslot_free_old!(envs.storage, lBs, 1, GBL)
    catch
        _free_non_aliasing_gpu_tensor!(GBL)
        rethrow()
    end
    for pos in 1:(length(exci) - 1)
        GBL_next = step(getslot(envs.storage, lBs, pos, exci), pos)
        try
            _setslot_free_old!(envs.storage, lBs, pos + 1, GBL_next)
        catch
            _free_non_aliasing_gpu_tensor!(GBL_next)
            rethrow()
        end
    end
    return envs
end

function compute_rightenvs!(
        envs::AbstractRightQPEnvironments, exci::InfiniteQP, H::InfiniteMPOHamiltonian, above, alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    rBs, renvs = envs.rightBenvs, envs.rightenvs
    ids = findall(Base.Fix1(isidentitylevel, H), 2:(size(H[1], 1) - 1)) .+ 1
    AL, AR = exci.left_gs.AL, exci.right_gs.AR
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, AL[1]) : backend
    phase = cis(exci.momentum)

    # push through unitcell to obtain the inhomogeneity
    _zero_slot!(envs.storage, rBs, lastindex(rBs), exci)
    for pos in length(exci):-1:1
        GR = rightenv(renvs, pos, exci.right_gs; backend = backend_eff, allocator)
        GBR = _with_qp_site(exci, pos, backend_eff, allocator) do B
            _update_qp_right_slot!(
                envs.storage, rBs, pos - 1, getslot(envs.storage, rBs, pos, exci), GR, H[pos], AL[pos], B, AR[pos], phase;
                backend = backend_eff, allocator
            )
        end
        if istrivial(exci) && !isempty(ids)
            regularize_GBR!(GBR, exci, ids, pos; allocator)
            envs.storage isa HostEnvStorage && setslot!(envs.storage, rBs, pos - 1, GBR)
        end
    end

    # solve the fixed point equation
    GBR_rhs = getslot(envs.storage, rBs, lastindex(rBs), exci)
    GBR = right_excitation_transfer_system(GBR_rhs, H, exci; solver = alg, backend = backend_eff, allocator)
    # Note: for `HostEnvStorage`, `GBR_rhs` is cache-resident (must not be freed directly);
    # for `MemoryStorage`, `_setslot_free_old!` frees the overwritten `rBs[end]` tensor.
    try
        _setslot_free_old!(envs.storage, rBs, lastindex(rBs), GBR)
    catch
        _free_non_aliasing_gpu_tensor!(GBR, GBR_rhs)
        rethrow()
    end

    # push the solution through the unitcell.
    # `owns_cur` is `false` for the initial cache-resident `getslot` tensor so we never hold an
    # evictable `HostEnvStorage` slot reference across `_add_to_slot!` or free a cache slot.
    rB_cur = getslot(envs.storage, rBs, lastindex(rBs), exci)
    owns_cur = false
    try
        for i in length(exci):-1:2
            V = _transfer_right_space(space(rB_cur), H[i], AL[i], AR[i])
            rB_next = if isnothing(V)
                tm_out = TransferMatrix(AL[i], H[i], AR[i]; backend = backend_eff, allocator) * rB_cur
                res = nothing
                try
                    res = tm_out * phase
                finally
                    _free_non_aliasing_gpu_tensor!(tm_out, res)
                end
            else
                T_out = promote_type(_transfer_scalartype(rB_cur, H[i], AL[i], AR[i]), typeof(phase))
                dst = _qp_alloc_out(rB_cur, V, T_out)
                try
                    transfer_right!(
                        dst, rB_cur, H[i], AL[i], AR[i], phase, Zero();
                        backend = backend_eff, allocator
                    )
                catch
                    _free_non_aliasing_gpu_tensor!(dst)
                    rethrow()
                end
            end
            try
                regularize_GBR!(rB_next, exci, ids, i; allocator)
                _add_to_slot!(envs.storage, rBs, i - 1, rB_next)
            catch
                _free_non_aliasing_gpu_tensor!(rB_next)
                rethrow()
            end
            owns_cur && _free_non_aliasing_gpu_tensor!(rB_cur, rB_next)
            rB_cur = rB_next
            owns_cur = true
        end
    finally
        owns_cur && _free_non_aliasing_gpu_tensor!(rB_cur)
    end

    return envs
end

function environments(
        exci::FiniteQP, H::FiniteMPOHamiltonian, above = exci, alg = nothing;
        lenvs = environments(exci.left_gs, H, exci.left_gs; storage = MemoryStorage()),
        renvs = istopological(exci) ? environments(exci.right_gs, H, exci.right_gs; storage = MemoryStorage()) : lenvs,
        backend::AbstractBackend = DefaultBackend(), allocators = nothing, envs = nothing,
        storage::EnvironmentStorage = default_storage(exci, H, above)
    )
    # the sweeps below are serial, so a single allocator serves the whole chain
    allocator = _half_allocator(exci, allocators, 1)

    #construct lBE
    # TODO: should not have to be periodic
    envs = _qp_benvs(exci, H, lenvs, renvs, envs, storage)
    lBs = envs.leftBenvs

    GBL, step = _left_sweep(exci, H, lenvs, nothing, allocate_GBL(exci, H, exci, 1); backend, allocator)
    try
        _setslot_free_old!(envs.storage, lBs, 1, GBL)
    catch
        _free_non_aliasing_gpu_tensor!(GBL)
        rethrow()
    end
    for pos in 1:(length(exci) - 1)
        GBL_next = step(getslot(envs.storage, lBs, pos, exci), pos)
        try
            _setslot_free_old!(envs.storage, lBs, pos + 1, GBL_next)
        catch
            _free_non_aliasing_gpu_tensor!(GBL_next)
            rethrow()
        end
    end

    compute_rightenvs!(envs, exci, H, above, alg; backend, allocator)
    compact_environments!(
        envs;
        release_retired = envs.storage isa Union{DiskStorage, HostEnvStorage{DiskStorage}},
    )

    return envs
end

function _left_sweep(
        exci::FiniteQP, H::FiniteMPOHamiltonian, lenvs, alg, GBL₀;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    AL, AR = exci.left_gs.AL, exci.right_gs.AR
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, AL[1]) : backend
    function step(GBL, pos)
        GL = leftenv(lenvs, pos, exci.left_gs; backend = backend_eff, allocator)
        return _with_qp_site(exci, pos, backend_eff, allocator) do B
            _qp_transfer_left(GBL, GL, H[pos], AR[pos], B, AL[pos], One(); backend = backend_eff, allocator)
        end
    end
    return zerovector!(GBL₀), step
end

function compute_rightenvs!(
        envs::AbstractRightQPEnvironments, exci::FiniteQP, H::FiniteMPOHamiltonian, above, alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    rBs, renvs = envs.rightBenvs, envs.rightenvs
    AL, AR = exci.left_gs.AL, exci.right_gs.AR
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, AL[1]) : backend

    _zero_slot!(envs.storage, rBs, lastindex(rBs), exci)
    for pos in length(exci):-1:2
        GR = rightenv(renvs, pos, exci.right_gs; backend = backend_eff, allocator)
        _with_qp_site(exci, pos, backend_eff, allocator) do B
            _update_qp_right_slot!(
                envs.storage, rBs, pos - 1, getslot(envs.storage, rBs, pos, exci), GR, H[pos], AL[pos], B, AR[pos], One();
                backend = backend_eff, allocator
            )
        end
    end

    return envs
end

function environments(
        exci::InfiniteQP, O::InfiniteMPO, above, alg; lenvs, renvs,
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        allocators = nothing, envs = nothing, storage::EnvironmentStorage = default_storage(exci, O, above)
    )
    istopological(exci) &&
        @warn "there is a phase ambiguity in topologically nontrivial statmech excitations"
    envs = _qp_benvs(exci, O, lenvs, renvs, envs, storage)
    solver = resolve_environment_solver(alg, exci, O, exci; storage = envs.storage)

    # concurrency depends on scheduler, but each half takes its own dedicated scratch allocator
    sched_eff = _excitation_scheduler(exci, scheduler)
    tforeach(1:2; scheduler = sched_eff) do half
        allocator = _half_allocator(exci, allocators, half)
        if isone(half)
            compute_leftenvs!(envs, exci, O, above, solver; backend, allocator)
        else
            compute_rightenvs!(envs, exci, O, above, solver; backend, allocator)
        end
        return nothing
    end
    compact_environments!(
        envs;
        release_retired = envs.storage isa Union{DiskStorage, HostEnvStorage{DiskStorage}},
    )

    return envs
end

function _left_sweep(
        exci::InfiniteQP, O::InfiniteMPO, lenvs, alg, GBL₀;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    left_gs, right_gs = exci.left_gs, exci.right_gs

    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, left_gs.AL[1]) : backend
    regularization = map(1:length(exci)) do site
        GL = leftenv(lenvs, site, left_gs; backend = backend_eff, allocator)
        GR = rightenv(lenvs, site, left_gs; backend = backend_eff, allocator)
        return inv(contract_mpo_expval(left_gs.AC[site], GL, O[site], GR; backend = backend_eff, allocator))
    end

    # GBL[i] lives on the left MPO bond of site i. Applying site i therefore
    # produces an object in GBL[i + 1]. This matters when the MPO bond spaces
    # vary within the unit cell, as for a finite-ring shift MPO.
    function step(GBL, col)
        GL = leftenv(lenvs, col, left_gs; backend = backend_eff, allocator)
        α = regularization[col] * cis(-exci.momentum)
        return _with_qp_site(exci, col, backend_eff, allocator) do B
            _qp_transfer_left(GBL, GL, O[col], right_gs.AR[col], B, left_gs.AL[col], α; backend = backend_eff, allocator)
        end
    end

    # push through unitcell to obtain the inhomogeneity (free intermediate step tensors on GPU)
    gbl = zerovector!(GBL₀)
    sol = nothing
    GBL₁ = try
        for col in 1:length(exci)
            gbl_next = step(gbl, col)
            _free_non_aliasing_gpu_tensor!(gbl, gbl_next)
            gbl = gbl_next
        end

        # solve the fixed point equation
        T_RL = TransferMatrix(right_gs.AR, O, left_gs.AL; backend = backend_eff, allocator)
        lvec = nothing
        rvec = nothing
        try
            if istrivial(exci)
                if _has_device_storage(left_gs.C[0])
                    @plansor backend = backend_eff allocator = allocator r_reg[-1 -2; -3] :=
                        rightenv(lenvs, 0, left_gs)[-1 -2; 1] * conj(left_gs.C[0][-3; 1])
                    @plansor backend = backend_eff allocator = allocator l_reg[-1 -2; -3] :=
                        leftenv(lenvs, 1, left_gs)[-1 -2; 1] * left_gs.C[0][1; -3]
                    rvec = r_reg
                    lvec = l_reg
                else
                    @plansor r_reg[-1 -2; -3] := rightenv(lenvs, 0, left_gs)[-1 -2; 1] *
                        conj(left_gs.C[0][-3; 1])
                    @plansor l_reg[-1 -2; -3] := leftenv(lenvs, 1, left_gs)[-1 -2; 1] *
                        left_gs.C[0][1; -3]
                    rvec = r_reg
                    lvec = l_reg
                end
                T_RL = regularize(T_RL, lvec, rvec)
            end

            sol, convhist = linsolve(
                flip(T_RL), gbl, gbl, alg, 1,
                -cis(-length(exci) * exci.momentum) * prod(regularization)
            )
            try
                convhist.converged == 0 &&
                    @warn "GBL failed to converge: normres = $(convhist.normres)"
            finally
                _free_convhist_residual!(convhist, sol, gbl)
            end
        finally
            _free_non_aliasing_gpu_tensor!(lvec, sol, gbl)
            _free_non_aliasing_gpu_tensor!(rvec, sol, gbl)
        end
        sol
    finally
        _free_non_aliasing_gpu_tensor!(gbl, sol)
    end

    return GBL₁, step
end

function compute_rightenvs!(
        envs::AbstractRightQPEnvironments, exci::InfiniteQP, O::InfiniteMPO, above, alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    GBR, renvs = envs.rightBenvs, envs.rightenvs
    left_gs, right_gs = exci.left_gs, exci.right_gs

    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, left_gs.AL[1]) : backend
    regularization = map(1:length(exci)) do site
        GL = leftenv(renvs, site, right_gs; backend = backend_eff, allocator)
        GR = rightenv(renvs, site, right_gs; backend = backend_eff, allocator)
        return inv(contract_mpo_expval(right_gs.AC[site], GL, O[site], GR; backend = backend_eff, allocator))
    end

    # push through unitcell to obtain the inhomogeneity
    # GBR[i] lives on the right MPO bond of site i. Applying site i from the
    # right therefore produces an object in GBR[i - 1].
    _zero_slot!(envs.storage, GBR, lastindex(GBR), exci)
    for col in reverse(1:length(exci))
        GR = rightenv(renvs, col, right_gs; backend = backend_eff, allocator)
        α = regularization[col] * cis(exci.momentum)
        _with_qp_site(exci, col, backend_eff, allocator) do B
            _update_qp_right_slot!(
                envs.storage, GBR, col - 1, getslot(envs.storage, GBR, col, exci), GR, O[col], left_gs.AL[col], B, right_gs.AR[col], α;
                backend = backend_eff, allocator
            )
        end
    end

    # solve the fixed point equation
    T_LR = TransferMatrix(left_gs.AL, O, right_gs.AR; backend = backend_eff, allocator)
    lvec = nothing
    rvec = nothing
    gbr = getslot(envs.storage, GBR, lastindex(GBR), exci)
    GBRₙ = nothing
    try
        if istrivial(exci)
            if _has_device_storage(right_gs.C[0])
                @plansor backend = backend_eff allocator = allocator r_reg[-1 -2; -3] :=
                    rightenv(renvs, 0, right_gs)[1 -2; -3] * right_gs.C[0][-1; 1]
                @plansor backend = backend_eff allocator = allocator l_reg[-1 -2; -3] :=
                    conj(right_gs.C[0][-3; 1]) * leftenv(renvs, 1, right_gs)[-1 -2; 1]
                rvec = r_reg
                lvec = l_reg
            else
                @plansor r_reg[-1 -2; -3] := rightenv(renvs, 0, right_gs)[1 -2; -3] *
                    right_gs.C[0][-1; 1]
                @plansor l_reg[-1 -2; -3] := conj(right_gs.C[0][-3; 1]) *
                    leftenv(renvs, 1, right_gs)[-1 -2; 1]
                rvec = r_reg
                lvec = l_reg
            end
            T_LR = regularize(T_LR, lvec, rvec)
        end

        GBRₙ, convhist = linsolve(
            T_LR, gbr, gbr, alg, 1,
            -cis(length(exci) * exci.momentum) * prod(regularization)
        )
        try
            convhist.converged == 0 &&
                @warn "GBR failed to converge: normres = $(convhist.normres)"
        finally
            _free_convhist_residual!(convhist, GBRₙ, gbr)
        end
    finally
        _free_non_aliasing_gpu_tensor!(lvec, GBRₙ, gbr)
        _free_non_aliasing_gpu_tensor!(rvec, GBRₙ, gbr)
    end
    try
        _setslot_free_old!(envs.storage, GBR, lastindex(GBR), GBRₙ)
    catch
        _free_non_aliasing_gpu_tensor!(GBRₙ, gbr)
        rethrow()
    end

    # push the solution through the unitcell.
    # `owns_cur` is `false` for the initial cache-resident `getslot` tensor so we never hold an
    # evictable `HostEnvStorage` slot reference across `_add_to_slot!` or free a cache slot.
    right_cur = getslot(envs.storage, GBR, lastindex(GBR), exci)
    owns_cur = false
    try
        for col in reverse(2:length(exci))
            α = cis(exci.momentum) * regularization[col]
            V = _transfer_right_space(space(right_cur), O[col], left_gs.AL[col], right_gs.AR[col])
            right_next = if isnothing(V)
                tm_out = TransferMatrix(left_gs.AL[col], O[col], right_gs.AR[col]; backend = backend_eff, allocator) * right_cur
                res = nothing
                try
                    res = tm_out * α
                finally
                    _free_non_aliasing_gpu_tensor!(tm_out, res)
                end
            else
                T_out = promote_type(_transfer_scalartype(right_cur, O[col], left_gs.AL[col], right_gs.AR[col]), typeof(α))
                dst = _qp_alloc_out(right_cur, V, T_out)
                try
                    transfer_right!(
                        dst, right_cur, O[col], left_gs.AL[col], right_gs.AR[col], α, Zero();
                        backend = backend_eff, allocator
                    )
                catch
                    _free_non_aliasing_gpu_tensor!(dst)
                    rethrow()
                end
            end
            try
                _add_to_slot!(envs.storage, GBR, col - 1, right_next)
            catch
                _free_non_aliasing_gpu_tensor!(right_next)
                rethrow()
            end
            owns_cur && _free_non_aliasing_gpu_tensor!(right_cur, right_next)
            right_cur = right_next
            owns_cur = true
        end
    finally
        owns_cur && _free_non_aliasing_gpu_tensor!(right_cur)
    end

    return envs
end
