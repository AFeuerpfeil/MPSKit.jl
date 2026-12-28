"""
    abstract type AbstractEnvironments end

Abstract supertype for all environment types.
"""
abstract type AbstractMPSEnvironments end

@doc """
    environments(below, operator, above, [alg]; kwargs...)
    environments(below, above)

Construct the environments for the `operator` sandwiched between the states `below` (bra) and `above` (ket).
The keyword arguments or `alg` struct can be used to control the settings needed for computing the environments.

# Storage

By default the environment tensors are stored in memory-mapped scratch files in
[`Defaults.envdir`](@ref MPSKit.Defaults.envdir), i.e. in [`DiskStorage`](@ref MPSKit.DiskStorage), where
that is supported (Julia 1.11 or later on Unix); elsewhere, and for tensors that cannot be mapped, they are
held in [`MemoryStorage`](@ref MPSKit.MemoryStorage). Use the keyword `storage` to choose, e.g.
`storage = MemoryStorage()`, or switch the default off with `MPSKit.Defaults.set_environment_storage!(:memory)`
or `MPSKIT_ENV_STORAGE=memory`, see [`Defaults.environment_storage`](@ref MPSKit.Defaults.environment_storage).
Known consequences: finite sweeps do not cache the prepared halves of the effective Hamiltonians in
`DiskStorage`, which costs about 9-10% of the time (and more allocations) in `DMRG` and `DMRG2`, and a scratch directory on a
`tmpfs` gives no memory benefit. Environments that algorithms construct for their own temporary use, such as for
`expectation_value`, `variance` and excitations, and the default environments of algorithms that use all sites at once
(`VUMPS`, `GradientGrassmann` with concurrent scheduler), are held in memory.

The two-argument form `environments(below, above)` (with two states) constructs the overlap environments, i.e. the operator-free environments between the bra `below` and the ket `above`.

!!! note
    The operator form requires an explicit `above`; there is no two-argument
    `environments(below, operator)` shorthand. Because a two-argument call is the overlap form,
    the second argument cannot be disambiguated between a ket (overlap) and an operator — this is
    genuinely undecidable for density matrices, where states and operators share a representation.
""" environments

"""
    compact_environments!(envs; kwargs...) -> Bool

Compact the storage of the environment tensors of `envs`, see [`compact!`](@ref MPSKit.compact!).
This is a no-op for environments that are kept in [`MemoryStorage`](@ref). Algorithms call this
in between sweeps, when no effective Hamiltonian is in use.
"""
compact_environments!(envs; kwargs...) = false

"""
    release_environments!(envs) -> Nothing

Release device memory and cached buffers owned by `envs` and mark it invalid for reuse without
recalculation (M12). On CPU, clears slot references where supported (e.g. `InfiniteEnvironments`)
and releases scratch allocators. Calling `release_environments!` on an already released object is
a safe no-op.
"""
release_environments!(envs) = nothing

"""
    issamespace(envs, below, operator, above) -> Bool

Return whether `envs` matches the virtual bond spaces of `(below, operator, above)`.
Generic fallback returns `true`; concrete environment types (e.g. `InfiniteEnvironments`,
`MultilineEnvironments`, and `MultipleEnvironments`) check all stored slots/rows/summands.
"""
issamespace(envs, args...) = true

# `MultilineEnvironments` (`Multiline{<:AbstractMPSEnvironments}`) is defined in `multiline_envs.jl`
# (owned by `mk-env-slots`), and `MultipleEnvironments` is defined after `abstract_envs.jl` in
# `multiple_envs.jl` (also owned by `mk-env-slots`). Dispatching `Multiline` and `LazySum` here
# avoids touching those files and keeps `issamespace` accurate for both.
function issamespace(
        envs::Multiline{<:AbstractMPSEnvironments},
        below::MultilineMPS, operator::MultilineMPO, above::MultilineMPS
    )
    rows = size(above, 1)
    rows == size(operator, 1) == size(below, 1) == size(envs, 1) || return false
    return all(1:rows) do row
        issamespace(envs[row], below[row + 1], operator[row], above[row])
    end
end
function issamespace(
        envs::AbstractMPSEnvironments, below, operator::LazySum, above = below
    )
    hasproperty(envs, :envs) || return true
    subenvs = getfield(envs, :envs)
    length(subenvs) == length(operator.ops) || return false
    return all(zip(subenvs, operator.ops)) do (se, subO)
        issamespace(se, below, subO, above)
    end
end

# Locking
# -------
Base.lock(f::Function, envs::AbstractMPSEnvironments) = lock(f, envs.lock)
Base.lock(envs::AbstractMPSEnvironments) = lock(envs.lock)
Base.unlock(envs::AbstractMPSEnvironments) = unlock(envs.lock);

# Allocating tensors
# ------------------
function allocate_GL(storage::EnvironmentStorage, bra::AbstractMPS, mpo::AbstractMPO, ket::AbstractMPS, i::Int)
    T = Base.promote_type(scalartype(bra), scalartype(mpo), scalartype(ket))
    M = TensorKit.promote_storagetype(T, eltype(mpo), eltype(bra), eltype(ket))
    S = TensorKit.check_spacetype(bra, mpo, ket)
    V = left_virtualspace(bra, i) ⊗ left_virtualspace(mpo, i)' ←
        left_virtualspace(ket, i)
    if V isa BlockTensorKit.TensorMapSumSpace
        TT = blocktensormaptype(S, numout(V), numin(V), M)
    else
        TT = tensormaptype(S, numout(V), numin(V), M)
    end
    return allocate_tensor(storage, TT, V)
end
allocate_GL(bra::AbstractMPS, mpo::AbstractMPO, ket::AbstractMPS, i::Int) =
    allocate_GL(MemoryStorage(), bra, mpo, ket, i)

function allocate_GR(storage::EnvironmentStorage, bra::AbstractMPS, mpo::AbstractMPO, ket::AbstractMPS, i::Int)
    T = Base.promote_type(scalartype(bra), scalartype(mpo), scalartype(ket))
    M = TensorKit.promote_storagetype(T, eltype(mpo), eltype(bra), eltype(ket))
    S = TensorKit.check_spacetype(bra, mpo, ket)
    V = right_virtualspace(ket, i) ⊗ right_virtualspace(mpo, i) ←
        right_virtualspace(bra, i)
    if V isa BlockTensorKit.TensorMapSumSpace
        TT = blocktensormaptype(S, numout(V), numin(V), M)
    else
        TT = tensormaptype(S, numout(V), numin(V), M)
    end
    return allocate_tensor(storage, TT, V)
end
allocate_GR(bra::AbstractMPS, mpo::AbstractMPO, ket::AbstractMPS, i::Int) =
    allocate_GR(MemoryStorage(), bra, mpo, ket, i)

function allocate_GBL(storage::EnvironmentStorage, bra::QP, mpo::AbstractMPO, ket::QP, i::Int)
    T = Base.promote_type(scalartype(bra), scalartype(mpo), scalartype(ket))
    M = TensorKit.promote_storagetype(T, eltype(mpo), eltype(bra), eltype(ket))
    S = TensorKit.check_spacetype(bra, mpo, ket)
    V = left_virtualspace(bra.left_gs, i) ⊗ left_virtualspace(mpo, i)' ←
        auxiliaryspace(ket)' ⊗ left_virtualspace(ket.right_gs, i)
    if V isa BlockTensorKit.TensorMapSumSpace
        TT = blocktensormaptype(S, numout(V), numin(V), M)
    else
        TT = tensormaptype(S, numout(V), numin(V), M)
    end
    return allocate_tensor(storage, TT, V)
end
allocate_GBL(bra::QP, mpo::AbstractMPO, ket::QP, i::Int) =
    allocate_GBL(MemoryStorage(), bra, mpo, ket, i)

function allocate_GBR(storage::EnvironmentStorage, bra::QP, mpo::AbstractMPO, ket::QP, i::Int)
    T = Base.promote_type(scalartype(bra), scalartype(mpo), scalartype(ket))
    M = TensorKit.promote_storagetype(T, eltype(mpo), eltype(bra), eltype(ket))
    S = TensorKit.check_spacetype(bra, mpo, ket)
    V = right_virtualspace(ket.left_gs, i) ⊗ right_virtualspace(mpo, i) ←
        auxiliaryspace(ket)' ⊗ right_virtualspace(bra.right_gs, i)
    if V isa BlockTensorKit.TensorMapSumSpace
        TT = blocktensormaptype(S, numout(V), numin(V), M)
    else
        TT = tensormaptype(S, numout(V), numin(V), M)
    end
    return allocate_tensor(storage, TT, V)
end
allocate_GBR(bra::QP, mpo::AbstractMPO, ket::QP, i::Int) =
    allocate_GBR(MemoryStorage(), bra, mpo, ket, i)

# Environment algorithms
# ----------------------
@inline function _default_env_krylovdim(below, above)
    return (_state_uses_device_storage(below) || _state_uses_device_storage(above)) ?
        Defaults.device_krylovdim : Defaults.krylovdim
end
@inline function _default_env_basis(below, above)
    if _state_uses_device_storage(below)
        return _device_default_basis_spec(TensorKit.storagetype(below))
    elseif _state_uses_device_storage(above)
        return _device_default_basis_spec(TensorKit.storagetype(above))
    else
        return KrylovKit.OrthonormalBasisSpec()
    end
end

@inline function _default_env_tol(below, operator, above)
    T = promote_type(scalartype(below), scalartype(operator), scalartype(above))
    R = real(T)
    return (R <: AbstractFloat && eps(R) > eps(Float64)) ?
        max(Defaults.tol, Defaults.default_tol(T)) : Defaults.tol
end

"""
    environment_alg(below, operator, above; kwargs...)

Determine an appropriate algorithm for computing the environments, based on the given `kwargs...`.
Defaults to `KrylovKit.OrthonormalBasisSpec()` on both CPU and device-backed states (opt in to
`KrylovKit.StridedBasisSpec()` on device-backed states via `MPSKIT_DEVICE_KRYLOV_BASIS=strided` /
[`Defaults.set_device_krylov_basis!`](@ref MPSKit.Defaults.set_device_krylov_basis!)), with
`Defaults.krylovdim` (`30`) on CPU and `Defaults.device_krylovdim` (`10`) on device-backed states.
When `tol` is omitted, `Float64`/`ComplexF64` (and higher precision) use `Defaults.tol` (`1e-10`),
while lower-precision scalar types (e.g. `Float32`/`ComplexF32`) use
`max(Defaults.tol, Defaults.default_tol(T))` so iterative solves do not stall at unreachable tolerances.
"""
function environment_alg(
        below::Union{InfiniteMPS, MultilineMPS}, operator::Union{InfiniteMPO, MultilineMPO},
        above::Union{InfiniteMPS, MultilineMPS};
        tol = _default_env_tol(below, operator, above), maxiter = Defaults.maxiter,
        krylovdim = _default_env_krylovdim(below, above),
        verbosity = Defaults.VERBOSE_NONE, eager = true,
        basis = _default_env_basis(below, above), kwargs...
    )
    return Arnoldi(; tol, maxiter, krylovdim, verbosity, eager, basis)
end
function environment_alg(
        below, operator::InfiniteMPOHamiltonian, above;
        tol = _default_env_tol(below, operator, above), maxiter = Defaults.maxiter,
        krylovdim = _default_env_krylovdim(below, above),
        verbosity = Defaults.VERBOSE_NONE,
        basis = _default_env_basis(below, above), kwargs...
    )
    max_krylovdim = ceil(Int, dim(left_virtualspace(above, 1)) * dim(left_virtualspace(below, 1)))
    return GMRES(; tol, maxiter, krylovdim = min(max_krylovdim, krylovdim), verbosity, basis)
end
function environment_alg(
        below::Union{InfiniteQP, MultilineQP}, operator::Union{InfiniteMPO, MultilineMPO},
        above::Union{InfiniteQP, MultilineQP};
        tol = _default_env_tol(below, operator, above), maxiter = Defaults.maxiter,
        krylovdim = _default_env_krylovdim(below, above),
        verbosity = Defaults.VERBOSE_NONE,
        basis = _default_env_basis(below, above), kwargs...
    )
    return GMRES(; tol, maxiter, krylovdim, verbosity, basis)
end

"""
    resolve_environment_solver(alg, below, operator, above; storage = MemoryStorage())

Resolve an environment algorithm `alg` into a concrete iterative solver for the given problem.
`DefaultAlgorithm`/`DynamicTol` configuration wrappers are translated via [`environment_alg`](@ref).

Basis precedence (highest to lowest):
1. Explicit `basis` passed via `alg_environments(; basis = ...)`, `environments(...; basis = ...)`,
   or a non-default basis on a concrete solver (e.g. `GMRES(; basis = StridedBasisSpec())`).
2. Storage-driven basis (`MmapBasisSpec` for `DiskStorage` with `!storage.failed`, or
   `HostStagedBasisSpec` for `HostEnvStorage` on device states) when
   [`Defaults.krylov_basis_storage`](@ref MPSKit.Defaults.krylov_basis_storage) is enabled
   (opt-in; default `false`).
3. Device/CPU default (`KrylovKit.OrthonormalBasisSpec()` by default on both CPU and device-backed
   states; `KrylovKit.StridedBasisSpec()` on device-backed states when opted in via
   `MPSKIT_DEVICE_KRYLOV_BASIS=strided`).
"""
function resolve_environment_solver(
        alg, below, operator, above; storage::EnvironmentStorage = MemoryStorage()
    )
    Defaults._refresh_config_if_env_changed!()
    return _attach_storage_basis(alg, storage, below, operator, above)
end
function resolve_environment_solver(
        alg::DefaultAlgorithm, below, operator, above;
        storage::EnvironmentStorage = MemoryStorage()
    )
    Defaults._refresh_config_if_env_changed!()
    explicit_basis = haskey(alg.kwargs, :basis)
    resolved = environment_alg(below, operator, above; alg.kwargs...)
    return _attach_storage_basis(
        resolved, storage, below, operator, above;
        explicit_basis, allow_strided_override = !explicit_basis
    )
end
function resolve_environment_solver(
        alg::DynamicTol, below, operator, above;
        storage::EnvironmentStorage = MemoryStorage()
    )
    return resolve_environment_solver(alg.alg, below, operator, above; storage)
end
