@doc """
    changebonds(ψ::AbstractMPS, H, alg, [envs]; envs_policy = :build, kwargs...) -> ψ′, envs′
    changebonds(ψ::AbstractMPS, alg) -> ψ′
    changebonds!(ψ::AbstractMPS, H, alg, [envs]; envs_policy = :reuse_inplace, kwargs...) -> ψ, envs′

Change the bond dimension of `ψ` using the algorithm `alg`, and return the new `ψ` and the new `envs`.
For `InfiniteMPS` and `MultilineMPS`, `changebonds` with an explicit `envs` leaves both `ψ` and
`envs` unmodified (with the default `envs_policy = :build`). Because keeping the caller's `envs`
alive forces the old and new environments to be resident simultaneously during the rebuild,
**GPU users should prefer `changebonds!`** (or pass `envs_policy = :reuse_inplace` / `:none`),
which releases the old environments before allocating the new ones.

`changebonds!` modifies both the provided state and environments in place where supported.
For `FiniteMPS`, `changebonds` also modifies the provided environments.

# Environment policy (`envs_policy`, infinite / multiline states)

* `:build` (default for 4-arg `changebonds`): leave the caller's `envs` untouched and construct
  a fresh environment object for `ψ′` in `environment_storage(envs)`. Any refetchable
  `HostEnvStorage` device caches on the caller's `envs` are cleared first.
* `:reuse_inplace` (default for `changebonds!`, and used internally by 3-arg `changebonds` when
  no `envs` is supplied): release the old environment buffers via `MPSKit.release_environments!`
  and recalculate `envs` in place for `ψ′`, avoiding double environment residency. The passed
  `envs` is invalidated for the old state `ψ`.
* `:none`: skip the trailing environment rebuild altogether. For `changebonds!`, the passed
  `envs` is released (emptied) and returned; for `changebonds`, the caller's `envs` is left
  untouched and a fresh empty environment container of the same type and storage is returned
  (or `nothing` if `envs === nothing`). Call `recalculate!(envs′, ψ′, H, ψ′)` before reading
  from the returned environments, or discard them (e.g. call `find_groundstate(ψ′, H, alg)`
  without `envs`).

See also: [`SvdCut`](@ref), [`RandExpand`](@ref), [`VUMPSSvdCut`](@ref), [`OptimalExpand`](@ref)

# Examples

Growing the bond dimension of a product state with [`OptimalExpand`](@ref), which expands
each bond with directions orthogonal to the current state (using the environments of `H`):

```jldoctest
julia> Z = TensorMap(Float64[1 0; 0 -1], ℂ^2, ℂ^2);

julia> ψ = FiniteMPS(ones(Float64, (ℂ^2)^4));

julia> H = FiniteMPOHamiltonian(fill(ℂ^2, 4), ((i, i + 1) => Z ⊗ Z for i in 1:3));

julia> dim(left_virtualspace(ψ, 3))
1

julia> ψ′, envs = changebonds(ψ, H, OptimalExpand(; trunc = truncrank(4)));

julia> dim(left_virtualspace(ψ′, 3))
2
```

!!! note
    A bond is only expanded if there is something to expand it with.
    If the projection of the two-site update onto the orthogonal complement of the current state
    vanishes — for instance when the state is already an exact eigenstate of the local terms, or
    when the operator does not couple into a symmetry sector yet — that bond is left untouched.
    Replacing `Z ⊗ Z` by `X ⊗ X` above illustrates this: `ones(Float64, (ℂ^2)^4)` is an eigenstate
    of every `X ⊗ X` term, so every bond stays at dimension 1.
""" changebonds, changebonds!
function changebonds end
function changebonds! end

@doc """
    changebond(site, dir, ψ, [H], alg, [envs]) -> ψ
    changebond!(site, dir, ψ, [H], alg, [envs]) -> ψ

Expand a single bond of `ψ` by adding directions orthogonal to the current state, keeping the state in mixed-canonical form around the expanded bond.
The sweep direction `dir` is a `Val(:right)` or `Val(:left)` used for dispatch.
For `Val(:right)` the bond `(site, site + 1)` is expanded on the right tensor (`ψ.AR[site + 1]`) with zero weight added at `ψ.AC[site]`, so that a subsequent single-site optimization of `site` sees the new directions;
for `Val(:left)` the mirror is applied to bond `(site - 1, site)`.

See also [`changebonds`](@ref), [`changebonds!`](@ref).
""" changebond, changebond!
function changebond end
function changebond! end

const _ENVS_POLICIES = (:build, :reuse_inplace, :none)

@inline function _validate_envs_policy(policy::Symbol)
    policy in _ENVS_POLICIES || throw(ArgumentError(
        "Unknown `envs_policy` $(repr(policy)); expected one of :build, :reuse_inplace, or :none."
    ))
    return policy
end

# GPU eager-free helpers (no-ops on CPU via `_is_device_storage` / `_free_temp_gpu_tensor!`).
@inline _tensor_is_device(t) = false
@inline _tensor_is_device(t::TensorMap) = _is_device_storage(typeof(t.data))
@inline _tensor_is_device(t::AbstractBlockTensorMap) = _is_device_storage(TensorKit.storagetype(t))

@inline function _may_alias_tensor(a, b)::Bool
    (isnothing(a) || isnothing(b)) && return false
    a === b && return true
    if a isa TensorMap && b isa TensorMap
        a.data === b.data && return true
        return !isempty(a.data) && !isempty(b.data) && pointer(a.data) == pointer(b.data)
    elseif a isa AbstractBlockTensorMap && b isa AbstractBlockTensorMap
        for ba in BlockTensorKit.nonzero_values(a), bb in BlockTensorKit.nonzero_values(b)
            _may_alias_tensor(ba, bb) && return true
        end
    end
    return false
end

function _free_if_owned!(t, keep...)
    isnothing(t) && return nothing
    _tensor_is_device(t) || return nothing
    for k in keep
        _may_alias_tensor(t, k) && return nothing
    end
    _free_temp_gpu_tensor!(t)
    return nothing
end

function _collect_tensor_data!(seen::IdDict{Any, Nothing}, t)
    if t isa TensorMap
        seen[t.data] = nothing
    elseif t isa AbstractBlockTensorMap
        for b in BlockTensorKit.nonzero_values(t)
            _collect_tensor_data!(seen, b)
        end
    end
    return seen
end

function _collect_mps_data!(seen::IdDict{Any, Nothing}, ψ::InfiniteMPS)
    for vec in (ψ.AL, ψ.AR, ψ.C, ψ.AC)
        data = parent(vec)
        for i in eachindex(data)
            isassigned(data, i) && _collect_tensor_data!(seen, data[i])
        end
    end
    return seen
end
function _collect_mps_data!(seen::IdDict{Any, Nothing}, ψ::MultilineMPS)
    foreach(row -> _collect_mps_data!(seen, row), parent(ψ))
    return seen
end

function _free_tensor_dedup_gpu!(t, seen::IdDict{Any, Nothing})
    if t isa TensorMap
        _is_device_storage(typeof(t.data)) || return nothing
        haskey(seen, t.data) && return nothing
        seen[t.data] = nothing
        _free_temp_gpu_tensor!(t)
    elseif t isa AbstractBlockTensorMap
        for b in BlockTensorKit.nonzero_values(t)
            _free_tensor_dedup_gpu!(b, seen)
        end
    end
    return nothing
end

function _free_tensor_array_dedup!(arr, seen::IdDict{Any, Nothing})
    for i in eachindex(arr)
        isassigned(arr, i) || continue
        _free_tensor_dedup_gpu!(arr[i], seen)
    end
    return nothing
end

function _free_expand_buffers!(AL′, AR′, keep_ψ = nothing)
    seen = IdDict{Any, Nothing}()
    isnothing(keep_ψ) || _collect_mps_data!(seen, keep_ψ)
    _free_tensor_array_dedup!(parent(AL′), seen)
    _free_tensor_array_dedup!(parent(AR′), seen)
    return nothing
end

function _free_owned_mps!(ψ::Union{InfiniteMPS, MultilineMPS}, keep_ψs...)
    _is_device_storage(TensorKit.storagetype(ψ)) || return nothing
    seen = IdDict{Any, Nothing}()
    for k in keep_ψs
        isnothing(k) || _collect_mps_data!(seen, k)
    end
    if ψ isa InfiniteMPS
        for vec in (ψ.AL, ψ.AR, ψ.C, ψ.AC)
            _free_tensor_array_dedup!(parent(vec), seen)
        end
    else
        for row in parent(ψ), vec in (row.AL, row.AR, row.C, row.AC)
            _free_tensor_array_dedup!(parent(vec), seen)
        end
    end
    return nothing
end

function _assign_mps_tensors!(dst::InfiniteMPS, src::InfiniteMPS)
    dst.AL .= src.AL
    dst.AR .= src.AR
    dst.C .= src.C
    dst.AC .= src.AC
    return dst
end
function _assign_mps_tensors!(dst::MultilineMPS, src::MultilineMPS)
    for (d, s) in zip(parent(dst), parent(src))
        _assign_mps_tensors!(d, s)
    end
    return dst
end

# Environment release, cache clearing, and policy dispatch helpers.
@inline _release_changebonds_envs!(envs) = release_environments!(envs)

_clear_env_dev_caches!(envs) = nothing
function _clear_env_dev_caches!(envs::InfiniteEnvironments)
    envs.storage isa HostEnvStorage &&
        _clear_host_env_dev_caches!(tensor_slots(envs.GLs, envs.GRs))
    return nothing
end
_clear_env_dev_caches!(envs::MultilineEnvironments) =
    foreach(_clear_env_dev_caches!, parent(envs))
_clear_env_dev_caches!(envs::MultipleEnvironments) =
    foreach(_clear_env_dev_caches!, envs.envs)
_clear_env_dev_caches!(envs::LazyLincoCache) =
    foreach(_clear_env_dev_caches!, envs.envs)

function _collect_env_data!(seen::IdDict{Any, Nothing}, envs::InfiniteEnvironments)
    for Gs in (envs.GLs, envs.GRs)
        data = parent(Gs)
        for i in eachindex(data)
            isassigned(data, i) && _collect_tensor_data!(seen, data[i])
        end
    end
    return seen
end

function _release_unshared_envs!(work_envs, caller_envs)
    isnothing(caller_envs) && return _release_changebonds_envs!(work_envs)
    if work_envs isa InfiniteEnvironments && caller_envs isa InfiniteEnvironments
        _clear_env_dev_caches!(work_envs)
        seen = IdDict{Any, Nothing}()
        _collect_env_data!(seen, caller_envs)
        for Gs in (work_envs.GLs, work_envs.GRs)
            data = parent(Gs)
            for i in eachindex(data)
                isassigned(data, i) || continue
                _free_tensor_dedup_gpu!(data[i], seen)
            end
            empty!(data)
        end
        if !isnothing(work_envs.scratch.halves)
            foreach(_release_allocator!, work_envs.scratch.halves)
            work_envs.scratch.halves = nothing
        end
        return nothing
    end
    return _release_changebonds_envs!(work_envs)
end

# Shallow-clone `InfiniteEnvironments` backed by `MemoryStorage` (where `update_slot!` only
# rebinds vector entries and never mutates tensors in place), avoiding a full GPU tensor
# `deepcopy`. For `DiskStorage` and `HostEnvStorage` (whose backing lives off-device), clear
# refetchable device caches and `deepcopy` so each object owns its backing storage cleanly.
function _clone_envs_for_sweep(envs)
    if envs isa InfiniteEnvironments && envs.storage isa MemoryStorage
        return InfiniteEnvironments(
            PeriodicVector(copy(parent(envs.GLs))),
            PeriodicVector(copy(parent(envs.GRs))),
            MemoryStorage(),
            EnvironmentScratch()
        )
    end
    _clear_env_dev_caches!(envs)
    return deepcopy(envs)
end

_empty_envs_like(::Nothing) = nothing
function _empty_envs_like(envs::InfiniteEnvironments)
    V = eltype(envs.GLs)
    return InfiniteEnvironments(
        PeriodicVector(V[]), PeriodicVector(V[]),
        owned_storage(envs.storage), EnvironmentScratch()
    )
end
function _empty_envs_like(envs::MultilineEnvironments)
    return Multiline(PeriodicVector(map(_empty_envs_like, parent(envs))))
end
function _empty_envs_like(envs::MultipleEnvironments)
    return MultipleEnvironments(map(_empty_envs_like, envs.envs))
end
function _empty_envs_like(envs::LazyLincoCache)
    return LazyLincoCache(envs.operator, map(_empty_envs_like, envs.envs))
end

function _finish_changebonds_envs(
        newψ, H, envs, envs_policy::Symbol;
        backend = nothing, invalidate_on_none::Bool = false
    )
    _validate_envs_policy(envs_policy)
    if envs_policy === :none
        isnothing(envs) && return nothing
        if invalidate_on_none
            _release_changebonds_envs!(envs)
            return envs
        else
            _clear_env_dev_caches!(envs)
            return _empty_envs_like(envs)
        end
    elseif envs_policy === :reuse_inplace && !isnothing(envs)
        _release_changebonds_envs!(envs)
        return isnothing(backend) ?
            recalculate!(envs, newψ, H, newψ) :
            recalculate!(envs, newψ, H, newψ; backend)
    else
        isnothing(envs) || _clear_env_dev_caches!(envs)
        storage = environment_storage(envs)
        return isnothing(backend) ?
            environments(newψ, H, newψ; storage) :
            environments(newψ, H, newψ; backend, storage)
    end
end

# Query whether `alg` inspects the passed `envs` (used by `UnionAlg` to skip intermediate
# environment builds before algorithms like `SvdCut` or `RandExpand`).
_changebonds_uses_envs(::Algorithm) = true

_expand(ψ, AL′, AR′) = _expand!(copy(ψ), AL′, AR′)
function _expand!(ψ::InfiniteMPS, AL′::PeriodicVector, AR′::PeriodicVector)
    for i in 1:length(ψ)
        old_AL = ψ.AL[i]
        old_AR = ψ.AR[i + 1]
        old_C = ψ.C[i]
        al_cat = nothing
        al′ = nothing
        ar_tail = nothing
        ar_cat = nothing
        ar′ = nothing
        c1 = nothing
        new_AL = nothing
        new_AR = nothing
        new_C = nothing
        try
            # update AL: add vectors, make room for new vectors:
            # AL -> [AL expansion; 0 0]
            al_cat = catdomain(old_AL, AL′[i])
            al′ = _transpose_tail(al_cat)
            al_space = (codomain(al′)[1] ⊕ _lastspace(AL′[i - 1])') ← domain(al′)
            al_pad = absorb!(zerovector!(similar(al′, al_space)), al′)
            new_AL = _transpose_front(al_pad)
            ψ.AL[i] = new_AL
            _free_if_owned!(al_pad, new_AL, old_AL, AL′[i], al′)

            # update AR: add vectors, make room for new vectors:
            # AR -> [AR 0; expansion 0]
            ar_tail = _transpose_tail(old_AR)
            ar_cat = catcodomain(ar_tail, AR′[i + 1])
            ar′ = _transpose_front(ar_cat)
            ar_space = codomain(ar′) ← (domain(ar′)[1] ⊕ _firstspace(AR′[i + 2]))
            new_AR = absorb!(zerovector!(similar(ar′, ar_space)), ar′)
            ψ.AR[i + 1] = new_AR

            # update C: add vectors, make room for new vectors:
            # C -> [C 0; 0 expansion]
            c_dom = codomain(old_C) ← (domain(old_C)[1] ⊕ _firstspace(AR′[i + 1]))
            c1 = absorb!(zerovector!(similar(old_C, c_dom)), old_C)
            c_cod = (codomain(c1)[1] ⊕ _lastspace(AL′[i])') ← domain(c1)
            new_C = absorb!(zerovector!(similar(c1, c_cod)), c1)
            ψ.C[i] = new_C

            # update AC: recalculate
            ψ.AC[i] = new_AL * new_C
        finally
            _free_if_owned!(c1, old_C, new_C)
            _free_if_owned!(ar′, old_AR, AR′[i + 1], new_AR, ar_cat, ar_tail)
            _free_if_owned!(ar_cat, old_AR, AR′[i + 1], new_AR, ar_tail)
            _free_if_owned!(ar_tail, old_AR, AR′[i + 1], new_AR)
            _free_if_owned!(al′, old_AL, AL′[i], new_AL, al_cat)
            _free_if_owned!(al_cat, old_AL, AL′[i], new_AL)
        end
    end
    return normalize!(ψ)
end
function _expand!(ψ::MultilineMPS, AL′::PeriodicMatrix, AR′::PeriodicMatrix)
    for i in 1:size(ψ, 1)
        _expand!(ψ[i], AL′[i, :], AR′[i, :])
    end
    return ψ
end

function changebond(site::Int, dir::Val, ψ::AbstractFiniteMPS, H, alg::Algorithm, envs)
    return changebond!(site, dir, copy(ψ), H, alg, envs)
end
