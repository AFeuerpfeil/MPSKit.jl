@doc """
    changebonds(ψ::AbstractMPS, H, alg, [envs]; envs_policy = :build, kwargs...) -> ψ′, envs′
    changebonds(ψ::AbstractMPS, alg) -> ψ′
    changebonds!(ψ::AbstractMPS, H, alg, envs; envs_policy = :reuse_inplace, kwargs...) -> ψ, envs′

Change the bond dimension of `ψ` using the algorithm `alg`, and return the new `ψ` and the new `envs`.
For `InfiniteMPS` and `MultilineMPS`, `changebonds` with an explicit `envs` leaves both `ψ` and
`envs` unmodified on CPU (default `envs_policy = :build`). On **device-backed states** (e.g. CUDA),
4-argument `changebonds` defaults to `envs_policy = :reuse_inplace` (except for `LazyLincoCache`,
which stays `:build`) so only one environment set is resident at a time: the passed `envs` is
**recycled in place for `ψ′`** and is no longer valid for the old state `ψ` (pass
`envs_policy = :build` explicitly if you must preserve the old environments). At the end of
device-backed `changebonds`/`changebonds!` calls, lightweight cache/pool reclamation
(`reclaim_gpu_caches!()` + `CUDA.reclaim()`, no full GC) runs automatically unless
`MPSKIT_AUTO_RECLAIM=off` is set.

`changebonds!` modifies both the provided state and environments in place where supported.
For `FiniteMPS`, `changebonds` also modifies the provided environments.

# Environment policy (`envs_policy`, infinite / multiline states)

* `:build` (default for 4-arg `changebonds` on CPU and for `LazyLincoCache`): leave the caller's
  `envs` untouched and construct a fresh environment object for `ψ′` in `environment_storage(envs)`.
  Any refetchable `HostEnvStorage` device caches on the caller's `envs` are cleared first.
* `:reuse_inplace` (default for `changebonds!`, default for 4-arg `changebonds` on device-backed
  states with supported containers, and used internally by 3-arg `changebonds` when no `envs` is
  supplied): release the old environment buffers via `MPSKit.release_environments!` and recalculate
  `envs` in place for `ψ′`, avoiding double environment residency. When passed to (or defaulted by)
  4-argument `changebonds`, `envs_policy = :reuse_inplace` **recycles and mutates `envs` in place**
  (invalidating it for the old state `ψ`).
* `:none`: skip the trailing environment rebuild altogether. For `changebonds!`, the passed
  `envs` is released (emptied) and returned; for `changebonds`, the caller's `envs` is left
  untouched and a fresh empty environment container of the same type and storage is returned
  (or `nothing` if `envs === nothing`). The returned environments satisfy
  `!issamespace(envs′, ψ′, H, ψ′)` and **must** be recalculated with
  `recalculate!(envs′, ψ′, H, ψ′)` before passing them to routines that evaluate
  `calc_galerkin` before rebuilding (currently `VUMPS`, `IDMRG`/`IDMRG2`, and `VOMPS` at
  iteration 0) or before calling `expectation_value`; alternatively discard them (e.g. call
  `find_groundstate(ψ′, H, alg)` without `envs`).

For two-pass algorithms ([`SVD3SExpand`](@ref) and infinite [`SketchedExpand`](@ref)),
non-mutating 4-argument `changebonds` (and `changebonds!` with `envs_policy = :build`) copies
the input environment slot tensors so the caller's environments share no tensors with the
sweep; prefer `changebonds!` with `:reuse_inplace` or `:none` on GPU to avoid this copy.

# Exception safety (`changebonds!`)

* Single-step methods ([`OptimalExpand`](@ref), [`SvdCut`](@ref), [`RandExpand`](@ref))
  perform all fallible expansion work before releasing `envs`, leaving `envs` valid if
  expansion throws; if the trailing `recalculate!` fails, `envs` is left cleanly released
  (`!issamespace`).
* [`VUMPSSvdCut`](@ref) (1-site and multi-site past site 1) and two-pass methods
  ([`SVD3SExpand`](@ref), infinite [`SketchedExpand`](@ref)) provide a **basic (weak)**
  exception guarantee to preserve single-environment VRAM: 1-site `VUMPSSvdCut` releases
  `envs` before allocating its temporary 2-site environments, and multi-site/two-pass sweeps
  update `envs` incrementally. On any exception after `envs` is touched, `envs` is cleanly
  released via `MPSKit.release_environments!` (never left silently mismatched) and must be
  recalculated before reuse.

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

@inline function _supports_reuse_inplace(envs)::Bool
    return !isnothing(envs) && !(envs isa LazyLincoCache)
end

"""
    _default_envs_policy(ψ, envs) -> Symbol

Return the default `envs_policy` for 4-argument `changebonds(ψ, H, alg, envs)`:
`:build` on CPU storage (preserving caller's `envs`), and `:reuse_inplace` on device-backed
storage when `envs` supports in-place reuse (falling back to `:build` for `nothing` or
`LazyLincoCache`).
"""
@inline function _default_envs_policy(ψ, envs)::Symbol
    if _is_device_storage(TensorKit.storagetype(ψ)) && _supports_reuse_inplace(envs)
        @debug(
            "`changebonds(ψ, H, alg, envs)` defaulting to `envs_policy = :reuse_inplace` on " *
            "device-backed storage (single environment residency; passed `envs` are recycled for " *
            "`ψ′`). Pass `envs_policy = :build` to preserve the old `envs`.",
            _group = :mpskit_changebonds
        )
        return :reuse_inplace
    end
    return :build
end

# GPU eager-free helpers delegating all alias and freed-buffer checks to the canonical
# helpers in `src/utility/allocator.jl`. Zero-alloc no-op on CPU via `_has_device_storage`.
# Callers MUST pass only live (not yet freed) tensors in `protected`.
@inline function _free_temps_gpu!(temps::Tuple, protected::Tuple = ())
    _has_device_storage(temps) || return nothing
    seen = IdDict{Any, Nothing}()
    for t in temps
        isnothing(t) || _free_non_aliasing_gpu_tensor_dedup!(t, protected, seen)
    end
    return nothing
end

# Dependency slot vectors of `envs` that may alias state tensors replaced during finite sweeps.
# Fails closed (`nothing`) for unknown/non-MPS environment types so callers skip eager GPU frees
# rather than throwing `MethodError`/`FieldError` or freeing unprotected tensors.
_env_dependency_slots(_) = nothing
_env_dependency_slots(envs::FiniteEnvironments) = (envs.ldependencies, envs.rdependencies)
function _env_dependency_slots(envs::Union{MultipleEnvironments, LazyLincoCache})
    out = Any[]
    _collect_env_dependency_slots!(out, envs) || return nothing
    return Tuple(out)
end

_collect_env_dependency_slots!(::Vector{Any}, _) = false
function _collect_env_dependency_slots!(out::Vector{Any}, envs::FiniteEnvironments)::Bool
    push!(out, envs.ldependencies, envs.rdependencies)
    return true
end
function _collect_env_dependency_slots!(
        out::Vector{Any}, envs::Union{MultipleEnvironments, LazyLincoCache}
    )::Bool
    for sub in envs.envs
        _collect_env_dependency_slots!(out, sub) || return false
    end
    return true
end

@inline _mutable_state_slots(ψ::FiniteMPS) = (ψ.ALs, ψ.ARs, ψ.ACs, ψ.Cs)
@inline _mutable_state_slots(ψ::WindowMPS) = (ψ.window.ALs, ψ.window.ARs, ψ.window.ACs, ψ.window.Cs)
@inline _fixed_state_slots(::FiniteMPS) = ()
@inline _fixed_state_slots(ψ::WindowMPS) = (
    ψ.left_gs.AL, ψ.left_gs.AR, ψ.left_gs.AC, ψ.left_gs.C,
    ψ.right_gs.AL, ψ.right_gs.AR, ψ.right_gs.AC, ψ.right_gs.C,
)

# Single recursive walker over live (non-freed) leaf buffer IDs; returns `false` on unknown
# opaque types (fail closed) or if `f(id::UInt)` short-circuits with `false`.
function _visit_buffer_ids!(f::F, x)::Bool where {F}
    (isnothing(x) || ismissing(x) || x isa Number || x isa Symbol) && return true
    if x isa TensorKit.AdjointTensorMap
        return _visit_buffer_ids!(f, parent(x))
    elseif x isa DiagonalTensorMap
        return _visit_buffer_ids!(f, x.data)
    elseif x isa TensorMap || x isa AbstractArray{<:Number}
        d = x isa TensorMap ? x.data : x
        if !_is_freed(d)
            for id in _buffer_dataids(d)
                f(UInt(id)) || return false
            end
        end
        return true
    elseif x isa AbstractBlockTensorMap
        for b in nonzero_values(x)
            _visit_buffer_ids!(f, b) || return false
        end
        return true
    elseif x isa Tuple
        for el in x
            _visit_buffer_ids!(f, el) || return false
        end
        return true
    elseif x isa AbstractArray
        arr = x isa PeriodicArray ? parent(x) : x
        for i in eachindex(arr)
            isassigned(arr, i) && (_visit_buffer_ids!(f, @inbounds(arr[i])) || return false)
        end
        return true
    end
    return false
end

_collect_buffer_ids!(ids::Set{UInt}, x)::Bool =
    _visit_buffer_ids!(id -> (push!(ids, id); true), x)

function _add_buffer_ids!(counts::Dict{UInt, Int}, x, delta::Int)::Bool
    return _visit_buffer_ids!(x) do id
        nxt = get(counts, id, 0) + delta
        nxt <= 0 ? delete!(counts, id) : (counts[id] = nxt)
        return true
    end
end

@inline function _scan_nonlocal_slot!(
        ranges::Dict{UInt, Tuple{Int, Int}}, el, idx::Int, max_dist::Int
    )::Bool
    return _visit_buffer_ids!(el) do id
        prev = get(ranges, id, nothing)
        if prev === nothing
            ranges[id] = (idx, idx)
            return true
        end
        lo, hi = min(prev[1], idx), max(prev[2], idx)
        hi - lo > max_dist && return false
        ranges[id] = (lo, hi)
        return true
    end
end

# O(N) pre-loop scan checking whether any live buffer id in `arrays` appears at two indices
# `i, j` with `abs(i - j) > max_dist`. When `dep_arrays` is provided, only ids already present
# in `arrays` are tracked across `dep_arrays`, so shared uninitialized sentinel tensors in
# `FiniteEnvironments` (`fill(t, N)`) do not force `nonlocal = true` forever.
# Fails closed (`true`) on unknown types.
function _has_nonlocal_alias(arrays, max_dist::Int = 2, dep_arrays = ())::Bool
    ranges = Dict{UInt, Tuple{Int, Int}}()
    for arr in arrays
        arr isa AbstractArray || return true
        raw = arr isa PeriodicArray ? parent(arr) : arr
        for i in eachindex(raw)
            isassigned(raw, i) &&
                (_scan_nonlocal_slot!(ranges, @inbounds(raw[i]), i, max_dist) || return true)
        end
    end
    for arr in dep_arrays
        arr isa AbstractArray || return true
        raw = arr isa PeriodicArray ? parent(arr) : arr
        for i in eachindex(raw)
            isassigned(raw, i) || continue
            ok = _visit_buffer_ids!(@inbounds(raw[i])) do id
                prev = get(ranges, id, nothing)
                prev === nothing && return true
                lo, hi = min(prev[1], i), max(prev[2], i)
                hi - lo > max_dist && return false
                ranges[id] = (lo, hi)
                return true
            end
            ok || return true
        end
    end
    return false
end

@inline _contains_protected_id(ids::Set{UInt}, id::UInt)::Bool = id in ids
@inline _contains_protected_id(counts::Dict{UInt, Int}, id::UInt)::Bool = haskey(counts, id)

@inline function _has_local_window_alias(window_arrays::Tuple, lo::Int, hi::Int, target)::Bool
    for v in window_arrays
        v isa AbstractVector || return true
        for j in max(firstindex(v), lo):min(lastindex(v), hi)
            isassigned(v, j) && _may_alias_conservative(@inbounds(v[j]), target) && return true
        end
    end
    return false
end

function _free_tensor_gpu_local!(
        t, seen::IdDict{Any, Nothing}, protected_ids::Union{Set{UInt}, Dict{UInt, Int}},
        local_protected::Tuple, window_arrays::Tuple, window_lo::Int, window_hi::Int,
    )
    isnothing(t) && return nothing
    t = _unwrap_alias_tensor(t)
    if t isa AbstractBlockTensorMap
        for b in nonzero_values(t)
            _free_tensor_gpu_local!(b, seen, protected_ids, local_protected, window_arrays, window_lo, window_hi)
        end
    elseif t isa Tuple
        for e in t
            _free_tensor_gpu_local!(e, seen, protected_ids, local_protected, window_arrays, window_lo, window_hi)
        end
    elseif t isa AbstractVector && !(t isa AbstractArray{<:Number})
        for i in eachindex(t)
            isassigned(t, i) && _free_tensor_gpu_local!(
                @inbounds(t[i]), seen, protected_ids, local_protected, window_arrays, window_lo, window_hi
            )
        end
    elseif t isa DiagonalTensorMap || t isa TensorMap || t isa AbstractArray{<:Number}
        leaf = t isa AbstractArray{<:Number} ? t : t.data
        (haskey(seen, leaf) || _is_freed(leaf) || !_has_device_storage(leaf)) && return nothing
        any(id -> _contains_protected_id(protected_ids, UInt(id)), _buffer_dataids(leaf)) && return nothing
        any(p -> _may_alias_conservative(p, t), local_protected) && return nothing
        !isempty(window_arrays) && _has_local_window_alias(window_arrays, window_lo, window_hi, t) && return nothing
        seen[leaf] = nothing
        _free_temp_gpu_tensor!(t)
    end
    return nothing
end

# O(1)-per-site GPU temporary freeing reusing a single `seen` IdDict. No-op on CPU/unknown types.
function _free_temps_gpu_local!(
        temps::Tuple, seen::IdDict{Any, Nothing}, protected_ids::Union{Set{UInt}, Dict{UInt, Int}},
        local_protected::Tuple = (), window_arrays::Tuple = (), window_lo::Int = 1, window_hi::Int = 0,
    )
    empty!(seen)
    for t in temps
        isnothing(t) || _free_tensor_gpu_local!(
            t, seen, protected_ids, local_protected, window_arrays, window_lo, window_hi
        )
    end
    return nothing
end

struct _FiniteSweepFreeCtx{M <: Tuple}
    fixed_ids::Set{UInt}
    mutable_arrays::M
    nonlocal::Bool
    seen::IdDict{Any, Nothing}
end

function _finite_sweep_free_ctx(ψ::AbstractFiniteMPS, envs, extra_fixed::Tuple = ())
    _is_device_storage(TensorKit.storagetype(ψ)) || return nothing
    dep_slots = envs === nothing ? () : _env_dependency_slots(envs)
    dep_slots === nothing && return nothing
    fixed_ids = Set{UInt}()
    _collect_buffer_ids!(fixed_ids, _fixed_state_slots(ψ)) || return nothing
    for x in extra_fixed
        _collect_buffer_ids!(fixed_ids, x) || return nothing
    end
    state_slots = _mutable_state_slots(ψ)
    mutable_arrays = (state_slots..., dep_slots...)
    return _FiniteSweepFreeCtx(
        fixed_ids, mutable_arrays, _has_nonlocal_alias(state_slots, 2, dep_slots),
        IdDict{Any, Nothing}(),
    )
end

function _collect_assigned_mps_tensors!(out::Vector{Any}, ψ::InfiniteMPS)
    for vec in (ψ.AL, ψ.AR, ψ.C, ψ.AC)
        data = parent(vec)
        for i in eachindex(data)
            isassigned(data, i) && push!(out, data[i])
        end
    end
    return out
end
function _collect_assigned_mps_tensors!(out::Vector{Any}, ψ::MultilineMPS)
    foreach(row -> _collect_assigned_mps_tensors!(out, row), parent(ψ))
    return out
end

@inline function _keep!(s::_TempScope, ψ::Union{InfiniteMPS, MultilineMPS})
    _collect_assigned_mps_tensors!(s.protected, ψ)
    return ψ
end

function _free_assigned_tensor_array!(arr, protected::Tuple, seen::IdDict{Any, Nothing})
    for i in eachindex(arr)
        isassigned(arr, i) || continue
        t = arr[i]
        u = _unwrap_alias_tensor(t)
        if (u isa TensorMap || u isa AbstractBlockTensorMap) &&
                _is_device_storage(TensorKit.storagetype(u))
            _free_non_aliasing_gpu_tensor_dedup!(t, protected, seen)
        end
    end
    return nothing
end

function _free_expand_buffers!(AL′, AR′, keep_ψ = nothing)
    isnothing(keep_ψ) || _is_device_storage(TensorKit.storagetype(keep_ψ)) || return nothing
    protected = Any[]
    isnothing(keep_ψ) || _collect_assigned_mps_tensors!(protected, keep_ψ)
    seen = IdDict{Any, Nothing}()
    prot = (protected,)
    _free_assigned_tensor_array!(parent(AL′), prot, seen)
    _free_assigned_tensor_array!(parent(AR′), prot, seen)
    return nothing
end

function _free_owned_mps!(ψ::Union{InfiniteMPS, MultilineMPS}, keep_ψs...)
    _is_device_storage(TensorKit.storagetype(ψ)) || return nothing
    protected = Any[]
    for k in keep_ψs
        isnothing(k) || _collect_assigned_mps_tensors!(protected, k)
    end
    seen = IdDict{Any, Nothing}()
    prot = (protected,)
    if ψ isa InfiniteMPS
        for vec in (ψ.AL, ψ.AR, ψ.C, ψ.AC)
            _free_assigned_tensor_array!(parent(vec), prot, seen)
        end
    else
        for row in parent(ψ), vec in (row.AL, row.AR, row.C, row.AC)
            _free_assigned_tensor_array!(parent(vec), prot, seen)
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

@inline function _with_owned_envs(f::F, envs, owned::Bool = true) where {F}
    owned || return f(envs)
    try
        res = f(envs)
        if res isa Tuple && length(res) >= 2 && res[2] !== envs
            _release_changebonds_envs!(envs)
        end
        return res
    catch
        _release_changebonds_envs!(envs)
        rethrow()
    end
end

_clear_env_dev_caches!(envs) = nothing
function _clear_env_dev_caches!(envs::InfiniteEnvironments)
    if envs.storage isa HostEnvStorage
        try
            _clear_host_env_dev_caches!(tensor_slots(envs.GLs, envs.GRs))
        catch err
            @warn "Failed to clear HostEnvStorage transient device caches" exception = (err, catch_backtrace()) _group = :mpskit_warning
        end
    end
    return nothing
end
_clear_env_dev_caches!(envs::MultilineEnvironments) =
    foreach(_clear_env_dev_caches!, parent(envs))
_clear_env_dev_caches!(envs::MultipleEnvironments) =
    foreach(_clear_env_dev_caches!, envs.envs)
_clear_env_dev_caches!(envs::LazyLincoCache) =
    foreach(_clear_env_dev_caches!, envs.envs)

# Clone `envs` with independent slot tensors so non-mutating two-pass sweeps (`SVD3SExpand`,
# `SketchedExpand`) never share slot tensors with the caller (even when `MemoryStorage`
# updates slots in place or frees replaced slots). Avoids copying `EnvironmentScratch` for
# `MemoryStorage` `InfiniteEnvironments`; for `DiskStorage` and `HostEnvStorage`, clears
# refetchable device caches and `deepcopy`s so each object owns its backing storage cleanly.
# Prefer `changebonds!` to avoid this copy.
function _clone_envs_for_sweep(envs)
    if envs isa InfiniteEnvironments && envs.storage isa MemoryStorage
        V = eltype(envs.GLs)
        return InfiniteEnvironments(
            PeriodicVector(V[copy(g) for g in parent(envs.GLs)]),
            PeriodicVector(V[copy(g) for g in parent(envs.GRs)]),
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

@inline function _check_reuse_inplace_supported(envs)
    envs isa LazyLincoCache && throw(ArgumentError(
        "`envs_policy = :reuse_inplace` is not supported for `LazyLincoCache` because " *
        "`recalculate!` is not defined for it; use `envs_policy = :build` or `:none`."
    ))
    return nothing
end

function _finish_changebonds_envs(
        newψ, H, envs, envs_policy::Symbol;
        backend = nothing, invalidate_on_none::Bool = false
    )
    _validate_envs_policy(envs_policy)
    return @phase :changebonds_envs state=newψ envs=envs begin
        out_envs = if envs_policy === :none
            if isnothing(envs)
                nothing
            elseif invalidate_on_none
                _release_changebonds_envs!(envs)
                envs
            else
                _clear_env_dev_caches!(envs)
                _empty_envs_like(envs)
            end
        elseif envs_policy === :reuse_inplace && !isnothing(envs)
            _check_reuse_inplace_supported(envs)
            _release_changebonds_envs!(envs)
            try
                isnothing(backend) ?
                    recalculate!(envs, newψ, H, newψ, DefaultAlgorithm()) :
                    recalculate!(envs, newψ, H, newψ, DefaultAlgorithm(); backend)
            catch
                _release_changebonds_envs!(envs)
                rethrow()
            end
        else
            isnothing(envs) || _clear_env_dev_caches!(envs)
            storage = environment_storage(envs)
            isnothing(backend) ?
                environments(newψ, H, newψ; storage) :
                environments(newψ, H, newψ; backend, storage)
        end
        _maybe_auto_reclaim!(newψ)
        _maybe_host_gc_trim!()
        out_envs
    end
end

# Query whether `alg` inspects the passed `envs` (used by `UnionAlg` to skip intermediate
# environment builds before algorithms like `SvdCut` or `RandExpand`).
_changebonds_uses_envs(::Algorithm) = true

_expand(ψ, AL′, AR′) = _expand!(copy(ψ), AL′, AR′)
function _expand!(ψ::InfiniteMPS, AL′::PeriodicVector, AR′::PeriodicVector)
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    for i in 1:length(ψ)
        with_temp_scope(is_dev) do ts
            old_AL = _keep!(ts, ψ.AL[i])
            old_AR = _keep!(ts, ψ.AR[i + 1])
            old_C = _keep!(ts, ψ.C[i])
            _keep!(ts, AL′[i])
            _keep!(ts, AR′[i + 1])

            # update AL: add vectors, make room for new vectors:
            # AL -> [AL expansion; 0 0]
            al_cat = _track!(ts, catdomain(old_AL, AL′[i]))
            al′ = _track!(ts, _transpose_tail(al_cat))
            al_space = (codomain(al′)[1] ⊕ _lastspace(AL′[i - 1])') ← domain(al′)
            al_pad = _track!(ts, absorb!(zerovector!(similar(al′, al_space)), al′))
            new_AL = _keep!(ts, _transpose_front(al_pad))
            ψ.AL[i] = new_AL
            _free_now!(ts, al_pad)
            _free_now!(ts, al′)
            _free_now!(ts, al_cat)

            # update AR: add vectors, make room for new vectors:
            # AR -> [AR 0; expansion 0]
            ar_tail = _track!(ts, _transpose_tail(old_AR))
            ar_cat = _track!(ts, catcodomain(ar_tail, AR′[i + 1]))
            ar′ = _track!(ts, _transpose_front(ar_cat))
            ar_space = codomain(ar′) ← (domain(ar′)[1] ⊕ _firstspace(AR′[i + 2]))
            new_AR = _keep!(ts, absorb!(zerovector!(similar(ar′, ar_space)), ar′))
            ψ.AR[i + 1] = new_AR

            # update C: add vectors, make room for new vectors:
            # C -> [C 0; 0 expansion]
            c_dom = codomain(old_C) ← (domain(old_C)[1] ⊕ _firstspace(AR′[i + 1]))
            c1 = _track!(ts, absorb!(zerovector!(similar(old_C, c_dom)), old_C))
            c_cod = (codomain(c1)[1] ⊕ _lastspace(AL′[i])') ← domain(c1)
            new_C = _keep!(ts, absorb!(zerovector!(similar(c1, c_cod)), c1))
            ψ.C[i] = new_C

            # update AC: recalculate
            ψ.AC[i] = new_AL * new_C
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
