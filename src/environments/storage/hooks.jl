# EnvironmentStorage Hook Protocol (`src/environments/storage/hooks.jl`)
# ==================================================================
#
# Compact 12-hook protocol separating storage policy (device eager-freeing,
# HostEnvStorage staging/cache lifecycle, LRU solve-scope protection, disk
# compaction, and buffer release) from environment math in `finite_envs.jl`,
# `infinite_envs.jl`, `qp_envs.jl`, `multiline_envs.jl`, and `multiple_envs.jl`.
#
# Hooks (one generic default + concrete storage specializations; `MemoryStorage`
# on `HostBackend` is trivial / zero-overhead):
#
#   1. `allocate_slot(storage, TT, V)`              — allocate a slot tensor
#   2. `getslot(storage, slots, i, like)`           — read/stage a slot (in `slots.jl`)
#   3. `setslot!(storage, slots, i, x; ...)`        — write/commit a slot (in `slots.jl`)
#   4. `set_slot_block!(storage, slots, i, b, x)`   — write through / sync one block (x===nothing -> zero)
#   5. `update_slot!(storage, slots, i, T, x; ...)` — fused transfer-into-slot (in `slots.jl`, + env/qp)
#   6. `add_to_slot!(storage, slots, i, delta)`     — accumulate delta into a slot
#   7. `release_slot!(storage, slots, i)`           — invalidate/drop staged entry for slot `i`
#   8. `trim_cache!(storage, slots; keep, unregister_host, drop_lru)` — trim/clear staging cache
#   9. `prefetch!(storage, slots, i, like)`         — optional prefetch hint (no-op default)
#  10. `with_solve_scope(f, storage; ...)`          — protect working set & run solve scope
#  11. `finalize_sweep!(storage, envs)`             — end-of-sweep compaction/retired-buffer release
#  12. `release_storage!(storage, scratch, cs...)`  — release caches, slot data, backing & scratch
#
# Storage capability trait helper (single generic fallback, concrete overrides):
#   - `needs_eager_release(storage, below, above)`  — true on disk-backed or device states

# ----------------------------------------------------------------------------
# Internal toggle & capability helper
# ----------------------------------------------------------------------------

# Internal toggle (default `true`): evict non-essential `HostEnvStorage` GPU cache slots
# (`val2`, `pf_val`, and `val1` after taking an owned RHS copy) before `linsolve_scratch` in
# `compute_leftenvs!`/`compute_rightenvs!` to reduce peak VRAM during infinite-env GMRES (−2v..−3v).
const _E1_TRIM_HOST_ENV_CACHE = Ref{Bool}(true)

@inline _is_disk_backed(::EnvironmentStorage)::Bool = false
@inline _is_disk_backed(::DiskStorage)::Bool = true
@inline _is_disk_backed(s::HostEnvStorage)::Bool = _is_disk_backed(s.backing)
@inline _is_host_mem_copy(::EnvironmentStorage)::Bool = false
@inline _is_host_mem_copy(::DiskStorage)::Bool = true
@inline _allows_scratch_retention(::EnvironmentStorage)::Bool = true
@inline _allows_scratch_retention(::DiskStorage)::Bool = false
@inline _allows_scratch_retention(::HostEnvStorage)::Bool = false

"""
    needs_eager_release(storage::EnvironmentStorage, below, above) -> Bool

Return `true` when scratch allocators or mismatched environment slots should be released
eagerly for `storage` and states `below`/`above`.
"""
@inline function needs_eager_release(storage::EnvironmentStorage, below, above)::Bool
    return _is_disk_backed(storage) ||
        is_device(TensorKit.storagetype(below)) ||
        is_device(TensorKit.storagetype(above))
end
@inline function needs_eager_release(storage::EnvironmentStorage, state)::Bool
    return _is_disk_backed(storage) || is_device(TensorKit.storagetype(state))
end
@inline needs_eager_release(::MemoryStorage, state)::Bool = is_device(TensorKit.storagetype(state))

# ----------------------------------------------------------------------------
# 1. Slot allocation
# ----------------------------------------------------------------------------

"""
    allocate_slot(storage::EnvironmentStorage, ::Type{TT}, V)

Allocate an uninitialized slot tensor of type `TT` on space `V` in `storage`.
"""
@inline allocate_slot(storage::EnvironmentStorage, ::Type{TT}, V) where {TT} =
    allocate_tensor(storage, TT, V)

# ----------------------------------------------------------------------------
# 4. Single-block write-through / zero / whole-slot sync
# ----------------------------------------------------------------------------

"""
    set_slot_block!(storage::EnvironmentStorage, slots, site, block_idx::Int, x_block)

Synchronize an updated single MPO-level block `x_block` of `slots[site]` with `storage`.
Pass `block_idx = 0` to synchronize the entire slot `x_block` (equivalent to `setslot!` on
`HostEnvStorage`, no-op elsewhere). No-op on `MemoryStorage` and `DiskStorage`.
"""
@inline set_slot_block!(::EnvironmentStorage, slots, site, block_idx::Int, x_block) = x_block
@inline function set_slot_block!(storage::HostEnvStorage, slots, site, block_idx::Int, x_block)
    iszero(block_idx) && return setslot!(storage, slots, site, x_block)
    return _set_slot_block!(storage, slots, site, block_idx, x_block)
end

"""
    zero_slot_block!(storage::EnvironmentStorage, slots, site, block_idx::Int, dev_slot)

Zero block `block_idx` of `slots[site]` in host backing storage without write amplification
to other levels. No-op on non-staged storage.
"""
@inline zero_slot_block!(::EnvironmentStorage, slots, site, block_idx::Int, dev_slot) =
    dev_slot[block_idx]
@inline zero_slot_block!(storage::HostEnvStorage, slots, site, block_idx::Int, dev_slot) =
    _zero_slot_block!(storage, slots, site, block_idx, dev_slot)

# ----------------------------------------------------------------------------
# 6. Slot accumulation & ownership-transferring commit
# ----------------------------------------------------------------------------

"""
    commit_slot!(storage::EnvironmentStorage, slots, idx, x; free_x::Bool = true, keep = nothing)

Store `x` into `slots[idx]` and release whichever tensor is no longer referenced:
- On `MemoryStorage`, `slots[idx]` adopts `x`, so the previous slot tensor is freed (if
  non-aliasing with the stored tensor and `keep`).
- On `DiskStorage` / `HostEnvStorage`, `x` is copied/staged into `storage`, so `x` itself is
  freed when `free_x == true` and non-aliasing.
"""
@inline function commit_slot!(
        storage::EnvironmentStorage, slots, idx, x; free_x::Bool = true, keep = nothing
    )
    stored = setslot!(storage, slots, idx, x)
    free_x && _free_non_aliasing_gpu_tensor!(x, stored, keep)
    return stored
end
@inline function commit_slot!(
        storage::MemoryStorage, slots, idx, x; free_x::Bool = true, keep = nothing
    )
    old = @inbounds slots[idx]
    stored = setslot!(storage, slots, idx, x)
    !isnothing(old) && _free_non_aliasing_gpu_tensor!(old, stored, keep)
    return stored
end

"""
    add_to_slot!(storage::EnvironmentStorage, slots, idx, delta)

Add `delta` in place into `slots[idx]` (when scalar types promote cleanly) or rebind to
`dst + delta`, persisting through `storage` and freeing non-aliasing temporaries.
"""
function add_to_slot!(storage::EnvironmentStorage, slots, idx, delta)
    dst = getslot(storage, slots, idx, delta)
    if promote_type(scalartype(dst), scalartype(delta)) === scalartype(dst)
        _add_tensor!(dst, delta, One())
        return set_slot_block!(storage, slots, idx, 0, dst)
    end
    sum_t = dst + delta
    return try
        commit_slot!(storage, slots, idx, sum_t; keep = delta)
    catch
        _free_non_aliasing_gpu_tensor!(sum_t, dst, delta)
        rethrow()
    end
end

# ----------------------------------------------------------------------------
# 7–9. Slot release, cache trimming & prefetch hints
# ----------------------------------------------------------------------------

"""
    release_slot!(storage::EnvironmentStorage, slots, i) -> Nothing

Invalidate any staged device cache entries associated with `slots[i]`.
No-op on `MemoryStorage` and `DiskStorage`.
"""
@inline release_slot!(::EnvironmentStorage, slots, i)::Nothing = nothing
@inline function release_slot!(::HostEnvStorage, slots, i)::Nothing
    _invalidate_host_env_dev_slot!(slots, i)
    return nothing
end

"""
    trim_cache!(storage::EnvironmentStorage, slots; keep = :none, unregister_host::Bool = false, drop_lru::Bool = true) -> Nothing

Clear or trim per-container device staging caches owned by `storage` for `slots`:
- `keep === :none` (default): clear all cached slots (optionally unregistering host DMA
  ranges and dropping LRU entries).
- `keep === nothing`: evict all cached slots without tearing down host registrations.
- `keep isa Integer`: evict all cached slots except site `keep`.

No-op on `MemoryStorage` and `DiskStorage`.
"""
@inline trim_cache!(
    ::EnvironmentStorage, slots;
    keep = :none, unregister_host::Bool = false, drop_lru::Bool = true
)::Nothing = nothing
@inline function trim_cache!(
        ::HostEnvStorage, slots;
        keep = :none, unregister_host::Bool = false, drop_lru::Bool = true
    )::Nothing
    if keep === :none
        _clear_host_env_dev_caches!(slots; unregister_host, drop_lru)
    else
        _trim_host_env_dev_cache!(slots; keep)
    end
    return nothing
end

"""
    prefetch!(storage::EnvironmentStorage, slots, i, like = nothing) -> Nothing

Optional prefetch hint for slot `i` matching the tensor type of `like`. No-op by default;
`HostEnvStorage` performs automatic 1-step asynchronous prefetch inside its device cache.
"""
@inline prefetch!(::EnvironmentStorage, slots, i, like = nothing)::Nothing = nothing

# ----------------------------------------------------------------------------
# 10. Solve scope (LRU protection + optional level-solve cache trimming)
# ----------------------------------------------------------------------------

"""
    with_solve_scope(f, storage::EnvironmentStorage)
    with_solve_scope(f, storage::EnvironmentStorage, slots, site::Int, level::Int, G_site, prev, is_dev::Bool)

Execute `f` inside `storage`'s solve scope:
- 2-arg form: protects every slot touched inside `f()` from mid-solve LRU page-cache eviction
  on `HostEnvStorage`; trivial no-op elsewhere.
- 8-arg form: runs single-level solve `f(rhs)` under the solve scope, copies the result into
  `G_site[level]` (or trims GPU staging slots on `HostEnvStorage` before taking an owned RHS
  copy to eliminate 2–3×`v` redundant VRAM residency during GMRES), writes through block
  `level`, and frees non-aliasing device temporaries.
"""
@inline with_solve_scope(f::F, ::EnvironmentStorage) where {F} = f()
@inline with_solve_scope(f::F, storage::HostEnvStorage) where {F} =
    _with_host_env_solve_scope(f, storage)

function with_solve_scope(
        f::F, storage::EnvironmentStorage, slots, site::Int, level::Int,
        G_site, prev, is_dev::Bool
    ) where {F}
    return with_solve_scope(storage) do
        x, convhist = f(G_site[level])
        try
            copy!(G_site[level], x)
        finally
            is_dev && _free_env_solver_temps!(x, convhist, prev, G_site[level])
        end
        set_slot_block!(storage, slots, site, level, G_site[level])
        return convhist
    end
end

function with_solve_scope(
        f::F, storage::HostEnvStorage, slots, site::Int, level::Int,
        G_site, prev, is_dev::Bool
    ) where {F}
    if !(is_dev && _E1_TRIM_HOST_ENV_CACHE[])
        return with_solve_scope(storage) do
            x, convhist = f(G_site[level])
            try
                copy!(G_site[level], x)
            finally
                is_dev && _free_env_solver_temps!(x, convhist, prev, G_site[level])
            end
            set_slot_block!(storage, slots, site, level, G_site[level])
            return convhist
        end
    end
    return with_solve_scope(storage) do
        # Evict the other cached site (`val2`) and 1-step prefetch (`pf_val`) before taking
        # an owned device copy of level `level`, then evict `G_site` (`val1`) so `_DevSlotCache`
        # holds zero GPU buffers during `linsolve_scratch` (−2v..−3v).
        trim_cache!(storage, slots; keep = site)
        rhs = copy(G_site[level])
        trim_cache!(storage, slots; keep = nothing)
        x = nothing
        convhist = nothing
        try
            x, convhist = f(rhs)
            set_slot_block!(storage, slots, site, level, x)
            return convhist
        finally
            if !isnothing(x) || !isnothing(convhist)
                res = (!isnothing(convhist) && hasproperty(convhist, :residual)) ?
                    convhist.residual : nothing
                _free_non_aliasing_gpu_tensor!((x, res), prev, rhs)
            end
            _free_non_aliasing_gpu_tensor!(rhs, prev)
        end
    end
end

# ----------------------------------------------------------------------------
# 11. End-of-sweep finalization
# ----------------------------------------------------------------------------

"""
    finalize_sweep!(storage::EnvironmentStorage, envs) -> Bool

Run end-of-sweep maintenance on `envs` (compaction and releasing retired mmap buffers on
disk-backed storage, optional host GC trim).
"""
@inline finalize_sweep!(storage::EnvironmentStorage, envs)::Bool =
    compact_environments!(envs; release_retired = _is_disk_backed(storage))

# ----------------------------------------------------------------------------
# 12. Full storage release
# ----------------------------------------------------------------------------

"""
    release_storage!(storage::EnvironmentStorage, scratch, containers...) -> Nothing

Clear staging caches, free non-aliasing device buffers held in `containers`, reset `storage`
backing buffers, release cached half-chain scratch allocators in `scratch`, and trigger
optional host GC trim.
"""
function release_storage!(storage::EnvironmentStorage, scratch::EnvironmentScratch, containers...)::Nothing
    slots = tensor_slots(containers...)
    trim_cache!(storage, slots; unregister_host = true)
    _free_env_slot_data!(containers...)
    _reset_disk_storage!(storage)
    if !isnothing(scratch.halves)
        foreach(_release_allocator_force!, scratch.halves)
        scratch.halves = nothing
    end
    _maybe_host_gc_trim!()
    return nothing
end

# ----------------------------------------------------------------------------
# Internal helpers extending `update_slot!` / residual cleanup (kept out of env files)
# ----------------------------------------------------------------------------

@inline function _store_slot_with_residuals!(
        storage::EnvironmentStorage, slots, i, x, info, protected, is_dev::Bool
    )
    res_to_free = _collect_non_aliasing_residuals(is_dev, info, protected)
    return try
        setslot!(storage, slots, i, x)
    finally
        isnothing(res_to_free) || _free_env_residual_list!(res_to_free)
    end
end

"""
    update_slot!(storage::EnvironmentStorage, slots, i, T, x, ::Val{:env}; other_slots = nothing, halves = nothing)
    update_slot!(storage::EnvironmentStorage, slots, i, GBR, GR, O, A_prop, B, Ab, α, ::Val{:qp_right}; backend, allocator)

Role-dispatched extensions of [`update_slot!`](@ref) for finite-environment updates
(`Val(:env)`) and right quasiparticle updates (`Val(:qp_right)`), keeping storage
aliasing, eager-free, disk-allocation, and device-staging policy inside the storage layer.
"""
@inline function update_slot!(
        storage::EnvironmentStorage, slots, i, T, x, ::Val{:env};
        other_slots = nothing, halves = nothing
    )
    return update_slot!(storage, slots, i, T, x)
end
@inline function update_slot!(
        storage::MemoryStorage, slots, i, T, x, ::Val{:env};
        other_slots = nothing, halves = nothing
    )
    if is_device(TensorKit.storagetype(x))
        free_old = !_slot_assigned(slots, i) || let old_slot = @inbounds slots[i]
            (isnothing(other_slots) || !_aliases_any_slot(other_slots, old_slot)) &&
                (isnothing(halves) || !_halves_alias_tensor(halves, old_slot))
        end
        return update_slot!(storage, slots, i, T, x; free_old)
    end
    return update_slot!(storage, slots, i, T, x)
end

function _try_qp_right_inplace!(
        storage::EnvironmentStorage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α;
        backend, allocator, allow_disk_alloc::Bool = false
    )
    GBR isa Union{TensorMap, BlockTensorMap} || return nothing
    V = _transfer_right_space(space(GBR), O, A_prop, Ab)
    (!isnothing(V) && _transfer_right_space(space(GR), O, B, Ab) == V) || return nothing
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
    if allow_disk_alloc && space(y) != V
        TT = _transfer_tensortype(V, TensorKit.similarstoragetype(storagetype(GBR), T_out))
        if TT <: eltype(slots) && TensorKit.storagetype(TT) <: Vector && isbitstype(T_out)
            y′ = allocate_tensor(storage, TT, V)
            transfer_right!(y′, GBR, O, A_prop, Ab, α, Zero(); backend, allocator)
            transfer_right!(y′, GR, O, B, Ab, α, One(); backend, allocator)
            return (slots[dst_idx] = y′)
        end
    end
    return nothing
end

function update_slot!(
        storage::HostEnvStorage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α, ::Val{:qp_right};
        backend, allocator
    )
    if is_device(TensorKit.storagetype(GBR))
        return _update_qp_right_dev_slot!(
            storage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α; backend, allocator
        )
    end
    release_slot!(storage, slots, dst_idx)
    return update_slot!(
        storage.backing, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α, Val(:qp_right);
        backend, allocator
    )
end
function update_slot!(
        storage::MemoryStorage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α, ::Val{:qp_right};
        backend, allocator
    )
    res = _try_qp_right_inplace!(
        storage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α; backend, allocator
    )
    isnothing(res) || return res
    GBR′ = _qp_transfer_right(GBR, GR, O, A_prop, B, Ab, α; backend, allocator)
    return commit_slot!(storage, slots, dst_idx, GBR′; keep = GBR)
end
function update_slot!(
        storage::DiskStorage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α, ::Val{:qp_right};
        backend, allocator
    )
    res = _try_qp_right_inplace!(
        storage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α;
        backend, allocator, allow_disk_alloc = true
    )
    isnothing(res) || return res
    GBR′ = _qp_transfer_right(GBR, GR, O, A_prop, B, Ab, α; backend, allocator)
    return commit_slot!(storage, slots, dst_idx, GBR′; keep = GBR)
end
function update_slot!(
        storage::EnvironmentStorage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α, ::Val{:qp_right};
        backend, allocator
    )
    GBR′ = _qp_transfer_right(GBR, GR, O, A_prop, B, Ab, α; backend, allocator)
    return commit_slot!(storage, slots, dst_idx, GBR′; keep = GBR)
end

# ----------------------------------------------------------------------------
# Internal cleanup helpers (moved from infinite_envs.jl to keep env files clean)
# ----------------------------------------------------------------------------

function _free_env_tensor_dedup!(t, seen::IdDict{Any, Nothing})
    if t isa TensorMap
        haskey(seen, t.data) && return nothing
        seen[t.data] = nothing
        _free_temp_gpu_tensor!(t)
    elseif t isa AbstractBlockTensorMap
        for b in nonzero_values(t)
            _free_env_tensor_dedup!(b, seen)
        end
    else
        _free_temp_gpu_tensor!(t)
    end
    return nothing
end

function _free_env_slot_data!(containers...)
    seen = IdDict{Any, Nothing}()
    for Gs in containers
        data = Gs isa PeriodicVector ? parent(Gs) : Gs
        try
            for i in eachindex(data)
                isassigned(data, i) || continue
                _free_env_tensor_dedup!(data[i], seen)
            end
        finally
            empty!(data)
        end
    end
    return nothing
end

function _collect_non_aliasing_residuals(is_dev::Bool, info, protected)
    is_dev || return nothing
    (isnothing(info) || !hasproperty(info, :residual)) && return nothing
    res = info.residual
    isnothing(res) && return nothing
    out = Any[]
    if res isa AbstractVector && !(res isa AbstractArray{<:Number})
        for r in res
            isnothing(r) && continue
            _collect_unprotected_tensors!(out, r, protected)
        end
    else
        _collect_unprotected_tensors!(out, res, protected)
    end
    return isempty(out) ? nothing : out
end

function _collect_unprotected_tensors!(out::Vector{Any}, t, protected::Tuple)
    isnothing(t) && return out
    t = _unwrap_alias_tensor(t)
    if t isa AbstractBlockTensorMap
        for b in nonzero_values(t)
            _collect_unprotected_tensors!(out, b, protected)
        end
    elseif t isa AbstractVector && !(t isa AbstractArray{<:Number})
        for e in t
            _collect_unprotected_tensors!(out, e, protected)
        end
    elseif !_any_aliases_data(t, protected)
        push!(out, t)
    end
    return out
end

function _free_env_residual_list!(items::Vector{Any})
    seen = IdDict{Any, Nothing}()
    for t in items
        _free_env_tensor_dedup!(t, seen)
    end
    return nothing
end

@inline function _free_env_solver_temps!(x, convhist, prev, target)
    _free_non_aliasing_gpu_tensor!(x, prev, target)
    res = (!isnothing(convhist) && hasproperty(convhist, :residual)) ? convhist.residual : nothing
    _free_non_aliasing_gpu_tensor!(res, x, prev, target)
    return nothing
end

# Compatibility aliases for existing internal names referenced by tests
const _setslot_free_old! = commit_slot!
const _add_to_slot! = add_to_slot!
