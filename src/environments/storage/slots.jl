# Device staging cache hooks for `HostEnvStorage` (delegated via `Base.get_extension` to avoid
# method overwrites in `MPSKitCUDAExt`, matching `reclaim_gpu_caches!`).
function _clear_host_env_dev_caches!(
        slots; unregister_host::Bool = false, drop_lru::Bool = true
    )::Nothing
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    isnothing(ext) || ext._clear_host_env_dev_caches_ext!(slots; unregister_host, drop_lru)
    return nothing
end
function _invalidate_host_env_dev_slot!(slots, i)::Nothing
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    isnothing(ext) || ext._invalidate_host_env_dev_slot_ext!(slots, i)
    return nothing
end
function _trim_host_env_dev_cache!(slots; keep = nothing)::Nothing
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    isnothing(ext) || ext._trim_host_env_dev_cache_ext!(slots; keep)
    return nothing
end
function _set_slot_block!(
        storage::HostEnvStorage, slots, site, block_idx::Int, x_block
    )
    if _is_device_storage(TensorKit.storagetype(x_block))
        ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
        if !isnothing(ext)
            return ext._set_dev_slot_block_ext!(storage, slots, site, block_idx, x_block)
        end
        throw(ArgumentError("HostEnvStorage device staging is not implemented for $(typeof(x_block))"))
    end
    h_full = @inbounds slots[site]
    h_blk = h_full[block_idx]
    if h_blk !== x_block
        if space(h_blk) == space(x_block)
            copy!(h_blk, x_block)
        else
            h_full[block_idx] = materialize(storage.backing, x_block)
        end
    end
    _invalidate_host_env_dev_slot!(slots, site)
    return h_full[block_idx]
end
function _zero_slot_block!(
        storage::HostEnvStorage, slots, site, block_idx::Int, dev_slot
    )
    if _is_device_storage(TensorKit.storagetype(dev_slot))
        ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
        if !isnothing(ext)
            return ext._zero_dev_slot_block_ext!(storage, slots, site, block_idx, dev_slot)
        end
        throw(ArgumentError("HostEnvStorage device staging is not implemented for $(typeof(dev_slot))"))
    end
    h_blk = (@inbounds slots[site])[block_idx]
    h_blk === dev_slot[block_idx] || zerovector!(h_blk)
    _invalidate_host_env_dev_slot!(slots, site)
    return h_blk
end

# Serialize multi-site sweeps on device-backed states (both `HostEnvStorage` and `MemoryStorage`)
# so GPU never holds concurrent scratch allocators, Krylov bases, and GMRES temporaries across
# both halves at once (changebonds audit 842aaba1).
@inline function _env_scheduler(envs, state, scheduler)
    return _is_device_storage(TensorKit.storagetype(state)) ? SerialScheduler() : scheduler
end

# Release mmap buffers held by a `DiskStorage` (used by `release_environments!`).
function _reset_disk_storage!(storage::DiskStorage)
    retired = @lock storage.lock begin
        r = storage.buffer
        old_retired = storage.retired
        old_earlier = copy(storage.earlier)
        empty!(storage.earlier)
        storage.buffer = storage.failed ? BufferAllocator{MmapStorage}() : mmap_allocator(storage.dir, 0)
        storage.retired = nothing
        storage.live_bytes = 0
        (r, old_retired, old_earlier)
    end
    # Drop references outside `storage.lock` so `ReleaseMmap` finalizers can run.
    retired = nothing
    return nothing
end
_reset_disk_storage!(storage::HostEnvStorage) = _reset_disk_storage!(storage.backing)
_reset_disk_storage!(::EnvironmentStorage) = nothing

function _get_dev_slot(::HostEnvStorage, slots, i, ::Type{DT}) where {DT}
    throw(ArgumentError("HostEnvStorage device staging is not implemented for $DT"))
end
function _set_dev_slot!(::HostEnvStorage, slots, i, x)
    throw(ArgumentError("HostEnvStorage device staging is not implemented for $(typeof(x))"))
end
function _update_dev_slot!(::HostEnvStorage, slots, i, T, x)
    throw(ArgumentError("HostEnvStorage device staging is not implemented for $(typeof(x))"))
end
function _zero_dev_slot!(::HostEnvStorage, slots, idx, ::Type{DT}) where {DT}
    throw(ArgumentError("HostEnvStorage device staging is not implemented for $DT"))
end
function _update_qp_right_dev_slot!(
        ::HostEnvStorage, slots, dst_idx, GBR, GR, O, A_prop, B, Ab, α;
        backend, allocator
    )
    throw(ArgumentError("HostEnvStorage device staging is not implemented for $(typeof(GBR))"))
end

# Use in environments
# -------------------
# `MemoryStorage` keeps the plain behaviour of rebinding the entries of the environments, while
# `DiskStorage` has to write into existing tensors, such that they stay within its buffer.

# The storage of a new environments object, given the `storage` that was requested. A buffer is
# compacted based on the tensors of a single owner, so each environments object gets its own.
owned_storage(storage::MemoryStorage) = storage
owned_storage(storage::HostEnvStorage) = HostEnvStorage(owned_storage(storage.backing))
function owned_storage(storage::DiskStorage)
    storage.failed && return DiskStorage(
        BufferAllocator{MmapStorage}(), storage.dir, nothing, 0,
        BufferAllocator{MmapStorage}[], ReentrantLock(), storage.threshold, storage.fallback, true
    )
    return DiskStorage(;
        storage.dir, sizehint = length(storage.buffer), storage.threshold, storage.fallback
    )
end

# The storage that was requested for existing environments, with which to build the environments
# that replace or accompany them. Of a collection of environments, which each own their storage,
# the first one outside of the heap is representative.
environment_storage(envs) = MemoryStorage()
function environment_storage(envs::Union{Tuple, AbstractVector})
    for e in envs
        storage = environment_storage(e)
        storage isa MemoryStorage || return storage
    end
    return MemoryStorage()
end

# `t`, moved into `storage`
instorage(::MemoryStorage, t) = t
instorage(storage::DiskStorage, t) = materialize(storage, t)
function instorage(storage::HostEnvStorage, t)
    TensorKit.storagetype(t) <: Vector && return instorage(storage.backing, t)
    return _to_host_tensor(storage.backing, t)
end

# an uninitialized tensor like `t`, in `storage`
similar_instorage(::MemoryStorage, t) = similar(t)
similar_instorage(storage::DiskStorage, t) = allocate_tensor(storage, typeof(t), space(t))
similar_instorage(storage::HostEnvStorage, t) =
    allocate_tensor(storage.backing, _host_tensortype(typeof(t)), space(t))

# Read `slots[i]`, staging onto the device matching `like` when `storage` is a `HostEnvStorage`.
# For `MemoryStorage` and `DiskStorage`, this const-folds to `@inbounds slots[i]`.
@inline getslot(::EnvironmentStorage, slots, i, like = nothing) = @inbounds slots[i]
@inline getslot(::HostEnvStorage, slots, i) = @inbounds slots[i]
@inline getslot(::HostEnvStorage, slots, i, ::Nothing) = @inbounds slots[i]
@inline function getslot(storage::HostEnvStorage, slots, i, like)
    A = TensorKit.storagetype(like)
    _is_device_storage(A) || return @inbounds slots[i]
    DT = _like_tensortype(eltype(slots), A)
    return _get_dev_slot(storage, slots, i, DT)
end

# Zero `slots[idx]` in place, keeping host and any staged device cache synchronized.
@inline _zero_slot!(::EnvironmentStorage, slots, idx, like = nothing) =
    zerovector!(@inbounds slots[idx])
function _zero_slot!(storage::HostEnvStorage, slots, idx, like = nothing)
    zerovector!(@inbounds slots[idx])
    if !isnothing(like) && _is_device_storage(TensorKit.storagetype(like))
        DT = _like_tensortype(eltype(slots), TensorKit.storagetype(like))
        return _zero_dev_slot!(storage, slots, idx, DT)
    end
    _invalidate_host_env_dev_slot!(slots, idx)
    return @inbounds slots[idx]
end

@inline function _slot_assigned(slots, i::Int)::Bool
    backing = _slot_container_key(slots)
    isempty(backing) && return false
    idx = _canonical_slot_index(slots, i)
    return checkbounds(Bool, backing, idx) && isassigned(backing, idx)
end

function _slot_aliases_other(slots, i::Int, target)::Bool
    backing = _slot_container_key(slots)
    isempty(backing) && return false
    idx = _canonical_slot_index(slots, i)
    for j in eachindex(backing)
        j == idx && continue
        isassigned(backing, j) || continue
        _tensor_aliases_data(@inbounds(backing[j]), target) && return true
    end
    return false
end

function _aliases_any_slot(slots, target)::Bool
    backing = _slot_container_key(slots)
    for j in eachindex(backing)
        isassigned(backing, j) || continue
        _tensor_aliases_data(@inbounds(backing[j]), target) && return true
    end
    return false
end

# Free GPU buffers of `old` (block-by-block for `AbstractBlockTensorMap`) except any buffer
# aliased by `new_val` or another assigned slot of `slots`. Assumes `slots[i]` already holds
# `new_val`.
function _free_replaced_slot_gpu!(old, slots, i::Int, new_val)
    backing = _slot_container_key(slots)
    all_assigned = true
    for j in eachindex(backing)
        if !isassigned(backing, j)
            all_assigned = false
            break
        end
    end
    if all_assigned
        return _free_non_aliasing_gpu_tensor!(old, new_val, backing)
    end
    live = Any[new_val]
    for j in eachindex(backing)
        isassigned(backing, j) && push!(live, @inbounds(backing[j]))
    end
    return _free_non_aliasing_gpu_tensor!(old, live)
end

"""
    setslot!(storage, slots, i, x; free_old = true)

Set `slots[i]` to `x`. On CPU `MemoryStorage` this rebinds the entry without mutating the old
tensor. On device-backed `MemoryStorage`, when `free_old = true` (default), eager freeing is
enabled (not opted out via `MPSKIT_ENV_EAGER_FREE=false` or the `"env_eager_free"` preference),
and the previous tensor is not aliased by `x` or any other entry of `slots`, the previous slot
tensor may be freed; callers must not use it afterwards. For `DiskStorage` the data is copied into
the tensor that is already there when the spaces match. For `HostEnvStorage` on GPU this writes
through to host `slots[i]` and updates the staged device cache.
"""
function setslot!(::MemoryStorage, slots, i, x; free_old::Bool = true)
    if _is_device_storage(TensorKit.storagetype(x)) && free_old && _env_eager_free()
        has_old = _slot_assigned(slots, i)
        old = has_old ? @inbounds(slots[i]) : nothing
        slots[i] = x
        if has_old && !isnothing(old)
            _free_replaced_slot_gpu!(old, slots, i, x)
        end
        return x
    end
    return (slots[i] = x)
end
function setslot!(storage::DiskStorage, slots, i, x)
    x′ = convert(eltype(slots), x)
    y = slots[i]
    y === x′ && return y
    if space(y) == space(x′)
        copy!(y, x′)
    else
        slots[i] = materialize(storage, x′)
    end
    return slots[i]
end
function setslot!(storage::HostEnvStorage, slots, i, x)
    if _is_device_storage(TensorKit.storagetype(x))
        return _set_dev_slot!(storage, slots, i, x)
    end
    _invalidate_host_env_dev_slot!(slots, i)
    return setslot!(storage.backing, slots, i, x)
end

# whether `T(x)` can be computed directly into `y`, which has to be a different tensor than `x`
_isinplace_destination(y, T, x) = false
function _isinplace_destination(y, T::SingleTransferMatrix, x)
    y !== x && _transfer_space(T, space(x)) == space(y) || return false
    Ty = _transfer_scalartype(x, T.middle, T.above, T.below)
    return promote_type(scalartype(y), Ty) === scalartype(y)
end

# `y = T(x)`, writing into `y` without an intermediate result where `T` supports this
function transfer_into!(y, T, x)
    _isinplace_destination(y, T, x) ? _apply_inplace!(y, T, x) : copy!(y, T(x))
    return y
end

"""
    update_slot!(storage, slots, i, T, x; free_old = true)

Compute `T(x)` and store it in `slots[i]`. On CPU `MemoryStorage` this rebinds the entry so
anyone holding the old tensor keeps it unchanged. On device-backed `MemoryStorage`, when
`free_old = true` (default) and eager freeing is enabled (not opted out via
`MPSKIT_ENV_EAGER_FREE=false` or the `"env_eager_free"` preference), writes in place via
`_apply_inplace!` whenever `_isinplace_destination` holds and `slots[i]` is unaliased; otherwise
computes `T(x)`, stores it, and frees the previous tensor if unaliased. Because the previous slot
tensor may be freed (or overwritten in place), callers must not use it afterwards. `DiskStorage`
writes into the existing tensor when possible.
"""
function update_slot!(::MemoryStorage, slots, i, T, x; free_old::Bool = true)
    if _is_device_storage(TensorKit.storagetype(x)) && free_old && _env_eager_free()
        has_old = _slot_assigned(slots, i)
        if has_old
            y = @inbounds slots[i]
            if _isinplace_destination(y, T, x) &&
                    !_tensor_aliases_data(y, x) && !_slot_aliases_other(slots, i, y)
                return _apply_inplace!(y, T, x)
            end
        end
        old = has_old ? @inbounds(slots[i]) : nothing
        y′ = T(x)
        slots[i] = y′
        if has_old && !isnothing(old)
            _free_replaced_slot_gpu!(old, slots, i, y′)
        end
        return y′
    end
    return (slots[i] = T(x))
end
function update_slot!(storage::DiskStorage, slots, i, T, x)
    y = slots[i]
    _isinplace_destination(y, T, x) && return transfer_into!(y, T, x)
    if T isa SingleTransferMatrix && x isa Union{TensorMap, BlockTensorMap}
        W = _transfer_space(T, space(x))
        if !isnothing(W) && space(y) != W
            Ty = _transfer_scalartype(x, T.middle, T.above, T.below)
            TT = _transfer_tensortype(W, TensorKit.similarstoragetype(storagetype(x), Ty))
            if TT <: eltype(slots) && TensorKit.storagetype(TT) <: Vector && isbitstype(Ty)
                y′ = allocate_tensor(storage, TT, W)
                _apply_inplace!(y′, T, x)
                return (slots[i] = y′)
            end
        end
    end
    return setslot!(storage, slots, i, T(x))
end
function update_slot!(storage::HostEnvStorage, slots, i, T, x)
    if _is_device_storage(TensorKit.storagetype(x))
        return _update_dev_slot!(storage, slots, i, T, x)
    end
    _invalidate_host_env_dev_slot!(slots, i)
    return update_slot!(storage.backing, slots, i, T, x)
end

"""
    memory_environments(envs)

Environments equivalent to `envs`, of which all tensors live on the regular heap, i.e. in
[`MemoryStorage`](@ref). Environments that are already in memory are returned as they are, without
copying, so the result may be `envs` itself. Otherwise, the tensors are copied once into a new
object, which owns a fresh `MemoryStorage` and fresh scratch space, and `envs` is left untouched.
Collections of environments (`MultilineEnvironments`, `MultipleEnvironments`, `LazyLincoCache`)
are converted element by element.

Algorithms that use all sites at the same time use this to disregard [`DiskStorage`](@ref), see
the keyword `disk_environments` of [`VUMPS`](@ref) and [`GradientGrassmann`](@ref).
"""
memory_environments(envs) = envs

# `memory_environments` of every element, preserving identity if nothing had to be converted
function memory_environments_map(elements)
    new = map(memory_environments, elements)
    return all(splat(===), zip(new, elements)) ? nothing : new
end

# Move the environments out of `DiskStorage` for an algorithm that uses all sites at once, unless
# the user opted in to keeping them there. Announces the conversion at the initialization level.
function in_memory_environments(envs, disk_environments::Bool, algorithm::AbstractString, reason)
    disk_environments && return envs
    envs′ = memory_environments(envs)
    if envs′ !== envs
        @info "$algorithm: $reason, so the environments are moved from `DiskStorage` to `MemoryStorage`. Pass `disk_environments = true` to keep them on disk." _group = :mpskit_initialization
    end
    return envs′
end

