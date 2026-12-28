# Allocation
# ----------
# tensors that can be carved out of a memory-mapped buffer
const HostTensorMap{T} = TensorMap{T, <:Any, <:Any, <:Any, Vector{T}}

function check_diskstorage(::Type{TT}) where {TT}
    A = TensorKit.storagetype(TT)
    A <: Vector ||
        throw(ArgumentError("DiskStorage only supports tensors with `Vector` storage, got storage type $A"))
    isbitstype(scalartype(TT)) ||
        throw(ArgumentError("DiskStorage only supports tensors with bits scalar types, got $(scalartype(TT))"))
    return nothing
end

"""
    allocate_tensor(storage::EnvironmentStorage, TT::Type, V) -> t

Allocate an uninitialized tensor that is compatible with type `TT`, on the space `V`, in `storage`.

For [`MemoryStorage`](@ref) this is just `TT(undef, V)`. For [`DiskStorage`](@ref), the data is
carved out of the memory-mapped buffer, but the result is still a regular `TensorMap` with
`Vector` storage, or a `BlockTensorMap` thereof, such that it can be used like any other tensor.
When the buffer is full, a new, larger buffer is mapped, such that the tensor never lives on the
heap. Tensors from earlier buffers stay valid, see [`DiskStorage`](@ref).
"""
allocate_tensor(::MemoryStorage, ::Type{TT}, V) where {TT} = TT(undef, V)

function allocate_tensor(storage::DiskStorage, ::Type{TT}, V) where {TT}
    check_diskstorage(TT)
    return lock(storage) do
        # the first allocation would create the buffer: not for small problems, nor after a failure
        if length(storage.buffer) == 0 && (storage.failed || storage.threshold > 0)
            return TT(undef, V)
        end
        t = try
            reserve!(storage, scalartype(TT), TensorKit.dim(V), _nblocks(V))
            TensorOperations.tensoralloc(TT, V, Val(true), storage.buffer)
        catch err
            (storage.fallback && err isa Union{SystemError, Base.IOError}) || rethrow()
            warn_scratch_failure(storage.dir, err)
            storage.failed = true
            return TT(undef, V)
        end
        storage.live_bytes += data_bytes(t)
        return t
    end
end
# Make sure that the current buffer of `storage` has room for `n` elements of type `T`, by starting
# a new buffer if it does not. The old buffer stays alive through the tensors that were carved out
# of it. The new buffer at least doubles in size, as only the pages that are written to count.
function reserve!(storage::DiskStorage, ::Type{T}, n::Integer, nblocks::Integer = 1) where {T}
    buffer = storage.buffer
    alignment = TensorOperations._buffer_alignment(T, buffer)
    # every block of a block tensor is allocated, and padded, separately
    padding = nblocks * alignment
    needed = TensorOperations._alignup(Int(buffer.offset), alignment) + n * sizeof(T) + padding
    needed ≤ length(buffer) && return nothing
    size = max(n * sizeof(T) + padding, 2 * length(buffer), 1 << 20)
    storage.buffer = mmap_allocator(storage.dir, size)
    push!(storage.earlier, buffer)
    return nothing
end
# the number of blocks that `tensoralloc` allocates separately for a tensor on `V`
_nblocks(V) = 1
_nblocks(V::TensorMapSumSpace) = length(BlockTensorKit.eachspace(V))
# sparse block tensors start out without blocks, and therefore without data to carve out
function allocate_tensor(
        storage::DiskStorage, ::Type{TT}, V
    ) where {TT <: SparseBlockTensorMap}
    check_diskstorage(eltype(TT))
    return TT(undef_blocks, V)
end
allocate_tensor(storage::HostEnvStorage, ::Type{TT}, V) where {TT} =
    allocate_tensor(storage.backing, _host_tensortype(TT), V)

"""
    materialize(storage::EnvironmentStorage, t::AbstractTensorMap) -> t′

Copy `t` into `storage`, i.e. allocate a tensor of the same type and space with
[`allocate_tensor`](@ref) and copy the data over.
"""
materialize(storage::EnvironmentStorage, t::AbstractTensorMap) =
    copy!(allocate_tensor(storage, typeof(t), space(t)), t)
function materialize(storage::DiskStorage, t::SparseBlockTensorMap)
    t′ = allocate_tensor(storage, typeof(t), space(t))
    for (I, b) in nonzero_pairs(t)
        t′[I] = materialize(storage, b)
    end
    return t′
end
function materialize(storage::HostEnvStorage, t::AbstractTensorMap)
    TensorKit.storagetype(t) <: Vector && return materialize(storage.backing, t)
    return _to_host_tensor(storage.backing, t)
end

# Compaction
# ----------
# number of bytes taken up by the data of a tensor (ignoring lazy scalar identities)
_stored_blocks(t::AbstractBlockTensorMap) = nonzero_values(t)
_stored_blocks(t::JordanMPOTensor) = nonzero_values(t.tensors)
# whether the data of `t` lies entirely within the memory of `buffer`
function inbuffer(t::TensorMap, buffer::BufferAllocator)
    nbytes = sizeof(t.data)
    iszero(nbytes) && return true # nothing to move
    lo = UInt(pointer(buffer.buffer))
    p = UInt(pointer(t.data))
    return lo ≤ p && p + nbytes ≤ lo + length(buffer)
end

# The blocks that compaction is concerned with: dense data of bits type in a `Vector`.
iscompactable(b) = false
iscompactable(b::HostTensorMap) = isbitstype(scalartype(b))

# Visit every block of the live tensors in `slots`, once per distinct data vector.
function foreach_block(f, slots)
    seen = IdDict{Any, Nothing}()
    for (container, key) in slots
        t = container[key]
        t isa Union{TensorMap, AbstractBlockTensorMap} || continue
        for b in (t isa TensorMap ? (t,) : _stored_blocks(t))
            iscompactable(b) || continue
            haskey(seen, b.data) && continue
            seen[b.data] = nothing
            f(b)
        end
    end
    return nothing
end

"""
    tensor_slots(containers...)

Collect the slots of all entries of the given containers, in the format that
[`compact!`](@ref MPSKit.compact!) expects, i.e. as `(container, key)` pairs.
"""
tensor_slots(containers...) =
    [(c, k) for c in containers for k in eachindex(c)]

"""
    compact!(storage::EnvironmentStorage, slots; force = false) -> Bool

Compact the buffer of `storage`, given the live tensors in `slots`, an iterable of
`(container, key)` pairs such that `container[key]` is a live tensor. Entries that are not tensors
are ignored, and tensors that occur more than once, or that share their data, are only stored once.

For [`DiskStorage`](@ref), only `TensorMap`s with `Vector` storage and a bits scalar type are
moved, either on their own or as blocks of a block tensor. Other entries, such as adjoint tensors,
are left where they are. A compaction is triggered when the buffer was outgrown, i.e. tensors are
spread over several buffers, when live tensors are found outside of the buffer, e.g. because they
were not allocated from `storage`, or when more than half of the part of the buffer that has been
handed out is no longer in use. In that case, a new buffer is created that is just large enough to
hold all live tensors, which are then copied over and rebound: `TensorMap`s through
`container[key] = t′`, the blocks of block tensors in place. The current buffer is retired, i.e.
kept alive until the next compaction, while the one retired before is released, as are the
buffers that were filled up since the last compaction (see [`DiskStorage`](@ref)). Set `force = true`
to compact unconditionally.

Returns whether a compaction took place. For [`MemoryStorage`](@ref) this is a no-op.

The disk space of the new buffer is reserved up front, after releasing the retired buffer. If the
file system does not have enough space, or the new buffer cannot be created with `fallback = true`
(see [`DiskStorage`](@ref)), the compaction is skipped with a warning and `false` is returned,
leaving all tensors where they are. Only when there is no buffer yet to keep the tensors in does
`fallback = true` keep them on the heap instead. With `fallback = false`, errors other than a full
file system are rethrown, as is a full file system when there is no buffer yet.

!!! note
    Tensors that were obtained from `storage` but are not included in `slots` are not moved to
    the new buffer. They remain valid, but keep their old buffer, and thus its disk space, alive
    for as long as they are referenced.
"""
function compact!(::MemoryStorage, slots; release_retired::Bool = false, kwargs...)
    release_retired && _maybe_host_gc_trim!()
    return false
end
function compact!(storage::HostEnvStorage, slots; kwargs...)
    slots_vec = collect(slots)
    _clear_host_env_dev_caches!(slots_vec; drop_lru = false)
    compacted = compact!(storage.backing, slots_vec; kwargs...)
    # Only drop LRU entries and unregister host DMA ranges if compaction actually relocated
    # slot buffers, so stale pointers/bytes are never tracked or dropped on skipped compactions.
    if compacted
        if _host_env_drop_pages_mode() === :auto
            last_oid = UInt(0)
            seen = nothing
            for (c, _) in slots_vec
                owner = _slot_container_key(c)
                oid = objectid(owner)
                if oid == last_oid
                    continue
                elseif seen !== nothing && (oid in seen)
                    continue
                end
                if last_oid == UInt(0)
                    last_oid = oid
                else
                    seen === nothing && (seen = Set{UInt}((last_oid,)))
                    push!(seen, oid)
                end
                _host_env_lru_drop_owner!(owner)
            end
        end
        _clear_host_env_dev_caches!(slots_vec; unregister_host = true, drop_lru = false)
    end
    return compacted
end

# Relocate a single compactable block `b` into `newbuffer`, deduplicating shared data vectors
# while preserving distinct spaces for tensors that alias the same underlying `Vector`.
function _relocate_block!(
        moved::IdDict{Any, Any}, newbuffer::BufferAllocator{MmapStorage},
        b::HostTensorMap{T}
    ) where {T}
    existing = get(moved, b.data, nothing)
    if existing !== nothing
        b′ = existing::HostTensorMap{T}
        if space(b′) == space(b)
            return b′, 0
        end
        TT = tensormaptype(spacetype(b), numout(b), numin(b), typeof(b′.data))
        return TT(b′.data, space(b)), 0
    end
    b′ = TensorOperations.tensoralloc(typeof(b), space(b), Val(true), newbuffer)
    copy!(b′, b)
    moved[b.data] = b′
    moved[b′.data] = b′
    return b′, data_bytes(b′)
end

# the free disk space that `compact!` wants beyond the new buffer before collecting garbage
_compact_headroom(required::Int) = max(64 * 1024 * 1024, required ÷ 10)

# A previously retired buffer, handed out of `storage.lock` by `compact!` to be released
mutable struct RetiredRelease
    retired::Union{Nothing, BufferAllocator{MmapStorage}}
    const required::Int
end

# Drop the retired buffer and collect garbage, such that `ReleaseMmap` unmaps it, and its unlinked
# scratch file gives back its blocks. This must not run under `storage.lock`: a held
# `ReentrantLock` disables finalizers, which would defer the `munmap` until the lock is released.
@noinline function release_scratch_space!(r::RetiredRelease, dir::String)
    r.retired = nothing
    GC.gc(false)
    if _disk_available_bytes(dir) < UInt64(r.required) + UInt64(_compact_headroom(r.required))
        GC.gc(true)
    end
    return nothing
end

# Skip a compaction whose new buffer cannot be created, keeping the tensors where they are, when
# the disk is full or `fallback` is set; without a buffer to keep them in, `fallback` keeps them on
# the heap. Returns `nothing` when the caller has to (re)throw `err`.
function compact_skipped!(storage::DiskStorage, err, required, available, inside, live)
    if length(storage.buffer) > 0
        if _is_enospc(err)
            warn_compact_skipped(storage.dir, required, available)
        elseif storage.fallback
            warn_compact_skipped(storage.dir, required, available, err)
        else
            return nothing
        end
        storage.live_bytes = inside
        return false
    elseif storage.fallback
        warn_scratch_failure(storage.dir, err)
        storage.failed = true
        storage.live_bytes = live
        return false
    end
    return nothing
end

function compact!(
        storage::DiskStorage, slots; force::Bool = false, release_retired::Bool = false
    )
    slots = collect(slots) # traversed several times
    # The retired buffer is released, and garbage is collected, outside of the lock, at most once.
    # The decision is then taken anew, as other tasks may have changed `storage` in the meantime.
    r = compact_step!(storage, slots, force, true)
    compacted = if r isa Bool
        r
    else
        release_scratch_space!(r, storage.dir)
        compact_step!(storage, slots, force, false)::Bool
    end
    if release_retired
        release_retired!(storage)
        _maybe_host_gc_trim!()
    end
    return compacted
end

"""
    release_retired!(storage::EnvironmentStorage; gc::Bool = false) -> Bool

Drop any previously retired buffer held by `storage` (such as a previous-generation mmap
buffer kept alive after [`compact!`](@ref MPSKit.compact!) on [`DiskStorage`](@ref))
outside `storage.lock`. Any live tensors or views carved out of that buffer remain valid
because the underlying `MmapStorage` handle is reference-counted and is only unmapped once
no references remain. Set `gc = true` to trigger a minor GC if a retired buffer was dropped.
Returns `true` if a retired buffer was released, and `false` otherwise.
"""
function release_retired!(storage::DiskStorage; gc::Bool = false)::Bool
    retired = lock(storage) do
        r = storage.retired
        storage.retired = nothing
        return r
    end
    isnothing(retired) && return false
    retired = nothing
    gc && GC.gc(false)
    return true
end
release_retired!(storage::HostEnvStorage; kwargs...) =
    release_retired!(storage.backing; kwargs...)
release_retired!(::EnvironmentStorage; kwargs...) = false

# One locked attempt at compacting `storage`: returns whether a compaction took place, or, if
# `may_unlock`, a `RetiredRelease` when space has to be released outside of the lock first.
function compact_step!(storage::DiskStorage, slots, force::Bool, may_unlock::Bool)
    return lock(storage) do
        buffer = storage.buffer

        # the live tensors, and how much of the buffer they take up
        live = 0
        inside = 0
        occupied = 0
        outside = 0
        foreach_block(slots) do b
            nbytes = data_bytes(b)
            alignment = TensorOperations._buffer_alignment(scalartype(b), buffer)
            live += nbytes + alignment - 1 # worst-case padding
            if inbuffer(b, buffer)
                inside += nbytes
                # including padding, which does not count as dead space
                occupied += TensorOperations._alignup(nbytes, alignment)
            else
                outside += 1
            end
        end

        # release a previously retired buffer once there is nothing live and no active mapping
        if live == 0 && length(buffer) == 0 && !isnothing(storage.retired)
            storage.retired = nothing
        end

        # small problems stay on the heap, and so do all problems after a failure to create a file
        if length(buffer) == 0 && (storage.failed || (!force && live ≤ storage.threshold))
            storage.live_bytes = live
            return false
        end

        used = min(Int(buffer.offset), length(buffer))
        needed = force || isoverflowed(storage) || outside > 0 ||
            2 * (used - occupied) > used
        if !needed
            storage.live_bytes = inside
            return false
        end

        # Release the previously retired mapping BEFORE allocating `newbuffer`, such that its
        # unlinked scratch file gives back its blocks first. This happens outside of the lock (see
        # `release_scratch_space!`), as does collecting garbage when the disk is running full.
        required = iszero(live) ? 0 : Int(TensorOperations._buffersz(live))
        avail = typemax(UInt64)
        if required > 0
            avail = _disk_available_bytes(storage.dir)
            short = avail < UInt64(required) + UInt64(_compact_headroom(required))
            if may_unlock && (!isnothing(storage.retired) || short)
                r = RetiredRelease(storage.retired, required)
                storage.retired = nothing
                return r
            end
        end
        # only still set if another task compacted while the lock was released, or if `live == 0`
        storage.retired = nothing
        if avail < UInt64(required)
            err = SystemError("mmap preallocate", Libc.ENOSPC)
            res = compact_skipped!(storage, err, required, avail, inside, live)
            isnothing(res) && throw(err)
            return res
        end

        # move all live tensors to a new buffer, preallocating blocks so ENOSPC raises a catchable
        # SystemError here rather than SIGBUS mid-copy
        newbuffer = try
            mmap_allocator(storage.dir, live; preallocate = true)
        catch err
            err isa Union{SystemError, Base.IOError} || rethrow()
            res = compact_skipped!(
                storage, err, required, _disk_available_bytes(storage.dir), inside, live
            )
            isnothing(res) && rethrow()
            return res
        end
        # data => relocated block, also for the new data, as block tensors may occur repeatedly
        moved = IdDict{Any, Any}()
        nbytes = 0
        for (container, key) in slots
            t = container[key]
            if t isa TensorMap
                if iscompactable(t)
                    t′, added = _relocate_block!(moved, newbuffer, t)
                    container[key] = t′
                    nbytes += added
                end
            elseif t isa JordanMPOTensor
                for (I, b) in nonzero_pairs(t.tensors)
                    if iscompactable(b)
                        b′, added = _relocate_block!(moved, newbuffer, b)
                        t.tensors[I] = b′
                        nbytes += added
                    end
                end
            elseif t isa AbstractBlockTensorMap
                for (I, b) in nonzero_pairs(t)
                    if iscompactable(b)
                        b′, added = _relocate_block!(moved, newbuffer, b)
                        t[I] = b′
                        nbytes += added
                    end
                end
            end
        end
        newbuffer.offset ≤ length(newbuffer) ||
            error("compaction did not fit the live tensors into the new buffer")

        storage.retired = buffer
        storage.buffer = newbuffer
        empty!(storage.earlier)
        storage.live_bytes = nbytes
        return true
    end
end

