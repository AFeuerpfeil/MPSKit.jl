# Storage of environment tensors
# ------------------------------
# Environments hold on to large tensors for a long time, which puts a lot of pressure on the
# garbage collector at large bond dimensions. As an alternative to the regular heap, the tensors
# can be carved out of a single memory-mapped scratch file per environments object, which the
# operating system pages in and out as needed, and which the garbage collector does not see.

# Memory-mapped storage
# ---------------------
# Whether memory-mapped storage is available. Mappings are reference counted, which requires
# wrapping foreign memory in a `Memory` that can carry a finalizer, and a direct interface to `mmap`.
# There is deliberately no fallback without reference counting, as arrays carved out of a mapping
# could then outlive it.
const REFCOUNTED_MMAP = isdefined(Core, :Memory) && Sys.isunix()

# Reference counted mapping, unmapped once the last `Memory` that wraps it is finalized. This
# cannot be achieved by having the wrappers keep an `Mmap.mmap` array alive: an object that is
# only reachable through finalizers is finalized in the same collection, which would unmap it.
# The handle itself therefore has no finalizer, and only serves as a shared counter.
mutable struct MmapHandle
    const ptr::Ptr{Cvoid}
    const len::Int
    @atomic refs::Int
end

# the number of mappings that are alive, for diagnostics and tests
const LIVE_MAPPINGS = Threads.Atomic{Int}(0)
live_mappings() = LIVE_MAPPINGS[]

# Registry of live `MmapStorage` mappings (base address => length), consulted by
# `_release_mmap_range!` so that `madvise(MADV_DONTNEED)` is only ever issued on file-backed
# `MAP_SHARED` scratch mappings (where it is data-preserving), never on anonymous heap memory
# (where it would zero the pages). `lock(::SpinLock)` disables finalizers on the holding thread,
# so the `ReleaseMmap` finalizer can safely take this lock too.
struct _MmapRegistryEntry
    base::UInt
    len::Int
    dir::String
end

const _MMAP_REGISTRY_LOCK = Threads.SpinLock()
const _MMAP_REGISTRY_SORTED = _MmapRegistryEntry[]
const _MMAP_REGISTRY_COUNT = Threads.Atomic{Int}(0)

# Caller must hold `_MMAP_REGISTRY_LOCK`.
@inline function _mmap_registry_search_locked(p::UInt)::Int
    v = _MMAP_REGISTRY_SORTED
    lo = 1
    hi = length(v)
    ans = 0
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        if v[mid].base <= p
            ans = mid
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return ans
end

# Caller must hold `_MMAP_REGISTRY_LOCK`.
function _mmap_registry_insert_locked!(base::UInt, len::Int, dir::String)::Nothing
    v = _MMAP_REGISTRY_SORTED
    idx = _mmap_registry_search_locked(base)
    if idx != 0 && (@inbounds v[idx].base) == base
        @inbounds v[idx] = _MmapRegistryEntry(base, len, dir)
    else
        insert!(v, idx + 1, _MmapRegistryEntry(base, len, dir))
        Threads.atomic_add!(_MMAP_REGISTRY_COUNT, 1)
    end
    return nothing
end

# Caller must hold `_MMAP_REGISTRY_LOCK`.
function _mmap_registry_delete_locked!(base::UInt)::Nothing
    v = _MMAP_REGISTRY_SORTED
    idx = _mmap_registry_search_locked(base)
    if idx != 0 && (@inbounds v[idx].base) == base
        deleteat!(v, idx)
        Threads.atomic_sub!(_MMAP_REGISTRY_COUNT, 1)
    end
    return nothing
end

struct ReleaseMmap
    handle::MmapHandle
end
function (r::ReleaseMmap)(_)
    h = r.handle
    if (@atomic h.refs -= 1) == 0
        lock(_MMAP_REGISTRY_LOCK)
        try
            _mmap_registry_delete_locked!(UInt(h.ptr))
        finally
            unlock(_MMAP_REGISTRY_LOCK)
        end
        ccall(:munmap, Cint, (Ptr{Cvoid}, Csize_t), h.ptr, h.len)
        Threads.atomic_sub!(LIVE_MAPPINGS, 1)
    end
    return nothing
end

"""
    MmapStorage(undef, n::Integer; dir = Defaults.envdir(), preallocate::Bool = false)

Byte vector of length `n` that is backed by a memory-mapped scratch file in `dir`, rather than by
Julia's heap. This serves as the storage type of a `TensorOperations.BufferAllocator`, such that
the arrays it hands out live in the scratch file. `similar` creates a new mapping in the same
directory, which is how the buffer grows.

The file is removed immediately after mapping it: the mapping remains valid, and the disk space is
reclaimed once the mapping is released. Mappings are reference counted: a mapping is only released
once neither the `MmapStorage` nor any of the arrays carved out of it are alive, such that these
arrays can safely outlive the storage.

When `preallocate = true`, disk blocks are reserved eagerly via `posix_fallocate` on Linux (falling
back to `truncate` plus an available-space check on filesystems that do not support it), raising a
catchable `SystemError` if the filesystem is out of space rather than failing later with `SIGBUS`
when writing through the mapping.

!!! note
    This requires Julia 1.11 or later on a Unix system, and throws an `ArgumentError` elsewhere.

See also [`Defaults.envdir`](@ref MPSKit.Defaults.envdir).
"""
struct MmapStorage <: DenseVector{UInt8}
    data::Vector{UInt8}
    dir::String
    handle::Union{Nothing, MmapHandle} # `nothing` for empty storage, which has no mapping
end


# whether `err` signals a full file system (`Base.IOError` codes are negated `errno`s)
_is_enospc(err::SystemError) = err.errnum == Libc.ENOSPC
_is_enospc(err::Base.IOError) = err.code == -Libc.ENOSPC
_is_enospc(_) = false

@static if Sys.islinux()
    # `posix_fallocate` returns the error code rather than setting `errno`, and is retried when
    # interrupted by a signal (e.g. from the profiler). `off_t` is only 64 bits wide on 64-bit
    # systems, so 32-bit systems call the large-file variant.
    function _posix_fallocate(fd::RawFD, n::Int)::Cint
        while true
            rc = @static if Sys.WORD_SIZE == 64
                ccall(:posix_fallocate, Cint, (RawFD, Int64, Int64), fd, Int64(0), Int64(n))
            else
                ccall(:posix_fallocate64, Cint, (RawFD, Int64, Int64), fd, Int64(0), Int64(n))
            end
            rc == Libc.EINTR || return rc
        end
    end
end

function _reserve_scratch_file!(io::IOStream, n::Int, dir::AbstractString, preallocate::Bool)
    if preallocate && n > 0
        @static if Sys.islinux()
            rc = _posix_fallocate(_rawfd(fd(io)), n)
            if rc == 0
                return nothing
                # glibc emulates `posix_fallocate` with `pwrite` where the file system does not
                # support `fallocate` (`EOPNOTSUPP`), so this mainly catches `ENOSYS`/`EINVAL`,
                # or other C libraries
            elseif rc == Libc.EOPNOTSUPP || rc == Libc.ENOSYS || rc == Libc.EINVAL
                _disk_available_bytes(dir) < UInt64(n) &&
                    throw(SystemError("posix_fallocate", Libc.ENOSPC))
                truncate(io, n)
                return nothing
            else
                throw(SystemError("posix_fallocate", rc))
            end
        else
            _disk_available_bytes(dir) < UInt64(n) &&
                throw(SystemError("mmap preallocate", Libc.ENOSPC))
            truncate(io, n)
            return nothing
        end
    end
    truncate(io, n)
    return nothing
end

function MmapStorage(
        ::UndefInitializer, n::Integer;
        dir::AbstractString = Defaults.envdir(), preallocate::Bool = false
    )
    REFCOUNTED_MMAP || throw(
        ArgumentError("memory-mapped storage requires Julia 1.11 or later on a Unix system")
    )
    n ≥ 0 || throw(ArgumentError("invalid length $n"))
    iszero(n) && return MmapStorage(UInt8[], String(dir), nothing)
    @static if REFCOUNTED_MMAP
        isdir(dir) || mkpath(dir)
        path, io = mktemp(dir; cleanup = false) # removed right below
        ptr = try
            _reserve_scratch_file!(io, Int(n), dir, preallocate)
            p = ccall(
                :jl_mmap, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t, Cint, Cint, RawFD, Int64),
                C_NULL, n, Mmap.PROT_READ | Mmap.PROT_WRITE, Mmap.MAP_SHARED, _rawfd(fd(io)), 0
            )
            systemerror("memory mapping failed", reinterpret(Int, p) == -1)
            p
        finally
            close(io)
            rm(path; force = true)
        end
        dir_str = String(dir)
        handle = MmapHandle(ptr, Int(n), 0)
        Threads.atomic_add!(LIVE_MAPPINGS, 1)
        registered = false
        try
            lock(_MMAP_REGISTRY_LOCK)
            try
                _mmap_registry_insert_locked!(UInt(ptr), Int(n), dir_str)
                registered = true
            finally
                unlock(_MMAP_REGISTRY_LOCK)
            end
            mem = wrap_mapping(handle, Ptr{UInt8}(ptr), n)
            data = Base.wrap(Array, mem, (Int(n),))
            return MmapStorage(data, dir_str, handle)
        catch
            # Only tear down the mapping directly if no `Memory` wrapper holds a finalizer ref;
            # otherwise `ReleaseMmap` owns cleanup and will unregister/munmap on collection.
            if (@atomic handle.refs) == 0
                if registered
                    lock(_MMAP_REGISTRY_LOCK)
                    try
                        _mmap_registry_delete_locked!(UInt(ptr))
                    finally
                        unlock(_MMAP_REGISTRY_LOCK)
                    end
                end
                ccall(:munmap, Cint, (Ptr{Cvoid}, Csize_t), ptr, n)
                Threads.atomic_sub!(LIVE_MAPPINGS, 1)
            end
            rethrow()
        end
    end
end
MmapStorage(::UndefInitializer, dims::Tuple{Integer}; kwargs...) =
    MmapStorage(undef, only(dims); kwargs...)

# `fd(::IOStream)` does not return a `RawFD` on all versions of Julia
_rawfd(fd::RawFD) = fd
_rawfd(fd::Integer) = RawFD(fd)

Base.size(s::MmapStorage) = size(s.data)
Base.length(s::MmapStorage) = length(s.data)
Base.IndexStyle(::Type{MmapStorage}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(s::MmapStorage, i::Int) = s.data[i]
Base.@propagate_inbounds Base.setindex!(s::MmapStorage, v, i::Int) = (s.data[i] = v; s)
Base.pointer(s::MmapStorage) = pointer(s.data)
Base.pointer(s::MmapStorage, i::Integer) = pointer(s.data, i)
Base.unsafe_convert(::Type{Ptr{UInt8}}, s::MmapStorage) = pointer(s)
Base.elsize(::Type{MmapStorage}) = 1
Base.strides(::MmapStorage) = (1,)
Base.similar(s::MmapStorage, ::Type{UInt8}, dims::Tuple{Int}) =
    MmapStorage(undef, only(dims); dir = s.dir)

# the default would copy the data to the heap, but share the handle of the original mapping
function Base.deepcopy_internal(s::MmapStorage, dict::IdDict)
    return get!(() -> copyto!(similar(s, length(s)), s), dict, s)::MmapStorage
end

# Arrays served from a memory-mapped buffer are regular `Array`s, each one backed by its own
# `Memory{T}`, which holds a reference to the mapping. Note that arrays have to start at the
# beginning of their `Memory`, rather than at an offset into a shared one, as code that works with
# the parent memory of an array, such as TensorKit's index manipulations, does not always account
# for such an offset.
@static if REFCOUNTED_MMAP
    # wrap `n` elements of the mapping starting at `ptr` in a `Memory` that keeps the mapping alive
    function wrap_mapping(h::MmapHandle, ptr::Ptr{T}, n::Integer) where {T}
        mem = unsafe_wrap(Memory{T}, ptr, n)
        @atomic h.refs += 1
        try
            return finalizer(ReleaseMmap(h), mem)
        catch
            @atomic h.refs -= 1
            rethrow()
        end
    end

    function TensorOperations.unsafe_buffer_wrap(
            ::Type{A}, buffer::BufferAllocator{MmapStorage}, start, structure
        ) where {A <: Array}
        T = eltype(A)
        isbitstype(T) ||
            throw(ArgumentError("memory-mapped storage requires a bits type, got $T"))
        storage = buffer.buffer
        # the storage has to stay alive until the new array holds its own reference
        GC.@preserve storage begin
            handle = storage.handle
            # fails for instance after deserialization, which does not restore mappings
            handle !== nothing && handle.ptr == Ptr{Cvoid}(pointer(storage)) ||
                throw(ArgumentError("memory-mapped storage is not backed by a live mapping"))
            ptr = Ptr{T}(pointer(storage) + start)
            return Base.wrap(Array, wrap_mapping(handle, ptr, prod(structure)), structure)
        end
    end
end

