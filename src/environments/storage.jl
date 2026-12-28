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

function _disk_available_bytes(dir::AbstractString)::UInt64
    p = abspath(String(dir))
    while !ispath(p)
        parent = dirname(p)
        parent == p && break
        p = parent
    end
    return try
        UInt64(Base.Filesystem.diskstat(p).available)
    catch
        typemax(UInt64)
    end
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

# Environment storage
# -------------------
"""
    abstract type EnvironmentStorage end

Supertype of the strategies for storing the tensors of an environments object.

See also [`MemoryStorage`](@ref), [`DiskStorage`](@ref), and [`HostEnvStorage`](@ref).
"""
abstract type EnvironmentStorage end

"""
    MemoryStorage()

Store environment tensors on the regular, garbage-collected heap (or directly in device memory for
GPU-backed states).

On CPU, replacing a slot rebinds the entry without mutating the old tensor, so anyone holding a
previously returned tensor keeps it unchanged. On device-backed storage (e.g. `CuArray`),
`MemoryStorage` follows the same lifetime contract as [`HostEnvStorage`](@ref): tensors returned
by `leftenv`, `rightenv`, or direct `GLs`/`GRs` indexing are valid only until the next mutating
operation on that environments object (`recalculate!`, `leftenv`/`rightenv` after a state change,
`changebonds!`, or `release_environments!`), as replaced slots may be overwritten in place or
eagerly freed to prevent double environment residency in VRAM. Set `MPSKIT_ENV_EAGER_FREE=false`
(or the `"env_eager_free"` preference to `false`) to disable eager freeing and revert to plain
rebinding on device storage.

This is not the default of [`environments`](@ref), which constructs [`DiskStorage`](@ref) where it
is supported, see [`Defaults.environment_storage`](@ref MPSKit.Defaults.environment_storage). Pass
`storage = MemoryStorage()` to keep the environments on the heap, or switch the default off with
`MPSKit.Defaults.set_environment_storage!(:memory)`. Environments that algorithms construct for their
own temporary use are always in `MemoryStorage`.

See also [`DiskStorage`](@ref) and [`HostEnvStorage`](@ref).
"""
struct MemoryStorage <: EnvironmentStorage end

"""
    DiskStorage(; dir = Defaults.envdir(), sizehint = 0, threshold = 0, fallback = false)

Store environment tensors in a memory-mapped scratch file in `dir`, which keeps them out of the
garbage-collected heap, and lets the operating system page them out under memory pressure. This is
worthwhile when the environments dominate the memory footprint, and the time spent in garbage
collection becomes significant, i.e. at large bond dimensions.

This is the default storage of [`environments`](@ref) where it is supported, i.e. on Julia 1.11 or
later on a Unix system, see [`Defaults.environment_storage`](@ref MPSKit.Defaults.environment_storage); elsewhere
the default silently is [`MemoryStorage`](@ref), while an explicit `DiskStorage()` throws. The default can be
switched off with `MPSKit.Defaults.set_environment_storage!(:memory)` or the environment variable
`MPSKIT_ENV_STORAGE=memory`. Each environments object owns its own scratch file, which is only
created once its tensors are first compacted, so that small problems do not pay for one.

Disk storage is useful when the environments are used one site at a time: finite sweeps and
sequential [`VUMPS`](@ref) (`sequential = true`). It is not useful when the environments of all
sites are used at once, as in the default `VUMPS` and in `GradientGrassmann` with a concurrent
scheduler: there it only adds overhead, so those algorithms by default copy environments from
`DiskStorage` into `MemoryStorage` (see their keyword `disk_environments`).

Finite environments in `DiskStorage` do not cache the prepared halves of the effective
Hamiltonians, which would live on the heap and can be several times larger than the environments.
The halves are instead recomputed at every local update, which trades time for memory: measured
on finite `DMRG` and `DMRG2` this costs about 9-10% of the run time, and more allocations.

The scratch file is only created when the tensors are first compacted (see
[`compact!`](@ref MPSKit.compact!)), and not at all as long as all tensors of the environments together
take up at most `threshold` bytes: they then stay on the heap, such that small problems do not pay for
a file. Above the threshold, the behavior is the same as without one. With `fallback = true`, a scratch
file that cannot be created, for instance because `dir` is missing or not writable, causes a single
warning and the tensors to stay on the heap, rather than an error. The default storage of
[`environments`](@ref) uses both, see [`Defaults.environment_storage`](@ref MPSKit.Defaults.environment_storage).

All tensors are carved out of memory-mapped buffers, the first of which has `sizehint` bytes. A
buffer never grows in place: when a tensor does not fit, a new, larger buffer is mapped, and new
tensors are carved out of that one. Tensors that were allocated earlier keep their buffer alive, so
they stay valid and never move, and, once a file exists, tensors therefore do not end up on the heap. As the files are
sparse, only the part of a buffer that is written to takes up memory or disk space, so the
`sizehint` does not need to be accurate. A [`compact!`](@ref MPSKit.compact!) moves all live
tensors into a single new buffer that is just large enough to hold them, and releases the others.

!!! note
    This requires Julia 1.11 or later on a Unix system, and throws an `ArgumentError` elsewhere.

!!! warning
    `dir` should be on an actual, preferably node-local, disk. A `tmpfs` file system, which is what
    `/tmp` is on some systems, is backed by memory itself, and does therefore not relieve it.

!!! warning
    The scratch files are sparse, so disk space is only claimed when data is written. If the file
    system runs full at that point, the process is killed by a `SIGBUS`. Only the buffer that
    [`compact!`](@ref MPSKit.compact!) moves the live tensors into has its disk space reserved up
    front; the initial buffer, `similar`, and the buffers that `reserve!` grows into stay sparse.

!!! warning
    Allocations and compactions are serialized by a lock, but tensors must not be in use while
    they are being compacted.
"""
mutable struct DiskStorage <: EnvironmentStorage
    buffer::BufferAllocator{MmapStorage}
    const dir::String
    # previous-generation buffer, kept alive for one more compaction cycle
    retired::Union{Nothing, BufferAllocator{MmapStorage}}
    # estimate of the number of bytes in use: exact after a compaction, upper bound afterwards
    live_bytes::Int
    # the buffers that were filled up and replaced by a larger one since the last compaction
    earlier::Vector{BufferAllocator{MmapStorage}}
    const lock::ReentrantLock
    const threshold::Int # below this many bytes of live tensors, no file is created
    const fallback::Bool # warn and stay on the heap if the file cannot be created
    failed::Bool # a file could not be created, and `fallback` is set
end

function DiskStorage(;
        dir::AbstractString = Defaults.envdir(), sizehint::Integer = 0,
        threshold::Integer = 0, fallback::Bool = false
    )
    failed = false
    buffer = try
        mmap_allocator(String(dir), sizehint)
    catch err
        (fallback && err isa Union{SystemError, Base.IOError}) || rethrow()
        warn_scratch_failure(dir, err)
        failed = true
        BufferAllocator{MmapStorage}()
    end
    return DiskStorage(
        buffer, String(dir), nothing, 0, BufferAllocator{MmapStorage}[], ReentrantLock(),
        threshold, fallback, failed
    )
end

function warn_scratch_failure(dir, err)
    @warn "could not create a scratch file in $(repr(dir)) for the environments (`MPSKIT_ENV_DIR`), keeping them in memory" exception = err _id = (:mpskit_scratch_failure, String(dir)) maxlog = 1
    return nothing
end

function warn_compact_skipped(dir, required::Integer, available::Integer, err = nothing)
    if isnothing(err)
        @warn "skipping environment compaction in $(repr(dir)): need $(Base.format_bytes(required)) but only $(Base.format_bytes(available)) available; keeping existing tensors intact" _id = (:mpskit_compact_enospc, String(dir)) maxlog = 1
    else
        @warn "skipping environment compaction in $(repr(dir)): could not create a new scratch file ($(Base.format_bytes(required)) needed); keeping existing tensors intact" exception = err _id = (:mpskit_compact_failed, String(dir)) maxlog = 1
    end
    return nothing
end

function mmap_allocator(dir::String, sizehint::Integer; preallocate::Bool = false)
    buffer = BufferAllocator{MmapStorage}() # empty, does not create a mapping
    # replace the storage even if empty, such that it grows within `dir`
    sz = iszero(sizehint) ? 0 : TensorOperations._buffersz(sizehint)
    buffer.buffer = MmapStorage(undef, sz; dir, preallocate)
    return buffer
end

Base.lock(f::Function, storage::DiskStorage) = lock(f, storage.lock)

function Base.show(io::IO, storage::DiskStorage)
    return print(
        io, "DiskStorage(", repr(storage.dir), "; ", Base.format_bytes(storage.live_bytes),
        " of ", Base.format_bytes(length(storage.buffer)), " in use)"
    )
end

"""
    isoverflowed(storage::EnvironmentStorage) -> Bool

Whether `storage` had to start a new buffer since its last compaction, such that its tensors are
spread over multiple buffers.
"""
isoverflowed(::EnvironmentStorage) = false
isoverflowed(storage::DiskStorage) = !isempty(storage.earlier)

# a copy starts out empty: copies of tensors live on the heap until the next compaction of the copy
function Base.deepcopy_internal(storage::DiskStorage, dict::IdDict)
    return get!(() -> DiskStorage(; storage.dir, storage.threshold, storage.fallback), dict, storage)::DiskStorage
end

# the same holds after serialization, which could not restore the mappings of the buffers, and
# would only write out their contents
function Serialization.serialize(s::AbstractSerializer, storage::DiskStorage)
    Serialization.serialize_cycle_header(s, storage) && return nothing
    Serialization.serialize(s, (storage.dir, storage.threshold, storage.fallback))
    return nothing
end
function Serialization.deserialize(s::AbstractSerializer, ::Type{DiskStorage})
    dir, threshold, fallback = Serialization.deserialize(s)
    storage = DiskStorage(; dir, threshold, fallback)
    Serialization.deserialize_cycle(s, storage)
    return storage
end

"""
    _host_env_disk_default() -> Bool

Whether [`HostEnvStorage()`](@ref) defaults to `disk = true` (backing host slots with
[`DiskStorage`](@ref) in [`Defaults.envdir()`](@ref MPSKit.Defaults.envdir) instead of
[`MemoryStorage`](@ref)).

Controlled by `MPSKIT_HOST_ENV_DISK` and `MPSKIT_ENV_STORAGE` (`Defaults.environment_storage_kind()`):
- `"auto"` or unset / empty (default): `false` whenever `MPSKIT_ENV_STORAGE=memory` (or the
  `"env_storage"` preference is `:memory`); otherwise `true` whenever `Defaults.envdir_configured()`
  is true (`MPSKIT_ENV_DIR` or `"envdir"` LocalPreference) and `Defaults.envdir_fstype()` is not
  `:tmpfs` (and `REFCOUNTED_MMAP` is supported), and `false` otherwise. Note: an unconfigured
  `tempdir()` stays `disk = false` for `HostEnvStorage()` by default, while Krylov basis
  auto-tiering can still engage a `:local` `tempdir()` under host-RAM pressure.
- `"1"` / `"true"` / `"yes"` / `"on"`: always `true` (using `Defaults.envdir()`); warns once if
  `MPSKIT_ENV_STORAGE=memory` is also active.
- `"0"` / `"false"` / `"no"` / `"off"`: always `false` (memory-backed, even if `MPSKIT_ENV_DIR`
  is set).
- Any other non-empty value throws an `ArgumentError`.
"""
function _host_env_disk_default()::Bool
    env = get(ENV, "MPSKIT_HOST_ENV_DISK", "")
    val = lowercase(strip(env))
    if isempty(env) || val == "auto"
        Defaults.environment_storage_kind() === :memory && return false
        return REFCOUNTED_MMAP && Defaults.envdir_configured() &&
            Defaults.envdir_fstype() !== :tmpfs
    end
    if val in ("1", "true", "yes", "on")
        if Defaults.environment_storage_kind() === :memory
            @warn "Conflicting environment storage settings: `MPSKIT_ENV_STORAGE=memory` (or `env_storage=:memory` preference) is active, but `MPSKIT_HOST_ENV_DISK=$(repr(env))` explicitly requests disk-backed `HostEnvStorage`. Honoring explicit `MPSKIT_HOST_ENV_DISK` (`disk = true`); unset `MPSKIT_HOST_ENV_DISK` or set it to `0`/`auto` to keep `HostEnvStorage` in memory." _id = :mpskit_host_env_disk_storage_conflict maxlog = 1
        end
        return true
    end
    val in ("0", "false", "no", "off") && return false
    throw(
        ArgumentError(
            "invalid `MPSKIT_HOST_ENV_DISK` value $(repr(env)), expected \"auto\" or one of \"true\", \"false\", \"1\", \"0\", \"yes\", \"no\", \"on\", \"off\""
        )
    )
end

"""
    default_tmpdir_path() -> String

Public alias for [`Defaults.envdir`](@ref MPSKit.Defaults.envdir). Returns the directory used
for memory-mapped environment and Krylov basis scratch files.

Precedence: `MPSKIT_ENV_DIR` env var > `"envdir"` LocalPreference > `tempdir()` (on SLURM
clusters, `TMPDIR` typically points to node-local scratch).
"""
default_tmpdir_path()::String = Defaults.envdir()

"""
    set_default_tmpdir_path!(dir::AbstractString)

Public alias for [`Defaults.set_envdir!`](@ref MPSKit.Defaults.set_envdir!). Persistently sets
the default scratch directory for memory-mapped environments and Krylov bases in
`LocalPreferences.toml`. Pass `""` to reset to `tempdir()` (on SLURM clusters, `TMPDIR` usually
points to node-local scratch).
"""
set_default_tmpdir_path!(dir::AbstractString) = Defaults.set_envdir!(dir)

"""
    HostEnvStorage(backing::EnvironmentStorage = MemoryStorage())
    HostEnvStorage(; disk::Bool = _host_env_disk_default(), dir = Defaults.envdir(), sizehint = 0, threshold = 0, fallback = true)

Store environment tensors in host (`Vector`-backed) memory, optionally overflowing to a
memory-mapped scratch file when `backing` is a [`DiskStorage`](@ref) (or `disk = true`), while
staging only active sites onto the compute device on demand.

The default `disk` setting is controlled by `MPSKIT_HOST_ENV_DISK` (default `"auto"`):
- `"auto"` (or unset): automatically selects `disk = true` ([`DiskStorage`](@ref) mmap under
  `Defaults.envdir()`) whenever `MPSKIT_ENV_DIR` is explicitly set in `ENV` (on platforms with
  refcounted mmap), and stays memory-backed (`disk = false`) otherwise.
- `"1"` / `"true"` / `"yes"` / `"on"`: forces `disk = true` using `dir = Defaults.envdir()`.
- `"0"` / `"false"` / `"no"` / `"off"`: forces `disk = false` (memory-backed even when
  `MPSKIT_ENV_DIR` is set).
- Invalid non-empty values throw an `ArgumentError`. An explicit `disk` keyword always overrides
  the environment variables.

When states and operators live on a GPU (e.g. `CuVector`), `HostEnvStorage` avoids holding all
`O(N)` environment tensors in VRAM simultaneously: every slot in `GLs`, `GRs`, `leftBenvs`, and
`rightBenvs` is stored on the host, while a fixed per-container 2-slot device cache stages active
tensors onto the GPU and writes updates back to the host. On CPU (`Vector`-backed states),
staging is a zero-copy pass-through into `backing`.

Finite environments in `HostEnvStorage` do not cache the prepared halves of the effective
Hamiltonians, matching [`DiskStorage`](@ref).

!!! warning
    When using `disk = true` (or `MPSKIT_HOST_ENV_DISK=auto` with `MPSKIT_ENV_DIR` set, or
    `MPSKIT_HOST_ENV_DISK=1`), point `MPSKIT_ENV_DIR` to a **node-local SSD** rather than a
    `tmpfs` (RAM-backed) or a network filesystem (e.g. Ceph/NFS) so paging does not stall on
    network I/O or consume RAM-backed scratch. Note that Linux OS mmap page-cache pages still
    count towards process RSS (`VmRSS` / cgroup file cache) until reclaimed by the kernel under
    memory pressure, even though they are reclaimable file-backed pages rather than anonymous heap
    allocations.

See also [`MemoryStorage`](@ref) and [`DiskStorage`](@ref).
"""
struct HostEnvStorage{B <: EnvironmentStorage} <: EnvironmentStorage
    backing::B
end
function HostEnvStorage(;
        disk::Bool = _host_env_disk_default(), dir::AbstractString = Defaults.envdir(),
        sizehint::Integer = 0, threshold::Integer = 0, fallback::Bool = true
    )
    backing = disk ? DiskStorage(; dir, sizehint, threshold, fallback) : MemoryStorage()
    return HostEnvStorage(backing)
end

function Base.show(io::IO, storage::HostEnvStorage)
    return print(io, "HostEnvStorage(", storage.backing, ")")
end

isoverflowed(storage::HostEnvStorage) = isoverflowed(storage.backing)

function Base.deepcopy_internal(storage::HostEnvStorage, dict::IdDict)
    return get!(dict, storage) do
        HostEnvStorage(Base.deepcopy_internal(storage.backing, dict))
    end::typeof(storage)
end

function Serialization.serialize(s::AbstractSerializer, storage::HostEnvStorage)
    Serialization.serialize_cycle_header(s, storage) && return nothing
    Serialization.serialize(s, storage.backing)
    return nothing
end
function Serialization.deserialize(s::AbstractSerializer, ::Type{HostEnvStorage{B}}) where {B}
    backing = Serialization.deserialize(s)::B
    storage = HostEnvStorage{B}(backing)
    Serialization.deserialize_cycle(s, storage)
    return storage
end

# Host/device tensor type mapping and slot indexing helpers for `HostEnvStorage`
Base.@assume_effects :foldable function _host_tensortype(
        ::Type{TensorMap{T, S, N₁, N₂, M}}
    ) where {T, S, N₁, N₂, M}
    return M <: Vector ? TensorMap{T, S, N₁, N₂, M} : TensorMap{T, S, N₁, N₂, Vector{T}}
end
Base.@assume_effects :foldable function _host_tensortype(
        ::Type{BlockTensorMap{TT}}
    ) where {TT}
    HT = _host_tensortype(TT)
    return HT === TT ? BlockTensorMap{TT} : BlockTensorMap{HT}
end
Base.@assume_effects :foldable function _host_tensortype(
        ::Type{BlockTensorMap{TT, E, S, N₁, N₂, N}}
    ) where {TT, E, S, N₁, N₂, N}
    HT = _host_tensortype(TT)
    return HT === TT ? BlockTensorMap{TT, E, S, N₁, N₂, N} : BlockTensorMap{HT, E, S, N₁, N₂, N}
end
Base.@assume_effects :foldable function _host_tensortype(
        ::Type{SparseBlockTensorMap{TT}}
    ) where {TT}
    HT = _host_tensortype(TT)
    return HT === TT ? SparseBlockTensorMap{TT} : SparseBlockTensorMap{HT}
end
Base.@assume_effects :foldable function _host_tensortype(
        ::Type{SparseBlockTensorMap{TT, E, S, N₁, N₂, N}}
    ) where {TT, E, S, N₁, N₂, N}
    HT = _host_tensortype(TT)
    return HT === TT ? SparseBlockTensorMap{TT, E, S, N₁, N₂, N} :
        SparseBlockTensorMap{HT, E, S, N₁, N₂, N}
end
Base.@assume_effects :foldable _host_tensortype(::Type{TT}) where {TT} = TT

Base.@assume_effects :foldable function _like_tensortype(
        ::Type{TensorMap{T, S, N₁, N₂, M}}, ::Type{A}
    ) where {T, S, N₁, N₂, M, A}
    M′ = TensorKit.similarstoragetype(A, T)
    return M′ === M ? TensorMap{T, S, N₁, N₂, M} : TensorMap{T, S, N₁, N₂, M′}
end
Base.@assume_effects :foldable function _like_tensortype(
        ::Type{BlockTensorMap{TT}}, ::Type{A}
    ) where {TT, A}
    DT = _like_tensortype(TT, A)
    return DT === TT ? BlockTensorMap{TT} : BlockTensorMap{DT}
end
Base.@assume_effects :foldable function _like_tensortype(
        ::Type{BlockTensorMap{TT, E, S, N₁, N₂, N}}, ::Type{A}
    ) where {TT, E, S, N₁, N₂, N, A}
    DT = _like_tensortype(TT, A)
    return DT === TT ? BlockTensorMap{TT, E, S, N₁, N₂, N} : BlockTensorMap{DT, E, S, N₁, N₂, N}
end
Base.@assume_effects :foldable function _like_tensortype(
        ::Type{SparseBlockTensorMap{TT}}, ::Type{A}
    ) where {TT, A}
    DT = _like_tensortype(TT, A)
    return DT === TT ? SparseBlockTensorMap{TT} : SparseBlockTensorMap{DT}
end
Base.@assume_effects :foldable function _like_tensortype(
        ::Type{SparseBlockTensorMap{TT, E, S, N₁, N₂, N}}, ::Type{A}
    ) where {TT, E, S, N₁, N₂, N, A}
    DT = _like_tensortype(TT, A)
    return DT === TT ? SparseBlockTensorMap{TT, E, S, N₁, N₂, N} :
        SparseBlockTensorMap{DT, E, S, N₁, N₂, N}
end
Base.@assume_effects :foldable _like_tensortype(::Type{TT}, ::Type) where {TT} = TT

@inline _canonical_slot_index(slots::PeriodicVector, i::Int) = mod1(i, length(slots))
@inline _canonical_slot_index(slots::AbstractVector, i::Int) = Int(i)
@inline _slot_container_key(slots::PeriodicVector) = parent(slots)
@inline _slot_container_key(slots) = slots

function _copy_tensor_data!(
        dst::TensorMap{T, S, N₁, N₂}, src::TensorMap{T, S, N₁, N₂}
    ) where {T, S, N₁, N₂}
    isempty(src.data) || copyto!(dst.data, src.data)
    return dst
end
function _copy_tensor_data!(
        dst::BlockTensorMap{<:TensorMap{T}, T, S, N₁, N₂, N},
        src::BlockTensorMap{<:TensorMap{T}, T, S, N₁, N₂, N},
    ) where {T, S, N₁, N₂, N}
    dp, sp = parent(dst), parent(src)
    @inbounds for i in eachindex(dp, sp)
        _copy_tensor_data!(dp[i], sp[i])
    end
    return dst
end

function _to_host_tensor(backing::EnvironmentStorage, src::TensorMap)
    HT = _host_tensortype(typeof(src))
    dst = allocate_tensor(backing, HT, space(src))
    return _copy_tensor_data!(dst, src)
end
function _to_host_tensor(backing::EnvironmentStorage, src::BlockTensorMap)
    HT = _host_tensortype(typeof(src))
    dst = allocate_tensor(backing, HT, space(src))
    return _copy_tensor_data!(dst, src)
end
function _to_host_tensor(backing::EnvironmentStorage, src::SparseBlockTensorMap)
    HT = _host_tensortype(typeof(src))
    dst = allocate_tensor(backing, HT, space(src))
    for (I, b) in nonzero_pairs(src)
        dst[I] = _to_host_tensor(backing, b)
    end
    return dst
end
_to_host_tensor(backing::EnvironmentStorage, src) = materialize(backing, src)

# Dropping / caching resident mmap pages for `HostEnvStorage` disk-backed slots
# ------------------------------------------------------------------------------
# Pages of a `MAP_SHARED` scratch mapping that were touched stay mapped into the process (and
# count towards `VmRSS` / `ru_maxrss` and the cgroup) until the kernel reclaims them.
# Previously (E2 / 93d86b14), `_release_host_tensor_pages!` ran `msync(MS_SYNC)` + `MADV_PAGEOUT`
# + `MADV_DONTNEED` after every single read and write, stalling on network filesystems and causing
# immediate re-faults on hot slots.
#
# In the default `:auto` mode, we maintain a budgeted LRU registry of disk-backed host slots:
# - Reads and writes touch the slot's LRU entry without blocking or dropping hot slots.
# - Eviction runs only when tracked resident disk bytes, or process/cgroup memory usage, exceeds
#   the configured budget (`MPSKIT_HOST_ENV_RESIDENT_FRACTION` * limit - pinned_bytes).
# - Active slots (the currently cached GPU slots and prefetch target) are never evicted.
# - Evicting a cold slot in `:auto` issues `MADV_DONTNEED` alone (data-preserving on `MAP_SHARED`
#   file mappings; dirty pages remain in the reclaimable page cache and write back asynchronously),
#   adding `MADV_PAGEOUT` only if still above budget, and `msync(MS_SYNC)` only when the cgroup is
#   near its hard limit (> 90% of `memory.max`).
# - Explicit modes `"sync"`, `"async"`, and `"off"` remain supported.

@static if Sys.islinux()
    const _MS_ASYNC = Cint(1)
    const _MS_SYNC = Cint(4)
    const _MADV_WILLNEED = Cint(3)
    const _MADV_DONTNEED = Cint(4)
    const _MADV_PAGEOUT = Cint(21)
end

const _HOST_ENV_DEFAULT_RESIDENT_FRACTION = 0.5
const _HOST_ENV_MSYNC_CGROUP_FRACTION = 0.90
const _HOST_ENV_NETWORK_DROP_CGROUP_FRACTION = 0.95

# Optional test overrides (negative / `nothing` disables the override).
const _HOST_ENV_MEMORY_LIMIT_OVERRIDE = Ref{Int64}(-1)
const _HOST_ENV_MEMORY_USAGE_OVERRIDE = Ref{Int64}(-1)
const _HOST_ENV_BUDGET_OVERRIDE = Ref{Int64}(-1)
const _HOST_ENV_CGROUP_LIMIT_OVERRIDE = Ref{Int64}(-1)
const _HOST_ENV_CGROUP_USAGE_OVERRIDE = Ref{Int64}(-1)

"""
    _host_env_drop_pages_mode() -> Symbol

How host pages of disk-backed (`MmapStorage`) environment tensors are managed for
`HostEnvStorage`, controlled by `MPSKIT_HOST_ENV_DROP_PAGES`:
- `"auto"` (default): LRU-tracked, budgeted eviction with `MADV_DONTNEED` (no synchronous `msync`
  in the hot path; `MADV_PAGEOUT` only if still over budget; `msync(MS_SYNC)` only when cgroup
  usage exceeds 90% of `memory.max`). Reads never drop hot slots.
- `"sync"`: legacy per-access `msync(MS_SYNC)` + `madvise(MADV_PAGEOUT)` + `madvise(MADV_DONTNEED)`.
- `"async"`: per-access `msync(MS_ASYNC)` + `madvise(MADV_DONTNEED)`.
- `"off"` / `"0"` / `"false"` / `"no"`: never release pages.
"""
const _CACHE_HOST_ENV_DROP_PAGES = Defaults._CachedConfig{Symbol}(:auto)

@inline function _host_env_drop_pages_mode()::Symbol
    return Defaults._get_cached_config(_CACHE_HOST_ENV_DROP_PAGES) do
        raw = lowercase(strip(get(ENV, "MPSKIT_HOST_ENV_DROP_PAGES", "")))
        (isempty(raw) || raw == "auto") && return :auto
        raw in ("sync", "1", "true", "yes", "on") && return :sync
        raw == "async" && return :async
        raw in ("off", "0", "false", "no") && return :off
        throw(
            ArgumentError(
                "invalid `MPSKIT_HOST_ENV_DROP_PAGES` value $(repr(raw)), expected \"auto\", \"sync\", \"async\" or \"off\""
            )
        )
    end
end

"""
    _host_env_resident_fraction() -> Float64

Fraction of host memory limit (`Defaults._host_memory_limit_bytes()`, minus pinned staging buffers)
allocated as the resident page-cache budget for `HostEnvStorage` disk-backed slots under
`MPSKIT_HOST_ENV_DROP_PAGES=auto`. Controlled by `MPSKIT_HOST_ENV_RESIDENT_FRACTION` (default `0.5`).
"""
const _CACHE_HOST_ENV_RESIDENT_FRAC = Defaults._CachedConfig{Float64}(_HOST_ENV_DEFAULT_RESIDENT_FRACTION)

@inline function _host_env_resident_fraction()::Float64
    return Defaults._get_cached_config(_CACHE_HOST_ENV_RESIDENT_FRAC) do
        raw = strip(get(ENV, "MPSKIT_HOST_ENV_RESIDENT_FRACTION", ""))
        isempty(raw) && return _HOST_ENV_DEFAULT_RESIDENT_FRACTION
        val = tryparse(Float64, raw)
        if val === nothing || !isfinite(val) || val < 0.0 || val > 1.0
            throw(
                ArgumentError(
                    "invalid `MPSKIT_HOST_ENV_RESIDENT_FRACTION` value $(repr(raw)), expected Float64 in [0.0, 1.0]"
                )
            )
        end
        return val
    end
end

@inline function _host_env_memory_limit_bytes()::Int64
    ov = _HOST_ENV_MEMORY_LIMIT_OVERRIDE[]
    ov >= 0 && return ov
    return Defaults._host_memory_limit_bytes()
end

@inline function _host_env_memory_usage_bytes()::Int64
    ov = _HOST_ENV_MEMORY_USAGE_OVERRIDE[]
    ov >= 0 && return ov
    # Use cgroup `memory.current` only when an actual cgroup limit applies (otherwise the root
    # `/sys/fs/cgroup/memory.current` counts unrelated system processes and would falsely exceed
    # this process's budget). Fall back to process `VmRSS` when there is no enclosing cgroup limit.
    if Defaults._cgroup_memory_limit_bytes() !== nothing
        cg = Defaults._cgroup_memory_usage_bytes()
        cg !== nothing && return cg
    end
    return Defaults._self_rss_bytes()
end

# Returns `(usage, limit)` when a cgroup hard limit applies (or mocked), else `nothing`.
@inline function _host_env_cgroup_pressure()::Union{Nothing, Tuple{Int64, Int64}}
    lim_ov = _HOST_ENV_CGROUP_LIMIT_OVERRIDE[]
    use_ov = _HOST_ENV_CGROUP_USAGE_OVERRIDE[]
    if lim_ov >= 0 && use_ov >= 0
        return (use_ov, lim_ov)
    end
    lim = lim_ov >= 0 ? lim_ov : Defaults._cgroup_memory_limit_bytes()
    lim === nothing && return nothing
    use = use_ov >= 0 ? use_ov : Defaults._cgroup_memory_usage_bytes()
    use === nothing && return nothing
    return (use, lim)
end

@inline function _host_env_cgroup_near_limit()::Bool
    p = _host_env_cgroup_pressure()
    p === nothing && return false
    usage, limit = p
    limit <= 0 && return false
    return Float64(usage) > _HOST_ENV_MSYNC_CGROUP_FRACTION * Float64(limit)
end

@inline function _host_env_cgroup_critical()::Bool
    p = _host_env_cgroup_pressure()
    p === nothing && return false
    usage, limit = p
    limit <= 0 && return false
    return Float64(usage) > _HOST_ENV_NETWORK_DROP_CGROUP_FRACTION * Float64(limit)
end

function _warn_network_drop_once(dir::AbstractString)::Nothing
    sub = Defaults.envdir_fs_subtype(dir)
    fs_desc = isempty(sub) ? "network/FUSE" : "network/FUSE ($sub)"
    cg_p = _host_env_cgroup_pressure()
    pct_str = if cg_p !== nothing && cg_p[2] > 0
        " ($(Base.format_bytes(cg_p[1])) / $(Base.format_bytes(cg_p[2])), $(round(100.0 * cg_p[1] / cg_p[2]; digits = 1))%)"
    else
        ""
    end
    @warn "HostEnvStorage is dropping mmap pages (`MADV_DONTNEED`) on a $fs_desc filesystem $(repr(String(dir))) because cgroup memory usage$pct_str exceeds $(round(Int, 100 * _HOST_ENV_NETWORK_DROP_CGROUP_FRACTION))% of its hard limit; page re-faults on network/FUSE storage will be slow. Point `MPSKIT_ENV_DIR` to a node-local disk or set `MPSKIT_ENV_STORAGE=memory`." _id = :mpskit_host_env_network_drop maxlog = 1
    return nothing
end

function _host_env_resident_budget_bytes(pinned_bytes::Integer = 0)::Int64
    ov = _HOST_ENV_BUDGET_OVERRIDE[]
    ov >= 0 && return ov
    limit = _host_env_memory_limit_bytes()
    frac = _host_env_resident_fraction()
    raw_budget = floor(Int64, frac * Float64(limit))
    return max(Int64(0), raw_budget - Int64(max(pinned_bytes, 0)))
end

# Checks whether `[p, p + nb)` lies completely within a live registered `MAP_SHARED` mapping
# and returns its backing directory string, or `nothing` if unregistered.
# Caller must NOT hold `_MMAP_REGISTRY_LOCK`.
function _registered_mmap_dir(p::UInt, nb::Int)::Union{Nothing, String}
    nb > 0 || return nothing
    _MMAP_REGISTRY_COUNT[] > 0 || return nothing
    p_end = p + UInt(nb)
    p_end < p && return nothing
    lock(_MMAP_REGISTRY_LOCK)
    try
        idx = _mmap_registry_search_locked(p)
        idx == 0 && return nothing
        e = @inbounds _MMAP_REGISTRY_SORTED[idx]
        if e.base <= p && p_end <= e.base + UInt(e.len)
            return e.dir
        end
        return nothing
    finally
        unlock(_MMAP_REGISTRY_LOCK)
    end
end

# Checks whether `[p, p + nb)` lies completely within a live registered `MAP_SHARED` mapping.
# Caller must NOT hold `_MMAP_REGISTRY_LOCK`.
function _is_registered_mmap_range(p::UInt, nb::Int)::Bool
    return _registered_mmap_dir(p, nb) !== nothing
end

# Outward page alignment (for `msync` and `MADV_WILLNEED`).
@inline function _mmap_page_align(p::UInt, nb::Int)
    ps = UInt(Mmap.PAGESIZE)
    lo = p & ~(ps - one(UInt))
    hi = (p + UInt(nb) + ps - one(UInt)) & ~(ps - one(UInt))
    return Ptr{Cvoid}(lo), Csize_t(hi - lo)
end

# Inward page alignment (for `MADV_DONTNEED` / `MADV_PAGEOUT`): only touches pages wholly
# contained within `[p, p + nb)` so neighbouring tensors sharing boundary pages are never evicted.
@inline function _mmap_page_align_inward(p::UInt, nb::Int)
    ps = UInt(Mmap.PAGESIZE)
    mask = ps - one(UInt)
    lo = (p + mask) & ~mask
    hi = (p + UInt(nb)) & ~mask
    hi <= lo && return (Ptr{Cvoid}(lo), Csize_t(0))
    return Ptr{Cvoid}(lo), Csize_t(hi - lo)
end

# Returns `true` iff `[p, p + nb)` lies in a live registered scratch mapping and its pages were
# released. Never touches memory outside registered `MAP_SHARED` mappings.
# In `:auto` mode on a `:network`/FUSE filesystem, never issues `MADV_DONTNEED` unless cgroup
# memory usage exceeds 95% of its hard limit (with a one-time warning).
function _release_mmap_range!(
        p::UInt, nb::Int, mode::Symbol = _host_env_drop_pages_mode();
        record_bytes::Bool = true,
    )::Bool
    @static if Sys.islinux()
        (nb > 0 && mode !== :off) || return false
        dir = _registered_mmap_dir(p, nb)
        dir === nothing && return false
        if mode === :auto && !isempty(dir) && Defaults.envdir_fstype(dir) === :network
            _host_env_cgroup_critical() || return false
            _warn_network_drop_once(dir)
        end
        msync_ptr, msync_len = _mmap_page_align(p, nb)
        drop_ptr, drop_len = _mmap_page_align_inward(p, nb)
        t0 = time_ns()
        if mode === :sync
            ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), msync_ptr, msync_len, _MS_SYNC)
            drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_PAGEOUT) # EINVAL on < 5.4
        elseif mode === :async
            ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), msync_ptr, msync_len, _MS_ASYNC)
        elseif mode === :dontneed
            # Pure MADV_DONTNEED: zero sync I/O; dirty pages remain in reclaimable page cache.
        elseif mode === :pageout
            drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_PAGEOUT) # EINVAL on < 5.4
        elseif mode === :sync_pageout
            ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), msync_ptr, msync_len, _MS_SYNC)
            drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_PAGEOUT)
        elseif mode === :auto
            # Direct call in :auto mode behaves like :dontneed (escalating only on cgroup pressure).
            if _host_env_cgroup_near_limit()
                ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), msync_ptr, msync_len, _MS_SYNC)
                drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_PAGEOUT)
            end
        end
        drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_DONTNEED)
        dt = Int64(time_ns() - t0)
        _record_drop_timing!(dt, record_bytes ? Int64(drop_len) : Int64(0))
        return drop_len > 0
    else
        return false
    end
end

# Issue best-effort `MADV_WILLNEED` readahead on `[p, p + nb)` if registered in `_MMAP_REGISTRY`.
# Skipped on `:network`/FUSE filesystems to avoid unnecessary FUSE/RPC round trips.
function _willneed_mmap_range!(p::UInt, nb::Int)::Bool
    @static if Sys.islinux()
        nb > 0 || return false
        dir = _registered_mmap_dir(p, nb)
        dir === nothing && return false
        (!isempty(dir) && Defaults.envdir_fstype(dir) === :network) && return false
        ptr, len = _mmap_page_align(p, nb)
        ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), ptr, len, _MADV_WILLNEED)
        return true
    else
        return false
    end
end

# Collect `(ptr, nbytes)` pairs for all dense arrays of `t` that reside in live `MmapStorage`
# mappings. Returns `(ranges, total_bytes)`.
function _collect_mmap_ranges!(ranges::Vector{Tuple{UInt, Int}}, refs::Vector{Any}, t::TensorMap)::Int
    d = t.data
    d isa DenseArray || return 0
    nb = sizeof(d)
    nb > 0 || return 0
    p = UInt(pointer(d))
    _is_registered_mmap_range(p, nb) || return 0
    push!(ranges, (p, nb))
    push!(refs, d)
    return nb
end
function _collect_mmap_ranges!(ranges::Vector{Tuple{UInt, Int}}, refs::Vector{Any}, t::BlockTensorMap)::Int
    n = 0
    for b in parent(t)
        n += _collect_mmap_ranges!(ranges, refs, b)
    end
    return n
end
function _collect_mmap_ranges!(ranges::Vector{Tuple{UInt, Int}}, refs::Vector{Any}, t::SparseBlockTensorMap)::Int
    n = 0
    for b in nonzero_values(t)
        n += _collect_mmap_ranges!(ranges, refs, b)
    end
    return n
end
_collect_mmap_ranges!(::Vector{Tuple{UInt, Int}}, ::Vector{Any}, x)::Int = 0

"""
    _willneed_host_tensor_pages!(t) -> Int

Issue best-effort `madvise(MADV_WILLNEED)` readahead for the disk-backed (`MmapStorage`) ranges
of `t`, overlapping page-in with ongoing compute/DMA. Never touches heap memory. Returns the
number of bytes advised.
"""
function _willneed_host_tensor_pages!(t::TensorMap)::Int
    d = t.data
    d isa DenseArray || return 0
    nb = sizeof(d)
    advised = GC.@preserve d _willneed_mmap_range!(UInt(pointer(d)), nb)
    return advised ? nb : 0
end
function _willneed_host_tensor_pages!(t::BlockTensorMap)::Int
    n = 0
    for b in parent(t)
        n += _willneed_host_tensor_pages!(b)
    end
    return n
end
function _willneed_host_tensor_pages!(t::SparseBlockTensorMap)::Int
    n = 0
    for b in nonzero_values(t)
        n += _willneed_host_tensor_pages!(b)
    end
    return n
end
_willneed_host_tensor_pages!(x)::Int = 0

"""
    _release_host_tensor_pages!(t, mode = _host_env_drop_pages_mode()) -> Int

Release the resident pages of the host tensor `t` whose data lives in a disk-backed
[`MmapStorage`](@ref) scratch mapping (see [`_host_env_drop_pages_mode`](@ref)). Data in Julia's
heap (`MemoryStorage`, or a `DiskStorage` heap fallback) is never touched. Returns the number of
bytes whose pages were released. The contents of `t` are unchanged.
"""
function _release_host_tensor_pages!(t::TensorMap, mode::Symbol = _host_env_drop_pages_mode())::Int
    d = t.data
    d isa DenseArray || return 0
    nb = sizeof(d)
    released = GC.@preserve d _release_mmap_range!(UInt(pointer(d)), nb, mode)
    return released ? nb : 0
end
function _release_host_tensor_pages!(t::BlockTensorMap, mode::Symbol = _host_env_drop_pages_mode())::Int
    mode === :off && return 0
    n = 0
    for b in parent(t)
        n += _release_host_tensor_pages!(b, mode)
    end
    return n
end
function _release_host_tensor_pages!(t::SparseBlockTensorMap, mode::Symbol = _host_env_drop_pages_mode())::Int
    mode === :off && return 0
    n = 0
    for b in nonzero_values(t)
        n += _release_host_tensor_pages!(b, mode)
    end
    return n
end
_release_host_tensor_pages!(x, ::Symbol = :off)::Int = 0

# LRU tracker for disk-backed `HostEnvStorage` slots (`MPSKIT_HOST_ENV_DROP_PAGES=auto`)
# --------------------------------------------------------------------------------------
# Tracks resident slots keyed by `(objectid(container), canonical_slot_idx)`. Holds only a
# `WeakRef` to the backing host tensor/ranges metadata so it never prevents GC / munmap of
# retired mappings or cleared environments.
mutable struct _HostEnvLRUEntry
    const key::Tuple{UInt, Int}
    const owner_ref::WeakRef
    tensor_ref::WeakRef
    bytes::Int64
    last_touch::UInt64
    dirty::Bool
    pageout_done::Bool
    dir::String
    # Snapshot of mmap `(ptr, len)` ranges + WeakRefs to data arrays so eviction can release
    # pages even without holding strong refs to the host tensor.
    ranges::Vector{Tuple{UInt, Int}}
    data_refs::Vector{WeakRef}
end

mutable struct _HostEnvPageLRU
    const lock::ReentrantLock
    entries::Dict{Tuple{UInt, Int}, _HostEnvLRUEntry}
    tick::UInt64
    @atomic resident_bytes::Int64
    # Cumulative counters (reported in MEMLOG / verbosity >= 2)
    evictions::Int64
    pageouts::Int64
    msyncs::Int64
    evicted_bytes::Int64
    released_bytes::Int64
    drop_time_ns::Int64
    # Phase-scoped delta counters (reset when MEMLOG queries/drains phase stats)
    phase_evictions::Int64
    phase_pageouts::Int64
    phase_msyncs::Int64
    phase_evicted_bytes::Int64
    phase_released_bytes::Int64
    phase_drop_time_ns::Int64
    logged_policy::Bool
end

const _HOST_ENV_LRU = _HostEnvPageLRU(
    ReentrantLock(), Dict{Tuple{UInt, Int}, _HostEnvLRUEntry}(),
    UInt64(0), Int64(0),
    Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
    Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
    false,
)

# Optional hook registered by `MPSKitCUDAExt` or tests to report active slot keys that MUST NOT
# be evicted (currently cached GPU slots + prefetch target).
const _HOST_ENV_ACTIVE_KEYS_HOOK = Ref{Any}(nothing)
const _HOST_ENV_PINNED_BYTES_HOOK = Ref{Any}(nothing)

# Task-local solve-scope protection (E16): records every slot touched during the active
# `compute_leftenvs!`/`compute_rightenvs!`/`left_cyclethrough!`/`right_cyclethrough!`/GMRES
# solve so they are never evicted mid-solve as long as the budget allows (cold slots from other
# containers are evicted first; solve-touched slots are only evicted if the solve's own working
# set exceeds the budget or cgroup is near its hard limit).
const _HOST_ENV_SOLVE_SCOPE_KEY = :mpskit_host_env_solve_touched

function _with_host_env_solve_scope(f::F) where {F}
    tls = current_task().storage
    if tls !== nothing && haskey(tls, _HOST_ENV_SOLVE_SCOPE_KEY)
        return f()
    end
    return task_local_storage(f, _HOST_ENV_SOLVE_SCOPE_KEY, Set{Tuple{UInt, Int}}())
end
@inline _with_host_env_solve_scope(f::F, ::EnvironmentStorage) where {F} = f()
function _with_host_env_solve_scope(f::F, ::HostEnvStorage) where {F}
    return _with_host_env_solve_scope(f)
end

@inline function _host_env_solve_scope_set()::Union{Nothing, Set{Tuple{UInt, Int}}}
    tls = current_task().storage
    tls === nothing && return nothing
    s = get(tls, _HOST_ENV_SOLVE_SCOPE_KEY, nothing)
    return s isa Set{Tuple{UInt, Int}} ? s : nothing
end

function _record_drop_timing!(dt_ns::Int64, released_bytes::Int64 = Int64(0))::Nothing
    @lock _HOST_ENV_LRU.lock begin
        _HOST_ENV_LRU.drop_time_ns += dt_ns
        _HOST_ENV_LRU.phase_drop_time_ns += dt_ns
        if released_bytes > 0
            _HOST_ENV_LRU.released_bytes += released_bytes
            _HOST_ENV_LRU.phase_released_bytes += released_bytes
        end
    end
    return nothing
end

function _host_env_lru_reset!()::Nothing
    @lock _HOST_ENV_LRU.lock begin
        empty!(_HOST_ENV_LRU.entries)
        _HOST_ENV_LRU.tick = UInt64(0)
        @atomic _HOST_ENV_LRU.resident_bytes = Int64(0)
        _HOST_ENV_LRU.evictions = Int64(0)
        _HOST_ENV_LRU.pageouts = Int64(0)
        _HOST_ENV_LRU.msyncs = Int64(0)
        _HOST_ENV_LRU.evicted_bytes = Int64(0)
        _HOST_ENV_LRU.released_bytes = Int64(0)
        _HOST_ENV_LRU.drop_time_ns = Int64(0)
        _HOST_ENV_LRU.phase_evictions = Int64(0)
        _HOST_ENV_LRU.phase_pageouts = Int64(0)
        _HOST_ENV_LRU.phase_msyncs = Int64(0)
        _HOST_ENV_LRU.phase_evicted_bytes = Int64(0)
        _HOST_ENV_LRU.phase_released_bytes = Int64(0)
        _HOST_ENV_LRU.phase_drop_time_ns = Int64(0)
        _HOST_ENV_LRU.logged_policy = false
    end
    return nothing
end

function _host_env_lru_stats(; reset_phase::Bool = false)
    return @lock _HOST_ENV_LRU.lock begin
        st = (;
            mode = _host_env_drop_pages_mode(),
            resident_bytes = @atomic(_HOST_ENV_LRU.resident_bytes),
            resident_slots = length(_HOST_ENV_LRU.entries),
            evictions = _HOST_ENV_LRU.evictions,
            pageouts = _HOST_ENV_LRU.pageouts,
            msyncs = _HOST_ENV_LRU.msyncs,
            evicted_bytes = _HOST_ENV_LRU.evicted_bytes,
            released_bytes = _HOST_ENV_LRU.released_bytes,
            drop_time_ns = _HOST_ENV_LRU.drop_time_ns,
            phase_evictions = _HOST_ENV_LRU.phase_evictions,
            phase_pageouts = _HOST_ENV_LRU.phase_pageouts,
            phase_msyncs = _HOST_ENV_LRU.phase_msyncs,
            phase_evicted_bytes = _HOST_ENV_LRU.phase_evicted_bytes,
            phase_released_bytes = _HOST_ENV_LRU.phase_released_bytes,
            phase_drop_time_ns = _HOST_ENV_LRU.phase_drop_time_ns,
        )
        if reset_phase
            _HOST_ENV_LRU.phase_evictions = Int64(0)
            _HOST_ENV_LRU.phase_pageouts = Int64(0)
            _HOST_ENV_LRU.phase_msyncs = Int64(0)
            _HOST_ENV_LRU.phase_evicted_bytes = Int64(0)
            _HOST_ENV_LRU.phase_released_bytes = Int64(0)
            _HOST_ENV_LRU.phase_drop_time_ns = Int64(0)
        end
        st
    end
end

function _host_env_pinned_total_bytes()::Int64
    hook = _HOST_ENV_PINNED_BYTES_HOOK[]
    hook === nothing && return Int64(0)
    return try
        Int64(hook())
    catch
        Int64(0)
    end
end

function _collect_protected_keys!(protected::Set{Tuple{UInt, Int}}, extra_keys)
    hook = _HOST_ENV_ACTIVE_KEYS_HOOK[]
    if hook !== nothing
        try
            hook(protected)
        catch
        end
    end
    if extra_keys !== nothing
        for k in extra_keys
            push!(protected, k)
        end
    end
    return protected
end

# Remove entries whose owner container or tensor WeakRef has been collected.
# Caller must hold `_HOST_ENV_LRU.lock`.
function _lru_prune_dead_locked!(lru::_HostEnvPageLRU)
    dead = nothing
    for (k, e) in lru.entries
        if e.owner_ref.value === nothing || e.tensor_ref.value === nothing
            dead === nothing && (dead = Tuple{UInt, Int}[])
            push!(dead, k)
        end
    end
    if dead !== nothing
        for k in dead
            e = pop!(lru.entries, k, nothing)
            e !== nothing && (@atomic lru.resident_bytes = max(Int64(0), @atomic(lru.resident_bytes) - e.bytes))
        end
    end
    return nothing
end

# Apply `mode` (`:dontneed`, `:pageout`, or `:sync_pageout`) to the still-live mmap ranges of `e`.
# Verifies every array WeakRef is alive (and `GC.@preserve`s it across `madvise`/`msync`) AND
# checks `_is_registered_mmap_range` so stale addresses can never be touched after GC/munmap.
function _apply_lru_entry_advise!(
        e::_HostEnvLRUEntry, mode::Symbol; record_bytes::Bool = true
    )::Int64
    @static if Sys.islinux()
        live_objs = Any[]
        sizehint!(live_objs, length(e.data_refs))
        live_ranges = Tuple{UInt, Int}[]
        sizehint!(live_ranges, length(e.ranges))
        for i in eachindex(e.ranges, e.data_refs)
            arr = e.data_refs[i].value
            arr === nothing && continue
            push!(live_objs, arr)
            push!(live_ranges, e.ranges[i])
        end
        isempty(live_ranges) && return Int64(0)
        released = Int64(0)
        GC.@preserve live_objs begin
            for (p, nb) in live_ranges
                if _release_mmap_range!(p, nb, mode; record_bytes)
                    released += Int64(nb)
                end
            end
        end
        return released
    else
        return Int64(0)
    end
end

"""
    _host_env_touch_slot!(owner, slot_idx::Int, t; dirty::Bool = false, mode::Symbol = _host_env_drop_pages_mode()) -> Int64

Record a read or write access to disk-backed host slot `(owner, slot_idx)` holding tensor `t`.
- In `:auto` mode: updates the LRU timestamp and resident byte count without dropping `t`.
- In `:sync` / `:async` / `:off`: does not insert into the LRU (callers keep legacy behavior).
Returns the tracked byte size of `t` in live `MmapStorage` mappings (or `0` if heap-backed).
"""
@inline function _lru_entry_matches_tensor(e::_HostEnvLRUEntry, t::TensorMap)::Bool
    e.tensor_ref.value === t || return false
    length(e.data_refs) == 1 || return false
    return (@inbounds e.data_refs[1].value) === t.data
end
@inline function _lru_entry_matches_tensor(e::_HostEnvLRUEntry, t::BlockTensorMap)::Bool
    e.tensor_ref.value === t || return false
    i = 0
    for b in parent(t)
        d = b.data
        d isa DenseArray || continue
        nb = sizeof(d)
        nb > 0 || continue
        i += 1
        i <= length(e.data_refs) || return false
        (@inbounds e.data_refs[i].value) === d || return false
    end
    return i == length(e.data_refs)
end
@inline function _lru_entry_matches_tensor(e::_HostEnvLRUEntry, t::SparseBlockTensorMap)::Bool
    e.tensor_ref.value === t || return false
    i = 0
    for b in nonzero_values(t)
        d = b.data
        d isa DenseArray || continue
        nb = sizeof(d)
        nb > 0 || continue
        i += 1
        i <= length(e.data_refs) || return false
        (@inbounds e.data_refs[i].value) === d || return false
    end
    return i == length(e.data_refs)
end
@inline _lru_entry_matches_tensor(e::_HostEnvLRUEntry, t)::Bool = false

function _host_env_touch_slot!(
        owner, slot_idx::Int, t;
        dirty::Bool = false, mode::Symbol = _host_env_drop_pages_mode()
    )::Int64
    mode === :auto || return Int64(0)
    _MMAP_REGISTRY_COUNT[] > 0 || return Int64(0)
    key = (objectid(owner), slot_idx)
    scope = _host_env_solve_scope_set()
    # Zero-allocation fast path when `(owner, slot_idx)` is already resident with the exact same
    # tensor and backing buffers.
    hit_bytes = @lock _HOST_ENV_LRU.lock begin
        prev = get(_HOST_ENV_LRU.entries, key, nothing)
        if prev !== nothing && _lru_entry_matches_tensor(prev, t)
            _HOST_ENV_LRU.tick += UInt64(1)
            prev.last_touch = _HOST_ENV_LRU.tick
            dirty && (prev.dirty = true)
            prev.pageout_done = false
            prev.bytes
        else
            Int64(-1)
        end
    end
    if hit_bytes >= 0
        scope !== nothing && push!(scope, key)
        return hit_bytes
    end
    # Miss path: check single `TensorMap` before allocating `ranges`/`refs`/`data_refs` so
    # heap-backed tensors remain zero-allocation.
    if t isa TensorMap
        d = t.data
        d isa DenseArray || return Int64(0)
        nb_i = sizeof(d)
        nb_i > 0 || return Int64(0)
        p = GC.@preserve d UInt(pointer(d))
        dir = _registered_mmap_dir(p, nb_i)
        dir === nothing && return Int64(0)
        nb = Int64(nb_i)
        ranges = Tuple{UInt, Int}[(p, nb_i)]
        data_refs = WeakRef[WeakRef(d)]
    else
        ranges = Tuple{UInt, Int}[]
        refs = Any[]
        nb = Int64(_collect_mmap_ranges!(ranges, refs, t))
        nb <= 0 && return Int64(0)
        dir = isempty(ranges) ? "" : something(_registered_mmap_dir(ranges[1][1], ranges[1][2]), "")
        data_refs = WeakRef[WeakRef(r) for r in refs]
    end
    scope !== nothing && push!(scope, key)
    @lock _HOST_ENV_LRU.lock begin
        # ... keep track of resident bytes accurately (even for small updates)
        if !_HOST_ENV_LRU.logged_policy && Defaults._memory_log_verbosity() >= 2
            _HOST_ENV_LRU.logged_policy = true
            budget = _host_env_resident_budget_bytes(_host_env_pinned_total_bytes())
            @info "HostEnvStorage page-cache LRU active (mode=auto, budget=$(Base.format_bytes(budget)), fraction=$(_host_env_resident_fraction()))"
        end
        _HOST_ENV_LRU.tick += UInt64(1)
        tick = _HOST_ENV_LRU.tick
        prev = get(_HOST_ENV_LRU.entries, key, nothing)
        if prev === nothing
            _HOST_ENV_LRU.entries[key] = _HostEnvLRUEntry(
                key, WeakRef(owner), WeakRef(t), nb, tick, dirty, false, dir, ranges, data_refs
            )
            @atomic _HOST_ENV_LRU.resident_bytes = @atomic(_HOST_ENV_LRU.resident_bytes) + nb
        else
            @atomic _HOST_ENV_LRU.resident_bytes = @atomic(_HOST_ENV_LRU.resident_bytes) + (nb - prev.bytes)
            prev.tensor_ref = WeakRef(t)
            prev.bytes = nb
            prev.last_touch = tick
            prev.dirty = prev.dirty || dirty
            prev.pageout_done = false
            prev.dir = dir
            prev.ranges = ranges
            prev.data_refs = data_refs
        end
    end
    return nb
end

# Evict LRU entries outside `protected` until resident_bytes <= budget AND host usage <= budget
# (or no evictable entries remain). In `:auto`:
#   - On `:network`/FUSE filesystems, never evicts (`MADV_DONTNEED` causes FUSE stalls) unless
#     cgroup memory usage exceeds 95% of its hard limit (with a one-time warning).
#   - Protects both hard-active slots (GPU cache + prefetch + just-accessed slot) and, as long as
#     the budget allows, all slots touched in the current solve scope (`cold_other` evicted before
#     `cold_solve`).
#   - Pass 1: `MADV_DONTNEED` on cold slots (no sync I/O; removes RSS, keeps clean/dirty page cache).
#   - Pass 2: if still over budget (or cgroup near hard limit), `MADV_PAGEOUT` on evicted candidates
#             (plus `msync(MS_SYNC)` when cgroup usage > 90% of `memory.max`).
function _host_env_evict_if_needed!(;
        active_keys = nothing,
        extra_key::Union{Nothing, Tuple{UInt, Int}} = nothing,
        pinned_bytes::Integer = _host_env_pinned_total_bytes(),
        force::Bool = false,
        mode::Symbol = _host_env_drop_pages_mode(),
    )::NamedTuple
    mode === :auto || return (; evicted = 0, pageouts = 0, msyncs = 0, bytes = Int64(0))
    res_bytes = @atomic _HOST_ENV_LRU.resident_bytes
    budget = _host_env_resident_budget_bytes(pinned_bytes)
    usage = _host_env_memory_usage_bytes()
    limit = _host_env_memory_limit_bytes()
    near_cg = _host_env_cgroup_near_limit()
    crit_cg = _host_env_cgroup_critical()
    # Threshold to trigger eviction: tracked resident disk bytes > budget, OR total memory use >
    # budget (when we have tracked disk slots to evict).
    over_budget = force || (res_bytes > budget) ||
        (usage > budget && res_bytes > 0) || near_cg
    over_budget || return (; evicted = 0, pageouts = 0, msyncs = 0, bytes = Int64(0))

    protected = _collect_protected_keys!(Set{Tuple{UInt, Int}}(), active_keys)
    extra_key !== nothing && push!(protected, extra_key)
    solve_scope = _host_env_solve_scope_set()

    cold_other, cold_solve = @lock _HOST_ENV_LRU.lock begin
        _lru_prune_dead_locked!(_HOST_ENV_LRU)
        if !force && @atomic(_HOST_ENV_LRU.resident_bytes) <= budget &&
                usage <= budget && !near_cg
            (_HostEnvLRUEntry[], _HostEnvLRUEntry[])
        else
            other = _HostEnvLRUEntry[]
            in_solve = _HostEnvLRUEntry[]
            for (k, e) in _HOST_ENV_LRU.entries
                (k in protected) && continue
                if solve_scope !== nothing && (k in solve_scope)
                    push!(in_solve, e)
                else
                    push!(other, e)
                end
            end
            sort!(other; by = e -> e.last_touch)
            sort!(in_solve; by = e -> e.last_touch)
            (other, in_solve)
        end
    end
    (isempty(cold_other) && isempty(cold_solve)) &&
        return (; evicted = 0, pageouts = 0, msyncs = 0, bytes = Int64(0))

    evicted_count = 0
    pageout_count = 0
    msync_count = 0
    freed_bytes = Int64(0)
    evicted_entries = _HostEnvLRUEntry[]

    # Determine the bytes we want to shed.
    excess_res = max(Int64(0), @atomic(_HOST_ENV_LRU.resident_bytes) - budget)
    excess_use = max(Int64(0), usage - budget)
    target_drop = force ? typemax(Int64) : max(excess_res, excess_use)
    if near_cg && !force
        # Under >90% cgroup pressure, target dropping down below 75% of the limit (at least budget excess).
        cg_p = _host_env_cgroup_pressure()
        if cg_p !== nothing
            cg_use, cg_lim = cg_p
            target_drop = max(target_drop, cg_use - floor(Int64, 0.75 * Float64(cg_lim)))
        end
    end
    target_drop <= 0 && !near_cg && return (; evicted = 0, pageouts = 0, msyncs = 0, bytes = Int64(0))

    # Evict `cold_other` first; only fall back to `cold_solve` if still above budget after
    # exhausting all non-solve entries (so solve-touched slots stay warm whenever budget allows).
    pass1_mode = near_cg ? :sync_pageout : :dontneed
    for tier in (cold_other, cold_solve)
        for e in tier
            (freed_bytes >= target_drop && !force) && break
            # On :network/FUSE filesystems, never MADV_DONTNEED in :auto unless cgroup > 95%.
            is_net = !isempty(e.dir) && Defaults.envdir_fstype(e.dir) === :network
            if is_net
                crit_cg || continue
                _warn_network_drop_once(e.dir)
            end
            # Remove from LRU first so concurrent touches re-insert cleanly.
            removed = @lock _HOST_ENV_LRU.lock begin
                cur = get(_HOST_ENV_LRU.entries, e.key, nothing)
                if cur === e && cur.last_touch == e.last_touch
                    delete!(_HOST_ENV_LRU.entries, e.key)
                    @atomic _HOST_ENV_LRU.resident_bytes = max(Int64(0), @atomic(_HOST_ENV_LRU.resident_bytes) - e.bytes)
                    true
                else
                    false
                end
            end
            removed || continue
            nb = _apply_lru_entry_advise!(e, pass1_mode; record_bytes = true)
            if nb > 0
                evicted_count += 1
                freed_bytes += nb
                push!(evicted_entries, e)
                if pass1_mode === :sync_pageout
                    msync_count += 1
                    pageout_count += 1
                end
            end
        end
        (freed_bytes >= target_drop && !force) && break
    end

    # Pass 2: if total host/cgroup usage is still above budget (e.g. reclaimed PTEs alone did not
    # drop cgroup file cache), escalate the evicted slots to MADV_PAGEOUT (and msync if near limit).
    if !isempty(evicted_entries) && pass1_mode === :dontneed
        usage_after = _host_env_memory_usage_bytes()
        near_cg_after = _host_env_cgroup_near_limit()
        if usage_after > budget || near_cg_after
            esc_mode = near_cg_after ? :sync_pageout : :pageout
            for e in evicted_entries
                nb = _apply_lru_entry_advise!(e, esc_mode; record_bytes = false)
                if nb > 0
                    pageout_count += 1
                    esc_mode === :sync_pageout && (msync_count += 1)
                end
            end
        end
    end

    if evicted_count > 0 || pageout_count > 0 || msync_count > 0
        @lock _HOST_ENV_LRU.lock begin
            _HOST_ENV_LRU.evictions += Int64(evicted_count)
            _HOST_ENV_LRU.pageouts += Int64(pageout_count)
            _HOST_ENV_LRU.msyncs += Int64(msync_count)
            _HOST_ENV_LRU.evicted_bytes += freed_bytes
            _HOST_ENV_LRU.phase_evictions += Int64(evicted_count)
            _HOST_ENV_LRU.phase_pageouts += Int64(pageout_count)
            _HOST_ENV_LRU.phase_msyncs += Int64(msync_count)
            _HOST_ENV_LRU.phase_evicted_bytes += freed_bytes
        end
        if Defaults._memory_log_verbosity() >= 2
            @info "HostEnvStorage LRU eviction" mode = mode evicted = evicted_count pageouts = pageout_count msyncs = msync_count freed = Base.format_bytes(freed_bytes) resident = Base.format_bytes(@atomic(_HOST_ENV_LRU.resident_bytes)) budget = Base.format_bytes(budget) usage = Base.format_bytes(usage) limit = Base.format_bytes(limit) near_cg = near_cg
        end
    end
    return (; evicted = evicted_count, pageouts = pageout_count, msyncs = msync_count, bytes = freed_bytes)
end

# Remove all LRU entries belonging to a cleared/reset container.
function _host_env_lru_drop_owner!(owner)::Nothing
    oid = objectid(owner)
    scope = _host_env_solve_scope_set()
    if scope !== nothing
        filter!(k -> k[1] != oid, scope)
    end
    @lock _HOST_ENV_LRU.lock begin
        to_del = nothing
        for (k, _) in _HOST_ENV_LRU.entries
            if k[1] == oid
                to_del === nothing && (to_del = Tuple{UInt, Int}[])
                push!(to_del, k)
            end
        end
        if to_del !== nothing
            for k in to_del
                e = pop!(_HOST_ENV_LRU.entries, k, nothing)
                e !== nothing && (
                    @atomic _HOST_ENV_LRU.resident_bytes = max(Int64(0), @atomic(_HOST_ENV_LRU.resident_bytes) - e.bytes)
                )
            end
        end
    end
    return nothing
end

# Legacy-compatible wrapper: on writes in `:auto`, touch + evict only if over budget;
# in `:sync` / `:async`, release immediately; in `:off`, no-op.
function _host_env_after_write!(owner, slot_idx::Int, t; active_keys = nothing)::Int64
    mode = _host_env_drop_pages_mode()
    mode === :off && return Int64(0)
    if mode === :auto
        nb = _host_env_touch_slot!(owner, slot_idx, t; dirty = true, mode = :auto)
        _host_env_evict_if_needed!(; active_keys, extra_key = (objectid(owner), slot_idx), mode = :auto)
        return nb
    end
    return Int64(_release_host_tensor_pages!(t, mode))
end

# Reads in `:auto` NEVER drop hot slots — only touch LRU and evict cold non-active slots if over budget.
# In `:sync` / `:async`, keep legacy per-access release; in `:off`, no-op.
function _host_env_after_read!(owner, slot_idx::Int, t; active_keys = nothing)::Int64
    mode = _host_env_drop_pages_mode()
    mode === :off && return Int64(0)
    if mode === :auto
        nb = _host_env_touch_slot!(owner, slot_idx, t; dirty = false, mode = :auto)
        _host_env_evict_if_needed!(; active_keys, extra_key = (objectid(owner), slot_idx), mode = :auto)
        return nb
    end
    return Int64(_release_host_tensor_pages!(t, mode))
end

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
data_bytes(t::TensorMap) = sizeof(t.data)
data_bytes(t::AbstractBlockTensorMap) = sum(data_bytes, _stored_blocks(t); init = 0)
data_bytes(t) = 0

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

# Default storage
# ---------------
# Whether the tensors of `x` (a state or an operator) can be held by a `DiskStorage`
supports_diskstorage(::Nothing) = true
supports_diskstorage(::AbstractVector{Nothing}) = true
supports_diskstorage(x::ProjectionOperator) = supports_diskstorage(x.ket)
supports_diskstorage(x::LazySum) = all(supports_diskstorage, x.ops)
supports_diskstorage(x::LinearCombination) = all(supports_diskstorage, x.opps)
supports_diskstorage(x::MultipliedOperator) = supports_diskstorage(x.op)
function supports_diskstorage(x)
    try
        A = TensorKit.storagetype(x)
        return A <: Vector && isbitstype(scalartype(x))
    catch
        return false
    end
end

# The storage that `environments` of `args...` use unless told otherwise: `Defaults.environment_storage()`,
# which is a new object on every call, unless any operand's tensors cannot be held in a `DiskStorage`.
default_storage(args...) =
    all(supports_diskstorage, args) ? Defaults.environment_storage() : MemoryStorage()

# The default environments of an algorithm. Those that use the environments of all sites at once
# on an infinite state would have to pay for the scratch file without benefit, so they are held in memory.
algorithm_environments(ψ, args...; kwargs...) =
    environments(ψ, args...; storage = algorithm_storage(ψ, args...), kwargs...)
algorithm_storage(ψ::AbstractFiniteMPS, args...) = default_storage(ψ, args...)
algorithm_storage(ψ, args...) = MemoryStorage()

# `GradientGrassmann` uses all sites at once on infinite states with a concurrent scheduler
grassmann_storage(ψ, args...) =
    ψ isa AbstractFiniteMPS || Defaults.scheduler[] isa SerialScheduler ?
    default_storage(ψ, args...) : MemoryStorage()

# Use in environments
# -------------------
# `MemoryStorage` keeps the plain behaviour of rebinding the entries of the environments, while
# `DiskStorage` has to write into existing tensors, such that they stay within its buffer.

# Per-environment storage diagnostic logging (E15): emits once per environment construction
# when `MPSKIT_MEMLOG` is enabled, `MPSKIT_VERBOSITY >= 2`, or the enclosing algorithm's
# verbosity hint is `>= 2`. Zero-overhead fast path otherwise.
@inline function _env_storage_log_enabled()::Bool
    Defaults.memlog_enabled() && return true
    Defaults._memory_log_verbosity() >= 2 && return true
    tls = current_task().storage
    if tls !== nothing && haskey(tls, :mpskit_verbosity)
        return (tls[:mpskit_verbosity]::Int) >= 2
    end
    return false
end

@noinline function _emit_env_storage_log(env_kind::Symbol, storage::EnvironmentStorage)::Nothing
    memlog_on = Defaults.memlog_enabled()
    grp = memlog_on ? :mpskit_memlog : :mpskit_tier
    is_host = storage isa HostEnvStorage
    backing = is_host ? storage.backing : storage
    is_disk = backing isa DiskStorage
    kind = is_host ? (is_disk ? :host_disk : :host_memory) : (is_disk ? :disk : :memory)
    dir = is_disk ? backing.dir : nothing
    fstype = is_disk ? Defaults.envdir_fstype(backing.dir) : :memory
    fs_subtype = is_disk ? Defaults.envdir_fs_subtype(backing.dir) : ""
    drop_mode = (is_host && is_disk) ? _host_env_drop_pages_mode() : :none
    fields = (;
        env_kind,
        storage = kind,
        storage_type = string(typeof(storage)),
        disk = is_disk,
        dir,
        fstype,
        fs_subtype,
        drop_mode,
        env_storage_setting = Defaults.environment_storage_kind(),
    )
    logger = Base.CoreLogging.current_logger()
    log_id = (:mpskit_env_storage, env_kind, kind)
    if Base.CoreLogging.min_enabled_level(logger) <= Base.CoreLogging.Info &&
            Base.CoreLogging.shouldlog(logger, Base.CoreLogging.Info, @__MODULE__, grp, log_id)
        Base.CoreLogging.handle_message(
            logger, Base.CoreLogging.Info, "Environment storage", @__MODULE__, grp,
            log_id, @__FILE__, @__LINE__;
            fields...,
        )
    end
    if memlog_on
        path = Defaults.memlog_path()
        if path !== nothing
            pairs = Any[:timestamp => Base.time(), :event => :env_storage]
            for (k, v) in Base.pairs(fields)
                push!(pairs, k => v)
            end
            _append_memlog_json(path, pairs)
        end
    end
    return nothing
end

@inline function _log_env_storage(env_kind::Symbol, storage::EnvironmentStorage)::Nothing
    _env_storage_log_enabled() || return nothing
    return _emit_env_storage_log(env_kind, storage)
end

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

const _ENV_EAGER_FREE_PREFERENCE = Ref{Union{Nothing, Bool}}(nothing)

"""
    _env_eager_free() -> Bool

Whether device-backed [`MemoryStorage`](@ref) eagerly frees (or overwrites in place) replaced
environment slot tensors in `setslot!`/`update_slot!`. Defaults to `true` on device storage
(irrelevant on CPU, which never frees). Controlled by the `MPSKIT_ENV_EAGER_FREE` environment
variable (takes precedence) or the `"env_eager_free"` preference.
"""
const _CACHE_ENV_EAGER_FREE = Defaults._CachedConfig{Int8}(Int8(-1))

@inline function _env_eager_free()::Bool
    env = Defaults._get_cached_config(_CACHE_ENV_EAGER_FREE) do
        raw = get(ENV, "MPSKIT_ENV_EAGER_FREE", "")
        isempty(raw) && return Int8(-1)
        return Defaults._parse_bool_setting(raw, "`MPSKIT_ENV_EAGER_FREE`") ? Int8(1) : Int8(0)
    end
    env >= Int8(0) && return env != Int8(0)
    return Defaults.cached_preference(_ENV_EAGER_FREE_PREFERENCE, "env_eager_free", true)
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

# Scratch allocators that an environments object keeps between its recalculations, one for each
# of the two halves. They are created on first use, from the state they will serve.
mutable struct EnvironmentScratch
    halves::Any
end
EnvironmentScratch() = EnvironmentScratch(nothing)
Base.deepcopy_internal(s::EnvironmentScratch, dict::IdDict) =
    get!(() -> EnvironmentScratch(), dict, s)::EnvironmentScratch
# scratch space is not part of the data: it is not serialized, and recreated on first use
Serialization.serialize(s::AbstractSerializer, ::EnvironmentScratch) =
    Serialization.serialize_type(s, EnvironmentScratch)
Serialization.deserialize(::AbstractSerializer, ::Type{EnvironmentScratch}) = EnvironmentScratch()

function half_allocators!(s::EnvironmentScratch, state)
    if isnothing(s.halves)
        s.halves = (
            default_allocator(state, SerialScheduler()), default_allocator(state, SerialScheduler()),
        )
    end
    return s.halves
end
