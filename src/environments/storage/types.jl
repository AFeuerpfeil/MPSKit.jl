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
    if !REFCOUNTED_MMAP
        err = ArgumentError("memory-mapped storage requires Julia 1.11 or later on a Unix system")
        fallback || throw(err)
        warn_scratch_failure(dir, err)
        return DiskStorage(
            BufferAllocator{MmapStorage}(), String(dir), nothing, 0,
            BufferAllocator{MmapStorage}[], ReentrantLock(), threshold, fallback, true
        )
    end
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
function half_allocators!(s::EnvironmentScratch, state, storage::EnvironmentStorage)
    if isnothing(s.halves)
        a1 = default_allocator(state, SerialScheduler())
        a2 = default_allocator(state, SerialScheduler())
        if !_allows_scratch_retention(storage)
            _mark_allocator_no_retain!(a1)
            _mark_allocator_no_retain!(a2)
        end
        s.halves = (a1, a2)
    end
    return s.halves
end
