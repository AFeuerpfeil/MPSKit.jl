# Storage-driven Krylov bases (MmapBasisSpec / MmapBasis, HostStagedBasisSpec)
# ----------------------------------------------------------------------------
# Provides `KrylovKit.AbstractBasisSpec` implementations that place Krylov basis vectors into
# memory-mapped scratch files (`MmapBasisSpec`) or pinned host memory (`HostStagedBasisSpec`,
# whose GPU execution lives in `ext/MPSKitCUDAExt.jl`), matching MPSKit's `EnvironmentStorage`
# hierarchy (`MemoryStorage`, `DiskStorage`, `HostEnvStorage`).

"""
    MmapBasisSpec(; dir = Defaults.envdir(), threshold = Defaults.environment_threshold, fallback = true)
        <: KrylovKit.AbstractBasisSpec

Krylov basis specification that allocates a preallocated, memory-mapped `(n, maxdim)` column
matrix in `dir` backed by [`MmapStorage`](@ref) with `preallocate = true` (eager disk block
reservation via `posix_fallocate` / space check so out-of-space raises a catchable error rather
than `SIGBUS`).

If `KrylovKit.flatstorage(v) === nothing`, `v` is not host-backed (`!(fv isa DenseVector)` or
not a bits scalar type), `REFCOUNTED_MMAP` is unavailable, or `sizeof(eltype(fv)) * length(fv) *
maxdim < threshold`, `KrylovKit.allocate_basis` falls back to `OrthonormalBasisSpec()`.

When `fallback = true` (the default), `SystemError` / `Base.IOError` during scratch file
creation or preallocation logs a warning (at most once per directory) and falls back to
`OrthonormalBasisSpec()`. When `fallback = false`, those errors are rethrown.

!!! warning
    `dir` should reside on a real, preferably node-local disk. A `tmpfs` filesystem (such as
    `/tmp` on many Linux systems) is backed by RAM and provides no memory relief; a one-time
    warning is logged when `dir` is detected to be on `tmpfs`.

!!! warning
    Memory-mapped Krylov bases are **not fork-safe**: do not `fork()` while an `MmapBasis` is
    live.
"""
struct MmapBasisSpec <: KrylovKit.AbstractBasisSpec
    dir::String
    threshold::Int
    fallback::Bool
end
function MmapBasisSpec(;
        dir::AbstractString = Defaults.envdir(),
        threshold::Integer = Defaults.environment_threshold,
        fallback::Bool = true,
    )
    threshold >= 0 || throw(ArgumentError("threshold must be non-negative, got $threshold"))
    return MmapBasisSpec(String(dir), Int(threshold), fallback)
end

"""
    HostStagedBasisSpec(; threshold = Defaults.environment_threshold, pool_slots = 8, fallback = true)
        <: KrylovKit.AbstractBasisSpec

Krylov basis specification that stores GPU Krylov basis vectors (`TensorMap{<:CuVector}` or
`GPUKrylovVec`) in pinned host memory (`HostMemory`) while operator applications run on the GPU.

On CPU vectors (or when `MPSKitCUDAExt` is not loaded), `KrylovKit.allocate_basis` falls back to
`OrthonormalBasisSpec()`. In `MPSKitCUDAExt`, `allocate_basis(::HostStagedBasisSpec, v, maxdim)`
returns a `HostStagedBasis <: KrylovKit.Basis{typeof(v)}` using pinned host storage, async
device↔host copies with `CuEvent` synchronization, a deterministic round-robin device staging ring
of `pool_slots` slots (default `8`; a vector returned by `getindex` remains valid until
`pool_slots - 1` subsequent `getindex` calls, and `push!(b, ::KrylovKit.Block)` automatically grows
the ring to `>= 2 * length(blk) + 2` slots for block solvers), and `Float64`-accumulated
reductions for `Float32`/`ComplexF32` vectors.
"""
struct HostStagedBasisSpec <: KrylovKit.AbstractBasisSpec
    threshold::Int
    pool_slots::Int
    fallback::Bool
end
function HostStagedBasisSpec(;
        threshold::Integer = Defaults.environment_threshold,
        pool_slots::Integer = 8,
        fallback::Bool = true,
    )
    threshold >= 0 || throw(ArgumentError("threshold must be non-negative, got $threshold"))
    pool_slots >= 2 || throw(ArgumentError("pool_slots must be at least 2, got $pool_slots"))
    return HostStagedBasisSpec(Int(threshold), Int(pool_slots), fallback)
end

# Default fallback when CUDA extension is not loaded or vector is on CPU.
function KrylovKit.allocate_basis(::HostStagedBasisSpec, v, maxdim::Int)
    return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
end

# ----------------------------------------------------------------------------
# tmpfs detection (Linux /proc/mounts; best-effort, never throws)
# ----------------------------------------------------------------------------

function _is_tmpfs_dir(dir::AbstractString)::Bool
    @static if Sys.islinux()
        try
            p = abspath(String(dir))
            while !ispath(p)
                parent = dirname(p)
                parent == p && break
                p = parent
            end
            p = realpath(p)
            best_len = 0
            best_fstype = ""
            for line in eachline("/proc/mounts")
                parts = split(line)
                length(parts) >= 3 || continue
                mnt = replace(parts[2], "\\040" => " ", "\\011" => "\t", "\\012" => "\n", "\\134" => "\\")
                fstype = parts[3]
                if p == mnt || (mnt == "/" ? startswith(p, "/") : startswith(p, mnt * "/"))
                    if ncodeunits(mnt) > best_len
                        best_len = ncodeunits(mnt)
                        best_fstype = fstype
                    end
                end
            end
            return best_fstype == "tmpfs" || best_fstype == "ramfs"
        catch
            return false
        end
    else
        return false
    end
end

function _warn_if_tmpfs(dir::AbstractString)
    if _is_tmpfs_dir(dir)
        @warn "MmapBasisSpec directory $(repr(dir)) appears to be on tmpfs/ramfs (RAM-backed); memory-mapped Krylov basis will not relieve RAM. Set `MPSKIT_ENV_DIR` to a local disk directory." _id = (:mpskit_mmap_basis_tmpfs, String(dir)) maxlog = 1
    end
    return nothing
end

function _warn_mmap_basis_failure(
        dir::AbstractString, err, target::AbstractString = "OrthonormalBasis"
    )
    @warn "could not allocate preallocated mmap Krylov basis in $(repr(dir)); falling back to $target" exception = err _id = (:mpskit_mmap_basis_failure, String(dir)) maxlog = 1
    return nothing
end

# ----------------------------------------------------------------------------
# Preallocated mmap matrix & refcounted column wrappers
# ----------------------------------------------------------------------------

function _alloc_preallocated_mmap_matrix(
        ::Type{S}, n::Int, maxdim::Int, dir::String
    ) where {S <: Number}
    REFCOUNTED_MMAP || throw(
        ArgumentError("MmapBasis requires Julia 1.11 or later on a Unix system")
    )
    isbitstype(S) || throw(ArgumentError("MmapBasis requires a bits scalar type, got $S"))
    nbytes = n * maxdim * sizeof(S)
    storage = MmapStorage(undef, nbytes; dir, preallocate = true)
    handle = storage.handle
    if iszero(nbytes) || handle === nothing
        return Matrix{S}(undef, n, maxdim), storage
    end
    # Wrap the entire (n, maxdim) matrix via refcounted `wrap_mapping` so its `Memory{S}` holds
    # its own reference to `handle`.
    mat = GC.@preserve storage begin
        ptr = Ptr{S}(pointer(storage))
        Base.wrap(Array, wrap_mapping(handle, ptr, n * maxdim), (n, maxdim))
    end
    return mat::Matrix{S}, storage
end

function _build_mmap_colvecs(
        data::Matrix{S}, handle::Union{Nothing, MmapHandle}, proto::P, maxdim::Int
    ) where {S <: Number, P}
    n = size(data, 1)
    T = typeof(proto)
    colvecs = Vector{T}(undef, maxdim)
    if handle === nothing || n == 0
        @inbounds for j in 1:maxdim
            colvecs[j] = KrylovKit.wrapflat(proto, Vector{S}(undef, n))
        end
        return colvecs
    end
    GC.@preserve data begin
        base_ptr = Ptr{S}(pointer(data))
        @inbounds for j in 1:maxdim
            col_ptr = base_ptr + (j - 1) * n * sizeof(S)
            # Refcounted zero-offset Vector{S} (`memoryrefoffset == 1`) keeping `handle` alive
            col_vec = Base.wrap(Array, wrap_mapping(handle, col_ptr, n), (n,))
            colvecs[j] = KrylovKit.wrapflat(proto, col_vec)
        end
    end
    return colvecs
end

# ----------------------------------------------------------------------------
# MmapBasis{T, SB} <: KrylovKit.Basis{T}
# ----------------------------------------------------------------------------
# Thin wrapper around `KrylovKit.StridedBasis` that:
#   1. Keeps pre-cached refcounted `colvecs` built via `wrap_mapping` (so column views hold
#      their own `MmapHandle` refs and have `memoryrefoffset == 1`).
#   2. Allocates the lazy `buf` for `basistransform!` via `_alloc_preallocated_mmap_matrix`
#      with `preallocate = true` ALWAYS (never `similar(MmapStorage)` which drops `preallocate`).
#   3. Copies out on `pop!` / `popfirst!` (delegated to `StridedBasis` `_copy_owned`) so no
#      returned vector pins the unlinked mmap file.
#   4. Implements `copy_basis` and `deepcopy_internal` with fresh preallocated mmap backing.

mutable struct MmapBasis{T, SB <: KrylovKit.StridedBasis{T}} <: KrylovKit.Basis{T}
    inner::SB
    const dir::String
    const fallback::Bool
    storage::Union{Nothing, MmapStorage} # `nothing` for heap-backed fallback copies
    buf_storage::Union{Nothing, MmapStorage}
end

function _construct_mmap_basis(
        spec::MmapBasisSpec, v::T, maxdim::Int
    ) where {T}
    fv = KrylovKit.flatstorage(v)
    S = eltype(fv)
    n = length(fv)
    _warn_if_tmpfs(spec.dir)
    data, storage = _alloc_preallocated_mmap_matrix(S, n, maxdim, spec.dir)
    w = KrylovKit.innerweights(v)
    if w !== nothing
        fill!(data, zero(S))
    end
    sb = KrylovKit.StridedBasis(data, 0, v, w)
    # Replace StridedBasis's un-refcounted `colvecs` with `wrap_mapping`-backed refcounted views.
    sb.colvecs = _build_mmap_colvecs(data, storage.handle, v, maxdim)
    return MmapBasis{eltype(sb.colvecs), typeof(sb)}(sb, spec.dir, spec.fallback, storage, nothing)
end

function KrylovKit.allocate_basis(spec::MmapBasisSpec, v, maxdim::Int)
    REFCOUNTED_MMAP || return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
    fv = KrylovKit.flatstorage(v)
    if fv === nothing || !(fv isa DenseVector) || _is_device_storage(typeof(fv))
        return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
    end
    S = eltype(fv)
    isbitstype(S) || return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
    nbytes = length(fv) * maxdim * sizeof(S)
    if nbytes < spec.threshold
        return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
    end
    return try
        _construct_mmap_basis(spec, v, maxdim)
    catch err
        if spec.fallback && err isa Union{SystemError, Base.IOError}
            _warn_mmap_basis_failure(spec.dir, err)
            return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
        end
        rethrow()
    end
end

# Lazy preallocated mmap buffer for `basistransform!` (NEVER `similar(MmapStorage)`).
function _ensure_mmap_buf!(b::MmapBasis)
    sb = b.inner
    if sb.buf === nothing
        S = eltype(sb.data)
        n, maxdim = size(sb.data)
        if b.storage === nothing
            return (sb.buf = Matrix{S}(undef, n, maxdim))
        end
        buf, buf_storage = try
            _alloc_preallocated_mmap_matrix(S, n, maxdim, b.dir)
        catch err
            if b.fallback && err isa Union{SystemError, Base.IOError}
                _warn_mmap_basis_failure(b.dir, err, "heap-backed transform buffer")
                return (sb.buf = Matrix{S}(undef, n, maxdim))
            end
            rethrow()
        end
        b.buf_storage = buf_storage
        sb.buf = buf
    end
    return sb.buf
end

# Traits & copying
KrylovKit.is_threadsafe_basis(b::MmapBasis) = KrylovKit.is_threadsafe_basis(b.inner)
KrylovKit.is_threadsafe_basis(::Type{<:MmapBasis{<:Any, SB}}) where {SB} =
    KrylovKit.is_threadsafe_basis(SB)

function _copy_heap_backed_mmap_basis(b::MmapBasis)
    sb = b.inner
    S = eltype(sb.data)
    n, maxdim = size(sb.data)
    memdata = Matrix{S}(undef, n, maxdim)
    if sb.weights !== nothing
        fill!(memdata, zero(S))
    end
    if sb.k > 0
        copyto!(view(memdata, :, 1:sb.k), view(sb.data, :, 1:sb.k))
    end
    newsb = KrylovKit.StridedBasis(memdata, sb.k, sb.proto, sb.weights)
    return MmapBasis{eltype(newsb.colvecs), typeof(newsb)}(
        newsb, b.dir, b.fallback, nothing, nothing
    )
end

function _copy_mmap_basis(b::MmapBasis)
    b.storage === nothing && return _copy_heap_backed_mmap_basis(b)
    sb = b.inner
    S = eltype(sb.data)
    n, maxdim = size(sb.data)
    newdata, newstorage = try
        _alloc_preallocated_mmap_matrix(S, n, maxdim, b.dir)
    catch err
        if b.fallback && err isa Union{SystemError, Base.IOError}
            _warn_mmap_basis_failure(b.dir, err, "heap-backed MmapBasis")
            return _copy_heap_backed_mmap_basis(b)
        end
        rethrow()
    end
    if sb.weights !== nothing
        fill!(newdata, zero(S))
    end
    if sb.k > 0
        copyto!(view(newdata, :, 1:sb.k), view(sb.data, :, 1:sb.k))
    end
    newsb = KrylovKit.StridedBasis(newdata, sb.k, sb.proto, sb.weights)
    newsb.colvecs = _build_mmap_colvecs(newdata, newstorage.handle, sb.proto, maxdim)
    return MmapBasis{eltype(newsb.colvecs), typeof(newsb)}(
        newsb, b.dir, b.fallback, newstorage, nothing
    )
end

KrylovKit.copy_basis(b::MmapBasis) = _copy_mmap_basis(b)
function Base.deepcopy_internal(b::MmapBasis, dict::IdDict)
    return get!(() -> _copy_mmap_basis(b), dict, b)::typeof(b)
end

# Required Basis{T} primitives (§4.1) & I/O-avoidance hooks (§4.4)
Base.length(b::MmapBasis) = length(b.inner)
Base.sizehint!(b::MmapBasis, n::Int) = (sizehint!(b.inner, n); return b)
@inline Base.getindex(b::MmapBasis, i::Integer) = getindex(b.inner, i)
Base.setindex!(b::MmapBasis{T}, v::T, i::Integer) where {T} = (setindex!(b.inner, v, i); return b)
Base.push!(b::MmapBasis{T}, v::T) where {T} = (push!(b.inner, v); return b)
Base.pop!(b::MmapBasis) = pop!(b.inner)
Base.popfirst!(b::MmapBasis) = popfirst!(b.inner)
KrylovKit._dropfirst!(b::MmapBasis) = (KrylovKit._dropfirst!(b.inner); return b)
Base.empty!(b::MmapBasis) = (empty!(b.inner); return b)
Base.resize!(b::MmapBasis, k::Int) = (resize!(b.inner, k); return b)

KrylovKit.truncate!(b::MmapBasis, k::Int) = (KrylovKit.truncate!(b.inner, k); return b)
KrylovKit.setscaled!(b::MmapBasis, i::Int, x, α::Number) =
    (KrylovKit.setscaled!(b.inner, i, x, α); return b)
KrylovKit.pushscaled!(b::MmapBasis, r, α::Number) =
    (KrylovKit.pushscaled!(b.inner, r, α); return b)
KrylovKit.pushscaled!!(b::MmapBasis, r, α::Number) =
    (KrylovKit.pushscaled!!(b.inner, r, α); return b)

# Kernels delegated to `b.inner` (`basistransform!` ensures preallocated mmap `buf` first)
function KrylovKit.project!!(
        y::AbstractVector, b::MmapBasis, x,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    )
    return KrylovKit.project!!(y, b.inner, x, α, β, r)
end
function KrylovKit.unproject!!(
        y, b::MmapBasis, x::AbstractVector,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    )
    return KrylovKit.unproject!!(y, b.inner, x, α, β, r)
end
function KrylovKit.rank1update!(
        b::MmapBasis, y, x::AbstractVector,
        α::Number = true, β::Number = true, r = Base.OneTo(length(b))
    )
    KrylovKit.rank1update!(b.inner, y, x, α, β, r)
    return b
end
function KrylovKit.basistransform!(b::MmapBasis, U::AbstractMatrix)
    _ensure_mmap_buf!(b)
    KrylovKit.basistransform!(b.inner, U)
    return b
end
LinearAlgebra.rmul!(b::MmapBasis, G::KrylovKit.Givens) = (LinearAlgebra.rmul!(b.inner, G); return b)
LinearAlgebra.rmul!(b::MmapBasis, H::KrylovKit.Householder) =
    (LinearAlgebra.rmul!(b.inner, H); return b)

KrylovKit.orthogonalize!!(v::T, b::MmapBasis{T}, alg::KrylovKit.Orthogonalizer) where {T} =
    KrylovKit.orthogonalize!!(v, b.inner, alg)
for Orth in (
        :(KrylovKit.ClassicalGramSchmidt),
        :(KrylovKit.ClassicalGramSchmidt2),
        :(KrylovKit.ClassicalGramSchmidtIR),
        :(KrylovKit.ModifiedGramSchmidt),
        :(KrylovKit.ModifiedGramSchmidt2),
        :(KrylovKit.ModifiedGramSchmidtIR),
    )
    @eval KrylovKit.orthogonalize!!(
        v::T, b::MmapBasis{T}, x::AbstractVector, alg::$Orth
    ) where {T} = KrylovKit.orthogonalize!!(v, b.inner, x, alg)
end
for Orth in (:(KrylovKit.ClassicalGramSchmidt), :(KrylovKit.ModifiedGramSchmidt))
    @eval KrylovKit.reorthogonalize!!(
        v::T, b::MmapBasis{T}, x::AbstractVector, alg::$Orth
    ) where {T} = KrylovKit.reorthogonalize!!(v, b.inner, x, alg)
end
KrylovKit.block_reorthogonalize!(R::KrylovKit.Block{T}, V::MmapBasis{T}) where {T} =
    KrylovKit.block_reorthogonalize!(R, V.inner)

# ----------------------------------------------------------------------------
# Storage → Krylov basis selection helper (opt-in via Defaults.krylov_basis_storage())
# ----------------------------------------------------------------------------

@inline _state_uses_device_storage(x) = try
    _is_device_storage(TensorKit.storagetype(x))
catch
    false
end

_storage_basis_spec(::MemoryStorage, below, operator, above) = KrylovKit.OrthonormalBasisSpec()
function _storage_basis_spec(storage::DiskStorage, below, operator, above)
    Defaults.krylov_basis_storage() || return KrylovKit.OrthonormalBasisSpec()
    storage.failed && return KrylovKit.OrthonormalBasisSpec()
    return MmapBasisSpec(; dir = storage.dir, threshold = storage.threshold, fallback = storage.fallback)
end
function _storage_basis_spec(storage::HostEnvStorage, below, operator, above)
    Defaults.krylov_basis_storage() || return KrylovKit.OrthonormalBasisSpec()
    if _state_uses_device_storage(below) || _state_uses_device_storage(above)
        backing = storage.backing
        threshold = backing isa DiskStorage ? backing.threshold : Defaults.environment_threshold
        fallback = backing isa DiskStorage ? backing.fallback : true
        return HostStagedBasisSpec(; threshold, fallback)
    end
    return _storage_basis_spec(storage.backing, below, operator, above)
end

function _attach_storage_basis(alg, storage::EnvironmentStorage, below, operator, above)
    Defaults.krylov_basis_storage() || return alg
    hasproperty(alg, :basis) || return alg
    alg.basis isa KrylovKit.OrthonormalBasisSpec || return alg
    spec = _storage_basis_spec(storage, below, operator, above)
    spec isa KrylovKit.OrthonormalBasisSpec && return alg
    return Accessors.@set alg.basis = spec
end
