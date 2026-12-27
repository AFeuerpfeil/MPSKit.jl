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
    HostStagedBasisSpec(;
        threshold = Defaults.environment_threshold,
        pool_slots = 2,
        fallback = true,
        disk = false,
        dir = Defaults.envdir(),
        orth = :host,
        chunk_bytes = 0,
    ) <: KrylovKit.AbstractBasisSpec

Krylov basis specification that stores GPU Krylov basis vectors (`TensorMap{<:CuVector}` or
`GPUKrylovVec`) in pinned host memory (`disk = false`, default) or a file-backed mmap scratch
file under `dir` (`disk = true`, reusing `MmapStorage` / `MmapHandle`) while operator
applications run on the GPU.

On CPU vectors (or when `MPSKitCUDAExt` is not loaded), `KrylovKit.allocate_basis` falls back to
`OrthonormalBasisSpec()`. In `MPSKitCUDAExt`, `allocate_basis(::HostStagedBasisSpec, v, maxdim)`
returns a `HostStagedBasis <: KrylovKit.Basis{typeof(v)}` using async device↔host copies with
`CuEvent` synchronization, a deterministic round-robin device staging ring of `pool_slots` slots
(default `2`, matching the peak live `getindex` count of single-vector
`GMRES`/`Arnoldi`/`Lanczos`/`GKL`/`GolubYe` recurrences; a vector returned by `getindex` remains
valid until `pool_slots - 1` subsequent `getindex` calls, and `push!(b, ::KrylovKit.Block)`
automatically grows the ring to `>= 2 * length(blk) + 2` slots for block solvers), and
`Float64`-accumulated reductions for `Float32`/`ComplexF32` vectors.

Disk mode (`disk = true`):
- Backs the `(n, maxdim)` basis matrix with an unlinked preallocated `MmapStorage` file in `dir`
  (reclaimed immediately on `release_basis!` / finalizer).
- Keeps only a small pinned staging buffer (`scratch_vec`, `1v`) for H2D/D2H transfers instead of
  pinning `(K + 2)v` of host RAM.
- `orth = :host` (default): streams over mmap columns on the host with BLAS-2 `gemv` (CGS/CGS2).
- `orth = :device`: streams column chunks of size `chunk_bytes` (default `0` → `2v`) H2D into a
  reusable device buffer and performs `gemv` on the GPU. This rarely beats `orth = :host` unless
  PCIe bandwidth meets or exceeds host DRAM-mmap bandwidth.

Memory & bandwidth trade-off for Krylov dimension `K` and vector size `v`:
- `disk = false` pinned host RAM: `(K + 2)v` (an `(n, K + 1)` basis matrix plus one length-`n`
  pinned staging vector `scratch_vec`, unswappable).
- `disk = true` pinned host RAM: `1v` (`scratch_vec` only; basis columns live in reclaimable
  file-backed mmap pages under `dir`).
- Device VRAM saved vs. a device-resident basis: `(K - 1)v` when `pool_slots = 2` (or
  `(K + 1 - pool_slots)v` in general).
- PCIe traffic per GMRES step: `<= 2v` (one D2H into `scratch_vec` in `orthogonalize!!`, direct
  host-side normalization into the next basis column on `pushscaled!`/`push!`, and reuse of the
  device copy of the normalized vector for the next matvec / `last(V)` without an extra H2D).

Pair with `HostEnvStorage(; disk = true)` (and `MPSKIT_ENV_DIR` on a real node-local disk) so
converged environment halves are paged out to disk rather than competing with the Krylov basis
for host RAM.
"""
struct HostStagedBasisSpec <: KrylovKit.AbstractBasisSpec
    threshold::Int
    pool_slots::Int
    fallback::Bool
    disk::Bool
    dir::String
    orth::Symbol
    chunk_bytes::Int
end
function HostStagedBasisSpec(;
        threshold::Integer = Defaults.environment_threshold,
        pool_slots::Integer = 2,
        fallback::Bool = true,
        disk::Bool = false,
        dir::AbstractString = Defaults.envdir(),
        orth::Symbol = :host,
        chunk_bytes::Integer = 0,
    )
    threshold >= 0 || throw(ArgumentError("threshold must be non-negative, got $threshold"))
    pool_slots >= 2 || throw(ArgumentError("pool_slots must be at least 2, got $pool_slots"))
    orth in (:host, :device) || throw(ArgumentError("orth must be :host or :device, got $(repr(orth))"))
    chunk_bytes >= 0 || throw(ArgumentError("chunk_bytes must be non-negative, got $chunk_bytes"))
    return HostStagedBasisSpec(
        Int(threshold), Int(pool_slots), fallback, disk, String(dir), orth, Int(chunk_bytes)
    )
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
# KrylovKit flat-storage traits for MPSKit-owned `QP` (LeftGaugedQP / RightGaugedQP)
# ----------------------------------------------------------------------------
# Zero type piracy: MPSKit owns `LeftGaugedQP` and `RightGaugedQP` (`const QP`).

@inline function _qp_supports_flat(qp::QP)::Bool
    isempty(qp.Xs) && return false
    x1 = qp.Xs[1]
    x1 isa TensorMap || return false
    TensorKit.InnerProductStyle(x1) === TensorKit.EuclideanInnerProduct() || return false
    return _qp_can_pack_storage(typeof(x1.data), eltype(x1.data))
end

# Check whether all non-empty `Xs[i].data` are laid out contiguously in memory in site order.
# Returns `(is_contig, first_nonempty_idx, total_len)`.
function _qp_check_contiguous(Xs::Vector{<:TensorMap})
    total = 0
    first_idx = 0
    expected_ptr = UInt(0)
    T = eltype(Xs[1].data)
    esz = UInt(sizeof(T))
    @inbounds for i in eachindex(Xs)
        d = Xs[i].data
        ni = length(d)
        ni == 0 && continue
        p = UInt(pointer(d))
        if first_idx == 0
            first_idx = i
            expected_ptr = p + UInt(ni) * esz
        else
            p == expected_ptr || return (false, first_idx, 0)
            expected_ptr += UInt(ni) * esz
        end
        total += ni
    end
    return (true, first_idx, total)
end

# Wrap a contiguous host span starting at `first_vec` (length `total`), pinning an
# immutable snapshot of every non-empty site's `Memory{T}` (Julia >= 1.11) in
# `_PINNED_QP_MEMS` (non-blocking `trylock` finalizer). Replacing `qp.Xs[i]` or calling
# `sizehint!` on a site vector afterward cannot free the memory backing the returned span.
# On Julia 1.10 (no `Memory`), `_qp_supports_flat` already returns `false` for CPU `Vector`,
# so `flatstorage` safely returns `nothing`.
# For device `DenseVector`s (e.g. `CuVector`), `MPSKitCUDAExt` overrides `_qp_wrap_contiguous_flat`.
function _qp_wrap_contiguous_flat(first_vec::Vector{T}, total::Int, Xs) where {T}
    total == 0 && return Vector{T}(undef, 0)
    @static if VERSION >= v"1.11"
        mems = Memory{T}[x.data.ref.mem for x in Xs if !isempty(x.data)]
        h = _pin_flat_mem(mems)
        return GC.@preserve mems _wrap_pinned_mem_slice(h, pointer(first_vec), total)
    else
        return nothing
    end
end
_qp_wrap_contiguous_flat(::DenseVector, ::Int, ::Any) = nothing

function KrylovKit.flatstorage(qp::QP)
    _qp_supports_flat(qp) || return nothing
    is_contig, first_idx, total = _qp_check_contiguous(qp.Xs)
    is_contig || return nothing
    if first_idx == 0
        return similar(qp.Xs[1].data, eltype(qp.Xs[1].data), 0)
    end
    return _qp_wrap_contiguous_flat(qp.Xs[first_idx].data, total, qp.Xs)
end

function KrylovKit.flatcompatible(proto::QP, x::QP)
    typeof(proto) === typeof(x) || return false
    _qp_supports_flat(proto) || return false
    length(proto.Xs) == length(x.Xs) || return false
    @inbounds for i in eachindex(proto.Xs, x.Xs)
        space(proto.Xs[i]) == space(x.Xs[i]) || return false
        length(proto.Xs[i].data) == length(x.Xs[i].data) || return false
    end
    return _qp_check_contiguous(proto.Xs)[1] && _qp_check_contiguous(x.Xs)[1]
end
KrylovKit.flatcompatible(::QP, ::Any) = false
KrylovKit.flatcompatible(::Any, ::QP) = false
# Explicit disambiguation against `TensorKitKrylovKitExt`'s `(::TensorMap, ::Any)` / `(::Any, ::TensorMap)`.
KrylovKit.flatcompatible(::QP, ::TensorMap) = false
KrylovKit.flatcompatible(::TensorMap, ::QP) = false

function _qp_wrap_col_slice(col::Vector{T}, h::_FlatMemHandle, off::Int, n::Int) where {T}
    n == 0 && return Vector{T}(undef, 0)
    @static if VERSION >= v"1.11"
        # `h` pins `col.ref.mem` (the immutable `Memory{T}`), NOT the resizable `Vector{T}`,
        # so `sizehint!(col, ...)` reallocating `col` cannot free the memory backing `Xs[i]`.
        owner = col.ref.mem
        return GC.@preserve owner _wrap_pinned_mem_slice(h, pointer(col, off), n)
    else
        throw(ArgumentError("wrapflat(::QP, ::Vector) requires Julia >= 1.11 (Memory rooting)"))
    end
end
function _qp_wrap_col_slice(col::DenseVector{T}, ::Nothing, off::Int, n::Int) where {T}
    n == 0 && return similar(col, T, 0)
    return view(col, off:(off + n - 1))
end

function KrylovKit.wrapflat(proto::LeftGaugedQP, col::AbstractVector)
    _qp_supports_flat(proto) || throw(ArgumentError("wrapflat(::LeftGaugedQP, col) requires Euclidean TensorMap Xs"))
    T = eltype(proto.Xs[1].data)
    eltype(col) === T || throw(ArgumentError("column eltype $(eltype(col)) != QP scalartype $T"))
    total = sum(x -> length(x.data), proto.Xs; init = 0)
    length(col) == total || throw(DimensionMismatch("column length $(length(col)) != QP data length $total"))
    col isa DenseVector{T} || throw(ArgumentError("wrapflat(::LeftGaugedQP, col) requires a DenseVector{$T}, got $(typeof(col))"))
    @static if VERSION >= v"1.11"
        h = (col isa Vector{T} && total > 0) ? _pin_flat_mem(col.ref.mem) : nothing
    else
        h = nothing
    end
    off = 1
    Xs = Vector{eltype(proto.Xs)}(undef, length(proto.Xs))
    @inbounds for i in eachindex(proto.Xs)
        xi = proto.Xs[i]
        ni = length(xi.data)
        slice = _qp_wrap_col_slice(col, h, off, ni)
        off += ni
        Xs[i] = KrylovKit.wrapflat(xi, slice)
    end
    if h !== nothing && (@atomic h.refs) == 0
        @lock _PINNED_QP_MEMS_LOCK delete!(_PINNED_QP_MEMS, h.id)
    end
    return LeftGaugedQP(proto.left_gs, proto.right_gs, proto.VLs, Xs, proto.momentum)
end

function KrylovKit.wrapflat(proto::RightGaugedQP, col::AbstractVector)
    _qp_supports_flat(proto) || throw(ArgumentError("wrapflat(::RightGaugedQP, col) requires Euclidean TensorMap Xs"))
    T = eltype(proto.Xs[1].data)
    eltype(col) === T || throw(ArgumentError("column eltype $(eltype(col)) != QP scalartype $T"))
    total = sum(x -> length(x.data), proto.Xs; init = 0)
    length(col) == total || throw(DimensionMismatch("column length $(length(col)) != QP data length $total"))
    col isa DenseVector{T} || throw(ArgumentError("wrapflat(::RightGaugedQP, col) requires a DenseVector{$T}, got $(typeof(col))"))
    @static if VERSION >= v"1.11"
        h = (col isa Vector{T} && total > 0) ? _pin_flat_mem(col.ref.mem) : nothing
    else
        h = nothing
    end
    off = 1
    Xs = Vector{eltype(proto.Xs)}(undef, length(proto.Xs))
    @inbounds for i in eachindex(proto.Xs)
        xi = proto.Xs[i]
        ni = length(xi.data)
        slice = _qp_wrap_col_slice(col, h, off, ni)
        off += ni
        Xs[i] = KrylovKit.wrapflat(xi, slice)
    end
    if h !== nothing && (@atomic h.refs) == 0
        @lock _PINNED_QP_MEMS_LOCK delete!(_PINNED_QP_MEMS, h.id)
    end
    return RightGaugedQP(proto.left_gs, proto.right_gs, Xs, proto.VRs, proto.momentum)
end

function KrylovKit.innerweights(qp::QP)
    _qp_supports_flat(qp) || return nothing
    if TensorKit.FusionStyle(TensorKit.sectortype(qp)) isa TensorKit.UniqueFusion
        return nothing
    end
    T = eltype(qp.Xs[1].data)
    RT = real(T)
    total = sum(x -> length(x.data), qp.Xs; init = 0)
    total == 0 && return nothing
    w_host = zeros(RT, total)
    off = 0
    all_one = true
    @inbounds for x in qp.Xs
        ni = length(x.data)
        if ni > 0
            for (c, (_, r)) in pairs(TensorKit.blockstructure(space(x)))
                isempty(r) && continue
                dw = convert(RT, TensorKit.dim(c))
                dw == one(RT) || (all_one = false)
                for idx in r
                    w_host[off + idx] = dw
                end
            end
            off += ni
        end
    end
    all_one && return nothing
    if qp.Xs[1].data isa Vector{T}
        return w_host
    end
    w_dev = similar(qp.Xs[1].data, RT, total)
    copyto!(w_dev, w_host)
    return w_dev
end

function KrylovKit.flatalloc(proto::QP, maxdim::Int)
    _qp_supports_flat(proto) || throw(ArgumentError("flatalloc(::QP, maxdim) requires Euclidean TensorMap Xs"))
    T = eltype(proto.Xs[1].data)
    total = sum(x -> length(x.data), proto.Xs; init = 0)
    M = similar(proto.Xs[1].data, T, total, maxdim)
    if !(TensorKit.FusionStyle(TensorKit.sectortype(proto)) isa TensorKit.UniqueFusion)
        fill!(M, zero(T))
    end
    return M
end

# ----------------------------------------------------------------------------
# Storage → Krylov basis selection helper (auto/on/off via Defaults.krylov_basis_storage_mode())
# ----------------------------------------------------------------------------

@inline _state_uses_device_storage(x) = try
    _is_device_storage(TensorKit.storagetype(x))
catch
    false
end

# Default Krylov basis for device-backed environment solves (`ext/MPSKitCUDAExt.jl` overrides
# for `Type{<:CuArray}` to select `KrylovKit.StridedBasisSpec()` unless opted out).
@inline _device_default_basis_spec(::Type) = KrylovKit.OrthonormalBasisSpec()

# Estimate the size `v` (in bytes) of one environment Krylov vector from `(below, operator, above)`.
# For an MPS `below` with bond dimension χ and MPO `operator` with virtual dimension D,
# one GL/GR block has dense upper bound χ²·D·sizeof(T); when symmetric, `dim(V)` over-estimates
# dense size slightly or we compute exact `dim(left_virtualspace(bra, i) ⊗ left_virtualspace(mpo, i)' ← left_virtualspace(ket, i))`.
# For `InfiniteQP`, each vector holds the sitewise `Xs` tensors (`sum(length(x.data) for x in Xs)`).
function _estimated_env_vec_bytes(below, operator, above)::Int
    try
        T = Base.promote_type(scalartype(below), scalartype(operator), scalartype(above))
        esz = sizeof(T)
        if below isa QP
            total = 0
            for x in below.Xs
                total += length(x.data) * esz
            end
            return total
        end
        if below isa AbstractMPS && operator isa AbstractMPO && above isa AbstractMPS
            max_bytes = 0
            L = length(operator)
            for i in 1:L
                vl = left_virtualspace(below, i)
                vm = left_virtualspace(operator, i)
                vk = left_virtualspace(above, i)
                nb = if vm isa BlockTensorKit.SumSpace
                    # For an `InfiniteMPOHamiltonian` with SumSpace `[1, D, 1]`, the largest Krylov
                    # vector is the largest single virtual block (e.g. the middle level `GL[2]`).
                    s = 0
                    for vmi in vm.spaces
                        s = max(s, TensorKit.dim(vl ⊗ vmi' ← vk))
                    end
                    s * esz
                else
                    TensorKit.dim(vl ⊗ vm' ← vk) * esz
                end
                nb > max_bytes && (max_bytes = nb)
            end
            return max_bytes
        end
        return 0
    catch
        return 0
    end
end

# Reserve headroom for the two environment slots (GL/GR) and transfer temporaries still needed
# on device during the environment Krylov solve before sizing the device Krylov basis.
const _KRYLOV_BASIS_ENV_RESERVE_SLOTS = 2
const _KRYLOV_BASIS_TRANSFER_TEMP_SLOTS = 4

"""
    _krylov_basis_reserved_bytes(krylovdim, vec_bytes; tier=:device, pool_slots=Defaults.krylov_basis_pool_slots()) -> Int64
    _krylov_basis_reserved_bytes(alg, vec_bytes) -> Int64
    _krylov_basis_reserved_bytes(alg, below, operator, above) -> Int64
    _krylov_basis_reserved_bytes() -> Int64

Return the estimated device VRAM (in bytes) reserved for a Krylov basis of dimension `krylovdim`
and vector size `vec_bytes`: `(krylovdim + 2) * vec_bytes` for a device-resident basis (covering
the `krylovdim + 1` basis vectors plus one active working/residual vector), or
`pool_slots * vec_bytes` for a host-staged basis. The zero-argument form returns the active
task-local reservation set by [`_with_krylov_basis_reservation`](@ref) (`0` outside a solve).
"""
function _krylov_basis_reserved_bytes(
        krylovdim::Integer, vec_bytes::Integer;
        tier::Symbol = :device,
        pool_slots::Integer = Defaults.krylov_basis_pool_slots(),
    )::Int64
    (krylovdim <= 0 || vec_bytes <= 0) && return Int64(0)
    slots = tier === :device ? (Int64(krylovdim) + Int64(2)) : max(Int64(pool_slots), Int64(0))
    return slots * Int64(vec_bytes)
end

function _krylov_basis_reserved_bytes(alg, vec_bytes::Integer)::Int64
    vec_bytes <= 0 && return Int64(0)
    kdim = hasproperty(alg, :krylovdim) ? Int(alg.krylovdim) : Defaults.device_krylovdim
    if hasproperty(alg, :basis) && alg.basis isa HostStagedBasisSpec
        return _krylov_basis_reserved_bytes(kdim, vec_bytes; tier = :host_ram, pool_slots = alg.basis.pool_slots)
    end
    return _krylov_basis_reserved_bytes(kdim, vec_bytes; tier = :device)
end

function _krylov_basis_reserved_bytes(alg, below, operator, above)::Int64
    return _krylov_basis_reserved_bytes(alg, _estimated_env_vec_bytes(below, operator, above))
end

@inline function _krylov_basis_reserved_bytes()::Int64
    tls = current_task().storage
    tls === nothing && return Int64(0)
    return get(tls, :mpskit_krylov_basis_reserved_bytes, Int64(0))::Int64
end

@inline function _with_krylov_basis_reservation(f::F, bytes::Integer) where {F}
    b = Int64(bytes)
    b <= 0 && return f()
    return task_local_storage(f, :mpskit_krylov_basis_reserved_bytes, b)
end

# Pure 3-tier decision function (unit-testable with mocked sizes):
# Given `mode ∈ (:auto, :on, :off, :disk)`, `krylovdim`, estimated vector bytes `vec_bytes`,
# `free_vram_bytes` (or `nothing`), `host_fraction`, `free_ram_bytes` (or `nothing`),
# `ram_fraction`, `env_dir_set::Bool`, `env_is_disk::Bool`, `env_reserve_bytes`, and
# `transfer_temp_bytes`, returns one of:
#   - `:device`    — keep device `OrthonormalBasisSpec()`
#   - `:host_ram`  — use `HostStagedBasisSpec(; disk = false)`
#   - `:host_disk` — use `HostStagedBasisSpec(; disk = true)`
#   - `:host_ram_warn` — RAM is tight and `MPSKIT_ENV_DIR` is not set; use `disk = false` with warning
#
# Under `:auto`, reserves `env_reserve_bytes` (default `2v` for GL/GR slots) plus
# `transfer_temp_bytes` (default `4v` for transfer intermediates/workspace) from `free_vram_bytes`
# before checking whether `(krylovdim + 2) * v <= host_fraction * effective_free_vram` (and that
# the basis plus reserved headroom fit in `free_vram_bytes`).
function _select_krylov_basis_tier(
        mode::Symbol, krylovdim::Int, vec_bytes::Int,
        free_vram_bytes::Union{Nothing, Integer}, host_fraction::Float64;
        free_ram_bytes::Union{Nothing, Integer} = nothing,
        ram_fraction::Float64 = Defaults._DEFAULT_KRYLOV_BASIS_RAM_FRACTION,
        env_dir_set::Bool = Defaults.envdir_usable_for_auto_disk(),
        env_is_disk::Bool = false,
        env_reserve_bytes::Integer = Int64(_KRYLOV_BASIS_ENV_RESERVE_SLOTS) * Int64(max(vec_bytes, 0)),
        transfer_temp_bytes::Integer = Int64(_KRYLOV_BASIS_TRANSFER_TEMP_SLOTS) * Int64(max(vec_bytes, 0)),
    )::Symbol
    mode === :off && return :device
    mode === :disk && return :host_disk
    if mode === :on
        return :host_ram
    end
    # mode === :auto
    free_vram_bytes === nothing && return :device
    vec_bytes <= 0 && return :device
    krylovdim <= 0 && return :device
    isinf(host_fraction) && return :device
    fits_vram = if host_fraction <= 0.0
        false
    else
        free_f = Float64(free_vram_bytes)
        basis_f = Float64(krylovdim + 2) * Float64(vec_bytes)
        headroom_f = Float64(max(Int64(env_reserve_bytes), Int64(0))) +
            Float64(max(Int64(transfer_temp_bytes), Int64(0)))
        eff_free = free_f - headroom_f
        eff_free > 0.0 && basis_f <= host_fraction * eff_free && (basis_f + headroom_f) <= free_f
    end
    fits_vram && return :device

    # Basis does not comfortably fit in VRAM -> choose host RAM vs disk-backed mmap.
    if free_ram_bytes !== nothing && !isinf(ram_fraction)
        ram_f = Float64(free_ram_bytes)
        need_ram = Float64(krylovdim + 2) * Float64(vec_bytes)
        # Prefer disk slightly earlier when environments themselves use HostEnvStorage(disk=true)
        # so the pinned basis does not starve OS page cache / working set.
        eff_ram_frac = env_is_disk ? min(ram_fraction, 0.35) : ram_fraction
        if ram_f <= 0.0 || eff_ram_frac <= 0.0 || need_ram > eff_ram_frac * ram_f
            return env_dir_set ? :host_disk : :host_ram_warn
        end
    end
    return :host_ram
end

# Legacy boolean wrapper kept for unit tests and internal callers.
function _should_host_stage_basis(
        mode::Symbol, krylovdim::Int, vec_bytes::Int,
        free_vram_bytes::Union{Nothing, Integer}, host_fraction::Float64,
    )::Bool
    return _select_krylov_basis_tier(mode, krylovdim, vec_bytes, free_vram_bytes, host_fraction) !== :device
end

function _device_host_staged_spec(
        storage::EnvironmentStorage; disk::Bool = false, orth::Symbol = :host, chunk_bytes::Int = 0
    )::HostStagedBasisSpec
    if storage isa HostEnvStorage
        backing = storage.backing
        threshold = backing isa DiskStorage ? backing.threshold : Defaults.environment_threshold
        fallback = backing isa DiskStorage ? backing.fallback : true
        dir = backing isa DiskStorage ? backing.dir : Defaults.envdir()
    elseif storage isa DiskStorage
        threshold = storage.threshold
        fallback = storage.fallback
        dir = storage.dir
    else
        threshold = Defaults.environment_threshold
        fallback = true
        dir = Defaults.envdir()
    end
    pool_slots = Defaults.krylov_basis_pool_slots()
    return HostStagedBasisSpec(; threshold, pool_slots, fallback, disk, dir, orth, chunk_bytes)
end

@inline function _storage_uses_disk_backing(storage::EnvironmentStorage)::Bool
    storage isa DiskStorage && return !storage.failed
    storage isa HostEnvStorage && return _storage_uses_disk_backing(storage.backing)
    return false
end

_storage_basis_spec(::MemoryStorage, below, operator, above) = KrylovKit.OrthonormalBasisSpec()
function _storage_basis_spec(storage::DiskStorage, below, operator, above)
    mode = Defaults.krylov_basis_storage_mode()
    (mode === :on || mode === :disk) || return KrylovKit.OrthonormalBasisSpec()
    storage.failed && return KrylovKit.OrthonormalBasisSpec()
    return MmapBasisSpec(; dir = storage.dir, threshold = storage.threshold, fallback = storage.fallback)
end
function _storage_basis_spec(storage::HostEnvStorage, below, operator, above)
    mode = Defaults.krylov_basis_storage_mode()
    (mode === :on || mode === :disk) || return KrylovKit.OrthonormalBasisSpec()
    if _state_uses_device_storage(below) || _state_uses_device_storage(above)
        return _device_host_staged_spec(storage; disk = (mode === :disk))
    end
    return _storage_basis_spec(storage.backing, below, operator, above)
end

function _maybe_warn_krylov_basis_off_override(
        kdim::Int, vbytes::Int, free_vram_bytes::Union{Nothing, Integer},
        hfrac::Float64;
        free_ram_bytes::Union{Nothing, Integer} = nothing,
        ram_fraction::Float64 = Defaults._DEFAULT_KRYLOV_BASIS_RAM_FRACTION,
        env_dir_set::Bool = Defaults.envdir_usable_for_auto_disk(),
        env_is_disk::Bool = false,
    )::Bool
    raw = get(ENV, "MPSKIT_KRYLOV_BASIS_STORAGE", "")
    isempty(raw) && return false
    auto_tier = _select_krylov_basis_tier(
        :auto, kdim, vbytes, free_vram_bytes, hfrac;
        free_ram_bytes, ram_fraction, env_dir_set, env_is_disk,
    )
    auto_tier === :device && return false
    @warn(
        "MPSKIT_KRYLOV_BASIS_STORAGE=$(repr(raw)) explicitly disables automatic host-staged Krylov basis selection (overrides `:auto`, which would have chosen :$(auto_tier) for this solve because the basis exceeds the VRAM budget). This solve may OOM; unset MPSKIT_KRYLOV_BASIS_STORAGE or set it to `auto` to enable automatic offloading.",
        _id = :mpskit_krylov_basis_off_override,
        maxlog = 1,
    )
    return true
end

function _attach_storage_basis(
        alg, storage::EnvironmentStorage, below, operator, above;
        explicit_basis::Bool = false, allow_strided_override::Bool = false
    )
    explicit_basis && return alg
    mode = Defaults.krylov_basis_storage_mode()
    if mode === :off
        is_dev_off = _state_uses_device_storage(below) || _state_uses_device_storage(above)
        if is_dev_off && !isempty(get(ENV, "MPSKIT_KRYLOV_BASIS_STORAGE", "")) && hasproperty(alg, :basis)
            M = _state_uses_device_storage(below) ? TensorKit.storagetype(below) :
                TensorKit.storagetype(above)
            free_vram = _device_free_vram_bytes(M)
            free_ram = try
                Int(Sys.free_memory())
            catch
                nothing
            end
            kdim = hasproperty(alg, :krylovdim) ? Int(alg.krylovdim) : Defaults.device_krylovdim
            vbytes = _estimated_env_vec_bytes(below, operator, above)
            hfrac = Defaults.krylov_basis_host_fraction()
            rfrac = Defaults.krylov_basis_ram_fraction()
            env_dir_set = Defaults.envdir_usable_for_auto_disk()
            env_is_disk = _storage_uses_disk_backing(storage)
            _maybe_warn_krylov_basis_off_override(
                kdim, vbytes, free_vram, hfrac;
                free_ram_bytes = free_ram, ram_fraction = rfrac, env_dir_set, env_is_disk,
            )
        end
        return alg
    end
    hasproperty(alg, :basis) || return alg
    # Only replace the default `OrthonormalBasisSpec`, or the implicit device default
    # (`StridedBasisSpec` chosen by `environment_alg` when `allow_strided_override = true`).
    # Any explicit user basis (via `alg_environments(; basis = ...)`, `environments(...; basis = ...)`,
    # or a concrete solver like `GMRES(; basis = StridedBasisSpec())`) is always preserved.
    is_replaceable = alg.basis isa KrylovKit.OrthonormalBasisSpec ||
        (allow_strided_override && alg.basis isa KrylovKit.StridedBasisSpec)
    is_replaceable || return alg
    if mode === :auto
        # Adaptive 3-tier default applies strictly to device-backed solves; CPU and small/medium
        # GPU runs remain unchanged.
        is_dev = _state_uses_device_storage(below) || _state_uses_device_storage(above)
        if !is_dev
            _log_tier_decision(
                :krylov_basis_tier, (:device, :cpu, mode, typeof(alg.basis)),
                "Krylov basis tier";
                tier = :device, reason = :cpu_default, mode,
                spec = typeof(alg.basis), is_device = false,
            )
            return alg
        end
        M = _state_uses_device_storage(below) ? TensorKit.storagetype(below) :
            TensorKit.storagetype(above)
        free_vram = _device_free_vram_bytes(M)
        free_ram = try
            Int(Defaults._host_available_memory_bytes())
        catch
            nothing
        end
        kdim = hasproperty(alg, :krylovdim) ? Int(alg.krylovdim) : Defaults.device_krylovdim
        vbytes = _estimated_env_vec_bytes(below, operator, above)
        hfrac = Defaults.krylov_basis_host_fraction()
        rfrac = Defaults.krylov_basis_ram_fraction()
        env_dir_set = Defaults.envdir_usable_for_auto_disk()
        env_is_disk = _storage_uses_disk_backing(storage)
        tier = _select_krylov_basis_tier(
            mode, kdim, vbytes, free_vram, hfrac;
            free_ram_bytes = free_ram, ram_fraction = rfrac,
            env_dir_set, env_is_disk,
        )
        out_spec = tier === :device ? alg.basis : _device_host_staged_spec(
            storage; disk = (tier === :host_disk)
        )
        basis_bytes = _krylov_basis_reserved_bytes(kdim, vbytes; tier)
        headroom_bytes = Int64(_KRYLOV_BASIS_ENV_RESERVE_SLOTS + _KRYLOV_BASIS_TRANSFER_TEMP_SLOTS) * Int64(max(vbytes, 0))
        _log_tier_decision(
            :krylov_basis_tier, (tier, kdim, vbytes, mode, env_is_disk),
            "Krylov basis tier";
            tier, mode, spec = typeof(out_spec), is_device = true,
            krylovdim = kdim, vec_bytes = vbytes,
            basis_bytes, headroom_bytes,
            free_vram_bytes = free_vram, free_ram_bytes = free_ram,
            host_fraction = hfrac, ram_fraction = rfrac,
            env_is_disk, env_dir_set,
        )
        tier === :device && return alg
        if tier === :host_ram_warn
            @warn "Krylov basis exceeds MPSKIT_KRYLOV_BASIS_RAM_FRACTION ($(rfrac)) of free host RAM, and no usable non-tmpfs envdir is configured; staying on pinned host RAM. Set MPSKIT_ENV_DIR (or `MPSKit.set_default_tmpdir_path!(dir)`) to a node-local disk (on SLURM, `TMPDIR` usually points to node-local scratch), or set MPSKIT_KRYLOV_BASIS_STORAGE=disk." _id = :mpskit_host_staged_ram_tight maxlog = 1
        end
        return Accessors.@set alg.basis = out_spec
    end
    spec = _storage_basis_spec(storage, below, operator, above)
    tier_explicit = spec isa KrylovKit.OrthonormalBasisSpec ? :device :
        (spec isa MmapBasisSpec ? :host_mmap : (spec.disk ? :host_disk : :host_ram))
    is_dev_exp = _state_uses_device_storage(below) || _state_uses_device_storage(above)
    _log_tier_decision(
        :krylov_basis_tier, (tier_explicit, mode, typeof(spec), is_dev_exp),
        "Krylov basis tier";
        tier = tier_explicit, mode, spec = typeof(spec), is_device = is_dev_exp,
    )
    spec isa KrylovKit.OrthonormalBasisSpec && return alg
    return Accessors.@set alg.basis = spec
end

# Guard against aliasing/premature free: `_free_temp_gpu_tensor!` and
# `_free_non_aliasing_gpu_tensor!` are no-ops on CPU tensors and non-TensorMap values (e.g.
# `Nothing`). In `compute_leftenvs!`/`compute_rightenvs!`, `prev`, `x`, and `convhist.residual`
# (including vector residuals from `eigsolve`/`schursolve`) are only freed for elements/blocks
# whose backing buffers do not alias stored environment slots or protected outputs (using
# canonical `_tensor_aliases_data` in `src/utility/allocator.jl`); see `infinite_envs.jl`.
