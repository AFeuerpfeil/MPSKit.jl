# -----------------------------------------------------------------------------
# KrylovKit flat-storage traits for MPSKit-owned `GPUKrylovVec` (zero piracy)
# & `HostStagedBasis` (pinned-host Krylov basis for GPU vectors)
# -----------------------------------------------------------------------------
# NOTE: Never define KrylovKit traits on `TensorMap` here — that belongs to
# `TensorKit/ext/TensorKitKrylovKitExt.jl` (Aqua piracy must stay green).

# Opt-in KrylovKit traits for MPSKit-owned `GPUKrylovVec` & `GPUKrylovQPVec`
@inline KrylovKit.flatstorage(v::GPUKrylovVec) = KrylovKit.flatstorage(v.tensor)

function KrylovKit.flatcompatible(proto::GPUKrylovVec, x::GPUKrylovVec)
    return KrylovKit.flatcompatible(proto.tensor, x.tensor)
end
KrylovKit.flatcompatible(::GPUKrylovVec, ::Any) = false
KrylovKit.flatcompatible(::Any, ::GPUKrylovVec) = false
KrylovKit.flatcompatible(::GPUKrylovVec, ::TensorMap) = false
KrylovKit.flatcompatible(::TensorMap, ::GPUKrylovVec) = false

function KrylovKit.wrapflat(proto::GPUKrylovVec, col::AbstractVector)
    return GPUKrylovVec(KrylovKit.wrapflat(proto.tensor, col), proto.weights)
end

function KrylovKit.innerweights(v::GPUKrylovVec)
    return KrylovKit.innerweights(v.tensor)
end

# Opt-in contiguous packing for `CuVector` (works on Julia >= 1.10 via refcounted `DataRef`).
@inline MPSKit._qp_can_pack_storage(::Type{<:CuVector}, ::Type{T}) where {T <: Number} = isbitstype(T)

# GPU contiguous-span wrapper for CuVector-backed `QP` (`MPSKit._qp_wrap_contiguous_flat`).
# All `Xs[i].data` are derived `CuVector` views into the same `CUDA.DataRef` (`v.data`),
# laid out contiguously from `first_vec`'s byte offset, so we build a single refcounted
# `CuArray{T, 1}(copy(first_vec.data), (total,); first_vec.maxsize, first_vec.offset)`
# (matching `GPUArrays.derive` in `CUDACore/src/array.jl`; zero-copy, GC-safe).
# Refcount semantics: the returned `CuVector` ALWAYS holds its own independent `copy(first_vec.data)`
# `DataRef` (even for 1-site QPs where `length(first_vec) == total`), incrementing `rc.count[]` by 1.
# Consumers (e.g. `CUDA.unsafe_free!(f)` or GC finalization of `f`) safely decrement `rc.count[]`
# without prematurely freeing `qp.Xs`, and conversely `_free_temp_qp_xs!(qp)` only releases the
# site views' `DataRef`s so a live `flatstorage` span remains valid until it is itself released.
function MPSKit._qp_wrap_contiguous_flat(
        first_vec::CuVector{T, M}, total::Int, Xs
    ) where {T, M}
    total == 0 && return CuVector{T, M}(undef, 0)
    needed = first_vec.offset + total * sizeof(T)
    if needed <= first_vec.maxsize
        # Verify all non-empty Xs share the exact same underlying CUDA Managed buffer.
        st = first_vec.data[]
        @inbounds for x in Xs
            d = x.data
            isempty(d) && continue
            d.data[] === st || return nothing
        end
        return CuArray{T, 1}(copy(first_vec.data), (total,); first_vec.maxsize, first_vec.offset)
    end
    return nothing
end

# Explicit ownership registry for contiguous GPU QP packs created by `_qp_pack_contiguous_xs`.
# Maps each owned pack's mutable `CUDA.DataRef.rc` (`GPUArrays.RefCounted`) weakly (`WeakKeyDict`)
# so entries vanish automatically when GC collects the pack without leaking memory.
# Guarded by `_OWNED_QP_PACKS_LOCK` for thread-safe registration/unregistration.
# Borrowed views (`StridedBasis` columns, `HostStagedBasis` stage-ring slots, `HostStagedBasis.proto`)
# are never registered (or are explicitly unregistered), so `_free_temp_qp_xs!` never infers
# ownership from buffer geometry alone.
const _OWNED_QP_PACKS_LOCK = ReentrantLock()
const _OWNED_QP_PACKS = WeakKeyDict{Any, Nothing}()

function _register_owned_qp_rc!(rc)
    @lock _OWNED_QP_PACKS_LOCK begin
        _OWNED_QP_PACKS[rc] = nothing
    end
    return nothing
end

function _unregister_owned_qp_rc!(rc)::Bool
    return @lock _OWNED_QP_PACKS_LOCK begin
        if haskey(_OWNED_QP_PACKS, rc)
            delete!(_OWNED_QP_PACKS, rc)
            true
        else
            false
        end
    end
end

function _unregister_qp_pack_ownership!(v)
    qp = v isa GPUKrylovQPVec ? v.qp : v
    qp isa MPSKit.QP || return nothing
    @inbounds for x in qp.Xs
        x isa TensorMap || continue
        d = x.data
        if d isa CuVector && !isempty(d) && !d.data.freed
            _unregister_owned_qp_rc!(d.data.rc)
        end
    end
    return nothing
end

# GPU-safe zero-copy contiguous slicing of a `CuVector`: `CuArray{T, 1}(copy(buf.data), ...)`
# increments the `DataRef` refcount and computes byte offset `buf.offset + (off - 1) * sizeof(T)`.
function MPSKit._qp_slice_buf_owned(buf::CuVector{T, M}, ::Nothing, off::Int, n::Int) where {T, M}
    n == 0 && return CuVector{T, M}(undef, 0)
    return CuArray{T, 1}(copy(buf.data), (n,); buf.maxsize, offset = buf.offset + (off - 1) * sizeof(T))
end

function MPSKit._qp_register_owned_pack!(buf::CuVector)
    # Never register `GPUArrays.AllocCache`-backed (`@cached`) buffers: `AllocCache` recycles
    # the same `DataRef.rc` across subsequent allocations, so a cached pack's `rc` remaining in
    # `_OWNED_QP_PACKS` could later match a recycled `StridedBasis(maxdim=1)` / `wrapflat` view.
    if !isempty(buf) && !buf.data.freed && !buf.data.cached
        _register_owned_qp_rc!(buf.data.rc)
    end
    return nothing
end

# Release `buf`'s own `DataRef` handle after slicing (non-empty `buf` only; empty `buf` has no
# live per-site views sharing its ref, and `total == 0` callers may still inspect length(buf) == 0).
# Each non-empty site view holds its own `copy(buf.data)` refcount, so the underlying CUDA
# `Managed` buffer remains alive until all site views (and any `flatstorage` span) are freed.
# Note: after this call, the second return value `buf` of `_qp_pack_contiguous_xs` is already
# released (`buf.data.freed == true`) on GPU and must not be dereferenced by callers.
function MPSKit._qp_release_pack_buf!(buf::CuVector)
    isempty(buf) || _safe_unsafe_free!(buf)
    return nothing
end

# Avoid leaking derived `view`/`reshape` `DataRef`s when initializing GPU `TensorMap`s:
# `blocks(a)` creates two derived `CuArray` wrappers per block (`view` + `reshape`), pinning
# the entire underlying `Managed` buffer until GC and defeating deterministic `_free_temp_qp_xs!`.
# Preserve exact per-block element-wise initialization order matching the generic CPU path
# while explicitly releasing both derived wrappers after each block finishes.
function MPSKit._fill_data_storage!(d::CuVector, a::TensorMap, dfun)
    isempty(d) && return a
    for (sz, r) in values(TensorKit.blockstructure(space(a)))
        isempty(r) && continue
        v1 = view(d, r)
        v2 = nothing
        try
            v2 = reshape(v1, sz)
            map!(x -> dfun(typeof(x)), v2, v2)
        finally
            if v2 !== nothing && v2.data !== v1.data && v2.data !== d.data
                _safe_unsafe_free!(v2)
            end
            if v1.data !== d.data
                _safe_unsafe_free!(v1)
            end
        end
    end
    return a
end
# Free the variational `Xs` buffers of an OWNED `CuVector`-backed `QP` deterministically.
# - Ownership is tracked explicitly via `_OWNED_QP_PACKS` (populated by `_qp_pack_contiguous_xs`
#   for non-`AllocCache` buffers, and unregistered when a QP is borrowed into `HostStagedBasis`
#   as `proto` or a stage-ring slot; `wrapflat` views into `StridedBasis` matrices and
#   `GPUArrays.AllocCache` (`@cached`) buffers are never registered).
# - If all non-empty sites share a single `DataRef.rc` and match contiguous pack geometry
#   (`first.offset == 0`, contiguous in site order, `total_bytes == maxsize`) AND that `rc` is
#   registered in `_OWNED_QP_PACKS`, unregister `rc` and release every non-empty site's own
#   `DataRef` once via `_safe_unsafe_free!`. If an external `flatstorage` span still holds a
#   `copy(data)` ref, `RefCounted.release` merely decrements the refcount and does NOT free the
#   underlying `Managed` buffer — no use-after-free.
# - If all non-empty sites share ONE `rc` that is NOT registered (e.g. a `StridedBasis` column
#   view, including `maxdim == 1`, a `HostStagedBasis` stage-ring slot, or `HostStagedBasis.proto`),
#   do nothing so foreign/borrowed buffers are never poisoned.
# - If sites have independent per-site buffers (e.g. manually constructed unpacked QPs, mixed
#   buffers, or non-`TensorMap` eltype), fall back to per-site `MPSKit._free_temp_gpu_tensor!`,
#   which keeps the `_is_derived_cu_vec` guard.
# - Completely idempotent: already-freed `DataRef`s are skipped without throwing or double-freeing.
# - If a packed QP already has some freed sites and some unfreed sites (partial free), refuse to
#   touch the remaining sites so we never silently misclassify a partial pack.
function MPSKit._free_temp_qp_xs!(qp::MPSKit.QP)
    Xs = qp.Xs
    isempty(Xs) && return nothing
    T1 = eltype(Xs)
    if !(T1 <: TensorMap)
        @inbounds for x in Xs
            MPSKit._free_temp_gpu_tensor!(x)
        end
        return nothing
    end
    T = eltype(first(Xs).data)
    first(Xs).data isa CuVector || return nothing
    esz = sizeof(T)
    first_rc = nothing
    first_st = nothing
    first_maxsize = 0
    expected_off = 0
    total_bytes = 0
    is_contiguous_pack = true
    all_same_rc = true
    has_nonempty = false
    has_freed = false
    @inbounds for x in Xs
        d = x.data
        if !(d isa CuVector{T})
            is_contiguous_pack = false
            all_same_rc = false
            break
        end
        n = length(d)
        n == 0 && continue
        if d.data.freed
            has_freed = true
            is_contiguous_pack = false
            break
        end
        nbytes = n * esz
        if !has_nonempty
            has_nonempty = true
            first_rc = d.data.rc
            first_st = d.data[]
            first_maxsize = d.maxsize
            if d.offset != 0 || d.maxsize <= 0
                is_contiguous_pack = false
            end
            expected_off = nbytes
            total_bytes = nbytes
        else
            if d.data.rc !== first_rc
                all_same_rc = false
                is_contiguous_pack = false
                break
            end
            if is_contiguous_pack
                if d.data[] !== first_st || d.maxsize != first_maxsize || d.offset != expected_off
                    is_contiguous_pack = false
                else
                    expected_off += nbytes
                    total_bytes += nbytes
                end
            end
        end
    end
    has_freed && return nothing
    has_nonempty || return nothing
    if all_same_rc
        if is_contiguous_pack && total_bytes == first_maxsize && _unregister_owned_qp_rc!(first_rc)
            @inbounds for x in Xs
                d = x.data
                (isempty(d) || d.data.freed) && continue
                _safe_unsafe_free!(d)
            end
        end
        # Either freed above as an owned pack, or an unregistered shared buffer (e.g. StridedBasis
        # column, HostStagedBasis slot/proto): never touch unregistered shared buffers.
        return nothing
    end
    # Fallback for unpacked/mixed QPs with independent per-site buffers (skips derived views).
    @inbounds for x in Xs
        d = x.data
        (isempty(d) || (d isa CuVector && d.data.freed)) && continue
        MPSKit._free_temp_gpu_tensor!(x)
    end
    return nothing
end
function MPSKit._qp_wrap_col_slice(col::CuVector{T, M}, ::Nothing, off::Int, n::Int) where {T, M}
    n == 0 && return CuVector{T, M}(undef, 0)
    return CuArray{T, 1}(copy(col.data), (n,); col.maxsize, offset = col.offset + (off - 1) * sizeof(T))
end

@inline KrylovKit.flatstorage(v::GPUKrylovQPVec) = KrylovKit.flatstorage(v.qp)

function KrylovKit.flatcompatible(proto::GPUKrylovQPVec, x::GPUKrylovQPVec)
    return KrylovKit.flatcompatible(proto.qp, x.qp)
end
KrylovKit.flatcompatible(::GPUKrylovQPVec, ::Any) = false
KrylovKit.flatcompatible(::Any, ::GPUKrylovQPVec) = false
KrylovKit.flatcompatible(::GPUKrylovQPVec, ::TensorMap) = false
KrylovKit.flatcompatible(::TensorMap, ::GPUKrylovQPVec) = false
KrylovKit.flatcompatible(::GPUKrylovQPVec, ::MPSKit.QP) = false
KrylovKit.flatcompatible(::MPSKit.QP, ::GPUKrylovQPVec) = false
KrylovKit.flatcompatible(::GPUKrylovVec, ::MPSKit.QP) = false
KrylovKit.flatcompatible(::MPSKit.QP, ::GPUKrylovVec) = false
KrylovKit.flatcompatible(::GPUKrylovQPVec, ::GPUKrylovVec) = false
KrylovKit.flatcompatible(::GPUKrylovVec, ::GPUKrylovQPVec) = false

function KrylovKit.wrapflat(proto::GPUKrylovQPVec, col::AbstractVector)
    return GPUKrylovQPVec(KrylovKit.wrapflat(proto.qp, col), proto.weights)
end

function KrylovKit.innerweights(v::GPUKrylovQPVec)
    return KrylovKit.innerweights(v.qp)
end

function KrylovKit.flatalloc(proto::GPUKrylovQPVec, maxdim::Int)
    return KrylovKit.flatalloc(proto.qp, maxdim)
end

# -----------------------------------------------------------------------------
# HostStagedBasis{T, S} <: KrylovKit.Basis{T}
# -----------------------------------------------------------------------------
# Stores Krylov basis columns in page-locked (pinned) host RAM (`_PinnedHostBuf{S}`) while
# operator applications run on the GPU:
#   - `push!` / `setindex!` = async D2H copy into pinned host column on the shared non-blocking
#     copy stream (`_get_host_env_copy_stream`), fenced by `src_event` (compute -> copy) and
#     `d2h_event` (copy -> compute), waiting on `d2h_event` on the host only before CPU reads/writes
#     `host_buf` (single-stream rule, no CUDA graph capture).
#   - `getindex` = H2D copy into a deterministic round-robin ring of `pool_slots` device staging
#     buffers (default `pool_slots = 2`). A vector returned by `getindex` stays valid until
#     `pool_slots - 1` subsequent `getindex` calls (each slot waits on its `CuEvent` before reuse).
#     `push!(b, blk::KrylovKit.Block)` automatically grows the ring to `>= 2 * length(blk) + 2`
#     slots before pushing so block solvers (e.g. `BlockLanczos`, holding `X` and `Xprev`) never
#     alias live staging buffers.
#   - `pop!` / `popfirst!` = H2D copy into a freshly allocated owned device vector.
#   - `project!!` / `orthogonalize!!` = computes on pinned host matrix with `Float64` accumulation
#     for `Float32`/`ComplexF32` types (and weighted SU(2)/non-Abelian metrics).
#   - `unproject!!` / `rank1update!` / `basistransform!` = exact in `S` on pinned host matrix
#     (with H2D/D2H for the single target vector `y`).

const _HostStagedVec = Union{_CuKrylovTensorMap, GPUKrylovVec, _CuKrylovQP, GPUKrylovQPVec}

@inline _hs_tensor(v::_CuKrylovTensorMap) = v
@inline _hs_tensor(v::GPUKrylovVec) = v.tensor
@inline _hs_tensor(v::_CuKrylovQP) = v.Xs[1]
@inline _hs_tensor(v::GPUKrylovQPVec) = v.qp.Xs[1]

@inline _hs_data(v::_CuKrylovTensorMap) = v.data
@inline _hs_data(v::GPUKrylovVec) = v.tensor.data
@inline _hs_data(v::_CuKrylovQP) = KrylovKit.flatstorage(v)
@inline _hs_data(v::GPUKrylovQPVec) = KrylovKit.flatstorage(v.qp)

@inline function _hs_wrap_device(proto::_CuKrylovTensorMap, d::CuVector)
    return typeof(proto)(d, TensorKit.space(proto))
end
@inline function _hs_wrap_device(proto::GPUKrylovVec, d::CuVector)
    return GPUKrylovVec(typeof(proto.tensor)(d, TensorKit.space(proto.tensor)), proto.weights)
end
@inline function _hs_wrap_device(proto::_CuKrylovQP, d::CuVector)
    return KrylovKit.wrapflat(proto, d)
end
@inline function _hs_wrap_device(proto::GPUKrylovQPVec, d::CuVector)
    return KrylovKit.wrapflat(proto, d)
end

@inline function _hs_alloc_owned(proto::T) where {T <: _HostStagedVec}
    return similar(proto)
end

@inline function _hs_compatible(proto::_CuKrylovTensorMap, x::_CuKrylovTensorMap)::Bool
    return TensorKit.space(proto) == TensorKit.space(x) &&
        eltype(proto.data) === eltype(x.data) &&
        length(proto.data) == length(x.data)
end
@inline function _hs_compatible(proto::GPUKrylovVec, x::GPUKrylovVec)::Bool
    return _hs_compatible(proto.tensor, x.tensor)
end
@inline function _hs_compatible(proto::_CuKrylovQP, x::_CuKrylovQP)::Bool
    return KrylovKit.flatcompatible(proto, x)
end
@inline function _hs_compatible(proto::GPUKrylovQPVec, x::GPUKrylovQPVec)::Bool
    return KrylovKit.flatcompatible(proto.qp, x.qp)
end
@inline _hs_compatible(proto, x)::Bool = false

# Build dense host Float64 weights for SU(2) / non-Abelian sectors (or `nothing` for Euclidean).
function _hs_host_weights(v::Union{_CuKrylovTensorMap, GPUKrylovVec})::Union{Nothing, Vector{Float64}}
    t = _hs_tensor(v)
    TensorKit.FusionStyle(TensorKit.sectortype(t)) isa TensorKit.UniqueFusion && return nothing
    n = length(t.data)
    n == 0 && return nothing
    w = zeros(Float64, n)
    all_one = true
    for (c, (_, r)) in pairs(TensorKit.blockstructure(TensorKit.space(t)))
        isempty(r) && continue
        dw = Float64(TensorKit.dim(c))
        dw == 1.0 || (all_one = false)
        @inbounds for idx in r
            w[idx] = dw
        end
    end
    return all_one ? nothing : w
end

function _hs_host_weights(v::Union{_CuKrylovQP, GPUKrylovQPVec})::Union{Nothing, Vector{Float64}}
    qp = v isa GPUKrylovQPVec ? v.qp : v
    TensorKit.FusionStyle(TensorKit.sectortype(qp)) isa TensorKit.UniqueFusion && return nothing
    total = sum(x -> length(x.data), qp.Xs; init = 0)
    total == 0 && return nothing
    w = zeros(Float64, total)
    off = 0
    all_one = true
    @inbounds for x in qp.Xs
        ni = length(x.data)
        if ni > 0
            for (c, (_, r)) in pairs(TensorKit.blockstructure(TensorKit.space(x)))
                isempty(r) && continue
                dw = Float64(TensorKit.dim(c))
                dw == 1.0 || (all_one = false)
                for idx in r
                    w[off + idx] = dw
                end
            end
            off += ni
        end
    end
    return all_one ? nothing : w
end

# Maximum pageable scratch size (in bytes) for row-blocked in-place `basistransform!`.
const _HS_TRANSFORM_SCRATCH_BYTES = 64 * 1024 * 1024

mutable struct HostStagedBasis{T <: _HostStagedVec, S <: _GPUKrylovScalar} <: KrylovKit.Basis{T}
    const ctx::CUDA.CuContext
    const ctx_id::UInt
    const proto::T
    const n::Int
    const maxdim::Int
    k::Int
    const host_buf::_PinnedHostBuf{S}
    const host_mat::Matrix{S}                       # (n, maxdim) view over `host_buf.data`
    const weights::Union{Nothing, Vector{Float64}}  # dense host Float64 weights, or `nothing`
    const scratch_vec::_PinnedHostBuf{S}            # length-n pinned host staging vector for D2H/H2D
    const stage_ring::Vector{T}                     # deterministic round-robin device staging ring
    const stage_events::Vector{CUDA.CuEvent}        # per-slot H2D completion event
    stage_cursor::Int
    const d2h_event::CUDA.CuEvent                   # event guarding async D2H into `host_buf`
    const src_event::CUDA.CuEvent                   # compute-stream fence before copy stream reads source
    const scratch_event::CUDA.CuEvent               # event guarding sync D2H/H2D on `scratch_vec`
    d2h_pending::Bool                               # true while async D2H on copy stream may be in flight
    const pending_d2h_refs::Vector{Any}             # GC roots for in-flight async D2H device sources
    transform_buf::Union{Nothing, Vector{S}}        # lazy bounded pageable scratch for `basistransform!`
    const hbuf::Vector{S}                           # length-`maxdim` host scratch for CGS2/MGS
    const fallback::Bool
    released::Bool
end

function _check_hs_ctx!(b::HostStagedBasis)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    _cuda_ctx_isvalid(b.ctx) || throw(ErrorException("HostStagedBasis CUDA context is no longer valid"))
    _cuda_ctx_id() == b.ctx_id || throw(ErrorException("HostStagedBasis used on a different CUDA context than it was created on"))
    _is_gemm_capturing() && throw(ErrorException("HostStagedBasis cannot be used inside CUDA graph capture"))
    return nothing
end

# Free an internally owned device vector from `stage_ring` (never called on caller-owned vectors).
@inline function _hs_free_device_vec!(v::_CuKrylovTensorMap)
    MPSKit._free_temp_gpu_tensor!(v)
    return nothing
end
@inline function _hs_free_device_vec!(v::GPUKrylovVec)
    MPSKit._free_temp_gpu_tensor!(v.tensor)
    return nothing
end
@inline function _hs_free_device_vec!(v::_CuKrylovQP)
    f = KrylovKit.flatstorage(v)
    if f !== nothing && !isempty(f) && !_is_derived_cu_vec(f)
        _safe_unsafe_free!(f)
    else
        for x in v.Xs
            MPSKit._free_temp_gpu_tensor!(x)
        end
    end
    return nothing
end
@inline function _hs_free_device_vec!(v::GPUKrylovQPVec)
    _hs_free_device_vec!(v.qp)
    return nothing
end

# Wait for any pending async D2H on the copy stream to finish before CPU reads/writes `host_buf`
# or frees buffers, and release GC roots for completed device source vectors.
function _sync_hs_d2h!(b::HostStagedBasis)
    b.d2h_pending || return nothing
    ev = b.d2h_event
    if _cuda_ctx_isvalid(b.ctx) && _cuda_ctx_isvalid(ev.ctx)
        CUDA.CUDACore.isdone(ev) || CUDA.synchronize(ev)
    end
    empty!(b.pending_d2h_refs)
    b.d2h_pending = false
    return nothing
end

# Async D2H of device vector `src_dev` (length `n`) into pinned `b.host_buf` at `dst_off` using
# the shared non-blocking copy stream (`_get_host_env_copy_stream`).
# Cross-stream ordering:
#   1. `record(src_event, compute_st)` + `wait(src_event, copy_st)` so prior compute writes to
#      `src_dev` complete before the copy stream reads it.
#   2. `unsafe_copyto!(..., stream = copy_st, async = true)` + `record(d2h_event, copy_st)`.
#   3. `wait(d2h_event, compute_st)` so subsequent compute writes or stream-ordered frees
#      (`cuMemFreeAsync`) on `compute_st` cannot reuse `src_dev` before D2H finishes, and so
#      subsequent H2D reads from `host_buf` on `compute_st` are ordered after the D2H.
# The host CPU returns immediately without synchronizing; `_sync_hs_d2h!` is called only before
# host CPU code reads or modifies `host_buf` / `host_mat` or frees buffers.
function _hs_d2h_async!(
        b::HostStagedBasis{T, S}, dst_off::Int, src_dev::CuVector{S}, n::Int
    ) where {T, S}
    n == 0 && return nothing
    if b.d2h_pending && CUDA.CUDACore.isdone(b.d2h_event)
        empty!(b.pending_d2h_refs)
        b.d2h_pending = false
    end
    compute_st = CUDA.stream()
    copy_st = _get_host_env_copy_stream(b.ctx, b.ctx_id)
    dst_buf = b.host_buf
    pdata = dst_buf.data
    GC.@preserve dst_buf pdata src_dev begin
        CUDA.record(b.src_event, compute_st)
        CUDA.wait(b.src_event, copy_st)
        unsafe_copyto!(
            pointer(pdata, dst_off),
            pointer(src_dev),
            n;
            stream = copy_st,
            async = true,
        )
        CUDA.record(b.d2h_event, copy_st)
        CUDA.wait(b.d2h_event, compute_st)
    end
    push!(b.pending_d2h_refs, src_dev)
    b.d2h_pending = true
    return nothing
end

# Async D2H of device vector `src` (length `n`) into pinned host destination `dst` (offset `dst_off`),
# recording and synchronizing `ev` before host reads `dst`.
function _hs_d2h_sync!(
        dst_buf::_PinnedHostBuf{S}, dst_off::Int, src_dev::CuVector{S}, n::Int, ev::CUDA.CuEvent
    ) where {S}
    n == 0 && return nothing
    st = CUDA.stream()
    pdata = dst_buf.data
    GC.@preserve dst_buf pdata src_dev begin
        unsafe_copyto!(
            pointer(pdata, dst_off),
            pointer(src_dev),
            n;
            stream = st,
            async = true,
        )
        CUDA.record(ev, st)
        CUDA.synchronize(ev)
    end
    return nothing
end

# Async H2D from pinned host source `src_buf` (offset `src_off`) into device vector `dst_dev` (length `n`),
# recording `ev` so the pinned source is not overwritten before the transfer finishes.
function _hs_h2d_async!(
        dst_dev::CuVector{S}, src_buf::_PinnedHostBuf{S}, src_off::Int, n::Int, ev::CUDA.CuEvent
    ) where {S}
    n == 0 && return nothing
    st = CUDA.stream()
    pdata = src_buf.data
    GC.@preserve src_buf pdata dst_dev begin
        unsafe_copyto!(
            pointer(dst_dev),
            pointer(pdata, src_off),
            n;
            stream = st,
            async = true,
        )
        CUDA.record(ev, st)
    end
    return nothing
end

function _construct_host_staged_basis(
        spec::MPSKit.HostStagedBasisSpec, v::T, maxdim::Int
    ) where {T <: _HostStagedVec}
    d = _hs_data(v)
    S = eltype(d)
    n = length(d)
    ctx = _cuda_ctx()
    ctx_id = _cuda_ctx_id()
    total_elems = max(n * maxdim, 1)
    host_buf = _alloc_pinned_buf(S, total_elems)
    # Use `unsafe_wrap` onto `host_buf.data` so `host_mat::Matrix{S}` is a concrete StridedMatrix
    # (GC lifetime pinned by `b.host_buf`).
    host_mat_concrete = unsafe_wrap(Array, pointer(host_buf.data), (n, maxdim); own = false)
    weights = _hs_host_weights(v)
    if weights !== nothing && n * maxdim > 0
        fill!(host_mat_concrete, zero(S))
    end
    scratch_vec = _alloc_pinned_buf(S, max(n, 1))
    pool_slots = max(spec.pool_slots, 2)
    stage_ring = T[_hs_alloc_owned(v) for _ in 1:pool_slots]
    # Unregister `v` (stored as `b.proto`) and every `stage_ring` slot from `_OWNED_QP_PACKS`
    # so accidental `_free_temp_qp_xs!(b[i])` / `_free_temp_qp_xs!(b.proto)` never poisons
    # HostStagedBasis-owned device buffers.
    _unregister_qp_pack_ownership!(v)
    for s in stage_ring
        _unregister_qp_pack_ownership!(s)
    end
    stage_events = CUDA.CuEvent[CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING) for _ in 1:pool_slots]
    d2h_event = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
    src_event = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
    scratch_event = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
    hbuf = Vector{S}(undef, maxdim)
    return HostStagedBasis{T, S}(
        ctx, ctx_id, v, n, maxdim, 0,
        host_buf, host_mat_concrete, weights, scratch_vec,
        stage_ring, stage_events, 0, d2h_event, src_event, scratch_event,
        false, Any[], nothing, hbuf, spec.fallback, false,
    )
end

# Idempotent eager release of all pinned host memory, pageable scratch, and the internal device
# staging ring owned by `b`. Never frees `b.proto` or any vector returned to callers.
function _release_hoststaged!(b::HostStagedBasis)
    b.released && return nothing
    b.released = true
    b.k = 0
    if _cuda_ctx_isvalid(b.ctx) && !_is_gemm_capturing()
        _with_valid_ctx(b.ctx) do
            if b.d2h_pending && _cuda_ctx_isvalid(b.d2h_event.ctx)
                CUDA.CUDACore.isdone(b.d2h_event) || CUDA.synchronize(b.d2h_event)
            end
            if _cuda_ctx_isvalid(b.scratch_event.ctx)
                CUDA.CUDACore.isdone(b.scratch_event) || CUDA.synchronize(b.scratch_event)
            end
            for ev in b.stage_events
                if _cuda_ctx_isvalid(ev.ctx)
                    CUDA.CUDACore.isdone(ev) || CUDA.synchronize(ev)
                end
            end
            for v in b.stage_ring
                _hs_free_device_vec!(v)
            end
        end
        # Only free pinned host buffers after syncing events in a valid, non-capturing context;
        # under graph capture or an invalid context, leave them to GC.
        _free_pinned_buf!(b.host_buf)
        _free_pinned_buf!(b.scratch_vec)
    end
    empty!(b.pending_d2h_refs)
    b.d2h_pending = false
    empty!(b.stage_ring)
    empty!(b.stage_events)
    b.transform_buf = nothing
    empty!(b.hbuf)
    return nothing
end

# Wire eager release to KrylovKit's basis-release hook when present (works with both
# KrylovKit af599f7 without `release_basis!` and newer revisions that define it).
@static if isdefined(KrylovKit, :release_basis!)
    KrylovKit.release_basis!(b::HostStagedBasis) = _release_hoststaged!(b)
end

function KrylovKit.allocate_basis(
        spec::MPSKit.HostStagedBasisSpec, v::T, maxdim::Int
    ) where {T <: _HostStagedVec}
    if (v isa _CuKrylovQP && isempty(v.Xs)) || (v isa GPUKrylovQPVec && isempty(v.qp.Xs))
        return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
    end
    t = _hs_tensor(v)
    S = eltype(t.data)
    if !(S <: _GPUKrylovScalar) ||
            TensorKit.InnerProductStyle(t) !== TensorKit.EuclideanInnerProduct() ||
            _is_gemm_capturing()
        return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
    end
    d = _hs_data(v)
    d === nothing && return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
    nbytes = length(d) * maxdim * sizeof(S)
    if nbytes < spec.threshold
        return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
    end
    return try
        _construct_host_staged_basis(spec, v, maxdim)
    catch err
        if spec.fallback && _is_host_env_alloc_err(err)
            @warn "HostStagedBasisSpec: failed to allocate pinned host basis ($(Base.format_bytes(nbytes))); falling back to OrthonormalBasis" exception = err _id = :mpskit_host_staged_basis_fallback maxlog = 1
            return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
        end
        rethrow()
    end
end

# Not concurrently thread-safe (single-stream GPU + rotating staging ring).
KrylovKit.is_threadsafe_basis(::Type{<:HostStagedBasis}) = false

function _copy_host_staged_basis(b::HostStagedBasis{T, S}) where {T, S}
    _check_hs_ctx!(b)
    _sync_hs_d2h!(b)
    spec = MPSKit.HostStagedBasisSpec(;
        threshold = 0, pool_slots = length(b.stage_ring), fallback = b.fallback
    )
    c = _construct_host_staged_basis(spec, b.proto, b.maxdim)
    if b.k > 0 && b.n > 0
        GC.@preserve b c begin
            copyto!(view(c.host_mat, :, 1:b.k), view(b.host_mat, :, 1:b.k))
        end
    end
    c.k = b.k
    return c
end

KrylovKit.copy_basis(b::HostStagedBasis) = _copy_host_staged_basis(b)
function Base.deepcopy_internal(b::HostStagedBasis, dict::IdDict)
    return get!(() -> _copy_host_staged_basis(b), dict, b)::typeof(b)
end

# Wait on any pending H2D transfers that read from `b.host_buf` before mutating `b.host_mat`.
@inline function _sync_hs_reads!(b::HostStagedBasis)
    for ev in b.stage_events
        CUDA.CUDACore.isdone(ev) || CUDA.synchronize(ev)
    end
    return nothing
end

# Lazy bounded pageable scratch buffer for row-blocked in-place `basistransform!`.
# Never allocates a second full pinned `(n, maxdim)` matrix.
function _ensure_hs_transform_buf!(b::HostStagedBasis{T, S}) where {T, S}
    tb = b.transform_buf
    if tb === nothing
        max_elems = max(div(_HS_TRANSFORM_SCRATCH_BYTES, sizeof(S)), max(b.maxdim, 1))
        need = min(max(b.n * b.maxdim, 1), max_elems)
        need = max(need, max(b.maxdim, 1))
        tb = Vector{S}(undef, need)
        b.transform_buf = tb
    end
    return tb::Vector{S}
end

# -----------------------------------------------------------------------------
# Required Basis{T} primitives (§4.1) & I/O-avoidance hooks (§4.4)
# -----------------------------------------------------------------------------

Base.length(b::HostStagedBasis) = b.released ? 0 : b.k
Base.sizehint!(b::HostStagedBasis, ::Int) = b

# Deterministic round-robin staging ring: a vector returned by `getindex` stays valid until
# `length(b.stage_ring) - 1` subsequent `getindex` calls; the `length(b.stage_ring)`-th call
# waits on that slot's `CuEvent` before overwriting it.
function Base.getindex(b::HostStagedBasis{T, S}, i::Integer) where {T, S}
    _check_hs_ctx!(b)
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    nslots = length(b.stage_ring)
    slot = mod1(b.stage_cursor + 1, nslots)
    b.stage_cursor = slot
    ev = b.stage_events[slot]
    CUDA.CUDACore.isdone(ev) || CUDA.synchronize(ev)
    col_off = (Int(i) - 1) * b.n + 1
    dst = b.stage_ring[slot]
    # `_hs_d2h_async!` fences `d2h_event -> compute_st`, so H2D on `compute_st` is already
    # stream-ordered after any in-flight D2H write to `b.host_buf`.
    _hs_h2d_async!(_hs_data(dst), b.host_buf, col_off, b.n, ev)
    return dst
end

# Grow the device staging ring to at least `min_slots` buffers (used by block solvers so
# `BlockLanczos` holding `X` and `Xprev` = `2 * bs` live vectors never aliases a ring slot).
function _ensure_hs_pool_slots!(b::HostStagedBasis{T}, min_slots::Int) where {T}
    _check_hs_ctx!(b)
    cur = length(b.stage_ring)
    cur >= min_slots && return b
    for _ in (cur + 1):min_slots
        slot = _hs_alloc_owned(b.proto)
        _unregister_qp_pack_ownership!(slot)
        push!(b.stage_ring, slot)
        push!(b.stage_events, CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING))
    end
    return b
end

function Base.push!(b::HostStagedBasis{T, S}, blk::KrylovKit.Block{T}) where {T, S}
    _check_hs_ctx!(b)
    bs = length(blk)
    _ensure_hs_pool_slots!(b, 2 * bs + 2)
    for v in blk
        push!(b, v)
    end
    return b
end

function _hs_copy_owned_col(b::HostStagedBasis{T, S}, i::Int) where {T, S}
    _check_hs_ctx!(b)
    out = _hs_alloc_owned(b.proto)
    col_off = (i - 1) * b.n + 1
    _hs_h2d_async!(_hs_data(out), b.host_buf, col_off, b.n, b.scratch_event)
    CUDA.synchronize(b.scratch_event)
    return out
end

function Base.setindex!(b::HostStagedBasis{T, S}, v::T, i::Integer) where {T, S}
    _check_hs_ctx!(b)
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _hs_compatible(b.proto, v) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    col_off = (Int(i) - 1) * b.n + 1
    # Note: `_hs_d2h_async!` fences `compute_st -> copy_st` so any prior H2D read of column `i`
    # on `compute_st` completes before `copy_st` writes to column `i`.
    _hs_d2h_async!(b, col_off, _hs_data(v), b.n)
    return b
end

function Base.push!(b::HostStagedBasis{T, S}, v::T) where {T, S}
    _check_hs_ctx!(b)
    knew = b.k + 1
    knew <= b.maxdim || throw(ArgumentError("HostStagedBasis capacity maxdim = $(b.maxdim) exceeded (attempted push to index $knew)"))
    _hs_compatible(b.proto, v) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    col_off = (knew - 1) * b.n + 1
    _hs_d2h_async!(b, col_off, _hs_data(v), b.n)
    b.k = knew
    return b
end

function Base.pop!(b::HostStagedBasis)
    _check_hs_ctx!(b)
    b.k >= 1 || throw(ArgumentError("cannot pop! from an empty HostStagedBasis"))
    out = _hs_copy_owned_col(b, b.k)
    b.k -= 1
    return out
end

function Base.popfirst!(b::HostStagedBasis)
    _check_hs_ctx!(b)
    b.k >= 1 || throw(ArgumentError("cannot popfirst! from an empty HostStagedBasis"))
    out = _hs_copy_owned_col(b, 1)
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    if b.n > 0
        GC.@preserve b begin
            for j in 1:(b.k - 1)
                copyto!(view(b.host_mat, :, j), view(b.host_mat, :, j + 1))
            end
        end
    end
    b.k -= 1
    return out
end

function KrylovKit._dropfirst!(b::HostStagedBasis)
    _check_hs_ctx!(b)
    b.k >= 1 || throw(ArgumentError("cannot drop first from an empty HostStagedBasis"))
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    if b.n > 0
        GC.@preserve b begin
            for j in 1:(b.k - 1)
                copyto!(view(b.host_mat, :, j), view(b.host_mat, :, j + 1))
            end
        end
    end
    b.k -= 1
    return b
end

function Base.empty!(b::HostStagedBasis)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    b.k = 0
    return b
end

function Base.resize!(b::HostStagedBasis, k::Int)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    0 <= k <= b.k || throw(ArgumentError("HostStagedBasis resize! is shrink-only: requested $k with length $(b.k)"))
    b.k = k
    return b
end

function KrylovKit.truncate!(b::HostStagedBasis, k::Int)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    0 <= k <= b.k || throw(ArgumentError("HostStagedBasis truncate! requires 0 <= $k <= $(b.k)"))
    b.k = k
    return b
end

function KrylovKit.setscaled!(b::HostStagedBasis{T, S}, i::Int, x::T, α::Number) where {T, S}
    _check_hs_ctx!(b)
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _hs_compatible(b.proto, x) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    col_off = (i - 1) * b.n + 1
    if iszero(α)
        _sync_hs_d2h!(b)
        _sync_hs_reads!(b)
        b.n > 0 && GC.@preserve b fill!(view(b.host_mat, :, i), zero(S))
    else
        _hs_d2h_async!(b, col_off, _hs_data(x), b.n)
        a = convert(S, α)
        if !isone(a) && b.n > 0
            _sync_hs_d2h!(b)
            _sync_hs_reads!(b)
            GC.@preserve b rmul!(view(b.host_mat, :, i), a)
        end
    end
    return b
end

function KrylovKit.pushscaled!(b::HostStagedBasis{T, S}, r::T, α::Number) where {T, S}
    _check_hs_ctx!(b)
    knew = b.k + 1
    knew <= b.maxdim || throw(ArgumentError("HostStagedBasis capacity maxdim = $(b.maxdim) exceeded (attempted pushscaled! to index $knew)"))
    _hs_compatible(b.proto, r) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    col_off = (knew - 1) * b.n + 1
    if iszero(α)
        _sync_hs_d2h!(b)
        _sync_hs_reads!(b)
        b.n > 0 && GC.@preserve b fill!(view(b.host_mat, :, knew), zero(S))
    else
        _hs_d2h_async!(b, col_off, _hs_data(r), b.n)
        a = convert(S, α)
        if !isone(a) && b.n > 0
            _sync_hs_d2h!(b)
            _sync_hs_reads!(b)
            GC.@preserve b rmul!(view(b.host_mat, :, knew), a)
        end
    end
    b.k = knew
    return b
end

KrylovKit.pushscaled!!(b::HostStagedBasis, r, α::Number) = KrylovKit.pushscaled!(b, r, α)

# -----------------------------------------------------------------------------
# Float64-accumulated host inner product helper (for Float32/ComplexF32 accuracy)
# -----------------------------------------------------------------------------

@fastmath function _hs_dot_f64(
        q::AbstractVector{S}, x::AbstractVector{S}, w::Nothing
    ) where {S <: Real}
    acc = 0.0
    @inbounds @simd for i in eachindex(q, x)
        acc += Float64(q[i]) * Float64(x[i])
    end
    return acc
end

@fastmath function _hs_dot_f64(
        q::AbstractVector{S}, x::AbstractVector{S}, w::Vector{Float64}
    ) where {S <: Real}
    acc = 0.0
    @inbounds @simd for i in eachindex(q, x, w)
        acc += w[i] * (Float64(q[i]) * Float64(x[i]))
    end
    return acc
end

@fastmath function _hs_dot_f64(
        q::AbstractVector{Complex{R}}, x::AbstractVector{Complex{R}}, w::Nothing
    ) where {R <: Real}
    acc_re = 0.0
    acc_im = 0.0
    @inbounds @simd for i in eachindex(q, x)
        qr = Float64(real(q[i]))
        qi = Float64(imag(q[i]))
        xr = Float64(real(x[i]))
        xi = Float64(imag(x[i]))
        acc_re += qr * xr + qi * xi
        acc_im += qr * xi - qi * xr
    end
    return ComplexF64(acc_re, acc_im)
end

@fastmath function _hs_dot_f64(
        q::AbstractVector{Complex{R}}, x::AbstractVector{Complex{R}}, w::Vector{Float64}
    ) where {R <: Real}
    acc_re = 0.0
    acc_im = 0.0
    @inbounds @simd for i in eachindex(q, x, w)
        wi = w[i]
        qr = Float64(real(q[i]))
        qi = Float64(imag(q[i]))
        xr = Float64(real(x[i]))
        xi = Float64(imag(x[i]))
        acc_re += wi * (qr * xr + qi * xi)
        acc_im += wi * (qr * xi - qi * xr)
    end
    return ComplexF64(acc_re, acc_im)
end

# -----------------------------------------------------------------------------
# Overridable KrylovKit bulk kernels on HostStagedBasis
# -----------------------------------------------------------------------------

function KrylovKit.project!!(
        y::AbstractVector, b::HostStagedBasis{T, S}, x,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    ) where {T, S}
    _check_hs_ctx!(b)
    nr = length(r)
    length(y) == nr || throw(DimensionMismatch("length(y) = $(length(y)) != length(r) = $nr"))
    nr == 0 && return y
    if x isa T && _hs_compatible(b.proto, x)
        _sync_hs_d2h!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(x), b.n, b.scratch_event)
        xh = view(b.scratch_vec.data, 1:b.n)
        w = b.weights
        GC.@preserve b begin
            if (S === Float64 || S === ComplexF64) && w === nothing &&
                    eltype(y) === S && !(S <: Real && (α isa Complex || β isa Complex))
                Vr = view(b.host_mat, :, r)
                mul!(y, Vr', xh, convert(S, α), iszero(β) ? false : convert(S, β))
            else
                # Float64 accumulation for Float32/ComplexF32 (and weighted SU(2) metrics).
                @inbounds for j in 1:nr
                    qj = view(b.host_mat, :, r[j])
                    s = _hs_dot_f64(qj, xh, w)
                    val = α * s
                    y[j] = iszero(β) ? convert(eltype(y), val) : convert(eltype(y), β * y[j] + val)
                end
            end
        end
        return y
    end
    @inbounds for j in 1:nr
        s = VectorInterface.inner(b[r[j]], x)
        y[j] = iszero(β) ? α * s : β * y[j] + α * s
    end
    return y
end

function KrylovKit.unproject!!(
        y, b::HostStagedBasis{T, S}, x::AbstractVector,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    ) where {T, S}
    _check_hs_ctx!(b)
    nr = length(r)
    length(x) == nr || throw(DimensionMismatch("length(x) = $(length(x)) != length(r) = $nr"))
    if nr == 0
        return iszero(β) ? VectorInterface.scale!!(y, false) :
            (β == 1 ? y : VectorInterface.scale!!(y, β))
    end
    if y isa T && _hs_compatible(b.proto, y) && eltype(x) === S &&
            !(S <: Real && (α isa Complex || β isa Complex))
        _sync_hs_d2h!(b)
        yh = view(b.scratch_vec.data, 1:b.n)
        if !iszero(β)
            _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(y), b.n, b.scratch_event)
        end
        GC.@preserve b begin
            Vr = view(b.host_mat, :, r)
            mul!(yh, Vr, x, convert(S, α), iszero(β) ? false : convert(S, β))
        end
        _hs_h2d_async!(_hs_data(y), b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.synchronize(b.scratch_event)
        return y
    end
    if iszero(β)
        y = VectorInterface.scale!!(y, false)
    elseif β != 1
        y = VectorInterface.scale!!(y, β)
    end
    @inbounds for (i, ri) in enumerate(r)
        y = VectorInterface.add!!(y, b[ri], α * x[i])
    end
    return y
end

function KrylovKit.rank1update!(
        b::HostStagedBasis{T, S}, y, x::AbstractVector,
        α::Number = true, β::Number = true, r = Base.OneTo(length(b))
    ) where {T, S}
    _check_hs_ctx!(b)
    nr = length(r)
    length(x) == nr || throw(DimensionMismatch("length(x) = $(length(x)) != length(r) = $nr"))
    nr == 0 && return b
    if y isa T && _hs_compatible(b.proto, y) && eltype(x) === S &&
            !(S <: Real && (α isa Complex || β isa Complex))
        _sync_hs_d2h!(b)
        _sync_hs_reads!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(y), b.n, b.scratch_event)
        yh = view(b.scratch_vec.data, 1:b.n)
        GC.@preserve b begin
            Vr = view(b.host_mat, :, r)
            mul!(Vr, reshape(yh, :, 1), x', convert(S, α), iszero(β) ? false : convert(S, β))
        end
        return b
    end
    @inbounds for (i, ri) in enumerate(r)
        qi = b[ri]
        if β == 1
            b[ri] = VectorInterface.add!!(qi, y, α * conj(x[i]))
        elseif iszero(β)
            b[ri] = VectorInterface.scale!!(qi, y, α * conj(x[i]))
        else
            b[ri] = VectorInterface.add!!(qi, y, α * conj(x[i]), β)
        end
    end
    return b
end

# Row-blocked in-place basis transform: computes `V[:, 1:n] = V[:, 1:m] * U` using a bounded
# pageable scratch buffer (`<= _HS_TRANSFORM_SCRATCH_BYTES`), eliminating the second full
# pinned `(n, maxdim)` allocation.
function KrylovKit.basistransform!(b::HostStagedBasis{T, S}, U::AbstractMatrix) where {T, S}
    _check_hs_ctx!(b)
    m, n = size(U)
    m == b.k || throw(DimensionMismatch("size(U, 1) = $m != length(b) = $(b.k)"))
    n <= m || throw(DimensionMismatch("size(U, 2) = $n > size(U, 1) = $m"))
    (n == 0 || b.n == 0) && return b
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    tb = _ensure_hs_transform_buf!(b)
    U_S = (U isa Matrix{S} || (eltype(U) === S && U isa StridedMatrix)) ? U : Matrix{S}(U)
    nrows = b.n
    chunk_rows = clamp(div(length(tb), n), 1, nrows)
    hmat = b.host_mat
    GC.@preserve b tb begin
        tptr = pointer(tb)
        r0 = 1
        while r0 <= nrows
            r1 = min(r0 + chunk_rows - 1, nrows)
            nr = r1 - r0 + 1
            Vblk = view(hmat, r0:r1, 1:m)
            Wblk = unsafe_wrap(Array, tptr, (nr, n); own = false)
            mul!(Wblk, Vblk, U_S)
            @inbounds for j in 1:n
                copyto!(hmat, (j - 1) * nrows + r0, Wblk, (j - 1) * nr + 1, nr)
            end
            r0 = r1 + 1
        end
    end
    # Leave b.k == m unchanged (KrylovKit B-2 contract).
    return b
end

function LinearAlgebra.rmul!(b::HostStagedBasis{T, S}, G::KrylovKit.Givens) where {T, S}
    _check_hs_ctx!(b)
    @boundscheck (1 <= G.i1 <= b.k && 1 <= G.i2 <= b.k) || throw(BoundsError(b, (G.i1, G.i2)))
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    c = G.c
    s = G.s
    GC.@preserve b begin
        q1 = view(b.host_mat, :, G.i1)
        q2 = view(b.host_mat, :, G.i2)
        if S <: LinearAlgebra.BLAS.BlasFloat && G.i1 != G.i2 &&
                (c isa Real || iszero(imag(c))) &&
                (S <: Complex || (s isa Real || iszero(imag(s))))
            # Match KrylovKit's Givens convention:
            #   q1' = c * q1 - conj(s) * q2,  q2' = s * q1 + c * q2
            # BLAS.rot! computes x' = c*x + s_arg*y, y' = -conj(s_arg)*x + c*y,
            # so pass s_arg = -conj(s).
            c_r = convert(real(S), real(c))
            s_arg = convert(S, -conj(s))
            LinearAlgebra.BLAS.rot!(b.n, q1, 1, q2, 1, c_r, s_arg)
        else
            cs = conj(s)
            @inbounds @simd for i in 1:b.n
                a = q1[i]
                bv = q2[i]
                q1[i] = c * a - cs * bv
                q2[i] = s * a + c * bv
            end
        end
    end
    return b
end

@inline function _hs_norm_f64(vh::AbstractVector{S}, w::Union{Nothing, Vector{Float64}})::Float64 where {S}
    return sqrt(max(0.0, real(_hs_dot_f64(vh, vh, w))))
end

# Host-side MGS orthogonalization: BLAS `dotc`/`axpy!` for Float64/ComplexF64 Euclidean metrics,
# Float64-accumulated loop for Float32/ComplexF32 and weighted SU(2) metrics.
function _hs_mgs_pass!(
        vh::AbstractVector{S}, b::HostStagedBasis{T, S}, x::AbstractVector, accumulate::Bool
    ) where {T, S}
    k = b.k
    k == 0 && return x
    w = b.weights
    GC.@preserve b begin
        if (S === Float64 || S === ComplexF64) && w === nothing
            @inbounds for j in 1:k
                qj = view(b.host_mat, :, j)
                s = dot(qj, vh) # dispatches to BLAS.dotc / BLAS.dot
                LinearAlgebra.BLAS.axpy!(-s, qj, vh)
                x[j] = accumulate ? convert(eltype(x), x[j] + s) : convert(eltype(x), s)
            end
        else
            @inbounds for j in 1:k
                qj = view(b.host_mat, :, j)
                s_f64 = _hs_dot_f64(qj, vh, w)
                s = convert(S, s_f64)
                neg_s = -s
                @simd for i in 1:b.n
                    vh[i] += neg_s * qj[i]
                end
                x[j] = accumulate ? convert(eltype(x), x[j] + s_f64) : convert(eltype(x), s_f64)
            end
        end
    end
    return x
end

# Host-side CGS orthogonalization: multi-threaded BLAS-2 `gemv` for Float64/ComplexF64 Euclidean
# metrics; Float64-accumulated projections + BLAS-2 `gemv` update (or scalar fallback) otherwise.
function _hs_cgs_pass!(
        vh::AbstractVector{S}, b::HostStagedBasis{T, S}, s::AbstractVector
    ) where {T, S}
    k = b.k
    k == 0 && return s
    w = b.weights
    GC.@preserve b begin
        Vr = view(b.host_mat, :, 1:k)
        if (S === Float64 || S === ComplexF64) && w === nothing &&
                eltype(s) === S && s isa StridedVector{S}
            mul!(s, Vr', vh)
            mul!(vh, Vr, s, -one(S), one(S))
        else
            @inbounds for j in 1:k
                qj = view(b.host_mat, :, j)
                s[j] = convert(eltype(s), _hs_dot_f64(qj, vh, w))
            end
            if eltype(s) === S && s isa StridedVector{S} && S <: LinearAlgebra.BLAS.BlasFloat
                mul!(vh, Vr, s, -one(S), one(S))
            else
                @inbounds for j in 1:k
                    qj = view(b.host_mat, :, j)
                    neg_s = -convert(S, s[j])
                    @simd for i in 1:b.n
                        vh[i] += neg_s * qj[i]
                    end
                end
            end
        end
    end
    return s
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ClassicalGramSchmidt
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        if x isa StridedVector{S} && !(x isa CuArray)
            _hs_cgs_pass!(vh, b, x)
        else
            s = view(b.hbuf, 1:k)
            _hs_cgs_pass!(vh, b, s)
            copyto!(x, s)
        end
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.synchronize(b.scratch_event)
        return (v, x)
    end
    s = similar(x)
    s = KrylovKit.project!!(s, b, v)
    v = KrylovKit.unproject!!(v, b, s, -one(S), one(S))
    copyto!(x, s)
    return (v, x)
end

function KrylovKit.reorthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ClassicalGramSchmidt
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        s = view(b.hbuf, 1:k)
        _hs_cgs_pass!(vh, b, s)
        if !(x isa CuArray)
            @inbounds for j in 1:k
                x[j] += s[j]
            end
        else
            x .+= s
        end
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.synchronize(b.scratch_event)
        return (v, x)
    end
    s = similar(x)
    s = KrylovKit.project!!(s, b, v)
    v = KrylovKit.unproject!!(v, b, s, -one(S), one(S))
    x .+= s
    return (v, x)
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ClassicalGramSchmidt2
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        # Fuse both BLAS-2 CGS passes into a single D2H + H2D round-trip.
        _sync_hs_d2h!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        s = view(b.hbuf, 1:k)
        if x isa StridedVector{S} && !(x isa CuArray)
            _hs_cgs_pass!(vh, b, x)
            _hs_cgs_pass!(vh, b, s)
            @inbounds for j in 1:k
                x[j] += s[j]
            end
        else
            _hs_cgs_pass!(vh, b, s)
            copyto!(x, s)
            _hs_cgs_pass!(vh, b, s)
            x .+= s
        end
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.synchronize(b.scratch_event)
        return (v, x)
    end
    (v, x) = KrylovKit.orthogonalize!!(v, b, x, KrylovKit.ClassicalGramSchmidt())
    return KrylovKit.reorthogonalize!!(v, b, x, KrylovKit.ClassicalGramSchmidt())
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, alg::KrylovKit.ClassicalGramSchmidtIR
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        # Fuse iterative reorthogonalization into a single D2H + H2D round-trip.
        _sync_hs_d2h!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        w = b.weights
        s = view(b.hbuf, 1:k)
        nold = _hs_norm_f64(vh, w)
        if x isa StridedVector{S} && !(x isa CuArray)
            _hs_cgs_pass!(vh, b, x)
        else
            _hs_cgs_pass!(vh, b, s)
            copyto!(x, s)
        end
        nnew = _hs_norm_f64(vh, w)
        tol = eps(one(real(S)))
        while tol < nnew < alg.η * nold
            nold = nnew
            _hs_cgs_pass!(vh, b, s)
            if !(x isa CuArray)
                @inbounds for j in 1:k
                    x[j] += s[j]
                end
            else
                x .+= s
            end
            nnew = _hs_norm_f64(vh, w)
        end
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.synchronize(b.scratch_event)
        return (v, x)
    end
    nold = norm(v)
    (v, x) = KrylovKit.orthogonalize!!(v, b, x, KrylovKit.ClassicalGramSchmidt())
    nnew = norm(v)
    while eps(one(nnew)) < nnew < alg.η * nold
        nold = nnew
        (v, x) = KrylovKit.reorthogonalize!!(v, b, x, KrylovKit.ClassicalGramSchmidt())
        nnew = norm(v)
    end
    return (v, x)
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ModifiedGramSchmidt
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        _hs_mgs_pass!(vh, b, x, false)
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.synchronize(b.scratch_event)
        return (v, x)
    end
    for (i, q) in enumerate(b)
        s = VectorInterface.inner(q, v)
        v = VectorInterface.add!!(v, q, -s)
        x[i] = s
    end
    return (v, x)
end

function KrylovKit.reorthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ModifiedGramSchmidt
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        _hs_mgs_pass!(vh, b, x, true)
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.synchronize(b.scratch_event)
        return (v, x)
    end
    for (i, q) in enumerate(b)
        s = VectorInterface.inner(q, v)
        v = VectorInterface.add!!(v, q, -s)
        x[i] += s
    end
    return (v, x)
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ModifiedGramSchmidt2
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        # Fuse both passes into a single D2H + H2D round-trip.
        # For unweighted Float64/ComplexF64 BLAS types, use multi-threaded BLAS-2 gemv CGS2
        # (2.5x less host memory traffic than two sequential MGS passes; orthogonality-equivalent
        # at O(eps), not bit-identical to KrylovKit MGS2). HostStagedBasis is opt-in so CPU
        # default paths are unaffected. Otherwise retain Float64-accumulated MGS2.
        _sync_hs_d2h!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        if (S === Float64 || S === ComplexF64) && b.weights === nothing &&
                x isa StridedVector{S} && !(x isa CuArray)
            s = view(b.hbuf, 1:k)
            _hs_cgs_pass!(vh, b, x)
            _hs_cgs_pass!(vh, b, s)
            @inbounds for j in 1:k
                x[j] += s[j]
            end
        else
            _hs_mgs_pass!(vh, b, x, false)
            _hs_mgs_pass!(vh, b, x, true)
        end
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.synchronize(b.scratch_event)
        return (v, x)
    end
    (v, x) = KrylovKit.orthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
    return KrylovKit.reorthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, alg::KrylovKit.ModifiedGramSchmidtIR
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        # Fuse iterative reorthogonalization into a single D2H + H2D round-trip.
        _sync_hs_d2h!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        w = b.weights
        nold = _hs_norm_f64(vh, w)
        _hs_mgs_pass!(vh, b, x, false)
        nnew = _hs_norm_f64(vh, w)
        tol = eps(one(real(S)))
        while tol < nnew < alg.η * nold
            nold = nnew
            _hs_mgs_pass!(vh, b, x, true)
            nnew = _hs_norm_f64(vh, w)
        end
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.synchronize(b.scratch_event)
        return (v, x)
    end
    nold = norm(v)
    (v, x) = KrylovKit.orthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
    nnew = norm(v)
    while eps(one(nnew)) < nnew < alg.η * nold
        nold = nnew
        (v, x) = KrylovKit.reorthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
        nnew = norm(v)
    end
    return (v, x)
end
