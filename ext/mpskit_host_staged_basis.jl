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
#   - `push!` / `setindex!` = D2H copy into pinned host column (with `GC.@preserve` + `CuEvent`
#     wait before reusing pinned host memory; single-stream rule, no CUDA graph capture).
#   - `getindex` = H2D copy into a deterministic round-robin ring of `pool_slots` device staging
#     buffers (default `pool_slots = 8`). A vector returned by `getindex` stays valid until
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
    const d2h_event::CUDA.CuEvent                   # event guarding `scratch_vec` / `host_buf`
    buf_host::Union{Nothing, _PinnedHostBuf{S}}     # lazy pinned (n, maxdim) scratch for `basistransform!`
    buf_mat::Union{Nothing, Matrix{S}}
    const hbuf::Vector{S}                           # length-`maxdim` host scratch for CGS2/MGS
    const fallback::Bool
end

function _check_hs_ctx!(b::HostStagedBasis)
    _cuda_ctx_isvalid(b.ctx) || throw(ErrorException("HostStagedBasis CUDA context is no longer valid"))
    _cuda_ctx_id() == b.ctx_id || throw(ErrorException("HostStagedBasis used on a different CUDA context than it was created on"))
    _is_gemm_capturing() && throw(ErrorException("HostStagedBasis cannot be used inside CUDA graph capture"))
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
    hbuf = Vector{S}(undef, maxdim)
    return HostStagedBasis{T, S}(
        ctx, ctx_id, v, n, maxdim, 0,
        host_buf, host_mat_concrete, weights, scratch_vec,
        stage_ring, stage_events, 0, d2h_event,
        nothing, nothing, hbuf, spec.fallback,
    )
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
    CUDA.synchronize(b.d2h_event)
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
        CUDA.synchronize(ev)
    end
    return nothing
end

# Lazy pinned (n, maxdim) buffer for `basistransform!`.
function _ensure_hs_buf!(b::HostStagedBasis{T, S}) where {T, S}
    if b.buf_mat === nothing
        bh = _alloc_pinned_buf(S, max(b.n * b.maxdim, 1))
        bm = unsafe_wrap(Array, pointer(bh.data), (b.n, b.maxdim); own = false)
        b.buf_host = bh
        b.buf_mat = bm
    end
    return b.buf_mat::Matrix{S}
end

# -----------------------------------------------------------------------------
# Required Basis{T} primitives (§4.1) & I/O-avoidance hooks (§4.4)
# -----------------------------------------------------------------------------

Base.length(b::HostStagedBasis) = b.k
Base.sizehint!(b::HostStagedBasis, ::Int) = b

# Deterministic round-robin staging ring: a vector returned by `getindex` stays valid until
# `length(b.stage_ring) - 1` subsequent `getindex` calls; the `length(b.stage_ring)`-th call
# waits on that slot's `CuEvent` before overwriting it.
function Base.getindex(b::HostStagedBasis{T, S}, i::Integer) where {T, S}
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _check_hs_ctx!(b)
    nslots = length(b.stage_ring)
    slot = mod1(b.stage_cursor + 1, nslots)
    b.stage_cursor = slot
    ev = b.stage_events[slot]
    CUDA.synchronize(ev)
    col_off = (Int(i) - 1) * b.n + 1
    dst = b.stage_ring[slot]
    _hs_h2d_async!(_hs_data(dst), b.host_buf, col_off, b.n, ev)
    return dst
end

# Grow the device staging ring to at least `min_slots` buffers (used by block solvers so
# `BlockLanczos` holding `X` and `Xprev` = `2 * bs` live vectors never aliases a ring slot).
function _ensure_hs_pool_slots!(b::HostStagedBasis{T}, min_slots::Int) where {T}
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
    _hs_h2d_async!(_hs_data(out), b.host_buf, col_off, b.n, b.d2h_event)
    CUDA.synchronize(b.d2h_event)
    return out
end

function Base.setindex!(b::HostStagedBasis{T, S}, v::T, i::Integer) where {T, S}
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _check_hs_ctx!(b)
    _hs_compatible(b.proto, v) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    _sync_hs_reads!(b)
    col_off = (Int(i) - 1) * b.n + 1
    _hs_d2h_sync!(b.host_buf, col_off, _hs_data(v), b.n, b.d2h_event)
    return b
end

function Base.push!(b::HostStagedBasis{T, S}, v::T) where {T, S}
    knew = b.k + 1
    knew <= b.maxdim || throw(ArgumentError("HostStagedBasis capacity maxdim = $(b.maxdim) exceeded (attempted push to index $knew)"))
    _check_hs_ctx!(b)
    _hs_compatible(b.proto, v) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    col_off = (knew - 1) * b.n + 1
    _hs_d2h_sync!(b.host_buf, col_off, _hs_data(v), b.n, b.d2h_event)
    b.k = knew
    return b
end

function Base.pop!(b::HostStagedBasis)
    b.k >= 1 || throw(ArgumentError("cannot pop! from an empty HostStagedBasis"))
    out = _hs_copy_owned_col(b, b.k)
    b.k -= 1
    return out
end

function Base.popfirst!(b::HostStagedBasis)
    b.k >= 1 || throw(ArgumentError("cannot popfirst! from an empty HostStagedBasis"))
    out = _hs_copy_owned_col(b, 1)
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
    b.k >= 1 || throw(ArgumentError("cannot drop first from an empty HostStagedBasis"))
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

Base.empty!(b::HostStagedBasis) = (b.k = 0; return b)

function Base.resize!(b::HostStagedBasis, k::Int)
    0 <= k <= b.k || throw(ArgumentError("HostStagedBasis resize! is shrink-only: requested $k with length $(b.k)"))
    b.k = k
    return b
end

function KrylovKit.truncate!(b::HostStagedBasis, k::Int)
    0 <= k <= b.k || throw(ArgumentError("HostStagedBasis truncate! requires 0 <= $k <= $(b.k)"))
    b.k = k
    return b
end

function KrylovKit.setscaled!(b::HostStagedBasis{T, S}, i::Int, x::T, α::Number) where {T, S}
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _check_hs_ctx!(b)
    _hs_compatible(b.proto, x) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    _sync_hs_reads!(b)
    col_off = (i - 1) * b.n + 1
    if iszero(α)
        b.n > 0 && GC.@preserve b fill!(view(b.host_mat, :, i), zero(S))
    else
        _hs_d2h_sync!(b.host_buf, col_off, _hs_data(x), b.n, b.d2h_event)
        a = convert(S, α)
        if !isone(a) && b.n > 0
            GC.@preserve b rmul!(view(b.host_mat, :, i), a)
        end
    end
    return b
end

function KrylovKit.pushscaled!(b::HostStagedBasis{T, S}, r::T, α::Number) where {T, S}
    knew = b.k + 1
    knew <= b.maxdim || throw(ArgumentError("HostStagedBasis capacity maxdim = $(b.maxdim) exceeded (attempted pushscaled! to index $knew)"))
    _check_hs_ctx!(b)
    _hs_compatible(b.proto, r) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    col_off = (knew - 1) * b.n + 1
    if iszero(α)
        b.n > 0 && GC.@preserve b fill!(view(b.host_mat, :, knew), zero(S))
    else
        _hs_d2h_sync!(b.host_buf, col_off, _hs_data(r), b.n, b.d2h_event)
        a = convert(S, α)
        if !isone(a) && b.n > 0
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
    nr = length(r)
    length(y) == nr || throw(DimensionMismatch("length(y) = $(length(y)) != length(r) = $nr"))
    nr == 0 && return y
    _check_hs_ctx!(b)
    if x isa T && _hs_compatible(b.proto, x)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(x), b.n, b.d2h_event)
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
    nr = length(r)
    length(x) == nr || throw(DimensionMismatch("length(x) = $(length(x)) != length(r) = $nr"))
    if nr == 0
        return iszero(β) ? VectorInterface.scale!!(y, false) :
            (β == 1 ? y : VectorInterface.scale!!(y, β))
    end
    _check_hs_ctx!(b)
    if y isa T && _hs_compatible(b.proto, y) && eltype(x) === S &&
            !(S <: Real && (α isa Complex || β isa Complex))
        yh = view(b.scratch_vec.data, 1:b.n)
        if !iszero(β)
            _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(y), b.n, b.d2h_event)
        end
        GC.@preserve b begin
            Vr = view(b.host_mat, :, r)
            mul!(yh, Vr, x, convert(S, α), iszero(β) ? false : convert(S, β))
        end
        _hs_h2d_async!(_hs_data(y), b.scratch_vec, 1, b.n, b.d2h_event)
        CUDA.synchronize(b.d2h_event)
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
    nr = length(r)
    length(x) == nr || throw(DimensionMismatch("length(x) = $(length(x)) != length(r) = $nr"))
    nr == 0 && return b
    _check_hs_ctx!(b)
    if y isa T && _hs_compatible(b.proto, y) && eltype(x) === S &&
            !(S <: Real && (α isa Complex || β isa Complex))
        _sync_hs_reads!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(y), b.n, b.d2h_event)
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

function KrylovKit.basistransform!(b::HostStagedBasis{T, S}, U::AbstractMatrix) where {T, S}
    m, n = size(U)
    m == b.k || throw(DimensionMismatch("size(U, 1) = $m != length(b) = $(b.k)"))
    n <= m || throw(DimensionMismatch("size(U, 2) = $n > size(U, 1) = $m"))
    n == 0 && return b
    _check_hs_ctx!(b)
    _sync_hs_reads!(b)
    bm = _ensure_hs_buf!(b)
    U_S = eltype(U) === S ? U : convert(Matrix{S}, U)
    GC.@preserve b begin
        Vsrc = view(b.host_mat, :, 1:m)
        Bdst = view(bm, :, 1:n)
        mul!(Bdst, Vsrc, U_S)
        copyto!(view(b.host_mat, :, 1:n), Bdst)
    end
    # Leave b.k == m unchanged (KrylovKit B-2 contract).
    return b
end

function LinearAlgebra.rmul!(b::HostStagedBasis{T, S}, G::KrylovKit.Givens) where {T, S}
    @boundscheck (1 <= G.i1 <= b.k && 1 <= G.i2 <= b.k) || throw(BoundsError(b, (G.i1, G.i2)))
    _check_hs_ctx!(b)
    _sync_hs_reads!(b)
    c = G.c
    s = G.s
    cs = conj(s)
    GC.@preserve b begin
        q1 = view(b.host_mat, :, G.i1)
        q2 = view(b.host_mat, :, G.i2)
        @inbounds @simd for i in 1:b.n
            a = q1[i]
            bv = q2[i]
            q1[i] = c * a - cs * bv
            q2[i] = s * a + c * bv
        end
    end
    return b
end

# Host-side MGS / CGS orthogonalization with Float64 inner-product accumulation (single D2H + H2D).
function _hs_mgs_pass!(
        vh::AbstractVector{S}, b::HostStagedBasis{T, S}, x::AbstractVector, accumulate::Bool
    ) where {T, S}
    k = b.k
    k == 0 && return x
    w = b.weights
    GC.@preserve b begin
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
    return x
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ModifiedGramSchmidt
    ) where {T, S}
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    _check_hs_ctx!(b)
    if _hs_compatible(b.proto, v)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.d2h_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        _hs_mgs_pass!(vh, b, x, false)
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.d2h_event)
        CUDA.synchronize(b.d2h_event)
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
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    _check_hs_ctx!(b)
    if _hs_compatible(b.proto, v)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.d2h_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        _hs_mgs_pass!(vh, b, x, true)
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.d2h_event)
        CUDA.synchronize(b.d2h_event)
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
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    _check_hs_ctx!(b)
    if _hs_compatible(b.proto, v)
        # Fuse both MGS passes into a single D2H + H2D round-trip!
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(v), b.n, b.d2h_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        _hs_mgs_pass!(vh, b, x, false)
        _hs_mgs_pass!(vh, b, x, true)
        _hs_h2d_async!(_hs_data(v), b.scratch_vec, 1, b.n, b.d2h_event)
        CUDA.synchronize(b.d2h_event)
        return (v, x)
    end
    (v, x) = KrylovKit.orthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
    return KrylovKit.reorthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
end
