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
#   - `push!` / `setindex!` / `pushscaled!` / `setscaled!` = async D2H copy into pinned host
#     column on the shared non-blocking copy stream (`_get_host_env_copy_stream`), fenced by
#     `src_event` (compute -> copy) and `d2h_event` (copy -> compute), waiting on `d2h_event` on
#     the host only before CPU reads/writes `host_buf`. When the pushed vector's device data
#     pointer matches the vector most recently orthogonalized into `scratch_vec`
#     (`scratch_valid_src`), the column is populated directly on the host (scaling by `α` in
#     place with no D2H round-trip!) and the device copy is retained in `cached_col` so an
#     immediate `getindex(b, knew)` / `last(b)` reuses it without an extra H2D.
#   - `getindex` = returns a slot from the deterministic round-robin ring of `pool_slots` device
#     staging buffers (default `pool_slots = 2`). A vector returned by `getindex` stays valid
#     until `pool_slots - 1` subsequent `getindex` calls (each slot waits on its `CuEvent` before
#     reuse). `push!(b, blk::KrylovKit.Block)` automatically grows the ring to `>= 2 * length(blk) + 2`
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

# Test-only / diagnostic PCIe byte counters for HostStagedBasis (zero overhead when unused).
const _HS_TRACE_BYTES = Ref{Bool}(false)
const _HS_H2D_BYTES = Ref{Int}(0)
const _HS_D2H_BYTES = Ref{Int}(0)
const _HS_MGS2_FALLBACK_COUNT = Ref{Int}(0)
# Live host-memory counters for active `HostStagedBasis` instances (E2 MEMLOG `host_breakdown`).
const _HS_LIVE_PINNED_BYTES = Threads.Atomic{Int64}(Int64(0))
const _HS_LIVE_MMAP_BYTES = Threads.Atomic{Int64}(Int64(0))

@inline _host_staged_basis_bytes() = (;
    pinned_bytes = max(Int64(0), _HS_LIVE_PINNED_BYTES[]),
    mmap_bytes = max(Int64(0), _HS_LIVE_MMAP_BYTES[]),
)

function _reset_hs_counters!()
    _HS_H2D_BYTES[] = 0
    _HS_D2H_BYTES[] = 0
    _HS_MGS2_FALLBACK_COUNT[] = 0
    return nothing
end

mutable struct HostStagedBasis{T <: _HostStagedVec, S <: _GPUKrylovScalar} <: KrylovKit.Basis{T}
    const ctx::CUDA.CuContext
    const ctx_id::UInt
    const proto::T
    const n::Int
    const maxdim::Int
    k::Int
    const host_buf::Union{Nothing, _PinnedHostBuf{S}}       # `nothing` when disk-backed (mmap)
    mmap_storage::Union{Nothing, MPSKit.MmapStorage}         # non-`nothing` when disk-backed (mmap)
    const host_mat::Matrix{S}                                # (n, maxdim) view over `host_buf` or `mmap_storage`
    const weights::Union{Nothing, Vector{Float64}}           # dense host Float64 weights, or `nothing`
    const scratch_vec::_PinnedHostBuf{S}                     # length-n pinned host staging vector for D2H/H2D
    const stage_ring::Vector{T}                              # deterministic round-robin device staging ring
    const stage_events::Vector{CUDA.CuEvent}                 # per-slot H2D completion event
    stage_cursor::Int
    const d2h_event::CUDA.CuEvent                            # event guarding async D2H into `host_buf`
    const src_event::CUDA.CuEvent                            # compute-stream fence before copy stream reads source
    const scratch_event::CUDA.CuEvent                        # event guarding sync D2H/H2D on `scratch_vec`
    d2h_pending::Bool                                        # true while async D2H on copy stream may be in flight
    const pending_d2h_refs::Vector{Any}                      # GC roots for in-flight async D2H device sources
    transform_buf::Union{Nothing, Vector{S}}                 # lazy bounded pageable scratch for `basistransform!`
    const hbuf::Vector{S}                                    # length-`maxdim` host scratch for CGS2/MGS
    # Disk/orth options
    const disk::Bool
    const dir::String
    const orth::Symbol                                       # `:host` (default) or `:device`
    const chunk_bytes::Int                                   # device chunk size for `orth = :device` (0 -> 2v)
    dev_chunk_buf::Union{Nothing, CuVector{S}}               # lazy reusable GPU buffer for `orth = :device`
    dev_chunk_cols::Int                                      # column capacity of `dev_chunk_buf`
    # Scratch-cache & single-column device cache (eliminates redundant D2H in pushscaled! and H2D in getindex)
    scratch_valid_src::Any                                   # last device CuVector orthogonalized into `scratch_vec` (or `nothing`)
    scratch_valid_ptr::UInt                                  # pointer of `scratch_valid_src` at orthogonalize time
    cached_col_idx::Int                                      # basis column index mirrored in `cached_col_slot` (0 = none)
    cached_col_slot::Int                                     # `stage_ring` slot holding `cached_col_idx` (0 = none)
    const fallback::Bool
    released::Bool
    accounted_pinned_bytes::Int64
    accounted_mmap_bytes::Int64
end

@inline function _invalidate_hs_scratch!(b::HostStagedBasis)
    b.scratch_valid_src = nothing
    b.scratch_valid_ptr = UInt(0)
    return nothing
end

@inline function _invalidate_hs_col_cache!(b::HostStagedBasis)
    b.cached_col_idx = 0
    b.cached_col_slot = 0
    return nothing
end

@inline function _invalidate_hs_col_cache!(b::HostStagedBasis, i::Int)
    if b.cached_col_idx == i
        b.cached_col_idx = 0
        b.cached_col_slot = 0
    end
    return nothing
end

@inline function _hs_matches_scratch(b::HostStagedBasis, src_dev::CuVector)::Bool
    ref = b.scratch_valid_src
    ref === nothing && return false
    ref === src_dev || return false
    src_dev.data.freed && return false
    return UInt(pointer(src_dev)) == b.scratch_valid_ptr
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
    if b.disk
        # Disk-backed mode has no pinned `host_buf`: stage through pinned `scratch_vec` (1v)
        # and copy into the mmap column on host.
        _invalidate_hs_scratch!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, n, b.scratch_event)
        GC.@preserve b begin
            copyto!(b.host_mat, dst_off, b.scratch_vec.data, 1, n)
        end
        return nothing
    end
    if b.d2h_pending && CUDA.CUDACore.isdone(b.d2h_event)
        empty!(b.pending_d2h_refs)
        b.d2h_pending = false
    end
    compute_st = CUDA.stream()
    copy_st = _get_host_env_copy_stream(b.ctx, b.ctx_id)
    dst_buf = b.host_buf::_PinnedHostBuf{S}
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
    _HS_TRACE_BYTES[] && (_HS_D2H_BYTES[] += n * sizeof(S))
    push!(b.pending_d2h_refs, src_dev)
    b.d2h_pending = true
    return nothing
end

# Helper to H2D column `col_idx` (length `b.n`) into `dst_dev` supporting both pinned `host_buf`
# (`disk = false`) and mmap `host_mat` (`disk = true`, staged through `scratch_vec`).
function _hs_col_h2d_async!(
        b::HostStagedBasis{T, S}, dst_dev::CuVector{S}, col_idx::Int, ev::CUDA.CuEvent
    ) where {T, S}
    b.n == 0 && return nothing
    if b.disk
        _sync_hs_scratch!(b)
        _invalidate_hs_scratch!(b)
        GC.@preserve b begin
            copyto!(b.scratch_vec.data, 1, b.host_mat, (col_idx - 1) * b.n + 1, b.n)
        end
        _hs_h2d_async!(dst_dev, b.scratch_vec, 1, b.n, b.scratch_event)
        CUDA.record(ev, CUDA.stream())
        return nothing
    end
    col_off = (col_idx - 1) * b.n + 1
    _hs_h2d_async!(dst_dev, b.host_buf::_PinnedHostBuf{S}, col_off, b.n, ev)
    return nothing
end

@inline function _sync_hs_scratch!(b::HostStagedBasis)
    ev = b.scratch_event
    if _cuda_ctx_isvalid(b.ctx) && _cuda_ctx_isvalid(ev.ctx)
        CUDA.CUDACore.isdone(ev) || CUDA.synchronize(ev)
    end
    return nothing
end

# Async D2H of device vector `src` (length `n`) into pinned host destination `dst` (offset `dst_off`),
# recording and synchronizing `ev` before host reads `dst`.
# Note: waits on `ev` first so any deferred H2D reading `dst_buf` finishes before overwriting.
function _hs_d2h_sync!(
        dst_buf::_PinnedHostBuf{S}, dst_off::Int, src_dev::CuVector{S}, n::Int, ev::CUDA.CuEvent
    ) where {S}
    n == 0 && return nothing
    CUDA.CUDACore.isdone(ev) || CUDA.synchronize(ev)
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
    _HS_TRACE_BYTES[] && (_HS_D2H_BYTES[] += n * sizeof(S))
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
    _HS_TRACE_BYTES[] && (_HS_H2D_BYTES[] += n * sizeof(S))
    return nothing
end

# Write column `col_idx` directly from `b.scratch_vec` on host (scaled by `a`) and, when
# `src_dev` is provided, populate the next `stage_ring` slot via a device-to-device copy/scale
# (0 PCIe!) so an immediate `getindex(b, col_idx)` / `last(b)` hits the device cache without
# an extra H2D. Combined with the single D2H + H2D in `orthogonalize!!`, each GMRES/Arnoldi
# step transfers exactly 2v over PCIe (down from 4v).
function _hs_commit_from_scratch!(
        b::HostStagedBasis{T, S}, col_idx::Int, a::S;
        src_dev::Union{Nothing, CuVector{S}} = nothing,
    ) where {T, S}
    n = b.n
    if n > 0
        _sync_hs_d2h!(b)
        _sync_hs_reads!(b)
        vh = view(b.scratch_vec.data, 1:n)
        col = view(b.host_mat, :, col_idx)
        GC.@preserve b begin
            if isone(a)
                copyto!(col, vh)
            else
                mul!(col, vh, a)
            end
        end
        if src_dev !== nothing && !isempty(b.stage_ring)
            nslots = length(b.stage_ring)
            slot = mod1(b.stage_cursor + 1, nslots)
            b.stage_cursor = slot
            ev = b.stage_events[slot]
            CUDA.CUDACore.isdone(ev) || CUDA.synchronize(ev)
            dst_data = _hs_data(b.stage_ring[slot])
            # Device-side copy/scale on `CUDA.stream()` (strictly ordered after the async H2D
            # into `src_dev` and strictly before the next operator matvec on `CUDA.stream()`).
            if isone(a)
                copyto!(dst_data, src_dev)
            else
                dst_data .= a .* src_dev
            end
            CUDA.record(ev, CUDA.stream())
            b.cached_col_idx = col_idx
            b.cached_col_slot = slot
        else
            _invalidate_hs_col_cache!(b, col_idx)
        end
    else
        _invalidate_hs_col_cache!(b, col_idx)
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
    use_disk = spec.disk && MPSKit.REFCOUNTED_MMAP
    host_buf::Union{Nothing, _PinnedHostBuf{S}} = nothing
    mmap_storage::Union{Nothing, MPSKit.MmapStorage} = nothing
    local host_mat_concrete::Matrix{S}
    if use_disk
        MPSKit._warn_if_tmpfs(spec.dir)
        host_mat_concrete, mmap_storage = MPSKit._alloc_preallocated_mmap_matrix(S, n, maxdim, spec.dir)
    else
        total_elems = max(n * maxdim, 1)
        hb = _alloc_pinned_buf(S, total_elems)
        host_buf = hb
        # Use `unsafe_wrap` onto `hb.data` so `host_mat::Matrix{S}` is a concrete StridedMatrix
        # (GC lifetime pinned by `b.host_buf`).
        host_mat_concrete = unsafe_wrap(Array, pointer(hb.data), (n, maxdim); own = false)
    end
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
    acc_pinned = Int64(scratch_vec.nbytes) + (host_buf === nothing ? Int64(0) : Int64(host_buf.nbytes))
    acc_mmap = mmap_storage === nothing ? Int64(0) : Int64(length(mmap_storage))
    acc_pinned > 0 && Threads.atomic_add!(_HS_LIVE_PINNED_BYTES, acc_pinned)
    acc_mmap > 0 && Threads.atomic_add!(_HS_LIVE_MMAP_BYTES, acc_mmap)
    b = HostStagedBasis{T, S}(
        ctx, ctx_id, v, n, maxdim, 0,
        host_buf, mmap_storage, host_mat_concrete, weights, scratch_vec,
        stage_ring, stage_events, 0, d2h_event, src_event, scratch_event,
        false, Any[], nothing, hbuf,
        use_disk, spec.dir, spec.orth, spec.chunk_bytes, nothing, 0,
        nothing, UInt(0), 0, 0, spec.fallback, false,
        acc_pinned, acc_mmap,
    )
    finalizer(b) do basis
        ap = basis.accounted_pinned_bytes
        if ap > 0
            basis.accounted_pinned_bytes = Int64(0)
            Threads.atomic_sub!(_HS_LIVE_PINNED_BYTES, ap)
        end
        am = basis.accounted_mmap_bytes
        if am > 0
            basis.accounted_mmap_bytes = Int64(0)
            Threads.atomic_sub!(_HS_LIVE_MMAP_BYTES, am)
        end
        return nothing
    end
    return b
end

# Idempotent eager release of all pinned host memory, mmap backing, pageable scratch, device chunk
# buffer, and internal device staging ring owned by `b`. Never frees `b.proto` or caller vectors.
function _release_hoststaged!(b::HostStagedBasis)
    b.released && return nothing
    b.released = true
    ap = b.accounted_pinned_bytes
    if ap > 0
        b.accounted_pinned_bytes = Int64(0)
        Threads.atomic_sub!(_HS_LIVE_PINNED_BYTES, ap)
    end
    am = b.accounted_mmap_bytes
    if am > 0
        b.accounted_mmap_bytes = Int64(0)
        Threads.atomic_sub!(_HS_LIVE_MMAP_BYTES, am)
    end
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
            if b.dev_chunk_buf !== nothing
                CUDA.unsafe_free!(b.dev_chunk_buf)
            end
        end
        # Only free pinned host buffers after syncing events in a valid, non-capturing context;
        # under graph capture or an invalid context, leave them to GC.
        b.host_buf === nothing || _free_pinned_buf!(b.host_buf)
        _free_pinned_buf!(b.scratch_vec)
    end
    b.mmap_storage = nothing
    b.dev_chunk_buf = nothing
    b.dev_chunk_cols = 0
    empty!(b.pending_d2h_refs)
    b.d2h_pending = false
    empty!(b.stage_ring)
    empty!(b.stage_events)
    b.transform_buf = nothing
    empty!(b.hbuf)
    _invalidate_hs_scratch!(b)
    _invalidate_hs_col_cache!(b)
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
        if spec.fallback && (
                _is_host_env_alloc_err(err) ||
                (spec.disk && err isa Union{SystemError, Base.IOError})
            )
            label = spec.disk ? "mmap disk basis ($(spec.dir))" : "pinned host basis"
            @warn "HostStagedBasisSpec: failed to allocate $label ($(Base.format_bytes(nbytes))); falling back to OrthonormalBasis" exception = err _id = (:mpskit_host_staged_basis_fallback, spec.disk) maxlog = 1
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
        threshold = 0, pool_slots = length(b.stage_ring), fallback = b.fallback,
        disk = b.disk, dir = b.dir, orth = b.orth, chunk_bytes = b.chunk_bytes,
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
    idx = Int(i)
    # Reuse the single-column device cache populated by `_hs_commit_from_scratch!` when valid
    # (saves 1v H2D on `last(V)` right after `pushscaled!!` in Arnoldi/GMRES).
    if b.cached_col_idx == idx && b.cached_col_slot > 0
        slot = b.cached_col_slot
        # Leave `cached_col_slot` valid until that slot is overwritten by a later `getindex` or
        # mutation; advance `stage_cursor` only if this slot is the next slot to be recycled.
        if mod1(b.stage_cursor + 1, length(b.stage_ring)) == slot
            b.stage_cursor = slot
        end
        return b.stage_ring[slot]
    end
    nslots = length(b.stage_ring)
    slot = mod1(b.stage_cursor + 1, nslots)
    b.stage_cursor = slot
    if b.cached_col_slot == slot
        _invalidate_hs_col_cache!(b)
    end
    ev = b.stage_events[slot]
    CUDA.CUDACore.isdone(ev) || CUDA.synchronize(ev)
    dst = b.stage_ring[slot]
    # `_hs_d2h_async!` fences `d2h_event -> compute_st`, so H2D on `compute_st` is already
    # stream-ordered after any in-flight D2H write to `b.host_buf`.
    _hs_col_h2d_async!(b, _hs_data(dst), idx, ev)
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
    _sync_hs_scratch!(b)
    out = _hs_alloc_owned(b.proto)
    _hs_col_h2d_async!(b, _hs_data(out), i, b.scratch_event)
    CUDA.synchronize(b.scratch_event)
    return out
end

function Base.setindex!(b::HostStagedBasis{T, S}, v::T, i::Integer) where {T, S}
    _check_hs_ctx!(b)
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _hs_compatible(b.proto, v) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    idx = Int(i)
    src = _hs_data(v)
    _invalidate_hs_col_cache!(b, idx)
    _invalidate_hs_scratch!(b)
    col_off = (idx - 1) * b.n + 1
    # Note: `_hs_d2h_async!` fences `compute_st -> copy_st` so any prior H2D read of column `i`
    # on `compute_st` completes before `copy_st` writes to column `i`.
    _hs_d2h_async!(b, col_off, src, b.n)
    return b
end

function Base.push!(b::HostStagedBasis{T, S}, v::T) where {T, S}
    _check_hs_ctx!(b)
    knew = b.k + 1
    knew <= b.maxdim || throw(ArgumentError("HostStagedBasis capacity maxdim = $(b.maxdim) exceeded (attempted push to index $knew)"))
    _hs_compatible(b.proto, v) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    src = _hs_data(v)
    # Note: do NOT reuse `scratch_vec` in `push!` because callers may mutate `v` in-place on the
    # GPU (e.g. `orthogonalize!!(vj, b, c, orth); normalize!(vj); push!(b, vj)`).
    _invalidate_hs_col_cache!(b, knew)
    _invalidate_hs_scratch!(b)
    col_off = (knew - 1) * b.n + 1
    _hs_d2h_async!(b, col_off, src, b.n)
    b.k = knew
    return b
end

function Base.pop!(b::HostStagedBasis)
    _check_hs_ctx!(b)
    b.k >= 1 || throw(ArgumentError("cannot pop! from an empty HostStagedBasis"))
    out = _hs_copy_owned_col(b, b.k)
    _invalidate_hs_col_cache!(b, b.k)
    b.k -= 1
    return out
end

function Base.popfirst!(b::HostStagedBasis)
    _check_hs_ctx!(b)
    b.k >= 1 || throw(ArgumentError("cannot popfirst! from an empty HostStagedBasis"))
    out = _hs_copy_owned_col(b, 1)
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    _invalidate_hs_col_cache!(b)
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
    _invalidate_hs_col_cache!(b)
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
    _invalidate_hs_col_cache!(b)
    _invalidate_hs_scratch!(b)
    b.k = 0
    return b
end

function Base.resize!(b::HostStagedBasis, k::Int)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    0 <= k <= b.k || throw(ArgumentError("HostStagedBasis resize! is shrink-only: requested $k with length $(b.k)"))
    if b.cached_col_idx > k
        _invalidate_hs_col_cache!(b)
    end
    b.k = k
    return b
end

function KrylovKit.truncate!(b::HostStagedBasis, k::Int)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    0 <= k <= b.k || throw(ArgumentError("HostStagedBasis truncate! requires 0 <= $k <= $(b.k)"))
    if b.cached_col_idx > k
        _invalidate_hs_col_cache!(b)
    end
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
        _invalidate_hs_col_cache!(b, i)
        _invalidate_hs_scratch!(b)
        b.n > 0 && GC.@preserve b fill!(view(b.host_mat, :, i), zero(S))
    else
        a = convert(S, α)
        src = _hs_data(x)
        if _hs_matches_scratch(b, src)
            _hs_commit_from_scratch!(b, i, a; src_dev = nothing)
            _invalidate_hs_scratch!(b)
        else
            _invalidate_hs_col_cache!(b, i)
            _invalidate_hs_scratch!(b)
            _hs_d2h_async!(b, col_off, src, b.n)
            if !isone(a) && b.n > 0
                _sync_hs_d2h!(b)
                _sync_hs_reads!(b)
                GC.@preserve b rmul!(view(b.host_mat, :, i), a)
            end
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
        _invalidate_hs_col_cache!(b, knew)
        _invalidate_hs_scratch!(b)
        b.n > 0 && GC.@preserve b fill!(view(b.host_mat, :, knew), zero(S))
    else
        a = convert(S, α)
        src = _hs_data(r)
        if _hs_matches_scratch(b, src)
            # Fast path (GMRES/Arnoldi/Lanczos): `r` was just orthogonalized into `scratch_vec`!
            # Normalize directly on host into column `knew` (zero D2H, zero sync rmul! roundtrip)
            # and scale `r` on device into the staging ring cache (zero H2D) so the next `last(V)`
            # hits the device cache. Total: 1v D2H + 1v H2D = 2v/step.
            _hs_commit_from_scratch!(b, knew, a; src_dev = src)
            _invalidate_hs_scratch!(b)
        else
            _invalidate_hs_col_cache!(b, knew)
            _invalidate_hs_scratch!(b)
            _hs_d2h_async!(b, col_off, src, b.n)
            if !isone(a) && b.n > 0
                _sync_hs_d2h!(b)
                _sync_hs_reads!(b)
                GC.@preserve b rmul!(view(b.host_mat, :, knew), a)
            end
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
        _invalidate_hs_scratch!(b)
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
        _invalidate_hs_scratch!(b)
        yh = view(b.scratch_vec.data, 1:b.n)
        if !iszero(β)
            _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(y), b.n, b.scratch_event)
        else
            _sync_hs_scratch!(b)
        end
        GC.@preserve b begin
            Vr = view(b.host_mat, :, r)
            mul!(yh, Vr, x, convert(S, α), iszero(β) ? false : convert(S, β))
        end
        _hs_h2d_async!(_hs_data(y), b.scratch_vec, 1, b.n, b.scratch_event)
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
        _invalidate_hs_col_cache!(b)
        _invalidate_hs_scratch!(b)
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
    _invalidate_hs_col_cache!(b)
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
    _invalidate_hs_col_cache!(b, G.i1)
    _invalidate_hs_col_cache!(b, G.i2)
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

# Queue async H2D of orthogonalized `scratch_vec` -> `src_dev` on `CUDA.stream()` WITHOUT
# stalling the host immediately; records `scratch_event` (waited on lazily before any
# subsequent write to `scratch_vec` or release) and records `(src_dev, ptr)` so a following
# `pushscaled!!(b, v, 1/β)` commits directly on host + scales on device (2v total PCIe/step).
@inline function _finish_hs_orth!(b::HostStagedBasis, src_dev::CuVector)
    _hs_h2d_async!(src_dev, b.scratch_vec, 1, b.n, b.scratch_event)
    b.scratch_valid_src = src_dev
    b.scratch_valid_ptr = UInt(pointer(src_dev))
    return nothing
end

# Accumulate host pass-1 + pass-2 coefficients into a possibly-GPU / non-Strided `x` without
# scalar indexing or GPU/CPU mixed broadcast errors.
function _hs_write_cgs2_coeffs!(x::AbstractVector, s1::AbstractVector{S}, s2::AbstractVector{S}) where {S}
    k = length(s1)
    if x isa CuArray
        acc = Vector{S}(undef, k)
        @inbounds for j in 1:k
            acc[j] = s1[j] + s2[j]
        end
        copyto!(x, acc)
    else
        @inbounds for j in 1:k
            x[j] = convert(eltype(x), s1[j] + s2[j])
        end
    end
    return x
end

function _hs_accum_coeffs!(x::AbstractVector, s::AbstractVector)
    if x isa CuArray
        acc = Vector{eltype(x)}(undef, length(s))
        copyto!(acc, x)
        @inbounds for j in eachindex(acc, s)
            acc[j] += convert(eltype(x), s[j])
        end
        copyto!(x, acc)
    else
        @inbounds for j in eachindex(x, s)
            x[j] += s[j]
        end
    end
    return x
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

# Ensure reusable device chunk buffer exists for `orth = :device` (default size: `2v`).
function _ensure_hs_dev_chunk!(b::HostStagedBasis{T, S}) where {T, S}
    if b.dev_chunk_buf === nothing
        vbytes = max(b.n * sizeof(S), 1)
        cbytes = b.chunk_bytes > 0 ? b.chunk_bytes : 2 * vbytes
        cols = max(1, div(cbytes, vbytes))
        cols = min(cols, max(b.maxdim, 1))
        b.dev_chunk_buf = CUDA.CuVector{S}(undef, max(b.n * cols, 1))
        b.dev_chunk_cols = cols
    end
    return b.dev_chunk_buf::CuVector{S}, b.dev_chunk_cols
end

# Device-chunked CGS pass (`orth = :device`): streams `V[:, c0:c1]` H2D into the reusable GPU
# chunk buffer (`chunk_bytes`, default `2v`) and runs cuBLAS gemv on device. Rarely faster than
# `orth = :host` unless PCIe >= host DRAM-mmap bandwidth.
function _hs_cgs_pass_device!(
        src_dev::CuVector{S}, b::HostStagedBasis{T, S}, s::AbstractVector{S}
    ) where {T, S}
    k = b.k
    k == 0 && return s
    cbuf, ccols = _ensure_hs_dev_chunk!(b)
    n = b.n
    s_dev = CUDA.CuVector{S}(undef, ccols)
    try
        c0 = 1
        while c0 <= k
            c1 = min(c0 + ccols - 1, k)
            nc = c1 - c0 + 1
            GC.@preserve b begin
                copyto!(cbuf, 1, b.host_mat, (c0 - 1) * n + 1, n * nc)
            end
            _HS_TRACE_BYTES[] && (_HS_H2D_BYTES[] += n * nc * sizeof(S))
            Vc = unsafe_wrap(CuArray, pointer(cbuf), (n, nc))
            sc = view(s_dev, 1:nc)
            mul!(sc, Vc', src_dev)
            mul!(src_dev, Vc, sc, -one(S), one(S))
            copyto!(s, c0, Array(sc), 1, nc)
            c0 = c1 + 1
        end
    finally
        CUDA.unsafe_free!(s_dev)
    end
    return s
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
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        if x isa StridedVector{S} && !(x isa CuArray)
            _hs_cgs_pass!(vh, b, x)
        else
            s = view(b.hbuf, 1:k)
            _hs_cgs_pass!(vh, b, s)
            copyto!(x, s)
        end
        _finish_hs_orth!(b, src_dev)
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
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        s = view(b.hbuf, 1:k)
        _hs_cgs_pass!(vh, b, s)
        _hs_accum_coeffs!(x, s)
        _finish_hs_orth!(b, src_dev)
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
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        if b.disk && b.orth === :device && b.weights === nothing && (S === Float64 || S === ComplexF64)
            s = view(b.hbuf, 1:k)
            s1 = Vector{S}(undef, k)
            _hs_cgs_pass_device!(src_dev, b, s)
            copyto!(s1, s)
            _hs_cgs_pass_device!(src_dev, b, s)
            _hs_write_cgs2_coeffs!(x, s1, s)
            # Populate `scratch_vec` so `pushscaled!` commits directly on host without an extra D2H.
            _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
            b.scratch_valid_src = src_dev
            b.scratch_valid_ptr = UInt(pointer(src_dev))
            return (v, x)
        end
        # Fuse both BLAS-2 CGS passes into a single D2H + H2D round-trip.
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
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
            s1 = Vector{S}(s)
            _hs_cgs_pass!(vh, b, s)
            _hs_write_cgs2_coeffs!(x, s1, s)
        end
        _finish_hs_orth!(b, src_dev)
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
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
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
            _hs_accum_coeffs!(x, s)
            nnew = _hs_norm_f64(vh, w)
        end
        _finish_hs_orth!(b, src_dev)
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
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        _hs_mgs_pass!(vh, b, x, false)
        _finish_hs_orth!(b, src_dev)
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
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        _hs_mgs_pass!(vh, b, x, true)
        _finish_hs_orth!(b, src_dev)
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
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        if b.disk && b.orth === :device && b.weights === nothing && (S === Float64 || S === ComplexF64)
            s = view(b.hbuf, 1:k)
            s1 = Vector{S}(undef, k)
            _hs_cgs_pass_device!(src_dev, b, s)
            copyto!(s1, s)
            _hs_cgs_pass_device!(src_dev, b, s)
            _hs_write_cgs2_coeffs!(x, s1, s)
            _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
            b.scratch_valid_src = src_dev
            b.scratch_valid_ptr = UInt(pointer(src_dev))
            return (v, x)
        end
        # Fuse both passes into a single D2H + H2D round-trip.
        # For unweighted Float64/ComplexF64 BLAS types, always use multi-threaded BLAS-2 gemv CGS2
        # (including when `x isa CuArray` or non-StridedVector, mirroring the CGS2 path) — 2.5x
        # less host memory traffic than two sequential MGS passes; orthogonality-equivalent at
        # O(eps), not bit-identical to KrylovKit MGS2. HostStagedBasis is opt-in so CPU default
        # paths are unaffected. Otherwise retain Float64-accumulated MGS2.
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        if (S === Float64 || S === ComplexF64) && b.weights === nothing
            s = view(b.hbuf, 1:k)
            if x isa StridedVector{S} && !(x isa CuArray)
                _hs_cgs_pass!(vh, b, x)
                _hs_cgs_pass!(vh, b, s)
                @inbounds for j in 1:k
                    x[j] += s[j]
                end
            else
                _hs_cgs_pass!(vh, b, s)
                s1 = Vector{S}(s)
                _hs_cgs_pass!(vh, b, s)
                _hs_write_cgs2_coeffs!(x, s1, s)
            end
        else
            _HS_MGS2_FALLBACK_COUNT[] += 1
            _hs_mgs_pass!(vh, b, x, false)
            _hs_mgs_pass!(vh, b, x, true)
        end
        _finish_hs_orth!(b, src_dev)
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
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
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
        _finish_hs_orth!(b, src_dev)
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
