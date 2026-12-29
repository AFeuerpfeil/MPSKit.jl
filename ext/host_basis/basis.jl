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
# E19 host-tier performance counters (always on; `time_ns()` cost is negligible next to
# multi-GB host sweeps). Atomic so concurrent bases update without data races.
# Reset by `_reset_hs_counters!`, read by `_hs_perf_snapshot`.
const _HS_GIVENS_NS = Threads.Atomic{UInt64}(UInt64(0))   # wall time in fused Givens flushes
const _HS_GIVENS_ROTS = Threads.Atomic{Int}(0)            # number of Givens rotations applied
const _HS_GIVENS_FLUSHES = Threads.Atomic{Int}(0)         # number of fused flushes (≈ GMRES restarts)
const _HS_ORTH_NS = Threads.Atomic{UInt64}(UInt64(0))     # wall time in host CGS/MGS/project/unproject/transform
const _HS_H2D_BYTES = Threads.Atomic{Int}(0)
const _HS_D2H_BYTES = Threads.Atomic{Int}(0)
const _HS_MGS2_FALLBACK_COUNT = Threads.Atomic{Int}(0)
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
    _HS_GIVENS_NS[] = UInt64(0)
    _HS_GIVENS_ROTS[] = 0
    _HS_GIVENS_FLUSHES[] = 0
    _HS_ORTH_NS[] = UInt64(0)
    return nothing
end

"""
    _hs_perf_snapshot() -> NamedTuple

Host-tier timing split since the last `_reset_hs_counters!`: Givens (`givens_s`, `givens_rots`,
`givens_flushes`) and orthogonalisation / basis transforms (`orth_s`), plus PCIe byte counters
(`h2d_bytes`, `d2h_bytes`, only populated while `_HS_TRACE_BYTES[]`).
"""
function _hs_perf_snapshot()
    return (;
        givens_s = _HS_GIVENS_NS[] / 1.0e9, givens_rots = _HS_GIVENS_ROTS[],
        givens_flushes = _HS_GIVENS_FLUSHES[], orth_s = _HS_ORTH_NS[] / 1.0e9,
        h2d_bytes = _HS_H2D_BYTES[], d2h_bytes = _HS_D2H_BYTES[],
    )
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
    # E19: queued Givens rotations `(i1, i2, c, s)` (`c` real, stored as `S`) applied lazily in
    # one fused, row-blocked, multi-threaded sweep by `_flush_hs_givens!` before any other access.
    const pending_rot::Vector{Tuple{Int, Int, S, S}}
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
    _cu_is_freed(src_dev) && return false
    return UInt(pointer(src_dev)) == b.scratch_valid_ptr
end

function _check_hs_ctx_noflush!(b::HostStagedBasis)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    _cuda_ctx_isvalid(b.ctx) || throw(ErrorException("HostStagedBasis CUDA context is no longer valid"))
    _cuda_ctx_id() == b.ctx_id || throw(ErrorException("HostStagedBasis used on a different CUDA context than it was created on"))
    _is_gemm_capturing() && throw(ErrorException("HostStagedBasis cannot be used inside CUDA graph capture"))
    return nothing
end

# Context check + flush of lazily queued Givens rotations: every public entry point except
# `rmul!(b, ::Givens)` goes through this, so queued rotations are always applied before the
# basis is read, written, resized or copied.
function _check_hs_ctx!(b::HostStagedBasis)
    _check_hs_ctx_noflush!(b)
    isempty(b.pending_rot) || _flush_hs_givens!(b)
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
        CUDA.isdone(ev) || CUDA.synchronize(ev)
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
    if b.d2h_pending && CUDA.isdone(b.d2h_event)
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
    _HS_TRACE_BYTES[] && Threads.atomic_add!(_HS_D2H_BYTES, n * sizeof(S))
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
        CUDA.isdone(ev) || CUDA.synchronize(ev)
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
    CUDA.isdone(ev) || CUDA.synchronize(ev)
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
    _HS_TRACE_BYTES[] && Threads.atomic_add!(_HS_D2H_BYTES, n * sizeof(S))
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
    _HS_TRACE_BYTES[] && Threads.atomic_add!(_HS_H2D_BYTES, n * sizeof(S))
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
            CUDA.isdone(ev) || CUDA.synchronize(ev)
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
        acc_pinned, acc_mmap, Tuple{Int, Int, S, S}[],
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
                CUDA.isdone(b.d2h_event) || CUDA.synchronize(b.d2h_event)
            end
            if _cuda_ctx_isvalid(b.scratch_event.ctx)
                CUDA.isdone(b.scratch_event) || CUDA.synchronize(b.scratch_event)
            end
            for ev in b.stage_events
                if _cuda_ctx_isvalid(ev.ctx)
                    CUDA.isdone(ev) || CUDA.synchronize(ev)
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
        CUDA.isdone(ev) || CUDA.synchronize(ev)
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

