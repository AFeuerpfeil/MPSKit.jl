# -----------------------------------------------------------------------------
# Stream-Safe Cache, Scalar Table & Graph-Pinning Helpers for Grouped GEMM
# -----------------------------------------------------------------------------

const _GEMM_SMALL_MAX_DIM = 64
const _GEMM_TILE = 16
# Large-block shape groups (every block has `max(m, n, k) > _GEMM_SMALL_MAX_DIM`) with at most this many
# members are dispatched as direct per-block `cublasGemmEx` calls (`_GemmPlan.singles`), skipping the
# pointer-scratch patch kernel + `cublasGemmBatchedEx`; larger groups stay batched (`_GemmPlan.buckets`).
const _GEMM_DIRECT_MAX_COUNT = 2
const _GEMM_SUPPORTED_T = Union{Float32, ComplexF32, Float64, ComplexF64}
const _CuDenseTensor{T, S, N₁, N₂} = TensorMap{T, S, N₁, N₂, <:CuVector{T}}
const _CuAdjDenseTensor{T, S, N₁, N₂} = TensorKit.AdjointTensorMap{T, S, N₁, N₂, <:_CuDenseTensor}
const _CuGemmTensor = Union{_CuDenseTensor, _CuAdjDenseTensor}

@inline _cu_data(t::_CuDenseTensor) = t.data
@inline _cu_data(t::_CuAdjDenseTensor) = parent(t).data

struct GemmBlockDesc
    offA::Int64
    offB::Int64
    offC::Int64
    m::Int32
    n::Int32
    k::Int32
    lda::Int32
    ldb::Int32
    ldc::Int32
end
struct _GemmTileDesc
    desc_idx::Int32
    m0::Int32
    n0::Int32
end
struct _GemmBatchBucket
    m::Int32
    n::Int32
    k::Int32
    lda::Int32
    ldb::Int32
    ldc::Int32
    start_idx::Int
    count::Int
end

mutable struct _GemmPlan
    ctx::CUDA.CuContext
    supported::Bool
    small_descs::Union{Nothing, CuVector{GemmBlockDesc}}
    small_tiles::Union{Nothing, CuVector{_GemmTileDesc}}
    zero_descs::Union{Nothing, CuVector{GemmBlockDesc}}
    zero_max_tiles::Int
    large_descs::Union{Nothing, CuVector{GemmBlockDesc}}
    buckets::Vector{_GemmBatchBucket}
    singles::Vector{GemmBlockDesc}  # host-only direct `cublasGemmEx` blocks (exact `Int64` offsets)
    max_dim::Int
    pinned_for_graph::Bool
    pinned_streams::Union{Nothing, Vector{Tuple{UInt64, WeakRef}}}
    last_used::UInt64
end

mutable struct _GemmPtrScratch
    ctx::CUDA.CuContext
    ptrA::CuVector{UInt64}
    ptrB::CuVector{UInt64}
    ptrC::CuVector{UInt64}
    pinned_for_graph::Bool
    pinned_stream::Union{Nothing, WeakRef}
    last_used::UInt64
end

mutable struct _GemmScalarEntry
    ctx::CUDA.CuContext
    ref::Any
    pinned_for_graph::Bool
    pinned_streams::Union{Nothing, Vector{Tuple{UInt64, WeakRef}}}
    last_used::UInt64
end

const _MPSKIT_GEMM_LOCK = ReentrantLock()
const _MPSKIT_GEMM_LRU_TICK = Ref(UInt64(0))
@inline _next_gemm_tick_locked!()::UInt64 = (_MPSKIT_GEMM_LRU_TICK[] += UInt64(1))
const _MPSKIT_GEMM_CACHE = Dict{Any, _GemmPlan}()
const _MPSKIT_GEMM_CACHE_CAP = 4096
const _MPSKIT_GEMM_PTR_SCRATCH = Dict{Tuple{UInt, UInt64}, _GemmPtrScratch}()
const _MPSKIT_GEMM_PTR_CAP = 256
const _MPSKIT_GEMM_SCALAR_REFS = Dict{Tuple{UInt, DataType, Any}, _GemmScalarEntry}()
const _MPSKIT_GEMM_SCALAR_CAP = 256
const _MPSKIT_GEMM_SCALAR_SEEDED = Set{Tuple{UInt, DataType}}()
const _GRAPH_PINNED_REFS = Dict{UInt, Tuple{CUDA.CuContext, Vector{Tuple{UInt64, Union{Nothing, WeakRef}, Any}}}}()
const _MPSKIT_ALLOC_STREAM_LOCK = ReentrantLock()
const _MPSKIT_ALLOC_STREAMS = Dict{UInt, Tuple{CUDA.CuContext, CUDA.CuStream}}()
const _MPSKIT_STREAM_ID_LOCK = ReentrantLock()
const _MPSKIT_STREAM_IDS = Dict{UInt, Tuple{WeakRef, UInt64}}()

@inline function _cuda_ctx()
    return isdefined(CUDA, :context) ? CUDA.context() : CUDA.current_context()
end
@inline _gemm_ctx_id(ctx::CUDA.CuContext)::UInt = UInt(Base.unsafe_convert(CUDA.CUDACore.CUcontext, ctx))
@inline _cuda_ctx_id()::UInt = _gemm_ctx_id(_cuda_ctx())
@inline function _cuda_ctx_isvalid(ctx::CUDA.CuContext)::Bool
    cc = CUDA.CUDACore
    return isdefined(cc, :isvalid) ? cc.isvalid(ctx) : true
end
@inline _is_gemm_capturing()::Bool = CUDA.CUDACore.is_capturing()

function _gemm_stream_id(st::CUDA.CuStream = CUDA.stream())::UInt64
    oid = objectid(st)
    cached = lock(_MPSKIT_STREAM_ID_LOCK) do
        entry = get(_MPSKIT_STREAM_IDS, oid, nothing)
        (entry !== nothing && entry[1].value === st) ? entry[2] : UInt64(0)
    end
    cached != UInt64(0) && return cached
    CUDA.CUDACore.isvalid(st) || return UInt64(0)
    # Never invoke cuStreamGetId during active capture (it invalidates CUDA stream capture).
    CUDA.CUDACore.is_capturing(st) && return UInt64(0)
    uid = isdefined(CUDA.CUDACore, :unique_id) ?
        UInt64(CUDA.CUDACore.unique_id(st)) :
        UInt64(Base.unsafe_convert(CUDA.CUDACore.CUstream, st))
    uid == UInt64(0) && return UInt64(0)
    lock(_MPSKIT_STREAM_ID_LOCK) do
        if length(_MPSKIT_STREAM_IDS) > 64
            filter!(p -> _is_stream_live(p.second[1]), _MPSKIT_STREAM_IDS)
        end
        _MPSKIT_STREAM_IDS[oid] = (WeakRef(st), uid)
    end
    return uid
end
@inline _cuda_stream_id()::UInt = UInt(_gemm_stream_id())

@inline _gemm_scalar(::Type{T}, x::Number) where {T} = convert(T, x)
@inline _gemm_scalar(::Type{T}, ::TensorOperations.One) where {T} = one(T)
@inline _gemm_scalar(::Type{T}, ::TensorOperations.Zero) where {T} = zero(T)
@inline _norm_gemm_scalar(val::T) where {T <: _GEMM_SUPPORTED_T} = val + zero(T)
@inline _gemm_device_id(data::CuArray)::Int = Int(CUDA.deviceid(CUDA.device(data)))
@inline _with_gemm_dev(f::F, did::Int) where {F} =
    Int(CUDA.deviceid(CUDA.device())) == did ? f() : CUDA.device!(f, did)
@inline _gemm_compute_type(::Type{T}) where {T <: Union{Float32, ComplexF32}} = CUDA.cuBLAS.CUBLAS_COMPUTE_32F
@inline _gemm_compute_type(::Type{T}) where {T <: Union{Float64, ComplexF64}} = CUDA.cuBLAS.CUBLAS_COMPUTE_64F
@inline _is_common_gemm_scalar(v) = iszero(v) || v == one(v) || v == convert(typeof(v), -1)

@inline _raw_cu_ptr(a::CuArray{T}) where {T} = convert(CuPtr{T}, a.data[].mem) + a.offset
@inline _raw_cu_ptr(r::CUDA.CUDACore.CuRefValue{T}) where {T} = convert(CuPtr{T}, r.buf.mem)
@inline _raw_cu_ptr(x) = x

@inline function _drain_retired_streams!()::Nothing
    CUDA.functional() && !_is_gemm_capturing() && isdefined(CUDA.CUDACore, :drain_retired) && CUDA.CUDACore.drain_retired()
    return nothing
end

@inline _is_stream_live(wr::Union{Nothing, WeakRef})::Bool =
    wr === nothing || ((s = wr.value) isa CUDA.CuStream && CUDA.CUDACore.isvalid(s))

@inline function _is_stream_entry_live_other(
        entry_sid::UInt64,
        wr::Union{Nothing, WeakRef},
        sid::UInt64,
        stream::Union{Nothing, CUDA.CuStream} = nothing,
    )::Bool
    _is_stream_live(wr) || return false
    (sid != UInt64(0) && entry_sid == sid) && return false
    (stream !== nothing && wr !== nothing && wr.value === stream) && return false
    return true
end

@inline function _is_entry_pinned(e::_GemmPtrScratch)::Bool
    e.pinned_for_graph || return false
    _is_stream_live(e.pinned_stream) && return true
    e.pinned_for_graph = false
    e.pinned_stream = nothing
    return false
end

function _is_entry_pinned(e::Union{_GemmPlan, _GemmScalarEntry})::Bool
    e.pinned_for_graph || return false
    ws = e.pinned_streams
    ws === nothing && return true
    any(p -> _is_stream_live(p[2]), ws) && return true
    e.pinned_for_graph = false
    e.pinned_streams = nothing
    return false
end

function _pin_shared_entry_locked!(e::Union{_GemmPlan, _GemmScalarEntry}, st::CUDA.CuStream, sid::UInt64)::Nothing
    e.pinned_for_graph = true
    ws = e.pinned_streams
    if ws === nothing
        e.pinned_streams = Tuple{UInt64, WeakRef}[(sid, WeakRef(st))]
        return nothing
    end
    filter!(p -> _is_stream_live(p[2]), ws)
    any(p -> (sid != UInt64(0) && p[1] == sid) || p[2].value === st, ws) || push!(ws, (sid, WeakRef(st)))
    return nothing
end

function _unpin_shared_entry_stream_locked!(
        e::Union{_GemmPlan, _GemmScalarEntry},
        sid::UInt64,
        stream::Union{Nothing, CUDA.CuStream} = nothing,
    )::Nothing
    (e.pinned_for_graph && e.pinned_streams !== nothing) || return nothing
    ws = e.pinned_streams
    filter!(p -> _is_stream_entry_live_other(p[1], p[2], sid, stream), ws)
    if isempty(ws)
        e.pinned_for_graph = false
        e.pinned_streams = nothing
    end
    return nothing
end

function _get_alloc_stream(ctx::CUDA.CuContext)::CUDA.CuStream
    cid = _gemm_ctx_id(ctx)
    return lock(_MPSKIT_ALLOC_STREAM_LOCK) do
        entry = get(_MPSKIT_ALLOC_STREAMS, cid, nothing)
        if entry !== nothing && entry[1] == ctx &&
                CUDA.CUDACore.isvalid(entry[1]) && CUDA.CUDACore.isvalid(entry[2])
            return entry[2]
        end
        filter!(p -> CUDA.CUDACore.isvalid(p.second[1]) && CUDA.CUDACore.isvalid(p.second[2]), _MPSKIT_ALLOC_STREAMS)
        s = _cuda_ctx() == ctx ?
            CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING) :
            CUDA.CUDACore.context!(() -> CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING), ctx)
        _MPSKIT_ALLOC_STREAMS[cid] = (ctx, s)
        return s
    end
end

function _alloc_on_helper_stream(f::F, ctx::CUDA.CuContext = _cuda_ctx()) where {F}
    hs = _get_alloc_stream(ctx)
    res = CUDA.stream() == hs ? f() : CUDA.stream!(f, hs)
    CUDA.synchronize(hs)
    return res
end

@inline function _upload_uncached(vec::Vector{X})::CuVector{X} where {X}
    cu = CuVector{X}(undef, length(vec))
    isempty(vec) || copyto!(cu, vec)
    return cu
end

function _pin_graph_ref_locked!(ctx::CUDA.CuContext, sid::UInt64, wr::Union{Nothing, WeakRef}, obj)::Nothing
    slot = get!(() -> (ctx, Tuple{UInt64, Union{Nothing, WeakRef}, Any}[]), _GRAPH_PINNED_REFS, _gemm_ctx_id(ctx))
    push!(slot[2], (sid, wr, obj))
    return nothing
end

function _ensure_gemm_scalars_seeded!(ctx::CUDA.CuContext, ::Type{T})::Nothing where {T <: _GEMM_SUPPORTED_T}
    cid = _gemm_ctx_id(ctx)
    lock(() -> (cid, T) in _MPSKIT_GEMM_SCALAR_SEEDED, _MPSKIT_GEMM_LOCK) && return nothing
    _is_gemm_capturing() && return nothing
    vals = (zero(T), one(T), convert(T, -1))
    refs = _alloc_on_helper_stream(() -> (CUDA.CuRef{T}(vals[1]), CUDA.CuRef{T}(vals[2]), CUDA.CuRef{T}(vals[3])), ctx)
    victims, dead_gr = lock(_MPSKIT_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        for i in 1:3
            k = (cid, T, vals[i])
            existing = get(_MPSKIT_GEMM_SCALAR_REFS, k, nothing)
            if existing === nothing || !CUDA.CUDACore.isvalid(existing.ctx)
                _MPSKIT_GEMM_SCALAR_REFS[k] = _GemmScalarEntry(ctx, refs[i], false, nothing, _next_gemm_tick_locked!())
            end
        end
        push!(_MPSKIT_GEMM_SCALAR_SEEDED, (cid, T))
        (_trim_gemm_scalars_locked!(_MPSKIT_GEMM_SCALAR_CAP), dgr)
    end
    _sync_and_free_gemm_victims!(; scalars = victims, graph_refs = dead_gr)
    return nothing
end

function _gemm_scalar_ref(ctx::CUDA.CuContext, ::Type{T}, val::T) where {T <: _GEMM_SUPPORTED_T}
    cid = _gemm_ctx_id(ctx)
    vnorm = _norm_gemm_scalar(val)
    key = (cid, T, vnorm)
    st = CUDA.stream()
    capturing = _is_gemm_capturing()
    sid = _gemm_stream_id(st)
    hit = lock(_MPSKIT_GEMM_LOCK) do
        e = get(_MPSKIT_GEMM_SCALAR_REFS, key, nothing)
        if e !== nothing && CUDA.CUDACore.isvalid(e.ctx)
            e.last_used = _next_gemm_tick_locked!()
            capturing && _pin_shared_entry_locked!(e, st, sid)
            return e.ref
        end
        return nothing
    end
    hit !== nothing && return hit
    capturing && throw(
        ErrorException(
            "MPSKit: GEMM scalar cache miss during CUDA stream capture for $T($vnorm) (warm up outside capture first)"
        )
    )
    _ensure_gemm_scalars_seeded!(ctx, T)
    hit2 = lock(_MPSKIT_GEMM_LOCK) do
        e = get(_MPSKIT_GEMM_SCALAR_REFS, key, nothing)
        if e !== nothing && CUDA.CUDACore.isvalid(e.ctx)
            e.last_used = _next_gemm_tick_locked!()
            return e.ref
        end
        return nothing
    end
    hit2 !== nothing && return hit2
    ref = _alloc_on_helper_stream(() -> CUDA.CuRef{T}(vnorm), ctx)
    res, victims, dead_gr = lock(_MPSKIT_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        existing = get(_MPSKIT_GEMM_SCALAR_REFS, key, nothing)
        if existing !== nothing && CUDA.CUDACore.isvalid(existing.ctx)
            existing.last_used = _next_gemm_tick_locked!()
            return (existing.ref, nothing, dgr)
        end
        ev = _trim_gemm_scalars_locked!(_MPSKIT_GEMM_SCALAR_CAP - 1)
        _MPSKIT_GEMM_SCALAR_REFS[key] = _GemmScalarEntry(ctx, ref, false, nothing, _next_gemm_tick_locked!())
        return (ref, ev, dgr)
    end
    _sync_and_free_gemm_victims!(; scalars = victims, graph_refs = dead_gr)
    return res
end

function _get_ptr_scratch(ctx::CUDA.CuContext, nl::Int)::_GemmPtrScratch
    st = CUDA.stream()
    sid = _gemm_stream_id(st)
    key = (_gemm_ctx_id(ctx), sid)
    capturing = _is_gemm_capturing()
    hit = lock(_MPSKIT_GEMM_LOCK) do
        ps = get(_MPSKIT_GEMM_PTR_SCRATCH, key, nothing)
        if ps !== nothing && CUDA.CUDACore.isvalid(ps.ctx) && length(ps.ptrA) >= nl
            ps.last_used = _next_gemm_tick_locked!()
            if capturing
                ps.pinned_for_graph = true
                ps.pinned_stream = WeakRef(st)
            elseif ps.pinned_stream !== nothing && !_is_stream_live(ps.pinned_stream)
                ps.pinned_for_graph = false
                ps.pinned_stream = nothing
            end
            return ps
        end
        return nothing
    end
    hit !== nothing && return hit
    capturing && throw(
        ErrorException(
            "MPSKit: GEMM pointer scratch miss during CUDA stream capture (needed $nl, warm up outside capture first)"
        )
    )
    _drain_retired_streams!()
    cap = max(64, nextpow(2, nl))
    pA, pB, pC = _alloc_on_helper_stream(
        () -> (CuVector{UInt64}(undef, cap), CuVector{UInt64}(undef, cap), CuVector{UInt64}(undef, cap)), ctx,
    )
    fresh = _GemmPtrScratch(ctx, pA, pB, pC, false, nothing, UInt64(0))
    res, replaced, evicted, discard, dead_gr = lock(_MPSKIT_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        existing = get(_MPSKIT_GEMM_PTR_SCRATCH, key, nothing)
        rep = nothing
        if existing !== nothing && CUDA.CUDACore.isvalid(existing.ctx)
            if length(existing.ptrA) >= nl
                existing.last_used = _next_gemm_tick_locked!()
                return (existing, nothing, nothing, fresh, dgr)
            end
            if _is_entry_pinned(existing)
                _pin_graph_ref_locked!(
                    existing.ctx, sid, existing.pinned_stream, (existing.ptrA, existing.ptrB, existing.ptrC),
                )
            else
                rep = existing
            end
        end
        ev = haskey(_MPSKIT_GEMM_PTR_SCRATCH, key) ? nothing :
            _evict_unpinned_to_cap_locked!(_MPSKIT_GEMM_PTR_SCRATCH, _MPSKIT_GEMM_PTR_CAP - 1, _GemmPtrScratch)
        fresh.last_used = _next_gemm_tick_locked!()
        _MPSKIT_GEMM_PTR_SCRATCH[key] = fresh
        return (fresh, rep, ev, nothing, dgr)
    end
    discard !== nothing && _free_ptr_scratch!(discard)
    if replaced !== nothing
        _with_valid_ctx(() -> CUDA.synchronize(st), replaced.ctx)
        _free_ptr_scratch!(replaced)
        dead_gr !== nothing && _sync_and_free_gemm_victims!(; graph_refs = dead_gr)
    else
        _sync_and_free_gemm_victims!(; ptrs = evicted, graph_refs = dead_gr)
    end
    return res
end

function _cache_gemm_plan!(key, plan::_GemmPlan)::_GemmPlan
    res, evicted, discard, dead_gr = lock(_MPSKIT_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        existing = get(_MPSKIT_GEMM_CACHE, key, nothing)
        if existing !== nothing && CUDA.CUDACore.isvalid(existing.ctx)
            existing.last_used = _next_gemm_tick_locked!()
            return (existing, nothing, plan, dgr)
        end
        ev = _evict_unpinned_to_cap_locked!(_MPSKIT_GEMM_CACHE, _MPSKIT_GEMM_CACHE_CAP - 1, _GemmPlan)
        plan.last_used = _next_gemm_tick_locked!()
        _MPSKIT_GEMM_CACHE[key] = plan
        return (plan, ev, nothing, dgr)
    end
    discard !== nothing && _free_gemm_plan!(discard)
    _sync_and_free_gemm_victims!(; plans = evicted, graph_refs = dead_gr)
    return res
end
