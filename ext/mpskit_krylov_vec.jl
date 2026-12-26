# GPUKrylovVec & GPUKrylovOperator: 1-launch Float64-accumulated inner/norm for KrylovKit.
# Eliminates per-sector serial cuBLAS calls and N_sectors D2H syncs on SU2Irrep and prevents
# Float32 Krylov accumulation loss on Trivial / U1Irrep / SU2Irrep.

const _KRYLOV_WEIGHTS_MAX = 256
const _KRYLOV_REDUCE_MAX_BLOCKS = 256
const _KRYLOV_REDUCE_BUF_LEN = 2 * _KRYLOV_REDUCE_MAX_BLOCKS
const _KRYLOV_REDUCE_MAX_KEYS = 64
const _KRYLOV_REDUCE_MAX_PER_KEY = 4

const _KrylovBlockWeights = Tuple{CuVector{Int64, CUDA.DeviceMemory}, CuVector{Float64, CUDA.DeviceMemory}}

mutable struct _KrylovWeightsEntry
    const weights::Union{Nothing, _KrylovBlockWeights}
    last_used::Int
end

const _KRYLOV_WEIGHTS_CACHE = Dict{Tuple{UInt, Any}, _KrylovWeightsEntry}()
const _KRYLOV_WEIGHTS_TICK = Ref(0)
const _KRYLOV_WEIGHTS_LOCK = ReentrantLock()

mutable struct _KrylovReduceScratch
    const ctx::CUDA.CuContext
    const dev::CuVector{Float64, CUDA.DeviceMemory}
    const host_buf::_PinnedHostBuf{Float64}
    const host::Vector{Float64}
    dev_meta::Union{Nothing, CuVector{UInt64, CUDA.DeviceMemory}}
    host_meta_buf::Union{Nothing, _PinnedHostBuf{UInt64}}
    host_meta::Union{Nothing, Vector{UInt64}}
end

const _KRYLOV_REDUCE_POOL = Dict{Tuple{UInt, UInt}, Vector{_KrylovReduceScratch}}()
const _KRYLOV_REDUCE_LOCK = ReentrantLock()

function _krylov_weights_lookup(key)
    return @lock _KRYLOV_WEIGHTS_LOCK begin
        entry = get(_KRYLOV_WEIGHTS_CACHE, key, nothing)
        if !isnothing(entry)
            _KRYLOV_WEIGHTS_TICK[] += 1
            entry.last_used = _KRYLOV_WEIGHTS_TICK[]
            (true, entry.weights)
        else
            (false, nothing)
        end
    end
end

function _krylov_weights_upload(ends_host::Vector{Int64}, weights_host::Vector{Float64})::_KrylovBlockWeights
    # Allocate and synchronize on default_stream() so short-lived capture streams cannot dangle.
    if isdefined(CUDA, :is_capturing) && CUDA.is_capturing()
        return (
            CuVector{Int64, CUDA.DeviceMemory}(ends_host),
            CuVector{Float64, CUDA.DeviceMemory}(weights_host),
        )
    end
    return CUDA.stream!(CUDA.default_stream()) do
        d_ends = CuVector{Int64, CUDA.DeviceMemory}(undef, length(ends_host))
        d_weights = CuVector{Float64, CUDA.DeviceMemory}(undef, length(weights_host))
        copyto!(d_ends, ends_host)
        copyto!(d_weights, weights_host)
        CUDA.synchronize(CUDA.default_stream())
        (d_ends, d_weights)
    end
end

function _krylov_weights_store!(key, w::Union{Nothing, _KrylovBlockWeights})
    return @lock _KRYLOV_WEIGHTS_LOCK begin
        existing = get(_KRYLOV_WEIGHTS_CACHE, key, nothing)
        if !isnothing(existing)
            _KRYLOV_WEIGHTS_TICK[] += 1
            existing.last_used = _KRYLOV_WEIGHTS_TICK[]
            return existing.weights
        end
        if length(_KRYLOV_WEIGHTS_CACHE) >= _KRYLOV_WEIGHTS_MAX
            oldest_key = nothing
            oldest_tick = typemax(Int)
            for (k, v) in _KRYLOV_WEIGHTS_CACHE
                if v.last_used < oldest_tick
                    oldest_tick = v.last_used
                    oldest_key = k
                end
            end
            # Drop reference for GC finalization rather than unsafe_free! so active vectors stay valid.
            isnothing(oldest_key) || pop!(_KRYLOV_WEIGHTS_CACHE, oldest_key)
        end
        _KRYLOV_WEIGHTS_TICK[] += 1
        _KRYLOV_WEIGHTS_CACHE[key] = _KrylovWeightsEntry(w, _KRYLOV_WEIGHTS_TICK[])
        w
    end
end

function _krylov_weights_for(t::TensorMap)
    TensorKit.FusionStyle(TensorKit.sectortype(t)) isa TensorKit.UniqueFusion && return nothing
    ctx_id = _cuda_ctx_id()
    sp = TensorKit.space(t)
    key = (ctx_id, sp)
    hit, cached = _krylov_weights_lookup(key)
    hit && return cached

    n = length(t.data)
    n == 0 && return nothing
    raw_blocks = Tuple{Int64, Int64, Float64}[]
    for (c, (_, r)) in pairs(TensorKit.blockstructure(sp))
        isempty(r) && continue
        push!(raw_blocks, (Int64(first(r)), Int64(last(r)), Float64(TensorKit.dim(c))))
    end
    isempty(raw_blocks) && return nothing
    if length(raw_blocks) > 1 && !issorted(raw_blocks; by = first)
        sort!(raw_blocks; by = first)
    end
    all_one = all(b -> b[3] == 1.0, raw_blocks)

    w = if all_one
        nothing
    else
        ends_host = Int64[]
        weights_host = Float64[]
        sizehint!(ends_host, length(raw_blocks))
        sizehint!(weights_host, length(raw_blocks))
        prev_end = Int64(0)
        for (r_first, r_last, dim_w) in raw_blocks
            if r_first > prev_end + Int64(1)
                push!(ends_host, r_first - Int64(1))
                push!(weights_host, 0.0)
            end
            if !isempty(weights_host) && weights_host[end] == dim_w
                ends_host[end] = r_last
            else
                push!(ends_host, r_last)
                push!(weights_host, dim_w)
            end
            prev_end = r_last
        end
        if prev_end < Int64(n)
            push!(ends_host, Int64(n))
            push!(weights_host, 0.0)
        end
        _krylov_weights_upload(ends_host, weights_host)
    end
    return _krylov_weights_store!(key, w)
end

function _free_reduce_scratch!(sc::_KrylovReduceScratch; sync::Bool = false)::Nothing
    if sync
        _sync_context!(sc.ctx) || return nothing
    end
    _free_pinned_buf!(sc.host_buf)
    isnothing(sc.host_meta_buf) || _free_pinned_buf!(sc.host_meta_buf)
    if _cuda_ctx_isvalid(sc.ctx)
        _with_valid_ctx(sc.ctx) do
            _safe_unsafe_free!(sc.dev)
            isnothing(sc.dev_meta) || _safe_unsafe_free!(sc.dev_meta)
        end
    end
    return nothing
end

function _checkout_reduce_scratch()
    key = (_cuda_ctx_id(), _cuda_stream_id())
    sc = @lock _KRYLOV_REDUCE_LOCK begin
        stack = get(_KRYLOV_REDUCE_POOL, key, nothing)
        picked = nothing
        if !isnothing(stack)
            while !isempty(stack)
                cand = pop!(stack)
                if _cuda_ctx_isvalid(cand.ctx) && !cand.host_buf.freed &&
                        (isnothing(cand.host_meta_buf) || !cand.host_meta_buf.freed)
                    picked = cand
                    break
                end
            end
            isempty(stack) && delete!(_KRYLOV_REDUCE_POOL, key)
        end
        picked
    end
    if isnothing(sc)
        ctx = _cuda_ctx()
        dev = CuVector{Float64, CUDA.DeviceMemory}(undef, _KRYLOV_REDUCE_BUF_LEN)
        host_buf = _alloc_pinned_buf(Float64, _KRYLOV_REDUCE_BUF_LEN)
        sc = _KrylovReduceScratch(ctx, dev, host_buf, host_buf.data, nothing, nothing, nothing)
    end
    return key, sc
end

function _checkin_reduce_scratch!(key::Tuple{UInt, UInt}, sc::_KrylovReduceScratch)
    capturing = _is_gemm_capturing()
    if key[1] != _cuda_ctx_id() || sc.host_buf.freed || !_cuda_ctx_isvalid(sc.ctx)
        capturing && return nothing
        _free_reduce_scratch!(sc; sync = !capturing)
        return nothing
    end
    evicted = nothing
    stored = @lock _KRYLOV_REDUCE_LOCK begin
        stack = get(_KRYLOV_REDUCE_POOL, key, nothing)
        if isnothing(stack)
            if !capturing && length(_KRYLOV_REDUCE_POOL) >= _KRYLOV_REDUCE_MAX_KEYS
                _, evicted = pop!(_KRYLOV_REDUCE_POOL)
            end
            _KRYLOV_REDUCE_POOL[key] = _KrylovReduceScratch[sc]
            true
        elseif length(stack) < _KRYLOV_REDUCE_MAX_PER_KEY
            push!(stack, sc)
            true
        else
            false
        end
    end
    if !capturing
        if !isnothing(evicted) && !isempty(evicted)
            ctxs = CUDA.CuContext[]
            _collect_valid_ctxs!(ctxs, evicted)
            synced = CUDA.CuContext[]
            for ctx in ctxs
                _sync_context!(ctx) && push!(synced, ctx)
            end
            for e in evicted
                if !CUDA.CUDACore.isvalid(e.ctx) || any(c -> c == e.ctx, synced)
                    _free_reduce_scratch!(e)
                end
            end
        end
        stored || _free_reduce_scratch!(sc; sync = !capturing)
    end
    return nothing
end

@inline function MPSKit._device_free_vram_bytes(::Type{<:CuArray})
    CUDA.functional() || return nothing
    try
        return Int(isdefined(CUDA, :free_memory) ? CUDA.free_memory() : CUDA.available_memory())
    catch
        return nothing
    end
end

function _reclaim_krylov_weights_cache!()::Nothing
    @lock _KRYLOV_WEIGHTS_LOCK begin
        empty!(_KRYLOV_WEIGHTS_CACHE)
        _KRYLOV_WEIGHTS_TICK[] = 0
    end
    return nothing
end

function _reclaim_reduce_scratch!()::Nothing
    _reclaim_krylov_weights_cache!()
    _reclaim_bond_meta_cache!()
    CUDA.functional() && _is_gemm_capturing() && return nothing
    entries = @lock _KRYLOV_REDUCE_LOCK begin
        out = Tuple{Tuple{UInt, UInt}, _KrylovReduceScratch}[]
        for (k, stack) in _KRYLOV_REDUCE_POOL
            for sc in stack
                push!(out, (k, sc))
            end
        end
        empty!(_KRYLOV_REDUCE_POOL)
        out
    end
    isempty(entries) && return nothing
    ctxs = CUDA.CuContext[]
    for (_, sc) in entries
        ctx = sc.ctx
        CUDA.CUDACore.isvalid(ctx) && !any(c -> c == ctx, ctxs) && push!(ctxs, ctx)
    end
    synced = CUDA.CuContext[]
    for ctx in ctxs
        _sync_context!(ctx) && push!(synced, ctx)
    end
    for (k, sc) in entries
        if !CUDA.CUDACore.isvalid(sc.ctx) || any(c -> c == sc.ctx, synced)
            _free_reduce_scratch!(sc)
        else
            @lock _KRYLOV_REDUCE_LOCK push!(get!(_KRYLOV_REDUCE_POOL, k, _KrylovReduceScratch[]), sc)
        end
    end
    return nothing
end

@inline _f64_abs2(v::Real) = Float64(v) * Float64(v)
@inline _f64_abs2(v::Complex) = Float64(real(v)) * Float64(real(v)) + Float64(imag(v)) * Float64(imag(v))

@inline _f64_dot_re(x::Real, y::Real) = Float64(x) * Float64(y)
@inline _f64_dot_re(x::Real, y::Complex) = Float64(x) * Float64(real(y))
@inline _f64_dot_re(x::Complex, y::Real) = Float64(real(x)) * Float64(y)
@inline _f64_dot_re(x::Complex, y::Complex) = Float64(real(x)) * Float64(real(y)) + Float64(imag(x)) * Float64(imag(y))

@inline _f64_dot_im(x::Real, y::Real) = 0.0
@inline _f64_dot_im(x::Real, y::Complex) = Float64(x) * Float64(imag(y))
@inline _f64_dot_im(x::Complex, y::Real) = -Float64(imag(x)) * Float64(y)
@inline _f64_dot_im(x::Complex, y::Complex) = Float64(real(x)) * Float64(imag(y)) - Float64(imag(x)) * Float64(real(y))

@inline _f64_mul_re(a::Real, b::Real) = Float64(a) * Float64(b)
@inline _f64_mul_re(a::Real, b::Complex) = Float64(a) * Float64(real(b))
@inline _f64_mul_re(a::Complex, b::Real) = Float64(real(a)) * Float64(b)
@inline _f64_mul_re(a::Complex, b::Complex) = Float64(real(a)) * Float64(real(b)) - Float64(imag(a)) * Float64(imag(b))

@inline _f64_mul_im(a::Real, b::Real) = 0.0
@inline _f64_mul_im(a::Real, b::Complex) = Float64(a) * Float64(imag(b))
@inline _f64_mul_im(a::Complex, b::Real) = Float64(imag(a)) * Float64(b)
@inline _f64_mul_im(a::Complex, b::Complex) = Float64(real(a)) * Float64(imag(b)) + Float64(imag(a)) * Float64(real(b))

@inline function _warp_sum_f64(val::Float64)
    offset = UInt32(1)
    while offset < UInt32(32)
        val += CUDA.shfl_down_sync(0xffffffff, val, offset)
        offset <<= UInt32(1)
    end
    return val
end

@inline function _lookup_block_weight(
        idx::Int,
        block_ends::CUDA.CuDeviceVector{Int64},
        block_weights::CUDA.CuDeviceVector{Float64},
        nblock_weights::Int,
    )
    idx64 = Int64(idx)
    if nblock_weights <= 16
        @inbounds for b in 1:nblock_weights
            if idx64 <= block_ends[b]
                return block_weights[b]
            end
        end
        @inbounds return block_weights[nblock_weights]
    else
        lo = 1
        hi = nblock_weights
        @inbounds while lo < hi
            mid = (lo + hi) >>> 1
            if idx64 <= block_ends[mid]
                hi = mid
            else
                lo = mid + 1
            end
        end
        @inbounds return block_weights[lo]
    end
end

@inline function _block_reduce_write_f64!(
        partial::CUDA.CuDeviceVector{Float64}, tid::Int, bdim::Int,
        v1::Float64, v2::Float64, ::Val{TwoVals},
    ) where {TwoVals}
    v1 = _warp_sum_f64(v1)
    if TwoVals
        v2 = _warp_sum_f64(v2)
    end
    shared = CUDA.CuStaticSharedArray(Float64, 64)
    wid, lane = fldmod1(tid, 32)
    if lane == 1
        @inbounds shared[wid] = v1
        if TwoVals
            @inbounds shared[32 + wid] = v2
        end
    end
    CUDA.sync_threads()
    if wid == 1
        nwarps = fld1(bdim, 32)
        v1 = lane <= nwarps ? (@inbounds shared[lane]) : 0.0
        v1 = _warp_sum_f64(v1)
        if TwoVals
            v2 = lane <= nwarps ? (@inbounds shared[32 + lane]) : 0.0
            v2 = _warp_sum_f64(v2)
        end
        if lane == 1
            b = Int(blockIdx().x)
            if TwoVals
                @inbounds partial[2 * b - 1] = v1
                @inbounds partial[2 * b] = v2
            else
                @inbounds partial[b] = v1
            end
        end
    end
    return nothing
end

function _gpu_krylov_norm2_kernel!(
        partial::CUDA.CuDeviceVector{Float64},
        x::CUDA.CuDeviceVector{T},
        block_ends::Union{Nothing, CUDA.CuDeviceVector{Int64}},
        block_weights::Union{Nothing, CUDA.CuDeviceVector{Float64}},
        n::Int,
        ::Val{TrackNZ},
    ) where {T, TrackNZ}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    idx = (Int(blockIdx().x) - 1) * bdim + tid
    stride = Int(gridDim().x) * bdim

    acc = 0.0
    nz = false
    if block_ends === nothing || block_weights === nothing
        @inbounds while idx <= n
            v = x[idx]
            acc += _f64_abs2(v)
            if TrackNZ
                nz |= (v != zero(T))
            end
            idx += stride
        end
    else
        nbw = length(block_ends)
        @inbounds while idx <= n
            w = _lookup_block_weight(idx, block_ends, block_weights, nbw)
            v = x[idx]
            acc += w * _f64_abs2(v)
            if TrackNZ
                nz |= (w != 0.0 && v != zero(T))
            end
            idx += stride
        end
    end

    _block_reduce_write_f64!(partial, tid, bdim, acc, nz ? 1.0 : 0.0, Val(TrackNZ))
    return nothing
end

function _gpu_krylov_inner_kernel!(
        partial::CUDA.CuDeviceVector{Float64},
        x::CUDA.CuDeviceVector{Tx},
        y::CUDA.CuDeviceVector{Ty},
        block_ends::Union{Nothing, CUDA.CuDeviceVector{Int64}},
        block_weights::Union{Nothing, CUDA.CuDeviceVector{Float64}},
        n::Int,
        ::Val{IsComplex},
    ) where {Tx, Ty, IsComplex}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    idx = (Int(blockIdx().x) - 1) * bdim + tid
    stride = Int(gridDim().x) * bdim

    acc_re = 0.0
    acc_im = 0.0
    if block_ends === nothing || block_weights === nothing
        @inbounds while idx <= n
            vx = x[idx]
            vy = y[idx]
            acc_re += _f64_dot_re(vx, vy)
            if IsComplex
                acc_im += _f64_dot_im(vx, vy)
            end
            idx += stride
        end
    else
        nbw = length(block_ends)
        @inbounds while idx <= n
            vx = x[idx]
            vy = y[idx]
            w = _lookup_block_weight(idx, block_ends, block_weights, nbw)
            acc_re += w * _f64_dot_re(vx, vy)
            if IsComplex
                acc_im += w * _f64_dot_im(vx, vy)
            end
            idx += stride
        end
    end

    _block_reduce_write_f64!(partial, tid, bdim, acc_re, acc_im, Val(IsComplex))
    return nothing
end

struct GPUKrylovVec{T <: TensorMap, W <: Union{Nothing, _KrylovBlockWeights}}
    tensor::T
    weights::W
end

struct GPUKrylovOperator{O, W <: Union{Nothing, _KrylovBlockWeights}}
    op::O
    weights::W
end

@inline (op::GPUKrylovOperator)(v::GPUKrylovVec) = GPUKrylovVec(op.op(v.tensor), op.weights)
@inline (op::GPUKrylovOperator)(v::GPUKrylovVec, t::Number) = GPUKrylovVec(op.op(v.tensor, t), op.weights)
@inline (op::GPUKrylovOperator)(v::GPUKrylovVec, flag::Val) = GPUKrylovVec(op.op(v.tensor, flag), op.weights)

TensorKit.domain(op::GPUKrylovOperator) = TensorKit.domain(op.op)
TensorKit.codomain(op::GPUKrylovOperator) = TensorKit.codomain(op.op)
VectorInterface.scalartype(op::GPUKrylovOperator) = VectorInterface.scalartype(op.op)
MPSKit.release!(op::GPUKrylovOperator) = (MPSKit.release!(op.op); op)

@inline function _free_owned_cu_vec!(d::CuVector)
    # Mirror `KrylovKitCUDAExt._free_owned_cuarray!`: free only when `d` is live, non-empty,
    # starts at offset 0, spans its full backing allocation, and has sole ownership (`rc == 1`).
    # Never frees derived/offset views (e.g. `StridedBasis` columns, `BufferAllocator` slices)
    # or shared tensors referenced by callers or other wrappers.
    if !d.data.freed && sizeof(d) > 0 && d.offset == 0 &&
            sizeof(d) == d.maxsize && d.data.rc.count[] == 1
        _safe_unsafe_free!(d)
    end
    return nothing
end

@inline function _release_derived_cu_vec!(d::CuVector)
    # Release only derived views (e.g. `StridedBasis` column views sharing a backing `CuMatrix`
    # `DataRef`); never free an independently owned full-span vector (`rc == 1`).
    if !d.data.freed && sizeof(d) > 0 &&
            (d.offset != 0 || sizeof(d) < d.maxsize || d.data.rc.count[] > 1)
        _safe_unsafe_free!(d)
    end
    return nothing
end

TensorKit.space(v::GPUKrylovVec) = TensorKit.space(v.tensor)
TensorKit.storagetype(::Type{GPUKrylovVec{T, W}}) where {T, W} = TensorKit.storagetype(T)
VectorInterface.scalartype(::Type{GPUKrylovVec{T, W}}) where {T, W} = VectorInterface.scalartype(T)

# Release only the owned device buffer of `v.tensor`; never free `v.weights` (shared/cached).
function KrylovKit.release!(v::GPUKrylovVec)
    _free_owned_cu_vec!(v.tensor.data)
    return nothing
end
function KrylovKit._release_colview!(v::GPUKrylovVec)
    _release_derived_cu_vec!(v.tensor.data)
    return nothing
end

Base.similar(v::GPUKrylovVec) = GPUKrylovVec(similar(v.tensor), v.weights)
Base.similar(v::GPUKrylovVec, ::Type{S}) where {S <: Number} = GPUKrylovVec(similar(v.tensor, S), v.weights)
Base.copy(v::GPUKrylovVec) = GPUKrylovVec(copy(v.tensor), v.weights)
function Base.copy!(dst::GPUKrylovVec, src::GPUKrylovVec)
    copy!(dst.tensor, src.tensor)
    return dst
end
function Base.deepcopy_internal(v::GPUKrylovVec, dict::IdDict)
    return get!(dict, v) do
        GPUKrylovVec(Base.deepcopy_internal(v.tensor, dict), v.weights)
    end
end

MPSKit.in_scratch(v::GPUKrylovVec, buffer::MPSKit.BufferAllocator) = MPSKit.in_scratch(v.tensor, buffer)
function MPSKit._detach_scratch_leaf(v::GPUKrylovVec, buffer::MPSKit.BufferAllocator)
    t = MPSKit._detach_scratch_leaf(v.tensor, buffer)
    return t === v.tensor ? v : GPUKrylovVec(t, v.weights)
end

VectorInterface.zerovector(v::GPUKrylovVec) = GPUKrylovVec(zerovector(v.tensor), v.weights)
VectorInterface.zerovector(v::GPUKrylovVec, ::Type{S}) where {S <: Number} = GPUKrylovVec(zerovector(v.tensor, S), v.weights)
VectorInterface.zerovector!(v::GPUKrylovVec) = (zerovector!(v.tensor); v)
VectorInterface.zerovector!!(v::GPUKrylovVec) = (zerovector!(v.tensor); v)

function VectorInterface.scale(v::GPUKrylovVec, α::Number)
    T = VectorInterface.promote_scale(v.tensor, α)
    dst = similar(v.tensor, T)
    _gpu_tensor_scale!(dst, v.tensor, α)
    return GPUKrylovVec(dst, v.weights)
end
function VectorInterface.scale!(v::GPUKrylovVec, α::Number)
    _gpu_tensor_scale!(v.tensor, v.tensor, α)
    return v
end
function VectorInterface.scale!(y::GPUKrylovVec, x::GPUKrylovVec, α::Number)
    _gpu_tensor_scale!(y.tensor, x.tensor, α)
    return y
end
function VectorInterface.scale!!(v::GPUKrylovVec, α::Number)
    α === One() && return v
    T = VectorInterface.promote_scale(v.tensor, α)
    if T <: VectorInterface.scalartype(v.tensor)
        _gpu_tensor_scale!(v.tensor, v.tensor, α)
        return v
    end
    return VectorInterface.scale(v, α)
end
function VectorInterface.scale!!(y::GPUKrylovVec, x::GPUKrylovVec, α::Number)
    T = VectorInterface.promote_scale(x.tensor, α)
    if T <: VectorInterface.scalartype(y.tensor)
        _gpu_tensor_scale!(y.tensor, x.tensor, α)
        return y
    end
    dst = similar(x.tensor, T)
    _gpu_tensor_scale!(dst, x.tensor, α)
    return GPUKrylovVec(dst, y.weights)
end

function VectorInterface.add(y::GPUKrylovVec, x::GPUKrylovVec, α::Number = One(), β::Number = One())
    TensorKit.space(y.tensor) == TensorKit.space(x.tensor) ||
        throw(TensorKit.SpaceMismatch("$(TensorKit.space(y.tensor)) ≠ $(TensorKit.space(x.tensor))"))
    T = VectorInterface.promote_add(y.tensor, x.tensor, α, β)
    dst = similar(y.tensor, T)
    _gpu_tensor_axpby!(dst, y.tensor, x.tensor, α, β)
    return GPUKrylovVec(dst, y.weights)
end
function VectorInterface.add!(y::GPUKrylovVec, x::GPUKrylovVec, α::Number = One(), β::Number = One())
    _gpu_tensor_axpby!(y.tensor, y.tensor, x.tensor, α, β)
    return y
end
function VectorInterface.add!!(y::GPUKrylovVec, x::GPUKrylovVec, α::Number = One(), β::Number = One())
    T = VectorInterface.promote_add(y.tensor, x.tensor, α, β)
    if T <: VectorInterface.scalartype(y.tensor)
        _gpu_tensor_axpby!(y.tensor, y.tensor, x.tensor, α, β)
        return y
    end
    return VectorInterface.add(y, x, α, β)
end

function VectorInterface.inner(x::GPUKrylovVec, y::GPUKrylovVec)
    TensorKit.space(x.tensor) == TensorKit.space(y.tensor) ||
        throw(TensorKit.SpaceMismatch("$(TensorKit.space(x.tensor)) ≠ $(TensorKit.space(y.tensor))"))
    TensorKit.InnerProductStyle(x.tensor) === TensorKit.EuclideanInnerProduct() ||
        TensorKit.throw_invalid_innerproduct(:inner)
    T_out = VectorInterface.promote_inner(x.tensor, y.tensor)
    n = length(x.tensor.data)
    n == 0 && return zero(T_out)

    is_complex = T_out <: Complex
    threads = 256
    nblocks = clamp(cld(n, threads * 4), 1, _KRYLOV_REDUCE_MAX_BLOCKS)
    n_scalars = is_complex ? 2 * nblocks : nblocks
    w = isnothing(x.weights) ? y.weights : x.weights
    block_ends, block_weights = isnothing(w) ? (nothing, nothing) : w
    key, sc = _checkout_reduce_scratch()
    try
        CUDA.@cuda threads = threads blocks = nblocks _gpu_krylov_inner_kernel!(
            sc.dev, x.tensor.data, y.tensor.data, block_ends, block_weights, n, Val(is_complex)
        )
        copyto!(sc.host, 1, sc.dev, 1, n_scalars)
        if is_complex
            s_re = 0.0
            s_im = 0.0
            @inbounds for b in 1:nblocks
                s_re += sc.host[2 * b - 1]
                s_im += sc.host[2 * b]
            end
            return convert(T_out, complex(s_re, s_im))
        else
            s_re = 0.0
            @inbounds for b in 1:nblocks
                s_re += sc.host[b]
            end
            return convert(T_out, s_re)
        end
    finally
        _checkin_reduce_scratch!(key, sc)
    end
end

LinearAlgebra.dot(x::GPUKrylovVec, y::GPUKrylovVec) = VectorInterface.inner(x, y)

function LinearAlgebra.norm(x::GPUKrylovVec, p::Real = 2)
    p == 2 || return LinearAlgebra.norm(x.tensor, p)
    TensorKit.InnerProductStyle(x.tensor) === TensorKit.EuclideanInnerProduct() ||
        TensorKit.throw_invalid_innerproduct(:norm)
    T_out = real(float(VectorInterface.scalartype(x.tensor)))
    n = length(x.tensor.data)
    n == 0 && return zero(T_out)

    threads = 256
    nblocks = clamp(cld(n, threads * 4), 1, _KRYLOV_REDUCE_MAX_BLOCKS)
    block_ends, block_weights = isnothing(x.weights) ? (nothing, nothing) : x.weights
    key, sc = _checkout_reduce_scratch()
    try
        CUDA.@cuda threads = threads blocks = nblocks _gpu_krylov_norm2_kernel!(
            sc.dev, x.tensor.data, block_ends, block_weights, n, Val(T_out === Float64)
        )
        if T_out === Float64
            copyto!(sc.host, 1, sc.dev, 1, 2 * nblocks)
            s = 0.0
            has_nz = false
            @inbounds for b in 1:nblocks
                s += sc.host[2 * b - 1]
                has_nz |= (sc.host[2 * b] != 0.0)
            end
            val = !has_nz ? 0.0 :
                ((isinf(s) || s < 1.0e-290) ? Float64(LinearAlgebra.norm(x.tensor, 2)) : sqrt(s))
            return convert(T_out, val)::T_out
        else
            copyto!(sc.host, 1, sc.dev, 1, nblocks)
            s = 0.0
            @inbounds for b in 1:nblocks
                s += sc.host[b]
            end
            return convert(T_out, sqrt(s))::T_out
        end
    finally
        _checkin_reduce_scratch!(key, sc)
    end
end

const _GPUKrylovScalar = Union{Float32, Float64, ComplexF32, ComplexF64}

@inline function _can_wrap_krylov_vec(x)
    return x isa TensorMap &&
        x.data isa CuVector &&
        TensorKit.InnerProductStyle(x) === TensorKit.EuclideanInnerProduct() &&
        VectorInterface.scalartype(x) <: _GPUKrylovScalar
end

const _CuKrylovTensorMap = TensorMap{<:Any, <:Any, <:Any, <:Any, <:CuVector}

function MPSKit._wrap_krylov_problem(op, x₀::_CuKrylovTensorMap)
    _can_wrap_krylov_vec(x₀) || return (op, x₀)
    w = _krylov_weights_for(x₀)
    return GPUKrylovOperator(op, w), GPUKrylovVec(x₀, w)
end

function MPSKit._wrap_krylov_problem(op, vecs::Tuple{_CuKrylovTensorMap, Vararg{_CuKrylovTensorMap}})
    all(_can_wrap_krylov_vec, vecs) || return (op, vecs)
    v₁ = first(vecs)
    sp₁ = TensorKit.space(v₁)
    w₁ = _krylov_weights_for(v₁)
    wrapped = map(vecs) do v
        w = TensorKit.space(v) == sp₁ ? w₁ : _krylov_weights_for(v)
        return GPUKrylovVec(v, w)
    end
    return GPUKrylovOperator(op, w₁), wrapped
end

function MPSKit._wrap_krylov_problem(op, b::KrylovKit.Block{<:_CuKrylovTensorMap})
    all(_can_wrap_krylov_vec, b.vec) || return (op, b)
    v₁ = first(b.vec)
    sp₁ = TensorKit.space(v₁)
    w₁ = _krylov_weights_for(v₁)
    wrapped = map(b.vec) do v
        w = TensorKit.space(v) == sp₁ ? w₁ : _krylov_weights_for(v)
        return GPUKrylovVec(v, w)
    end
    return GPUKrylovOperator(op, w₁), KrylovKit.Block(wrapped)
end

MPSKit._unwrap_krylov_leaf(v::GPUKrylovVec) = v.tensor
MPSKit._map_krylov_result(::typeof(MPSKit._unwrap_krylov_leaf), x::AbstractVector{<:GPUKrylovVec{T}}) where {T} =
    T[v.tensor for v in x]

function _gpu_tensor_norm2_f64(
        t::TensorMap{T, S, N₁, N₂, <:CuVector{T}},
        w::Union{Nothing, _KrylovBlockWeights},
    )::Float64 where {T <: _GPUKrylovScalar, S, N₁, N₂}
    n = length(t.data)
    n == 0 && return 0.0
    threads = 256
    nblocks = clamp(cld(n, threads * 4), 1, _KRYLOV_REDUCE_MAX_BLOCKS)
    block_ends, block_weights = isnothing(w) ? (nothing, nothing) : w
    key, sc = _checkout_reduce_scratch()
    try
        CUDA.@cuda threads = threads blocks = nblocks _gpu_krylov_norm2_kernel!(
            sc.dev, t.data, block_ends, block_weights, n, Val(false)
        )
        copyto!(sc.host, 1, sc.dev, 1, nblocks)
        s = 0.0
        @inbounds for b in 1:nblocks
            s += sc.host[b]
        end
        return s
    finally
        _checkin_reduce_scratch!(key, sc)
    end
end

function MPSKit._tensor_norm2_f64(
        t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}
    )::Float64 where {T <: _GPUKrylovScalar, S, N₁, N₂}
    TensorKit.InnerProductStyle(t) === TensorKit.EuclideanInnerProduct() ||
        return Float64(LinearAlgebra.norm(t))^2
    return _gpu_tensor_norm2_f64(t, _krylov_weights_for(t))
end

# -----------------------------------------------------------------------------
# Single-Launch Multi-Site Float64-Accumulated GPU Reduction & Krylov Wrapper for `QP`
# -----------------------------------------------------------------------------
# Eliminates `L * 2k` per-site `cuBLAS.dot` + D2H syncs inside `KrylovKit.LanczosIterator`
# (and `eigsolve`) on `CuVector`-backed `LeftGaugedQP` / `RightGaugedQP`.

const _CuKrylovQP{S, T1, T2 <: _CuKrylovTensorMap} = MPSKit.QP{S, T1, T2}
const _QP_REDUCE_INIT_CAP = 384

function _ensure_qp_meta!(sc::_KrylovReduceScratch, need::Int)
    hm = sc.host_meta
    dm = sc.dev_meta
    if !isnothing(hm) && !isnothing(dm) && length(hm) >= need
        return dm, hm
    end
    cap = max(_QP_REDUCE_INIT_CAP, nextpow(2, max(1, need)))
    old_dev = sc.dev_meta
    old_host = sc.host_meta_buf
    new_dev = CuVector{UInt64, CUDA.DeviceMemory}(undef, cap)
    new_host = _alloc_pinned_buf(UInt64, cap)
    sc.dev_meta = new_dev
    sc.host_meta_buf = new_host
    sc.host_meta = new_host.data
    isnothing(old_host) || _free_pinned_buf!(old_host)
    isnothing(old_dev) || _safe_unsafe_free!(old_dev)
    return new_dev, new_host.data
end

# Zero-alloc async GPU vector scale/axpby kernels eliminating cuBLAS `CuRefValue` allocs.
function _gpu_vec_scale_kernel!(dst, src, α, n::Int)
    idx = (Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x)
    stride = Int(gridDim().x) * Int(blockDim().x)
    @inbounds while idx <= n
        dst[idx] = α * src[idx]
        idx += stride
    end
    return nothing
end

function _gpu_vec_axpby_kernel!(dst, y, x, α, β, n::Int, ::Val{BetaMode}) where {BetaMode}
    idx = (Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x)
    stride = Int(gridDim().x) * Int(blockDim().x)
    @inbounds while idx <= n
        if BetaMode == 1
            dst[idx] = y[idx] + α * x[idx]
        else
            dst[idx] = β * y[idx] + α * x[idx]
        end
        idx += stride
    end
    return nothing
end

@inline function _gpu_scalar_fits(::Type{T}, α::Number)::Bool where {T <: _GPUKrylovScalar}
    return T <: Complex || !(α isa Complex) || iszero(imag(α))
end

function _gpu_tensor_scale!(dst::TensorMap, src::TensorMap, α::Number)
    TensorKit.space(dst) == TensorKit.space(src) ||
        throw(TensorKit.SpaceMismatch("$(TensorKit.space(dst)) ≠ $(TensorKit.space(src))"))
    T = TensorKit.scalartype(dst)
    Ts = TensorKit.scalartype(src)
    if !(dst.data isa CuVector && src.data isa CuVector &&
            T <: _GPUKrylovScalar && Ts <: _GPUKrylovScalar &&
            (T <: Complex || Ts <: Real) && _gpu_scalar_fits(T, α))
        return scale!(dst, src, α)
    end
    n = length(dst.data)
    n == 0 && return dst
    α_T = convert(T, α)
    if iszero(α_T)
        zerovector!(dst)
        return dst
    elseif isone(α_T) && T === Ts
        dst === src || copyto!(dst.data, src.data)
        return dst
    end
    threads = 256
    blocks = min(cld(n, threads), 4096)
    CUDA.@cuda threads = threads blocks = blocks _gpu_vec_scale_kernel!(dst.data, src.data, α_T, n)
    return dst
end

function _gpu_tensor_axpby!(
        dst::TensorMap, y::TensorMap, x::TensorMap, α::Number, β::Number
    )
    TensorKit.space(dst) == TensorKit.space(y) ||
        throw(TensorKit.SpaceMismatch("$(TensorKit.space(dst)) ≠ $(TensorKit.space(y))"))
    TensorKit.space(dst) == TensorKit.space(x) ||
        throw(TensorKit.SpaceMismatch("$(TensorKit.space(dst)) ≠ $(TensorKit.space(x))"))
    T = TensorKit.scalartype(dst)
    Ty = TensorKit.scalartype(y)
    Tx = TensorKit.scalartype(x)
    if !(dst.data isa CuVector && y.data isa CuVector && x.data isa CuVector &&
            T <: _GPUKrylovScalar && Ty <: _GPUKrylovScalar && Tx <: _GPUKrylovScalar &&
            (T <: Complex || (Ty <: Real && Tx <: Real)) &&
            _gpu_scalar_fits(T, α) && _gpu_scalar_fits(T, β))
        return dst === y ? add!(dst, x, α, β) : add!(scale!(dst, y, β), x, α)
    end
    n = length(dst.data)
    n == 0 && return dst
    α_T = convert(T, α)
    β_T = convert(T, β)
    if iszero(α_T)
        return _gpu_tensor_scale!(dst, y, β_T)
    elseif iszero(β_T)
        return _gpu_tensor_scale!(dst, x, α_T)
    end
    threads = 256
    blocks = min(cld(n, threads), 4096)
    if isone(β_T)
        CUDA.@cuda threads = threads blocks = blocks _gpu_vec_axpby_kernel!(dst.data, y.data, x.data, α_T, β_T, n, Val(1))
    else
        CUDA.@cuda threads = threads blocks = blocks _gpu_vec_axpby_kernel!(dst.data, y.data, x.data, α_T, β_T, n, Val(2))
    end
    return dst
end
@inline _gpu_tensor_axpby!(dst::TensorMap, src::TensorMap, α::Number, β::Number) =
    _gpu_tensor_axpby!(dst, dst, src, α, β)

const _CuKrylovBlockTensorMap = BlockTensorMap{<:_CuKrylovTensorMap}

MPSKit._scale_tensor!(dst::_CuKrylovTensorMap, α::Number) =
    _gpu_tensor_scale!(dst, dst, α)
MPSKit._scale_tensor!(dst::_CuKrylovTensorMap, src::_CuKrylovTensorMap, α::Number) =
    _gpu_tensor_scale!(dst, src, α)
MPSKit._add_tensor!(dst::_CuKrylovTensorMap, src::_CuKrylovTensorMap, α::Number) =
    _gpu_tensor_axpby!(dst, dst, src, α, One())
MPSKit._add_tensor!(dst::_CuKrylovTensorMap, src::_CuKrylovTensorMap, α::Number, β::Number) =
    _gpu_tensor_axpby!(dst, dst, src, α, β)

function MPSKit._scale_tensor!(dst::_CuKrylovBlockTensorMap, α::Number)
    for b in parent(dst)
        _gpu_tensor_scale!(b, b, α)
    end
    return dst
end
function MPSKit._scale_tensor!(dst::_CuKrylovBlockTensorMap, src::_CuKrylovBlockTensorMap, α::Number)
    TensorKit.space(dst) == TensorKit.space(src) ||
        throw(TensorKit.SpaceMismatch("$(TensorKit.space(dst)) ≠ $(TensorKit.space(src))"))
    for (bd, bs) in zip(parent(dst), parent(src))
        _gpu_tensor_scale!(bd, bs, α)
    end
    return dst
end
function MPSKit._add_tensor!(dst::_CuKrylovBlockTensorMap, src::_CuKrylovBlockTensorMap, α::Number)
    return MPSKit._add_tensor!(dst, src, α, One())
end
function MPSKit._add_tensor!(dst::_CuKrylovBlockTensorMap, src::_CuKrylovBlockTensorMap, α::Number, β::Number)
    TensorKit.space(dst) == TensorKit.space(src) ||
        throw(TensorKit.SpaceMismatch("$(TensorKit.space(dst)) ≠ $(TensorKit.space(src))"))
    for (bd, bs) in zip(parent(dst), parent(src))
        _gpu_tensor_axpby!(bd, bd, bs, α, β)
    end
    return dst
end

function VectorInterface.scale!(ϕ::_CuKrylovQP, α::Number)
    for x in ϕ.Xs
        _gpu_tensor_scale!(x, x, α)
    end
    return ϕ
end
function VectorInterface.scale!(ϕ₁::_CuKrylovQP, ϕ₂::_CuKrylovQP, α::Number)
    for (x, y) in zip(ϕ₁.Xs, ϕ₂.Xs)
        _gpu_tensor_scale!(x, y, α)
    end
    return ϕ₁
end
function VectorInterface.add!(ϕ₁::_CuKrylovQP, ϕ₂::_CuKrylovQP, α::Number, β::Number)
    for (x, y) in zip(ϕ₁.Xs, ϕ₂.Xs)
        _gpu_tensor_axpby!(x, y, α, β)
    end
    return ϕ₁
end

@inline function _load_global_elem(::Type{T}, addr::UInt64, loc::Int)::T where {T}
    ptr = reinterpret(Core.LLVMPtr{T, CUDA.CUDACore.AS.Global}, addr)
    arr = CUDA.CuDeviceArray{T, 1, CUDA.CUDACore.AS.Global}(ptr, (loc,), loc * sizeof(T))
    return @inbounds arr[loc]
end

@inline function _find_qp_site(idx::Int64, meta::CUDA.CuDeviceVector{UInt64}, cum_off::Int, m::Int)::Int
    lo = 1
    hi = m
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        if idx <= reinterpret(Int64, meta[cum_off + mid])
            hi = mid
        else
            lo = mid + 1
        end
    end
    return lo
end

function _gpu_krylov_qp_norm2_kernel!(
        partial::CUDA.CuDeviceVector{Float64},
        meta::CUDA.CuDeviceVector{UInt64},
        stride_L::Int,
        m::Int,
        total_n::Int64,
        block_ends::Union{Nothing, CUDA.CuDeviceVector{Int64}},
        block_weights::Union{Nothing, CUDA.CuDeviceVector{Float64}},
        ::Type{T},
        ::Val{TrackNZ},
    ) where {T, TrackNZ}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    idx = Int64((Int(blockIdx().x) - 1) * bdim + tid)
    stride = Int64(Int(gridDim().x) * bdim)
    cum_off = stride_L

    acc = 0.0
    nz = false
    if idx <= total_n
        s = _find_qp_site(idx, meta, cum_off, m)
        @inbounds prev_end = s == 1 ? Int64(0) : reinterpret(Int64, meta[cum_off + s - 1])
        @inbounds cur_end = reinterpret(Int64, meta[cum_off + s])
        @inbounds cur_ptr = meta[s]
        if block_ends === nothing || block_weights === nothing
            @inbounds while idx <= total_n
                while s < m && idx > cur_end
                    s += 1
                    prev_end = cur_end
                    cur_end = reinterpret(Int64, meta[cum_off + s])
                    cur_ptr = meta[s]
                end
                v = _load_global_elem(T, cur_ptr, Int(idx - prev_end))
                acc += _f64_abs2(v)
                if TrackNZ
                    nz |= (v != zero(T))
                end
                idx += stride
            end
        else
            nbw = length(block_ends)
            @inbounds while idx <= total_n
                while s < m && idx > cur_end
                    s += 1
                    prev_end = cur_end
                    cur_end = reinterpret(Int64, meta[cum_off + s])
                    cur_ptr = meta[s]
                end
                w = _lookup_block_weight(Int(idx), block_ends, block_weights, nbw)
                v = _load_global_elem(T, cur_ptr, Int(idx - prev_end))
                acc += w * _f64_abs2(v)
                if TrackNZ
                    nz |= (w != 0.0 && v != zero(T))
                end
                idx += stride
            end
        end
    end

    _block_reduce_write_f64!(partial, tid, bdim, acc, nz ? 1.0 : 0.0, Val(TrackNZ))
    return nothing
end

function _gpu_krylov_qp_inner_kernel!(
        partial::CUDA.CuDeviceVector{Float64},
        meta::CUDA.CuDeviceVector{UInt64},
        stride_L::Int,
        m::Int,
        total_n::Int64,
        block_ends::Union{Nothing, CUDA.CuDeviceVector{Int64}},
        block_weights::Union{Nothing, CUDA.CuDeviceVector{Float64}},
        ::Type{Tx},
        ::Type{Ty},
        ::Val{IsComplex},
    ) where {Tx, Ty, IsComplex}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    idx = Int64((Int(blockIdx().x) - 1) * bdim + tid)
    stride = Int64(Int(gridDim().x) * bdim)
    cum_off = 2 * stride_L

    acc_re = 0.0
    acc_im = 0.0
    if idx <= total_n
        s = _find_qp_site(idx, meta, cum_off, m)
        @inbounds prev_end = s == 1 ? Int64(0) : reinterpret(Int64, meta[cum_off + s - 1])
        @inbounds cur_end = reinterpret(Int64, meta[cum_off + s])
        @inbounds cur_px = meta[s]
        @inbounds cur_py = meta[stride_L + s]
        if block_ends === nothing || block_weights === nothing
            @inbounds while idx <= total_n
                while s < m && idx > cur_end
                    s += 1
                    prev_end = cur_end
                    cur_end = reinterpret(Int64, meta[cum_off + s])
                    cur_px = meta[s]
                    cur_py = meta[stride_L + s]
                end
                loc = Int(idx - prev_end)
                vx = _load_global_elem(Tx, cur_px, loc)
                vy = _load_global_elem(Ty, cur_py, loc)
                acc_re += _f64_dot_re(vx, vy)
                if IsComplex
                    acc_im += _f64_dot_im(vx, vy)
                end
                idx += stride
            end
        else
            nbw = length(block_ends)
            @inbounds while idx <= total_n
                while s < m && idx > cur_end
                    s += 1
                    prev_end = cur_end
                    cur_end = reinterpret(Int64, meta[cum_off + s])
                    cur_px = meta[s]
                    cur_py = meta[stride_L + s]
                end
                loc = Int(idx - prev_end)
                vx = _load_global_elem(Tx, cur_px, loc)
                vy = _load_global_elem(Ty, cur_py, loc)
                w = _lookup_block_weight(Int(idx), block_ends, block_weights, nbw)
                acc_re += w * _f64_dot_re(vx, vy)
                if IsComplex
                    acc_im += w * _f64_dot_im(vx, vy)
                end
                idx += stride
            end
        end
    end

    _block_reduce_write_f64!(partial, tid, bdim, acc_re, acc_im, Val(IsComplex))
    return nothing
end

function _krylov_qp_weights_for(x::MPSKit.QP)
    TensorKit.FusionStyle(TensorKit.sectortype(x)) isa TensorKit.UniqueFusion && return nothing
    isempty(x.Xs) && return nothing
    ctx_id = _cuda_ctx_id()
    sps = [TensorKit.space(t) for t in x.Xs]
    key = (ctx_id, (:qp, sps))
    hit, cached = _krylov_weights_lookup(key)
    hit && return cached

    ends_host = Int64[]
    weights_host = Float64[]
    site_off = Int64(0)
    all_one = true
    for t in x.Xs
        n = Int64(length(t.data))
        n == 0 && continue
        raw_blocks = Tuple{Int64, Int64, Float64}[]
        for (c, (_, r)) in pairs(TensorKit.blockstructure(TensorKit.space(t)))
            isempty(r) && continue
            dim_w = Float64(TensorKit.dim(c))
            dim_w == 1.0 || (all_one = false)
            push!(raw_blocks, (site_off + Int64(first(r)), site_off + Int64(last(r)), dim_w))
        end
        if length(raw_blocks) > 1 && !issorted(raw_blocks; by = first)
            sort!(raw_blocks; by = first)
        end
        prev_end = site_off
        for (r_first, r_last, dim_w) in raw_blocks
            if r_first > prev_end + Int64(1)
                push!(ends_host, r_first - Int64(1))
                push!(weights_host, 0.0)
                all_one = false
            end
            if !isempty(weights_host) && weights_host[end] == dim_w
                ends_host[end] = r_last
            else
                push!(ends_host, r_last)
                push!(weights_host, dim_w)
            end
            prev_end = r_last
        end
        if prev_end < site_off + n
            push!(ends_host, site_off + n)
            push!(weights_host, 0.0)
            all_one = false
        end
        site_off += n
    end

    w = (all_one || isempty(ends_host)) ? nothing : _krylov_weights_upload(ends_host, weights_host)
    return _krylov_weights_store!(key, w)
end

@inline function _can_wrap_krylov_qp(x)
    return x isa _CuKrylovQP &&
        !isempty(x.Xs) &&
        TensorKit.InnerProductStyle(TensorKit.spacetype(x)) === TensorKit.EuclideanInnerProduct() &&
        VectorInterface.scalartype(x) <: _GPUKrylovScalar
end

function _gpu_qp_inner(
        x::_CuKrylovQP, y::_CuKrylovQP, w::Union{Nothing, _KrylovBlockWeights}
    )
    L = length(x.Xs)
    L == length(y.Xs) || throw(DimensionMismatch("QP length mismatch: $L ≠ $(length(y.Xs))"))
    T_out = VectorInterface.promote_inner(x, y)
    L == 0 && return zero(T_out)
    Tx = VectorInterface.scalartype(x)
    Ty = VectorInterface.scalartype(y)
    is_complex = T_out <: Complex

    key, sc = _checkout_reduce_scratch()
    try
        dm, hm = _ensure_qp_meta!(sc, 3 * L)
        m = 0
        total_n = Int64(0)
        @inbounds for i in 1:L
            xi = x.Xs[i]
            yi = y.Xs[i]
            TensorKit.space(xi) == TensorKit.space(yi) ||
                throw(TensorKit.SpaceMismatch("$(TensorKit.space(xi)) ≠ $(TensorKit.space(yi))"))
            ni = Int64(length(xi.data))
            ni == 0 && continue
            m += 1
            total_n += ni
            hm[m] = UInt64(_raw_cu_ptr(xi.data))
            hm[L + m] = UInt64(_raw_cu_ptr(yi.data))
            hm[2 * L + m] = reinterpret(UInt64, total_n)
        end
        total_n == 0 && return zero(T_out)

        threads = 256
        nblocks = clamp(cld(Int(total_n), threads * 4), 1, _KRYLOV_REDUCE_MAX_BLOCKS)
        n_scalars = is_complex ? 2 * nblocks : nblocks
        block_ends, block_weights = isnothing(w) ? (nothing, nothing) : w
        GC.@preserve x y sc w begin
            copyto!(dm, 1, hm, 1, 3 * L)
            CUDA.@cuda threads = threads blocks = nblocks _gpu_krylov_qp_inner_kernel!(
                sc.dev, dm, L, m, total_n,
                block_ends, block_weights, Tx, Ty, Val(is_complex),
            )
            copyto!(sc.host, 1, sc.dev, 1, n_scalars)
        end
        hp = sc.host
        if is_complex
            s_re = 0.0
            s_im = 0.0
            @inbounds for b in 1:nblocks
                s_re += hp[2 * b - 1]
                s_im += hp[2 * b]
            end
            return convert(T_out, complex(s_re, s_im))
        else
            s_re = 0.0
            @inbounds for b in 1:nblocks
                s_re += hp[b]
            end
            return convert(T_out, s_re)
        end
    finally
        _checkin_reduce_scratch!(key, sc)
    end
end

function _gpu_qp_norm(x::_CuKrylovQP, w::Union{Nothing, _KrylovBlockWeights})
    L = length(x.Xs)
    T_out = real(float(VectorInterface.scalartype(x)))
    L == 0 && return zero(T_out)
    T = VectorInterface.scalartype(x)

    key, sc = _checkout_reduce_scratch()
    try
        dm, hm = _ensure_qp_meta!(sc, 2 * L)
        m = 0
        total_n = Int64(0)
        @inbounds for i in 1:L
            xi = x.Xs[i]
            ni = Int64(length(xi.data))
            ni == 0 && continue
            m += 1
            total_n += ni
            hm[m] = UInt64(_raw_cu_ptr(xi.data))
            hm[L + m] = reinterpret(UInt64, total_n)
        end
        total_n == 0 && return zero(T_out)

        threads = 256
        nblocks = clamp(cld(Int(total_n), threads * 4), 1, _KRYLOV_REDUCE_MAX_BLOCKS)
        block_ends, block_weights = isnothing(w) ? (nothing, nothing) : w
        GC.@preserve x sc w begin
            copyto!(dm, 1, hm, 1, 2 * L)
            CUDA.@cuda threads = threads blocks = nblocks _gpu_krylov_qp_norm2_kernel!(
                sc.dev, dm, L, m, total_n,
                block_ends, block_weights, T, Val(T_out === Float64),
            )
            if T_out === Float64
                copyto!(sc.host, 1, sc.dev, 1, 2 * nblocks)
            else
                copyto!(sc.host, 1, sc.dev, 1, nblocks)
            end
        end
        hp = sc.host
        if T_out === Float64
            s = 0.0
            has_nz = false
            @inbounds for b in 1:nblocks
                s += hp[2 * b - 1]
                has_nz |= (hp[2 * b] != 0.0)
            end
            val = !has_nz ? 0.0 :
                ((isinf(s) || s < 1.0e-290) ? Float64(LinearAlgebra.norm(LinearAlgebra.norm.(x.Xs))) : sqrt(s))
            return convert(T_out, val)::T_out
        else
            s = 0.0
            @inbounds for b in 1:nblocks
                s += hp[b]
            end
            return convert(T_out, sqrt(s))::T_out
        end
    finally
        _checkin_reduce_scratch!(key, sc)
    end
end

# Direct specializations on MPSKit-owned `CuVector`-backed `QP` so direct
# `KrylovKit.LanczosIterator(op, qp, orth)` calls (e.g. `MPSKitTaSK`) also use the
# 1-launch Float64-accumulated GPU reduction with zero per-site D2H syncs.
function VectorInterface.inner(x::_CuKrylovQP, y::_CuKrylovQP)
    if _can_wrap_krylov_qp(x) && _can_wrap_krylov_qp(y)
        return _gpu_qp_inner(x, y, _krylov_qp_weights_for(x))
    end
    return VectorInterface.inner(x.Xs, y.Xs)
end
function LinearAlgebra.dot(x::T, y::T) where {T <: _CuKrylovQP}
    if _can_wrap_krylov_qp(x) && _can_wrap_krylov_qp(y)
        return _gpu_qp_inner(x, y, _krylov_qp_weights_for(x))
    end
    return sum(LinearAlgebra.dot.(x.Xs, y.Xs))
end
function LinearAlgebra.norm(x::_CuKrylovQP)
    T_out = real(float(VectorInterface.scalartype(x)))
    if _can_wrap_krylov_qp(x)
        return _gpu_qp_norm(x, _krylov_qp_weights_for(x))::T_out
    end
    return convert(T_out, LinearAlgebra.norm(LinearAlgebra.norm.(x.Xs)))::T_out
end

struct GPUKrylovQPVec{Q <: MPSKit.QP, W <: Union{Nothing, _KrylovBlockWeights}}
    qp::Q
    weights::W
end

@inline (op::GPUKrylovOperator)(v::GPUKrylovQPVec) = GPUKrylovQPVec(op.op(v.qp), op.weights)
@inline (op::GPUKrylovOperator)(v::GPUKrylovQPVec, t::Number) = GPUKrylovQPVec(op.op(v.qp, t), op.weights)
@inline (op::GPUKrylovOperator)(v::GPUKrylovQPVec, flag::Val) = GPUKrylovQPVec(op.op(v.qp, flag), op.weights)

TensorKit.storagetype(::Type{GPUKrylovQPVec{Q, W}}) where {Q, W} = TensorKit.storagetype(Q)
VectorInterface.scalartype(::Type{GPUKrylovQPVec{Q, W}}) where {Q, W} = VectorInterface.scalartype(Q)

# Release exclusively owned site buffers of `v.qp` via the canonical `_free_temp_qp_xs!`
# helper (which enforces `_OWNED_QP_PACKS` ownership for packed GPU QPs and skips derived or
# unregistered shared buffers); never free `v.weights` (shared/cached).
function KrylovKit.release!(v::GPUKrylovQPVec)
    MPSKit._free_temp_qp_xs!(v.qp)
    return nothing
end
function KrylovKit._release_colview!(v::GPUKrylovQPVec)
    # Only release unregistered derived views (e.g. `StridedBasis` column views created via
    # `wrapflat`); never touch an independently owned pack registered in `_OWNED_QP_PACKS`.
    @inbounds for x in v.qp.Xs
        d = x.data
        (d.data.freed || sizeof(d) == 0) && continue
        is_owned_pack = @lock _OWNED_QP_PACKS_LOCK haskey(_OWNED_QP_PACKS, d.data.rc)
        is_owned_pack || _release_derived_cu_vec!(d)
    end
    return nothing
end

Base.similar(v::GPUKrylovQPVec) = GPUKrylovQPVec(similar(v.qp), v.weights)
Base.similar(v::GPUKrylovQPVec, ::Type{S}) where {S <: Number} = GPUKrylovQPVec(similar(v.qp, S), v.weights)
Base.copy(v::GPUKrylovQPVec) = GPUKrylovQPVec(copy(v.qp), v.weights)
function Base.copy!(dst::GPUKrylovQPVec, src::GPUKrylovQPVec)
    copy!(dst.qp, src.qp)
    return dst
end
function Base.deepcopy_internal(v::GPUKrylovQPVec, dict::IdDict)
    return get!(dict, v) do
        GPUKrylovQPVec(Base.deepcopy_internal(v.qp, dict), v.weights)
    end
end

VectorInterface.zerovector(v::GPUKrylovQPVec) = GPUKrylovQPVec(zerovector(v.qp), v.weights)
VectorInterface.zerovector(v::GPUKrylovQPVec, ::Type{S}) where {S <: Number} = GPUKrylovQPVec(zerovector(v.qp, S), v.weights)
VectorInterface.zerovector!(v::GPUKrylovQPVec) = (zerovector!(v.qp); v)
VectorInterface.zerovector!!(v::GPUKrylovQPVec) = (zerovector!(v.qp); v)

VectorInterface.scale(v::GPUKrylovQPVec, α::Number) = GPUKrylovQPVec(scale(v.qp, α), v.weights)
VectorInterface.scale!(v::GPUKrylovQPVec, α::Number) = (scale!(v.qp, α); v)
VectorInterface.scale!(y::GPUKrylovQPVec, x::GPUKrylovQPVec, α::Number) = (scale!(y.qp, x.qp, α); y)
function VectorInterface.scale!!(v::GPUKrylovQPVec, α::Number)
    T = VectorInterface.promote_scale(v.qp, α)
    q = T <: VectorInterface.scalartype(v.qp) ? scale!(v.qp, α) : scale(v.qp, α)
    return q === v.qp ? v : GPUKrylovQPVec(q, v.weights)
end
function VectorInterface.scale!!(y::GPUKrylovQPVec, x::GPUKrylovQPVec, α::Number)
    T = VectorInterface.promote_scale(x.qp, α)
    q = T <: VectorInterface.scalartype(y.qp) ? scale!(y.qp, x.qp, α) : scale(x.qp, α)
    return q === y.qp ? y : GPUKrylovQPVec(q, y.weights)
end

function VectorInterface.add(y::GPUKrylovQPVec, x::GPUKrylovQPVec, α::Number = One(), β::Number = One())
    return GPUKrylovQPVec(add(y.qp, x.qp, α, β), y.weights)
end
function VectorInterface.add!(y::GPUKrylovQPVec, x::GPUKrylovQPVec, α::Number = One(), β::Number = One())
    add!(y.qp, x.qp, α, β)
    return y
end
function VectorInterface.add!!(y::GPUKrylovQPVec, x::GPUKrylovQPVec, α::Number = One(), β::Number = One())
    T = VectorInterface.promote_add(y.qp, x.qp, α, β)
    q = T <: VectorInterface.scalartype(y.qp) ? add!(y.qp, x.qp, α, β) : add(y.qp, x.qp, α, β)
    return q === y.qp ? y : GPUKrylovQPVec(q, y.weights)
end

function VectorInterface.inner(x::GPUKrylovQPVec, y::GPUKrylovQPVec)
    w = isnothing(x.weights) ? y.weights : x.weights
    return _gpu_qp_inner(x.qp, y.qp, w)
end
LinearAlgebra.dot(x::GPUKrylovQPVec, y::GPUKrylovQPVec) = VectorInterface.inner(x, y)
function LinearAlgebra.norm(x::GPUKrylovQPVec, p::Real = 2)
    T_out = real(float(VectorInterface.scalartype(x)))
    p == 2 && return _gpu_qp_norm(x.qp, x.weights)::T_out
    return convert(T_out, LinearAlgebra.norm(map(Base.Fix2(LinearAlgebra.norm, p), x.qp.Xs), p))::T_out
end

function _wrap_krylov_qp_collection(vecs)
    v₁ = first(vecs)
    w₁ = _krylov_qp_weights_for(v₁)
    wrapped = map(vecs) do v
        w = (length(v.Xs) == length(v₁.Xs) && all(p -> TensorKit.space(p[1]) == TensorKit.space(p[2]), zip(v.Xs, v₁.Xs))) ?
            w₁ : _krylov_qp_weights_for(v)
        return GPUKrylovQPVec(v, w)
    end
    return w₁, wrapped
end

function MPSKit._wrap_krylov_problem(op, x₀::_CuKrylovQP)
    _can_wrap_krylov_qp(x₀) || return (op, x₀)
    w = _krylov_qp_weights_for(x₀)
    return GPUKrylovOperator(op, w), GPUKrylovQPVec(x₀, w)
end

function MPSKit._wrap_krylov_problem(op, vecs::Tuple{_CuKrylovQP, Vararg{_CuKrylovQP}})
    all(_can_wrap_krylov_qp, vecs) || return (op, vecs)
    w₁, wrapped = _wrap_krylov_qp_collection(vecs)
    return GPUKrylovOperator(op, w₁), wrapped
end

function MPSKit._wrap_krylov_problem(op, b::KrylovKit.Block{<:_CuKrylovQP})
    all(_can_wrap_krylov_qp, b.vec) || return (op, b)
    w₁, wrapped = _wrap_krylov_qp_collection(b.vec)
    return GPUKrylovOperator(op, w₁), KrylovKit.Block(wrapped)
end

MPSKit._unwrap_krylov_leaf(v::GPUKrylovQPVec) = v.qp
MPSKit._map_krylov_result(::typeof(MPSKit._unwrap_krylov_leaf), x::AbstractVector{<:GPUKrylovQPVec{Q}}) where {Q} =
    Q[v.qp for v in x]

# -----------------------------------------------------------------------------
# Zero-Alloc GPU Bond Regularization (`regularize!(v::MPOTensor, lvec::MPSBondTensor, rvec::MPSBondTensor)`)
# -----------------------------------------------------------------------------
# Eliminates 0-D contraction cuBLAS CuRefValue allocations and AdjointTensorMap `insertrightunit`
# temporary/geam allocations in `RegTransferMatrix` / `regularize_GBL!` / `regularize_GBR!`.

struct _BondTransposeMeta
    nb::Int
    total_n::Int
    d_meta::CuVector{Int64, CUDA.DeviceMemory}
    d_weights::Union{Nothing, CuVector{Float64, CUDA.DeviceMemory}}
end

mutable struct _BondMetaEntry
    const meta::_BondTransposeMeta
    last_used::Int
end

const _BOND_META_CACHE = Dict{Tuple{UInt, Any, Any}, _BondMetaEntry}()
const _BOND_META_TICK = Ref(0)
const _BOND_META_LOCK = ReentrantLock()

function _reclaim_bond_meta_cache!()::Nothing
    @lock _BOND_META_LOCK begin
        empty!(_BOND_META_CACHE)
        _BOND_META_TICK[] = 0
    end
    return nothing
end

function _bond_meta_upload(meta_host::Vector{Int64}, weights_host::Union{Nothing, Vector{Float64}})
    if isdefined(CUDA, :is_capturing) && CUDA.is_capturing()
        d_m = CuVector{Int64, CUDA.DeviceMemory}(meta_host)
        d_w = isnothing(weights_host) ? nothing : CuVector{Float64, CUDA.DeviceMemory}(weights_host)
        return d_m, d_w
    end
    return CUDA.stream!(CUDA.default_stream()) do
        d_m = CuVector{Int64, CUDA.DeviceMemory}(undef, length(meta_host))
        copyto!(d_m, meta_host)
        d_w = if isnothing(weights_host)
            nothing
        else
            dw = CuVector{Float64, CUDA.DeviceMemory}(undef, length(weights_host))
            copyto!(dw, weights_host)
            dw
        end
        CUDA.synchronize(CUDA.default_stream())
        (d_m, d_w)
    end
end

function _bond_transpose_meta_for(v_rem::TensorMap, other::TensorMap)::_BondTransposeMeta
    ctx_id = _cuda_ctx_id()
    sp_v = TensorKit.space(v_rem)
    sp_o = TensorKit.space(other)
    key = (ctx_id, sp_v, sp_o)
    cached = @lock _BOND_META_LOCK begin
        entry = get(_BOND_META_CACHE, key, nothing)
        if !isnothing(entry)
            _BOND_META_TICK[] += 1
            entry.last_used = _BOND_META_TICK[]
            entry.meta
        else
            nothing
        end
    end
    !isnothing(cached) && return cached

    bs_v = TensorKit.blockstructure(sp_v)
    bs_o = TensorKit.blockstructure(sp_o)
    entries = Tuple{Int64, Int64, Int64, Int64, Float64}[]
    for (c, (dims_v, r_v)) in pairs(bs_v)
        isempty(r_v) && continue
        found, tok = TensorKit.gettoken(bs_o, c)
        found || continue
        (_, r_o) = TensorKit.gettokenvalue(bs_o, tok)
        isempty(r_o) && continue
        push!(entries, (Int64(first(r_v) - 1), Int64(first(r_o) - 1), Int64(dims_v[1]), Int64(dims_v[2]), Float64(TensorKit.dim(c))))
    end
    nb = length(entries)
    meta_host = Vector{Int64}(undef, 5 * nb)
    all_one = all(e -> e[5] == 1.0, entries)
    weights_host = all_one ? nothing : Vector{Float64}(undef, nb)
    total_n = Int64(0)
    @inbounds for b in 1:nb
        ov, oo, m, n, wc = entries[b]
        total_n += m * n
        meta_host[b] = total_n
        meta_host[nb + b] = ov
        meta_host[2 * nb + b] = oo
        meta_host[3 * nb + b] = m
        meta_host[4 * nb + b] = n
        isnothing(weights_host) || (weights_host[b] = wc)
    end
    d_m, d_w = _bond_meta_upload(meta_host, weights_host)
    meta = _BondTransposeMeta(nb, Int(total_n), d_m, d_w)
    return @lock _BOND_META_LOCK begin
        existing = get(_BOND_META_CACHE, key, nothing)
        if !isnothing(existing)
            _BOND_META_TICK[] += 1
            existing.last_used = _BOND_META_TICK[]
            return existing.meta
        end
        if length(_BOND_META_CACHE) >= _KRYLOV_WEIGHTS_MAX
            oldest_key = nothing
            oldest_tick = typemax(Int)
            for (k, ent) in _BOND_META_CACHE
                if ent.last_used < oldest_tick
                    oldest_tick = ent.last_used
                    oldest_key = k
                end
            end
            isnothing(oldest_key) || pop!(_BOND_META_CACHE, oldest_key)
        end
        _BOND_META_TICK[] += 1
        _BOND_META_CACHE[key] = _BondMetaEntry(meta, _BOND_META_TICK[])
        meta
    end
end

@inline function _find_bond_block(idx::Int64, meta::CUDA.CuDeviceVector{Int64}, nb::Int)::Int
    lo = 1
    hi = nb
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        if idx <= meta[mid]
            hi = mid
        else
            lo = mid + 1
        end
    end
    return lo
end

function _gpu_bond_trace_1_kernel!(
        partial::CUDA.CuDeviceVector{Float64},
        v_data, l_data,
        off_v::Int, off_l::Int, m::Int, n::Int, wc::Float64,
        ::Val{IsComplex},
    ) where {IsComplex}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    idx = (Int(blockIdx().x) - 1) * bdim + tid
    stride = Int(gridDim().x) * bdim
    total = m * n
    acc_re = 0.0
    acc_im = 0.0
    @inbounds while idx <= total
        p = idx - 1
        j0, i0 = divrem(p, m)
        vv = v_data[off_v + idx]
        vl = l_data[off_l + i0 * n + j0 + 1]
        acc_re += wc * _f64_mul_re(vl, vv)
        if IsComplex
            acc_im += wc * _f64_mul_im(vl, vv)
        end
        idx += stride
    end
    _block_reduce_write_f64!(partial, tid, bdim, acc_re, acc_im, Val(IsComplex))
    return nothing
end

function _gpu_bond_trace_multi_kernel!(
        partial::CUDA.CuDeviceVector{Float64},
        v_data, l_data,
        meta::CUDA.CuDeviceVector{Int64},
        weights::Union{Nothing, CUDA.CuDeviceVector{Float64}},
        nb::Int, total_n::Int,
        ::Val{IsComplex},
    ) where {IsComplex}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    idx = Int64((Int(blockIdx().x) - 1) * bdim + tid)
    stride = Int64(Int(gridDim().x) * bdim)
    total64 = Int64(total_n)
    acc_re = 0.0
    acc_im = 0.0
    @inbounds while idx <= total64
        b = _find_bond_block(idx, meta, nb)
        prev = b == 1 ? Int64(0) : meta[b - 1]
        p = Int(idx - prev - Int64(1))
        ov = Int(meta[nb + b])
        ol = Int(meta[2 * nb + b])
        m = Int(meta[3 * nb + b])
        n = Int(meta[4 * nb + b])
        j0, i0 = divrem(p, m)
        vv = v_data[ov + p + 1]
        vl = l_data[ol + i0 * n + j0 + 1]
        w = isnothing(weights) ? 1.0 : weights[b]
        acc_re += w * _f64_mul_re(vl, vv)
        if IsComplex
            acc_im += w * _f64_mul_im(vl, vv)
        end
        idx += stride
    end
    _block_reduce_write_f64!(partial, tid, bdim, acc_re, acc_im, Val(IsComplex))
    return nothing
end

function _gpu_bond_axpy_adj_1_kernel!(
        v_data, p_data, α,
        off_v::Int, off_p::Int, m::Int, n::Int,
    )
    idx = (Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x)
    stride = Int(gridDim().x) * Int(blockDim().x)
    total = m * n
    @inbounds while idx <= total
        p = idx - 1
        j0, i0 = divrem(p, m)
        vi = off_v + idx
        pi = off_p + i0 * n + j0 + 1
        v_data[vi] = v_data[vi] + α * conj(p_data[pi])
        idx += stride
    end
    return nothing
end

function _gpu_bond_axpy_adj_multi_kernel!(
        v_data, p_data, α,
        meta::CUDA.CuDeviceVector{Int64},
        nb::Int, total_n::Int,
    )
    idx = Int64((Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x))
    stride = Int64(Int(gridDim().x) * Int(blockDim().x))
    total64 = Int64(total_n)
    @inbounds while idx <= total64
        b = _find_bond_block(idx, meta, nb)
        prev = b == 1 ? Int64(0) : meta[b - 1]
        p = Int(idx - prev - Int64(1))
        ov = Int(meta[nb + b])
        op = Int(meta[2 * nb + b])
        m = Int(meta[3 * nb + b])
        n = Int(meta[4 * nb + b])
        j0, i0 = divrem(p, m)
        vi = ov + p + 1
        pi = op + i0 * n + j0 + 1
        v_data[vi] = v_data[vi] + α * conj(p_data[pi])
        idx += stride
    end
    return nothing
end

function _gpu_tensor_inner_direct(x::_CuKrylovTensorMap, y::_CuKrylovTensorMap, ::Type{T_out}) where {T_out}
    n = length(x.data)
    n == 0 && return zero(T_out)
    is_complex = T_out <: Complex
    threads = 256
    nblocks = clamp(cld(n, threads * 4), 1, _KRYLOV_REDUCE_MAX_BLOCKS)
    n_scalars = is_complex ? 2 * nblocks : nblocks
    w = _krylov_weights_for(y)
    block_ends, block_weights = isnothing(w) ? (nothing, nothing) : w
    key, sc = _checkout_reduce_scratch()
    try
        CUDA.@cuda threads = threads blocks = nblocks _gpu_krylov_inner_kernel!(
            sc.dev, x.data, y.data, block_ends, block_weights, n, Val(is_complex)
        )
        copyto!(sc.host, 1, sc.dev, 1, n_scalars)
        if is_complex
            s_re = 0.0
            s_im = 0.0
            @inbounds for b in 1:nblocks
                s_re += sc.host[2 * b - 1]
                s_im += sc.host[2 * b]
            end
            return convert(T_out, complex(s_re, s_im))
        else
            s_re = 0.0
            @inbounds for b in 1:nblocks
                s_re += sc.host[b]
            end
            return convert(T_out, s_re)
        end
    finally
        _checkin_reduce_scratch!(key, sc)
    end
end

function MPSKit._inner_tensor(x::TensorMap, y::TensorMap)
    if x.data isa CuVector && y.data isa CuVector &&
            TensorKit.space(x) == TensorKit.space(y) &&
            TensorKit.InnerProductStyle(x) === TensorKit.EuclideanInnerProduct() &&
            VectorInterface.scalartype(x) <: _GPUKrylovScalar &&
            VectorInterface.scalartype(y) <: _GPUKrylovScalar
        return _gpu_tensor_inner_direct(x, y, VectorInterface.promote_inner(x, y))
    end
    return VectorInterface.inner(x, y)
end

function _gpu_bond_trace(v_rem::_CuKrylovTensorMap, l_mat::_CuKrylovTensorMap, ::Type{T_out}) where {T_out}
    bs_v = TensorKit.blockstructure(TensorKit.space(v_rem))
    isempty(bs_v) && return zero(T_out)
    is_complex = T_out <: Complex
    threads = 256
    if length(bs_v) == 1
        c, (dims_v, r_v) = first(pairs(bs_v))
        isempty(r_v) && return zero(T_out)
        bs_l = TensorKit.blockstructure(TensorKit.space(l_mat))
        found, tok = TensorKit.gettoken(bs_l, c)
        found || return zero(T_out)
        (_, r_l) = TensorKit.gettokenvalue(bs_l, tok)
        isempty(r_l) && return zero(T_out)
        m, n = dims_v[1], dims_v[2]
        total = m * n
        nblocks = clamp(cld(total, threads * 4), 1, _KRYLOV_REDUCE_MAX_BLOCKS)
        n_scalars = is_complex ? 2 * nblocks : nblocks
        wc = Float64(TensorKit.dim(c))
        key, sc = _checkout_reduce_scratch()
        try
            CUDA.@cuda threads = threads blocks = nblocks _gpu_bond_trace_1_kernel!(
                sc.dev, v_rem.data, l_mat.data,
                first(r_v) - 1, first(r_l) - 1, m, n, wc, Val(is_complex)
            )
            copyto!(sc.host, 1, sc.dev, 1, n_scalars)
            if is_complex
                s_re = 0.0
                s_im = 0.0
                @inbounds for b in 1:nblocks
                    s_re += sc.host[2 * b - 1]
                    s_im += sc.host[2 * b]
                end
                return convert(T_out, complex(s_re, s_im))
            else
                s_re = 0.0
                @inbounds for b in 1:nblocks
                    s_re += sc.host[b]
                end
                return convert(T_out, s_re)
            end
        finally
            _checkin_reduce_scratch!(key, sc)
        end
    end

    meta = _bond_transpose_meta_for(v_rem, l_mat)
    meta.total_n == 0 && return zero(T_out)
    nblocks = clamp(cld(meta.total_n, threads * 4), 1, _KRYLOV_REDUCE_MAX_BLOCKS)
    n_scalars = is_complex ? 2 * nblocks : nblocks
    key, sc = _checkout_reduce_scratch()
    try
        CUDA.@cuda threads = threads blocks = nblocks _gpu_bond_trace_multi_kernel!(
            sc.dev, v_rem.data, l_mat.data,
            meta.d_meta, meta.d_weights, meta.nb, meta.total_n, Val(is_complex)
        )
        copyto!(sc.host, 1, sc.dev, 1, n_scalars)
        if is_complex
            s_re = 0.0
            s_im = 0.0
            @inbounds for b in 1:nblocks
                s_re += sc.host[2 * b - 1]
                s_im += sc.host[2 * b]
            end
            return convert(T_out, complex(s_re, s_im))
        else
            s_re = 0.0
            @inbounds for b in 1:nblocks
                s_re += sc.host[b]
            end
            return convert(T_out, s_re)
        end
    finally
        _checkin_reduce_scratch!(key, sc)
    end
end

function MPSKit._gpu_regularize_bond!(
        v::TensorMap, lvec::AbstractTensorMap, rvec::AbstractTensorMap
    )
    v.data isa CuVector || return nothing
    TensorKit.BraidingStyle(TensorKit.sectortype(v)) isa TensorKit.Bosonic || return nothing
    TensorKit.InnerProductStyle(v) === TensorKit.EuclideanInnerProduct() || return nothing
    l_adj = lvec isa TensorKit.AdjointTensorMap
    r_adj = rvec isa TensorKit.AdjointTensorMap
    lp = l_adj ? parent(lvec) : lvec
    rp = r_adj ? parent(rvec) : rvec
    (lp isa TensorMap && lp.data isa CuVector && rp isa TensorMap && rp.data isa CuVector) || return nothing

    Tv = TensorKit.scalartype(v)
    Tl = TensorKit.scalartype(lp)
    Tr = TensorKit.scalartype(rp)
    (Tv <: _GPUKrylovScalar && Tl <: _GPUKrylovScalar && Tr <: _GPUKrylovScalar) || return nothing
    T_λ = promote_type(Tv, Tl)
    promote_type(Tv, T_λ, Tr) <: Tv || return nothing

    r_adj && (v.data === rp.data) && return nothing

    v_rem = TensorKit.removeunit(TensorKit.removeunit(v, 3), 2)
    (TensorKit.codomain(lvec) == TensorKit.domain(v_rem) &&
        TensorKit.domain(lvec) == TensorKit.codomain(v_rem) &&
        TensorKit.space(rvec) == TensorKit.space(v_rem) &&
        TensorKit.insertleftunit(
            TensorKit.insertrightunit(
                TensorKit.space(rvec), 1; dual = TensorKit.isdual(TensorKit.space(v, 2))
            ), 3
        ) == TensorKit.space(v)) || return nothing

    n_v = length(v.data)
    n_v == 0 && return v

    λ = l_adj ? _gpu_tensor_inner_direct(lp, v_rem, T_λ) : _gpu_bond_trace(v_rem, lp, T_λ)
    α = convert(Tv, -λ)
    iszero(α) && return v

    threads = 256
    if !r_adj
        blocks = min(cld(n_v, threads), 4096)
        CUDA.@cuda threads = threads blocks = blocks _gpu_vec_axpby_kernel!(
            v.data, v.data, rp.data, α, one(Tv), n_v, Val(1)
        )
        return v
    end

    bs_v = TensorKit.blockstructure(TensorKit.space(v_rem))
    isempty(bs_v) && return v
    if length(bs_v) == 1
        c, (dims_v, r_v) = first(pairs(bs_v))
        isempty(r_v) && return v
        bs_p = TensorKit.blockstructure(TensorKit.space(rp))
        found, tok = TensorKit.gettoken(bs_p, c)
        found || return v
        (_, r_p) = TensorKit.gettokenvalue(bs_p, tok)
        isempty(r_p) && return v
        m, n = dims_v[1], dims_v[2]
        total = m * n
        blocks = min(cld(total, threads), 4096)
        CUDA.@cuda threads = threads blocks = blocks _gpu_bond_axpy_adj_1_kernel!(
            v.data, rp.data, α, first(r_v) - 1, first(r_p) - 1, m, n
        )
        return v
    end

    meta = _bond_transpose_meta_for(v_rem, rp)
    meta.total_n == 0 && return v
    blocks = min(cld(meta.total_n, threads), 4096)
    CUDA.@cuda threads = threads blocks = blocks _gpu_bond_axpy_adj_multi_kernel!(
        v.data, rp.data, α, meta.d_meta, meta.nb, meta.total_n
    )
    return v
end
