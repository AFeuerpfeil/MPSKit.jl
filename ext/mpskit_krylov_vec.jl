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

struct _KrylovReduceScratch
    ctx::CUDA.CuContext
    dev::CuVector{Float64, CUDA.DeviceMemory}
    host_buf::_PinnedHostBuf{Float64}
    host::Vector{Float64}
end

const _KRYLOV_REDUCE_POOL = Dict{Tuple{UInt, UInt}, Vector{_KrylovReduceScratch}}()
const _KRYLOV_REDUCE_LOCK = ReentrantLock()

function _krylov_weights_for(t::TensorMap)
    TensorKit.FusionStyle(TensorKit.sectortype(t)) isa TensorKit.UniqueFusion && return nothing
    ctx_id = _cuda_ctx_id()
    sp = TensorKit.space(t)
    key = (ctx_id, sp)
    @lock _KRYLOV_WEIGHTS_LOCK begin
        entry = get(_KRYLOV_WEIGHTS_CACHE, key, nothing)
        if !isnothing(entry)
            _KRYLOV_WEIGHTS_TICK[] += 1
            entry.last_used = _KRYLOV_WEIGHTS_TICK[]
            return entry.weights
        end
    end

    n = length(t.data)
    n == 0 && return nothing
    raw_blocks = Tuple{Int64, Int64, Float64}[]
    for (c, (_, r)) in pairs(TensorKit.blockstructure(sp))
        isempty(r) && continue
        push!(raw_blocks, (Int64(first(r)), Int64(last(r)), Float64(TensorKit.dim(c))))
    end
    if isempty(raw_blocks)
        return nothing
    end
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
        # Allocate and synchronize on default_stream() so short-lived capture streams cannot dangle.
        if isdefined(CUDA, :is_capturing) && CUDA.is_capturing()
            (
                CuVector{Int64, CUDA.DeviceMemory}(ends_host),
                CuVector{Float64, CUDA.DeviceMemory}(weights_host),
            )
        else
            CUDA.stream!(CUDA.default_stream()) do
                d_ends = CuVector{Int64, CUDA.DeviceMemory}(undef, length(ends_host))
                d_weights = CuVector{Float64, CUDA.DeviceMemory}(undef, length(weights_host))
                copyto!(d_ends, ends_host)
                copyto!(d_weights, weights_host)
                CUDA.synchronize(CUDA.default_stream())
                (d_ends, d_weights)
            end
        end
    end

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

function _free_reduce_scratch!(sc::_KrylovReduceScratch; sync::Bool = false)::Nothing
    if sync
        _sync_context!(sc.ctx) || return nothing
    end
    _free_pinned_buf!(sc.host_buf)
    if _cuda_ctx_isvalid(sc.ctx)
        _with_valid_ctx(sc.ctx) do
            _safe_unsafe_free!(sc.dev)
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
                if _cuda_ctx_isvalid(cand.ctx) && !cand.host_buf.freed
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
        sc = _KrylovReduceScratch(ctx, dev, host_buf, host_buf.data)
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

function _reclaim_reduce_scratch!()::Nothing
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

    acc = _warp_sum_f64(acc)
    nz_f = TrackNZ ? _warp_sum_f64(nz ? 1.0 : 0.0) : 0.0
    shared = CUDA.CuStaticSharedArray(Float64, 64)
    wid, lane = fldmod1(tid, 32)
    if lane == 1
        @inbounds shared[wid] = acc
        if TrackNZ
            @inbounds shared[32 + wid] = nz_f
        end
    end
    CUDA.sync_threads()
    if wid == 1
        nwarps = fld1(bdim, 32)
        acc = lane <= nwarps ? (@inbounds shared[lane]) : 0.0
        acc = _warp_sum_f64(acc)
        if TrackNZ
            nz_f = lane <= nwarps ? (@inbounds shared[32 + lane]) : 0.0
            nz_f = _warp_sum_f64(nz_f)
        end
        if lane == 1
            b = Int(blockIdx().x)
            if TrackNZ
                @inbounds partial[2 * b - 1] = acc
                @inbounds partial[2 * b] = nz_f
            else
                @inbounds partial[b] = acc
            end
        end
    end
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

    acc_re = _warp_sum_f64(acc_re)
    if IsComplex
        acc_im = _warp_sum_f64(acc_im)
    end

    shared = CUDA.CuStaticSharedArray(Float64, 64)
    wid, lane = fldmod1(tid, 32)
    if lane == 1
        @inbounds shared[wid] = acc_re
        if IsComplex
            @inbounds shared[32 + wid] = acc_im
        end
    end
    CUDA.sync_threads()
    if wid == 1
        nwarps = fld1(bdim, 32)
        acc_re = lane <= nwarps ? (@inbounds shared[lane]) : 0.0
        acc_re = _warp_sum_f64(acc_re)
        if IsComplex
            acc_im = lane <= nwarps ? (@inbounds shared[32 + lane]) : 0.0
            acc_im = _warp_sum_f64(acc_im)
        end
        if lane == 1
            b = Int(blockIdx().x)
            if IsComplex
                @inbounds partial[2 * b - 1] = acc_re
                @inbounds partial[2 * b] = acc_im
            else
                @inbounds partial[b] = acc_re
            end
        end
    end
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

TensorKit.space(v::GPUKrylovVec) = TensorKit.space(v.tensor)
TensorKit.storagetype(::Type{GPUKrylovVec{T, W}}) where {T, W} = TensorKit.storagetype(T)
VectorInterface.scalartype(::Type{GPUKrylovVec{T, W}}) where {T, W} = VectorInterface.scalartype(T)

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

VectorInterface.scale(v::GPUKrylovVec, α::Number) = GPUKrylovVec(scale(v.tensor, α), v.weights)
VectorInterface.scale!(v::GPUKrylovVec, α::Number) = (scale!(v.tensor, α); v)
VectorInterface.scale!(y::GPUKrylovVec, x::GPUKrylovVec, α::Number) = (scale!(y.tensor, x.tensor, α); y)
function VectorInterface.scale!!(v::GPUKrylovVec, α::Number)
    t = scale!!(v.tensor, α)
    return t === v.tensor ? v : GPUKrylovVec(t, v.weights)
end
function VectorInterface.scale!!(y::GPUKrylovVec, x::GPUKrylovVec, α::Number)
    t = scale!!(y.tensor, x.tensor, α)
    return t === y.tensor ? y : GPUKrylovVec(t, y.weights)
end

function VectorInterface.add(y::GPUKrylovVec, x::GPUKrylovVec, α::Number = One(), β::Number = One())
    return GPUKrylovVec(add(y.tensor, x.tensor, α, β), y.weights)
end
function VectorInterface.add!(y::GPUKrylovVec, x::GPUKrylovVec, α::Number = One(), β::Number = One())
    add!(y.tensor, x.tensor, α, β)
    return y
end
function VectorInterface.add!!(y::GPUKrylovVec, x::GPUKrylovVec, α::Number = One(), β::Number = One())
    t = add!!(y.tensor, x.tensor, α, β)
    return t === y.tensor ? y : GPUKrylovVec(t, y.weights)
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
            return !has_nz ? 0.0 :
                ((isinf(s) || s < 1.0e-290) ? Float64(LinearAlgebra.norm(x.tensor, 2)) : sqrt(s))
        else
            copyto!(sc.host, 1, sc.dev, 1, nblocks)
            s = 0.0
            @inbounds for b in 1:nblocks
                s += sc.host[b]
            end
            return convert(T_out, sqrt(s))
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
