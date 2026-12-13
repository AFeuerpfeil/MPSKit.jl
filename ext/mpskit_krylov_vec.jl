# GPUKrylovVec & GPUKrylovOperator: 1-launch Float64-accumulated inner/norm for KrylovKit.
# Eliminates per-sector serial cuBLAS calls and N_sectors D2H syncs on SU2Irrep and prevents
# Float32 Krylov accumulation loss on Trivial / U1Irrep / SU2Irrep.

const _KRYLOV_WEIGHTS_MAX = 256
const _KRYLOV_REDUCE_MAX_BLOCKS = 256
const _KRYLOV_REDUCE_BUF_LEN = 2 * _KRYLOV_REDUCE_MAX_BLOCKS
const _KRYLOV_REDUCE_MAX_KEYS = 64
const _KRYLOV_REDUCE_MAX_PER_KEY = 4

mutable struct _KrylovWeightsEntry
    const weights::CuVector{Float32, CUDA.DeviceMemory}
    last_used::Int
end

const _KRYLOV_WEIGHTS_CACHE = Dict{Tuple{UInt, Any}, _KrylovWeightsEntry}()
const _KRYLOV_WEIGHTS_TICK = Ref(0)
const _KRYLOV_WEIGHTS_LOCK = ReentrantLock()

struct _KrylovReduceScratch
    dev::CuVector{Float64, CUDA.DeviceMemory}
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
    w_host = Vector{Float32}(undef, n)
    fill!(w_host, 1.0f0)
    for (c, (_, r)) in pairs(TensorKit.blockstructure(sp))
        @inbounds w_host[r] .= Float32(TensorKit.dim(c))
    end
    # Allocate and synchronize on default_stream() so short-lived capture streams cannot dangle.
    w = if isdefined(CUDA, :is_capturing) && CUDA.is_capturing()
        CuVector{Float32, CUDA.DeviceMemory}(w_host)
    else
        CUDA.stream!(CUDA.default_stream()) do
            arr = CuVector{Float32, CUDA.DeviceMemory}(undef, n)
            copyto!(arr, w_host)
            CUDA.synchronize(CUDA.default_stream())
            arr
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

function _checkout_reduce_scratch()
    key = (_cuda_ctx_id(), _cuda_stream_id())
    sc = @lock _KRYLOV_REDUCE_LOCK begin
        stack = get(_KRYLOV_REDUCE_POOL, key, nothing)
        (!isnothing(stack) && !isempty(stack)) ? pop!(stack) : nothing
    end
    if isnothing(sc)
        sc = _KrylovReduceScratch(
            CuVector{Float64, CUDA.DeviceMemory}(undef, _KRYLOV_REDUCE_BUF_LEN),
            Vector{Float64}(undef, _KRYLOV_REDUCE_BUF_LEN),
        )
    end
    return key, sc
end

function _checkin_reduce_scratch!(key::Tuple{UInt, UInt}, sc::_KrylovReduceScratch)
    key[1] == _cuda_ctx_id() || return nothing
    @lock _KRYLOV_REDUCE_LOCK begin
        stack = get(_KRYLOV_REDUCE_POOL, key, nothing)
        if isnothing(stack)
            if length(_KRYLOV_REDUCE_POOL) >= _KRYLOV_REDUCE_MAX_KEYS
                pop!(_KRYLOV_REDUCE_POOL)
            end
            _KRYLOV_REDUCE_POOL[key] = _KrylovReduceScratch[sc]
        elseif length(stack) < _KRYLOV_REDUCE_MAX_PER_KEY
            push!(stack, sc)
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

function _gpu_krylov_norm2_kernel!(
        partial::CUDA.CuDeviceVector{Float64},
        x::CUDA.CuDeviceVector{T},
        weights::Union{Nothing, CUDA.CuDeviceVector{Float32}},
        n::Int,
    ) where {T}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    idx = (Int(blockIdx().x) - 1) * bdim + tid
    stride = Int(gridDim().x) * bdim

    acc = 0.0
    if weights === nothing
        @inbounds while idx <= n
            acc += _f64_abs2(x[idx])
            idx += stride
        end
    else
        @inbounds while idx <= n
            acc += Float64(weights[idx]) * _f64_abs2(x[idx])
            idx += stride
        end
    end

    acc = _warp_sum_f64(acc)
    shared = CUDA.CuStaticSharedArray(Float64, 32)
    wid, lane = fldmod1(tid, 32)
    if lane == 1
        @inbounds shared[wid] = acc
    end
    CUDA.sync_threads()
    if wid == 1
        nwarps = fld1(bdim, 32)
        acc = lane <= nwarps ? (@inbounds shared[lane]) : 0.0
        acc = _warp_sum_f64(acc)
        if lane == 1
            @inbounds partial[Int(blockIdx().x)] = acc
        end
    end
    return nothing
end

function _gpu_krylov_inner_kernel!(
        partial::CUDA.CuDeviceVector{Float64},
        x::CUDA.CuDeviceVector{Tx},
        y::CUDA.CuDeviceVector{Ty},
        weights::Union{Nothing, CUDA.CuDeviceVector{Float32}},
        n::Int,
        ::Val{IsComplex},
    ) where {Tx, Ty, IsComplex}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    idx = (Int(blockIdx().x) - 1) * bdim + tid
    stride = Int(gridDim().x) * bdim

    acc_re = 0.0
    acc_im = 0.0
    if weights === nothing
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
        @inbounds while idx <= n
            vx = x[idx]
            vy = y[idx]
            w = Float64(weights[idx])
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

    shared_re = CUDA.CuStaticSharedArray(Float64, 32)
    shared_im = CUDA.CuStaticSharedArray(Float64, 32)
    wid, lane = fldmod1(tid, 32)
    if lane == 1
        @inbounds shared_re[wid] = acc_re
        if IsComplex
            @inbounds shared_im[wid] = acc_im
        end
    end
    CUDA.sync_threads()
    if wid == 1
        nwarps = fld1(bdim, 32)
        acc_re = lane <= nwarps ? (@inbounds shared_re[lane]) : 0.0
        acc_re = _warp_sum_f64(acc_re)
        if IsComplex
            acc_im = lane <= nwarps ? (@inbounds shared_im[lane]) : 0.0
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

struct GPUKrylovVec{T <: TensorMap, W <: Union{Nothing, CuVector{Float32, CUDA.DeviceMemory}}}
    tensor::T
    weights::W
end

struct GPUKrylovOperator{O, W <: Union{Nothing, CuVector{Float32, CUDA.DeviceMemory}}}
    op::O
    weights::W
end

@inline (op::GPUKrylovOperator)(v::GPUKrylovVec) = GPUKrylovVec(op.op(v.tensor), op.weights)
@inline (op::GPUKrylovOperator)(v::GPUKrylovVec, t::Number) = GPUKrylovVec(op.op(v.tensor, t), op.weights)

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
function MPSKit.detach_scratch(v::GPUKrylovVec, buffer::MPSKit.BufferAllocator)
    t = MPSKit.detach_scratch(v.tensor, buffer)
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
    key, sc = _checkout_reduce_scratch()
    try
        CUDA.@cuda threads = threads blocks = nblocks _gpu_krylov_inner_kernel!(
            sc.dev, x.tensor.data, y.tensor.data, w, n, Val(is_complex)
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
    key, sc = _checkout_reduce_scratch()
    try
        CUDA.@cuda threads = threads blocks = nblocks _gpu_krylov_norm2_kernel!(
            sc.dev, x.tensor.data, x.weights, n
        )
        copyto!(sc.host, 1, sc.dev, 1, nblocks)
        s = 0.0
        @inbounds for b in 1:nblocks
            s += sc.host[b]
        end
        return convert(T_out, sqrt(s))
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

function MPSKit._wrap_krylov_problem(op, x₀::TensorMap)
    _can_wrap_krylov_vec(x₀) || return (op, x₀)
    w = _krylov_weights_for(x₀)
    return GPUKrylovOperator(op, w), GPUKrylovVec(x₀, w)
end

MPSKit._unwrap_krylov_vec(v::GPUKrylovVec) = v.tensor
