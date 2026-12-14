# Bounded LRU CuTensorPlan cache backend (optional `cuTENSOR` via `TensorOperationscuTENSORExt`).
# Zero hard dependency on `cuTENSOR` or `Strided`.

const _CUTENSOR_MAX_ALIGNMENT = UInt(256)
const _OP_TAG_PERMUTE = UInt8(0x01)
const _OP_TAG_BINARY = UInt8(0x02)
const _OP_TAG_CONTRACT = UInt8(0x03)
const _OP_TAG_TRACE = UInt8(0x04)

@inline _cutensor_ext() = Base.get_extension(TensorOperations, :TensorOperationscuTENSORExt)

@inline function _cutensor_alignment(A)
    return gcd(_CUTENSOR_MAX_ALIGNMENT, convert(UInt, pointer(A)))
end

@inline function _cuda_ctx()
    return isdefined(CUDA, :context) ? CUDA.context() : CUDA.current_context()
end

@inline function _cuda_ctx_id()
    return UInt(_cuda_ctx().handle)
end

@inline function _cuda_ctx_isvalid(ctx::CUDA.CuContext)
    cc = CUDA.CUDACore
    return isdefined(cc, :isvalid) ? cc.isvalid(ctx) : true
end

@inline function _cuda_stream_id()
    return UInt(CUDA.stream().handle)
end

@inline function _cutensor_op(ct::Module, A, conjA::Bool)
    return (eltype(A) <: Real || !xor(conjA, A.op === conj)) ? ct.OP_IDENTITY : ct.OP_CONJ
end

mutable struct _CuTensorPlanEntry
    plan::Any
    const stream_id::UInt
    last_used::Int
end

mutable struct CuTensorPlanCache
    const plans::Dict{Any, _CuTensorPlanEntry}
    const scalar_refs::Dict{Any, Any}
    const lock::ReentrantLock
    const max_entries::Int
    const max_scalar_refs::Int
    tick::Int
    hits::Int
    misses::Int
    evictions::Int
end

CuTensorPlanCache(max_entries::Int = 512, max_scalar_refs::Int = max(64, max_entries)) =
    CuTensorPlanCache(
        Dict{Any, _CuTensorPlanEntry}(), Dict{Any, Any}(), ReentrantLock(),
        max_entries, max_scalar_refs, 0, 0, 0, 0,
    )

function _get_scalar_ref!(cache::CuTensorPlanCache, ::Type{T}, val) where {T <: Number}
    v = convert(T, val)
    key = (_cuda_ctx_id(), T, v)
    @lock cache.lock begin
        ref = get(cache.scalar_refs, key, nothing)
        !isnothing(ref) && return ref
    end
    capturing = isdefined(CUDA, :is_capturing) && CUDA.is_capturing()
    ref = if capturing
        CUDA.CuRef{T}(v)
    else
        # Allocate and synchronize on default_stream() so `ref.buf` is never tied to a short-lived
        # capture stream that may be finalized before `ref`, and is immediately visible to all streams.
        CUDA.stream!(CUDA.default_stream()) do
            r = CUDA.CuRef{T}(v)
            CUDA.synchronize(CUDA.default_stream())
            r
        end
    end
    return @lock cache.lock begin
        existing = get(cache.scalar_refs, key, nothing)
        !isnothing(existing) && return existing
        if cache.max_scalar_refs > 0 && length(cache.scalar_refs) >= cache.max_scalar_refs
            # Drop reference for GC finalization to avoid premature cross-stream unsafe_free!.
            pop!(cache.scalar_refs)
        end
        cache.scalar_refs[key] = ref
        ref
    end
end

const _CublasGemmFloat = Union{Float32, Float64, ComplexF32, ComplexF64}

@inline function _cublas_gemm_call!(
        h, m::Int64, n::Int64, k::Int64,
        alpha_r, A, lda::Int64, B, ldb::Int64,
        beta_r, C, ldc::Int64, ::Type{Float32},
    )
    if CUDA.cuBLAS.version() >= v"12.0"
        CUDA.cuBLAS.cublasSgemm_v2_64(h, 'N', 'N', m, n, k, alpha_r, A, lda, B, ldb, beta_r, C, ldc)
    else
        CUDA.cuBLAS.cublasSgemm_v2(h, 'N', 'N', Cint(m), Cint(n), Cint(k), alpha_r, A, Cint(lda), B, Cint(ldb), beta_r, C, Cint(ldc))
    end
    return C
end
@inline function _cublas_gemm_call!(
        h, m::Int64, n::Int64, k::Int64,
        alpha_r, A, lda::Int64, B, ldb::Int64,
        beta_r, C, ldc::Int64, ::Type{Float64},
    )
    if CUDA.cuBLAS.version() >= v"12.0"
        CUDA.cuBLAS.cublasDgemm_v2_64(h, 'N', 'N', m, n, k, alpha_r, A, lda, B, ldb, beta_r, C, ldc)
    else
        CUDA.cuBLAS.cublasDgemm_v2(h, 'N', 'N', Cint(m), Cint(n), Cint(k), alpha_r, A, Cint(lda), B, Cint(ldb), beta_r, C, Cint(ldc))
    end
    return C
end
@inline function _cublas_gemm_call!(
        h, m::Int64, n::Int64, k::Int64,
        alpha_r, A, lda::Int64, B, ldb::Int64,
        beta_r, C, ldc::Int64, ::Type{ComplexF32},
    )
    if CUDA.cuBLAS.version() >= v"12.0"
        CUDA.cuBLAS.cublasCgemm_v2_64(h, 'N', 'N', m, n, k, alpha_r, A, lda, B, ldb, beta_r, C, ldc)
    else
        CUDA.cuBLAS.cublasCgemm_v2(h, 'N', 'N', Cint(m), Cint(n), Cint(k), alpha_r, A, Cint(lda), B, Cint(ldb), beta_r, C, Cint(ldc))
    end
    return C
end
@inline function _cublas_gemm_call!(
        h, m::Int64, n::Int64, k::Int64,
        alpha_r, A, lda::Int64, B, ldb::Int64,
        beta_r, C, ldc::Int64, ::Type{ComplexF64},
    )
    if CUDA.cuBLAS.version() >= v"12.0"
        CUDA.cuBLAS.cublasZgemm_v2_64(h, 'N', 'N', m, n, k, alpha_r, A, lda, B, ldb, beta_r, C, ldc)
    else
        CUDA.cuBLAS.cublasZgemm_v2(h, 'N', 'N', Cint(m), Cint(n), Cint(k), alpha_r, A, Cint(lda), B, Cint(ldb), beta_r, C, Cint(ldc))
    end
    return C
end

function _zero_cu_matrix!(C::AbstractMatrix{T}) where {T}
    isempty(C) && return C
    if stride(C, 1) == 1 && stride(C, 2) == size(C, 1) && isdefined(CUDA, :cuMemsetD8Async)
        CUDA.cuMemsetD8Async(pointer(C), UInt8(0), sizeof(T) * length(C), CUDA.stream())
    elseif stride(C, 1) == 1 && stride(C, 2) == size(C, 1) && isdefined(CUDA.CUDACore, :cuMemsetD8Async)
        CUDA.CUDACore.cuMemsetD8Async(pointer(C), UInt8(0), sizeof(T) * length(C), CUDA.stream())
    else
        fill!(C, zero(T))
    end
    return C
end

function _get_or_create_plan!(creator::F, cache::CuTensorPlanCache, key) where {F}
    @lock cache.lock begin
        entry = get(cache.plans, key, nothing)
        if !isnothing(entry)
            cache.tick += 1
            entry.last_used = cache.tick
            cache.hits += 1
            return entry.plan
        end
    end

    plan = creator()

    cur_stream_id = _cuda_stream_id()
    @lock cache.lock begin
        existing = get(cache.plans, key, nothing)
        if !isnothing(existing)
            CUDA.unsafe_free!(plan)
            cache.tick += 1
            existing.last_used = cache.tick
            cache.hits += 1
            return existing.plan
        end
        if cache.max_entries > 0 && length(cache.plans) >= cache.max_entries
            same_key = nothing
            same_tick = typemax(Int)
            any_key = nothing
            any_tick = typemax(Int)
            for (k, v) in cache.plans
                if v.stream_id == cur_stream_id && v.last_used < same_tick
                    same_tick = v.last_used
                    same_key = k
                end
                if v.last_used < any_tick
                    any_tick = v.last_used
                    any_key = k
                end
            end
            if !isnothing(same_key)
                evicted = pop!(cache.plans, same_key)
                CUDA.unsafe_free!(evicted.plan)
                cache.evictions += 1
            elseif !isnothing(any_key)
                # Foreign-stream entry: drop reference for GC finalization to avoid cross-stream UAF.
                pop!(cache.plans, any_key)
                cache.evictions += 1
            end
        end
        cache.tick += 1
        cache.plans[key] = _CuTensorPlanEntry(plan, cur_stream_id, cache.tick)
        cache.misses += 1
        return plan
    end
end

"""
    CachedCuTENSORBackend(; max_entries = 512) <: TensorOperations.AbstractBackend

`TensorOperations.AbstractBackend` that caches `cuTENSOR.CuTensorPlan` objects (and their
`plan.workspace` buffers) keyed on `(ctx_id, stream_id, op_tag, eltypes, sizes, strides,
aligns, ops, perm_tuple)` with `align = gcd(256, ptr)`.

Avoids per-call `cutensorCreatePlan` / `unsafe_free!` churn across repeated Krylov matvecs and
enables `cuTENSOR` operations inside `CUDA.capture`. Falls back cleanly to
`TensorOperations.DefaultBackend()` if `cuTENSOR` is not loaded.
"""
struct CachedCuTENSORBackend <: TensorOperations.AbstractBackend
    cache::CuTensorPlanCache
end
CachedCuTENSORBackend(; max_entries::Int = 512) = CachedCuTENSORBackend(CuTensorPlanCache(max_entries))

function cache_stats(backend::CachedCuTENSORBackend)
    c = backend.cache
    return @lock c.lock (; hits = c.hits, misses = c.misses, evictions = c.evictions, size = length(c.plans))
end

function MPSKit.release!(backend::CachedCuTENSORBackend)
    c = backend.cache
    cur_stream_id = _cuda_stream_id()
    @lock c.lock begin
        for entry in values(c.plans)
            # Free same-stream plans immediately; leave foreign-stream plans to GC finalizers.
            entry.stream_id == cur_stream_id && CUDA.unsafe_free!(entry.plan)
        end
        empty!(c.plans)
        empty!(c.scalar_refs)
    end
    return backend
end

function Base.show(io::IO, backend::CachedCuTENSORBackend)
    st = cache_stats(backend)
    print(
        io, "CachedCuTENSORBackend(size=", st.size, "/", backend.cache.max_entries,
        ", hits=", st.hits, ", misses=", st.misses, ", evictions=", st.evictions, ")"
    )
    return nothing
end

const _DEFAULT_CUTENSOR_BACKEND = Ref{Union{Nothing, CachedCuTENSORBackend}}(nothing)
const _DEFAULT_CUTENSOR_LOCK = ReentrantLock()

function _cached_cutensor_backend(; max_entries::Int = 512, shared::Bool = true)
    isnothing(_cutensor_ext()) && return TensorOperations.DefaultBackend()
    shared || return CachedCuTENSORBackend(; max_entries)
    return @lock _DEFAULT_CUTENSOR_LOCK begin
        b = _DEFAULT_CUTENSOR_BACKEND[]
        if isnothing(b)
            b = CachedCuTENSORBackend(; max_entries)
            _DEFAULT_CUTENSOR_BACKEND[] = b
        end
        b
    end
end

function _copy_convert_kernel!(dst, src, len::Int)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if i <= len
        @inbounds dst[i] = convert(eltype(dst), src[i])
    end
    return nothing
end

@inline function _launch_copy_convert!(dst_arr::CuArray, src_vec, len::Int)
    len == 0 && return nothing
    threads = min(256, len)
    blocks = cld(len, threads)
    CUDA.@cuda threads = threads blocks = blocks _copy_convert_kernel!(
        reshape(dst_arr, len), src_vec, len
    )
    return nothing
end

@inline function _is_dense_cu_strided(X)
    P = X.parent
    P isa CuArray || return false
    (eltype(X) <: Real || X.op === identity) || return false
    expected = 1
    for (s, st) in zip(size(X), strides(X))
        if s > 1
            st == expected || return false
            expected *= s
        end
    end
    len = length(X)
    return len == 0 || (X.offset >= 0 && X.offset + len <= length(P))
end

@inline function _alloc_cu_temp(
        ::Type{T}, sz::NTuple{N, Int}, ::Type{M}, allocator::TensorOperations.BufferAllocator{<:CuArray}
    ) where {T, N, M}
    return TensorOperations.tensoralloc(CuArray{T, N}, sz, Val(true), allocator), true
end
@inline function _alloc_cu_temp(::Type{T}, sz::NTuple{N, Int}, ::Type{M}, allocator) where {T, N, M}
    return CuArray{T, N, M}(undef, sz), false
end
@inline function _free_cu_temp(arr::CuArray, from_buf::Bool, allocator)
    if from_buf
        TensorOperations.tensorfree!(arr, allocator)
    else
        CUDA.unsafe_free!(arr)
    end
    return nothing
end

function _promote_cu_strided_operand(
        ext::Module, X, ::Type{TC}, backend::CachedCuTENSORBackend, allocator,
    ) where {TC}
    M = _memory_type(X.parent)
    sz = size(X)
    len = length(X)
    dst_arr, dst_buf = _alloc_cu_temp(TC, sz, M, allocator)
    try
        if len > 0
            if _is_dense_cu_strided(X)
                P_vec = reshape(X.parent, length(X.parent))
                src_vec = view(P_vec, (X.offset + 1):(X.offset + len))
                _launch_copy_convert!(dst_arr, src_vec, len)
            else
                TX = eltype(X)
                tmp_tx, tmp_buf = _alloc_cu_temp(TX, sz, M, allocator)
                try
                    _cached_tensoradd!(
                        ext, TensorKit.StridedView(tmp_tx), X,
                        (ntuple(identity, ndims(X)), ()), false,
                        one(TX), zero(TX), backend, allocator,
                    )
                    _launch_copy_convert!(dst_arr, reshape(tmp_tx, len), len)
                finally
                    _free_cu_temp(tmp_tx, tmp_buf, allocator)
                end
            end
        end
    catch
        _free_cu_temp(dst_arr, dst_buf, allocator)
        rethrow()
    end
    return TensorKit.StridedView(dst_arr), dst_arr, dst_buf
end

@inline function _needs_add_promotion(ct::Module, is_perm::Bool, tA::DataType, tC::DataType)
    tA === tC && return false
    tbl = is_perm ? ct.permutation_compute_types : ct.elementwise_binary_compute_types
    return !haskey(tbl, (tA, tC)) && promote_type(tA, tC) === tC
end

@inline function _needs_contract_promotion(ct::Module, tA::DataType, tB::DataType, tC::DataType)
    (tA === tC && tB === tC) && return false
    return !haskey(ct.contraction_compute_types, (tA, tB, tC)) &&
        promote_type(tA, tB) <: tC
end

@inline function _needs_trace_promotion(ct::Module, tA::DataType, tC::DataType)
    tA === tC && return false
    return !haskey(ct.reduction_compute_types, (tA, tC)) && promote_type(tA, tC) === tC
end

function _cached_tensoradd!(
        ext::Module, C, A, pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    ct = ext.cuTENSOR
    is_perm = iszero(β)
    if (C isa ext.CuStridedView && A isa ext.CuStridedView) &&
            _needs_add_promotion(ct, is_perm, eltype(A), eltype(C))
        A_p, A_arr, A_buf = _promote_cu_strided_operand(ext, A, eltype(C), backend, allocator)
        return try
            _cached_tensoradd!(ext, C, A_p, pA, conjA, α, β, backend, allocator)
        finally
            _free_cu_temp(A_arr, A_buf, allocator)
        end
    end
    if !(C isa ext.CuStridedView && A isa ext.CuStridedView) || isempty(C) || isempty(A)
        return TensorOperations.tensoradd!(
            C, A, pA, conjA, α, β, TensorOperations.cuTENSORBackend(), allocator
        )
    end
    opA = _cutensor_op(ct, A, conjA)
    op_tag = is_perm ? _OP_TAG_PERMUTE : _OP_TAG_BINARY
    key = (
        _cuda_ctx_id(), _cuda_stream_id(), op_tag,
        (eltype(A), eltype(C)),
        (size(A), size(C)),
        (strides(A), strides(C)),
        (_cutensor_alignment(A), _cutensor_alignment(C)),
        (UInt32(opA),),
        pA,
    )
    plan = _get_or_create_plan!(backend.cache, key) do
        Ainds, Cinds = collect.(TensorOperations.add_labels(pA))
        if is_perm
            ct.plan_permutation(A, Ainds, opA, C, Cinds)
        else
            ct.plan_elementwise_binary(
                A, Ainds, opA,
                C, Cinds, ct.OP_IDENTITY,
                C, Cinds, ct.OP_ADD,
            )
        end
    end
    if is_perm
        ct.permute!(plan, α, A, C)
    else
        ct.elementwise_binary_execute!(plan, α, A, β, C, C)
    end
    return C
end

function _cached_tensorcontract!(
        ext::Module, C, A, pA::TensorOperations.Index2Tuple, conjA::Bool,
        B, pB::TensorOperations.Index2Tuple, conjB::Bool,
        pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    ct = ext.cuTENSOR
    if (C isa ext.CuStridedView && A isa ext.CuStridedView && B isa ext.CuStridedView) &&
            _needs_contract_promotion(ct, eltype(A), eltype(B), eltype(C))
        TC = eltype(C)
        if eltype(A) !== TC && eltype(B) !== TC
            A_p, A_arr, A_buf = _promote_cu_strided_operand(ext, A, TC, backend, allocator)
            return try
                B_p, B_arr, B_buf = _promote_cu_strided_operand(ext, B, TC, backend, allocator)
                try
                    _cached_tensorcontract!(ext, C, A_p, pA, conjA, B_p, pB, conjB, pAB, α, β, backend, allocator)
                finally
                    _free_cu_temp(B_arr, B_buf, allocator)
                end
            finally
                _free_cu_temp(A_arr, A_buf, allocator)
            end
        elseif eltype(A) !== TC
            A_p, A_arr, A_buf = _promote_cu_strided_operand(ext, A, TC, backend, allocator)
            return try
                _cached_tensorcontract!(ext, C, A_p, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator)
            finally
                _free_cu_temp(A_arr, A_buf, allocator)
            end
        else
            B_p, B_arr, B_buf = _promote_cu_strided_operand(ext, B, TC, backend, allocator)
            return try
                _cached_tensorcontract!(ext, C, A, pA, conjA, B_p, pB, conjB, pAB, α, β, backend, allocator)
            finally
                _free_cu_temp(B_arr, B_buf, allocator)
            end
        end
    end
    if !(C isa ext.CuStridedView && A isa ext.CuStridedView && B isa ext.CuStridedView) ||
            isempty(C) || isempty(A) || isempty(B)
        return TensorOperations.tensorcontract!(
            C, A, pA, conjA, B, pB, conjB, pAB, α, β, TensorOperations.cuTENSORBackend(), allocator
        )
    end
    opA = _cutensor_op(ct, A, conjA)
    opB = _cutensor_op(ct, B, conjB)
    key = (
        _cuda_ctx_id(), _cuda_stream_id(), _OP_TAG_CONTRACT,
        (eltype(A), eltype(B), eltype(C)),
        (size(A), size(B), size(C)),
        (strides(A), strides(B), strides(C)),
        (_cutensor_alignment(A), _cutensor_alignment(B), _cutensor_alignment(C)),
        (UInt32(opA), UInt32(opB)),
        (pA, pB, pAB),
    )
    plan = _get_or_create_plan!(backend.cache, key) do
        Ainds, Binds, Cinds = collect.(TensorOperations.contract_labels(pA, pB, pAB))
        ct.plan_contraction(
            A, Ainds, opA,
            B, Binds, opB,
            C, Cinds, ct.OP_IDENTITY,
            ct.OP_IDENTITY,
        )
    end
    ct.contract!(plan, α, A, B, β, C)
    return C
end

function _cached_tensortrace!(
        ext::Module, C, A, p::TensorOperations.Index2Tuple, q::TensorOperations.Index2Tuple,
        conjA::Bool, α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    ct = ext.cuTENSOR
    if (C isa ext.CuStridedView && A isa ext.CuStridedView) &&
            _needs_trace_promotion(ct, eltype(A), eltype(C))
        A_p, A_arr, A_buf = _promote_cu_strided_operand(ext, A, eltype(C), backend, allocator)
        return try
            _cached_tensortrace!(ext, C, A_p, p, q, conjA, α, β, backend, allocator)
        finally
            _free_cu_temp(A_arr, A_buf, allocator)
        end
    end
    if !(C isa ext.CuStridedView && A isa ext.CuStridedView) || isempty(C) || isempty(A)
        return TensorOperations.tensortrace!(
            C, A, p, q, conjA, α, β, TensorOperations.cuTENSORBackend(), allocator
        )
    end
    opA = _cutensor_op(ct, A, conjA)
    key = (
        _cuda_ctx_id(), _cuda_stream_id(), _OP_TAG_TRACE,
        (eltype(A), eltype(C)),
        (size(A), size(C)),
        (strides(A), strides(C)),
        (_cutensor_alignment(A), _cutensor_alignment(C)),
        (UInt32(opA),),
        (p, q),
    )
    plan = _get_or_create_plan!(backend.cache, key) do
        Ainds, Cinds = collect.(TensorOperations.trace_labels(p, q))
        ext.plan_trace(A, Ainds, opA, C, Cinds, ct.OP_IDENTITY, ct.OP_ADD)
    end
    ct.reduce!(plan, α, A, β, C)
    return C
end

@inline function _to_custrided(ext::Module, A::AbstractArray, ::MPSKit.BufferAllocator)
    return A isa ext.CuStridedView ? (A, true) : ext._custrided(A, TensorOperations.DefaultAllocator())
end
@inline _to_custrided(ext::Module, A::AbstractArray, allocator) = ext._custrided(A, allocator)

function TensorOperations.tensoradd!(
        C::AbstractArray, A::AbstractArray, pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, backend::CachedCuTENSORBackend,
        allocator = TensorOperations.DefaultAllocator(),
    )
    ext = _cutensor_ext()
    if isnothing(ext)
        return TensorOperations.tensoradd!(
            C, A, pA, conjA, α, β, TensorOperations.DefaultBackend(), allocator
        )
    end
    C_cuda, isview = _to_custrided(ext, C, allocator)
    A_cuda, = _to_custrided(ext, A, allocator)
    _cached_tensoradd!(ext, C_cuda, A_cuda, pA, conjA, α, β, backend, allocator)
    isview || copy!(C, C_cuda.parent)
    return C
end

function TensorOperations.tensorcontract!(
        C::AbstractArray,
        A::AbstractArray, pA::TensorOperations.Index2Tuple, conjA::Bool,
        B::AbstractArray, pB::TensorOperations.Index2Tuple, conjB::Bool,
        pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number, backend::CachedCuTENSORBackend,
        allocator = TensorOperations.DefaultAllocator(),
    )
    ext = _cutensor_ext()
    if isnothing(ext)
        return TensorOperations.tensorcontract!(
            C, A, pA, conjA, B, pB, conjB, pAB, α, β, TensorOperations.DefaultBackend(), allocator
        )
    end
    C_cuda, isview = _to_custrided(ext, C, allocator)
    A_cuda, = _to_custrided(ext, A, allocator)
    B_cuda, = _to_custrided(ext, B, allocator)
    _cached_tensorcontract!(
        ext, C_cuda, A_cuda, pA, conjA, B_cuda, pB, conjB, pAB, α, β, backend, allocator
    )
    isview || copy!(C, C_cuda.parent)
    return C
end

function TensorOperations.tensortrace!(
        C::AbstractArray,
        A::AbstractArray, p::TensorOperations.Index2Tuple, q::TensorOperations.Index2Tuple,
        conjA::Bool, α::Number, β::Number, backend::CachedCuTENSORBackend,
        allocator = TensorOperations.DefaultAllocator(),
    )
    ext = _cutensor_ext()
    if isnothing(ext)
        return TensorOperations.tensortrace!(
            C, A, p, q, conjA, α, β, TensorOperations.DefaultBackend(), allocator
        )
    end
    C_cuda, isview = _to_custrided(ext, C, allocator)
    A_cuda, = _to_custrided(ext, A, allocator)
    _cached_tensortrace!(ext, C_cuda, A_cuda, p, q, conjA, α, β, backend, allocator)
    isview || copy!(C, C_cuda.parent)
    return C
end

# Persistent-CuRef cuBLAS GEMM for graph-capture safety on CUDA.jl 6.4.x (`CUBLAS_POINTER_MODE_DEVICE`).
# Reusing cached `CuRef{T}` scalars prevents per-call `MEM_ALLOC` + `MEMCPY` graph nodes and
# avoids temporary `CuRefValue` pool allocations on normal matvecs as well.
function _cublas_gemm!(
        C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        α, β, backend::CachedCuTENSORBackend,
    ) where {T <: _CublasGemmFloat}
    m, k = size(A)
    k2, n = size(B)
    (k == k2 && size(C) == (m, n)) || throw(DimensionMismatch())
    (m == 0 || n == 0) && return C
    if k == 0
        iszero(β) && return _zero_cu_matrix!(C)
        return LinearAlgebra.rmul!(C, β)
    end
    if A isa LinearAlgebra.AdjOrTrans || B isa LinearAlgebra.AdjOrTrans ||
            C isa LinearAlgebra.AdjOrTrans ||
            !(stride(A, 1) == 1 && stride(B, 1) == 1 && stride(C, 1) == 1)
        return LinearAlgebra.mul!(C, A, B, α, β)
    end
    lda = Int64(max(1, stride(A, 2)))
    ldb = Int64(max(1, stride(B, 2)))
    ldc = Int64(max(1, stride(C, 2)))
    alpha_r = _get_scalar_ref!(backend.cache, T, α)
    beta_r = _get_scalar_ref!(backend.cache, T, β)
    h = CUDA.cuBLAS.handle()
    GC.@preserve alpha_r beta_r begin
        _cublas_gemm_call!(h, Int64(m), Int64(n), Int64(k), alpha_r, A, lda, B, ldb, beta_r, C, ldc, T)
    end
    return C
end

@inline _is_cu_backed(::CuArray) = true
@inline _is_cu_backed(x::AbstractArray) = (p = parent(x); p !== x && _is_cu_backed(p))
@inline _is_cu_backed(_) = false

function MPSKit._mat_mul!(
        C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        α, β, backend::CachedCuTENSORBackend,
    ) where {T <: _CublasGemmFloat}
    return if !(A isa LinearAlgebra.AdjOrTrans) && !(B isa LinearAlgebra.AdjOrTrans) &&
            !(C isa LinearAlgebra.AdjOrTrans) &&
            _is_cu_backed(C) && _is_cu_backed(A) && _is_cu_backed(B)
        _cublas_gemm!(C, A, B, α, β, backend)
    else
        LinearAlgebra.mul!(C, A, B, α, β)
    end
end

function MPSKit._block_mul!(
        tC::TensorMap, tA::TensorMap, tB::TensorMap, α, β, backend::CachedCuTENSORBackend,
    )
    T = scalartype(tC)
    if !(
            T <: _CublasGemmFloat && scalartype(tA) === T && scalartype(tB) === T &&
                tC.data isa CuArray && tA.data isa CuArray && tB.data isa CuArray
        )
        return LinearAlgebra.mul!(tC, tA, tB, MPSKit._blasscalar(α), MPSKit._blasscalar(β))
    end
    TensorKit.compose(space(tA), space(tB)) == space(tC) ||
        throw(TensorKit.SpaceMismatch(lazy"$(space(tC)) ≠ $(space(tA)) * $(space(tB))"))
    α_cu = convert(T, MPSKit._blasscalar(α))
    β_cu = convert(T, MPSKit._blasscalar(β))
    is_zero_beta = iszero(β_cu)
    iterC = blocks(tC)
    iterA = blocks(tA)
    iterB = blocks(tB)
    nextA = iterate(iterA)
    nextB = iterate(iterB)
    nextC = iterate(iterC)
    while !isnothing(nextC)
        (cC, C), stateC = nextC
        if !isnothing(nextA) && !isnothing(nextB)
            (cA, A), stateA = nextA
            (cB, B), stateB = nextB
            if cA == cC && cB == cC
                _cublas_gemm!(C, A, B, α_cu, β_cu, backend)
                nextA = iterate(iterA, stateA)
                nextB = iterate(iterB, stateB)
                nextC = iterate(iterC, stateC)
            elseif cA < cC
                nextA = iterate(iterA, stateA)
            elseif cB < cC
                nextB = iterate(iterB, stateB)
            else
                is_zero_beta && _zero_cu_matrix!(C)
                isone(β_cu) || is_zero_beta || LinearAlgebra.rmul!(C, β_cu)
                nextC = iterate(iterC, stateC)
            end
        else
            is_zero_beta && _zero_cu_matrix!(C)
            isone(β_cu) || is_zero_beta || LinearAlgebra.rmul!(C, β_cu)
            nextC = iterate(iterC, stateC)
        end
    end
    return tC
end

function MPSKit._block_mul!(
        tC::TensorMap, tA::TensorMap, tB::TensorMap, backend::CachedCuTENSORBackend,
    )
    return MPSKit._block_mul!(tC, tA, tB, true, false, backend)
end

const _UpgradeableBackend = Union{TensorOperations.DefaultBackend, TensorOperations.cuTENSORBackend}
const _PlanUpgradeableBackend = Union{_UpgradeableBackend, CachedCuTENSORBackend}

@inline function _pick_backend(leaf_backend, plan_backend)
    isnothing(plan_backend) && return leaf_backend
    return leaf_backend isa _PlanUpgradeableBackend ? plan_backend : leaf_backend
end

_needs_plan_backend(op) = false
_needs_plan_backend(op::Base.Fix2) = _needs_plan_backend(op.f)
_needs_plan_backend(op::MPSKit.MultipliedOperator) = _needs_plan_backend(op.op)
_needs_plan_backend(op::MPSKit.ScratchOutputOperator) = _needs_plan_backend(op.op)
function _needs_plan_backend(
        op::Union{
            MPSKit.PrecomputedDerivative,
            MPSKit.MPODerivativeOperator,
            MPSKit.ProjectionDerivativeOperator,
        }
    )
    return op.backend isa _PlanUpgradeableBackend
end
function _needs_plan_backend(op::MPSKit.JordanMPO_C_Hamiltonian)
    return op.backend isa _PlanUpgradeableBackend ||
        (!ismissing(op.A) && _needs_plan_backend(op.A))
end
function _needs_plan_backend(op::MPSKit.JordanMPO_AC_Hamiltonian)
    return op.backend isa _PlanUpgradeableBackend ||
        (!ismissing(op.A) && _needs_plan_backend(op.A))
end
function _needs_plan_backend(op::MPSKit.JordanMPO_AC2_Hamiltonian)
    return op.backend isa _PlanUpgradeableBackend ||
        (!ismissing(op.AA) && _needs_plan_backend(op.AA))
end
_needs_plan_backend(op::MPSKit.SingleTransferMatrix) = op.backend isa _PlanUpgradeableBackend
_needs_plan_backend(op::MPSKit.ProductTransferMatrix) = any(_needs_plan_backend, op.tms)
_needs_plan_backend(op::MPSKit.RegTransferMatrix) = _needs_plan_backend(op.tm)
_needs_plan_backend(op::MPSKit.LinearCombination) = any(_needs_plan_backend, op.opps)
_needs_plan_backend(op::MPSKit.LazySum) = any(_needs_plan_backend, op.ops)

# Rebind operator backend and/or scratch allocator cleanly, preserving custom backends and cached plans.
_with_backend_and_allocator(op, backend, ws_alloc) = op
function _with_backend_and_allocator(op::Base.Fix2, backend, ws_alloc)
    return Base.Fix2(_with_backend_and_allocator(op.f, backend, ws_alloc), op.x)
end
function _with_backend_and_allocator(op::MPSKit.MultipliedOperator, backend, ws_alloc)
    return MPSKit.MultipliedOperator(_with_backend_and_allocator(op.op, backend, ws_alloc), op.f)
end
function _with_backend_and_allocator(op::MPSKit.PrecomputedDerivative, backend, ws_alloc)
    return MPSKit._rebind(op, _pick_backend(op.backend, backend), ws_alloc)
end
function _with_backend_and_allocator(op::MPSKit.MPODerivativeOperator, backend, ws_alloc)
    return MPSKit.MPODerivativeOperator(
        op.leftenv, op.operators, op.rightenv, _pick_backend(op.backend, backend), ws_alloc
    )
end
function _with_backend_and_allocator(op::MPSKit.ProjectionDerivativeOperator, backend, ws_alloc)
    return MPSKit.ProjectionDerivativeOperator(
        op.leftenv, op.As, op.rightenv, _pick_backend(op.backend, backend), ws_alloc
    )
end
function _with_backend_and_allocator(op::MPSKit.JordanMPO_C_Hamiltonian, backend, ws_alloc)
    A = ismissing(op.A) ? missing : _with_backend_and_allocator(op.A, backend, ws_alloc)
    return MPSKit._rebind(op, _pick_backend(op.backend, backend), ws_alloc, A)
end
function _with_backend_and_allocator(op::MPSKit.JordanMPO_AC_Hamiltonian, backend, ws_alloc)
    A = ismissing(op.A) ? missing : _with_backend_and_allocator(op.A, backend, ws_alloc)
    return MPSKit._rebind(op, _pick_backend(op.backend, backend), ws_alloc, A)
end
function _with_backend_and_allocator(op::MPSKit.JordanMPO_AC2_Hamiltonian, backend, ws_alloc)
    AA = ismissing(op.AA) ? missing : _with_backend_and_allocator(op.AA, backend, ws_alloc)
    return MPSKit._rebind(op, _pick_backend(op.backend, backend), ws_alloc, AA)
end
function _with_backend_and_allocator(op::MPSKit.SingleTransferMatrix, backend, ws_alloc)
    return MPSKit.SingleTransferMatrix(
        op.above, op.middle, op.below, op.isflipped, _pick_backend(op.backend, backend), ws_alloc
    )
end
function _with_backend_and_allocator(op::MPSKit.ProductTransferMatrix, backend, ws_alloc)
    isempty(op.tms) && return op
    return MPSKit.ProductTransferMatrix(
        map(tm -> _with_backend_and_allocator(tm, backend, ws_alloc), op.tms)
    )
end
function _with_backend_and_allocator(op::MPSKit.RegTransferMatrix, backend, ws_alloc)
    return MPSKit.RegTransferMatrix(
        _with_backend_and_allocator(op.tm, backend, ws_alloc), op.lvec, op.rvec
    )
end
function _with_backend_and_allocator(op::MPSKit.LinearCombination, backend, ws_alloc)
    return MPSKit.LinearCombination(
        map(o -> _with_backend_and_allocator(o, backend, ws_alloc), op.opps), op.coeffs
    )
end
function _with_backend_and_allocator(op::MPSKit.LazySum{O}, backend, ws_alloc) where {O}
    ops′ = map(o -> _with_backend_and_allocator(o, backend, ws_alloc), op.ops)
    return O <: MPSKit.DerivativeOrMultiplied && !(eltype(ops′) <: MPSKit.DerivativeOrMultiplied) ?
        MPSKit.LazySum{MPSKit.DerivativeOrMultiplied}(ops′) :
        MPSKit.LazySum(ops′)
end

_upgrade_backend(op, backend) = op
_upgrade_backend(::_UpgradeableBackend, backend) = backend
function _upgrade_backend(op::Base.Fix2, backend)
    f′ = _upgrade_backend(op.f, backend)
    return f′ === op.f ? op : Base.Fix2(f′, op.x)
end
function _upgrade_backend(op::MPSKit.MultipliedOperator, backend)
    op′ = _upgrade_backend(op.op, backend)
    return op′ === op.op ? op : MPSKit.MultipliedOperator(op′, op.f)
end
function _upgrade_backend(op::MPSKit.ScratchOutputOperator, backend)
    op′ = _upgrade_backend(op.op, backend)
    op′ === op.op && return op
    return MPSKit.ScratchOutputOperator(op′, op.allocator, op.remaining)
end
function _upgrade_backend(
        op::Union{
            MPSKit.PrecomputedDerivative,
            MPSKit.MPODerivativeOperator,
            MPSKit.ProjectionDerivativeOperator,
        },
        backend,
    )
    op.backend isa _UpgradeableBackend || return op
    return _with_backend_and_allocator(op, backend, op.allocator)
end
function _upgrade_backend(op::MPSKit.JordanMPO_C_Hamiltonian, backend)
    needs_self = op.backend isa _UpgradeableBackend
    needs_child = !ismissing(op.A) && _upgrade_backend(op.A, backend) !== op.A
    (needs_self || needs_child) || return op
    return _with_backend_and_allocator(op, backend, op.allocator)
end
function _upgrade_backend(op::MPSKit.JordanMPO_AC_Hamiltonian, backend)
    needs_self = op.backend isa _UpgradeableBackend
    needs_child = !ismissing(op.A) && _upgrade_backend(op.A, backend) !== op.A
    (needs_self || needs_child) || return op
    return _with_backend_and_allocator(op, backend, op.allocator)
end
function _upgrade_backend(op::MPSKit.JordanMPO_AC2_Hamiltonian, backend)
    needs_self = op.backend isa _UpgradeableBackend
    needs_child = !ismissing(op.AA) && _upgrade_backend(op.AA, backend) !== op.AA
    (needs_self || needs_child) || return op
    return _with_backend_and_allocator(op, backend, op.allocator)
end
function _upgrade_backend(op::MPSKit.SingleTransferMatrix, backend)
    op.backend isa _UpgradeableBackend || return op
    return _with_backend_and_allocator(op, backend, op.allocator)
end
function _upgrade_backend(op::MPSKit.ProductTransferMatrix, backend)
    isempty(op.tms) && return op
    tms′ = map(tm -> _upgrade_backend(tm, backend), op.tms)
    all(splat(===), zip(tms′, op.tms)) && return op
    return MPSKit.ProductTransferMatrix(tms′)
end
function _upgrade_backend(op::MPSKit.RegTransferMatrix, backend)
    tm′ = _upgrade_backend(op.tm, backend)
    return tm′ === op.tm ? op : MPSKit.RegTransferMatrix(tm′, op.lvec, op.rvec)
end
function _upgrade_backend(op::MPSKit.LinearCombination, backend)
    opps′ = map(o -> _upgrade_backend(o, backend), op.opps)
    return all(splat(===), zip(opps′, op.opps)) ? op : MPSKit.LinearCombination(opps′, op.coeffs)
end
function _upgrade_backend(op::MPSKit.LazySum{O}, backend) where {O}
    isempty(op.ops) && return op
    ops′ = map(o -> _upgrade_backend(o, backend), op.ops)
    all(splat(===), zip(ops′, op.ops)) && return op
    return O <: MPSKit.DerivativeOrMultiplied && !(eltype(ops′) <: MPSKit.DerivativeOrMultiplied) ?
        MPSKit.LazySum{MPSKit.DerivativeOrMultiplied}(ops′) :
        MPSKit.LazySum(ops′)
end

function MPSKit._with_cached_cutensor(op, x::TensorMap)
    x.data isa CuArray || return op
    isnothing(_cutensor_ext()) && return op
    return _upgrade_backend(op, MPSKit.cached_cutensor_backend())
end
