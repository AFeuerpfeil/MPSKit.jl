# -----------------------------------------------------------------------------
# TensorMap Contraction & cuBLAS Matrix Multiplication for `CachedCuTENSORBackend`
# -----------------------------------------------------------------------------
# - `Trivial` (`has_array_view`) with `cuTENSOR` loaded: normalizes conjugated
#   destination views and delegates to cached `cuTENSOR` on `t[]`.
# - Symmetric (`U1Irrep`, `SU2Irrep`, `Z2Irrep`, `FermionParity`, ...) or
#   without `cuTENSOR`: normalizes compatible scalar types to `TC` and delegates
#   directly to `TensorKit.tensorcontract!`, which routes `_dense_block_mul!` to
#   `TensorKitCUDAExt`'s grouped GEMM / batched cuBLAS kernel.

function TensorOperations.tensorcontract!(
        C::_CuGemmTensor,
        A::_CuGemmTensor, pA::TensorOperations.Index2Tuple, conjA::Bool,
        B::_CuGemmTensor, pB::TensorOperations.Index2Tuple, conjB::Bool,
        pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number,
        b::CachedCuTENSORBackend,
        allocator = TensorOperations.DefaultAllocator(),
    )
    pAB′ = TensorKit._canonicalize(pAB, C)
    @boundscheck TensorKit.spacecheck_contract(C, A, pA, conjA, B, pB, conjB, pAB′)
    TC = TensorKit.scalartype(C)
    if !isnothing(_cutensor_ext()) && all(TensorKit.has_array_view, (C, A, B))
        vC, vA, vB = C[], A[], B[]
        if eltype(vC) <: Complex && vC.op === conj
            TensorOperations.tensorcontract!(conj(vC), vA, pA, !conjA, vB, pB, !conjB, pAB′, conj(α), conj(β), b, allocator)
        else
            TensorOperations.tensorcontract!(vC, vA, pA, conjA, vB, pB, conjB, pAB′, α, β, b, allocator)
        end
        return C
    end
    if !(TC <: _GEMM_SUPPORTED_T)
        return TensorOperations.tensorcontract!(
            C, A, pA, conjA, B, pB, conjB, pAB, α, β, TensorOperations.DefaultBackend(), allocator
        )
    end
    α_n = (α isa TensorOperations.One || α isa TensorOperations.Zero) ? α :
        (TC <: _GEMM_SUPPORTED_T && (α isa Real || TC <: Complex) ? _gemm_scalar(TC, α) : α)
    β_n = (β isa TensorOperations.One || β isa TensorOperations.Zero) ? β :
        (TC <: _GEMM_SUPPORTED_T && (β isa Real || TC <: Complex) ? _gemm_scalar(TC, β) : β)
    return invoke(
        TensorOperations.tensorcontract!,
        Tuple{
            TensorKit.AbstractTensorMap,
            TensorKit.AbstractTensorMap, TensorOperations.Index2Tuple, Bool,
            TensorKit.AbstractTensorMap, TensorOperations.Index2Tuple, Bool,
            TensorOperations.Index2Tuple, Number, Number, Any, Any,
        },
        C, A, pA, conjA, B, pB, conjB, pAB′, α_n, β_n, b, allocator,
    )
end

for (T, fn64, fn32) in (
        (Float32, :cublasSgemm_v2_64, :cublasSgemm_v2),
        (Float64, :cublasDgemm_v2_64, :cublasDgemm_v2),
        (ComplexF32, :cublasCgemm_v2_64, :cublasCgemm_v2),
        (ComplexF64, :cublasZgemm_v2_64, :cublasZgemm_v2),
    )
    @eval @inline function _cublas_gemm_call!(
            h, m::Int64, n::Int64, k::Int64, alpha_p, A, lda::Int64, B, ldb::Int64, beta_p, C, ldc::Int64, ::Type{$T},
        )
        if CUDA.cuBLAS.version() >= v"12.0"
            CUDA.cuBLAS.$fn64(h, 'N', 'N', m, n, k, alpha_p, A, lda, B, ldb, beta_p, C, ldc)
        else
            CUDA.cuBLAS.$fn32(h, 'N', 'N', Cint(m), Cint(n), Cint(k), alpha_p, A, Cint(lda), B, Cint(ldb), beta_p, C, Cint(ldc))
        end
        return C
    end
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

function _cublas_gemm!(
        C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        α, β, ::CachedCuTENSORBackend,
    ) where {T <: _GEMM_SUPPORTED_T}
    m, k = size(A)
    k2, n = size(B)
    (k == k2 && size(C) == (m, n)) || throw(DimensionMismatch())
    (m == 0 || n == 0) && return C
    if k == 0
        return iszero(β) ? _zero_cu_matrix!(C) : LinearAlgebra.rmul!(C, MPSKit._blasscalar(β))
    end
    if A isa LinearAlgebra.AdjOrTrans || B isa LinearAlgebra.AdjOrTrans || C isa LinearAlgebra.AdjOrTrans ||
            !(stride(A, 1) == 1 && stride(B, 1) == 1 && stride(C, 1) == 1)
        return LinearAlgebra.mul!(C, A, B, MPSKit._blasscalar(α), MPSKit._blasscalar(β))
    end
    ctx = _cuda_ctx()
    alpha_r = _gemm_scalar_ref(ctx, T, _gemm_scalar(T, α))
    beta_r = _gemm_scalar_ref(ctx, T, _gemm_scalar(T, β))
    alpha_p = convert(CuPtr{T}, _raw_cu_ptr(alpha_r))
    beta_p = convert(CuPtr{T}, _raw_cu_ptr(beta_r))
    h = CUDA.cuBLAS.handle()
    GC.@preserve alpha_r beta_r begin
        _cublas_gemm_call!(
            h, Int64(m), Int64(n), Int64(k), alpha_p, A, Int64(max(1, stride(A, 2))),
            B, Int64(max(1, stride(B, 2))), beta_p, C, Int64(max(1, stride(C, 2))), T,
        )
    end
    return C
end

@inline _is_cu_backed(::CuArray) = true
@inline _is_cu_backed(x::AbstractArray) = (p = parent(x); p !== x && _is_cu_backed(p))
@inline _is_cu_backed(_) = false

function MPSKit._mat_mul!(
        C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        α, β, backend::CachedCuTENSORBackend,
    ) where {T <: _GEMM_SUPPORTED_T}
    return if !(A isa LinearAlgebra.AdjOrTrans) && !(B isa LinearAlgebra.AdjOrTrans) &&
            !(C isa LinearAlgebra.AdjOrTrans) && _is_cu_backed(C) && _is_cu_backed(A) && _is_cu_backed(B)
        _cublas_gemm!(C, A, B, α, β, backend)
    else
        LinearAlgebra.mul!(C, A, B, MPSKit._blasscalar(α), MPSKit._blasscalar(β))
    end
end
