# -----------------------------------------------------------------------------
# Grouped-GEMM TensorMap Contraction for `CachedCuTENSORBackend`
# -----------------------------------------------------------------------------
# Specializes `TensorOperations.tensorcontract!` for `CuVector`-backed
# `TensorMap` / `AdjointTensorMap` under `CachedCuTENSORBackend`:
# - `Trivial` (`has_array_view`) with `cuTENSOR` loaded: delegates to cached
#   `cuTENSOR` on `t[]` (normalizing conjugated destination views).
# - Symmetric (`U1Irrep`, `SU2Irrep`, `Z2Irrep`, `FermionParity`, ...): mirrors
#   `TensorKit.contract!` / `TensorKit.blas_contract!` using `allocator` +
#   cached `cuTENSOR` permutations and `_gpu_mul!` instead of serial
#   `LinearAlgebra.mul!` (eliminating per-sector `CuRefValue` allocations inside
#   `CUDA.capture()` and launching grouped GEMM / batched cuBLAS).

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
    if conjA && conjB
        return _mpskit_contract!(C, A', TensorKit.adjointtensorindices(A, pA), B', TensorKit.adjointtensorindices(B, pB), pAB′, α, β, b, allocator)
    elseif conjA
        return _mpskit_contract!(C, A', TensorKit.adjointtensorindices(A, pA), B, pB, pAB′, α, β, b, allocator)
    elseif conjB
        return _mpskit_contract!(C, A, pA, B', TensorKit.adjointtensorindices(B, pB), pAB′, α, β, b, allocator)
    else
        return _mpskit_contract!(C, A, pA, B, pB, pAB′, α, β, b, allocator)
    end
end

@noinline function _mpskit_contract!(
        C::_CuGemmTensor,
        A::_CuGemmTensor, pA::TensorOperations.Index2Tuple,
        B::_CuGemmTensor, pB::TensorOperations.Index2Tuple,
        pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number,
        b::CachedCuTENSORBackend, allocator,
    )
    length(pA[2]) == length(pB[1]) ||
        throw(TensorOperations.IndexError("number of contracted indices does not match"))
    pA′, pB′, pA″, pB″, pAB′ = TensorKit._contract_candidates(pA, pB, pAB)
    dA, dB, dC = TensorKit.dim(A), TensorKit.dim(B), TensorKit.dim(C)
    memcost1 = TensorKit._contract_memcost(dA, dB, dC, C, A, pA′, B, pB′, pAB)
    memcost2 = TensorKit._contract_memcost(dA, dB, dC, C, A, pA″, B, pB″, pAB)
    memcost3 = TensorKit._contract_memcost(dB, dA, dC, C, B, reverse(pB′), A, reverse(pA′), pAB′)
    memcost4 = TensorKit._contract_memcost(dB, dA, dC, C, B, reverse(pB″), A, reverse(pA″), pAB′)
    if min(memcost1, memcost2) <= min(memcost3, memcost4)
        if memcost1 <= memcost2
            return _mpskit_blas_contract!(C, A, pA′, B, pB′, pAB, α, β, b, allocator)
        else
            return _mpskit_blas_contract!(C, A, pA″, B, pB″, pAB, α, β, b, allocator)
        end
    else
        if memcost3 <= memcost4
            return _mpskit_blas_contract!(C, B, reverse(pB′), A, reverse(pA′), pAB′, α, β, b, allocator)
        else
            return _mpskit_blas_contract!(C, B, reverse(pB″), A, reverse(pA″), pAB′, α, β, b, allocator)
        end
    end
end

@noinline function _mpskit_blas_contract!(
        C::_CuGemmTensor,
        A::_CuGemmTensor, pA::TensorOperations.Index2Tuple,
        B::_CuGemmTensor, pB::TensorOperations.Index2Tuple,
        pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number,
        b::CachedCuTENSORBackend, allocator,
    )
    bstyle = TensorKit.BraidingStyle(TensorKit.sectortype(C))
    bstyle isa TensorKit.SymmetricBraiding ||
        throw(TensorKit.SectorMismatch("only tensors with symmetric braiding rules can be contracted; try `@planar` instead"))
    TC = TensorKit.scalartype(C)
    copyA = !(TensorOperations.isblascontractable(A, pA) && TensorKit.scalartype(A) === TC)
    copyB = !(TensorOperations.isblascontractable(B, pB) && TensorKit.scalartype(B) === TC)
    if bstyle isa TensorKit.Fermionic && any(TensorKit.isdual ∘ Base.Fix1(space, B), pB[1])
        twistA = !(copyA ⊻ copyB) ? (TensorKit.dim(A) < TensorKit.dim(B)) : copyA
        twistB = !twistA
        copyA |= twistA
        copyB |= twistB
    else
        twistA = false
        twistB = false
    end

    if copyA
        Anew = TensorOperations.tensoralloc_add(TC, A, pA, false, Val(true), allocator)
        Anew = TensorOperations.tensoradd!(Anew, A, pA, false, TensorOperations.One(), TensorOperations.Zero(), b, allocator)
        twistA && TensorKit.twist!(Anew, filter(!TensorKit.isdual ∘ Base.Fix1(space, Anew), TensorKit.domainind(Anew)))
    else
        Anew = TensorKit.permute(A, pA)
    end
    pAnew = (TensorKit.codomainind(Anew), TensorKit.domainind(Anew))

    if copyB
        Bnew = TensorOperations.tensoralloc_add(TC, B, pB, false, Val(true), allocator)
        Bnew = TensorOperations.tensoradd!(Bnew, B, pB, false, TensorOperations.One(), TensorOperations.Zero(), b, allocator)
        twistB && TensorKit.twist!(Bnew, filter(TensorKit.isdual ∘ Base.Fix1(space, Bnew), TensorKit.codomainind(Bnew)))
    else
        Bnew = TensorKit.permute(B, pB)
    end
    pBnew = (TensorKit.codomainind(Bnew), TensorKit.domainind(Bnew))

    ipAB = TensorOperations.oindABinC(pAB, pAnew, pBnew)
    copyC = !TensorOperations.isblasdestination(C, ipAB)
    if copyC
        Cnew = TensorOperations.tensoralloc_add(TC, C, ipAB, false, Val(true), allocator)
        _gpu_mul!(Cnew, Anew, Bnew)
        TensorOperations.tensoradd!(C, Cnew, pAB, false, α, β, b, allocator)
        TensorOperations.tensorfree!(Cnew, allocator)
    else
        Cnew = TensorKit.permute(C, ipAB)
        _gpu_mul!(Cnew, Anew, Bnew, α, β)
    end

    copyB && TensorOperations.tensorfree!(Bnew, allocator)
    copyA && TensorOperations.tensorfree!(Anew, allocator)
    return C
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
