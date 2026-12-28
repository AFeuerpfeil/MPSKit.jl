# -----------------------------------------------------------------------------
# TensorMap Contraction & cuBLAS Matrix Multiplication for `CachedCuTENSORBackend`
# -----------------------------------------------------------------------------
# - `Trivial` (`has_array_view`) with `cuTENSOR` loaded: normalizes conjugated
#   destination views and delegates to cached `cuTENSOR` on `t[]`.
# - Symmetric (`U1Irrep`, `SU2Irrep`, `Z2Irrep`, `FermionParity`, ...) or
#   without `cuTENSOR`: normalizes compatible scalar types to `TC` (preserving
#   `One`/`Zero`) and calls `TensorKit._contract!` directly (bypassing
#   `_array_view_contract!`), which routes `_dense_block_mul!` to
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
        ((α isa Real || TC <: Complex) ? _gemm_scalar(TC, α) : α)
    β_n = (β isa TensorOperations.One || β isa TensorOperations.Zero) ? β :
        ((β isa Real || TC <: Complex) ? _gemm_scalar(TC, β) : β)
    A′, pA′, conjA′ = TensorKit._unwrap_conj(A, pA, conjA)
    B′, pB′, conjB′ = TensorKit._unwrap_conj(B, pB, conjB)
    TensorKit._contract!(C, A′, pA′, conjA′, B′, pB′, conjB′, pAB′, α_n, β_n, b, allocator)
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

# -----------------------------------------------------------------------------
# GPU Strided Subblock Copy / AXPY Kernels (blockwise MPO transfer)
# -----------------------------------------------------------------------------
# Avoids `Base.copyto_unaliased!` scalar indexing on `StridedView{T, N, <:CuVector}`
# and `SubArray` slices. Passes all geometry by value (zero H2D metadata uploads,
# zero allocations, 100% CUDA Graph-capture safe).

function _cu_strided_copy_3d_kernel!(
        dst::CuDeviceVector{T}, d_s1::Int64, d_s2::Int64, d_s3::Int64, d_off::Int64,
        src::CuDeviceVector{T}, s_s1::Int64, s_s2::Int64, s_s3::Int64, s_off::Int64,
        n1::I, n2::I, n3::I, total::I,
    ) where {T, I <: Integer}
    tid = (I(CUDA.blockIdx().x) - one(I)) * I(CUDA.blockDim().x) + I(CUDA.threadIdx().x)
    stride = I(CUDA.gridDim().x) * I(CUDA.blockDim().x)
    n12 = n1 * n2
    while tid <= total
        idx0 = tid - one(I)
        i3 = idx0 ÷ n12
        rem = idx0 - i3 * n12
        i2 = rem ÷ n1
        i1 = rem - i2 * n1
        i1_64, i2_64, i3_64 = Int64(i1), Int64(i2), Int64(i3)
        @inbounds dst[d_off + i1_64 * d_s1 + i2_64 * d_s2 + i3_64 * d_s3] =
            src[s_off + i1_64 * s_s1 + i2_64 * s_s2 + i3_64 * s_s3]
        tid += stride
    end
    return nothing
end

function _cu_strided_axpy_3d_kernel!(
        dst::CuDeviceVector{Td}, d_s1::Int64, d_s2::Int64, d_s3::Int64, d_off::Int64,
        src::CuDeviceVector{Ts}, s_s1::Int64, s_s2::Int64, s_s3::Int64, s_off::Int64,
        α::Td, n1::I, n2::I, n3::I, total::I,
    ) where {Td, Ts, I <: Integer}
    tid = (I(CUDA.blockIdx().x) - one(I)) * I(CUDA.blockDim().x) + I(CUDA.threadIdx().x)
    stride = I(CUDA.gridDim().x) * I(CUDA.blockDim().x)
    n12 = n1 * n2
    while tid <= total
        idx0 = tid - one(I)
        i3 = idx0 ÷ n12
        rem = idx0 - i3 * n12
        i2 = rem ÷ n1
        i1 = rem - i2 * n1
        i1_64, i2_64, i3_64 = Int64(i1), Int64(i2), Int64(i3)
        di = d_off + i1_64 * d_s1 + i2_64 * d_s2 + i3_64 * d_s3
        si = s_off + i1_64 * s_s1 + i2_64 * s_s2 + i3_64 * s_s3
        @inbounds dst[di] = muladd(α, convert(Td, src[si]), dst[di])
        tid += stride
    end
    return nothing
end

function _cu_strided_copy_4d_kernel!(
        dst::CuDeviceVector{T}, d_s1::Int64, d_s2::Int64, d_s3::Int64, d_s4::Int64, d_off::Int64,
        src::CuDeviceVector{T}, s_s1::Int64, s_s2::Int64, s_s3::Int64, s_s4::Int64, s_off::Int64,
        n1::I, n2::I, n3::I, n4::I, total::I,
    ) where {T, I <: Integer}
    tid = (I(CUDA.blockIdx().x) - one(I)) * I(CUDA.blockDim().x) + I(CUDA.threadIdx().x)
    stride = I(CUDA.gridDim().x) * I(CUDA.blockDim().x)
    n12 = n1 * n2
    n123 = n12 * n3
    while tid <= total
        idx0 = tid - one(I)
        i4 = idx0 ÷ n123
        r1 = idx0 - i4 * n123
        i3 = r1 ÷ n12
        r2 = r1 - i3 * n12
        i2 = r2 ÷ n1
        i1 = r2 - i2 * n1
        i1_64, i2_64, i3_64, i4_64 = Int64(i1), Int64(i2), Int64(i3), Int64(i4)
        @inbounds dst[d_off + i1_64 * d_s1 + i2_64 * d_s2 + i3_64 * d_s3 + i4_64 * d_s4] =
            src[s_off + i1_64 * s_s1 + i2_64 * s_s2 + i3_64 * s_s3 + i4_64 * s_s4]
        tid += stride
    end
    return nothing
end

@inline function _cu_launch_dims(total::Int64)
    threads = 256
    blocks = Int(min(Int64(65535), cld(total, Int64(threads))))
    return threads, blocks
end

@inline _is_cu_strided(x) = x isa TensorKit.StridedView && x.parent isa CuVector && x.op === identity

function MPSKit._strided_subblock_copy!(
        dst::TensorKit.StridedView{T, 3, <:CuVector, typeof(identity)},
        src::TensorKit.StridedView{T, 3, <:CuVector, typeof(identity)},
    ) where {T}
    n1, n2, n3 = Int64.(size(dst))
    total = n1 * n2 * n3
    total == 0 && return dst
    ds = Int64.(strides(dst))
    ss = Int64.(strides(src))
    threads, blocks = _cu_launch_dims(total)
    if total <= Int64(typemax(Int32)) - Int64(threads) * Int64(blocks)
        CUDA.@cuda threads = threads blocks = blocks _cu_strided_copy_3d_kernel!(
            dst.parent, ds[1], ds[2], ds[3], Int64(dst.offset + 1),
            src.parent, ss[1], ss[2], ss[3], Int64(src.offset + 1),
            Int32(n1), Int32(n2), Int32(n3), Int32(total),
        )
    else
        CUDA.@cuda threads = threads blocks = blocks _cu_strided_copy_3d_kernel!(
            dst.parent, ds[1], ds[2], ds[3], Int64(dst.offset + 1),
            src.parent, ss[1], ss[2], ss[3], Int64(src.offset + 1),
            n1, n2, n3, total,
        )
    end
    return dst
end

function MPSKit._strided_subblock_axpy!(
        dst::TensorKit.StridedView{Td, 3, <:CuVector, typeof(identity)},
        src::TensorKit.StridedView{Ts, 3, <:CuVector, typeof(identity)},
        α,
    ) where {Td, Ts}
    n1, n2, n3 = Int64.(size(dst))
    total = n1 * n2 * n3
    total == 0 && return dst
    ds = Int64.(strides(dst))
    ss = Int64.(strides(src))
    α_d = convert(Td, α)
    threads, blocks = _cu_launch_dims(total)
    if total <= Int64(typemax(Int32)) - Int64(threads) * Int64(blocks)
        CUDA.@cuda threads = threads blocks = blocks _cu_strided_axpy_3d_kernel!(
            dst.parent, ds[1], ds[2], ds[3], Int64(dst.offset + 1),
            src.parent, ss[1], ss[2], ss[3], Int64(src.offset + 1),
            α_d, Int32(n1), Int32(n2), Int32(n3), Int32(total),
        )
    else
        CUDA.@cuda threads = threads blocks = blocks _cu_strided_axpy_3d_kernel!(
            dst.parent, ds[1], ds[2], ds[3], Int64(dst.offset + 1),
            src.parent, ss[1], ss[2], ss[3], Int64(src.offset + 1),
            α_d, n1, n2, n3, total,
        )
    end
    return dst
end

function MPSKit._strided_slice_copy!(
        dst::TensorKit.StridedView{T, 3, <:CuVector, typeof(identity)},
        src::TensorKit.StridedView{T, 3, <:CuVector, typeof(identity)},
        ::Val{2}, idx::Int,
    ) where {T}
    n1, n2, n3 = Int64.(size(dst))
    total = n1 * n2 * n3
    total == 0 && return dst
    ds = Int64.(strides(dst))
    ss = Int64.(strides(src))
    s_off = Int64(src.offset + 1) + Int64(idx - 1) * ss[2]
    threads, blocks = _cu_launch_dims(total)
    if total <= Int64(typemax(Int32)) - Int64(threads) * Int64(blocks)
        CUDA.@cuda threads = threads blocks = blocks _cu_strided_copy_3d_kernel!(
            dst.parent, ds[1], ds[2], ds[3], Int64(dst.offset + 1),
            src.parent, ss[1], ss[2], ss[3], s_off,
            Int32(n1), Int32(n2), Int32(n3), Int32(total),
        )
    else
        CUDA.@cuda threads = threads blocks = blocks _cu_strided_copy_3d_kernel!(
            dst.parent, ds[1], ds[2], ds[3], Int64(dst.offset + 1),
            src.parent, ss[1], ss[2], ss[3], s_off,
            n1, n2, n3, total,
        )
    end
    return dst
end

function MPSKit._strided_slice2_copy!(
        dst::TensorKit.StridedView{T, 4, <:CuVector, typeof(identity)},
        src::TensorKit.StridedView{T, 4, <:CuVector, typeof(identity)},
        idx2::Int, idx3::Int,
    ) where {T}
    n1, n2, n3, n4 = Int64.(size(dst))
    total = n1 * n2 * n3 * n4
    total == 0 && return dst
    ds = Int64.(strides(dst))
    ss = Int64.(strides(src))
    s_off = Int64(src.offset + 1) + Int64(idx2 - 1) * ss[2] + Int64(idx3 - 1) * ss[3]
    threads, blocks = _cu_launch_dims(total)
    if total <= Int64(typemax(Int32)) - Int64(threads) * Int64(blocks)
        CUDA.@cuda threads = threads blocks = blocks _cu_strided_copy_4d_kernel!(
            dst.parent, ds[1], ds[2], ds[3], ds[4], Int64(dst.offset + 1),
            src.parent, ss[1], ss[2], ss[3], ss[4], s_off,
            Int32(n1), Int32(n2), Int32(n3), Int32(n4), Int32(total),
        )
    else
        CUDA.@cuda threads = threads blocks = blocks _cu_strided_copy_4d_kernel!(
            dst.parent, ds[1], ds[2], ds[3], ds[4], Int64(dst.offset + 1),
            src.parent, ss[1], ss[2], ss[3], ss[4], s_off,
            n1, n2, n3, n4, total,
        )
    end
    return dst
end
