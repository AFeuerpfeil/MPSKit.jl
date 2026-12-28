# Shared CUDA helper kernels used across multiple `MPSKitCUDAExt` submodules
# (`mpskit_gpu_qr.jl`, `mpskit_gpu_svd_f64.jl`, `mpskit_gpu_svd.jl`).
# Included before those files to avoid hidden include-order coupling.

function _cast_mat_kernel!(dst, src, m::Int32, n::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > m * n && return nothing
    i, j = (idx - Int32(1)) % m + Int32(1), (idx - Int32(1)) ÷ m + Int32(1)
    @inbounds dst[i, j] = convert(eltype(dst), src[i, j])
    return nothing
end

function _tri_zero_kernel!(A, m::Int32, n::Int32, ::Val{UPPER}) where {UPPER}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > m * n && return nothing
    i, j = (idx - Int32(1)) % m + Int32(1), (idx - Int32(1)) ÷ m + Int32(1)
    (UPPER ? (i > j) : (i < j)) && (@inbounds A[i, j] = zero(eltype(A)))
    return nothing
end

function _tri_inplace!(A::StridedCuMatrix, ::Val{UPPER}) where {UPPER}
    m, n = size(A)
    tot = m * n
    tot == 0 && return A
    @cuda threads = 256 blocks = cld(tot, 256) _tri_zero_kernel!(A, Int32(m), Int32(n), Val(UPPER))
    return A
end

function _gather_vec_kernel!(
        dst, src, cols, d1::Int32, d2::Int32, d_pad::Int32, bidx::Int32,
        ::Val{ADJ}, ::Val{CONTIG},
    ) where {ADJ, CONTIG}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > d1 * d2 && return nothing
    i = (idx - Int32(1)) % d1 + Int32(1)
    j = (idx - Int32(1)) ÷ d1 + Int32(1)
    @inbounds if ADJ
        col = CONTIG ? (d_pad - i + Int32(1)) : cols[i]
        dst[i, j] = conj(src[j, col, bidx])
    else
        col = CONTIG ? (d_pad - j + Int32(1)) : cols[j]
        dst[i, j] = src[i, col, bidx]
    end
    return nothing
end
