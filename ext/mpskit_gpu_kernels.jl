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

# Shared Gram-matrix padding kernel for batched Hermitian eigensolves (`syevjBatched` / `XsyevBatched`).
# When `COPY_SRC == true`, copies the `d_b × d_b` leading block from `src` into `dst[:, :, bidx]`
# while computing `trace(|diag|)`; when `COPY_SRC == false`, reads the diagonal in place from
# `dst[:, :, bidx]` and only fills the padded entries `(i > d_b || j > d_b)`.
# Padded diagonal entries are set to `-min(max_pv, 2 * trace(|diag|))` so padded eigenmodes stay
# strictly below all physical Gram eigenvalues `>= 0`.
function _gram_pad_kernel!(
        dst, src, d_b::Int32, d_pad::Int32, bidx::Int32, ::Val{COPY_SRC},
    ) where {COPY_SRC}
    tid = Int(threadIdx().x)
    sh = CuStaticSharedArray(Float64, 256)
    local_tr = 0.0
    idx_d = tid
    while idx_d <= Int(d_b)
        @inbounds local_tr += abs(Float64(real(COPY_SRC ? src[idx_d, idx_d] : dst[idx_d, idx_d, bidx])))
        idx_d += Int(blockDim().x)
    end
    @inbounds sh[tid] = local_tr
    sync_threads()
    s = 128
    while s >= 1
        if tid <= s
            @inbounds sh[tid] += sh[tid + s]
        end
        sync_threads()
        s >>= 1
    end
    if tid == 1
        tr_g = @inbounds sh[1]
        max_pv = Float64(floatmax(real(eltype(dst)))) / 4.0
        pv = isfinite(tr_g) ? (tr_g > 0.0 ? min(max_pv, 2.0 * tr_g) : 1.0) : max_pv
        @inbounds sh[1] = -pv
    end
    sync_threads()
    pad_val = convert(eltype(dst), @inbounds sh[1])
    tot32 = d_pad * d_pad
    idx32 = Int32(tid)
    bdim32 = Int32(blockDim().x)
    while idx32 <= tot32
        p32 = idx32 - Int32(1)
        i = p32 % d_pad + Int32(1)
        j = p32 ÷ d_pad + Int32(1)
        if COPY_SRC
            @inbounds dst[i, j, bidx] = (i <= d_b && j <= d_b) ? src[i, j] : (i == j ? pad_val : zero(eltype(dst)))
        elseif i > d_b || j > d_b
            @inbounds dst[i, j, bidx] = (i == j) ? pad_val : zero(eltype(dst))
        end
        idx32 += bdim32
    end
    return nothing
end
