# -----------------------------------------------------------------------------
# On-Device Float64 Tier-2 Gram (`XsyevBatched` / `Xsyevd`) & Tier-3 (`Xgesvdp`)
# -----------------------------------------------------------------------------

const _SVD_PARAMS_LOCK = ReentrantLock()
const _SVD_PARAMS = Dict{CUDA.CuContext, cuSOLVER.CuSolverParameters}()

function _get_cusolver_params()::cuSOLVER.CuSolverParameters
    ctx = _cuda_ctx()
    lock(_SVD_PARAMS_LOCK) do
        filter!(kv -> _cuda_ctx_isvalid(kv.first), _SVD_PARAMS)
        hit = get(_SVD_PARAMS, ctx, nothing)
        hit !== nothing && return hit
        return (_SVD_PARAMS[ctx] = cuSOLVER.CuSolverParameters())
    end
end

_reclaim_svd_params!()::Nothing = (lock(() -> empty!(_SVD_PARAMS), _SVD_PARAMS_LOCK); nothing)

function _cast_mat_kernel!(dst, src, m::Int32, n::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > m * n && return nothing
    i, j = (idx - Int32(1)) % m + Int32(1), (idx - Int32(1)) ÷ m + Int32(1)
    @inbounds dst[i, j] = convert(eltype(dst), src[i, j]); return nothing
end

function _cast_adjoint_kernel!(dst, src, m::Int32, n::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > m * n && return nothing
    i, j = (idx - Int32(1)) % m + Int32(1), (idx - Int32(1)) ÷ m + Int32(1)
    @inbounds dst[i, j] = convert(eltype(dst), conj(src[j, i])); return nothing
end

function _scale_cast_mat_kernel!(dst, src, s_inv, d1::Int32, d2::Int32, ::Val{ROWS}) where {ROWS}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > d1 * d2 && return nothing
    i, j = (idx - Int32(1)) % d1 + Int32(1), (idx - Int32(1)) ÷ d1 + Int32(1)
    @inbounds dst[i, j] = convert(eltype(dst), src[i, j] * s_inv[ROWS ? i : j]); return nothing
end

function _scale_cast_adjoint_kernel!(dst, src, ph, k::Int32, n::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > k * n && return nothing
    i = (idx - Int32(1)) % k + Int32(1)
    j = (idx - Int32(1)) ÷ k + Int32(1)
    @inbounds dst[i, j] = convert(eltype(dst), conj(src[j, i] * ph[i]))
    return nothing
end

function _gather_2d_cols_kernel!(dst, src, cols, m::Int32, k::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x; idx > m * k && return nothing
    i, j = (idx - Int32(1)) % m + Int32(1), (idx - Int32(1)) ÷ m + Int32(1)
    @inbounds dst[i, j] = src[i, cols[j]]; return nothing
end

function _gather_2d_rows_kernel!(dst, src, rows, k::Int32, n::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x; idx > k * n && return nothing
    i, j = (idx - Int32(1)) % k + Int32(1), (idx - Int32(1)) ÷ k + Int32(1)
    @inbounds dst[i, j] = src[rows[i], j]; return nothing
end

function _eye_fill_kernel!(A, m::Int32, n::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > m * n && return nothing
    i = (idx - Int32(1)) % m + Int32(1)
    j = (idx - Int32(1)) ÷ m + Int32(1)
    @inbounds A[i, j] = (i == j) ? one(eltype(A)) : zero(eltype(A))
    return nothing
end

@inline function _splitmix64_u64(x::UInt64)::UInt64
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

@inline function _splitmix64_f64(i::Int32, j::Int32, salt::UInt64)::Float64
    h = _splitmix64_u64(((UInt64(UInt32(i)) << 32) | UInt64(UInt32(j))) ⊻ salt)
    return Float64(h >> 11) * (2.0 / 9007199254740992.0) - 1.0
end

@inline _splitmix64_val(::Type{Float64}, i::Int32, j::Int32) = _splitmix64_f64(i, j, 0x243f6a8885a308d3)
@inline _splitmix64_val(::Type{ComplexF64}, i::Int32, j::Int32) =
    ComplexF64(_splitmix64_f64(i, j, 0x243f6a8885a308d3), _splitmix64_f64(i, j, 0x13198a2e03707344))

function _scale_or_fill_cols_kernel!(W, s_inv, m::Int32, k::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > m * k && return nothing
    i = (idx - Int32(1)) % m + Int32(1)
    j = (idx - Int32(1)) ÷ m + Int32(1)
    @inbounds inv_s = s_inv[j]
    @inbounds W[i, j] = inv_s != 0.0 ? (W[i, j] * inv_s) : _splitmix64_val(eltype(W), i, j)
    return nothing
end

@inline _diag_phase(r::Float64) = r < 0.0 ? -1.0 : 1.0
@inline function _diag_phase(r::ComplexF64)
    a = abs(r)
    return a > 0.0 ? r / a : one(ComplexF64)
end

function _extract_phase_diag_kernel!(ph, R, k::Int32)
    j = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j <= k && (@inbounds ph[j] = _diag_phase(R[j, j]))
    return nothing
end

function _pad_gram_diag_kernel!(G_arr, db::Int32, d_pad::Int32, bidx::Int32, pad_val::Float64)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > d_pad * d_pad && return nothing
    i = (idx - Int32(1)) % d_pad + Int32(1)
    j = (idx - Int32(1)) ÷ d_pad + Int32(1)
    if i > db || j > db
        @inbounds G_arr[i, j, bidx] = (i == j) ? convert(eltype(G_arr), pad_val) : zero(eltype(G_arr))
    end
    return nothing
end

for (gb, gf, ob, of, elty) in (
    (:cusolverDnDgeqrf_bufferSize, :cusolverDnDgeqrf, :cusolverDnDorgqr_bufferSize, :cusolverDnDorgqr, :Float64),
    (:cusolverDnZgeqrf_bufferSize, :cusolverDnZgeqrf, :cusolverDnZungqr_bufferSize, :cusolverDnZungqr, :ComplexF64),
)
    @eval function _householder_qr_reorth_f64!(W::StridedCuMatrix{$elty}, ph_d::CuVector{$elty})
        m, k = size(W); lda = max(1, stride(W, 2)); dh = cuSOLVER.dense_handle()
        tau_d = CUDA.CuVector{$elty}(undef, k); info_d = CUDA.CuVector{Cint}(undef, 1)
        try
            lg = Ref{Cint}(0); cuSOLVER.$gb(dh, m, k, W, lda, lg)
            lo = Ref{Cint}(0); cuSOLVER.$ob(dh, m, k, k, W, lda, tau_d, lo)
            buf_sz = () -> max(Int(lg[]), Int(lo[]), 1) * sizeof($elty)
            CUDA.with_workspace(dh.workspace_gpu, buf_sz) do buf
                ws = sizeof(buf) ÷ sizeof($elty)
                cuSOLVER.$gf(dh, m, k, W, lda, tau_d, buf, ws, info_d)
                @cuda threads = min(k, 256) blocks = cld(k, 256) _extract_phase_diag_kernel!(ph_d, W, Int32(k))
                cuSOLVER.$of(dh, m, k, k, W, lda, tau_d, buf, ws, info_d)
            end
        finally
            CUDA.unsafe_free!(info_d); CUDA.unsafe_free!(tau_d)
        end
        return nothing
    end
end

function _qr_reorth_f64!(W::StridedCuMatrix{T64}, ph_d::CuVector{T64}) where {T64}
    k = size(W, 2)
    G = CuMatrix{T64}(undef, k, k); info_d = CUDA.CuVector{Cint}(undef, 1); h_info = Vector{Cint}(undef, 1)
    ok = true
    try
        for _pass in 1:2
            mul!(G, W', W); _potrf_noallow!('U', G, info_d)
            copyto!(h_info, 1, info_d, 1, 1)
            if h_info[1] != 0; ok = false; break; end
            _tri_inplace!(G, Val(true))
            cuBLAS.trsm!('R', 'U', 'N', 'N', one(T64), G, W)
        end
        ok && fill!(ph_d, one(T64))
    finally
        CUDA.unsafe_free!(info_d); CUDA.unsafe_free!(G)
    end
    ok || _householder_qr_reorth_f64!(W, ph_d)
    return nothing
end

function _xsyev_batched!(A::CuArray{T, 3}, W::StridedCuMatrix{Tr}, info::StridedCuVector{Cint}) where {T, Tr}
    n, nb = Int64(size(A, 1)), Int64(size(A, 3))
    dh, params = cuSOLVER.dense_handle(), _get_cusolver_params()
    og, oc = Ref{Csize_t}(0), Ref{Csize_t}(0)
    cuSOLVER.cusolverDnXsyevBatched_bufferSize(dh, params, 'V', 'U', n, T, A, n, Tr, W, T, og, oc, nb)
    cuSOLVER.with_workspaces(dh.workspace_gpu, dh.workspace_cpu, og[], oc[]) do bg, bc
        cuSOLVER.cusolverDnXsyevBatched(dh, params, 'V', 'U', n, T, A, n, Tr, W, T, bg, sizeof(bg), bc, sizeof(bc), info, nb)
    end
    return nothing
end

function _xsyevd_single!(A::StridedCuMatrix{T}, W::StridedCuVector{Tr}, info::StridedCuVector{Cint}) where {T, Tr}
    n, lda = Int64(size(A, 1)), Int64(max(1, stride(A, 2)))
    dh, params = cuSOLVER.dense_handle(), _get_cusolver_params()
    og, oc = Ref{Csize_t}(0), Ref{Csize_t}(0)
    cuSOLVER.cusolverDnXsyevd_bufferSize(dh, params, 'V', 'U', n, T, A, lda, Tr, W, T, og, oc)
    cuSOLVER.with_workspaces(dh.workspace_gpu, dh.workspace_cpu, og[], oc[]) do bg, bc
        cuSOLVER.cusolverDnXsyevd(dh, params, 'V', 'U', n, T, A, lda, Tr, W, T, bg, sizeof(bg), bc, sizeof(bc), info)
    end
    return nothing
end

function _svd_gesvdp_f64!(A_d::StridedCuMatrix{T}) where {T <: LinearAlgebra.BlasFloat}
    m, n = size(A_d); p = min(m, n); Tr = real(T)
    p == 0 && return (CuMatrix{T}(undef, m, 0), Tr[], CuMatrix{T}(undef, 0, n))
    T64 = _promote_f64_type(T)
    U_d, Vh_d = CuMatrix{T}(undef, m, p), CuMatrix{T}(undef, p, n)
    A64_d = CuMatrix{T64}(undef, m, n)
    U64_d = (T === T64) ? U_d : CuMatrix{T64}(undef, m, p)
    S64_d, V64_d, info_d = CUDA.CuVector{Float64}(undef, p), CuMatrix{T64}(undef, n, p), CUDA.CuVector{Cint}(undef, 1)
    ok = false
    try
        T === T64 ? copyto!(A64_d, A_d) :
            @cuda threads = 256 blocks = cld(m * n, 256) _cast_mat_kernel!(A64_d, A_d, Int32(m), Int32(n))
        dh, params = cuSOLVER.dense_handle(), _get_cusolver_params()
        og, oc, h_err = Ref{Csize_t}(0), Ref{Csize_t}(0), Ref{Cdouble}(0)
        cuSOLVER.cusolverDnXgesvdp_bufferSize(dh, params, 'V', Cint(1), Int64(m), Int64(n),
            T64, A64_d, Int64(m), Float64, S64_d, T64, U64_d, Int64(m), T64, V64_d, Int64(n), T64, og, oc)
        cuSOLVER.with_workspaces(dh.workspace_gpu, dh.workspace_cpu, og[], oc[]) do bg, bc
            cuSOLVER.cusolverDnXgesvdp(dh, params, 'V', Cint(1), Int64(m), Int64(n),
                T64, A64_d, Int64(m), Float64, S64_d, T64, U64_d, Int64(m), T64, V64_d, Int64(n), T64,
                bg, sizeof(bg), bc, sizeof(bc), info_d, h_err)
        end
        info_h = Vector{Cint}(info_d)[1]
        info_h == 0 || throw(LinearAlgebra.LAPACKException(info_h))
        T !== T64 && @cuda threads = 256 blocks = cld(m * p, 256) _cast_mat_kernel!(U_d, U64_d, Int32(m), Int32(p))
        @cuda threads = 256 blocks = cld(p * n, 256) _cast_adjoint_kernel!(Vh_d, V64_d, Int32(p), Int32(n))
        S64_h = Vector{Float64}(S64_d); S_h = Tr === Float64 ? S64_h : Vector{Tr}(S64_h)
        ok = true; return (U_d, S_h, Vh_d)
    finally
        CUDA.unsafe_free!(info_d); CUDA.unsafe_free!(V64_d); CUDA.unsafe_free!(S64_d)
        U64_d === U_d || CUDA.unsafe_free!(U64_d); CUDA.unsafe_free!(A64_d)
        ok || (CUDA.unsafe_free!(Vh_d); CUDA.unsafe_free!(U_d))
    end
end

@inline _gram_f64_bucket(dim::Int)::Int = dim <= 32 ? 32 : nextpow(2, dim)

function _store_gram_eigs_f64!(
    h_S::Vector{Tr}, info_ok::BitVector, eig_meta::Vector{Any}, s_struct, sectors, descs,
    idxs, G_arr, A64_list, h_W::AbstractMatrix{Float64}, h_info::AbstractVector{Cint}, d_pad::Int,
) where {Tr}
    for (bi, i) in enumerate(idxs)
        d = descs[i]; rs = s_struct[sectors[i]]
        info_ok[i] = (h_info[bi] == 0)
        s64_b = Vector{Float64}(undef, d.minmn)
        @inbounds for j in 1:d.minmn
            λ = h_W[d_pad - j + 1, bi]
            isfinite(λ) || (info_ok[i] = false; λ = 0.0)
            σ = sqrt(max(λ, 0.0))
            s64_b[j] = σ
            h_S[first(rs) + j - 1] = convert(Tr, σ)
        end
        eig_meta[i] = (:f64, G_arr, Int32(bi), Int32(d_pad), d.m <= d.n, A64_list[i], s64_b)
    end
    return nothing
end

function _recover_gram_block_f64!(
    U_out::StridedCuMatrix{T}, Vh_out::StridedCuMatrix{T}, A64_c::CuMatrix{T64},
    eig_arr::CuArray{T64, 3}, bidx::Int32, d_pad::Int32, keep::Vector{Int}, s64_b::Vector{Float64}, left_side::Bool,
) where {T, T64}
    k = length(keep); m, n = size(A64_c)
    smax = isempty(s64_b) ? 0.0 : s64_b[1]
    if smax == 0.0
        @cuda threads = 256 blocks = cld(m * k, 256) _eye_fill_kernel!(U_out, Int32(m), Int32(k))
        @cuda threads = 256 blocks = cld(k * n, 256) _eye_fill_kernel!(Vh_out, Int32(k), Int32(n))
        return nothing
    end
    s_kept = Float64[s64_b[j] for j in keep]
    need_qr = minimum(s_kept) < 1.0e-5 * smax
    perm = (need_qr && !issorted(s_kept; rev = true)) ? sortperm(s_kept; rev = true) : nothing
    keep_ord = perm === nothing ? keep : keep[perm]
    s_ord = perm === nothing ? s_kept : s_kept[perm]
    contig = _is_prefix_range(keep_ord)
    cols_d = contig ? CUDA.CuVector{Int32}(undef, 0) : CUDA.CuVector{Int32}(Int32[d_pad - j + 1 for j in keep_ord])
    E64 = CuMatrix{T64}(undef, left_side ? m : n, k)
    if !need_qr
        s_inv_d = CUDA.CuVector{Float64}(Float64[iszero(s) ? 0.0 : inv(s) for s in s_ord])
        M64 = CuMatrix{T64}(undef, left_side ? k : m, left_side ? n : k)
        try
            if left_side
                @cuda threads = 256 blocks = cld(m * k, 256) _gather_vec_kernel!(E64, eig_arr, cols_d, Int32(m), Int32(k), d_pad, bidx, Val(false), Val(contig))
                mul!(M64, E64', A64_c)
                @cuda threads = 256 blocks = cld(m * k, 256) _cast_mat_kernel!(U_out, E64, Int32(m), Int32(k))
                @cuda threads = 256 blocks = cld(k * n, 256) _scale_cast_mat_kernel!(Vh_out, M64, s_inv_d, Int32(k), Int32(n), Val(true))
            else
                @cuda threads = 256 blocks = cld(n * k, 256) _gather_vec_kernel!(E64, eig_arr, cols_d, Int32(n), Int32(k), d_pad, bidx, Val(false), Val(contig))
                mul!(M64, A64_c, E64)
                @cuda threads = 256 blocks = cld(k * n, 256) _cast_adjoint_kernel!(Vh_out, E64, Int32(k), Int32(n))
                @cuda threads = 256 blocks = cld(m * k, 256) _scale_cast_mat_kernel!(U_out, M64, s_inv_d, Int32(m), Int32(k), Val(false))
            end
        finally
            CUDA.unsafe_free!(M64); CUDA.unsafe_free!(E64); CUDA.unsafe_free!(cols_d); CUDA.unsafe_free!(s_inv_d)
        end
    else
        floor_sig = 1.0e-7 * smax
        s_inv_d = CUDA.CuVector{Float64}(Float64[s > floor_sig ? inv(s) : 0.0 for s in s_ord])
        ph_d = CUDA.CuVector{T64}(undef, k)
        W64 = CuMatrix{T64}(undef, left_side ? n : m, k)
        U_dst = perm === nothing ? U_out : CuMatrix{T}(undef, m, k)
        Vh_dst = perm === nothing ? Vh_out : CuMatrix{T}(undef, k, n)
        try
            if left_side
                @cuda threads = 256 blocks = cld(m * k, 256) _gather_vec_kernel!(E64, eig_arr, cols_d, Int32(m), Int32(k), d_pad, bidx, Val(false), Val(contig))
                mul!(W64, A64_c', E64)
                @cuda threads = 256 blocks = cld(n * k, 256) _scale_or_fill_cols_kernel!(W64, s_inv_d, Int32(n), Int32(k))
                _qr_reorth_f64!(W64, ph_d)
                @cuda threads = 256 blocks = cld(m * k, 256) _cast_mat_kernel!(U_dst, E64, Int32(m), Int32(k))
                @cuda threads = 256 blocks = cld(k * n, 256) _scale_cast_adjoint_kernel!(Vh_dst, W64, ph_d, Int32(k), Int32(n))
            else
                @cuda threads = 256 blocks = cld(n * k, 256) _gather_vec_kernel!(E64, eig_arr, cols_d, Int32(n), Int32(k), d_pad, bidx, Val(false), Val(contig))
                mul!(W64, A64_c, E64)
                @cuda threads = 256 blocks = cld(m * k, 256) _scale_or_fill_cols_kernel!(W64, s_inv_d, Int32(m), Int32(k))
                _qr_reorth_f64!(W64, ph_d)
                @cuda threads = 256 blocks = cld(k * n, 256) _cast_adjoint_kernel!(Vh_dst, E64, Int32(k), Int32(n))
                @cuda threads = 256 blocks = cld(m * k, 256) _scale_cast_mat_kernel!(U_dst, W64, ph_d, Int32(m), Int32(k), Val(false))
            end
            if perm !== nothing
                invp_d = CUDA.CuVector{Int32}(Int32[invperm(perm)...])
                try
                    @cuda threads = 256 blocks = cld(m * k, 256) _gather_2d_cols_kernel!(U_out, U_dst, invp_d, Int32(m), Int32(k))
                    @cuda threads = 256 blocks = cld(k * n, 256) _gather_2d_rows_kernel!(Vh_out, Vh_dst, invp_d, Int32(k), Int32(n))
                finally
                    CUDA.unsafe_free!(invp_d)
                end
            end
        finally
            perm === nothing || (CUDA.unsafe_free!(U_dst); CUDA.unsafe_free!(Vh_dst))
            CUDA.unsafe_free!(W64); CUDA.unsafe_free!(ph_d); CUDA.unsafe_free!(E64); CUDA.unsafe_free!(cols_d); CUDA.unsafe_free!(s_inv_d)
        end
    end
    return nothing
end

function _run_tier2_gram_f64!(t::TensorMap{T}, tier2::Vector{Int}, sectors, descs, s_struct, h_S, info_ok, eig_meta, tmp_allocs) where {T}
    T64 = _promote_f64_type(T)
    buckets = Dict{Int, Vector{Int}}()
    single_idxs = Int[]
    A64_list = Dict{Int, CuMatrix{T64}}()
    for i in tier2
        d = descs[i]; A_c = block(t, sectors[i])
        A64 = CuMatrix{T64}(undef, d.m, d.n); push!(tmp_allocs, A64)
        T === T64 ? copyto!(A64, A_c) : @cuda threads = 256 blocks = cld(d.len, 256) _cast_mat_kernel!(A64, A_c, Int32(d.m), Int32(d.n))
        A64_list[i] = A64
        d.minmn <= 128 ? push!(get!(buckets, _gram_f64_bucket(d.minmn), Int[]), i) : push!(single_idxs, i)
    end
    b_list = collect(values(buckets))
    for i in single_idxs; push!(b_list, Int[i]); end
    tot_w = 0; tot_info = 0
    b_meta = Vector{Tuple{Vector{Int}, Int, Any, Int, Int}}(undef, length(b_list))
    for (bi, idxs) in enumerate(b_list)
        d_pad = maximum(i -> descs[i].minmn, idxs); nb_g = length(idxs)
        b_meta[bi] = (idxs, d_pad, nothing, tot_w, tot_info)
        tot_w += d_pad * nb_g; tot_info += nb_g
    end
    W_all = tot_w > 0 ? CUDA.CuVector{Float64}(undef, tot_w) : CUDA.CuVector{Float64}(undef, 0)
    info_all = tot_info > 0 ? CUDA.CuVector{Cint}(undef, tot_info) : CUDA.CuVector{Cint}(undef, 0)
    tot_w > 0 && push!(tmp_allocs, W_all); tot_info > 0 && push!(tmp_allocs, info_all)
    for (bi, (idxs, d_pad, _, w_off, i_off)) in enumerate(b_meta)
        nb_g = length(idxs)
        W_b = reshape(view(W_all, w_off + 1:w_off + d_pad * nb_g), d_pad, nb_g)
        info_d = view(info_all, i_off + 1:i_off + nb_g)
        if nb_g == 1
            i1 = idxs[1]; d = descs[i1]; A64 = A64_list[i1]
            G = CuMatrix{T64}(undef, d_pad, d_pad); push!(tmp_allocs, G)
            d.m <= d.n ? mul!(G, A64, A64') : mul!(G, A64', A64)
            _xsyevd_single!(G, view(W_b, :, 1), info_d)
            G_arr = reshape(G, d_pad, d_pad, 1)
        else
            G_arr = CuArray{T64, 3}(undef, d_pad, d_pad, nb_g); push!(tmp_allocs, G_arr)
            for (si, i) in enumerate(idxs)
                d = descs[i]; db = d.minmn; A64 = A64_list[i]
                G_sub = view(G_arr, 1:db, 1:db, si)
                d.m <= d.n ? mul!(G_sub, A64, A64') : mul!(G_sub, A64', A64)
                if db < d_pad
                    n2 = Float64(norm(A64))^2
                    pv = isfinite(n2) ? min(Float64(floatmax(Float64)) / 4.0, max(1.0, 2.0 * n2)) : Float64(floatmax(Float64)) / 4.0
                    @cuda threads = 256 blocks = cld(d_pad * d_pad, 256) _pad_gram_diag_kernel!(G_arr, Int32(db), Int32(d_pad), Int32(si), -pv)
                end
            end
            _xsyev_batched!(G_arr, W_b, info_d)
        end
        b_meta[bi] = (idxs, d_pad, G_arr, w_off, i_off)
    end
    if tot_w > 0
        h_W_all = Vector{Float64}(W_all); h_info_all = Vector{Cint}(info_all)
        for (idxs, d_pad, G_arr, w_off, i_off) in b_meta
            nb_g = length(idxs)
            h_W = reshape(view(h_W_all, w_off + 1:w_off + d_pad * nb_g), d_pad, nb_g)
            h_info = view(h_info_all, i_off + 1:i_off + nb_g)
            _store_gram_eigs_f64!(h_S, info_ok, eig_meta, s_struct, sectors, descs, idxs, G_arr, A64_list, h_W, h_info, d_pad)
        end
    end
    return nothing
end
