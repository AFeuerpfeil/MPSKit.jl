# -----------------------------------------------------------------------------
# TieredGPUQR: Single-DMA CPU-Hybrid LAPACK QR/LQ + GPU CholeskyQR2
# -----------------------------------------------------------------------------

struct _BlockDesc
    idx::Int
    m::Int
    n::Int
    minmn::Int
    offset::Int
    len::Int
end

function _collect_block_descs(W::TensorKit.HomSpace)
    bs = TensorKit.blockstructure(W)
    descs = Vector{_BlockDesc}(undef, length(bs))
    sectors = Vector{TensorKit.sectortype(W)}(undef, length(bs))
    total = 0
    k = 0
    for (c, ((m, n), r)) in pairs(bs)
        k += 1
        len = m * n
        descs[k] = _BlockDesc(k, m, n, min(m, n), first(r) - 1, len)
        sectors[k] = c
        total += len
    end
    return sectors, descs, total
end

# Shared cast copy & multi-threaded sector dispatcher for Tier 1 QR/LQ and SVD
@inline function _copy_cast!(dst::AbstractVector{Td}, doff::Int, src::AbstractVector{Ts}, soff::Int, n::Int) where {Td, Ts}
    if Td === Ts
        @inbounds copyto!(dst, doff, src, soff, n)
    else
        @inbounds @simd for j in 0:(n - 1)
            dst[doff + j] = convert(Td, src[soff + j])
        end
    end
    return dst
end

@inline _use_mt_sectors(descs::Vector{_BlockDesc}, total_elems::Int)::Bool =
    length(descs) >= 2 && Threads.nthreads() > 1 && total_elems >= 1024 && LinearAlgebra.BLAS.get_num_threads() == 1

function _foreach_sector_mt!(f::F, descs::Vector{_BlockDesc}) where {F}
    nb = length(descs)
    order = sortperm(descs; by = d -> d.m * d.n * d.minmn, rev = true)
    next = Threads.Atomic{Int}(1)
    Threads.@threads for _ in 1:min(Threads.nthreads(), nb)
        while true
            k = Threads.atomic_add!(next, 1); k > nb && break
            f(@inbounds order[k])
        end
    end
    return nothing
end

function _run_sectors!(f::F, descs::Vector{_BlockDesc}, total_elems::Int) where {F}
    if _use_mt_sectors(descs, total_elems)
        _foreach_sector_mt!(f, descs)
    else
        for i in eachindex(descs); f(i); end
    end
    return nothing
end

# Reusable page-locked host scratch buffers backed by CUDA.CUDACore.HostMemory
mutable struct _PinnedHostBuf{T}
    data::Vector{T}
    mem::CUDA.CUDACore.HostMemory
    ctx::CUDA.CuContext
    freed::Bool
end

function _free_pinned_buf!(buf::_PinnedHostBuf)
    buf.freed && return nothing
    buf.freed = true
    mem = buf.mem
    pointer(mem) != C_NULL && _cuda_ctx_isvalid(buf.ctx) && CUDA.context!(() -> CUDA.CUDACore.free(mem), buf.ctx)
    return nothing
end

function _alloc_pinned_buf(::Type{T}, n::Int)::_PinnedHostBuf{T} where {T}
    need = max(n, 1); ctx = _cuda_ctx()
    mem = CUDA.CUDACore.alloc(CUDA.CUDACore.HostMemory, need * sizeof(T))
    data = unsafe_wrap(Array, convert(Ptr{T}, pointer(mem)), (need,); own = false)
    buf = _PinnedHostBuf{T}(data, mem, ctx, false)
    finalizer(_free_pinned_buf!, buf)
    return buf
end

mutable struct _HostScratch{T}
    ctx::CUDA.CuContext
    in_buf::Union{Nothing, _PinnedHostBuf{T}}
    out1_buf::Union{Nothing, _PinnedHostBuf{T}}
    out2_buf::Union{Nothing, _PinnedHostBuf{T}}
    work_a::Vector{T}; work_q::Vector{T}; work_r::Vector{T}; tau::Vector{T}
end

const _HOST_LOCK = ReentrantLock()
const _HOST_SCRATCH = Dict{Tuple{UInt, DataType}, Any}()

function _ensure_pinned!(sc::_HostScratch{T}, slot::Symbol, n::Int) where {T}
    need = max(n, 1)
    buf = getfield(sc, slot)::Union{Nothing, _PinnedHostBuf{T}}
    buf !== nothing && !buf.freed && length(buf.data) >= need && return buf
    buf !== nothing && (setfield!(sc, slot, nothing); _free_pinned_buf!(buf))
    nb = _alloc_pinned_buf(T, need); setfield!(sc, slot, nb)
    return nb
end

function _get_host_scratch_locked(::Type{T})::_HostScratch{T} where {T}
    ctx = _cuda_ctx(); key = (UInt(ctx.handle), T)
    filter!(kv -> _cuda_ctx_isvalid(kv.second.ctx), _HOST_SCRATCH)
    hit = get(_HOST_SCRATCH, key, nothing)
    hit !== nothing && return hit::_HostScratch{T}
    return (_HOST_SCRATCH[key] = _HostScratch{T}(ctx, nothing, nothing, nothing, T[], T[], T[], T[]))
end

function _reclaim_host_scratch!()::Nothing
    lock(_HOST_LOCK) do
        entries = collect(values(_HOST_SCRATCH)); empty!(_HOST_SCRATCH)
        for sc in entries, slot in (:in_buf, :out1_buf, :out2_buf)
            b = getfield(sc, slot)
            b !== nothing && (setfield!(sc, slot, nothing); _free_pinned_buf!(b))
        end
    end
    return nothing
end

# Triangular-zeroing & diagonal-extract kernels (zero scalar indexing)
function _tri_zero_kernel!(A, m::Int32, n::Int32, ::Val{UPPER}) where {UPPER}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > m * n && return nothing
    i, j = (idx - Int32(1)) % m + Int32(1), (idx - Int32(1)) ÷ m + Int32(1)
    (UPPER ? (i > j) : (i < j)) && (@inbounds A[i, j] = zero(eltype(A)))
    return nothing
end

function _extract_diag_kernel!(d, A, k::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= k && (@inbounds d[i] = A[i, i])
    return nothing
end

function _tri_inplace!(A::StridedCuMatrix, ::Val{UPPER}) where {UPPER}
    m, n = size(A); tot = m * n
    tot == 0 && return A
    @cuda threads = 256 blocks = cld(tot, 256) _tri_zero_kernel!(A, Int32(m), Int32(n), Val(UPPER))
    return A
end

function _check_chol_diag_cond(R::StridedCuMatrix{T}, d_buf::CuVector{T}, h_buf::Vector{T}, cond_tol::Real)::Bool where {T}
    k = min(size(R, 1), size(R, 2))
    k == 0 && return true
    @cuda threads = min(k, 256) blocks = cld(k, 256) _extract_diag_kernel!(d_buf, R, Int32(k))
    copyto!(h_buf, 1, d_buf, 1, k)
    dmax = 0.0; dmin = Inf
    @inbounds for i in 1:k
        v = Float64(real(h_buf[i]))
        (isfinite(v) && v > 0.0) || return false
        v > dmax && (dmax = v); v < dmin && (dmin = v)
    end
    return dmax == 0.0 || (dmin / dmax) >= Float64(cond_tol)
end

for (bname, fname, elty) in (
    (:cusolverDnSpotrf_bufferSize, :cusolverDnSpotrf, :Float32),
    (:cusolverDnDpotrf_bufferSize, :cusolverDnDpotrf, :Float64),
    (:cusolverDnCpotrf_bufferSize, :cusolverDnCpotrf, :ComplexF32),
    (:cusolverDnZpotrf_bufferSize, :cusolverDnZpotrf, :ComplexF64),
)
    @eval function _potrf_noallow!(uplo::Char, A::StridedCuMatrix{$elty}, info_buf::CuVector{Cint})
        n, lda, dh = size(A, 1), max(1, stride(A, 2)), cuSOLVER.dense_handle()
        buf_sz = () -> (out = Ref{Cint}(0); cuSOLVER.$bname(dh, uplo, n, A, lda, out); Int(out[]) * sizeof($elty))
        CUDA.with_workspace(dh.workspace_gpu, buf_sz) do buffer
            cuSOLVER.$fname(dh, uplo, n, A, lda, buffer, sizeof(buffer) ÷ sizeof($elty), info_buf)
        end
        return nothing
    end
end

# Host LAPACK QR / LQ helpers on contiguous matrices
function _cpu_orth_block!(F1::Matrix{T}, F2::Matrix{T}, A::Matrix{T}, tau::Vector{T}, positive::Bool, ::Val{IS_LQ}) where {T, IS_LQ}
    m, n = size(A); k = min(m, n)
    if IS_LQ
        _MAK.YALAPACK.gelqf!(A, view(tau, 1:k))
        @inbounds for j in 1:k, i in 1:m; F1[i, j] = i >= j ? A[i, j] : zero(T); end
        @inbounds for j in 1:n, i in 1:k; F2[i, j] = A[i, j]; end
        _MAK.YALAPACK.unglq!(F2, view(tau, 1:k))
        if positive
            @inbounds for i in 1:k
                s = _MAK.sign_safe(F1[i, i]); sc = conj(s)
                for j in 1:n; F2[i, j] *= s; end; for ii in 1:m; F1[ii, i] *= sc; end
            end
        end
    else
        _MAK.YALAPACK.geqrf!(A, view(tau, 1:k))
        @inbounds for j in 1:n, i in 1:k; F2[i, j] = i <= j ? A[i, j] : zero(T); end
        @inbounds for j in 1:k, i in 1:m; F1[i, j] = A[i, j]; end
        _MAK.YALAPACK.ungqr!(F1, view(tau, 1:k))
        if positive
            @inbounds for j in 1:k
                s = _MAK.sign_safe(F2[j, j]); sc = conj(s)
                for i in 1:m; F1[i, j] *= s; end; for jj in 1:n; F2[j, jj] *= sc; end
            end
        end
    end
    return nothing
end

function _orth_sector_block!(h_o1::Vector{T}, h_o2::Vector{T}, h_in::Vector{T},
    d::_BlockDesc, off1::Int, off2::Int, positive::Bool, ::Val{IS_LQ}, ::Type{Tw}) where {T, IS_LQ, Tw}
    m, n, k = d.m, d.n, d.minmn
    A = Matrix{Tw}(undef, m, n); _copy_cast!(vec(A), 1, h_in, d.offset + 1, d.len)
    F1, F2 = Matrix{Tw}(undef, m, k), Matrix{Tw}(undef, k, n)
    _cpu_orth_block!(F1, F2, A, Vector{Tw}(undef, k), positive, Val(IS_LQ))
    _copy_cast!(h_o1, off1, vec(F1), 1, m * k); _copy_cast!(h_o2, off2, vec(F2), 1, k * n)
    return nothing
end

function _cpu_hybrid_orth_work!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, out1, out2, sectors,
    descs::Vector{_BlockDesc}, total_elems::Int, positive::Bool, ::Val{IS_LQ}, ::Type{Tw}) where {T, S, N₁, N₂, IS_LQ, Tw}
    nb = length(descs)
    lock(_HOST_LOCK)
    did_h2d = false
    try
        sc = _get_host_scratch_locked(T); n1, n2 = length(out1.data), length(out2.data)
        h_in = _ensure_pinned!(sc, :in_buf, total_elems).data
        h_o1 = _ensure_pinned!(sc, :out1_buf, n1).data
        h_o2 = _ensure_pinned!(sc, :out2_buf, n2).data
        copyto!(h_in, 1, t.data, 1, total_elems)
        bs1, bs2 = TensorKit.blockstructure(space(out1)), TensorKit.blockstructure(space(out2))
        offs1, offs2 = Int[first(bs1[c][2]) for c in sectors], Int[first(bs2[c][2]) for c in sectors]
        if !_use_mt_sectors(descs, total_elems) && Tw === T
            for i in 1:nb
                d = @inbounds descs[i]; m, n, k = d.m, d.n, d.minmn
                resize!(sc.work_a, d.len); resize!(sc.tau, k); resize!(sc.work_q, m * k); resize!(sc.work_r, k * n)
                @inbounds copyto!(sc.work_a, 1, h_in, d.offset + 1, d.len)
                _cpu_orth_block!(reshape(sc.work_q, m, k), reshape(sc.work_r, k, n), reshape(sc.work_a, m, n), sc.tau, positive, Val(IS_LQ))
                @inbounds copyto!(h_o1, offs1[i], sc.work_q, 1, m * k); copyto!(h_o2, offs2[i], sc.work_r, 1, k * n)
            end
        else
            _run_sectors!(descs, total_elems) do i
                @inbounds _orth_sector_block!(h_o1, h_o2, h_in, descs[i], offs1[i], offs2[i], positive, Val(IS_LQ), Tw)
            end
        end
        if n1 > 0 || n2 > 0
            did_h2d = true; n1 > 0 && copyto!(out1.data, 1, h_o1, 1, n1); n2 > 0 && copyto!(out2.data, 1, h_o2, 1, n2)
        end
    finally
        try; did_h2d && CUDA.synchronize(CUDA.stream()); finally; unlock(_HOST_LOCK); end
    end
    return out1, out2
end

function _pack_blocks_kernel!(dst, src, src_offs, dst_offs, lens)
    b = Int(blockIdx().y)
    idx = (Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x)
    @inbounds idx <= Int(lens[b]) && (dst[Int(dst_offs[b]) + idx] = src[Int(src_offs[b]) + idx])
    return nothing
end

function _scatter_orth_blocks_kernel!(f1, f2, packed, d1_offs, p1_offs, l1s, d2_offs, p2_offs, l2s)
    b = Int(blockIdx().y)
    idx = (Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x)
    @inbounds idx <= Int(l1s[b]) && (f1[Int(d1_offs[b]) + idx] = packed[Int(p1_offs[b]) + idx])
    @inbounds idx <= Int(l2s[b]) && (f2[Int(d2_offs[b]) + idx] = packed[Int(p2_offs[b]) + idx])
    return nothing
end

function _cpu_hybrid_orth_subset!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, out1, out2, sectors,
    descs::Vector{_BlockDesc}, small_idxs::Vector{Int}, small_elems::Int, positive::Bool, ::Val{IS_LQ}, ::Type{Tw}) where {T, S, N₁, N₂, IS_LQ, Tw}
    nb_s = length(small_idxs)
    bs1, bs2 = TensorKit.blockstructure(space(out1)), TensorKit.blockstructure(space(out2))
    sub_descs = Vector{_BlockDesc}(undef, nb_s)
    offs1, offs2 = Vector{Int}(undef, nb_s), Vector{Int}(undef, nb_s)
    h_meta = Vector{Int32}(undef, 9 * nb_s)
    pin = 0; po1 = 0; po2 = 0; max_in = 0; max_o1 = 0; max_o2 = 0
    @inbounds for (k, idx) in enumerate(small_idxs)
        d = descs[idx]; c = sectors[idx]; l1, l2 = d.m * d.minmn, d.minmn * d.n
        sub_descs[k] = _BlockDesc(k, d.m, d.n, d.minmn, pin, d.len)
        offs1[k] = po1 + 1; offs2[k] = po2 + 1
        h_meta[k] = Int32(d.offset); h_meta[nb_s + k] = Int32(pin); h_meta[2nb_s + k] = Int32(d.len)
        h_meta[3nb_s + k] = Int32(first(bs1[c][2]) - 1); h_meta[4nb_s + k] = Int32(po1); h_meta[5nb_s + k] = Int32(l1)
        h_meta[6nb_s + k] = Int32(first(bs2[c][2]) - 1); h_meta[7nb_s + k] = Int32(po2); h_meta[8nb_s + k] = Int32(l2)
        pin += d.len; po1 += l1; po2 += l2
        d.len > max_in && (max_in = d.len); l1 > max_o1 && (max_o1 = l1); l2 > max_o2 && (max_o2 = l2)
    end
    sum_o1, sum_o2 = po1, po2
    @inbounds for k in 1:nb_s; offs2[k] += sum_o1; h_meta[7nb_s + k] += Int32(sum_o1); end
    sum_out = sum_o1 + sum_o2; max_out = max(max_o1, max_o2)
    d_meta = CUDA.CuVector{Int32}(h_meta)
    d_pin = CUDA.CuVector{T}(undef, max(small_elems, 1))
    d_pout = CUDA.CuVector{T}(undef, max(sum_out, 1))
    lock(_HOST_LOCK)
    did_h2d = false
    try
        max_in > 0 && @cuda threads = 256 blocks = (cld(max_in, 256), nb_s) _pack_blocks_kernel!(
            d_pin, t.data, view(d_meta, 1:nb_s), view(d_meta, nb_s + 1:2nb_s), view(d_meta, 2nb_s + 1:3nb_s))
        sc = _get_host_scratch_locked(T)
        h_in, h_out = _ensure_pinned!(sc, :in_buf, small_elems).data, _ensure_pinned!(sc, :out1_buf, sum_out).data
        small_elems > 0 && copyto!(h_in, 1, d_pin, 1, small_elems)
        _run_sectors!(sub_descs, small_elems) do k
            @inbounds _orth_sector_block!(h_out, h_out, h_in, sub_descs[k], offs1[k], offs2[k], positive, Val(IS_LQ), Tw)
        end
        if sum_out > 0
            did_h2d = true; copyto!(d_pout, 1, h_out, 1, sum_out)
            max_out > 0 && @cuda threads = 256 blocks = (cld(max_out, 256), nb_s) _scatter_orth_blocks_kernel!(
                out1.data, out2.data, d_pout, view(d_meta, 3nb_s + 1:4nb_s), view(d_meta, 4nb_s + 1:5nb_s),
                view(d_meta, 5nb_s + 1:6nb_s), view(d_meta, 6nb_s + 1:7nb_s), view(d_meta, 7nb_s + 1:8nb_s), view(d_meta, 8nb_s + 1:9nb_s))
        end
    finally
        try; did_h2d && CUDA.synchronize(CUDA.stream()); finally
            unlock(_HOST_LOCK); CUDA.unsafe_free!(d_pout); CUDA.unsafe_free!(d_pin); CUDA.unsafe_free!(d_meta)
        end
    end
    return out1, out2
end

function _chol_pass!(Q, G, P, info_buf, h_info, d_diag, h_diag, cond_tol, check_cond::Bool, ::Val{IS_LQ})::Bool where {IS_LQ}
    T = eltype(Q); uplo = IS_LQ ? 'L' : 'U'
    IS_LQ ? mul!(G, Q, Q') : mul!(G, Q', Q)
    _potrf_noallow!(uplo, G, info_buf)
    copyto!(h_info, 1, info_buf, 1, 1); h_info[1] == 0 || return false
    copyto!(P, G); _tri_inplace!(P, Val(!IS_LQ))
    check_cond && (_check_chol_diag_cond(P, d_diag, h_diag, cond_tol) || return false)
    cuBLAS.trsm!(IS_LQ ? 'L' : 'R', uplo, 'N', 'N', one(T), P, Q)
    return true
end

function _gpu_cholqr2_block!(F1::StridedCuMatrix{T}, F2::StridedCuMatrix{T}, A::StridedCuMatrix{T},
    G::StridedCuMatrix{T}, P1::StridedCuMatrix{T}, P2::StridedCuMatrix{T},
    info_buf::CuVector{Cint}, h_info::Vector{Cint}, d_diag::CuVector{T}, h_diag::Vector{T},
    cond_tol::Float64, ::Val{IS_LQ})::Bool where {T, IS_LQ}
    m, n = size(A); k = IS_LQ ? m : n
    (IS_LQ ? (m <= n) : (m >= n)) || return false
    k == 0 && return true
    Q = IS_LQ ? F2 : F1; copyto!(Q, A)
    _chol_pass!(Q, G, P1, info_buf, h_info, d_diag, h_diag, cond_tol, true, Val(IS_LQ)) || return false
    _chol_pass!(Q, G, P2, info_buf, h_info, d_diag, h_diag, cond_tol, false, Val(IS_LQ)) || return false
    IS_LQ ? (mul!(F1, P1, P2); _tri_inplace!(F1, Val(false))) : (mul!(F2, P2, P1); _tri_inplace!(F2, Val(true)))
    return true
end

function _fallback_orth_block!(F1::StridedCuMatrix{T}, F2::StridedCuMatrix{T}, A::StridedCuMatrix{T}, alg::TieredGPUQR, ::Val{IS_LQ}) where {T, IS_LQ}
    m, n = size(A); k = min(m, n)
    if m * n <= alg.cpu_total_max
        Tw = (alg.promote_f64 && real(T) === Float32) ? _promote_f64_type(T) : T
        h_1, h_2 = Matrix{Tw}(undef, m, k), Matrix{Tw}(undef, k, n)
        _cpu_orth_block!(h_1, h_2, Matrix{Tw}(Matrix{T}(A)), Vector{Tw}(undef, k), alg.positive, Val(IS_LQ))
        copyto!(F1, Tw === T ? h_1 : Matrix{T}(h_1)); copyto!(F2, Tw === T ? h_2 : Matrix{T}(h_2))
    else
        h_alg = _MAK.Householder(; positive = alg.positive)
        IS_LQ ? _MAK.lq_compact!(A, (F1, F2), h_alg) : _MAK.qr_compact!(A, (F1, F2), h_alg)
    end
    return nothing
end

function _tiered_orth_impl!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, out, alg::TieredGPUQR, ::Val{IS_LQ}) where {T <: LinearAlgebra.BlasFloat, S, N₁, N₂, IS_LQ}
    W = space(t); V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
    F1, F2 = out === nothing ? (similar(t, codomain(t) ← V_Q), similar(t, V_Q ← domain(t))) : out
    sectors, descs, total_elems = _collect_block_descs(W)
    isempty(descs) && return F1, F2
    Tw = (alg.promote_f64 && real(T) === Float32) ? _promote_f64_type(T) : T
    if total_elems <= alg.cpu_total_max && all(d -> d.minmn <= alg.cpu_max_dim, descs)
        return _cpu_hybrid_orth_work!(t, F1, F2, sectors, descs, total_elems, alg.positive, Val(IS_LQ), Tw)
    end
    small_idxs, large_idxs = Int[], Int[]; small_elems = 0
    for d in descs
        (d.minmn <= alg.cpu_max_dim && small_elems + d.len <= alg.cpu_total_max) ? (push!(small_idxs, d.idx); small_elems += d.len) : push!(large_idxs, d.idx)
    end
    !isempty(small_idxs) && _cpu_hybrid_orth_subset!(t, F1, F2, sectors, descs, small_idxs, small_elems, alg.positive, Val(IS_LQ), Tw)
    isempty(large_idxs) && return F1, F2
    cond_tol = real(T) === Float32 ? 1.0e-3 : 1.0e-7
    need_chol = alg.use_cholesky_qr2 && any(i -> let d = descs[i]; IS_LQ ? d.m <= d.n : d.m >= d.n; end, large_idxs)
    if !need_chol
        for i in large_idxs; c = sectors[i]; _fallback_orth_block!(block(F1, c), block(F2, c), block(t, c), alg, Val(IS_LQ)); end
        return F1, F2
    end
    max_k = maximum(i -> descs[i].minmn, large_idxs)
    G_buf, P1_buf, P2_buf = CUDA.CuVector{T}(undef, max_k * max_k), CUDA.CuVector{T}(undef, max_k * max_k), CUDA.CuVector{T}(undef, max_k * max_k)
    info_buf, h_info, d_diag, h_diag = CUDA.CuVector{Cint}(undef, 1), Vector{Cint}(undef, 1), CUDA.CuVector{T}(undef, max_k), Vector{T}(undef, max_k)
    try
        for i in large_idxs
            c = sectors[i]; k = descs[i].minmn; A_c, F1_c, F2_c = block(t, c), block(F1, c), block(F2, c)
            G_k, P1_k, P2_k = reshape(view(G_buf, 1:(k * k)), k, k), reshape(view(P1_buf, 1:(k * k)), k, k), reshape(view(P2_buf, 1:(k * k)), k, k)
            ok = _gpu_cholqr2_block!(F1_c, F2_c, A_c, G_k, P1_k, P2_k, info_buf, h_info, d_diag, h_diag, cond_tol, Val(IS_LQ))
            ok || _fallback_orth_block!(F1_c, F2_c, A_c, alg, Val(IS_LQ))
        end
    finally
        CUDA.unsafe_free!(d_diag); CUDA.unsafe_free!(info_buf); CUDA.unsafe_free!(P2_buf); CUDA.unsafe_free!(P1_buf); CUDA.unsafe_free!(G_buf)
    end
    return F1, F2
end

_MAK.qr_compact!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, out, alg::TieredGPUQR) where {T <: LinearAlgebra.BlasFloat, S, N₁, N₂} =
    _tiered_orth_impl!(t, out, alg, Val(false))
_MAK.lq_compact!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, out, alg::TieredGPUQR) where {T <: LinearAlgebra.BlasFloat, S, N₁, N₂} =
    _tiered_orth_impl!(t, out, alg, Val(true))
