# -----------------------------------------------------------------------------
# TieredGPUSVD: Rank-1 + Single-DMA CPU-Hybrid LAPACK + Batched Gram `eigh`
# -----------------------------------------------------------------------------

@inline function _svd_cond_guard(alg::TieredGPUSVD, ::Type{Tr})::Tr where {Tr <: AbstractFloat}
    alg.cond_guard !== nothing && return convert(Tr, alg.cond_guard)
    return Tr === Float32 ? convert(Tr, 1.0e-2) : convert(Tr, 1.0e-6)
end

# CUDA helper kernels (zero scalar indexing, zero per-column host loops;
# `_pack_gram_pad_kernel!` unified into `_gram_pad_kernel!` in `mpskit_gpu_kernels.jl`).

function _scale_mat_kernel!(A, s_inv, d1::Int32, d2::Int32, ::Val{ROWS}) where {ROWS}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > d1 * d2 && return nothing
    i = (idx - Int32(1)) % d1 + Int32(1)
    j = (idx - Int32(1)) ÷ d1 + Int32(1)
    @inbounds A[i, j] *= s_inv[ROWS ? i : j]
    return nothing
end

function _set_e1_kernel!(A, len::Int32)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > len && return nothing
    @inbounds A[idx] = idx == Int32(1) ? one(eltype(A)) : zero(eltype(A))
    return nothing
end

# Rank-1 analytic SVD on host and GPU (Tier 0)
function _cpu_rank1_svd!(U::AbstractMatrix{T}, S::AbstractVector{Tr}, Vh::AbstractMatrix{T}, A::AbstractMatrix{T}) where {T, Tr}
    m, n = size(A); s = Tr(norm(A))
    @inbounds S[1] = s
    if iszero(s)
        fill!(U, zero(T)); U[1, 1] = one(T); fill!(Vh, zero(T)); Vh[1, 1] = one(T)
    elseif n == 1
        @inbounds for i in 1:m; U[i, 1] = A[i, 1] / s; end; Vh[1, 1] = one(T)
    else
        U[1, 1] = one(T); @inbounds for j in 1:n; Vh[1, j] = A[1, j] / s; end
    end
    return nothing
end

function _gpu_rank1_fill!(U::StridedCuMatrix{T}, Vh::StridedCuMatrix{T}, A::StridedCuMatrix{T}, s::Real) where {T}
    m, n = size(A)
    if iszero(s)
        @cuda threads = min(m, 256) blocks = cld(m, 256) _set_e1_kernel!(U, Int32(m))
        @cuda threads = min(n, 256) blocks = cld(n, 256) _set_e1_kernel!(Vh, Int32(n))
    elseif n == 1
        U .= A ./ real(T)(s); fill!(Vh, one(T))
    else
        fill!(U, one(T)); Vh .= A ./ real(T)(s)
    end
    return nothing
end

# Exact CPU SVD of one block (gesdd! with gesvd! fallback, returning (U, S, Vh))
function _cpu_exact_svd_block(A::Matrix{Tw}) where {Tw}
    Trw = real(Tw); m, n = size(A); k = min(m, n)
    if k == 1
        U = Matrix{Tw}(undef, m, 1); S = Vector{Trw}(undef, 1); Vh = Matrix{Tw}(undef, 1, n)
        _cpu_rank1_svd!(U, S, Vh, A)
        return U, S, Vh
    end
    A_bak = copy(A)
    F = try
        LinearAlgebra.LAPACK.gesdd!('S', A)
    catch e
        e isa LinearAlgebra.LAPACKException || rethrow()
        LinearAlgebra.LAPACK.gesvd!('S', 'S', A_bak)
    end
    return F[1]::Matrix{Tw}, F[2]::Vector{Trw}, F[3]::Matrix{Tw}
end

@inline _normalize_keep_idx(::Colon, minmn::Int)::Vector{Int} = collect(1:minmn)
@inline _normalize_keep_idx(ind::AbstractVector{Bool}, ::Int)::Vector{Int} = findall(ind)
@inline _normalize_keep_idx(ind, ::Int)::Vector{Int} = collect(Int, ind)
@inline _is_prefix_range(keep::Vector{Int})::Bool = all(i -> @inbounds(keep[i] == i), eachindex(keep))

# Batched Hermitian eigendecomposition wrappers (no syevjInfo_t leak, no @allowscalar)
for (bname, fname, elty, relty) in (
    (:cusolverDnSsyevjBatched_bufferSize, :cusolverDnSsyevjBatched, :Float32, :Float32),
    (:cusolverDnDsyevjBatched_bufferSize, :cusolverDnDsyevjBatched, :Float64, :Float64),
    (:cusolverDnCheevjBatched_bufferSize, :cusolverDnCheevjBatched, :ComplexF32, :Float32),
    (:cusolverDnZheevjBatched_bufferSize, :cusolverDnZheevjBatched, :ComplexF64, :Float64),
)
    @eval function _syevj_batched!(A::CuArray{$elty, 3}, W::StridedCuMatrix{$relty}, info::StridedCuVector{Cint})
        n, nb, lda = size(A, 1), size(A, 3), size(A, 1)
        dh = cuSOLVER.dense_handle(); p_ref = Ref{cuSOLVER.syevjInfo_t}(C_NULL)
        cuSOLVER.cusolverDnCreateSyevjInfo(p_ref)
        try
            cuSOLVER.cusolverDnXsyevjSetSortEig(p_ref[], Cint(1))
            cuSOLVER.cusolverDnXsyevjSetTolerance(p_ref[], Float64(eps($relty)))
            cuSOLVER.cusolverDnXsyevjSetMaxSweeps(p_ref[], Cint(100))
            buf_sz = () -> (out = Ref{Cint}(0); cuSOLVER.$bname(dh, 'V', 'U', n, A, lda, W, out, p_ref[], nb); Int(out[]) * sizeof($elty))
            CUDA.with_workspace(dh.workspace_gpu, buf_sz) do buf
                cuSOLVER.$fname(dh, 'V', 'U', n, A, lda, W, buf, sizeof(buf) ÷ sizeof($elty), info, p_ref[], nb)
            end
        finally
            p_ref[] != C_NULL && cuSOLVER.cusolverDnDestroySyevjInfo(p_ref[])
        end
        return nothing
    end
end

function _pack_svd_block!(
    h_Uo::Vector{T}, h_S_out::Vector{Tr}, h_Vo::Vector{T},
    U_b::Matrix{Tw}, h_S::Vector{Trw}, Vh_b::Matrix{Tw},
    u_off::Int, s_dst::Int, s_src::Int, v_off::Int, m::Int, n::Int, keep::Vector{Int},
) where {T, Tr, Tw, Trw}
    kb = length(keep)
    @inbounds for jj in 1:kb
        j = keep[jj]; h_S_out[s_dst + jj] = convert(Tr, h_S[s_src + j]); bu = u_off + (jj - 1) * m
        @simd for r in 1:m; h_Uo[bu + r] = convert(T, U_b[r, j]); end
    end
    @inbounds for col in 1:n
        bv = v_off + (col - 1) * kb
        for rr in 1:kb; h_Vo[bv + rr] = convert(T, Vh_b[keep[rr], col]); end
    end
    return nothing
end

@inline function _svd_tier1_block(h_in::Vector{T}, d::_BlockDesc, ::Type{Tw}) where {T, Tw}
    A = Matrix{Tw}(undef, d.m, d.n); _copy_cast!(vec(A), 1, h_in, d.offset + 1, d.len)
    return _cpu_exact_svd_block(A)
end

# Tier 1: Single-DMA host-hybrid LAPACK SVD + exact host TensorKit truncation (optional f64 + MT)
function _svd_tier1_hybrid_work!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, sectors, descs::Vector{_BlockDesc},
    total_elems::Int, V_full, trunc_strat, ::Type{Tw}) where {T, S, N₁, N₂, Tw}
    Tr, Trw, nb = real(T), real(Tw), length(descs)
    s_struct = TensorKit.diagonalblockstructure(V_full ← V_full)
    h_U_list, h_Sb_list, h_Vh_list = Vector{Matrix{Tw}}(undef, nb), Vector{Vector{Trw}}(undef, nb), Vector{Matrix{Tw}}(undef, nb)
    h_S = Vector{Trw}(undef, TensorKit.reduceddim(V_full))
    lock(_HOST_LOCK)
    did_h2d = false
    sc_ref = nothing
    try
        sc = _get_host_scratch_locked(T); sc_ref = sc
        h_in = _ensure_pinned!(sc, :in_buf, total_elems).data
        copyto!(h_in, 1, t.data, 1, total_elems)
        _run_sectors!(descs, total_elems) do i
            U, Sb, Vh = _svd_tier1_block(h_in, @inbounds(descs[i]), Tw)
            @inbounds (h_U_list[i] = U; h_Sb_list[i] = Sb; h_Vh_list[i] = Vh)
        end
        for i in 1:nb; @inbounds copyto!(h_S, first(s_struct[sectors[i]]), h_Sb_list[i], 1, descs[i].minmn); end
        S_sv = TensorKit.SectorVector{Trw, TensorKit.sectortype(V_full), Vector{Trw}}(h_S, s_struct)
        inds = _MAK.findtruncated_svd(S_sv, trunc_strat)
        V_trunc = TensorKit.Factorizations.truncate_space(V_full, inds)
        out_U, out_S, out_Vh = similar(t, codomain(t) ← V_trunc), TensorKit.similar_diagonal(t, Tr, V_trunc), similar(t, V_trunc ← domain(t))
        nu, ns, nv = length(out_U.data), length(out_S.data), length(out_Vh.data)
        h_Uo = _ensure_pinned!(sc, :out1_buf, nu).data
        h_Vo = _ensure_pinned!(sc, :out2_buf, nv).data
        h_S_out = Vector{Tr}(undef, ns)
        bs_u, bs_s, bs_v = TensorKit.blockstructure(space(out_U)), TensorKit.diagonalblockstructure(space(out_S)), TensorKit.blockstructure(space(out_Vh))
        for i in 1:nb
            c = sectors[i]; d = descs[i]; keep = _normalize_keep_idx(inds[c], d.minmn); isempty(keep) && continue
            _pack_svd_block!(h_Uo, h_S_out, h_Vo, h_U_list[i], h_S, h_Vh_list[i],
                first(bs_u[c][2]) - 1, first(bs_s[c]) - 1, first(s_struct[c]) - 1, first(bs_v[c][2]) - 1, d.m, d.n, keep)
        end
        ϵ = convert(Tr, _MAK.truncation_error!(S_sv, inds))
        if nu > 0 || nv > 0
            did_h2d = true; nu > 0 && copyto!(out_U.data, 1, h_Uo, 1, nu); nv > 0 && copyto!(out_Vh.data, 1, h_Vo, 1, nv)
        end
        ns > 0 && copyto!(out_S.data, 1, h_S_out, 1, ns)
        return out_U, out_S, out_Vh, ϵ
    finally
        try
            did_h2d && CUDA.synchronize(CUDA.stream())
            sc_ref !== nothing && _trim_host_scratch_idle_locked!(sc_ref)
        finally
            unlock(_HOST_LOCK)
        end
    end
end

function _svd_tier1_hybrid!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, sectors, descs::Vector{_BlockDesc},
    total_elems::Int, V_full, trunc_strat, promote_f64::Bool = true) where {T, S, N₁, N₂}
    if promote_f64 && real(T) === Float32
        return _svd_tier1_hybrid_work!(t, sectors, descs, total_elems, V_full, trunc_strat, _promote_f64_type(T))
    end
    return _svd_tier1_hybrid_work!(t, sectors, descs, total_elems, V_full, trunc_strat, T)
end

function _cpu_exact_svd_block_f64(A_c::StridedCuMatrix{T}) where {T}
    Tr = real(T)
    h_A = Matrix{T}(A_c)
    if Tr === Float32
        U64, S64, Vh64 = _cpu_exact_svd_block(Matrix{_promote_f64_type(T)}(h_A))
        return (:cpu, Matrix{T}(U64), Vector{Tr}(S64), Matrix{T}(Vh64))
    end
    U, S, Vh = _cpu_exact_svd_block(h_A)
    return (:cpu, U, S, Vh)
end

function _exact_fallback_block!(
        A_c::StridedCuMatrix{T}, d::_BlockDesc, cpu_thresh::Int, promote_f64::Bool = true,
        sc::Union{Nothing, _SvdF64Scratch} = nothing, strict_exact::Bool = false,
    ) where {T}
    Tr = real(T)
    if d.len <= cpu_thresh
        promote_f64 && return _cpu_exact_svd_block_f64(A_c)
        U, S, Vh = _cpu_exact_svd_block(Matrix{T}(A_c))
        return (:cpu, U, S, Vh)
    elseif promote_f64
        if strict_exact
            # `cusolverDnXgesvdp` (polar SVD) can leave spurious ~1e-10 singular values on
            # rank-deficient matrices, corrupting tight `trunctol`/`truncerror` cutoffs near
            # `sqrt(eps)`. Use QR-based `cusolverDnXgesvd` directly for exact tail cutoffs.
            U_d = CuMatrix{T}(undef, d.m, d.minmn)
            Vh_d = CuMatrix{T}(undef, d.minmn, d.n)
            own_sc = sc === nothing
            sc_use = own_sc ? _checkout_svd_f64_scratch(_memory_type(A_c)) : sc
            ok = false
            try
                S_h = _svd_gesvd_f64!(A_c, U_d, Vh_d, sc_use)
                ok = true
                return (:gpu, U_d, S_h, Vh_d)
            catch e
                (e isa cuSOLVER.CUSOLVERError || e isa LinearAlgebra.LAPACKException) || rethrow()
                @warn "Tier-3 strict cusolverDnXgesvd failed; computing block on CPU in Float64 LAPACK" size = (d.m, d.n) dtype = T error = sprint(showerror, e) maxlog = 8
                return _cpu_exact_svd_block_f64(A_c)
            finally
                own_sc && _checkin_svd_f64_scratch!(sc_use)
                if !ok
                    _safe_unsafe_free!(Vh_d); _safe_unsafe_free!(U_d)
                end
            end
        end
        try
            U_d, S_h, Vh_d = _svd_gesvdp_f64!(A_c, sc)
            return (:gpu, U_d, S_h, Vh_d)
        catch e
            (e isa cuSOLVER.CUSOLVERError || e isa LinearAlgebra.LAPACKException) || rethrow()
            @warn "Tier-3 GPU SVD failed after fallbacks; computing block on CPU in Float64 LAPACK" size = (d.m, d.n) dtype = T error = sprint(showerror, e) maxlog = 8
            return _cpu_exact_svd_block_f64(A_c)
        end
    else
        U = nothing; S = nothing; Vh = nothing; A_tmp = nothing; ok = false
        try
            U = CuMatrix{T}(undef, d.m, d.minmn)
            S = CUDA.CuVector{Tr}(undef, d.minmn)
            Vh = CuMatrix{T}(undef, d.minmn, d.n)
            A_tmp = copy(A_c)
            _MAK.svd_compact!(A_tmp, (U, Diagonal(S), Vh), _MAK.Jacobi())
            S_h = Vector{Tr}(S)
            ok = true
            return (:gpu, U, S_h, Vh)
        finally
            A_tmp !== nothing && _safe_unsafe_free!(A_tmp)
            S !== nothing && _safe_unsafe_free!(S)
            if !ok
                Vh !== nothing && _safe_unsafe_free!(Vh)
                U !== nothing && _safe_unsafe_free!(U)
            end
        end
    end
end

function _store_gram_eigs!(h_S::Vector{Tr}, info_ok::BitVector, eig_meta::Vector{Any}, s_struct, sectors, descs, idxs, G_arr, h_W, h_info, d_pad::Int) where {Tr}
    for (bi, i) in enumerate(idxs)
        d = descs[i]; rs = s_struct[sectors[i]]
        info_ok[i] = (h_info[bi] == 0)
        @inbounds for j in 1:d.minmn
            λ = h_W[d_pad - j + 1, bi]
            isfinite(λ) || (info_ok[i] = false; λ = zero(Tr))
            h_S[first(rs) + j - 1] = sqrt(max(λ, zero(Tr)))
        end
        eig_meta[i] = (G_arr, Int32(bi), Int32(d_pad), d.m <= d.n)
    end
    return nothing
end

function _recover_gram_block!(U_out::StridedCuMatrix{T}, Vh_out::StridedCuMatrix{T}, A_c::StridedCuMatrix{T},
    eig_arr::CuArray{T, 3}, bidx::Int32, d_pad::Int32, keep::Vector{Int}, s_kept::Vector{Tr}, left_side::Bool) where {T, Tr}
    k = length(keep); m, n = size(A_c)
    s_inv_d = CUDA.CuVector{Tr}(Tr[iszero(s) ? zero(Tr) : inv(s) for s in s_kept])
    contig = _is_prefix_range(keep)
    cols_d = nothing
    try
        cols_d = contig ? s_inv_d : CUDA.CuVector{Int32}(Int32[d_pad - j + 1 for j in keep])
        if left_side
            @cuda threads = 256 blocks = cld(m * k, 256) _gather_vec_kernel!(U_out, eig_arr, cols_d, Int32(m), Int32(k), d_pad, bidx, Val(false), Val(contig))
            mul!(Vh_out, U_out', A_c)
            @cuda threads = 256 blocks = cld(k * n, 256) _scale_mat_kernel!(Vh_out, s_inv_d, Int32(k), Int32(n), Val(true))
        else
            @cuda threads = 256 blocks = cld(k * n, 256) _gather_vec_kernel!(Vh_out, eig_arr, cols_d, Int32(k), Int32(n), d_pad, bidx, Val(true), Val(contig))
            mul!(U_out, A_c, Vh_out')
            @cuda threads = 256 blocks = cld(m * k, 256) _scale_mat_kernel!(U_out, s_inv_d, Int32(m), Int32(k), Val(false))
        end
    finally
        (contig || cols_d === nothing) || _safe_unsafe_free!(cols_d)
        _safe_unsafe_free!(s_inv_d)
    end
    return nothing
end

function _run_tier2_gram!(t::TensorMap{T}, tier2::Vector{Int}, sectors, descs, s_struct, h_S, info_ok, eig_meta, tmp_allocs) where {T}
    Tr = real(T); G_list = Dict{Int, CuMatrix{T}}()
    try
        for i in tier2
            d = descs[i]
            A_c = TensorKit._blockview(t, sectors[i])
            try
                G = CuMatrix{T}(undef, d.minmn, d.minmn)
                G_list[i] = G
                d.m <= d.n ? mul!(G, A_c, A_c') : mul!(G, A_c', A_c)
            finally
                TensorKit._blockview_releasable(t) && TensorKit._release_blockview!(A_c)
            end
        end
        small_le32 = [i for i in tier2 if descs[i].minmn <= 32]
        large_gt32 = [i for i in tier2 if descs[i].minmn > 32]
        use_small = length(small_le32) >= 2
        if !use_small && length(small_le32) == 1
            append!(large_gt32, small_le32)
        end
        by_dim = Dict{Int, Vector{Int}}()
        for i in large_gt32; push!(get!(by_dim, descs[i].minmn, Int[]), i); end
        d_pad_s = use_small ? maximum(i -> descs[i].minmn, small_le32) : 0
        nb_s = use_small ? length(small_le32) : 0
        tot_w = d_pad_s * nb_s
        tot_info = nb_s
        for (dim_d, idxs) in by_dim
            nb_g = length(idxs)
            tot_w += dim_d * nb_g
            tot_info += nb_g
        end
        tot_w == 0 && return nothing
        W_all = CUDA.CuVector{Tr}(undef, tot_w)
        info_all = nothing
        try
            info_all = CUDA.CuVector{Cint}(undef, tot_info)
            meta = Tuple{Vector{Int}, Int, Any, Int, Int}[]
            w_off = 0; i_off = 0
            if use_small
                G_pad = CuArray{T, 3}(undef, d_pad_s, d_pad_s, nb_s); push!(tmp_allocs, G_pad)
                for (bi, i) in enumerate(small_le32)
                    G = pop!(G_list, i)
                    try
                        @cuda threads = 256 blocks = 1 _gram_pad_kernel!(G_pad, G, Int32(descs[i].minmn), Int32(d_pad_s), Int32(bi), Val(true))
                    finally
                        _safe_unsafe_free!(G)
                    end
                end
                W_pad = reshape(view(W_all, 1:d_pad_s * nb_s), d_pad_s, nb_s)
                info_d = view(info_all, 1:nb_s)
                _syevj_batched!(G_pad, W_pad, info_d)
                push!(meta, (small_le32, d_pad_s, G_pad, 0, 0))
                w_off = d_pad_s * nb_s; i_off = nb_s
            end
            for (dim_d, idxs) in by_dim
                nb_g = length(idxs)
                W_b = reshape(view(W_all, w_off + 1:w_off + dim_d * nb_g), dim_d, nb_g)
                info_d = view(info_all, i_off + 1:i_off + nb_g)
                if nb_g == 1
                    G = pop!(G_list, idxs[1]); push!(tmp_allocs, G)
                    G_arr = reshape(G, dim_d, dim_d, 1)
                    _xsyevd_single!(G, view(W_b, :, 1), info_d)
                else
                    G_arr = CuArray{T, 3}(undef, dim_d, dim_d, nb_g); push!(tmp_allocs, G_arr)
                    for (bi, i) in enumerate(idxs)
                        G = pop!(G_list, i)
                        try
                            copyto!(view(G_arr, :, :, bi), G)
                        finally
                            _safe_unsafe_free!(G)
                        end
                    end
                    _xsyev_batched!(G_arr, W_b, info_d)
                end
                push!(meta, (idxs, dim_d, G_arr, w_off, i_off))
                w_off += dim_d * nb_g; i_off += nb_g
            end
            h_W_all = Vector{Tr}(W_all)
            h_info_all = Vector{Cint}(info_all)
            for (idxs, d_pad, G_arr, wo, io) in meta
                nb_g = length(idxs)
                h_W = reshape(view(h_W_all, wo + 1:wo + d_pad * nb_g), d_pad, nb_g)
                h_info = view(h_info_all, io + 1:io + nb_g)
                _store_gram_eigs!(h_S, info_ok, eig_meta, s_struct, sectors, descs, idxs, G_arr, h_W, h_info, d_pad)
            end
        finally
            info_all !== nothing && _safe_unsafe_free!(info_all)
            _safe_unsafe_free!(W_all)
        end
    finally
        for G in values(G_list); _safe_unsafe_free!(G); end
    end
    return nothing
end

function _MAK.svd_trunc!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, out, alg::_MAK.TruncatedAlgorithm{TieredGPUSVD}) where {T <: LinearAlgebra.BlasFloat, S, N₁, N₂}
    Tr = real(T); salg = alg.alg; trunc_strat = alg.trunc
    V_full = infimum(fuse(codomain(t)), fuse(domain(t)))
    sectors, descs, total_elems = _collect_block_descs(space(t))
    isempty(descs) && return similar(t, codomain(t) ← V_full), TensorKit.similar_diagonal(t, Tr, V_full), similar(t, V_full ← domain(t)), zero(Tr)
    if total_elems <= salg.cpu_total_max && all(d -> d.minmn == 1 || d.len <= salg.cpu_max_elems, descs)
        return _svd_tier1_hybrid!(t, sectors, descs, total_elems, V_full, trunc_strat, salg.promote_f64 && salg.tier1_promote_f64)
    end
    tier0 = Int[d.idx for d in descs if d.minmn == 1]
    tier2 = Int[d.idx for d in descs if 1 < d.minmn <= salg.gram_max_dim]
    tier3 = Int[d.idx for d in descs if d.minmn > salg.gram_max_dim]
    nb = length(descs)
    min_atol, min_rtol = MPSKit._trunc_min_atol_rtol(trunc_strat)
    cond_tol = Float64(_svd_cond_guard(salg, Tr))
    max_tier2_dim = isempty(tier2) ? 0 : maximum(i -> descs[i].minmn, tier2)
    dev_id = _gemm_device_id(t.data)
    prefer_f32_gram = !isempty(tier2) && _gpu_prefer_f32_first_svd(salg, Tr, nb, max_tier2_dim, dev_id)
    use_f64_gram = salg.promote_f64 && Tr === Float32 && !prefer_f32_gram
    # When a relative cutoff lies inside the Gram noise floor (`cond_tol` or `sqrt(max(m,n)*eps)`),
    # skip Tier-2 Gram upfront instead of paying for a doomed `eigh` (or silently dropping a
    # negatively perturbed tail mode when `s_min_kept` stays above `gram_floor`).
    if isfinite(min_rtol) && !isempty(tier2)
        if prefer_f32_gram
            max_tier2_max_dim = maximum(i -> max(descs[i].m, descs[i].n), tier2)
            f32_floor = max(cond_tol, sqrt(Float64(max_tier2_max_dim) * Float64(eps(Float32))))
            if min_rtol <= f32_floor
                prefer_f32_gram = false
                use_f64_gram = true
            end
        end
        keep_tier2 = Int[]
        for i in tier2
            d = descs[i]
            eff_floor = use_f64_gram ?
                max(MPSKit.Defaults.exact_svd_tol_f64, sqrt(Float64(max(d.m, d.n)) * eps(Float64))) :
                max(cond_tol, sqrt(Float64(max(d.m, d.n)) * Float64(eps(Tr))))
            if min_rtol <= eff_floor
                push!(tier3, i)
            else
                push!(keep_tier2, i)
            end
        end
        tier2 = keep_tier2
    end
    strict_exact_thr = Tr === Float64 ? MPSKit.Defaults.exact_svd_tol_f64 : MPSKit.Defaults.exact_svd_tol_f32
    strict_exact = isfinite(min_rtol) && min_rtol <= strict_exact_thr
    if isempty(tier0) && isempty(tier2) && !salg.promote_f64
        qalg = _MAK.TruncatedAlgorithm(_MAK.Jacobi(), trunc_strat)
        return out === nothing ? _MAK.svd_trunc!(t, qalg) : _MAK.svd_trunc!(t, out, qalg)
    end
    s_struct = TensorKit.diagonalblockstructure(V_full ← V_full)
    h_S = zeros(Tr, TensorKit.reduceddim(V_full))
    eig_meta = fill!(Vector{Any}(undef, nb), nothing)
    exact_res = fill!(Vector{Any}(undef, nb), nothing)
    info_ok = trues(nb); tmp_allocs = Any[]
    f64_sc = (use_f64_gram && !isempty(tier2)) || (salg.promote_f64 && !isempty(tier3)) ?
        _checkout_svd_f64_scratch(_memory_type(t.data)) : nothing
    try
        for i in tier0
            A_c = TensorKit._blockview(t, sectors[i])
            try
                h_S[first(s_struct[sectors[i]])] = Tr(norm(A_c))
            finally
                TensorKit._blockview_releasable(t) && TensorKit._release_blockview!(A_c)
            end
        end
        if !isempty(tier2)
            use_f64_gram ? _run_tier2_gram_f64!(t, tier2, sectors, descs, s_struct, h_S, info_ok, eig_meta, tmp_allocs, f64_sc) :
                _run_tier2_gram!(t, tier2, sectors, descs, s_struct, h_S, info_ok, eig_meta, tmp_allocs)
        end
        cpu_fb_thresh = max(salg.cpu_max_elems, 16384)
        for i in tier3
            A_c = TensorKit._blockview(t, sectors[i])
            res = try
                _exact_fallback_block!(A_c, descs[i], cpu_fb_thresh, salg.promote_f64, f64_sc, strict_exact)
            finally
                TensorKit._blockview_releasable(t) && TensorKit._release_blockview!(A_c)
            end
            exact_res[i] = res; copyto!(h_S, first(s_struct[sectors[i]]), res[3], 1, descs[i].minmn)
        end
        S_sv = TensorKit.SectorVector{Tr, TensorKit.sectortype(V_full), Vector{Tr}}(h_S, s_struct)
        inds = _MAK.findtruncated_svd(S_sv, trunc_strat)
        has_trunc = !(trunc_strat isa _MAK.NoTruncation)
        escalated_f64_gram = false
        while true
            any_fb = false
            escalate_f64_gram = Int[]
            for i in tier2
                exact_res[i] !== nothing && continue
                d = descs[i]; c = sectors[i]; rs = s_struct[c]; smax = h_S[first(rs)]
                is_f64_gram = eig_meta[i] !== nothing && eig_meta[i][1] === :f64
                keep = _normalize_keep_idx(inds[c], d.minmn)
                smin = isempty(keep) ? one(Tr) : minimum(j -> h_S[first(rs) + j - 1], keep)
                gram_floor = is_f64_gram ? sqrt(Float64(max(d.m, d.n)) * eps(Float64)) :
                    max(cond_tol, sqrt(Float64(max(d.m, d.n)) * Float64(eps(Tr))))
                atol_rel = (isfinite(min_atol) && smax > zero(Tr)) ? (min_atol / Float64(smax)) : Inf
                eff_rel_tol = min(min_rtol, atol_rel)
                block_strict = strict_exact || eff_rel_tol <= strict_exact_thr
                cond_bad = !is_f64_gram && !isempty(keep) &&
                    (!(smax > zero(Tr)) || !(smin > zero(Tr)) || Float64(smin) / Float64(smax) < gram_floor)
                # Guard discarded tail/cutoff against the Gram noise floor so neither `trunctol`
                # rank cutoff (e.g. a single mode below `sqrt(eps)` perturbed negative and clamped
                # to 0) nor `truncation_error!` is corrupted by squared `κ(A)`. Only active under
                # `prefer_f32_gram` or when the effective relative tolerance lies below `gram_floor`
                # (leaves `truncrank`/`notrunc` and loose `trunctol` untouched).
                if !cond_bad && !is_f64_gram && has_trunc && length(keep) < d.minmn &&
                        (prefer_f32_gram || eff_rel_tol <= gram_floor)
                    tail_idx = isempty(keep) ? 1 : (maximum(keep) + 1)
                    if tail_idx <= d.minmn
                        s_next = h_S[first(rs) + tail_idx - 1]
                        if !(smax > zero(Tr)) || Float64(s_next) / Float64(smax) < 2.0 * gram_floor
                            cond_bad = true
                        end
                    end
                end
                if prefer_f32_gram && !is_f64_gram && (!info_ok[i] || cond_bad)
                    push!(escalate_f64_gram, i)
                elseif !info_ok[i] || cond_bad
                    f64_sc === nothing && salg.promote_f64 && (f64_sc = _checkout_svd_f64_scratch(_memory_type(t.data)))
                    A_c = TensorKit._blockview(t, c)
                    res = try
                        _exact_fallback_block!(A_c, d, cpu_fb_thresh, salg.promote_f64, f64_sc, block_strict)
                    finally
                        TensorKit._blockview_releasable(t) && TensorKit._release_blockview!(A_c)
                    end
                    exact_res[i] = res; copyto!(h_S, first(rs), res[3], 1, d.minmn); any_fb = true
                end
            end
            if !isempty(escalate_f64_gram)
                if escalated_f64_gram
                    # `_run_tier2_gram_f64!` reuses `f64_sc.persist_alloc`; fall back to exact SVD
                    # if a second escalation pass occurs so previously escalated F64 buffers stay valid.
                    f64_sc === nothing && (f64_sc = _checkout_svd_f64_scratch(_memory_type(t.data)))
                    for i in escalate_f64_gram
                        d = descs[i]; c = sectors[i]; rs = s_struct[c]; smax = h_S[first(rs)]
                        atol_rel = (isfinite(min_atol) && smax > zero(Tr)) ? (min_atol / Float64(smax)) : Inf
                        eff_rel_tol = min(min_rtol, atol_rel)
                        block_strict = strict_exact || eff_rel_tol <= strict_exact_thr
                        A_c = TensorKit._blockview(t, c)
                        res = try
                            _exact_fallback_block!(A_c, d, cpu_fb_thresh, salg.promote_f64, f64_sc, block_strict)
                        finally
                            TensorKit._blockview_releasable(t) && TensorKit._release_blockview!(A_c)
                        end
                        exact_res[i] = res; copyto!(h_S, first(rs), res[3], 1, d.minmn)
                    end
                else
                    f64_sc === nothing && (f64_sc = _checkout_svd_f64_scratch(_memory_type(t.data)))
                    _run_tier2_gram_f64!(t, escalate_f64_gram, sectors, descs, s_struct, h_S, info_ok, eig_meta, tmp_allocs, f64_sc)
                    escalated_f64_gram = true
                end
                any_fb = true
            end
            any_fb || break
            S_sv = TensorKit.SectorVector{Tr, TensorKit.sectortype(V_full), Vector{Tr}}(h_S, s_struct)
            inds = _MAK.findtruncated_svd(S_sv, trunc_strat)
        end
        V_trunc = TensorKit.Factorizations.truncate_space(V_full, inds)
        out_U = similar(t, codomain(t) ← V_trunc); out_S = TensorKit.similar_diagonal(t, Tr, V_trunc); out_Vh = similar(t, V_trunc ← domain(t))
        bs_s = TensorKit.diagonalblockstructure(space(out_S)); h_S_out = Vector{Tr}(undef, length(out_S.data))
        for (c, d) in zip(sectors, descs)
            keep = _normalize_keep_idx(inds[c], d.minmn); isempty(keep) && continue
            rs_src = s_struct[c]; s_kept = Tr[h_S[first(rs_src) + j - 1] for j in keep]
            copyto!(h_S_out, first(bs_s[c]), s_kept, 1, length(keep))
            TensorKit._with_blockviews(c, (), out_U, out_Vh, t) do _, (U_c, Vh_c, A_c)
                if exact_res[d.idx] !== nothing
                    kind, Ue, _, Vhe = exact_res[d.idx]
                    if kind === :gpu && _is_prefix_range(keep)
                        kb = length(keep); copyto!(U_c, view(Ue, :, 1:kb)); copyto!(Vh_c, view(Vhe, 1:kb, :))
                    elseif kind === :gpu
                        Uk = Ue[:, keep]
                        try; copyto!(U_c, Uk); finally; _safe_unsafe_free!(Uk); end
                        Vk = Vhe[keep, :]
                        try; copyto!(Vh_c, Vk); finally; _safe_unsafe_free!(Vk); end
                    else
                        copyto!(U_c, Ue[:, keep]); copyto!(Vh_c, Vhe[keep, :])
                    end
                elseif d.minmn == 1
                    _gpu_rank1_fill!(U_c, Vh_c, A_c, s_kept[1])
                elseif eig_meta[d.idx][1] === :f64
                    _, eig_arr, bi, d_pad, left_side, A64_c, s64_b = eig_meta[d.idx]
                    _recover_gram_block_f64!(U_c, Vh_c, A64_c, eig_arr, bi, d_pad, keep, s64_b, left_side, f64_sc)
                else
                    eig_arr, bi, d_pad, left_side = eig_meta[d.idx]
                    _recover_gram_block!(U_c, Vh_c, A_c, eig_arr, bi, d_pad, keep, s_kept, left_side)
                end
            end
        end
        isempty(h_S_out) || copyto!(out_S.data, 1, h_S_out, 1, length(h_S_out))
        return out_U, out_S, out_Vh, _MAK.truncation_error!(S_sv, inds)
    finally
        for res in exact_res
            res !== nothing && res[1] === :gpu && (_safe_unsafe_free!(res[2]); _safe_unsafe_free!(res[4]))
        end
        for buf in tmp_allocs; _safe_unsafe_free!(buf); end
        f64_sc !== nothing && _checkin_svd_f64_scratch!(f64_sc)
    end
end
