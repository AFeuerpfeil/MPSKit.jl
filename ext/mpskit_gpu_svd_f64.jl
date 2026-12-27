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

const _SVD_F64_POOL_MAX_PER_KEY = 2
const _SVD_F64_POOL_MAX_TOTAL = 8
const _SVD_F64_LOCK = ReentrantLock()
const _SVD_F64_POOL = Dict{Tuple{UInt, UInt64, DataType}, Vector{Any}}()

const _SVD_F64_PACK_IDLE_CAP_BYTES = 8 * 1024 * 1024
const _SVD_F64_PACK_SHRINK_MIN_BYTES = 1 * 1024 * 1024
const _SVD_F64_PACK_SHRINK_RATIO = 4
const _SVD_F64_PACK_SHRINK_STREAK = 4
const _SVD_F64_HOST_VEC_IDLE_CAP_BYTES = 1 * 1024 * 1024

mutable struct _SvdF64Scratch{M}
    const ctx::CUDA.CuContext
    const ctx_id::UInt
    const stream_id::UInt64
    const persist_alloc::TensorOperations.BufferAllocator{CuVector{UInt8, M}}
    const temp_alloc::TensorOperations.BufferAllocator{CuVector{UInt8, M}}
    const empty_i32::CuVector{Int32, M}
    h_pack::Union{Nothing, _PinnedHostBuf{UInt8}}
    h_qr_info::_PinnedHostBuf{Cint}
    h_sinv::Vector{Float64}
    h_cols::Vector{Int32}
    h_invp::Vector{Int32}
    h_pack_over::Int
    h_pack_recent_max::Int
end

@inline _aligned_svd_bytes(nbytes::Int)::Int = (nbytes + 255) & ~255

@inline function _ensure_svd_alloc_bytes!(alloc::TensorOperations.BufferAllocator, needed::Int)
    empty!(alloc)
    if needed > length(alloc.buffer)
        resize!(alloc, needed)
    end
    return alloc
end

function _ensure_svd_f64_pack!(sc::_SvdF64Scratch, nbytes::Int)::_PinnedHostBuf{UInt8}
    need = max(nbytes, 1)
    buf = sc.h_pack
    if buf !== nothing && !buf.freed && length(buf.data) >= need
        cap = length(buf.data)
        if !_is_gemm_capturing() && cap > _SVD_F64_PACK_SHRINK_MIN_BYTES && cap > _SVD_F64_PACK_SHRINK_RATIO * need
            sc.h_pack_over += 1
            sc.h_pack_recent_max = max(sc.h_pack_recent_max, need)
            if sc.h_pack_over >= _SVD_F64_PACK_SHRINK_STREAK && _sync_context!(sc.ctx)
                target = max(sc.h_pack_recent_max, need)
                sc.h_pack = nothing
                sc.h_pack_over = 0
                sc.h_pack_recent_max = 0
                _free_pinned_buf!(buf)
                nb = _alloc_pinned_buf(UInt8, target)
                sc.h_pack = nb
                return nb
            end
            return buf
        end
        sc.h_pack_over = 0
        sc.h_pack_recent_max = 0
        return buf
    end
    sc.h_pack_over = 0
    sc.h_pack_recent_max = 0
    if buf !== nothing
        sc.h_pack = nothing
        if !_is_gemm_capturing() && _sync_context!(sc.ctx)
            _free_pinned_buf!(buf)
        end
    end
    nb = _alloc_pinned_buf(UInt8, need)
    sc.h_pack = nb
    return nb
end

function _trim_svd_f64_host_idle!(sc::_SvdF64Scratch)::Nothing
    buf = sc.h_pack
    if buf !== nothing && !buf.freed && length(buf.data) > _SVD_F64_PACK_IDLE_CAP_BYTES
        if _sync_context!(sc.ctx)
            sc.h_pack = nothing
            sc.h_pack_over = 0
            sc.h_pack_recent_max = 0
            _free_pinned_buf!(buf)
        end
    end
    if length(sc.h_sinv) * sizeof(Float64) > _SVD_F64_HOST_VEC_IDLE_CAP_BYTES
        sc.h_sinv = Float64[]
    end
    if length(sc.h_cols) * sizeof(Int32) > _SVD_F64_HOST_VEC_IDLE_CAP_BYTES
        sc.h_cols = Int32[]
    end
    if length(sc.h_invp) * sizeof(Int32) > _SVD_F64_HOST_VEC_IDLE_CAP_BYTES
        sc.h_invp = Int32[]
    end
    return nothing
end

function _free_svd_f64_scratch!(sc::_SvdF64Scratch; sync::Bool = false)::Nothing
    if sync
        _sync_context!(sc.ctx) || return nothing
    end
    if sc.h_pack !== nothing
        _free_pinned_buf!(sc.h_pack)
        sc.h_pack = nothing
    end
    _free_pinned_buf!(sc.h_qr_info)
    if _cuda_ctx_isvalid(sc.ctx)
        _with_valid_ctx(sc.ctx) do
            empty!(sc.persist_alloc)
            !isempty(sc.persist_alloc.buffer) && _safe_unsafe_free!(sc.persist_alloc.buffer)
            empty!(sc.temp_alloc)
            !isempty(sc.temp_alloc.buffer) && _safe_unsafe_free!(sc.temp_alloc.buffer)
            _safe_unsafe_free!(sc.empty_i32)
        end
    end
    return nothing
end

function _checkout_svd_f64_scratch(::Type{M})::_SvdF64Scratch{M} where {M}
    ctx = _cuda_ctx()
    ctx_id = _gemm_ctx_id(ctx)
    stream_id = _gemm_stream_id()
    key = (ctx_id, stream_id, M)
    sc = @lock _SVD_F64_LOCK begin
        stack = get(_SVD_F64_POOL, key, nothing)
        picked = nothing
        if !isnothing(stack)
            while !isempty(stack)
                cand = pop!(stack)::_SvdF64Scratch{M}
                if _cuda_ctx_isvalid(cand.ctx)
                    picked = cand
                    break
                end
            end
            isempty(stack) && delete!(_SVD_F64_POOL, key)
        end
        picked
    end
    if sc !== nothing
        sc.h_qr_info.freed && (sc.h_qr_info = _alloc_pinned_buf(Cint, 1))
        if sc.h_pack !== nothing && sc.h_pack.freed
            sc.h_pack = nothing
        end
        return sc
    end
    return _SvdF64Scratch{M}(
        ctx, ctx_id, stream_id,
        TensorOperations.CUDABufferAllocator(; memory = M),
        TensorOperations.CUDABufferAllocator(; memory = M),
        CUDA.CuVector{Int32, M}(undef, 0),
        nothing,
        _alloc_pinned_buf(Cint, 1),
        Float64[],
        Int32[],
        Int32[],
        0,
        0,
    )
end

function _checkin_svd_f64_scratch!(sc::_SvdF64Scratch{M})::Nothing where {M}
    empty!(sc.persist_alloc)
    empty!(sc.temp_alloc)
    capturing = _is_gemm_capturing()
    if !_cuda_ctx_isvalid(sc.ctx) || _cuda_ctx_id() != sc.ctx_id || _gemm_stream_id() != sc.stream_id
        capturing && return nothing
        _free_svd_f64_scratch!(sc; sync = !capturing)
        return nothing
    end
    capturing || _trim_svd_f64_host_idle!(sc)
    key = (sc.ctx_id, sc.stream_id, M)
    evicted = Any[]
    stored = @lock _SVD_F64_LOCK begin
        stack = get(_SVD_F64_POOL, key, nothing)
        if !isnothing(stack) && length(stack) >= _SVD_F64_POOL_MAX_PER_KEY
            false
        else
            total = sum(length, values(_SVD_F64_POOL); init = 0)
            if !capturing
                while total >= _SVD_F64_POOL_MAX_TOTAL
                    victim_key = nothing
                    for (k, st) in _SVD_F64_POOL
                        isempty(st) && continue
                        if k != key
                            victim_key = k
                            break
                        elseif isnothing(victim_key)
                            victim_key = k
                        end
                    end
                    isnothing(victim_key) && break
                    vst = _SVD_F64_POOL[victim_key]
                    push!(evicted, popfirst!(vst))
                    isempty(vst) && delete!(_SVD_F64_POOL, victim_key)
                    total -= 1
                end
            end
            dst = get!(_SVD_F64_POOL, key) do
                Any[]
            end
            if length(dst) < _SVD_F64_POOL_MAX_PER_KEY && (capturing || total < _SVD_F64_POOL_MAX_TOTAL)
                push!(dst, sc)
                true
            else
                false
            end
        end
    end
    if !capturing
        for ev in evicted
            _free_svd_f64_scratch!(ev::_SvdF64Scratch; sync = !capturing)
        end
        stored || _free_svd_f64_scratch!(sc; sync = !capturing)
    end
    return nothing
end

function _reclaim_svd_f64_scratch!()::Nothing
    CUDA.functional() && _is_gemm_capturing() && return nothing
    entries = @lock _SVD_F64_LOCK begin
        out = Tuple{Tuple{UInt, UInt64, DataType}, Any}[]
        for (k, stack) in _SVD_F64_POOL
            for sc in stack
                push!(out, (k, sc))
            end
        end
        empty!(_SVD_F64_POOL)
        out
    end
    isempty(entries) && return nothing
    ctxs = CUDA.CuContext[]
    for (_, sc) in entries
        ctx = (sc::_SvdF64Scratch).ctx
        CUDA.CUDACore.isvalid(ctx) && !any(c -> c == ctx, ctxs) && push!(ctxs, ctx)
    end
    synced = CUDA.CuContext[]
    for ctx in ctxs
        _sync_context!(ctx) && push!(synced, ctx)
    end
    for (k, item) in entries
        sc = item::_SvdF64Scratch
        if !CUDA.CUDACore.isvalid(sc.ctx) || any(c -> c == sc.ctx, synced)
            _free_svd_f64_scratch!(sc)
        else
            @lock _SVD_F64_LOCK push!(get!(_SVD_F64_POOL, k, Any[]), sc)
        end
    end
    return nothing
end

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

function _pad_gram_diag_kernel!(G_arr, db::Int32, d_pad::Int32, bidx::Int32)
    tid = Int(threadIdx().x)
    sh = CuStaticSharedArray(Float64, 256)
    local_tr = 0.0
    idx_d = tid
    while idx_d <= Int(db)
        @inbounds local_tr += abs(Float64(real(G_arr[idx_d, idx_d, bidx])))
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
        max_pv = Float64(floatmax(Float64)) / 4.0
        pv = isfinite(tr_g) ? (tr_g > 0.0 ? min(max_pv, 2.0 * tr_g) : 1.0) : max_pv
        @inbounds sh[1] = -pv
    end
    sync_threads()
    pad_val = @inbounds sh[1]
    tot = Int(d_pad) * Int(d_pad)
    idx = tid
    while idx <= tot
        i = (idx - 1) % Int(d_pad) + 1
        j = (idx - 1) ÷ Int(d_pad) + 1
        if i > Int(db) || j > Int(db)
            @inbounds G_arr[i, j, bidx] = (i == j) ? convert(eltype(G_arr), pad_val) : zero(eltype(G_arr))
        end
        idx += Int(blockDim().x)
    end
    return nothing
end

for (gb, gf, ob, of, elty) in (
    (:cusolverDnDgeqrf_bufferSize, :cusolverDnDgeqrf, :cusolverDnDorgqr_bufferSize, :cusolverDnDorgqr, :Float64),
    (:cusolverDnZgeqrf_bufferSize, :cusolverDnZgeqrf, :cusolverDnZungqr_bufferSize, :cusolverDnZungqr, :ComplexF64),
)
    @eval function _householder_qr_reorth_f64!(
            W::StridedCuMatrix{$elty}, ph_d::CuVector{$elty},
            sc::Union{Nothing, _SvdF64Scratch} = nothing,
        )
        m, k = size(W); lda = max(1, stride(W, 2)); dh = cuSOLVER.dense_handle()
        if sc !== nothing
            cp = TensorOperations.allocator_checkpoint!(sc.temp_alloc)
            tau_d = TensorOperations.tensoralloc(CUDA.CuVector{$elty}, (k,), Val(true), sc.temp_alloc)
            info_d = TensorOperations.tensoralloc(CUDA.CuVector{Cint}, (1,), Val(true), sc.temp_alloc)
        else
            cp = 0
            tau_d = CUDA.CuVector{$elty}(undef, k)
            info_d = CUDA.CuVector{Cint}(undef, 1)
        end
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
            if sc !== nothing
                TensorOperations.tensorfree!(info_d, sc.temp_alloc)
                TensorOperations.tensorfree!(tau_d, sc.temp_alloc)
                TensorOperations.allocator_reset!(sc.temp_alloc, cp)
            else
                CUDA.unsafe_free!(info_d); CUDA.unsafe_free!(tau_d)
            end
        end
        return nothing
    end
end

function _qr_reorth_f64!(
        W::StridedCuMatrix{T64}, ph_d::CuVector{T64},
        sc::Union{Nothing, _SvdF64Scratch} = nothing,
    ) where {T64}
    k = size(W, 2)
    if sc !== nothing
        cp = TensorOperations.allocator_checkpoint!(sc.temp_alloc)
        G = TensorOperations.tensoralloc(CuMatrix{T64}, (k, k), Val(true), sc.temp_alloc)
        info_d = TensorOperations.tensoralloc(CUDA.CuVector{Cint}, (1,), Val(true), sc.temp_alloc)
        sc.h_qr_info.freed && (sc.h_qr_info = _alloc_pinned_buf(Cint, 1))
        h_info = sc.h_qr_info.data
    else
        cp = 0
        G = CuMatrix{T64}(undef, k, k); info_d = CUDA.CuVector{Cint}(undef, 1); h_info = Vector{Cint}(undef, 1)
    end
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
        if sc !== nothing
            TensorOperations.tensorfree!(info_d, sc.temp_alloc)
            TensorOperations.tensorfree!(G, sc.temp_alloc)
            TensorOperations.allocator_reset!(sc.temp_alloc, cp)
        else
            CUDA.unsafe_free!(info_d); CUDA.unsafe_free!(G)
        end
    end
    ok || _householder_qr_reorth_f64!(W, ph_d, sc)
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

const _SVD_GESVDP_FULLBUF_MAX_BYTES = 1 << 30

@inline function _read_svd_info_h(info_d::AbstractVector{Cint}, sc::_SvdF64Scratch)::Cint
    sc.h_qr_info.freed && (sc.h_qr_info = _alloc_pinned_buf(Cint, 1))
    h_info = sc.h_qr_info.data
    copyto!(h_info, 1, info_d, 1, 1)
    return h_info[1]
end

function _copy_s64_to_host!(::Type{Tr}, S64_d::AbstractVector{Float64}, p::Int, sc::_SvdF64Scratch)::Vector{Tr} where {Tr}
    hp = _ensure_svd_f64_pack!(sc, p * sizeof(Float64))
    S_h = Vector{Tr}(undef, p)
    GC.@preserve hp begin
        h_s64 = unsafe_wrap(Array, convert(Ptr{Float64}, pointer(hp.data)), p)
        copyto!(h_s64, 1, S64_d, 1, p)
        @inbounds for j in 1:p
            S_h[j] = convert(Tr, h_s64[j])
        end
    end
    return S_h
end

function _svd_gesvdp_f64_econ!(
        A_d::StridedCuMatrix{T}, U_d::CuMatrix{T}, Vh_d::CuMatrix{T}, sc::_SvdF64Scratch,
    )::Vector{real(T)} where {T <: LinearAlgebra.BlasFloat}
    m, n = size(A_d); p = min(m, n); Tr = real(T); T64 = _promote_f64_type(T)
    need_bytes = _aligned_svd_bytes(m * n * sizeof(T64)) +
        (T === T64 ? 0 : _aligned_svd_bytes(m * p * sizeof(T64))) +
        _aligned_svd_bytes(p * sizeof(Float64)) +
        _aligned_svd_bytes(n * p * sizeof(T64)) +
        _aligned_svd_bytes(sizeof(Cint))
    A64_d = nothing
    U64_d = nothing
    S64_d = nothing
    V64_d = nothing
    info_d = nothing
    try
        _ensure_svd_alloc_bytes!(sc.temp_alloc, need_bytes)
        A64_d = TensorOperations.tensoralloc(CuMatrix{T64}, (m, n), Val(true), sc.temp_alloc)
        U64_d = (T === T64) ? U_d : TensorOperations.tensoralloc(CuMatrix{T64}, (m, p), Val(true), sc.temp_alloc)
        S64_d = TensorOperations.tensoralloc(CUDA.CuVector{Float64}, (p,), Val(true), sc.temp_alloc)
        V64_d = TensorOperations.tensoralloc(CuMatrix{T64}, (n, p), Val(true), sc.temp_alloc)
        info_d = TensorOperations.tensoralloc(CUDA.CuVector{Cint}, (1,), Val(true), sc.temp_alloc)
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
        info_h = _read_svd_info_h(info_d, sc)
        info_h == 0 || throw(LinearAlgebra.LAPACKException(info_h))
        T !== T64 && @cuda threads = 256 blocks = cld(m * p, 256) _cast_mat_kernel!(U_d, U64_d, Int32(m), Int32(p))
        @cuda threads = 256 blocks = cld(p * n, 256) _cast_adjoint_kernel!(Vh_d, V64_d, Int32(p), Int32(n))
        return _copy_s64_to_host!(Tr, S64_d, p, sc)
    finally
        info_d !== nothing && TensorOperations.tensorfree!(info_d, sc.temp_alloc)
        V64_d !== nothing && TensorOperations.tensorfree!(V64_d, sc.temp_alloc)
        S64_d !== nothing && TensorOperations.tensorfree!(S64_d, sc.temp_alloc)
        (U64_d !== nothing && U64_d !== U_d) && TensorOperations.tensorfree!(U64_d, sc.temp_alloc)
        A64_d !== nothing && TensorOperations.tensorfree!(A64_d, sc.temp_alloc)
        empty!(sc.temp_alloc)
    end
end

# Retry `cusolverDnXgesvdp` with full (m, m)/(n, n) factor buffers and fresh parameters
# (matching MatrixAlgebraKitCUDAExt/yacusolver.jl) to avoid cuSOLVER econ=1 buffer quirks.
function _svd_gesvdp_f64_fullbuf!(
        A_d::StridedCuMatrix{T}, U_d::CuMatrix{T}, Vh_d::CuMatrix{T}, sc::_SvdF64Scratch,
    )::Vector{real(T)} where {T <: LinearAlgebra.BlasFloat}
    m, n = size(A_d); p = min(m, n); Tr = real(T); T64 = _promote_f64_type(T)
    A64_d = nothing
    U_full = nothing
    V_full = nothing
    S64_d = nothing
    info_d = nothing
    try
        A64_d = CuMatrix{T64}(undef, m, n)
        U_full = CuMatrix{T64}(undef, m, m)
        V_full = CuMatrix{T64}(undef, n, n)
        S64_d = CUDA.CuVector{Float64}(undef, p)
        info_d = CUDA.CuVector{Cint}(undef, 1)
        T === T64 ? copyto!(A64_d, A_d) :
            @cuda threads = 256 blocks = cld(m * n, 256) _cast_mat_kernel!(A64_d, A_d, Int32(m), Int32(n))
        dh, params = cuSOLVER.dense_handle(), cuSOLVER.CuSolverParameters()
        og, oc, h_err = Ref{Csize_t}(0), Ref{Csize_t}(0), Ref{Cdouble}(0)
        cuSOLVER.cusolverDnXgesvdp_bufferSize(dh, params, 'V', Cint(1), Int64(m), Int64(n),
            T64, A64_d, Int64(m), Float64, S64_d, T64, U_full, Int64(m), T64, V_full, Int64(n), T64, og, oc)
        cuSOLVER.with_workspaces(dh.workspace_gpu, dh.workspace_cpu, og[], oc[]) do bg, bc
            cuSOLVER.cusolverDnXgesvdp(dh, params, 'V', Cint(1), Int64(m), Int64(n),
                T64, A64_d, Int64(m), Float64, S64_d, T64, U_full, Int64(m), T64, V_full, Int64(n), T64,
                bg, sizeof(bg), bc, sizeof(bc), info_d, h_err)
        end
        info_h = _read_svd_info_h(info_d, sc)
        info_h == 0 || throw(LinearAlgebra.LAPACKException(info_h))
        @cuda threads = 256 blocks = cld(m * p, 256) _cast_mat_kernel!(U_d, U_full, Int32(m), Int32(p))
        @cuda threads = 256 blocks = cld(p * n, 256) _cast_adjoint_kernel!(Vh_d, V_full, Int32(p), Int32(n))
        return _copy_s64_to_host!(Tr, S64_d, p, sc)
    finally
        info_d !== nothing && CUDA.unsafe_free!(info_d)
        S64_d !== nothing && CUDA.unsafe_free!(S64_d)
        V_full !== nothing && CUDA.unsafe_free!(V_full)
        U_full !== nothing && CUDA.unsafe_free!(U_full)
        A64_d !== nothing && CUDA.unsafe_free!(A64_d)
    end
end

# QR-based `cusolverDnXgesvd` fallback in Float64/ComplexF64 (handles m < n via adjoint).
function _svd_gesvd_f64!(
        A_d::StridedCuMatrix{T}, U_d::CuMatrix{T}, Vh_d::CuMatrix{T}, sc::_SvdF64Scratch,
    )::Vector{real(T)} where {T <: LinearAlgebra.BlasFloat}
    m, n = size(A_d); p = min(m, n); Tr = real(T); T64 = _promote_f64_type(T)
    transposed = m < n
    mw, nw = transposed ? (n, m) : (m, n)
    A_work = nothing
    U_work = nothing
    Vt_work = nothing
    S64_d = nothing
    info_d = nothing
    try
        A_work = CuMatrix{T64}(undef, mw, nw)
        U_work = CuMatrix{T64}(undef, mw, p)
        Vt_work = CuMatrix{T64}(undef, p, nw)
        S64_d = CUDA.CuVector{Float64}(undef, p)
        info_d = CUDA.CuVector{Cint}(undef, 1)
        if transposed
            @cuda threads = 256 blocks = cld(mw * nw, 256) _cast_adjoint_kernel!(A_work, A_d, Int32(mw), Int32(nw))
        elseif T === T64
            copyto!(A_work, A_d)
        else
            @cuda threads = 256 blocks = cld(m * n, 256) _cast_mat_kernel!(A_work, A_d, Int32(m), Int32(n))
        end
        dh, params = cuSOLVER.dense_handle(), cuSOLVER.CuSolverParameters()
        og, oc = Ref{Csize_t}(0), Ref{Csize_t}(0)
        cuSOLVER.cusolverDnXgesvd_bufferSize(dh, params, Int8('S'), Int8('S'), Int64(mw), Int64(nw),
            T64, A_work, Int64(mw), Float64, S64_d, T64, U_work, Int64(mw), T64, Vt_work, Int64(p), T64, og, oc)
        cuSOLVER.with_workspaces(dh.workspace_gpu, dh.workspace_cpu, og[], oc[]) do bg, bc
            cuSOLVER.cusolverDnXgesvd(dh, params, Int8('S'), Int8('S'), Int64(mw), Int64(nw),
                T64, A_work, Int64(mw), Float64, S64_d, T64, U_work, Int64(mw), T64, Vt_work, Int64(p), T64,
                bg, sizeof(bg), bc, sizeof(bc), info_d)
        end
        info_h = _read_svd_info_h(info_d, sc)
        info_h == 0 || throw(LinearAlgebra.LAPACKException(info_h))
        if transposed
            @cuda threads = 256 blocks = cld(m * p, 256) _cast_adjoint_kernel!(U_d, Vt_work, Int32(m), Int32(p))
            @cuda threads = 256 blocks = cld(p * n, 256) _cast_adjoint_kernel!(Vh_d, U_work, Int32(p), Int32(n))
        else
            @cuda threads = 256 blocks = cld(m * p, 256) _cast_mat_kernel!(U_d, U_work, Int32(m), Int32(p))
            @cuda threads = 256 blocks = cld(p * n, 256) _cast_mat_kernel!(Vh_d, Vt_work, Int32(p), Int32(n))
        end
        return _copy_s64_to_host!(Tr, S64_d, p, sc)
    finally
        info_d !== nothing && CUDA.unsafe_free!(info_d)
        S64_d !== nothing && CUDA.unsafe_free!(S64_d)
        Vt_work !== nothing && CUDA.unsafe_free!(Vt_work)
        U_work !== nothing && CUDA.unsafe_free!(U_work)
        A_work !== nothing && CUDA.unsafe_free!(A_work)
    end
end

function _svd_tier3_gpu_retry!(
        A_d::StridedCuMatrix{T}, U_d::CuMatrix{T}, Vh_d::CuMatrix{T}, sc::_SvdF64Scratch, err,
    )::Vector{real(T)} where {T <: LinearAlgebra.BlasFloat}
    m, n = size(A_d); T64 = _promote_f64_type(T)
    CUDA.synchronize()
    MPSKit._release_allocator!(sc.temp_alloc)
    if !all(isfinite, A_d)
        throw(ArgumentError("Tier-3 GPU SVD input contains non-finite values ($m × $n, $T): $(sprint(showerror, err))"))
    end
    full_bytes = (Int64(m) * Int64(m) + Int64(n) * Int64(n) + Int64(m) * Int64(n)) * Int64(sizeof(T64))
    invalid_arg = err isa LinearAlgebra.LAPACKException && err.info < 0
    if !invalid_arg && full_bytes <= _SVD_GESVDP_FULLBUF_MAX_BYTES
        @warn "Tier-3 cusolverDnXgesvdp (econ) failed; retrying with full (m,m)/(n,n) factor buffers" size = (m, n) dtype = T error = sprint(showerror, err) maxlog = 8
        try
            return _svd_gesvdp_f64_fullbuf!(A_d, U_d, Vh_d, sc)
        catch e_full
            (e_full isa cuSOLVER.CUSOLVERError || e_full isa LinearAlgebra.LAPACKException || e_full isa CUDA.OutOfGPUMemoryError) || rethrow()
            @warn "Tier-3 cusolverDnXgesvdp (full buffers) failed; falling back to cusolverDnXgesvd" size = (m, n) dtype = T error = sprint(showerror, e_full) maxlog = 8
        end
    end
    try
        return _svd_gesvd_f64!(A_d, U_d, Vh_d, sc)
    catch e_svd
        (e_svd isa cuSOLVER.CUSOLVERError || e_svd isa LinearAlgebra.LAPACKException || e_svd isa CUDA.OutOfGPUMemoryError) || rethrow()
        @warn "Tier-3 cusolverDnXgesvd fallback failed; propagating for CPU Float64 LAPACK fallback" size = (m, n) dtype = T error = sprint(showerror, e_svd) maxlog = 8
        rethrow(err)
    end
end

function _svd_gesvdp_f64!(
        A_d::StridedCuMatrix{T}, sc::Union{Nothing, _SvdF64Scratch} = nothing
    ) where {T <: LinearAlgebra.BlasFloat}
    m, n = size(A_d); p = min(m, n); Tr = real(T)
    p == 0 && return (CuMatrix{T}(undef, m, 0), Tr[], CuMatrix{T}(undef, 0, n))
    own_sc = false
    if sc === nothing
        sc = _checkout_svd_f64_scratch(_memory_type(A_d))
        own_sc = true
    end
    U_d = nothing
    Vh_d = nothing
    ok = false
    try
        U_d = CuMatrix{T}(undef, m, p)
        Vh_d = CuMatrix{T}(undef, p, n)
        S_h = try
            _svd_gesvdp_f64_econ!(A_d, U_d, Vh_d, sc)
        catch e
            (e isa cuSOLVER.CUSOLVERError || e isa LinearAlgebra.LAPACKException) || rethrow()
            _svd_tier3_gpu_retry!(A_d, U_d, Vh_d, sc, e)
        end
        ok = true; return (U_d, S_h, Vh_d)
    finally
        own_sc && _checkin_svd_f64_scratch!(sc)
        if !ok
            Vh_d !== nothing && CUDA.unsafe_free!(Vh_d)
            U_d !== nothing && CUDA.unsafe_free!(U_d)
        end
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
    sc::Union{Nothing, _SvdF64Scratch} = nothing,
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

    own_sc = false
    if sc === nothing
        sc = _checkout_svd_f64_scratch(_memory_type(A64_c))
        own_sc = true
    end
    need_bytes = (contig ? 0 : _aligned_svd_bytes(k * sizeof(Int32))) +
        _aligned_svd_bytes((left_side ? m : n) * k * sizeof(T64)) +
        _aligned_svd_bytes(k * sizeof(Float64))
    if !need_qr
        need_bytes += _aligned_svd_bytes((left_side ? k : m) * (left_side ? n : k) * sizeof(T64))
    else
        need_bytes += _aligned_svd_bytes(k * sizeof(T64)) +
            _aligned_svd_bytes((left_side ? n : m) * k * sizeof(T64)) +
            _aligned_svd_bytes(k * k * sizeof(T64)) +
            _aligned_svd_bytes(sizeof(Cint))
        if perm !== nothing
            need_bytes += _aligned_svd_bytes(m * k * sizeof(T)) +
                _aligned_svd_bytes(k * n * sizeof(T)) +
                _aligned_svd_bytes(k * sizeof(Int32))
        end
    end

    try
        _ensure_svd_alloc_bytes!(sc.temp_alloc, need_bytes)
        if contig
            cols_d = sc.empty_i32
        else
            resize!(sc.h_cols, k)
            @inbounds for j in 1:k
                sc.h_cols[j] = Int32(d_pad - keep_ord[j] + 1)
            end
            cols_d = TensorOperations.tensoralloc(CUDA.CuVector{Int32}, (k,), Val(true), sc.temp_alloc)
            copyto!(cols_d, 1, sc.h_cols, 1, k)
        end
        E64 = TensorOperations.tensoralloc(CuMatrix{T64}, (left_side ? m : n, k), Val(true), sc.temp_alloc)
        if !need_qr
            resize!(sc.h_sinv, k)
            @inbounds for j in 1:k
                s = s_ord[j]
                sc.h_sinv[j] = iszero(s) ? 0.0 : inv(s)
            end
            s_inv_d = TensorOperations.tensoralloc(CUDA.CuVector{Float64}, (k,), Val(true), sc.temp_alloc)
            copyto!(s_inv_d, 1, sc.h_sinv, 1, k)
            M64 = TensorOperations.tensoralloc(CuMatrix{T64}, (left_side ? k : m, left_side ? n : k), Val(true), sc.temp_alloc)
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
                TensorOperations.tensorfree!(M64, sc.temp_alloc)
                TensorOperations.tensorfree!(E64, sc.temp_alloc)
                contig || TensorOperations.tensorfree!(cols_d, sc.temp_alloc)
                TensorOperations.tensorfree!(s_inv_d, sc.temp_alloc)
            end
        else
            floor_sig = 1.0e-7 * smax
            resize!(sc.h_sinv, k)
            @inbounds for j in 1:k
                s = s_ord[j]
                sc.h_sinv[j] = s > floor_sig ? inv(s) : 0.0
            end
            s_inv_d = TensorOperations.tensoralloc(CUDA.CuVector{Float64}, (k,), Val(true), sc.temp_alloc)
            copyto!(s_inv_d, 1, sc.h_sinv, 1, k)
            ph_d = TensorOperations.tensoralloc(CUDA.CuVector{T64}, (k,), Val(true), sc.temp_alloc)
            W64 = TensorOperations.tensoralloc(CuMatrix{T64}, (left_side ? n : m, k), Val(true), sc.temp_alloc)
            U_dst = perm === nothing ? U_out : TensorOperations.tensoralloc(CuMatrix{T}, (m, k), Val(true), sc.temp_alloc)
            Vh_dst = perm === nothing ? Vh_out : TensorOperations.tensoralloc(CuMatrix{T}, (k, n), Val(true), sc.temp_alloc)
            try
                if left_side
                    @cuda threads = 256 blocks = cld(m * k, 256) _gather_vec_kernel!(E64, eig_arr, cols_d, Int32(m), Int32(k), d_pad, bidx, Val(false), Val(contig))
                    mul!(W64, A64_c', E64)
                    @cuda threads = 256 blocks = cld(n * k, 256) _scale_or_fill_cols_kernel!(W64, s_inv_d, Int32(n), Int32(k))
                    _qr_reorth_f64!(W64, ph_d, sc)
                    @cuda threads = 256 blocks = cld(m * k, 256) _cast_mat_kernel!(U_dst, E64, Int32(m), Int32(k))
                    @cuda threads = 256 blocks = cld(k * n, 256) _scale_cast_adjoint_kernel!(Vh_dst, W64, ph_d, Int32(k), Int32(n))
                else
                    @cuda threads = 256 blocks = cld(n * k, 256) _gather_vec_kernel!(E64, eig_arr, cols_d, Int32(n), Int32(k), d_pad, bidx, Val(false), Val(contig))
                    mul!(W64, A64_c, E64)
                    @cuda threads = 256 blocks = cld(m * k, 256) _scale_or_fill_cols_kernel!(W64, s_inv_d, Int32(m), Int32(k))
                    _qr_reorth_f64!(W64, ph_d, sc)
                    @cuda threads = 256 blocks = cld(k * n, 256) _cast_adjoint_kernel!(Vh_dst, E64, Int32(k), Int32(n))
                    @cuda threads = 256 blocks = cld(m * k, 256) _scale_cast_mat_kernel!(U_dst, W64, ph_d, Int32(m), Int32(k), Val(false))
                end
                if perm !== nothing
                    ip = invperm(perm)
                    resize!(sc.h_invp, k)
                    @inbounds for j in 1:k
                        sc.h_invp[j] = Int32(ip[j])
                    end
                    invp_d = TensorOperations.tensoralloc(CUDA.CuVector{Int32}, (k,), Val(true), sc.temp_alloc)
                    copyto!(invp_d, 1, sc.h_invp, 1, k)
                    try
                        @cuda threads = 256 blocks = cld(m * k, 256) _gather_2d_cols_kernel!(U_out, U_dst, invp_d, Int32(m), Int32(k))
                        @cuda threads = 256 blocks = cld(k * n, 256) _gather_2d_rows_kernel!(Vh_out, Vh_dst, invp_d, Int32(k), Int32(n))
                    finally
                        TensorOperations.tensorfree!(invp_d, sc.temp_alloc)
                    end
                end
            finally
                if perm !== nothing
                    TensorOperations.tensorfree!(U_dst, sc.temp_alloc)
                    TensorOperations.tensorfree!(Vh_dst, sc.temp_alloc)
                end
                TensorOperations.tensorfree!(W64, sc.temp_alloc)
                TensorOperations.tensorfree!(ph_d, sc.temp_alloc)
                TensorOperations.tensorfree!(E64, sc.temp_alloc)
                contig || TensorOperations.tensorfree!(cols_d, sc.temp_alloc)
                TensorOperations.tensorfree!(s_inv_d, sc.temp_alloc)
            end
        end
    finally
        empty!(sc.temp_alloc)
        own_sc && _checkin_svd_f64_scratch!(sc)
    end
    return nothing
end

function _bucket_tier2_gram_f64(tier2::Vector{Int}, descs::Vector{_BlockDesc})::Vector{Vector{Int}}
    buckets = Dict{Int, Vector{Int}}()
    large_singles = Int[]
    for i in tier2
        d = descs[i]
        if d.minmn <= 256
            push!(get!(buckets, _gram_f64_bucket(d.minmn), Int[]), i)
        else
            push!(large_singles, i)
        end
    end
    multi_keys = sort!(Int[k for (k, v) in buckets if length(v) >= 2])
    single_keys = sort!(Int[k for (k, v) in buckets if length(v) == 1])
    rem_singles = Int[]
    for k in single_keys
        idxs = buckets[k]
        target = 0
        for mk in multi_keys
            if mk > k
                target = mk
                break
            end
        end
        if target != 0
            append!(buckets[target], idxs)
        else
            append!(rem_singles, idxs)
        end
    end
    b_list = Vector{Int}[buckets[k] for k in multi_keys]
    isempty(rem_singles) || push!(b_list, rem_singles)
    for i in large_singles
        push!(b_list, Int[i])
    end
    return b_list
end

function _run_tier2_gram_f64!(
    t::TensorMap{T}, tier2::Vector{Int}, sectors, descs, s_struct, h_S, info_ok, eig_meta, tmp_allocs,
    sc::Union{Nothing, _SvdF64Scratch} = nothing,
) where {T}
    T64 = _promote_f64_type(T)
    b_list = _bucket_tier2_gram_f64(tier2, descs)
    tot_w = 0; tot_info = 0
    b_meta = Vector{Tuple{Vector{Int}, Int, Any, Int, Int}}(undef, length(b_list))
    persist_bytes = 0
    for i in tier2
        d = descs[i]
        persist_bytes += _aligned_svd_bytes(d.m * d.n * sizeof(T64))
    end
    for (bi, idxs) in enumerate(b_list)
        d_pad = maximum(i -> descs[i].minmn, idxs); nb_g = length(idxs)
        b_meta[bi] = (idxs, d_pad, nothing, tot_w, tot_info)
        tot_w += d_pad * nb_g; tot_info += nb_g
        persist_bytes += _aligned_svd_bytes(d_pad * d_pad * nb_g * sizeof(T64))
    end
    if sc !== nothing
        _ensure_svd_alloc_bytes!(sc.persist_alloc, persist_bytes)
    end

    A64_list = Dict{Int, CuMatrix{T64}}()
    for i in tier2
        d = descs[i]
        A_c = TensorKit._blockview(t, sectors[i])
        try
            A64 = sc !== nothing ?
                TensorOperations.tensoralloc(CuMatrix{T64}, (d.m, d.n), Val(true), sc.persist_alloc) :
                CuMatrix{T64}(undef, d.m, d.n)
            push!(tmp_allocs, A64)
            T === T64 ? copyto!(A64, A_c) : @cuda threads = 256 blocks = cld(d.len, 256) _cast_mat_kernel!(A64, A_c, Int32(d.m), Int32(d.n))
            A64_list[i] = A64
        finally
            TensorKit._blockview_releasable(t) && TensorKit._release_blockview!(A_c)
        end
    end

    if tot_w > 0
        w_bytes = tot_w * sizeof(Float64)
        align = sc !== nothing ? max(Int(TensorOperations.buffer_alignment(sc.temp_alloc)), sizeof(Cint)) : 256
        info_off = TensorOperations._alignup(w_bytes, align)
        pack_bytes = info_off + tot_info * sizeof(Cint)
        if sc !== nothing
            _ensure_svd_alloc_bytes!(sc.temp_alloc, pack_bytes)
            W_all = TensorOperations.tensoralloc(CUDA.CuVector{Float64}, (tot_w,), Val(true), sc.temp_alloc)
            info_all = TensorOperations.tensoralloc(CUDA.CuVector{Cint}, (tot_info,), Val(true), sc.temp_alloc)
        else
            W_all = CUDA.CuVector{Float64}(undef, tot_w)
            info_all = CUDA.CuVector{Cint}(undef, tot_info)
            push!(tmp_allocs, W_all); push!(tmp_allocs, info_all)
        end
        try
            for (bi, (idxs, d_pad, _, w_off, i_off)) in enumerate(b_meta)
                nb_g = length(idxs)
                W_b = reshape(view(W_all, w_off + 1:w_off + d_pad * nb_g), d_pad, nb_g)
                info_d = view(info_all, i_off + 1:i_off + nb_g)
                if nb_g == 1
                    i1 = idxs[1]; d = descs[i1]; A64 = A64_list[i1]
                    G_arr = sc !== nothing ?
                        TensorOperations.tensoralloc(CuArray{T64, 3}, (d_pad, d_pad, 1), Val(true), sc.persist_alloc) :
                        CuArray{T64, 3}(undef, d_pad, d_pad, 1)
                    push!(tmp_allocs, G_arr)
                    G = view(G_arr, :, :, 1)
                    d.m <= d.n ? mul!(G, A64, A64') : mul!(G, A64', A64)
                    _xsyevd_single!(G, view(W_b, :, 1), info_d)
                else
                    G_arr = sc !== nothing ?
                        TensorOperations.tensoralloc(CuArray{T64, 3}, (d_pad, d_pad, nb_g), Val(true), sc.persist_alloc) :
                        CuArray{T64, 3}(undef, d_pad, d_pad, nb_g)
                    push!(tmp_allocs, G_arr)
                    for (si, i) in enumerate(idxs)
                        d = descs[i]; db = d.minmn; A64 = A64_list[i]
                        G_sub = view(G_arr, 1:db, 1:db, si)
                        d.m <= d.n ? mul!(G_sub, A64, A64') : mul!(G_sub, A64', A64)
                        if db < d_pad
                            @cuda threads = 256 blocks = 1 _pad_gram_diag_kernel!(G_arr, Int32(db), Int32(d_pad), Int32(si))
                        end
                    end
                    _xsyev_batched!(G_arr, W_b, info_d)
                end
                b_meta[bi] = (idxs, d_pad, G_arr, w_off, i_off)
            end
            if sc !== nothing
                hp = _ensure_svd_f64_pack!(sc, pack_bytes)
                base_off = sc.temp_alloc.buffer.offset
                combined_ok = W_all.data.rc === sc.temp_alloc.buffer.data.rc &&
                    info_all.data.rc === sc.temp_alloc.buffer.data.rc &&
                    W_all.offset == base_off && info_all.offset == base_off + info_off
                if combined_ok
                    copyto!(hp.data, 1, sc.temp_alloc.buffer, 1, pack_bytes)
                end
                GC.@preserve hp begin
                    h_W_all = unsafe_wrap(Array, convert(Ptr{Float64}, pointer(hp.data)), tot_w)
                    h_info_all = unsafe_wrap(Array, convert(Ptr{Cint}, pointer(hp.data) + info_off), tot_info)
                    if !combined_ok
                        copyto!(h_W_all, 1, W_all, 1, tot_w)
                        copyto!(h_info_all, 1, info_all, 1, tot_info)
                    end
                    for (idxs, d_pad, G_arr, w_off, i_off) in b_meta
                        nb_g = length(idxs)
                        h_W = reshape(view(h_W_all, w_off + 1:w_off + d_pad * nb_g), d_pad, nb_g)
                        h_info = view(h_info_all, i_off + 1:i_off + nb_g)
                        _store_gram_eigs_f64!(h_S, info_ok, eig_meta, s_struct, sectors, descs, idxs, G_arr, A64_list, h_W, h_info, d_pad)
                    end
                end
            else
                h_W_all = Vector{Float64}(W_all); h_info_all = Vector{Cint}(info_all)
                for (idxs, d_pad, G_arr, w_off, i_off) in b_meta
                    nb_g = length(idxs)
                    h_W = reshape(view(h_W_all, w_off + 1:w_off + d_pad * nb_g), d_pad, nb_g)
                    h_info = view(h_info_all, i_off + 1:i_off + nb_g)
                    _store_gram_eigs_f64!(h_S, info_ok, eig_meta, s_struct, sectors, descs, idxs, G_arr, A64_list, h_W, h_info, d_pad)
                end
            end
        finally
            if sc !== nothing
                TensorOperations.tensorfree!(info_all, sc.temp_alloc)
                TensorOperations.tensorfree!(W_all, sc.temp_alloc)
                empty!(sc.temp_alloc)
            end
        end
    end
    return nothing
end
