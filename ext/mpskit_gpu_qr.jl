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

const _HOST_SCRATCH_IDLE_CAP_BYTES = 16 * 1024 * 1024
const _HOST_SCRATCH_SHRINK_MIN_BYTES = 4 * 1024 * 1024
const _HOST_SCRATCH_SHRINK_RATIO = 4
const _HOST_SCRATCH_SHRINK_STREAK = 4
const _HOST_WORK_IDLE_CAP_BYTES = 4 * 1024 * 1024

mutable struct _HostScratch{T}
    ctx::CUDA.CuContext
    in_buf::Union{Nothing, _PinnedHostBuf{T}}
    out1_buf::Union{Nothing, _PinnedHostBuf{T}}
    out2_buf::Union{Nothing, _PinnedHostBuf{T}}
    work_a::Vector{T}; work_q::Vector{T}; work_r::Vector{T}; tau::Vector{T}
    in_over::Int; out1_over::Int; out2_over::Int
    in_recent_max::Int; out1_recent_max::Int; out2_recent_max::Int
end

const _HOST_LOCK = ReentrantLock()
const _HOST_SCRATCH = Dict{Tuple{UInt, DataType}, Any}()

@inline function _host_scratch_meta_fields(slot::Symbol)
    if slot === :in_buf
        return (:in_over, :in_recent_max)
    elseif slot === :out1_buf
        return (:out1_over, :out1_recent_max)
    else
        return (:out2_over, :out2_recent_max)
    end
end

function _ensure_pinned!(sc::_HostScratch{T}, slot::Symbol, n::Int) where {T}
    need = max(n, 1)
    over_f, rmax_f = _host_scratch_meta_fields(slot)
    buf = getfield(sc, slot)::Union{Nothing, _PinnedHostBuf{T}}
    if buf !== nothing && !buf.freed && length(buf.data) >= need
        cap = length(buf.data)
        if cap * sizeof(T) > _HOST_SCRATCH_SHRINK_MIN_BYTES && cap > _HOST_SCRATCH_SHRINK_RATIO * need
            streak = (getfield(sc, over_f)::Int) + 1
            rmax = max(getfield(sc, rmax_f)::Int, need)
            if streak >= _HOST_SCRATCH_SHRINK_STREAK
                setfield!(sc, slot, nothing)
                setfield!(sc, over_f, 0)
                setfield!(sc, rmax_f, 0)
                _free_pinned_buf!(buf)
                nb = _alloc_pinned_buf(T, max(rmax, need))
                setfield!(sc, slot, nb)
                return nb
            else
                setfield!(sc, over_f, streak)
                setfield!(sc, rmax_f, rmax)
                return buf
            end
        end
        setfield!(sc, over_f, 0)
        setfield!(sc, rmax_f, 0)
        return buf
    end
    setfield!(sc, over_f, 0)
    setfield!(sc, rmax_f, 0)
    buf !== nothing && (setfield!(sc, slot, nothing); _free_pinned_buf!(buf))
    nb = _alloc_pinned_buf(T, need); setfield!(sc, slot, nb)
    return nb
end

# Shrink oversized transient pinned/host scratch once DMA has synchronized and the scratch is idle.
function _trim_host_scratch_idle_locked!(sc::_HostScratch{T})::Nothing where {T}
    for slot in (:in_buf, :out1_buf, :out2_buf)
        b = getfield(sc, slot)::Union{Nothing, _PinnedHostBuf{T}}
        if b !== nothing && !b.freed && length(b.data) * sizeof(T) > _HOST_SCRATCH_IDLE_CAP_BYTES
            over_f, rmax_f = _host_scratch_meta_fields(slot)
            setfield!(sc, slot, nothing)
            setfield!(sc, over_f, 0)
            setfield!(sc, rmax_f, 0)
            _free_pinned_buf!(b)
        end
    end
    if length(sc.work_a) * sizeof(T) > _HOST_WORK_IDLE_CAP_BYTES
        sc.work_a = T[]
    end
    if length(sc.work_q) * sizeof(T) > _HOST_WORK_IDLE_CAP_BYTES
        sc.work_q = T[]
    end
    if length(sc.work_r) * sizeof(T) > _HOST_WORK_IDLE_CAP_BYTES
        sc.work_r = T[]
    end
    if length(sc.tau) * sizeof(T) > _HOST_WORK_IDLE_CAP_BYTES
        sc.tau = T[]
    end
    return nothing
end

function _get_host_scratch_locked(::Type{T})::_HostScratch{T} where {T}
    ctx = _cuda_ctx(); key = (UInt(ctx.handle), T)
    filter!(kv -> _cuda_ctx_isvalid(kv.second.ctx), _HOST_SCRATCH)
    hit = get(_HOST_SCRATCH, key, nothing)
    hit !== nothing && return hit::_HostScratch{T}
    return (_HOST_SCRATCH[key] = _HostScratch{T}(ctx, nothing, nothing, nothing, T[], T[], T[], T[], 0, 0, 0, 0, 0, 0))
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

# Stream-keyed pooled device/pinned scratch for GPU CholeskyQR / CholeskyQR2
const _QR_POOL_MAX_PER_KEY = 2
const _QR_POOL_MAX_TOTAL = 8
const _CHOL_STATS_LEN = 5
const _QR_LOCK = ReentrantLock()
const _QR_POOL = Dict{Tuple{UInt, UInt64, DataType}, Vector{Any}}()

mutable struct _QrScratch{M}
    const ctx::CUDA.CuContext
    const ctx_id::UInt
    const stream_id::UInt64
    const buf_alloc::TensorOperations.BufferAllocator{CuVector{UInt8, M}}
    h_stats::_PinnedHostBuf{Float64}
end

@inline _aligned_qr_bytes(nbytes::Int)::Int = (nbytes + 255) & ~255

@inline function _ensure_qr_alloc_bytes!(alloc::TensorOperations.BufferAllocator, needed::Int)
    empty!(alloc)
    if needed > length(alloc.buffer)
        resize!(alloc, needed)
    end
    return alloc
end

function _free_qr_scratch!(sc::_QrScratch; sync::Bool = false)::Nothing
    if sync
        _sync_context!(sc.ctx) || return nothing
    end
    _free_pinned_buf!(sc.h_stats)
    if _cuda_ctx_isvalid(sc.ctx)
        _with_valid_ctx(sc.ctx) do
            empty!(sc.buf_alloc)
            !isempty(sc.buf_alloc.buffer) && _safe_unsafe_free!(sc.buf_alloc.buffer)
        end
    end
    return nothing
end

function _checkout_qr_scratch(::Type{M})::_QrScratch{M} where {M}
    ctx = _cuda_ctx()
    ctx_id = _gemm_ctx_id(ctx)
    stream_id = _gemm_stream_id()
    key = (ctx_id, stream_id, M)
    sc = @lock _QR_LOCK begin
        stack = get(_QR_POOL, key, nothing)
        picked = nothing
        if !isnothing(stack)
            while !isempty(stack)
                cand = pop!(stack)::_QrScratch{M}
                if _cuda_ctx_isvalid(cand.ctx)
                    picked = cand
                    break
                end
            end
            isempty(stack) && delete!(_QR_POOL, key)
        end
        picked
    end
    if sc !== nothing
        sc.h_stats.freed && (sc.h_stats = _alloc_pinned_buf(Float64, _CHOL_STATS_LEN))
        return sc
    end
    return _QrScratch{M}(
        ctx, ctx_id, stream_id,
        TensorOperations.CUDABufferAllocator(; memory = M),
        _alloc_pinned_buf(Float64, _CHOL_STATS_LEN),
    )
end

function _checkin_qr_scratch!(sc::_QrScratch{M})::Nothing where {M}
    empty!(sc.buf_alloc)
    capturing = _is_gemm_capturing()
    if !_cuda_ctx_isvalid(sc.ctx) || _cuda_ctx_id() != sc.ctx_id || _gemm_stream_id() != sc.stream_id
        capturing && return nothing
        _free_qr_scratch!(sc; sync = true)
        return nothing
    end
    key = (sc.ctx_id, sc.stream_id, M)
    evicted = Any[]
    stored = @lock _QR_LOCK begin
        stack = get(_QR_POOL, key, nothing)
        if !isnothing(stack) && length(stack) >= _QR_POOL_MAX_PER_KEY
            false
        else
            total = sum(length, values(_QR_POOL); init = 0)
            if !capturing
                while total >= _QR_POOL_MAX_TOTAL
                    victim_key = nothing
                    for (k, st) in _QR_POOL
                        isempty(st) && continue
                        if k != key
                            victim_key = k
                            break
                        elseif isnothing(victim_key)
                            victim_key = k
                        end
                    end
                    isnothing(victim_key) && break
                    vst = _QR_POOL[victim_key]
                    push!(evicted, popfirst!(vst))
                    isempty(vst) && delete!(_QR_POOL, victim_key)
                    total -= 1
                end
            end
            dst = get!(_QR_POOL, key) do
                Any[]
            end
            if length(dst) < _QR_POOL_MAX_PER_KEY && (capturing || total < _QR_POOL_MAX_TOTAL)
                push!(dst, sc)
                true
            else
                false
            end
        end
    end
    if !capturing
        for ev in evicted
            _free_qr_scratch!(ev::_QrScratch; sync = true)
        end
        stored || _free_qr_scratch!(sc; sync = true)
    end
    return nothing
end

function _reclaim_qr_scratch!()::Nothing
    CUDA.functional() && _is_gemm_capturing() && return nothing
    entries = @lock _QR_LOCK begin
        out = Tuple{Tuple{UInt, UInt64, DataType}, Any}[]
        for (k, stack) in _QR_POOL
            for sc in stack
                push!(out, (k, sc))
            end
        end
        empty!(_QR_POOL)
        out
    end
    isempty(entries) && return nothing
    ctxs = CUDA.CuContext[]
    for (_, sc) in entries
        ctx = (sc::_QrScratch).ctx
        CUDA.CUDACore.isvalid(ctx) && !any(c -> c == ctx, ctxs) && push!(ctxs, ctx)
    end
    synced = CUDA.CuContext[]
    for ctx in ctxs
        _sync_context!(ctx) && push!(synced, ctx)
    end
    for (k, item) in entries
        sc = item::_QrScratch
        if !CUDA.CUDACore.isvalid(sc.ctx) || any(c -> c == sc.ctx, synced)
            _free_qr_scratch!(sc)
        else
            @lock _QR_LOCK push!(get!(_QR_POOL, k, Any[]), sc)
        end
    end
    return nothing
end

# Triangular-cast & fused Cholesky status/condition kernels (zero scalar indexing;
# `_tri_zero_kernel!` and `_tri_inplace!` live in `mpskit_gpu_kernels.jl`).
function _tri_cast_kernel!(dst, src, m::Int32, n::Int32, ::Val{UPPER}) where {UPPER}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > m * n && return nothing
    i, j = (idx - Int32(1)) % m + Int32(1), (idx - Int32(1)) ÷ m + Int32(1)
    @inbounds dst[i, j] = (UPPER ? (i > j) : (i < j)) ? zero(eltype(dst)) : convert(eltype(dst), src[i, j])
    return nothing
end

function _chol_check_kernel!(stats, G, info_buf, k::Int32, ::Val{UPPER}) where {UPPER}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    kn = Int(k)
    sh_min = CuStaticSharedArray(Float64, 256)
    sh_max = CuStaticSharedArray(Float64, 256)
    sh_diag = CuStaticSharedArray(Float64, 256)
    sh_off = CuStaticSharedArray(Float64, 256)
    sh_ok = CuStaticSharedArray(Int32, 256)
    info_ok = @inbounds (info_buf[1] == Cint(0))
    local_min = Inf
    local_max = 0.0
    local_diag = 0.0
    local_off = 0.0
    local_ok = info_ok ? Int32(1) : Int32(0)
    if info_ok
        idx = tid
        while idx <= kn
            @inbounds v = Float64(real(G[idx, idx]))
            if !(isfinite(v) && v > 0.0)
                local_ok = Int32(0)
            else
                v < local_min && (local_min = v)
                v > local_max && (local_max = v)
                local_diag += v * v
            end
            idx += bdim
        end
        if Int64(k) * Int64(k) <= Int64(typemax(Int32)) - Int64(bdim)
            tot32 = k * k
            p32 = Int32(tid - 1)
            bdim32 = Int32(bdim)
            while p32 < tot32
                j = (p32 ÷ k) + Int32(1)
                i = (p32 % k) + Int32(1)
                if (UPPER ? (i < j) : (i > j))
                    @inbounds val = G[i, j]
                    vr = Float64(real(val))
                    vi = Float64(imag(val))
                    a2 = vr * vr + vi * vi
                    if !isfinite(a2)
                        local_ok = Int32(0)
                    else
                        local_off += a2
                    end
                end
                p32 += bdim32
            end
        else
            tot = kn * kn
            p = tid - 1
            while p < tot
                j = (p ÷ kn) + 1
                i = (p % kn) + 1
                if (UPPER ? (i < j) : (i > j))
                    @inbounds val = G[i, j]
                    vr = Float64(real(val))
                    vi = Float64(imag(val))
                    a2 = vr * vr + vi * vi
                    if !isfinite(a2)
                        local_ok = Int32(0)
                    else
                        local_off += a2
                    end
                end
                p += bdim
            end
        end
    end
    @inbounds sh_min[tid] = local_min
    @inbounds sh_max[tid] = local_max
    @inbounds sh_diag[tid] = local_diag
    @inbounds sh_off[tid] = local_off
    @inbounds sh_ok[tid] = local_ok
    sync_threads()
    s = 128
    while s >= 1
        if tid <= s
            @inbounds begin
                a = sh_min[tid]; b = sh_min[tid + s]
                sh_min[tid] = b < a ? b : a
                c = sh_max[tid]; d = sh_max[tid + s]
                sh_max[tid] = d > c ? d : c
                sh_diag[tid] += sh_diag[tid + s]
                sh_off[tid] += sh_off[tid + s]
                sh_ok[tid] = sh_ok[tid] & sh_ok[tid + s]
            end
        end
        sync_threads()
        s >>= 1
    end
    if tid == 1
        @inbounds begin
            frob = sqrt(sh_diag[1] + sh_off[1])
            off = sqrt(sh_off[1])
            ok = (sh_ok[1] == Int32(1)) && isfinite(frob) && isfinite(off)
            stats[1] = ok ? 1.0 : 0.0
            stats[2] = sh_min[1]
            stats[3] = sh_max[1]
            stats[4] = frob
            stats[5] = off
        end
    end
    return nothing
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
    sc_ref = nothing
    try
        sc = _get_host_scratch_locked(T); sc_ref = sc; n1, n2 = length(out1.data), length(out2.data)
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
        try
            did_h2d && CUDA.synchronize(CUDA.stream())
            sc_ref !== nothing && _trim_host_scratch_idle_locked!(sc_ref)
        finally
            unlock(_HOST_LOCK)
        end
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
    sc_ref = nothing
    try
        max_in > 0 && @cuda threads = 256 blocks = (cld(max_in, 256), nb_s) _pack_blocks_kernel!(
            d_pin, t.data, view(d_meta, 1:nb_s), view(d_meta, nb_s + 1:2nb_s), view(d_meta, 2nb_s + 1:3nb_s))
        sc = _get_host_scratch_locked(T); sc_ref = sc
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
        try
            did_h2d && CUDA.synchronize(CUDA.stream())
            sc_ref !== nothing && _trim_host_scratch_idle_locked!(sc_ref)
        finally
            unlock(_HOST_LOCK); CUDA.unsafe_free!(d_pout); CUDA.unsafe_free!(d_pin); CUDA.unsafe_free!(d_meta)
        end
    end
    return out1, out2
end

function _gpu_cholqr_block_f64!(
        F1::StridedCuMatrix{T}, F2::StridedCuMatrix{T}, A::StridedCuMatrix{T},
        sc::_QrScratch, ::Val{IS_LQ},
    )::Bool where {T, IS_LQ}
    m, n = size(A); k = IS_LQ ? m : n
    (IS_LQ ? (m <= n) : (m >= n)) || return false
    k == 0 && return true
    T64 = _promote_f64_type(T)
    uplo = IS_LQ ? 'L' : 'U'
    side = IS_LQ ? 'L' : 'R'
    need_bytes = _aligned_qr_bytes(m * n * sizeof(T64)) +
        3 * _aligned_qr_bytes(k * k * sizeof(T64)) +
        _aligned_qr_bytes(sizeof(Cint)) +
        _aligned_qr_bytes(_CHOL_STATS_LEN * sizeof(Float64))
    _ensure_qr_alloc_bytes!(sc.buf_alloc, need_bytes)
    Q64 = TensorOperations.tensoralloc(CuMatrix{T64}, (m, n), Val(true), sc.buf_alloc)
    G64 = TensorOperations.tensoralloc(CuMatrix{T64}, (k, k), Val(true), sc.buf_alloc)
    info_d = TensorOperations.tensoralloc(CUDA.CuVector{Cint}, (1,), Val(true), sc.buf_alloc)
    d_stats = TensorOperations.tensoralloc(CUDA.CuVector{Float64}, (_CHOL_STATS_LEN,), Val(true), sc.buf_alloc)
    sc.h_stats.freed && (sc.h_stats = _alloc_pinned_buf(Float64, _CHOL_STATS_LEN))
    h_stats = sc.h_stats.data
    try
        @cuda threads = 256 blocks = cld(m * n, 256) _cast_mat_kernel!(Q64, A, Int32(m), Int32(n))
        IS_LQ ? mul!(G64, Q64, Q64') : mul!(G64, Q64', Q64)
        _potrf_noallow!(uplo, G64, info_d)
        @cuda threads = 256 blocks = 1 _chol_check_kernel!(d_stats, G64, info_d, Int32(k), Val(!IS_LQ))
        copyto!(h_stats, 1, d_stats, 1, _CHOL_STATS_LEN)
        @inbounds ok1 = (h_stats[1] == 1.0)
        ok1 || return false
        @inbounds dmin, frob, off = h_stats[2], h_stats[4], h_stats[5]
        ratio = frob > 0.0 ? (dmin / frob) : 0.0
        ratio >= 1.0e-7 || return false
        cuBLAS.trsm!(side, uplo, 'N', 'N', one(T64), G64, Q64)
        if ratio >= 1.0e-3 && off < 0.5 * dmin
            # Strictly diagonally dominant & well-conditioned: σ_min(R) > 0.5*dmin, κ(R) < 2/ratio ≤ 2e3
            # ⇒ 1-pass CholeskyQR in Float64 has ‖QᵀQ - I‖ ≲ 10⁻⁹ ≪ ε₃₂
            if IS_LQ
                @cuda threads = 256 blocks = cld(m * n, 256) _cast_mat_kernel!(F2, Q64, Int32(m), Int32(n))
                @cuda threads = 256 blocks = cld(k * k, 256) _tri_cast_kernel!(F1, G64, Int32(k), Int32(k), Val(false))
            else
                @cuda threads = 256 blocks = cld(m * n, 256) _cast_mat_kernel!(F1, Q64, Int32(m), Int32(n))
                @cuda threads = 256 blocks = cld(k * k, 256) _tri_cast_kernel!(F2, G64, Int32(k), Int32(k), Val(true))
            end
            return true
        end
        P1_64 = TensorOperations.tensoralloc(CuMatrix{T64}, (k, k), Val(true), sc.buf_alloc)
        P2_64 = TensorOperations.tensoralloc(CuMatrix{T64}, (k, k), Val(true), sc.buf_alloc)
        try
            @cuda threads = 256 blocks = cld(k * k, 256) _tri_cast_kernel!(P1_64, G64, Int32(k), Int32(k), Val(!IS_LQ))
            IS_LQ ? mul!(G64, Q64, Q64') : mul!(G64, Q64', Q64)
            _potrf_noallow!(uplo, G64, info_d)
            @cuda threads = 256 blocks = 1 _chol_check_kernel!(d_stats, G64, info_d, Int32(k), Val(!IS_LQ))
            copyto!(h_stats, 1, d_stats, 1, _CHOL_STATS_LEN)
            @inbounds ok2 = (h_stats[1] == 1.0)
            @inbounds dmin2, dmax2, off2 = h_stats[2], h_stats[3], h_stats[5]
            (ok2 && dmin2 >= 0.5 && dmax2 <= 2.0 && off2 < min(0.5, 0.5 * dmin2)) || return false
            cuBLAS.trsm!(side, uplo, 'N', 'N', one(T64), G64, Q64)
            _tri_inplace!(G64, Val(!IS_LQ))
            if IS_LQ
                mul!(P2_64, P1_64, G64)
                @cuda threads = 256 blocks = cld(m * n, 256) _cast_mat_kernel!(F2, Q64, Int32(m), Int32(n))
                @cuda threads = 256 blocks = cld(k * k, 256) _tri_cast_kernel!(F1, P2_64, Int32(k), Int32(k), Val(false))
            else
                mul!(P2_64, G64, P1_64)
                @cuda threads = 256 blocks = cld(m * n, 256) _cast_mat_kernel!(F1, Q64, Int32(m), Int32(n))
                @cuda threads = 256 blocks = cld(k * k, 256) _tri_cast_kernel!(F2, P2_64, Int32(k), Int32(k), Val(true))
            end
            return true
        finally
            TensorOperations.tensorfree!(P2_64, sc.buf_alloc)
            TensorOperations.tensorfree!(P1_64, sc.buf_alloc)
        end
    finally
        TensorOperations.tensorfree!(d_stats, sc.buf_alloc)
        TensorOperations.tensorfree!(info_d, sc.buf_alloc)
        TensorOperations.tensorfree!(G64, sc.buf_alloc)
        TensorOperations.tensorfree!(Q64, sc.buf_alloc)
        empty!(sc.buf_alloc)
    end
end

function _gpu_cholqr_block_native!(
        F1::StridedCuMatrix{T}, F2::StridedCuMatrix{T}, A::StridedCuMatrix{T},
        sc::_QrScratch, cond_tol::Float64, skip_pass2_tol::Float64, ::Val{IS_LQ},
    )::Bool where {T, IS_LQ}
    m, n = size(A); k = IS_LQ ? m : n
    (IS_LQ ? (m <= n) : (m >= n)) || return false
    k == 0 && return true
    uplo = IS_LQ ? 'L' : 'U'
    side = IS_LQ ? 'L' : 'R'
    need_bytes = 3 * _aligned_qr_bytes(k * k * sizeof(T)) +
        _aligned_qr_bytes(sizeof(Cint)) +
        _aligned_qr_bytes(_CHOL_STATS_LEN * sizeof(Float64))
    _ensure_qr_alloc_bytes!(sc.buf_alloc, need_bytes)
    G = TensorOperations.tensoralloc(CuMatrix{T}, (k, k), Val(true), sc.buf_alloc)
    info_d = TensorOperations.tensoralloc(CUDA.CuVector{Cint}, (1,), Val(true), sc.buf_alloc)
    d_stats = TensorOperations.tensoralloc(CUDA.CuVector{Float64}, (_CHOL_STATS_LEN,), Val(true), sc.buf_alloc)
    sc.h_stats.freed && (sc.h_stats = _alloc_pinned_buf(Float64, _CHOL_STATS_LEN))
    h_stats = sc.h_stats.data
    try
        Q = IS_LQ ? F2 : F1
        copyto!(Q, A)
        IS_LQ ? mul!(G, Q, Q') : mul!(G, Q', Q)
        _potrf_noallow!(uplo, G, info_d)
        @cuda threads = 256 blocks = 1 _chol_check_kernel!(d_stats, G, info_d, Int32(k), Val(!IS_LQ))
        copyto!(h_stats, 1, d_stats, 1, _CHOL_STATS_LEN)
        @inbounds ok1 = (h_stats[1] == 1.0)
        ok1 || return false
        @inbounds dmin, dmax, frob, off = h_stats[2], h_stats[3], h_stats[4], h_stats[5]
        ratio = frob > 0.0 ? (dmin / frob) : 0.0
        ratio >= cond_tol || return false
        cuBLAS.trsm!(side, uplo, 'N', 'N', one(T), G, Q)
        diag_ratio = dmax > 0.0 ? (dmin / dmax) : 0.0
        if diag_ratio >= skip_pass2_tol && off < 0.1 * dmin && dmin >= 1.0e-150
            # Nearly-diagonal-isometric block: κ(R) < 1.1 / (0.9 * skip_pass2_tol) ≲ 1.53 ⇒ 1-pass exact
            R_out = IS_LQ ? F1 : F2
            @cuda threads = 256 blocks = cld(k * k, 256) _tri_cast_kernel!(R_out, G, Int32(k), Int32(k), Val(!IS_LQ))
            return true
        end
        P1 = TensorOperations.tensoralloc(CuMatrix{T}, (k, k), Val(true), sc.buf_alloc)
        P2 = TensorOperations.tensoralloc(CuMatrix{T}, (k, k), Val(true), sc.buf_alloc)
        try
            @cuda threads = 256 blocks = cld(k * k, 256) _tri_cast_kernel!(P1, G, Int32(k), Int32(k), Val(!IS_LQ))
            IS_LQ ? mul!(G, Q, Q') : mul!(G, Q', Q)
            _potrf_noallow!(uplo, G, info_d)
            @cuda threads = 256 blocks = 1 _chol_check_kernel!(d_stats, G, info_d, Int32(k), Val(!IS_LQ))
            copyto!(h_stats, 1, d_stats, 1, _CHOL_STATS_LEN)
            @inbounds ok2 = (h_stats[1] == 1.0)
            @inbounds dmin2, dmax2, off2 = h_stats[2], h_stats[3], h_stats[5]
            (ok2 && dmin2 >= 0.5 && dmax2 <= 2.0 && off2 < min(0.5, 0.5 * dmin2)) || return false
            @cuda threads = 256 blocks = cld(k * k, 256) _tri_cast_kernel!(P2, G, Int32(k), Int32(k), Val(!IS_LQ))
            cuBLAS.trsm!(side, uplo, 'N', 'N', one(T), P2, Q)
            IS_LQ ? (mul!(F1, P1, P2); _tri_inplace!(F1, Val(false))) : (mul!(F2, P2, P1); _tri_inplace!(F2, Val(true)))
            return true
        finally
            TensorOperations.tensorfree!(P2, sc.buf_alloc)
            TensorOperations.tensorfree!(P1, sc.buf_alloc)
        end
    finally
        TensorOperations.tensorfree!(d_stats, sc.buf_alloc)
        TensorOperations.tensorfree!(info_d, sc.buf_alloc)
        TensorOperations.tensorfree!(G, sc.buf_alloc)
        empty!(sc.buf_alloc)
    end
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
    eff_cpu_max_dim = (alg.cpu_max_dim > 0 && length(descs) >= 2 && total_elems <= alg.cpu_total_max) ?
        max(alg.cpu_max_dim, 128) : alg.cpu_max_dim
    if total_elems <= alg.cpu_total_max && all(d -> d.minmn <= eff_cpu_max_dim, descs)
        return _cpu_hybrid_orth_work!(t, F1, F2, sectors, descs, total_elems, alg.positive, Val(IS_LQ), Tw)
    end
    small_idxs, large_idxs = Int[], Int[]; small_elems = 0
    for d in descs
        (d.minmn <= eff_cpu_max_dim && small_elems + d.len <= alg.cpu_total_max) ? (push!(small_idxs, d.idx); small_elems += d.len) : push!(large_idxs, d.idx)
    end
    !isempty(small_idxs) && _cpu_hybrid_orth_subset!(t, F1, F2, sectors, descs, small_idxs, small_elems, alg.positive, Val(IS_LQ), Tw)
    isempty(large_idxs) && return F1, F2
    need_chol = alg.use_cholesky_qr2 && any(i -> let d = descs[i]; IS_LQ ? d.m <= d.n : d.m >= d.n; end, large_idxs)
    if !need_chol
        for i in large_idxs
            c = sectors[i]
            TensorKit._with_blockviews(c, (), F1, F2, t) do _, (F1_c, F2_c, A_c)
                _fallback_orth_block!(F1_c, F2_c, A_c, alg, Val(IS_LQ))
            end
        end
        return F1, F2
    end
    dev_id = _gemm_device_id(t.data)
    input_aliased = out !== nothing && (IS_LQ ? F2.data : F1.data) === t.data
    prefer_f32_chol = !input_aliased && _gpu_prefer_f32_first_qr(alg, real(T), dev_id)
    use_f64_chol = alg.promote_f64 && real(T) === Float32 && !prefer_f32_chol
    cond_tol = real(T) === Float32 ? 1.0e-3 : 1.0e-7
    skip_pass2_tol = real(T) === Float64 ? 0.8 : Inf
    qr_sc = _checkout_qr_scratch(_memory_type(t.data))
    try
        for i in large_idxs
            c = sectors[i]
            TensorKit._with_blockviews(c, (), t, F1, F2) do _, (A_c, F1_c, F2_c)
                ok = if use_f64_chol
                    _gpu_cholqr_block_f64!(F1_c, F2_c, A_c, qr_sc, Val(IS_LQ))
                elseif prefer_f32_chol
                    _gpu_cholqr_block_native!(F1_c, F2_c, A_c, qr_sc, cond_tol, skip_pass2_tol, Val(IS_LQ)) ||
                        _gpu_cholqr_block_f64!(F1_c, F2_c, A_c, qr_sc, Val(IS_LQ))
                else
                    _gpu_cholqr_block_native!(F1_c, F2_c, A_c, qr_sc, cond_tol, skip_pass2_tol, Val(IS_LQ))
                end
                ok || _fallback_orth_block!(F1_c, F2_c, A_c, alg, Val(IS_LQ))
            end
        end
    finally
        _checkin_qr_scratch!(qr_sc)
    end
    return F1, F2
end

_MAK.qr_compact!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, out, alg::TieredGPUQR) where {T <: LinearAlgebra.BlasFloat, S, N₁, N₂} =
    _tiered_orth_impl!(t, out, alg, Val(false))
_MAK.lq_compact!(t::TensorMap{T, S, N₁, N₂, <:CuVector{T}}, out, alg::TieredGPUQR) where {T <: LinearAlgebra.BlasFloat, S, N₁, N₂} =
    _tiered_orth_impl!(t, out, alg, Val(true))
