# -----------------------------------------------------------------------------
# H2D / D2H Staging Throughput Counters (Cumulative, Monotonic for MEMLOG)
# -----------------------------------------------------------------------------

const _HOST_ENV_H2D_BYTES = Threads.Atomic{Int64}(Int64(0))
const _HOST_ENV_H2D_NS = Threads.Atomic{Int64}(Int64(0))
const _HOST_ENV_H2D_CALLS = Threads.Atomic{Int64}(Int64(0))
const _HOST_ENV_H2D_DIRECT_BYTES = Threads.Atomic{Int64}(Int64(0))
const _HOST_ENV_D2H_BYTES = Threads.Atomic{Int64}(Int64(0))
const _HOST_ENV_D2H_NS = Threads.Atomic{Int64}(Int64(0))
const _HOST_ENV_D2H_CALLS = Threads.Atomic{Int64}(Int64(0))
const _HOST_ENV_D2H_DIRECT_BYTES = Threads.Atomic{Int64}(Int64(0))

@inline function _record_host_env_h2d!(nbytes::Int, dt_ns::UInt64, direct_bytes::Int)::Nothing
    nbytes > 0 || return nothing
    Threads.atomic_add!(_HOST_ENV_H2D_BYTES, Int64(nbytes))
    Threads.atomic_add!(_HOST_ENV_H2D_NS, Int64(dt_ns))
    Threads.atomic_add!(_HOST_ENV_H2D_CALLS, Int64(1))
    direct_bytes > 0 && Threads.atomic_add!(_HOST_ENV_H2D_DIRECT_BYTES, Int64(direct_bytes))
    return nothing
end

@inline function _record_host_env_d2h!(nbytes::Int, dt_ns::UInt64, direct_bytes::Int)::Nothing
    nbytes > 0 || return nothing
    Threads.atomic_add!(_HOST_ENV_D2H_BYTES, Int64(nbytes))
    Threads.atomic_add!(_HOST_ENV_D2H_NS, Int64(dt_ns))
    Threads.atomic_add!(_HOST_ENV_D2H_CALLS, Int64(1))
    direct_bytes > 0 && Threads.atomic_add!(_HOST_ENV_D2H_DIRECT_BYTES, Int64(direct_bytes))
    return nothing
end

function _host_env_stage_stats()
    return (;
        h2d_bytes = _HOST_ENV_H2D_BYTES[],
        h2d_ns = _HOST_ENV_H2D_NS[],
        h2d_calls = _HOST_ENV_H2D_CALLS[],
        h2d_direct_bytes = _HOST_ENV_H2D_DIRECT_BYTES[],
        d2h_bytes = _HOST_ENV_D2H_BYTES[],
        d2h_ns = _HOST_ENV_D2H_NS[],
        d2h_calls = _HOST_ENV_D2H_CALLS[],
        d2h_direct_bytes = _HOST_ENV_D2H_DIRECT_BYTES[],
    )
end

function _reset_host_env_stage_stats!()::Nothing
    _HOST_ENV_H2D_BYTES[] = Int64(0)
    _HOST_ENV_H2D_NS[] = Int64(0)
    _HOST_ENV_H2D_CALLS[] = Int64(0)
    _HOST_ENV_H2D_DIRECT_BYTES[] = Int64(0)
    _HOST_ENV_D2H_BYTES[] = Int64(0)
    _HOST_ENV_D2H_NS[] = Int64(0)
    _HOST_ENV_D2H_CALLS[] = Int64(0)
    _HOST_ENV_D2H_DIRECT_BYTES[] = Int64(0)
    return nothing
end

# Multithreaded host memcpy into/out of pinned staging buffers (zero `Core.Box`, 64B-aligned slices).
@inline function _mt_memcpy_chunk!(dst::Ptr{UInt8}, src::Ptr{UInt8}, len::Int)::Nothing
    unsafe_copyto!(dst, src, len)
    return nothing
end

function _mt_memcpy!(dst::Ptr{UInt8}, src::Ptr{UInt8}, len::Int, ntasks::Int)::Nothing
    if ntasks <= 1 || len < 2 * _HOST_ENV_MT_MIN_CHUNK_BYTES
        unsafe_copyto!(dst, src, len)
        return nothing
    end
    nt = min(ntasks, fld(len, _HOST_ENV_MT_MIN_CHUNK_BYTES))
    if nt <= 1
        unsafe_copyto!(dst, src, len)
        return nothing
    end
    chunk = (cld(len, nt) + 63) & ~63
    @sync begin
        off = 0
        t = 1
        while off < len
            l = min(chunk, len - off)
            next_off = off + l
            if next_off >= len || t >= nt
                _mt_memcpy_chunk!(dst + off, src + off, len - off)
                break
            else
                d_p = dst + off
                s_p = src + off
                Threads.@spawn _mt_memcpy_chunk!(d_p, s_p, l)
            end
            off = next_off
            t += 1
        end
    end
    return nothing
end

@inline function _is_host_env_capturing()::Bool
    st = CUDA.stream()
    CUDA.is_capturing(st) && return true
    ds = CUDA.default_stream()
    return st != ds && CUDA.is_capturing(ds)
end

@inline _is_host_env_alloc_err(err)::Bool =
    err isa CUDA.CuError || err isa CUDA.OutOfGPUMemoryError || err isa OutOfMemoryError

const _HOST_ENV_COPY_STREAM_LOCK = ReentrantLock()
# Intentionally kept alive across `reclaim_gpu_caches!` (matching `_CAPTURE_STREAM_POOL`) so
# CUDA.jl finalizers never target a destroyed stream.
const _HOST_ENV_COPY_STREAMS = Dict{UInt, Tuple{CUDA.CuContext, CUDA.CuStream}}()

function _peek_host_env_copy_stream(ctx_id::UInt)::Union{Nothing, CUDA.CuStream}
    return @lock _HOST_ENV_COPY_STREAM_LOCK begin
        entry = get(_HOST_ENV_COPY_STREAMS, ctx_id, nothing)
        if !isnothing(entry) && _cuda_ctx_isvalid(entry[1]) && _cu_stream_isvalid(entry[2])
            entry[2]
        else
            nothing
        end
    end
end

function _get_host_env_copy_stream(ctx::CUDA.CuContext, ctx_id::UInt)::CUDA.CuStream
    return @lock _HOST_ENV_COPY_STREAM_LOCK begin
        entry = get(_HOST_ENV_COPY_STREAMS, ctx_id, nothing)
        if !isnothing(entry) && entry[1] == ctx &&
                _cuda_ctx_isvalid(entry[1]) && _cu_stream_isvalid(entry[2])
            return entry[2]
        end
        filter!(
            p -> _cuda_ctx_isvalid(p.second[1]) && _cu_stream_isvalid(p.second[2]),
            _HOST_ENV_COPY_STREAMS,
        )
        s = _cuda_ctx() == ctx ?
            CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING) :
            CUDA.context!(() -> CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING), ctx)
        _HOST_ENV_COPY_STREAMS[ctx_id] = (ctx, s)
        return s
    end
end

function _sync_host_env_copy_stream!(ctx::CUDA.CuContext)::Bool
    (CUDA.functional() && _cuda_ctx_isvalid(ctx)) || return false
    _host_env_sync_forced_fail(ctx) && return false
    cs = _peek_host_env_copy_stream(_gemm_ctx_id(ctx))
    isnothing(cs) && return true
    res = _with_valid_ctx(ctx) do
        CUDA.is_capturing() && return false
        _cu_stream_isvalid(cs) || return true
        CUDA.synchronize(cs)
        return true
    end
    return res === true
end

function _try_alloc_pinned_u8(nbytes::Int)::Union{Nothing, _PinnedHostBuf{UInt8}}
    nbytes > 0 || return nothing
    return try
        _alloc_pinned_buf(UInt8, nbytes)
    catch err
        err isa InterruptException && rethrow()
        _is_host_env_alloc_err(err) ? nothing : rethrow()
    end
end

@inline function _tensor_stage_nbytes(t::TensorMap)::Int
    d = t.data
    T = eltype(d)
    (d isa Vector{T} && isbitstype(T) && _cu_aligned_sizeof(T) == sizeof(T)) || return -1
    return length(d) * sizeof(T)
end
@inline function _tensor_stage_nbytes(t::BlockTensorMap)::Int
    total = 0
    for b in parent(t)
        nb = _tensor_stage_nbytes(b)
        nb < 0 && return -1
        total += nb
    end
    return total
end
@inline _tensor_stage_nbytes(_) = -1

@inline function _can_stage_pair(dst::TensorMap{T}, src::TensorMap{T}) where {T}
    return dst.data isa CuVector{T} && src.data isa Vector{T} &&
        length(dst.data) == length(src.data) &&
        isbitstype(T) && _cu_aligned_sizeof(T) == sizeof(T)
end
@inline function _can_stage_pair(
        dst::BlockTensorMap{<:TensorMap{T}, T}, src::BlockTensorMap{<:TensorMap{T}, T}
    ) where {T}
    dp, sp = parent(dst), parent(src)
    size(dp) == size(sp) || return false
    @inbounds for i in eachindex(dp, sp)
        _can_stage_pair(dp[i], sp[i]) || return false
    end
    return true
end
@inline _can_stage_pair(_, _) = false

function _pack_host_bytes!(pinned::Vector{UInt8}, off::Int, src::TensorMap{T}, ntasks::Int = 1)::Int where {T}
    sd = src.data
    nb = length(sd) * sizeof(T)
    nb == 0 && return off
    GC.@preserve pinned sd begin
        _mt_memcpy!(pointer(pinned, off), reinterpret(Ptr{UInt8}, pointer(sd)), nb, ntasks)
    end
    return off + nb
end
function _pack_host_bytes!(pinned::Vector{UInt8}, off::Int, src::BlockTensorMap, ntasks::Int = 1)::Int
    sp = parent(src)
    @inbounds for i in eachindex(sp)
        off = _pack_host_bytes!(pinned, off, sp[i], ntasks)
    end
    return off
end

function _unpack_host_bytes!(dst::TensorMap{T}, pinned::Vector{UInt8}, off::Int, ntasks::Int = 1)::Int where {T}
    dd = dst.data
    nb = length(dd) * sizeof(T)
    nb == 0 && return off
    GC.@preserve dst dd pinned begin
        _mt_memcpy!(reinterpret(Ptr{UInt8}, pointer(dd)), pointer(pinned, off), nb, ntasks)
    end
    return off + nb
end
function _unpack_host_bytes!(dst::BlockTensorMap, pinned::Vector{UInt8}, off::Int, ntasks::Int = 1)::Int
    dp = parent(dst)
    @inbounds for i in eachindex(dp)
        off = _unpack_host_bytes!(dp[i], pinned, off, ntasks)
    end
    return off
end

function _dma_h2d_bytes!(
        dst::TensorMap{T}, pinned::_PinnedHostBuf{UInt8}, off::Int, st::CUDA.CuStream, async::Bool
    )::Int where {T}
    dd = dst.data
    nb = length(dd) * sizeof(T)
    nb == 0 && return off
    pdata = pinned.data
    GC.@preserve pinned pdata dd begin
        unsafe_copyto!(
            convert(CuPtr{UInt8}, pointer(dd)),
            pointer(pdata, off),
            nb;
            stream = st,
            async,
        )
    end
    return off + nb
end
function _dma_h2d_bytes!(
        dst::BlockTensorMap, pinned::_PinnedHostBuf{UInt8}, off::Int, st::CUDA.CuStream, async::Bool
    )::Int
    dp = parent(dst)
    @inbounds for i in eachindex(dp)
        off = _dma_h2d_bytes!(dp[i], pinned, off, st, true)
    end
    async || CUDA.synchronize(st)
    return off
end

function _dma_d2h_bytes!(
        pinned::_PinnedHostBuf{UInt8}, off::Int, src::TensorMap{T}, st::CUDA.CuStream, async::Bool
    )::Int where {T}
    sd = src.data
    nb = length(sd) * sizeof(T)
    nb == 0 && return off
    pdata = pinned.data
    GC.@preserve pinned pdata sd begin
        unsafe_copyto!(
            pointer(pdata, off),
            convert(CuPtr{UInt8}, pointer(sd)),
            nb;
            stream = st,
            async,
        )
    end
    return off + nb
end
function _dma_d2h_bytes!(
        pinned::_PinnedHostBuf{UInt8}, off::Int, src::BlockTensorMap, st::CUDA.CuStream, async::Bool
    )::Int
    sp = parent(src)
    @inbounds for i in eachindex(sp)
        off = _dma_d2h_bytes!(pinned, off, sp[i], st, true)
    end
    async || CUDA.synchronize(st)
    return off
end

@inline _slot_isassigned(slots::MPSKit.PeriodicVector, k::Int)::Bool =
    isassigned(parent(slots), k)
@inline _slot_isassigned(slots::AbstractVector, k::Int)::Bool = isassigned(slots, k)

@inline function _compute_prefetch_key(slots, k::Int, prev_key::Int)::Int
    n = length(slots)
    (n > 2 && prev_key > 0) || return 0
    stride = k - prev_key
    if slots isa MPSKit.PeriodicVector
        if stride == 1 || stride == -(n - 1)
            return mod1(k + 1, n)
        elseif stride == -1 || stride == (n - 1)
            return mod1(k - 1, n)
        end
        return 0
    else
        (stride == 1 || stride == -1) || return 0
        next_k = k + stride
        return (1 <= next_k <= n) ? next_k : 0
    end
end

function _ensure_sync_pinned_locked!(cache::_DevSlotCache, need_bytes::Int)::Union{Nothing, _PinnedHostBuf{UInt8}}
    cache.cleared && return nothing
    sp = cache.sync_pinned
    if isnothing(sp) || sp.freed || sp.ctx != cache.ctx || length(sp.data) < need_bytes
        if !isnothing(sp)
            _free_pinned_buf!(sp)
            cache.sync_pinned = nothing
        end
        sp = _try_alloc_pinned_u8(need_bytes)
        cache.sync_pinned = sp
        _sync_cache_staging_pinned_bytes_locked!(cache)
    end
    return sp
end

@inline function _pipeline_sub_bytes(chunk_bytes::Int, ntasks::Int)::Int
    half = div(chunk_bytes, 2)
    cap = ntasks <= 1 ? _HOST_ENV_PIPELINE_CHUNK_MAX :
        clamp(ntasks * 1024 * 1024, _HOST_ENV_PIPELINE_CHUNK_MAX, _HOST_ENV_PIPELINE_CHUNK_MT_MAX)
    return min(half, cap)
end

function _chunked_h2d_bytes!(
        dst::TensorMap{T}, src::TensorMap{T}, sp::_PinnedHostBuf{UInt8}, chunk_bytes::Int,
        st::CUDA.CuStream,
        ev0::Union{Nothing, CUDA.CuEvent} = nothing,
        ev1::Union{Nothing, CUDA.CuEvent} = nothing,
        ntasks::Int = _host_env_staging_threads(length(src.data) * sizeof(T)),
    ) where {T}
    dd = dst.data
    sd = src.data
    nb = length(sd) * sizeof(T)
    nb == 0 && return dst
    pdata = sp.data
    sub = _pipeline_sub_bytes(chunk_bytes, ntasks)
    if sub >= 4096 && nb > sub
        # Double-buffered ping-pong inside `sp` so multithreaded CPU memcpy of chunk i+1
        # overlaps PCIe DMA of chunk i (and faults cold mmap pages in parallel across threads).
        e0 = isnothing(ev0) ? CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING) : ev0
        e1 = isnothing(ev1) ? CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING) : ev1
        in_flight0 = false
        in_flight1 = false
        GC.@preserve sp pdata dd sd begin
            dst_base = convert(CuPtr{UInt8}, pointer(dd))
            src_base = reinterpret(Ptr{UInt8}, pointer(sd))
            pin0 = pointer(pdata, 1)
            pin1 = pointer(pdata, sub + 1)
            off = 0
            slot = 0
            while off < nb
                len = min(sub, nb - off)
                if slot == 0
                    in_flight0 && CUDA.synchronize(e0)
                    _mt_memcpy!(pin0, src_base + off, len, ntasks)
                    unsafe_copyto!(dst_base + off, pin0, len; stream = st, async = true)
                    CUDA.record(e0, st)
                    in_flight0 = true
                    slot = 1
                else
                    in_flight1 && CUDA.synchronize(e1)
                    _mt_memcpy!(pin1, src_base + off, len, ntasks)
                    unsafe_copyto!(dst_base + off, pin1, len; stream = st, async = true)
                    CUDA.record(e1, st)
                    in_flight1 = true
                    slot = 0
                end
                off += len
            end
            in_flight0 && CUDA.synchronize(e0)
            in_flight1 && CUDA.synchronize(e1)
        end
        return dst
    end
    GC.@preserve sp pdata dd sd begin
        dst_base = convert(CuPtr{UInt8}, pointer(dd))
        src_base = reinterpret(Ptr{UInt8}, pointer(sd))
        pin_ptr = pointer(pdata, 1)
        off = 0
        while off < nb
            len = min(chunk_bytes, nb - off)
            _mt_memcpy!(pin_ptr, src_base + off, len, ntasks)
            unsafe_copyto!(dst_base + off, pin_ptr, len; stream = st, async = false)
            off += len
        end
    end
    return dst
end

function _chunked_h2d_bytes!(
        dst::BlockTensorMap, src::BlockTensorMap, sp::_PinnedHostBuf{UInt8}, chunk_bytes::Int,
        st::CUDA.CuStream,
        ev0::Union{Nothing, CUDA.CuEvent} = nothing,
        ev1::Union{Nothing, CUDA.CuEvent} = nothing,
        ntasks::Int = _host_env_staging_threads(max(_tensor_stage_nbytes(src), 0)),
    )
    dp, spb = parent(dst), parent(src)
    @inbounds for i in eachindex(dp, spb)
        _chunked_h2d_bytes!(dp[i], spb[i], sp, chunk_bytes, st, ev0, ev1, ntasks)
    end
    return dst
end

function _chunked_d2h_bytes!(
        dst::TensorMap{T}, src::TensorMap{T}, sp::_PinnedHostBuf{UInt8}, chunk_bytes::Int,
        st::CUDA.CuStream,
        ev0::Union{Nothing, CUDA.CuEvent} = nothing,
        ev1::Union{Nothing, CUDA.CuEvent} = nothing,
        ntasks::Int = _host_env_staging_threads(length(dst.data) * sizeof(T)),
    ) where {T}
    dd = dst.data
    sd = src.data
    nb = length(dd) * sizeof(T)
    nb == 0 && return dst
    pdata = sp.data
    sub = _pipeline_sub_bytes(chunk_bytes, ntasks)
    if sub >= 4096 && nb > sub
        # Double-buffered ping-pong inside `sp`: launch DMA for chunk i+1 before multithreaded CPU unpacking chunk i.
        e0 = isnothing(ev0) ? CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING) : ev0
        e1 = isnothing(ev1) ? CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING) : ev1
        GC.@preserve sp pdata dd sd begin
            dst_base = reinterpret(Ptr{UInt8}, pointer(dd))
            src_base = convert(CuPtr{UInt8}, pointer(sd))
            pin0 = pointer(pdata, 1)
            pin1 = pointer(pdata, sub + 1)
            off = 0
            len0 = min(sub, nb)
            unsafe_copyto!(pin0, src_base, len0; stream = st, async = true)
            CUDA.record(e0, st)
            cur_slot = 0
            cur_off = 0
            cur_len = len0
            off += len0
            while off < nb
                next_len = min(sub, nb - off)
                if cur_slot == 0
                    unsafe_copyto!(pin1, src_base + off, next_len; stream = st, async = true)
                    CUDA.record(e1, st)
                    CUDA.synchronize(e0)
                    _mt_memcpy!(dst_base + cur_off, pin0, cur_len, ntasks)
                    cur_slot = 1
                else
                    unsafe_copyto!(pin0, src_base + off, next_len; stream = st, async = true)
                    CUDA.record(e0, st)
                    CUDA.synchronize(e1)
                    _mt_memcpy!(dst_base + cur_off, pin1, cur_len, ntasks)
                    cur_slot = 0
                end
                cur_off = off
                cur_len = next_len
                off += next_len
            end
            if cur_slot == 0
                CUDA.synchronize(e0)
                _mt_memcpy!(dst_base + cur_off, pin0, cur_len, ntasks)
            else
                CUDA.synchronize(e1)
                _mt_memcpy!(dst_base + cur_off, pin1, cur_len, ntasks)
            end
        end
        return dst
    end
    GC.@preserve sp pdata dd sd begin
        dst_base = reinterpret(Ptr{UInt8}, pointer(dd))
        src_base = convert(CuPtr{UInt8}, pointer(sd))
        pin_ptr = pointer(pdata, 1)
        off = 0
        while off < nb
            len = min(chunk_bytes, nb - off)
            unsafe_copyto!(pin_ptr, src_base + off, len; stream = st, async = false)
            _mt_memcpy!(dst_base + off, pin_ptr, len, ntasks)
            off += len
        end
    end
    return dst
end

function _chunked_d2h_bytes!(
        dst::BlockTensorMap, src::BlockTensorMap, sp::_PinnedHostBuf{UInt8}, chunk_bytes::Int,
        st::CUDA.CuStream,
        ev0::Union{Nothing, CUDA.CuEvent} = nothing,
        ev1::Union{Nothing, CUDA.CuEvent} = nothing,
        ntasks::Int = _host_env_staging_threads(max(_tensor_stage_nbytes(dst), 0)),
    )
    dp, spb = parent(dst), parent(src)
    @inbounds for i in eachindex(dp, spb)
        _chunked_d2h_bytes!(dp[i], spb[i], sp, chunk_bytes, st, ev0, ev1, ntasks)
    end
    return dst
end

# Caller must hold `cache.lock`. Synchronous H2D copy reusing `cache.sync_pinned`:
# single-shot pinned DMA when `nbytes <= max_bytes`, bounded chunked pinned staging when
# `nbytes > max_bytes >= _HOST_ENV_MIN_CHUNK_PINNED_BYTES`, else `MPSKit._copy_tensor_data!`.
# After staging read: in `:auto` mode, touches LRU WITHOUT dropping hot slots; in legacy `:sync`
# / `:async`, releases pages immediately; in `:off`, no-op.
function _copy_host_to_dev_sync_locked!(cache::_DevSlotCache, dst, src)
    _ensure_host_env_lru_hooks!()
    return _copy_host_to_dev_sync_locked_impl!(cache, dst, src)
end

function _copy_host_to_dev_sync_locked!(
        cache::_DevSlotCache, dst, src, slots, slot_idx::Int
    )
    _ensure_host_env_lru_hooks!()
    r = _copy_host_to_dev_sync_locked_impl!(cache, dst, src)
    MPSKit._host_env_after_read!(MPSKit._slot_container_key(slots), slot_idx, src)
    return r
end

function _ensure_stage_events_locked!(cache::_DevSlotCache)
    ev0 = _ensure_event_locked(cache.stage_ev0, cache.ctx)
    ev1 = _ensure_event_locked(cache.stage_ev1, cache.ctx)
    cache.stage_ev0 = ev0
    cache.stage_ev1 = ev1
    return ev0, ev1
end

const _HOST_ENV_DMA_BEFORE_SYNC_HOOK = Ref{Any}(nothing)

@inline function _host_env_dma_sync_stream!(st::CUDA.CuStream, ctx::CUDA.CuContext)::Bool
    _host_env_sync_forced_fail(ctx) && return false
    CUDA.synchronize(st)
    return true
end

function _stage_h2d_block_locked!(
        cache::_DevSlotCache, dst::TensorMap{T}, src::TensorMap{T},
        owner_id::UInt, max_bytes::Int, ntasks::Int, st::CUDA.CuStream,
        pinned_regs::Union{Nothing, Vector{_RegisteredHostRange}},
    )::Tuple{Int, Union{Nothing, _RegisteredHostRange}} where {T}
    dd = dst.data
    sd = src.data
    nb = length(sd) * sizeof(T)
    nb == 0 && return (0, nothing)
    # Path A: lazy `cuMemHostRegister(PORTABLE)` direct async DMA (zero host memcpy).
    reg = _try_register_host_vector!(sd, owner_id, cache.ctx, cache.ctx_id)
    if reg !== nothing
        if pinned_regs !== nothing
            try
                push!(pinned_regs, reg)
            catch
                _unpin_host_reg!(reg)
                rethrow()
            end
        end
        try
            GC.@preserve dd sd begin
                unsafe_copyto!(
                    convert(CuPtr{UInt8}, pointer(dd)),
                    reinterpret(Ptr{UInt8}, pointer(sd)),
                    nb;
                    stream = st,
                    async = true,
                )
            end
            return (nb, reg)
        catch
            if pinned_regs === nothing
                try
                    _host_env_dma_sync_stream!(st, cache.ctx) && _unpin_host_reg!(reg)
                catch
                end
            end
            rethrow()
        end
    end
    # Path B: multithreaded ping-pong pinned staging (primary path for MmapStorage & fallback).
    if nb > _HOST_ENV_PIPELINE_CHUNK_MAX && max_bytes >= 2 * _HOST_ENV_MIN_CHUNK_PINNED_BYTES
        sub = _pipeline_sub_bytes(max_bytes, ntasks)
        need_buf = min(max_bytes, max(2 * sub, _HOST_ENV_MIN_CHUNK_PINNED_BYTES))
        sp = _ensure_sync_pinned_locked!(cache, need_buf)
        if !isnothing(sp)
            ev0, ev1 = _ensure_stage_events_locked!(cache)
            try
                _chunked_h2d_bytes!(dst, src, sp, min(length(sp.data), max_bytes), st, ev0, ev1, ntasks)
                return (0, nothing)
            catch err
                err isa InterruptException && rethrow()
                _is_host_env_alloc_err(err) || rethrow()
            end
        end
    elseif 0 < nb <= max_bytes
        sp = _ensure_sync_pinned_locked!(cache, nb)
        if !isnothing(sp)
            try
                _pack_host_bytes!(sp.data, 1, src, ntasks)
                _dma_h2d_bytes!(dst, sp, 1, st, false)
                return (0, nothing)
            catch err
                err isa InterruptException && rethrow()
                _is_host_env_alloc_err(err) || rethrow()
            end
        end
    elseif nb > max_bytes && max_bytes >= _HOST_ENV_MIN_CHUNK_PINNED_BYTES
        sp = _ensure_sync_pinned_locked!(cache, max_bytes)
        if !isnothing(sp)
            ev0, ev1 = _ensure_stage_events_locked!(cache)
            try
                _chunked_h2d_bytes!(dst, src, sp, max_bytes, st, ev0, ev1, ntasks)
                return (0, nothing)
            catch err
                err isa InterruptException && rethrow()
                _is_host_env_alloc_err(err) || rethrow()
            end
        end
    end
    MPSKit._copy_tensor_data!(dst, src)
    return (0, nothing)
end

function _stage_d2h_block_locked!(
        cache::_DevSlotCache, dst::TensorMap{T}, src::TensorMap{T},
        owner_id::UInt, max_bytes::Int, ntasks::Int, st::CUDA.CuStream,
        pinned_regs::Union{Nothing, Vector{_RegisteredHostRange}},
    )::Tuple{Int, Union{Nothing, _RegisteredHostRange}} where {T}
    dd = dst.data
    sd = src.data
    nb = length(dd) * sizeof(T)
    nb == 0 && return (0, nothing)
    # Path A: lazy `cuMemHostRegister(PORTABLE)` direct async DMA (zero host memcpy).
    reg = _try_register_host_vector!(dd, owner_id, cache.ctx, cache.ctx_id)
    if reg !== nothing
        if pinned_regs !== nothing
            try
                push!(pinned_regs, reg)
            catch
                _unpin_host_reg!(reg)
                rethrow()
            end
        end
        try
            GC.@preserve dd sd begin
                unsafe_copyto!(
                    reinterpret(Ptr{UInt8}, pointer(dd)),
                    convert(CuPtr{UInt8}, pointer(sd)),
                    nb;
                    stream = st,
                    async = true,
                )
            end
            return (nb, reg)
        catch
            if pinned_regs === nothing
                try
                    _host_env_dma_sync_stream!(st, cache.ctx) && _unpin_host_reg!(reg)
                catch
                end
            end
            rethrow()
        end
    end
    # Path B: multithreaded ping-pong pinned staging (primary path for MmapStorage & fallback).
    if nb > _HOST_ENV_PIPELINE_CHUNK_MAX && max_bytes >= 2 * _HOST_ENV_MIN_CHUNK_PINNED_BYTES
        sub = _pipeline_sub_bytes(max_bytes, ntasks)
        need_buf = min(max_bytes, max(2 * sub, _HOST_ENV_MIN_CHUNK_PINNED_BYTES))
        sp = _ensure_sync_pinned_locked!(cache, need_buf)
        if !isnothing(sp)
            ev0, ev1 = _ensure_stage_events_locked!(cache)
            try
                _chunked_d2h_bytes!(dst, src, sp, min(length(sp.data), max_bytes), st, ev0, ev1, ntasks)
                return (0, nothing)
            catch err
                err isa InterruptException && rethrow()
                _is_host_env_alloc_err(err) || rethrow()
            end
        end
    elseif 0 < nb <= max_bytes
        sp = _ensure_sync_pinned_locked!(cache, nb)
        if !isnothing(sp)
            try
                _dma_d2h_bytes!(sp, 1, src, st, false)
                _unpack_host_bytes!(dst, sp.data, 1, ntasks)
                return (0, nothing)
            catch err
                err isa InterruptException && rethrow()
                _is_host_env_alloc_err(err) || rethrow()
            end
        end
    elseif nb > max_bytes && max_bytes >= _HOST_ENV_MIN_CHUNK_PINNED_BYTES
        sp = _ensure_sync_pinned_locked!(cache, max_bytes)
        if !isnothing(sp)
            ev0, ev1 = _ensure_stage_events_locked!(cache)
            try
                _chunked_d2h_bytes!(dst, src, sp, max_bytes, st, ev0, ev1, ntasks)
                return (0, nothing)
            catch err
                err isa InterruptException && rethrow()
                _is_host_env_alloc_err(err) || rethrow()
            end
        end
    end
    MPSKit._copy_tensor_data!(dst, src)
    return (0, nothing)
end

@inline function _host_env_dma_before_sync_hook!(st::CUDA.CuStream, ctx::CUDA.CuContext, target)::Nothing
    MPSKit.Defaults._test_hooks_enabled() || return nothing
    hook = _HOST_ENV_DMA_BEFORE_SYNC_HOOK[]
    isnothing(hook) || hook(st, ctx, target)
    return nothing
end

@inline function _sync_and_unpin_reg!(
        st::CUDA.CuStream, ctx::CUDA.CuContext, reg::_RegisteredHostRange
    )::Nothing
    sync_ok = false
    try
        _host_env_dma_before_sync_hook!(st, ctx, reg)
        sync_ok = _host_env_dma_sync_stream!(st, ctx)
    finally
        if !sync_ok
            try
                sync_ok = _host_env_dma_sync_stream!(st, ctx)
            catch
            end
        end
        sync_ok && _unpin_host_reg!(reg)
    end
    return nothing
end

@inline function _sync_and_unpin_regs!(
        st::CUDA.CuStream, ctx::CUDA.CuContext, regs::Vector{_RegisteredHostRange}
    )::Nothing
    sync_ok = false
    try
        _host_env_dma_before_sync_hook!(st, ctx, regs)
        sync_ok = _host_env_dma_sync_stream!(st, ctx)
    finally
        if !sync_ok
            try
                sync_ok = _host_env_dma_sync_stream!(st, ctx)
            catch
            end
        end
        sync_ok && _unpin_host_regs!(regs)
    end
    return nothing
end

@inline function _ensure_stage_regs_locked!(cache::_DevSlotCache)::Vector{_RegisteredHostRange}
    regs = cache.stage_regs
    if regs === nothing
        regs = sizehint!(_RegisteredHostRange[], 4)
        cache.stage_regs = regs
    else
        empty!(regs)
    end
    return regs
end

function _copy_host_to_dev_sync_locked_impl!(cache::_DevSlotCache, dst, src)
    t0 = time_ns()
    nbytes = _tensor_stage_nbytes(src)
    direct_bytes = 0
    if !cache.multi_task && !_is_host_env_capturing() && _can_stage_pair(dst, src) && nbytes > 0
        # Kick off async OS readahead for large mmap-backed tensors before staging chunks.
        nbytes >= _HOST_ENV_PIPELINE_CHUNK_MAX && MPSKit._willneed_host_tensor_pages!(src)
        owner = cache.owner_ref.value
        owner_id = owner === nothing ? UInt(0) : objectid(owner)
        max_bytes = _host_env_max_pinned_bytes()
        ntasks = _host_env_staging_threads(nbytes)
        st = CUDA.stream()
        if dst isa TensorMap && src isa TensorMap
            db, reg = _stage_h2d_block_locked!(cache, dst, src, owner_id, max_bytes, ntasks, st, nothing)
            direct_bytes += db
            reg !== nothing && _sync_and_unpin_reg!(st, cache.ctx, reg)
        elseif dst isa BlockTensorMap && src isa BlockTensorMap
            dp, spb = parent(dst), parent(src)
            regs = _ensure_stage_regs_locked!(cache)
            try
                @inbounds for i in eachindex(dp, spb)
                    db, _ = _stage_h2d_block_locked!(
                        cache, dp[i], spb[i], owner_id, max_bytes, ntasks, st, regs,
                    )
                    direct_bytes += db
                end
            finally
                try
                    isempty(regs) || _sync_and_unpin_regs!(st, cache.ctx, regs)
                finally
                    empty!(regs)
                end
            end
        else
            MPSKit._copy_tensor_data!(dst, src)
        end
        _record_host_env_h2d!(nbytes, time_ns() - t0, direct_bytes)
        return dst
    end
    r = MPSKit._copy_tensor_data!(dst, src)
    _record_host_env_h2d!(max(nbytes, 0), time_ns() - t0, 0)
    return r
end

# Caller must hold `cache.lock`. Synchronous D2H copy reusing `cache.sync_pinned`:
# single-shot pinned DMA when `nbytes <= max_bytes`, bounded chunked pinned staging when
# `nbytes > max_bytes >= _HOST_ENV_MIN_CHUNK_PINNED_BYTES`, else `MPSKit._copy_tensor_data!`.
# After write-through: in `:auto` mode, touches LRU as dirty and evicts cold non-active slots
# only if over budget (no synchronous `msync` in hot path). In legacy `:sync`/`:async`, drops
# immediately.
# Reset `_HOST_ENV_LRU` entry count when dropping a cache (caller must not hold `c.lock`).
function _copy_dev_to_host_sync_locked!(cache::_DevSlotCache, dst_host, src_dev)
    _ensure_host_env_lru_hooks!()
    r = _copy_dev_to_host_sync_locked_impl!(cache, dst_host, src_dev)
    owner = cache.owner_ref.value
    if owner !== nothing
        slot_idx = if src_dev === cache.val1 && cache.key1 != 0
            cache.key1
        elseif src_dev === cache.val2 && cache.key2 != 0
            cache.key2
        else
            0
        end
        slot_idx != 0 && MPSKit._host_env_after_write!(owner, slot_idx, dst_host)
    end
    return r
end

function _copy_dev_to_host_sync_locked!(
        cache::_DevSlotCache, dst_host, src_dev, slots, slot_idx::Int
    )
    _ensure_host_env_lru_hooks!()
    r = _copy_dev_to_host_sync_locked_impl!(cache, dst_host, src_dev)
    MPSKit._host_env_after_write!(MPSKit._slot_container_key(slots), slot_idx, dst_host)
    return r
end

function _copy_dev_to_host_sync_locked_impl!(cache::_DevSlotCache, dst_host, src_dev)
    t0 = time_ns()
    nbytes = _tensor_stage_nbytes(dst_host)
    direct_bytes = 0
    if !cache.multi_task && !_is_host_env_capturing() && _can_stage_pair(src_dev, dst_host) && nbytes > 0
        owner = cache.owner_ref.value
        owner_id = owner === nothing ? UInt(0) : objectid(owner)
        max_bytes = _host_env_max_pinned_bytes()
        ntasks = _host_env_staging_threads(nbytes)
        st = CUDA.stream()
        if dst_host isa TensorMap && src_dev isa TensorMap
            db, reg = _stage_d2h_block_locked!(cache, dst_host, src_dev, owner_id, max_bytes, ntasks, st, nothing)
            direct_bytes += db
            reg !== nothing && _sync_and_unpin_reg!(st, cache.ctx, reg)
        elseif dst_host isa BlockTensorMap && src_dev isa BlockTensorMap
            dp, spb = parent(dst_host), parent(src_dev)
            regs = _ensure_stage_regs_locked!(cache)
            try
                @inbounds for i in eachindex(dp, spb)
                    db, _ = _stage_d2h_block_locked!(
                        cache, dp[i], spb[i], owner_id, max_bytes, ntasks, st, regs,
                    )
                    direct_bytes += db
                end
            finally
                try
                    isempty(regs) || _sync_and_unpin_regs!(st, cache.ctx, regs)
                finally
                    empty!(regs)
                end
            end
        else
            MPSKit._copy_tensor_data!(dst_host, src_dev)
        end
        _record_host_env_d2h!(nbytes, time_ns() - t0, direct_bytes)
        return dst_host
    end
    r = MPSKit._copy_tensor_data!(dst_host, src_dev)
    _record_host_env_d2h!(max(nbytes, 0), time_ns() - t0, 0)
    return r
end

const _HOST_ENV_PREFETCH_HOOK = Ref{Any}(nothing)

# Speculative 1-step-ahead async H2D prefetch on a dedicated non-blocking copy stream.
# Speculative OOM or CUDA allocation errors NEVER crash the caller.
function _maybe_prefetch_next!(
        cache::_DevSlotCache{DT}, slots, k::Int, prev_key::Int
    )::Nothing where {DT}
    _is_host_env_capturing() && return nothing
    next_k = _compute_prefetch_key(slots, k, prev_key)
    next_k == 0 && return nothing
    max_bytes = _host_env_max_pinned_bytes()
    max_bytes <= 0 && return nothing

    go, V_next, nbytes, need_val, need_pinned, ep0 = @lock cache.lock begin
        if cache.cleared || cache.multi_task || cache.pf_key == next_k ||
                next_k == k || next_k == cache.key1 || next_k == cache.key2 ||
                !_slot_isassigned(slots, next_k)
            (false, nothing, 0, false, false, UInt64(0))
        else
            h_next = @inbounds slots[next_k]
            # Async OS readahead on the next slot before staging overlaps disk I/O with compute.
            MPSKit._host_env_drop_pages_mode() === :auto && MPSKit._willneed_host_tensor_pages!(h_next)
            nb = _tensor_stage_nbytes(h_next)
            if nb <= 0 || nb > max_bytes
                (false, nothing, 0, false, false, UInt64(0))
            else
                Vn = space(h_next)
                nv = isnothing(cache.pf_val) || !_can_reuse_dev_space(cache.pf_val::DT, Vn)
                pb = cache.pf_pinned
                np = isnothing(pb) || pb.freed || pb.ctx != cache.ctx || length(pb.data) < nb
                (true, Vn, nb, nv, np, cache.epoch)
            end
        end
    end
    go || return nothing

    cand_val = if need_val
        cv = try
            _alloc_dev_tensor(DT, V_next)
        catch err
            err isa InterruptException && rethrow()
            _is_host_env_alloc_err(err) ? nothing : rethrow()
        end
        isnothing(cv) && return nothing
        cv::DT
    else
        nothing
    end

    cand_pinned = if need_pinned
        cp = _try_alloc_pinned_u8(nbytes)
        if isnothing(cp)
            isnothing(cand_val) || MPSKit._free_temp_gpu_tensor!(cand_val)
            return nothing
        end
        cp
    else
        nothing
    end

    free_val, free_pinned = @lock cache.lock begin
        abort = cache.cleared || cache.multi_task || cache.epoch != ep0 ||
            cache.pf_key == next_k || next_k == k ||
            next_k == cache.key1 || next_k == cache.key2 ||
            !_slot_isassigned(slots, next_k) || _is_host_env_capturing()
        if abort
            (cand_val, cand_pinned)
        else
            h_next = @inbounds slots[next_k]
            if space(h_next) != V_next || _tensor_stage_nbytes(h_next) != nbytes
                (cand_val, cand_pinned)
            else
                synced = _sync_pf_events_locked!(cache; sync_dma = true, sync_use = !isnothing(cand_val))
                if !synced
                    (cand_val, cand_pinned)
                else
                    target_val = isnothing(cand_val) ? cache.pf_val::DT : cand_val::DT
                    if !_can_stage_pair(target_val, h_next)
                        (cand_val, cand_pinned)
                    else
                        ev = _ensure_event_locked(cache.pf_event, cache.ctx)
                        if isnothing(ev)
                            (cand_val, cand_pinned)
                        else
                            cache.pf_event = ev
                            target_pinned = isnothing(cand_pinned) ? cache.pf_pinned::_PinnedHostBuf{UInt8} : cand_pinned
                            old_val = isnothing(cand_val) ? nothing : cache.pf_val
                            old_pinned = isnothing(cand_pinned) ? nothing : cache.pf_pinned
                            free_v = (!isnothing(old_val) && old_val !== target_val) ? old_val : nothing
                            free_p = (!isnothing(old_pinned) && old_pinned !== target_pinned) ? old_pinned : nothing
                            if !isnothing(cand_val)
                                cache.pf_val = target_val
                            end
                            if !isnothing(cand_pinned)
                                cache.pf_pinned = target_pinned
                                _sync_cache_staging_pinned_bytes_locked!(cache)
                            end
                            # Clear `pf_key` before overwriting `pf_val` / launching DMA so a
                            # non-alloc error or interrupt never leaves a stale prefetch hit.
                            # Publish `next_k` as active before packing and `_host_env_after_read!`
                            # so concurrent LRU eviction keeps the target slot warm while staging.
                            cache.pf_key = 0
                            cache.apk[] = next_k
                            dma_launched = false
                            try
                                copy_stream = _get_host_env_copy_stream(cache.ctx, cache.ctx_id)
                                t_pf0 = time_ns()
                                _pack_host_bytes!(
                                    target_pinned.data, 1, h_next, _host_env_staging_threads(nbytes)
                                )
                                # Keep prefetch buffer warm: in `:auto` mode, record LRU touch (never drop
                                # the active prefetch target); legacy `:sync`/`:async` drops immediately.
                                MPSKit._host_env_after_read!(
                                    MPSKit._slot_container_key(slots), next_k, h_next
                                )
                                if cache.pf_need_use_wait && !isnothing(cache.pf_use_event)
                                    CUDA.wait(cache.pf_use_event, copy_stream)
                                    cache.pf_need_use_wait = false
                                end
                                dma_launched = true
                                _dma_h2d_bytes!(target_val, target_pinned, 1, copy_stream, true)
                                CUDA.record(ev, copy_stream)
                                if MPSKit.Defaults._test_hooks_enabled()
                                    hook = _HOST_ENV_PREFETCH_HOOK[]
                                    isnothing(hook) || hook(cache, next_k, copy_stream)
                                end
                                _record_host_env_h2d!(nbytes, time_ns() - t_pf0, 0)
                                cache.pf_key = next_k
                                cache.pf_busy = true
                                cache.pf_pinned_busy = true
                                cache.pf_launches += 1
                                cache.epoch += UInt64(1)
                                (free_v, free_p)
                            catch err
                                if err isa InterruptException || !_is_host_env_alloc_err(err)
                                    cache.pf_key = 0
                                    cache.apk[] = 0
                                    if dma_launched
                                        synced_cs = _sync_host_env_copy_stream!(cache.ctx)
                                        if synced_cs
                                            cache.pf_busy = false
                                            cache.pf_pinned_busy = false
                                        else
                                            cache.pf_val = nothing
                                            cache.pf_pinned = nothing
                                            _sync_cache_staging_pinned_bytes_locked!(cache)
                                            cache.pf_busy = false
                                            cache.pf_pinned_busy = false
                                            cache.pf_need_use_wait = false
                                        end
                                    end
                                    rethrow()
                                end
                                synced_cs = _sync_host_env_copy_stream!(cache.ctx)
                                cache.pf_key = 0
                                cache.apk[] = 0
                                if synced_cs
                                    cache.pf_busy = false
                                    cache.pf_pinned_busy = false
                                    (free_v, free_p)
                                else
                                    # Copy stream could not be synced; unlink buffers and let GC reclaim.
                                    cache.pf_val = nothing
                                    cache.pf_pinned = nothing
                                    _sync_cache_staging_pinned_bytes_locked!(cache)
                                    cache.pf_busy = false
                                    cache.pf_pinned_busy = false
                                    cache.pf_need_use_wait = false
                                    (nothing, nothing)
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    isnothing(free_val) || MPSKit._free_temp_gpu_tensor!(free_val)
    isnothing(free_pinned) || _free_pinned_buf!(free_pinned)
    return nothing
end

