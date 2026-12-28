# -----------------------------------------------------------------------------
# Fixed 2-Slot Per-Container GPU Staging Cache + 1-Step Async Prefetch
# for `HostEnvStorage`
# -----------------------------------------------------------------------------

const _CuEnvTensorMap = TensorMap{<:Any, <:Any, <:Any, <:Any, <:CuVector}
const _CuEnvBlockTensorMap = BlockTensorMap{<:_CuEnvTensorMap}
const _CuEnvSparseBlockTensorMap = SparseBlockTensorMap{<:_CuEnvTensorMap}
const _CuEnvTensor = Union{_CuEnvTensorMap, _CuEnvBlockTensorMap, _CuEnvSparseBlockTensorMap}

# Maximum byte size for EACH individual pinned staging buffer (`pf_pinned` and `sync_pinned`
# separately; up to ~2× per cache). Configurable via ENV["MPSKIT_HOST_ENV_MAX_PINNED_BYTES"].
# For tensors larger than this cap (when cap >= `_HOST_ENV_MIN_CHUNK_PINNED_BYTES`), synchronous
# H2D/D2H transfers use bounded chunked pinned staging instead of falling back to pageable copies.
const _HOST_ENV_MAX_PINNED_BYTES_DEFAULT = 64 * 1024 * 1024
const _HOST_ENV_MIN_CHUNK_PINNED_BYTES = 4096
const _HOST_ENV_PIPELINE_CHUNK_MAX = 4 * 1024 * 1024
const _HOST_ENV_PIPELINE_CHUNK_MT_MAX = 16 * 1024 * 1024
const _HOST_ENV_MT_MIN_CHUNK_BYTES = 256 * 1024
const _HOST_ENV_REGISTER_MIN_BYTES = 64 * 1024
const _HOST_ENV_MAX_REGISTERED_BYTES_DEFAULT_CAP = Int64(64) * 1024 * 1024 * 1024
# Internal test overrides: when >= 0 (or non-nothing), override ENV and defaults.
const _HOST_ENV_MAX_PINNED_BYTES_OVERRIDE = Ref{Int}(-1)
const _HOST_ENV_MAX_REGISTERED_BYTES_OVERRIDE = Ref{Int64}(Int64(-1))
const _HOST_ENV_REGISTER_MODE_OVERRIDE = Ref{Union{Nothing, Bool}}(nothing)
const _HOST_ENV_STAGING_THREADS_OVERRIDE = Ref{Int}(-1)

function _host_env_max_pinned_bytes()::Int
    ov = _HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[]
    ov >= 0 && return ov
    cap = _HOST_ENV_PINNED_CAP_CACHE[]
    cap >= 0 && return cap
    cap = _compute_host_env_max_pinned_bytes()
    _HOST_ENV_PINNED_CAP_CACHE[] = cap
    return cap
end

# Lazily computed (cgroup files are read once per process) per-buffer pinned cap.
const _HOST_ENV_PINNED_CAP_CACHE = Ref{Int}(-1)

# Default per-buffer pinned cap: `min(64 MiB, limit / 512)` (≥ `_HOST_ENV_MIN_CHUNK_PINNED_BYTES`)
# where `limit = MPSKit.Defaults._host_memory_limit_bytes()` (cgroup/SLURM aware, NOT the node's
# free memory). Explicit `MPSKIT_HOST_ENV_MAX_PINNED_BYTES` values are clamped to `limit / 8`, since
# page-locked memory cannot be reclaimed and every cache holds up to two such buffers.
function _compute_host_env_max_pinned_bytes()::Int
    limit = Int(MPSKit.Defaults._host_memory_limit_bytes())
    raw = get(ENV, "MPSKIT_HOST_ENV_MAX_PINNED_BYTES", nothing)
    parsed = isnothing(raw) ? nothing : tryparse(Int, strip(raw))
    cap = if !isnothing(parsed)
        min(max(parsed, 0), limit ÷ 8)
    else
        clamp(limit ÷ 512, _HOST_ENV_MIN_CHUNK_PINNED_BYTES, _HOST_ENV_MAX_PINNED_BYTES_DEFAULT)
    end
    if MPSKit.Defaults._memory_log_verbosity() >= 2
        @info "HostEnvStorage pinned staging cap: $(Base.format_bytes(cap)) per buffer (host memory limit $(Base.format_bytes(limit)), MPSKIT_HOST_ENV_MAX_PINNED_BYTES=$(repr(raw)), drop pages: $(MPSKit._host_env_drop_pages_mode()))"
    end
    return cap
end

# Control lazy `cuMemHostRegister(PORTABLE)` direct DMA on heap-backed host slots.
# Default is enabled (`auto` / `1`). File-backed `MmapStorage` ranges are skipped automatically
# (Linux `FOLL_LONGTERM` disallows writable `MAP_SHARED` file mappings) and use multithreaded
# ping-pong pinned staging instead.
function _host_env_register_enabled()::Bool
    ov = _HOST_ENV_REGISTER_MODE_OVERRIDE[]
    ov === nothing || return ov
    raw = lowercase(strip(get(ENV, "MPSKIT_HOST_ENV_REGISTER", "")))
    (isempty(raw) || raw == "auto" || raw in ("1", "true", "yes", "on")) && return true
    raw in ("0", "false", "no", "off") && return false
    throw(
        ArgumentError(
            "invalid `MPSKIT_HOST_ENV_REGISTER` value $(repr(raw)), expected \"auto\", \"on\"/\"1\", or \"off\"/\"0\""
        )
    )
end

function _host_env_max_registered_bytes()::Int64
    ov = _HOST_ENV_MAX_REGISTERED_BYTES_OVERRIDE[]
    ov >= 0 && return ov
    limit = Int64(MPSKit.Defaults._host_memory_limit_bytes())
    raw = get(ENV, "MPSKIT_HOST_ENV_MAX_REGISTERED_BYTES", nothing)
    parsed = isnothing(raw) ? nothing : tryparse(Int64, strip(raw))
    if !isnothing(parsed)
        return min(max(parsed, Int64(0)), limit ÷ Int64(2))
    end
    return min(limit ÷ Int64(4), _HOST_ENV_MAX_REGISTERED_BYTES_DEFAULT_CAP)
end

# Adaptive task count for multithreaded pinned ping-pong memcpy:
# `min(nthreads, max(2, bytes ÷ 64 MiB), 16)` (scales up to 16 threads for >= 1 GiB slots on
# multi-core H100/H200 PCIe Gen4/5 nodes; collapses to 1 when `Threads.nthreads() == 1`).
@inline function _host_env_staging_threads(total_bytes::Int)::Int
    nt_avail = Threads.nthreads()
    nt_avail <= 1 && return 1
    ov = _HOST_ENV_STAGING_THREADS_OVERRIDE[]
    ov >= 1 && return min(nt_avail, ov)
    raw = get(ENV, "MPSKIT_HOST_ENV_STAGING_THREADS", "")
    if !isempty(raw)
        p = tryparse(Int, strip(raw))
        if p !== nothing && p >= 1
            return min(nt_avail, p)
        end
    end
    return min(nt_avail, max(2, total_bytes ÷ (64 * 1024 * 1024)), 16)
end

# -----------------------------------------------------------------------------
# Bounded LRU of `cuMemHostRegister(PORTABLE)` Host Ranges (Direct DMA Path)
# -----------------------------------------------------------------------------

mutable struct _RegisteredHostRange
    const ctx::CUDA.CuContext
    const ctx_id::UInt
    const ptr::UInt
    const nbytes::Int
    const mem::CUDA.CUDACore.HostMemory
    const data_ref::WeakRef
    const owner_id::UInt
    unregistered::Bool
    @atomic retired::Bool
    last_touch::UInt64
end

mutable struct _RegFinalizerBox
    @atomic reg::Union{Nothing, _RegisteredHostRange}
end

const _HOST_ENV_REG_LOCK = ReentrantLock()
const _HOST_ENV_REG_MAP = Dict{Tuple{UInt, UInt}, _RegisteredHostRange}()
# Weak map from host `Vector` -> `_RegFinalizerBox` so at most one finalizer is ever attached
# per vector even across LRU evictions and re-registrations. Never touched inside finalizers.
const _HOST_ENV_REG_FINALIZED = WeakKeyDict{Any, _RegFinalizerBox}()
const _HOST_ENV_REG_TOTAL_BYTES = Threads.Atomic{Int64}(Int64(0))
const _HOST_ENV_REG_TICK = Ref{UInt64}(UInt64(0))
const _HOST_ENV_REG_RETIRED_FLAG = Threads.Atomic{Bool}(false)

# Lock-free, allocation-free, non-resurrecting finalizer: only flips flags for safe-point draining.
function (box::_RegFinalizerBox)(_)
    rr = @atomic box.reg
    rr === nothing && return nothing
    @atomic rr.retired = true
    _HOST_ENV_REG_RETIRED_FLAG[] = true
    return nothing
end

@inline _host_env_registered_bytes()::Int64 = max(Int64(0), _HOST_ENV_REG_TOTAL_BYTES[])
function _host_env_registered_count()::Int
    return @lock _HOST_ENV_REG_LOCK length(_HOST_ENV_REG_MAP)
end

function _unregister_host_range!(reg::_RegisteredHostRange)::Nothing
    reg.unregistered && return nothing
    reg.unregistered = true
    if CUDA.functional() && _cuda_ctx_isvalid(reg.ctx) && !_is_host_env_capturing()
        try
            _with_valid_ctx(() -> CUDA.CUDACore.unregister(reg.mem), reg.ctx)
        catch err
            err isa InterruptException && rethrow()
            err isa CUDA.CuError || rethrow()
        end
    end
    return nothing
end

function _drain_retired_host_registrations!()::Int
    Threads.atomic_xchg!(_HOST_ENV_REG_RETIRED_FLAG, false) || return 0
    to_unreg = _RegisteredHostRange[]
    @lock _HOST_ENV_REG_LOCK begin
        for (_, reg) in _HOST_ENV_REG_MAP
            if (@atomic reg.retired) || reg.data_ref.value === nothing
                push!(to_unreg, reg)
            end
        end
        for reg in to_unreg
            key = (reg.ctx_id, reg.ptr)
            cur = get(_HOST_ENV_REG_MAP, key, nothing)
            if cur === reg
                delete!(_HOST_ENV_REG_MAP, key)
                Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(reg.nbytes))
            end
        end
    end
    for reg in to_unreg
        _unregister_host_range!(reg)
    end
    return length(to_unreg)
end

function _unregister_host_ranges_for_owner!(owner_id::UInt)::Int
    _drain_retired_host_registrations!()
    evicted = _RegisteredHostRange[]
    @lock _HOST_ENV_REG_LOCK begin
        for (k, reg) in collect(_HOST_ENV_REG_MAP)
            if reg.owner_id == owner_id || (@atomic reg.retired) || reg.data_ref.value === nothing || !_cuda_ctx_isvalid(reg.ctx)
                delete!(_HOST_ENV_REG_MAP, k)
                Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(reg.nbytes))
                arr = reg.data_ref.value
                if arr !== nothing
                    box = get(_HOST_ENV_REG_FINALIZED, arr, nothing)
                    if box !== nothing && (@atomic box.reg) === reg
                        @atomic box.reg = nothing
                    end
                end
                push!(evicted, reg)
            end
        end
    end
    for reg in evicted
        _unregister_host_range!(reg)
    end
    return length(evicted)
end

function _unregister_all_host_ranges!()::Int
    _drain_retired_host_registrations!()
    evicted = _RegisteredHostRange[]
    @lock _HOST_ENV_REG_LOCK begin
        for (k, reg) in collect(_HOST_ENV_REG_MAP)
            delete!(_HOST_ENV_REG_MAP, k)
            arr = reg.data_ref.value
            if arr !== nothing
                box = get(_HOST_ENV_REG_FINALIZED, arr, nothing)
                if box !== nothing && (@atomic box.reg) === reg
                    @atomic box.reg = nothing
                end
            end
            push!(evicted, reg)
        end
        _HOST_ENV_REG_TOTAL_BYTES[] = Int64(0)
    end
    for reg in evicted
        _unregister_host_range!(reg)
    end
    return length(evicted)
end

function _unregister_host_vector!(d::Vector{T})::Nothing where {T}
    isempty(_HOST_ENV_REG_MAP) && return nothing
    ptr = GC.@preserve d UInt(pointer(d))
    evicted = nothing
    @lock _HOST_ENV_REG_LOCK begin
        for (k, reg) in collect(_HOST_ENV_REG_MAP)
            if k[2] == ptr && reg.data_ref.value === d
                delete!(_HOST_ENV_REG_MAP, k)
                Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(reg.nbytes))
                box = get(_HOST_ENV_REG_FINALIZED, d, nothing)
                if box !== nothing && (@atomic box.reg) === reg
                    @atomic box.reg = nothing
                end
                evicted === nothing && (evicted = _RegisteredHostRange[])
                push!(evicted, reg)
            end
        end
    end
    if evicted !== nothing
        for reg in evicted
            _unregister_host_range!(reg)
        end
    end
    return nothing
end
_unregister_host_vector!(::Any)::Nothing = nothing

function _unregister_host_tensor!(t::TensorMap)::Nothing
    _unregister_host_vector!(t.data)
    return nothing
end
function _unregister_host_tensor!(t::BlockTensorMap)::Nothing
    for b in parent(t)
        _unregister_host_tensor!(b)
    end
    return nothing
end
_unregister_host_tensor!(::Any)::Nothing = nothing

function _try_register_host_vector!(
        d::Vector{T}, owner_id::UInt, ctx::CUDA.CuContext, ctx_id::UInt,
        protected_ptrs::Union{Nothing, Set{UInt}} = nothing,
    )::Bool where {T}
    _host_env_register_enabled() || return false
    isbitstype(T) || return false
    nb = length(d) * sizeof(T)
    nb >= _HOST_ENV_REGISTER_MIN_BYTES || return false
    max_reg = _host_env_max_registered_bytes()
    Int64(nb) <= max_reg || return false
    _is_host_env_capturing() && return false

    ptr = GC.@preserve d UInt(pointer(d))
    # Never attempt `cuMemHostRegister` on `MmapStorage` file-backed `MAP_SHARED` ranges.
    MPSKit._is_registered_mmap_range(ptr, nb) && return false

    _HOST_ENV_REG_RETIRED_FLAG[] && _drain_retired_host_registrations!()

    key = (ctx_id, ptr)
    evicted = nothing
    hit = @lock _HOST_ENV_REG_LOCK begin
        cur = get(_HOST_ENV_REG_MAP, key, nothing)
        if cur !== nothing
            if cur.data_ref.value === d && cur.nbytes == nb && !cur.unregistered && cur.ctx == ctx
                _HOST_ENV_REG_TICK[] += UInt64(1)
                cur.last_touch = _HOST_ENV_REG_TICK[]
                true
            else
                delete!(_HOST_ENV_REG_MAP, key)
                Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(cur.nbytes))
                evicted = _RegisteredHostRange[cur]
                false
            end
        else
            false
        end
    end
    hit && return true

    # Evict LRU entries if adding `nb` would exceed the registered-host budget.
    if _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) > max_reg
        @lock _HOST_ENV_REG_LOCK begin
            # Prune dead entries first
            for (k, r) in collect(_HOST_ENV_REG_MAP)
                if (@atomic r.retired) || r.data_ref.value === nothing || !_cuda_ctx_isvalid(r.ctx)
                    delete!(_HOST_ENV_REG_MAP, k)
                    Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(r.nbytes))
                    evicted === nothing && (evicted = _RegisteredHostRange[])
                    push!(evicted, r)
                end
            end
            if _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) > max_reg
                cands = _RegisteredHostRange[]
                for (_, r) in _HOST_ENV_REG_MAP
                    if protected_ptrs !== nothing && (r.ptr in protected_ptrs)
                        continue
                    end
                    push!(cands, r)
                end
                sort!(cands; by = r -> r.last_touch)
                for r in cands
                    _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) <= max_reg && break
                    rk = (r.ctx_id, r.ptr)
                    if get(_HOST_ENV_REG_MAP, rk, nothing) === r
                        delete!(_HOST_ENV_REG_MAP, rk)
                        Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(r.nbytes))
                        arr = r.data_ref.value
                        if arr !== nothing
                            box = get(_HOST_ENV_REG_FINALIZED, arr, nothing)
                            if box !== nothing && (@atomic box.reg) === r
                                @atomic box.reg = nothing
                            end
                        end
                        evicted === nothing && (evicted = _RegisteredHostRange[])
                        push!(evicted, r)
                    end
                end
            end
        end
    end

    if evicted !== nothing
        for r in evicted
            _unregister_host_range!(r)
        end
    end

    _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) <= max_reg || return false

    mem = GC.@preserve d begin
        try
            _with_valid_ctx(ctx) do
                CUDA.CUDACore.register(
                    CUDA.CUDACore.HostMemory, Ptr{Cvoid}(ptr), nb,
                    CUDA.CUDACore.MEMHOSTREGISTER_PORTABLE,
                )
            end
        catch err
            err isa InterruptException && rethrow()
            if err isa CUDA.CuError
                # Drain any retired registrations that might have held an overlapping address and retry once.
                if _drain_retired_host_registrations!() > 0
                    try
                        _with_valid_ctx(ctx) do
                            CUDA.CUDACore.register(
                                CUDA.CUDACore.HostMemory, Ptr{Cvoid}(ptr), nb,
                                CUDA.CUDACore.MEMHOSTREGISTER_PORTABLE,
                            )
                        end
                    catch err2
                        err2 isa InterruptException && rethrow()
                        err2 isa CUDA.CuError ? nothing : rethrow()
                    end
                else
                    nothing
                end
            else
                rethrow()
            end
        end
    end
    mem isa CUDA.CUDACore.HostMemory || return false

    dup = false
    reg = @lock _HOST_ENV_REG_LOCK begin
        _HOST_ENV_REG_TICK[] += UInt64(1)
        tick = _HOST_ENV_REG_TICK[]
        existing = get(_HOST_ENV_REG_MAP, key, nothing)
        if existing !== nothing && existing.data_ref.value === d && existing.nbytes == nb && !existing.unregistered
            existing.last_touch = tick
            dup = true
            existing
        else
            r_new = _RegisteredHostRange(ctx, ctx_id, ptr, nb, mem, WeakRef(d), owner_id, false, false, tick)
            _HOST_ENV_REG_MAP[key] = r_new
            Threads.atomic_add!(_HOST_ENV_REG_TOTAL_BYTES, Int64(nb))
            box = get(_HOST_ENV_REG_FINALIZED, d, nothing)
            if box === nothing
                box_new = _RegFinalizerBox(r_new)
                _HOST_ENV_REG_FINALIZED[d] = box_new
                finalizer(box_new, d)
            else
                @atomic box.reg = r_new
            end
            r_new
        end
    end
    if dup
        # Unregister the duplicate handle we just created (unlikely under per-cache lock).
        try
            _with_valid_ctx(() -> CUDA.CUDACore.unregister(mem), ctx)
        catch err
            err isa CUDA.CuError || rethrow()
        end
    end
    return true
end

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
    CUDA.CUDACore.is_capturing(st) && return true
    ds = CUDA.default_stream()
    return st != ds && CUDA.CUDACore.is_capturing(ds)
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
        if !isnothing(entry) && _cuda_ctx_isvalid(entry[1]) && CUDA.CUDACore.isvalid(entry[2])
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
                _cuda_ctx_isvalid(entry[1]) && CUDA.CUDACore.isvalid(entry[2])
            return entry[2]
        end
        filter!(
            p -> _cuda_ctx_isvalid(p.second[1]) && CUDA.CUDACore.isvalid(p.second[2]),
            _HOST_ENV_COPY_STREAMS,
        )
        s = _cuda_ctx() == ctx ?
            CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING) :
            CUDA.CUDACore.context!(() -> CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING), ctx)
        _HOST_ENV_COPY_STREAMS[ctx_id] = (ctx, s)
        return s
    end
end

function _sync_host_env_copy_stream!(ctx::CUDA.CuContext)::Bool
    (CUDA.functional() && _cuda_ctx_isvalid(ctx)) || return false
    cs = _peek_host_env_copy_stream(_gemm_ctx_id(ctx))
    isnothing(cs) && return true
    res = _with_valid_ctx(ctx) do
        CUDA.CUDACore.is_capturing() && return false
        CUDA.CUDACore.isvalid(cs) || return true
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
    (d isa Vector{T} && isbitstype(T) && CUDA.CUDACore.aligned_sizeof(T) == sizeof(T)) || return -1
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
        isbitstype(T) && CUDA.CUDACore.aligned_sizeof(T) == sizeof(T)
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

mutable struct _DevSlotCache{DT}
    const ctx::CUDA.CuContext
    const ctx_id::UInt
    const owner_ref::WeakRef
    const lock::ReentrantLock
    key1::Int
    val1::Union{Nothing, DT}
    key2::Int
    val2::Union{Nothing, DT}
    mru::UInt8
    last_task::Union{Nothing, Task}
    multi_task::Bool
    epoch::UInt64
    cleared::Bool
    last_key::Int
    pf_key::Int
    pf_val::Union{Nothing, DT}
    pf_event::Union{Nothing, CUDA.CuEvent}
    pf_use_event::Union{Nothing, CUDA.CuEvent}
    pf_busy::Bool
    pf_pinned_busy::Bool
    pf_need_use_wait::Bool
    pf_pinned::Union{Nothing, _PinnedHostBuf{UInt8}}
    sync_pinned::Union{Nothing, _PinnedHostBuf{UInt8}}
    stage_ev0::Union{Nothing, CUDA.CuEvent}
    stage_ev1::Union{Nothing, CUDA.CuEvent}
    pf_hits::Int
    pf_launches::Int
end

const _HOST_ENV_CACHE_LOCK = ReentrantLock()
# Keyed by `(ctx_id::UInt, objectid(owner_vector)::UInt, DT::DataType)` -> `_DevSlotCache{DT}`
const _HOST_ENV_DEV_CACHES = Dict{Tuple{UInt, UInt, DataType}, Any}()

@inline function _note_task_locked!(cache::_DevSlotCache)::Bool
    cur = current_task()
    prev = cache.last_task
    if prev === cur
        return cache.multi_task
    elseif isnothing(prev) || istaskdone(prev)
        cache.last_task = cur
        return cache.multi_task
    else
        cache.multi_task = true
        cache.last_task = cur
        return true
    end
end

function _ensure_event_locked(ev::Union{Nothing, CUDA.CuEvent}, ctx::CUDA.CuContext)::Union{Nothing, CUDA.CuEvent}
    if !isnothing(ev) && _cuda_ctx_isvalid(ev.ctx) && ev.ctx == ctx
        return ev
    end
    return try
        _with_valid_ctx(() -> CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING), ctx)
    catch err
        err isa InterruptException && rethrow()
        _is_host_env_alloc_err(err) ? nothing : rethrow()
    end
end

# Caller must hold `cache.lock`. Returns `true` if all requested events are verified complete
# (or none were pending), `false` if waiting was skipped because the stream is capturing or the
# context is invalid.
function _sync_pf_events_locked!(
        cache::_DevSlotCache; sync_dma::Bool = true, sync_use::Bool = false
    )::Bool
    ok = true
    if sync_dma && (cache.pf_busy || cache.pf_pinned_busy)
        ev = cache.pf_event
        if !isnothing(ev)
            if _cuda_ctx_isvalid(ev.ctx) && _cuda_ctx_isvalid(cache.ctx) && !_is_host_env_capturing()
                res = _with_valid_ctx(cache.ctx) do
                    CUDA.CUDACore.isdone(ev) || CUDA.synchronize(ev)
                    return true
                end
                res === true || (ok = false)
            else
                ok = false
            end
        end
        if ok
            cache.pf_busy = false
            cache.pf_pinned_busy = false
        end
    end
    if sync_use && cache.pf_need_use_wait
        uev = cache.pf_use_event
        if !isnothing(uev)
            if _cuda_ctx_isvalid(uev.ctx) && _cuda_ctx_isvalid(cache.ctx) && !_is_host_env_capturing()
                res = _with_valid_ctx(cache.ctx) do
                    CUDA.CUDACore.isdone(uev) || CUDA.synchronize(uev)
                    return true
                end
                res === true || (ok = false)
            else
                ok = false
            end
        end
        ok && (cache.pf_need_use_wait = false)
    end
    return ok
end

# Caller must hold `cache.lock`. Invalidates pending prefetch targeting `k`, syncing any
# in-flight DMA before unlinking/returning `pf_val` to be freed outside the lock.
function _invalidate_pf_key_locked!(cache::_DevSlotCache, k::Int)
    cache.pf_key == k || return nothing
    multi = cache.multi_task
    synced = _sync_pf_events_locked!(cache; sync_dma = true, sync_use = !multi)
    old = cache.pf_val
    cache.pf_key = 0
    cache.epoch += UInt64(1)
    if multi || !synced
        cache.pf_val = nothing
        return nothing
    else
        cache.pf_val = nothing
        return old
    end
end

# Unlink the tensors and staging buffers of `c`, and free them unless `free = false`, which leaves
# them to the garbage collector (for contexts that could not be synchronized). Also drop any
# `_HOST_ENV_LRU` entries owned by `c.owner_ref.value` (outside `c.lock`).
# Host `cuMemHostRegister` ranges are kept across routine device-cache clears so D2H/H2D stays on
# the direct DMA path across VUMPS/env steps; pass `unregister_host = true` only on environment
# release, explicit cache reclaim, or compaction.
function _clear_dev_slot_cache!(
        c::_DevSlotCache; free::Bool = true, sync_pf::Bool = false,
        unregister_host::Bool = false, drop_lru::Bool = true
    )::Nothing
    owner = c.owner_ref.value
    if owner !== nothing
        drop_lru && MPSKit._host_env_lru_drop_owner!(owner)
        unregister_host && _unregister_host_ranges_for_owner!(objectid(owner))
    elseif _HOST_ENV_REG_RETIRED_FLAG[]
        _drain_retired_host_registrations!()
    end
    v1, v2, pv, pp, sp, do_free = @lock c.lock begin
        synced = free
        if sync_pf && (c.pf_busy || c.pf_pinned_busy || c.pf_need_use_wait)
            synced = _sync_pf_events_locked!(c; sync_dma = true, sync_use = true) && free
        end
        a = c.val1
        b = c.val2
        p = c.pf_val
        pbuf = c.pf_pinned
        sbuf = c.sync_pinned
        c.key1 = 0
        c.val1 = nothing
        c.key2 = 0
        c.val2 = nothing
        c.mru = 0x00
        c.last_task = nothing
        c.multi_task = false
        c.epoch += UInt64(1)
        c.cleared = true
        c.last_key = 0
        c.pf_key = 0
        c.pf_val = nothing
        c.pf_event = nothing
        c.pf_use_event = nothing
        c.pf_busy = false
        c.pf_pinned_busy = false
        c.pf_need_use_wait = false
        c.pf_pinned = nothing
        c.sync_pinned = nothing
        c.stage_ev0 = nothing
        c.stage_ev1 = nothing
        (a, b, p, pbuf, sbuf, synced)
    end
    do_free || return nothing
    has_gpu = !(isnothing(v1) && isnothing(v2) && isnothing(pv))
    has_pin = !(isnothing(pp) && isnothing(sp))
    (has_gpu || has_pin) || return nothing
    _cuda_ctx_isvalid(c.ctx) || return nothing
    _with_valid_ctx(c.ctx) do
        isnothing(v1) || MPSKit._free_temp_gpu_tensor!(v1)
        if !isnothing(v2) && v2 !== v1
            MPSKit._free_temp_gpu_tensor!(v2)
        end
        if !isnothing(pv) && pv !== v1 && pv !== v2
            MPSKit._free_temp_gpu_tensor!(pv)
        end
        isnothing(pp) || _free_pinned_buf!(pp)
        if !isnothing(sp) && sp !== pp
            _free_pinned_buf!(sp)
        end
    end
    return nothing
end

function _get_dev_cache(slots, ::Type{DT})::_DevSlotCache{DT} where {DT}
    owner = MPSKit._slot_container_key(slots)
    ctx = _cuda_ctx()
    ctx_id = _gemm_ctx_id(ctx)
    ckey = (ctx_id, objectid(owner), DT)
    stale = nothing
    cache = @lock _HOST_ENV_CACHE_LOCK begin
        existing = get(_HOST_ENV_DEV_CACHES, ckey, nothing)
        if !isnothing(existing) && existing.owner_ref.value === owner &&
                existing.ctx == ctx && _cuda_ctx_isvalid(existing.ctx)
            existing
        else
            if !isnothing(existing)
                stale = Any[existing]
                delete!(_HOST_ENV_DEV_CACHES, ckey)
            end
            for (k, c) in collect(_HOST_ENV_DEV_CACHES)
                if isnothing(c.owner_ref.value) || !_cuda_ctx_isvalid(c.ctx)
                    delete!(_HOST_ENV_DEV_CACHES, k)
                    stale === nothing && (stale = Any[])
                    push!(stale, c)
                end
            end
            c_new = _DevSlotCache{DT}(
                ctx, ctx_id, WeakRef(owner), ReentrantLock(),
                0, nothing, 0, nothing, 0x00, nothing, false, UInt64(0), false,
                0, 0, nothing, nothing, nothing, false, false, false, nothing, nothing,
                nothing, nothing, 0, 0,
            )
            _HOST_ENV_DEV_CACHES[ckey] = c_new
            c_new
        end
    end
    if !isnothing(stale)
        for s in stale
            _clear_dev_slot_cache!(s; sync_pf = true)
        end
    end
    return cache::_DevSlotCache{DT}
end

function _ensure_sync_pinned_locked!(cache::_DevSlotCache, need_bytes::Int)::Union{Nothing, _PinnedHostBuf{UInt8}}
    sp = cache.sync_pinned
    if isnothing(sp) || sp.freed || sp.ctx != cache.ctx || length(sp.data) < need_bytes
        if !isnothing(sp)
            _free_pinned_buf!(sp)
            cache.sync_pinned = nothing
        end
        sp = _try_alloc_pinned_u8(need_bytes)
        cache.sync_pinned = sp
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

# Collect active `(objectid(owner), slot_idx)` keys from all live `_DevSlotCache` instances
# (the 2 cached GPU slots + pending prefetch target) so LRU eviction never drops hot slots.
function _collect_host_env_active_keys!(protected::Set{Tuple{UInt, Int}})
    isempty(_HOST_ENV_DEV_CACHES) && return protected
    caches = @lock _HOST_ENV_CACHE_LOCK collect(values(_HOST_ENV_DEV_CACHES))
    for c in caches
        owner = c.owner_ref.value
        owner === nothing && continue
        oid = objectid(owner)
        k1, k2, pk = @lock c.lock (c.key1, c.key2, c.pf_key)
        k1 != 0 && push!(protected, (oid, k1))
        k2 != 0 && push!(protected, (oid, k2))
        pk != 0 && push!(protected, (oid, pk))
    end
    return protected
end

function _host_env_pinned_staging_bytes()::Int64
    isempty(_HOST_ENV_DEV_CACHES) && return Int64(0)
    caches = @lock _HOST_ENV_CACHE_LOCK collect(values(_HOST_ENV_DEV_CACHES))
    total = Int64(0)
    for c in caches
        pp, sp = @lock c.lock (c.pf_pinned, c.sync_pinned)
        if !isnothing(pp) && !pp.freed
            total += Int64(length(pp.data))
        end
        if !isnothing(sp) && !sp.freed
            total += Int64(length(sp.data))
        end
    end
    return total
end

function _total_host_env_pinned_bytes()::Int64
    return _host_env_pinned_staging_bytes() + _host_env_registered_bytes()
end

# Inspect live `HostEnvStorage` containers referenced by `_HOST_ENV_DEV_CACHES` to separate
# memory-backed host slot bytes from disk-backed (`MmapStorage`) host slot bytes (E2 MEMLOG).
function _host_env_slot_bytes_breakdown()
    isempty(_HOST_ENV_DEV_CACHES) && return (; mem_bytes = Int64(0), disk_bytes = Int64(0))
    caches = @lock _HOST_ENV_CACHE_LOCK collect(values(_HOST_ENV_DEV_CACHES))
    seen_owners = Set{UInt}()
    seen_data = IdDict{Any, Nothing}()
    mem_bytes = Int64(0)
    disk_bytes = Int64(0)
    for c in caches
        owner = c.owner_ref.value
        owner === nothing && continue
        oid = objectid(owner)
        oid in seen_owners && continue
        push!(seen_owners, oid)
        owner isa AbstractVector || continue
        for i in eachindex(owner)
            isassigned(owner, i) || continue
            t = @inbounds owner[i]
            mem_bytes, disk_bytes = _accum_host_slot_bytes(t, seen_data, mem_bytes, disk_bytes)
        end
    end
    return (; mem_bytes, disk_bytes)
end

function _accum_host_slot_bytes(t::TensorMap, seen::IdDict{Any, Nothing}, mem_b::Int64, disk_b::Int64)
    d = t.data
    d isa DenseArray || return mem_b, disk_b
    haskey(seen, d) && return mem_b, disk_b
    seen[d] = nothing
    nb = Int64(sizeof(d))
    nb > 0 || return mem_b, disk_b
    is_mm = GC.@preserve d MPSKit._is_registered_mmap_range(UInt(pointer(d)), Int(nb))
    return is_mm ? (mem_b, disk_b + nb) : (mem_b + nb, disk_b)
end
function _accum_host_slot_bytes(
        t::Union{BlockTensorMap, SparseBlockTensorMap}, seen::IdDict{Any, Nothing}, mem_b::Int64, disk_b::Int64
    )
    for b in nonzero_values(t)
        mem_b, disk_b = _accum_host_slot_bytes(b, seen, mem_b, disk_b)
    end
    return mem_b, disk_b
end
_accum_host_slot_bytes(x, seen::IdDict{Any, Nothing}, mem_b::Int64, disk_b::Int64) = (mem_b, disk_b)

# Register hooks once when `MPSKitCUDAExt` loads (called lazily on first cache lookup too).
const _HOST_ENV_LRU_HOOKS_REGISTERED = Ref{Bool}(false)
@inline function _ensure_host_env_lru_hooks!()
    _HOST_ENV_LRU_HOOKS_REGISTERED[] && return nothing
    MPSKit._HOST_ENV_ACTIVE_KEYS_HOOK[] = _collect_host_env_active_keys!
    MPSKit._HOST_ENV_PINNED_BYTES_HOOK[] = _total_host_env_pinned_bytes
    _HOST_ENV_LRU_HOOKS_REGISTERED[] = true
    return nothing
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

function _collect_host_ptrs!(ptrs::Set{UInt}, t::TensorMap)
    d = t.data
    if d isa Vector && !isempty(d)
        GC.@preserve d push!(ptrs, UInt(pointer(d)))
    end
    return ptrs
end
function _collect_host_ptrs!(ptrs::Set{UInt}, t::BlockTensorMap)
    for b in parent(t)
        _collect_host_ptrs!(ptrs, b)
    end
    return ptrs
end

function _stage_h2d_block_locked!(
        cache::_DevSlotCache, dst::TensorMap{T}, src::TensorMap{T},
        owner_id::UInt, max_bytes::Int, ntasks::Int, st::CUDA.CuStream,
        protected_ptrs::Union{Nothing, Set{UInt}},
    )::Tuple{Int, Bool} where {T}
    dd = dst.data
    sd = src.data
    nb = length(sd) * sizeof(T)
    nb == 0 && return (0, false)
    # Path A: lazy `cuMemHostRegister(PORTABLE)` direct async DMA (zero host memcpy).
    if _try_register_host_vector!(sd, owner_id, cache.ctx, cache.ctx_id, protected_ptrs)
        GC.@preserve dd sd begin
            unsafe_copyto!(
                convert(CuPtr{UInt8}, pointer(dd)),
                reinterpret(Ptr{UInt8}, pointer(sd)),
                nb;
                stream = st,
                async = true,
            )
        end
        return (nb, true)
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
                return (0, false)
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
                return (0, false)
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
                return (0, false)
            catch err
                err isa InterruptException && rethrow()
                _is_host_env_alloc_err(err) || rethrow()
            end
        end
    end
    MPSKit._copy_tensor_data!(dst, src)
    return (0, false)
end

function _stage_d2h_block_locked!(
        cache::_DevSlotCache, dst::TensorMap{T}, src::TensorMap{T},
        owner_id::UInt, max_bytes::Int, ntasks::Int, st::CUDA.CuStream,
        protected_ptrs::Union{Nothing, Set{UInt}},
    )::Tuple{Int, Bool} where {T}
    dd = dst.data
    sd = src.data
    nb = length(dd) * sizeof(T)
    nb == 0 && return (0, false)
    # Path A: lazy `cuMemHostRegister(PORTABLE)` direct async DMA (zero host memcpy).
    if _try_register_host_vector!(dd, owner_id, cache.ctx, cache.ctx_id, protected_ptrs)
        GC.@preserve dd sd begin
            unsafe_copyto!(
                reinterpret(Ptr{UInt8}, pointer(dd)),
                convert(CuPtr{UInt8}, pointer(sd)),
                nb;
                stream = st,
                async = true,
            )
        end
        return (nb, true)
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
                return (0, false)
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
                return (0, false)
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
                return (0, false)
            catch err
                err isa InterruptException && rethrow()
                _is_host_env_alloc_err(err) || rethrow()
            end
        end
    end
    MPSKit._copy_tensor_data!(dst, src)
    return (0, false)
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
        need_sync = false
        if dst isa TensorMap && src isa TensorMap
            db, ns = _stage_h2d_block_locked!(cache, dst, src, owner_id, max_bytes, ntasks, st, nothing)
            direct_bytes += db
            need_sync = ns
        elseif dst isa BlockTensorMap && src isa BlockTensorMap
            dp, spb = parent(dst), parent(src)
            protected_ptrs = _host_env_register_enabled() ? _collect_host_ptrs!(Set{UInt}(), src) : nothing
            @inbounds for i in eachindex(dp, spb)
                db, ns = _stage_h2d_block_locked!(
                    cache, dp[i], spb[i], owner_id, max_bytes, ntasks, st, protected_ptrs
                )
                direct_bytes += db
                need_sync |= ns
            end
        else
            MPSKit._copy_tensor_data!(dst, src)
        end
        need_sync && CUDA.synchronize(st)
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
        need_sync = false
        if dst_host isa TensorMap && src_dev isa TensorMap
            db, ns = _stage_d2h_block_locked!(cache, dst_host, src_dev, owner_id, max_bytes, ntasks, st, nothing)
            direct_bytes += db
            need_sync = ns
        elseif dst_host isa BlockTensorMap && src_dev isa BlockTensorMap
            dp, spb = parent(dst_host), parent(src_dev)
            protected_ptrs = _host_env_register_enabled() ? _collect_host_ptrs!(Set{UInt}(), dst_host) : nothing
            @inbounds for i in eachindex(dp, spb)
                db, ns = _stage_d2h_block_locked!(
                    cache, dp[i], spb[i], owner_id, max_bytes, ntasks, st, protected_ptrs
                )
                direct_bytes += db
                need_sync |= ns
            end
        else
            MPSKit._copy_tensor_data!(dst_host, src_dev)
        end
        need_sync && CUDA.synchronize(st)
        _record_host_env_d2h!(nbytes, time_ns() - t0, direct_bytes)
        return dst_host
    end
    r = MPSKit._copy_tensor_data!(dst_host, src_dev)
    _record_host_env_d2h!(max(nbytes, 0), time_ns() - t0, 0)
    return r
end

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
                            end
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
                                _dma_h2d_bytes!(target_val, target_pinned, 1, copy_stream, true)
                                CUDA.record(ev, copy_stream)
                                _record_host_env_h2d!(nbytes, time_ns() - t_pf0, 0)
                                cache.pf_key = next_k
                                cache.pf_busy = true
                                cache.pf_pinned_busy = true
                                cache.pf_launches += 1
                                cache.epoch += UInt64(1)
                                (free_v, free_p)
                            catch err
                                err isa InterruptException && rethrow()
                                _is_host_env_alloc_err(err) || rethrow()
                                synced_cs = _sync_host_env_copy_stream!(cache.ctx)
                                cache.pf_key = 0
                                if synced_cs
                                    cache.pf_busy = false
                                    cache.pf_pinned_busy = false
                                    (free_v, free_p)
                                else
                                    # Copy stream could not be synced; unlink buffers and let GC reclaim.
                                    cache.pf_val = nothing
                                    cache.pf_pinned = nothing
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

@inline _alloc_dev_tensor(::Type{DT}, V) where {DT <: Union{_CuEnvTensorMap, _CuEnvBlockTensorMap}} =
    DT(undef, V)
@inline _alloc_dev_tensor(::Type{DT}, V) where {DT <: _CuEnvSparseBlockTensorMap} =
    DT(undef_blocks, V)

@inline _is_oom_recoverable(err) =
    err isa CUDA.OutOfGPUMemoryError && CUDA.functional() && !_is_gemm_capturing()

function _reclaim_for_gpu_oom!(; include_shared_caches::Bool = false)::Nothing
    _reclaim_idle_gpu_caches!(; include_shared_caches)
    GC.gc(true)
    CUDA.functional() && CUDA.synchronize()
    CUDA.reclaim()
    return nothing
end

function _alloc_dev_tensor_oom(::Type{DT}, V; include_shared_caches::Bool = false)::DT where {DT}
    try
        return _alloc_dev_tensor(DT, V)
    catch err
        _is_oom_recoverable(err) || rethrow()
        _reclaim_for_gpu_oom!(; include_shared_caches)
        if include_shared_caches
            return _alloc_dev_tensor(DT, V)
        end
        try
            return _alloc_dev_tensor(DT, V)
        catch err2
            _is_oom_recoverable(err2) || rethrow()
            _reclaim_for_gpu_oom!(; include_shared_caches = true)
            return _alloc_dev_tensor(DT, V)
        end
    end
end

function _to_device_like_tensor_raw(::Type{DT}, src::TensorMap) where {DT <: _CuEnvTensorMap}
    dst = DT(undef, space(src))
    return MPSKit._copy_tensor_data!(dst, src)
end
function _to_device_like_tensor_raw(::Type{DT}, src::BlockTensorMap) where {DT <: _CuEnvBlockTensorMap}
    dst = DT(undef, space(src))
    return MPSKit._copy_tensor_data!(dst, src)
end
function _to_device_like_tensor_raw(::Type{DT}, src::SparseBlockTensorMap) where {DT <: _CuEnvSparseBlockTensorMap}
    dst = DT(undef_blocks, space(src))
    BT = eltype(DT)
    try
        for (I, b) in nonzero_pairs(src)
            dst[I] = _to_device_like_tensor_raw(BT, b)
        end
    catch
        MPSKit._free_temp_gpu_tensor!(dst)
        rethrow()
    end
    return dst
end

function _to_device_like_tensor(::Type{DT}, src; include_shared_caches::Bool = false) where {DT}
    try
        return _to_device_like_tensor_raw(DT, src)
    catch err
        _is_oom_recoverable(err) || rethrow()
        _reclaim_for_gpu_oom!(; include_shared_caches)
        if include_shared_caches
            return _to_device_like_tensor_raw(DT, src)
        end
        try
            return _to_device_like_tensor_raw(DT, src)
        catch err2
            _is_oom_recoverable(err2) || rethrow()
            _reclaim_for_gpu_oom!(; include_shared_caches = true)
            return _to_device_like_tensor_raw(DT, src)
        end
    end
end

@inline _can_reuse_dev_tensor(old::TensorMap, src::TensorMap) = space(old) == space(src)
@inline _can_reuse_dev_tensor(old::BlockTensorMap, src::BlockTensorMap) = space(old) == space(src)
@inline _can_reuse_dev_tensor(_, _) = false

@inline _can_reuse_dev_space(old::Union{_CuEnvTensorMap, _CuEnvBlockTensorMap}, V) = space(old) == V
@inline _can_reuse_dev_space(_, _) = false

@inline _can_copy_host_inplace(y_host::TensorMap{T}, x_dev::TensorMap{T}) where {T} =
    space(y_host) == space(x_dev)
@inline _can_copy_host_inplace(
    y_host::BlockTensorMap{<:TensorMap{T}, T}, x_dev::BlockTensorMap{<:TensorMap{T}, T}
) where {T} = space(y_host) == space(x_dev)
@inline _can_copy_host_inplace(_, _) = false

function _write_through_host!(
        backing::MPSKit.EnvironmentStorage, slots, i, x_dev,
        cache::Union{Nothing, _DevSlotCache} = nothing,
    )
    k = MPSKit._canonical_slot_index(slots, i)
    y_host = @inbounds slots[i]
    if _can_copy_host_inplace(y_host, x_dev)
        if isnothing(cache)
            MPSKit._copy_tensor_data!(y_host, x_dev)
            MPSKit._host_env_after_write!(MPSKit._slot_container_key(slots), k, y_host)
        else
            _copy_dev_to_host_sync_locked!(cache, y_host, x_dev, slots, k)
        end
    else
        _unregister_host_tensor!(y_host)
        h_new = MPSKit._to_host_tensor(backing, x_dev)
        @inbounds slots[i] = h_new
        MPSKit._host_env_after_write!(MPSKit._slot_container_key(slots), k, h_new)
    end
    return nothing
end

# Write through ONLY a single block `block_idx` of `slots[i]` (avoiding O(vsize) full-slot
# D2H write-amplification when only one MPO level changed). Caller must hold `cache.lock`
# when `cache !== nothing`.
function _write_through_host_block!(
        backing::MPSKit.EnvironmentStorage, slots, i, block_idx::Int, x_block::_CuEnvTensorMap,
        cache::Union{Nothing, _DevSlotCache} = nothing,
    )
    k = MPSKit._canonical_slot_index(slots, i)
    h_full = @inbounds slots[i]
    h_blk = h_full[block_idx]
    if _can_copy_host_inplace(h_blk, x_block)
        if isnothing(cache)
            MPSKit._copy_tensor_data!(h_blk, x_block)
            MPSKit._host_env_after_write!(MPSKit._slot_container_key(slots), k, h_full)
        else
            _copy_dev_to_host_sync_locked_impl!(cache, h_blk, x_block)
            MPSKit._host_env_after_write!(MPSKit._slot_container_key(slots), k, h_full)
        end
    elseif space(h_blk) == space(x_block)
        copy!(h_blk, MPSKit._to_host_tensor(MPSKit.MemoryStorage(), x_block))
        MPSKit._host_env_after_write!(MPSKit._slot_container_key(slots), k, h_full)
    else
        _unregister_host_tensor!(h_blk)
        h_full[block_idx] = MPSKit._to_host_tensor(backing, x_block)
        MPSKit._host_env_after_write!(MPSKit._slot_container_key(slots), k, h_full)
    end
    return nothing
end

# Caller must hold `cache.lock`. Returns `(dev_val, to_free)` where `to_free` should be freed
# outside `cache.lock` (always `nothing` when `multi_task` is active).
function _put_dev_slot_locked!(cache::_DevSlotCache{DT}, k::Int, dev_val::DT) where {DT}
    multi = _note_task_locked!(cache)
    old = nothing
    if cache.key1 == k
        old = cache.val1
        cache.val1 = dev_val
        cache.mru = 0x01
    elseif cache.key2 == k
        old = cache.val2
        cache.val2 = dev_val
        cache.mru = 0x02
    elseif cache.key1 == 0 || isnothing(cache.val1)
        cache.key1 = k
        cache.val1 = dev_val
        cache.mru = 0x01
    elseif cache.key2 == 0 || isnothing(cache.val2)
        cache.key2 = k
        cache.val2 = dev_val
        cache.mru = 0x02
    elseif cache.mru == 0x01
        old = cache.val2
        cache.key2 = k
        cache.val2 = dev_val
        cache.mru = 0x02
    else
        old = cache.val1
        cache.key1 = k
        cache.val1 = dev_val
        cache.mru = 0x01
    end
    cache.epoch += UInt64(1)
    to_free = (!multi && !isnothing(old) && old !== dev_val) ? old : nothing
    return dev_val, to_free
end

# Caller must hold `cache.lock`. Detach a destination slot for `k` without allocating on GPU
# while holding `cache.lock`. Returns `(reused_or_nothing, to_free)`.
function _detach_dev_dst_locked!(cache::_DevSlotCache{DT}, k::Int, V, src) where {DT}
    multi = _note_task_locked!(cache)
    if cache.key1 == k
        v = cache.val1
        if !isnothing(v) && v !== src
            cache.key1 = 0
            cache.val1 = nothing
            cache.epoch += UInt64(1)
            if !multi
                _can_reuse_dev_space(v, V) && return v, nothing
                return nothing, v
            end
        end
        return nothing, nothing
    elseif cache.key2 == k
        v = cache.val2
        if !isnothing(v) && v !== src
            cache.key2 = 0
            cache.val2 = nothing
            cache.epoch += UInt64(1)
            if !multi
                _can_reuse_dev_space(v, V) && return v, nothing
                return nothing, v
            end
        end
        return nothing, nothing
    elseif cache.key1 == 0 || isnothing(cache.val1) || cache.key2 == 0 || isnothing(cache.val2)
        return nothing, nothing
    else
        ev = (cache.val1 === src) ? 0x02 : ((cache.val2 === src) ? 0x01 : (cache.mru == 0x01 ? 0x02 : 0x01))
        if ev == 0x01
            old = cache.val1
            cache.key1 = 0
            cache.val1 = nothing
        else
            old = cache.val2
            cache.key2 = 0
            cache.val2 = nothing
        end
        cache.epoch += UInt64(1)
        if !multi && !isnothing(old) && old !== src
            _can_reuse_dev_space(old, V) && return old, nothing
            return nothing, old
        end
        return nothing, nothing
    end
end

function _acquire_dev_dst!(cache::_DevSlotCache{DT}, k::Int, V, src)::DT where {DT}
    reused, to_free = @lock cache.lock _detach_dev_dst_locked!(cache, k, V, src)
    isnothing(to_free) || MPSKit._free_temp_gpu_tensor!(to_free)
    !isnothing(reused) && return reused::DT
    return _alloc_dev_tensor_oom(DT, V; include_shared_caches = false)
end

function _get_dev_slot_sparse(slots, i, k::Int, ::Type{DT})::DT where {DT <: _CuEnvSparseBlockTensorMap}
    for attempt in 1:3
        cache = _get_dev_cache(slots, DT)
        hit, to_free = @lock cache.lock begin
            multi = _note_task_locked!(cache)
            if cache.key1 == k && !isnothing(cache.val1)
                cache.mru = 0x01
                (cache.val1::DT, nothing)
            elseif cache.key2 == k && !isnothing(cache.val2)
                cache.mru = 0x02
                (cache.val2::DT, nothing)
            else
                tf = nothing
                if !(cache.key1 == 0 || isnothing(cache.val1) || cache.key2 == 0 || isnothing(cache.val2))
                    if cache.mru == 0x01
                        old = cache.val2::DT
                        cache.key2 = 0
                        cache.val2 = nothing
                        cache.epoch += UInt64(1)
                        multi || (tf = old)
                    else
                        old = cache.val1::DT
                        cache.key1 = 0
                        cache.val1 = nothing
                        cache.epoch += UInt64(1)
                        multi || (tf = old)
                    end
                end
                (nothing, tf)
            end
        end
        !isnothing(hit) && return hit::DT
        isnothing(to_free) || MPSKit._free_temp_gpu_tensor!(to_free)
        need_reclaim = false
        res = @lock cache.lock begin
            _note_task_locked!(cache)
            if cache.key1 == k && !isnothing(cache.val1)
                cache.mru = 0x01
                (cache.val1::DT, nothing)
            elseif cache.key2 == k && !isnothing(cache.val2)
                cache.mru = 0x02
                (cache.val2::DT, nothing)
            else
                try
                    v = _to_device_like_tensor_raw(DT, @inbounds slots[i])
                    if cache.cleared
                        (v, nothing)
                    else
                        _put_dev_slot_locked!(cache, k, v)
                    end
                catch err
                    if attempt <= 2 && _is_oom_recoverable(err)
                        need_reclaim = true
                        (nothing, nothing)
                    else
                        rethrow()
                    end
                end
            end
        end
        if need_reclaim
            _reclaim_for_gpu_oom!(; include_shared_caches = (attempt == 2))
            continue
        end
        dv, tf2 = res
        isnothing(tf2) || MPSKit._free_temp_gpu_tensor!(tf2)
        return dv::DT
    end
    error("unreachable: _get_dev_slot_sparse retry loop exhausted")
end

function MPSKit._get_dev_slot(
        ::MPSKit.HostEnvStorage, slots, i, ::Type{DT}
    )::DT where {DT <: _CuEnvTensor}
    k = MPSKit._canonical_slot_index(slots, i)
    DT <: _CuEnvSparseBlockTensorMap && return _get_dev_slot_sparse(slots, i, k, DT)
    capturing = _is_host_env_capturing()
    # Lock 1: hit check (including 1-step prefetch hit), in-place reuse, or detach LRU slot and
    # read only `space(slots[i])`. Allocation (and any OOM reclaim/GC) stays outside `cache.lock`,
    # while H2D copy runs inside Lock 2 so it never races with `_write_through_host!` or returns
    # stale data.
    for attempt in 1:4
        cache = _get_dev_cache(slots, DT)
        hit, need_space, to_free, to_free_pf, prev_k, do_pf = @lock cache.lock begin
            multi = _note_task_locked!(cache)
            if cache.key1 == k && !isnothing(cache.val1)
                cache.mru = 0x01
                pk = cache.last_key
                k != pk && (cache.last_key = k)
                (cache.val1::DT, nothing, nothing, nothing, pk, !multi && !capturing && k != pk)
            elseif cache.key2 == k && !isnothing(cache.val2)
                cache.mru = 0x02
                pk = cache.last_key
                k != pk && (cache.last_key = k)
                (cache.val2::DT, nothing, nothing, nothing, pk, !multi && !capturing && k != pk)
            elseif !multi && !capturing && cache.pf_key == k && !isnothing(cache.pf_val)
                h = @inbounds slots[i]
                pv = cache.pf_val::DT
                if _can_reuse_dev_tensor(pv, h)
                    ev = cache.pf_event
                    compute_stream = CUDA.stream()
                    if !isnothing(ev) && cache.pf_busy
                        CUDA.wait(ev, compute_stream)
                    end
                    cache.pf_busy = false
                    cache.pf_key = 0
                    cache.pf_hits += 1
                    cache.epoch += UInt64(1)
                    if cache.key1 == 0 || isnothing(cache.val1)
                        cache.key1 = k
                        cache.val1 = pv
                        cache.mru = 0x01
                        cache.pf_val = nothing
                    elseif cache.key2 == 0 || isnothing(cache.val2)
                        cache.key2 = k
                        cache.val2 = pv
                        cache.mru = 0x02
                        cache.pf_val = nothing
                    elseif cache.mru == 0x01
                        evicted = cache.val2
                        cache.key2 = k
                        cache.val2 = pv
                        cache.mru = 0x02
                        cache.pf_val = evicted
                        if !isnothing(evicted)
                            uev = _ensure_event_locked(cache.pf_use_event, cache.ctx)
                            if !isnothing(uev)
                                cache.pf_use_event = uev
                                CUDA.record(uev, compute_stream)
                                cache.pf_need_use_wait = true
                            else
                                cache.pf_val = nothing
                                cache.pf_need_use_wait = false
                            end
                        end
                    else
                        evicted = cache.val1
                        cache.key1 = k
                        cache.val1 = pv
                        cache.mru = 0x01
                        cache.pf_val = evicted
                        if !isnothing(evicted)
                            uev = _ensure_event_locked(cache.pf_use_event, cache.ctx)
                            if !isnothing(uev)
                                cache.pf_use_event = uev
                                CUDA.record(uev, compute_stream)
                                cache.pf_need_use_wait = true
                            else
                                cache.pf_val = nothing
                                cache.pf_need_use_wait = false
                            end
                        end
                    end
                    pk = cache.last_key
                    k != pk && (cache.last_key = k)
                    (pv, nothing, nothing, nothing, pk, true)
                else
                    stale_pv = _invalidate_pf_key_locked!(cache, k)
                    if cache.key1 == 0 || isnothing(cache.val1) || cache.key2 == 0 || isnothing(cache.val2)
                        (nothing, space(h), nothing, stale_pv, 0, false)
                    elseif cache.mru == 0x01
                        old = cache.val2::DT
                        if _can_reuse_dev_tensor(old, h)
                            cache.key2 = 0
                            _copy_host_to_dev_sync_locked!(cache, old, h, slots, k)
                            cache.key2 = k
                            cache.epoch += UInt64(1)
                            cache.mru = 0x02
                            pk = cache.last_key
                            k != pk && (cache.last_key = k)
                            (old, nothing, nothing, stale_pv, pk, k != pk)
                        else
                            cache.key2 = 0
                            cache.val2 = nothing
                            cache.epoch += UInt64(1)
                            (nothing, space(h), old, stale_pv, 0, false)
                        end
                    else
                        old = cache.val1::DT
                        if _can_reuse_dev_tensor(old, h)
                            cache.key1 = 0
                            _copy_host_to_dev_sync_locked!(cache, old, h, slots, k)
                            cache.key1 = k
                            cache.epoch += UInt64(1)
                            cache.mru = 0x01
                            pk = cache.last_key
                            k != pk && (cache.last_key = k)
                            (old, nothing, nothing, stale_pv, pk, k != pk)
                        else
                            cache.key1 = 0
                            cache.val1 = nothing
                            cache.epoch += UInt64(1)
                            (nothing, space(h), old, stale_pv, 0, false)
                        end
                    end
                end
            else
                h = @inbounds slots[i]
                if cache.key1 == 0 || isnothing(cache.val1) || cache.key2 == 0 || isnothing(cache.val2)
                    (nothing, space(h), nothing, nothing, 0, false)
                elseif cache.mru == 0x01
                    old = cache.val2::DT
                    if !multi && _can_reuse_dev_tensor(old, h)
                        stale_pf = _invalidate_pf_key_locked!(cache, k)
                        cache.key2 = 0
                        _copy_host_to_dev_sync_locked!(cache, old, h, slots, k)
                        cache.key2 = k
                        cache.epoch += UInt64(1)
                        cache.mru = 0x02
                        pk = cache.last_key
                        k != pk && (cache.last_key = k)
                        (old, nothing, nothing, stale_pf, pk, !capturing && k != pk)
                    else
                        cache.key2 = 0
                        cache.val2 = nothing
                        cache.epoch += UInt64(1)
                        (nothing, space(h), multi ? nothing : old, nothing, 0, false)
                    end
                else
                    old = cache.val1::DT
                    if !multi && _can_reuse_dev_tensor(old, h)
                        stale_pf = _invalidate_pf_key_locked!(cache, k)
                        cache.key1 = 0
                        _copy_host_to_dev_sync_locked!(cache, old, h, slots, k)
                        cache.key1 = k
                        cache.epoch += UInt64(1)
                        cache.mru = 0x01
                        pk = cache.last_key
                        k != pk && (cache.last_key = k)
                        (old, nothing, nothing, stale_pf, pk, !capturing && k != pk)
                    else
                        cache.key1 = 0
                        cache.val1 = nothing
                        cache.epoch += UInt64(1)
                        (nothing, space(h), multi ? nothing : old, nothing, 0, false)
                    end
                end
            end
        end
        isnothing(to_free) || MPSKit._free_temp_gpu_tensor!(to_free)
        if !isnothing(to_free_pf) && to_free_pf !== to_free
            MPSKit._free_temp_gpu_tensor!(to_free_pf)
        end
        if !isnothing(hit)
            do_pf && _maybe_prefetch_next!(cache, slots, k, prev_k)
            return hit::DT
        end
        V = something(need_space)
        v = _alloc_dev_tensor_oom(DT, V; include_shared_caches = false)
        res, to_free2, to_free_pf2, retry, prev_k2, do_pf2 = @lock cache.lock begin
            multi2 = _note_task_locked!(cache)
            if cache.key1 == k && !isnothing(cache.val1)
                cache.mru = 0x01
                pk = cache.last_key
                k != pk && (cache.last_key = k)
                (cache.val1::DT, v, nothing, false, pk, !multi2 && !capturing && k != pk)
            elseif cache.key2 == k && !isnothing(cache.val2)
                cache.mru = 0x02
                pk = cache.last_key
                k != pk && (cache.last_key = k)
                (cache.val2::DT, v, nothing, false, pk, !multi2 && !capturing && k != pk)
            else
                h_cur = @inbounds slots[i]
                if space(h_cur) != V
                    (nothing, v, nothing, true, 0, false)
                else
                    copied = try
                        _copy_host_to_dev_sync_locked!(cache, v, h_cur, slots, k)
                        true
                    catch
                        MPSKit._free_temp_gpu_tensor!(v)
                        rethrow()
                    end
                    if cache.cleared
                        (copied ? v : nothing, nothing, nothing, false, 0, false)
                    else
                        pfo = _invalidate_pf_key_locked!(cache, k)
                        dv, tf = _put_dev_slot_locked!(cache, k, v)
                        pk = cache.last_key
                        k != pk && (cache.last_key = k)
                        (dv, tf, pfo, false, pk, !multi2 && !capturing && k != pk)
                    end
                end
            end
        end
        isnothing(to_free2) || MPSKit._free_temp_gpu_tensor!(to_free2)
        if !isnothing(to_free_pf2) && to_free_pf2 !== to_free2
            MPSKit._free_temp_gpu_tensor!(to_free_pf2)
        end
        if !retry
            do_pf2 && _maybe_prefetch_next!(cache, slots, k, prev_k2)
            return res::DT
        end
    end
    # Bounded fallback under extreme concurrent space churn: copy under fresh cache lock without caching.
    cache_fb = _get_dev_cache(slots, DT)
    h_fb = @lock cache_fb.lock deepcopy(@inbounds slots[i])
    return _to_device_like_tensor(DT, h_fb; include_shared_caches = false)
end

function MPSKit._set_dev_slot!(
        storage::MPSKit.HostEnvStorage, slots, i, x::_CuEnvTensor
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(x))
    x_dev = (x isa DT ? x : convert(DT, x))::DT
    res = nothing
    try
        cache = _get_dev_cache(slots, DT)
        k = MPSKit._canonical_slot_index(slots, i)
        hit, pf_free = @lock cache.lock begin
            _note_task_locked!(cache)
            pf_old = _invalidate_pf_key_locked!(cache, k)
            if cache.key1 == k && cache.val1 === x_dev
                _write_through_host!(storage.backing, slots, i, x_dev, cache)
                cache.epoch += UInt64(1)
                cache.mru = 0x01
                (x_dev, pf_old)
            elseif cache.key2 == k && cache.val2 === x_dev
                _write_through_host!(storage.backing, slots, i, x_dev, cache)
                cache.epoch += UInt64(1)
                cache.mru = 0x02
                (x_dev, pf_old)
            else
                (nothing, pf_old)
            end
        end
        (!isnothing(pf_free) && pf_free !== x_dev) && MPSKit._free_temp_gpu_tensor!(pf_free)
        res = if !isnothing(hit)
            hit::DT
        else
            # External caller-owned tensor: never store `x_dev` directly in `_DevSlotCache` so
            # future evictions/reuses cannot mutate or free the caller's GPU buffer.
            dst = if DT <: _CuEnvSparseBlockTensorMap
                try
                    copy(x_dev)::DT
                catch err
                    _is_oom_recoverable(err) || rethrow()
                    _reclaim_for_gpu_oom!(; include_shared_caches = false)
                    try
                        copy(x_dev)::DT
                    catch err2
                        _is_oom_recoverable(err2) || rethrow()
                        _reclaim_for_gpu_oom!(; include_shared_caches = true)
                        copy(x_dev)::DT
                    end
                end
            else
                d = _acquire_dev_dst!(cache, k, space(x_dev), nothing)
                try
                    MPSKit._copy_tensor_data!(d, x_dev)
                catch
                    MPSKit._free_temp_gpu_tensor!(d)
                    rethrow()
                end
                d
            end
            committed, to_free2, pf_free2 = @lock cache.lock begin
                pfo = _invalidate_pf_key_locked!(cache, k)
                _write_through_host!(storage.backing, slots, i, x_dev, cache)
                c, tf = _put_dev_slot_locked!(cache, k, dst)
                (c, tf, pfo)
            end
            (!isnothing(to_free2) && to_free2 !== x_dev) && MPSKit._free_temp_gpu_tensor!(to_free2)
            (!isnothing(pf_free2) && pf_free2 !== x_dev && pf_free2 !== to_free2) &&
                MPSKit._free_temp_gpu_tensor!(pf_free2)
            committed
        end
        return res::DT
    finally
        if x_dev !== x && x_dev !== res
            MPSKit._free_temp_gpu_tensor!(x_dev)
        end
    end
end

function MPSKit._update_dev_slot!(
        storage::MPSKit.HostEnvStorage, slots, i, T, x::_CuEnvTensor
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(x))
    if T isa MPSKit.SingleTransferMatrix && x isa Union{TensorMap, BlockTensorMap}
        W = MPSKit._transfer_space(T, space(x))
        if !isnothing(W)
            Ty = MPSKit._transfer_scalartype(x, T.middle, T.above, T.below)
            TT = MPSKit._transfer_tensortype(W, TensorKit.similarstoragetype(TensorKit.storagetype(x), Ty))
            if DT <: TT
                cache = _get_dev_cache(slots, DT)
                k = MPSKit._canonical_slot_index(slots, i)
                y = _acquire_dev_dst!(cache, k, W, x)
                try
                    MPSKit._apply_inplace!(y, T, x)
                catch
                    MPSKit._free_temp_gpu_tensor!(y)
                    rethrow()
                end
                res, tf2, pf_free = @lock cache.lock begin
                    pfo = _invalidate_pf_key_locked!(cache, k)
                    _write_through_host!(storage.backing, slots, i, y, cache)
                    c, tf = _put_dev_slot_locked!(cache, k, y)
                    (c, tf, pfo)
                end
                isnothing(tf2) || MPSKit._free_temp_gpu_tensor!(tf2)
                isnothing(pf_free) || MPSKit._free_temp_gpu_tensor!(pf_free)
                return res::DT
            end
        end
    end
    tmp = T(x)
    res = MPSKit._set_dev_slot!(storage, slots, i, tmp)
    tmp !== res && MPSKit._free_temp_gpu_tensor!(tmp)
    return res
end

function MPSKit._update_qp_right_dev_slot!(
        storage::MPSKit.HostEnvStorage, slots, dst_idx, GBR::_CuEnvTensor, GR, O, A_prop, B, Ab, α;
        backend, allocator
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(GBR))
    if GBR isa Union{TensorMap, BlockTensorMap}
        V = MPSKit._transfer_right_space(space(GBR), O, A_prop, Ab)
        if !isnothing(V) && MPSKit._transfer_right_space(space(GR), O, B, Ab) == V
            T_out = promote_type(
                MPSKit._transfer_scalartype(GBR, O, A_prop, Ab),
                MPSKit._transfer_scalartype(GR, O, B, Ab),
                typeof(α),
            )
            TT = MPSKit._transfer_tensortype(V, TensorKit.similarstoragetype(TensorKit.storagetype(GBR), T_out))
            if DT <: TT
                cache = _get_dev_cache(slots, DT)
                k = MPSKit._canonical_slot_index(slots, dst_idx)
                y = _acquire_dev_dst!(cache, k, V, GBR)
                try
                    MPSKit.transfer_right!(y, GBR, O, A_prop, Ab, α, Zero(); backend, allocator)
                    MPSKit.transfer_right!(y, GR, O, B, Ab, α, One(); backend, allocator)
                catch
                    MPSKit._free_temp_gpu_tensor!(y)
                    rethrow()
                end
                res, tf2, pf_free = @lock cache.lock begin
                    pfo = _invalidate_pf_key_locked!(cache, k)
                    _write_through_host!(storage.backing, slots, dst_idx, y, cache)
                    c, tf = _put_dev_slot_locked!(cache, k, y)
                    (c, tf, pfo)
                end
                isnothing(tf2) || MPSKit._free_temp_gpu_tensor!(tf2)
                isnothing(pf_free) || MPSKit._free_temp_gpu_tensor!(pf_free)
                return res::DT
            end
        end
    end
    GBR′ = MPSKit._qp_transfer_right(GBR, GR, O, A_prop, B, Ab, α; backend, allocator)
    res = MPSKit._set_dev_slot!(storage, slots, dst_idx, GBR′)
    GBR′ !== res && MPSKit._free_temp_gpu_tensor!(GBR′)
    return res
end

function MPSKit._zero_dev_slot!(
        ::MPSKit.HostEnvStorage, slots, idx, ::Type{DT}
    )::DT where {DT <: _CuEnvTensor}
    cache = _get_dev_cache(slots, DT)
    k = MPSKit._canonical_slot_index(slots, idx)
    reused, target_space, pf_free = @lock cache.lock begin
        multi = _note_task_locked!(cache)
        pf_old = _invalidate_pf_key_locked!(cache, k)
        ht = @inbounds slots[idx]
        if !multi && cache.key1 == k && !isnothing(cache.val1) && _can_reuse_dev_tensor(cache.val1::DT, ht)
            v = cache.val1::DT
            zerovector!(v)
            cache.epoch += UInt64(1)
            cache.mru = 0x01
            (v, nothing, pf_old)
        elseif !multi && cache.key2 == k && !isnothing(cache.val2) && _can_reuse_dev_tensor(cache.val2::DT, ht)
            v = cache.val2::DT
            zerovector!(v)
            cache.epoch += UInt64(1)
            cache.mru = 0x02
            (v, nothing, pf_old)
        else
            (nothing, space(ht), pf_old)
        end
    end
    isnothing(pf_free) || MPSKit._free_temp_gpu_tensor!(pf_free)
    !isnothing(reused) && return reused::DT
    v = _acquire_dev_dst!(cache, k, something(target_space), nothing)
    try
        zerovector!(v)
    catch
        MPSKit._free_temp_gpu_tensor!(v)
        rethrow()
    end
    committed, to_free2, pf_free2 = @lock cache.lock begin
        pfo = _invalidate_pf_key_locked!(cache, k)
        c, tf = _put_dev_slot_locked!(cache, k, v)
        (c, tf, pfo)
    end
    isnothing(to_free2) || MPSKit._free_temp_gpu_tensor!(to_free2)
    isnothing(pf_free2) || MPSKit._free_temp_gpu_tensor!(pf_free2)
    return committed::DT
end

function _clear_host_env_dev_caches_ext!(
        slots; unregister_host::Bool = false, drop_lru::Bool = true
    )::Nothing
    CUDA.functional() && _is_host_env_capturing() && return nothing
    if isempty(_HOST_ENV_DEV_CACHES) &&
            (!unregister_host || (isempty(_HOST_ENV_REG_MAP) && !_HOST_ENV_REG_RETIRED_FLAG[]))
        return nothing
    end
    ids = Set{UInt}()
    for (c, _) in slots
        owner = MPSKit._slot_container_key(c)
        oid = objectid(owner)
        if !(oid in ids)
            push!(ids, oid)
            drop_lru && MPSKit._host_env_lru_drop_owner!(owner)
        end
    end
    isempty(ids) && return nothing
    evicted = Any[]
    @lock _HOST_ENV_CACHE_LOCK begin
        for (k, c) in collect(_HOST_ENV_DEV_CACHES)
            if (k[2] in ids) || isnothing(c.owner_ref.value) || !_cuda_ctx_isvalid(c.ctx)
                delete!(_HOST_ENV_DEV_CACHES, k)
                push!(evicted, c)
            end
        end
    end
    if !isempty(evicted)
        ctxs = CUDA.CuContext[]
        _collect_valid_ctxs!(ctxs, evicted)
        synced = CUDA.CuContext[]
        for ctx in ctxs
            cs_ok = _sync_host_env_copy_stream!(ctx)
            ctx_ok = _sync_context!(ctx)
            (cs_ok && ctx_ok) && push!(synced, ctx)
        end
        # Only free the device tensors and pinned buffers of contexts that synced, such that no
        # pending kernel or async DMA still uses them; caches on contexts that did not sync are only
        # unlinked, and their buffers left to the garbage collector.
        for c in evicted
            _clear_dev_slot_cache!(c; free = any(==(c.ctx), synced), unregister_host, drop_lru)
        end
    end
    if unregister_host
        for oid in ids
            _unregister_host_ranges_for_owner!(oid)
        end
    end
    return nothing
end

# Evict device cache slots not in `keep` (`nothing` evicts `val1`, `val2`, and `pf_val`;
# an integer site key keeps only that canonical slot and evicts the other slot + `pf_val`).
# Keeps the `_DevSlotCache` struct and its host pinned staging buffers registered so
# subsequent write-throughs reuse `sync_pinned` without reallocating pinned memory.
function _trim_host_env_dev_cache_ext!(slots; keep = nothing)::Nothing
    CUDA.functional() && _is_host_env_capturing() && return nothing
    isempty(_HOST_ENV_DEV_CACHES) && return nothing
    owner = MPSKit._slot_container_key(slots)
    oid = objectid(owner)
    keep_k = isnothing(keep) ? 0 : MPSKit._canonical_slot_index(slots, Int(keep))
    matches = nothing
    @lock _HOST_ENV_CACHE_LOCK begin
        for (ckey, c) in _HOST_ENV_DEV_CACHES
            ckey[2] == oid || continue
            c.owner_ref.value === owner || continue
            matches === nothing && (matches = Any[])
            push!(matches, c)
        end
    end
    isnothing(matches) && return nothing
    to_free = nothing
    for c in matches
        v1_f, v2_f, pf_f, kept = @lock c.lock begin
            multi = _note_task_locked!(c)
            synced_pf = _sync_pf_events_locked!(c; sync_dma = true, sync_use = !multi)
            pf_old = c.pf_val
            c.pf_key = 0
            c.pf_val = nothing
            c.pf_busy = false
            c.pf_pinned_busy = false
            c.pf_need_use_wait = false
            pff = (!multi && synced_pf && !isnothing(pf_old)) ? pf_old : nothing

            v1f = nothing
            v2f = nothing
            kept_val = nothing
            if c.key1 != 0 && (keep_k == 0 || c.key1 != keep_k)
                old1 = c.val1
                c.key1 = 0
                c.val1 = nothing
                (!multi && !isnothing(old1)) && (v1f = old1)
            elseif c.key1 != 0
                kept_val = c.val1
            end
            if c.key2 != 0 && (keep_k == 0 || c.key2 != keep_k)
                old2 = c.val2
                c.key2 = 0
                c.val2 = nothing
                (!multi && !isnothing(old2)) && (v2f = old2)
            elseif c.key2 != 0
                kept_val = c.val2
            end
            if c.key1 != 0 && !isnothing(c.val1)
                c.mru = 0x01
            elseif c.key2 != 0 && !isnothing(c.val2)
                c.mru = 0x02
            else
                c.mru = 0x00
            end
            c.last_key = keep_k
            c.epoch += UInt64(1)
            (v1f, v2f, pff, kept_val)
        end
        if !isnothing(v1_f) && v1_f !== kept
            to_free === nothing && (to_free = Tuple{CUDA.CuContext, Any}[])
            push!(to_free, (c.ctx, v1_f))
        end
        if !isnothing(v2_f) && v2_f !== kept && v2_f !== v1_f
            to_free === nothing && (to_free = Tuple{CUDA.CuContext, Any}[])
            push!(to_free, (c.ctx, v2_f))
        end
        if !isnothing(pf_f) && pf_f !== kept && pf_f !== v1_f && pf_f !== v2_f
            to_free === nothing && (to_free = Tuple{CUDA.CuContext, Any}[])
            push!(to_free, (c.ctx, pf_f))
        end
    end
    if !isnothing(to_free)
        for (ctx, v) in to_free
            _cuda_ctx_isvalid(ctx) && _with_valid_ctx(() -> MPSKit._free_temp_gpu_tensor!(v), ctx)
        end
    end
    return nothing
end

# Write through a single MPO-level block `x_block` into host `slots[site][block_idx]` and
# keep any cached GPU slot for `site` coherent without staging or rewriting untouched levels.
function _set_dev_slot_block_ext!(
        storage::MPSKit.HostEnvStorage, slots, site, block_idx::Int, x_block::_CuEnvTensorMap
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(x_block))
    cache = _get_dev_cache(slots, DT)
    k = MPSKit._canonical_slot_index(slots, site)
    evicted_slot, pf_free = @lock cache.lock begin
        multi = _note_task_locked!(cache)
        pf_old = _invalidate_pf_key_locked!(cache, k)
        _write_through_host_block!(storage.backing, slots, site, block_idx, x_block, cache)
        ev = nothing
        if cache.key1 == k && !isnothing(cache.val1)
            dev_blk = cache.val1[block_idx]
            if dev_blk !== x_block
                if typeof(dev_blk) === typeof(x_block) && space(dev_blk) == space(x_block)
                    MPSKit._copy_tensor_data!(dev_blk, x_block)
                    cache.mru = 0x01
                else
                    old = cache.val1
                    cache.key1 = 0
                    cache.val1 = nothing
                    multi || (ev = old)
                end
            else
                cache.mru = 0x01
            end
        elseif cache.key2 == k && !isnothing(cache.val2)
            dev_blk = cache.val2[block_idx]
            if dev_blk !== x_block
                if typeof(dev_blk) === typeof(x_block) && space(dev_blk) == space(x_block)
                    MPSKit._copy_tensor_data!(dev_blk, x_block)
                    cache.mru = 0x02
                else
                    old = cache.val2
                    cache.key2 = 0
                    cache.val2 = nothing
                    multi || (ev = old)
                end
            else
                cache.mru = 0x02
            end
        end
        cache.epoch += UInt64(1)
        (ev, pf_old)
    end
    (!isnothing(evicted_slot) && evicted_slot !== x_block) &&
        MPSKit._free_temp_gpu_tensor!(evicted_slot)
    (!isnothing(pf_free) && pf_free !== x_block && pf_free !== evicted_slot) &&
        MPSKit._free_temp_gpu_tensor!(pf_free)
    return x_block
end

# Zero host `slots[site][block_idx]` directly (no D2H transfer and no write-amplification to
# other levels) and invalidate any pending prefetch for `site`. Assumes `dev_slot[block_idx]`
# was already zeroed on device.
function _zero_dev_slot_block_ext!(
        ::MPSKit.HostEnvStorage, slots, site, block_idx::Int, dev_slot::_CuEnvTensor
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(dev_slot))
    cache = _get_dev_cache(slots, DT)
    k = MPSKit._canonical_slot_index(slots, site)
    pf_free = @lock cache.lock begin
        _note_task_locked!(cache)
        pf_old = _invalidate_pf_key_locked!(cache, k)
        zerovector!((@inbounds slots[site])[block_idx])
        if cache.key1 == k && !isnothing(cache.val1)
            cache.val1 === dev_slot || zerovector!(cache.val1[block_idx])
            cache.mru = 0x01
        elseif cache.key2 == k && !isnothing(cache.val2)
            cache.val2 === dev_slot || zerovector!(cache.val2[block_idx])
            cache.mru = 0x02
        end
        cache.epoch += UInt64(1)
        pf_old
    end
    (!isnothing(pf_free) && pf_free !== dev_slot) && MPSKit._free_temp_gpu_tensor!(pf_free)
    return dev_slot[block_idx]
end

@inline function _invalidate_host_env_dev_slot_ext!(slots, i)::Nothing
    isempty(_HOST_ENV_DEV_CACHES) && return nothing
    return _invalidate_host_env_dev_slot_slow!(slots, i)
end

@noinline function _invalidate_host_env_dev_slot_slow!(slots, i)::Nothing
    owner = MPSKit._slot_container_key(slots)
    oid = objectid(owner)
    k = MPSKit._canonical_slot_index(slots, i)
    matches = nothing
    @lock _HOST_ENV_CACHE_LOCK begin
        for (ckey, c) in _HOST_ENV_DEV_CACHES
            ckey[2] == oid || continue
            c.owner_ref.value === owner || continue
            matches === nothing && (matches = Any[])
            push!(matches, c)
        end
    end
    isnothing(matches) && return nothing
    to_free = nothing
    for c in matches
        v, pv = @lock c.lock begin
            multi = _note_task_locked!(c)
            pf_old = _invalidate_pf_key_locked!(c, k)
            v_old = if c.key1 == k
                old = c.val1
                c.key1 = 0
                c.val1 = nothing
                c.epoch += UInt64(1)
                multi ? nothing : old
            elseif c.key2 == k
                old = c.val2
                c.key2 = 0
                c.val2 = nothing
                c.epoch += UInt64(1)
                multi ? nothing : old
            else
                nothing
            end
            (v_old, pf_old)
        end
        if !isnothing(v)
            to_free === nothing && (to_free = Tuple{CUDA.CuContext, Any}[])
            push!(to_free, (c.ctx, v))
        end
        if !isnothing(pv) && pv !== v
            to_free === nothing && (to_free = Tuple{CUDA.CuContext, Any}[])
            push!(to_free, (c.ctx, pv))
        end
    end
    if !isnothing(to_free)
        for (ctx, v) in to_free
            _cuda_ctx_isvalid(ctx) && _with_valid_ctx(() -> MPSKit._free_temp_gpu_tensor!(v), ctx)
        end
    end
    return nothing
end

function _reclaim_host_env_dev_caches!()::Nothing
    CUDA.functional() && _is_host_env_capturing() && return nothing
    if isempty(_HOST_ENV_DEV_CACHES)
        _unregister_all_host_ranges!()
        return nothing
    end
    evicted = @lock _HOST_ENV_CACHE_LOCK begin
        out = collect(values(_HOST_ENV_DEV_CACHES))
        empty!(_HOST_ENV_DEV_CACHES)
        out
    end
    isempty(evicted) && return nothing
    ctxs = CUDA.CuContext[]
    _collect_valid_ctxs!(ctxs, evicted)
    synced = CUDA.CuContext[]
    for ctx in ctxs
        cs_ok = _sync_host_env_copy_stream!(ctx)
        ctx_ok = _sync_context!(ctx)
        (cs_ok && ctx_ok) && push!(synced, ctx)
    end
    for c in evicted
        _clear_dev_slot_cache!(c; free = any(==(c.ctx), synced), unregister_host = true)
    end
    _unregister_all_host_ranges!()
    return nothing
end

# -----------------------------------------------------------------------------
# CUDA Graph Capture Safety Guard for HostEnvStorage-Staged Operators
# -----------------------------------------------------------------------------

function _collect_dev_ptrs!(ptrs::Set{UInt}, t::_CuEnvTensorMap)
    isempty(t.data) || push!(ptrs, reinterpret(UInt, pointer(t.data)))
    return ptrs
end
function _collect_dev_ptrs!(ptrs::Set{UInt}, t::_CuEnvBlockTensorMap)
    for b in parent(t)
        _collect_dev_ptrs!(ptrs, b)
    end
    return ptrs
end
function _collect_dev_ptrs!(ptrs::Set{UInt}, t::_CuEnvSparseBlockTensorMap)
    for b in nonzero_values(t)
        _collect_dev_ptrs!(ptrs, b)
    end
    return ptrs
end
_collect_dev_ptrs!(ptrs::Set{UInt}, _) = ptrs

function _active_host_env_dev_ptrs()::Set{UInt}
    caches = @lock _HOST_ENV_CACHE_LOCK collect(values(_HOST_ENV_DEV_CACHES))
    ptrs = Set{UInt}()
    for c in caches
        v1, v2, pv = @lock c.lock (c.val1, c.val2, c.pf_val)
        isnothing(v1) || _collect_dev_ptrs!(ptrs, v1)
        isnothing(v2) || _collect_dev_ptrs!(ptrs, v2)
        isnothing(pv) || _collect_dev_ptrs!(ptrs, pv)
    end
    return ptrs
end

function _tensor_in_ptrs(ptrs::Set{UInt}, t::_CuEnvTensorMap)::Bool
    return !isempty(t.data) && (reinterpret(UInt, pointer(t.data)) in ptrs)
end
_tensor_in_ptrs(ptrs::Set{UInt}, t::TensorKit.AdjointTensorMap)::Bool =
    _tensor_in_ptrs(ptrs, parent(t))
function _tensor_in_ptrs(ptrs::Set{UInt}, t::BlockTensorMap)::Bool
    for b in parent(t)
        _tensor_in_ptrs(ptrs, b) && return true
    end
    return false
end
function _tensor_in_ptrs(ptrs::Set{UInt}, t::SparseBlockTensorMap)::Bool
    for b in nonzero_values(t)
        _tensor_in_ptrs(ptrs, b) && return true
    end
    return false
end
_tensor_in_ptrs(::Set{UInt}, _) = false

_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.MPODerivativeOperator) =
    _tensor_in_ptrs(ptrs, op.leftenv) || _tensor_in_ptrs(ptrs, op.rightenv)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.ProjectionDerivativeOperator) =
    _tensor_in_ptrs(ptrs, op.leftenv) || _tensor_in_ptrs(ptrs, op.rightenv)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.PrecomputedDerivative) =
    _tensor_in_ptrs(ptrs, op.leftenv) || _tensor_in_ptrs(ptrs, op.rightenv) ||
    _tensor_in_ptrs(ptrs, op.leftenv_fused) || _tensor_in_ptrs(ptrs, op.rightenv_fused)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.JordanMPO_C_Hamiltonian) =
    _tensor_in_ptrs(ptrs, op.I) || _tensor_in_ptrs(ptrs, op.E) ||
    _tensor_in_ptrs(ptrs, op.GL_I) || _tensor_in_ptrs(ptrs, op.GR_E) ||
    _op_in_ptrs(ptrs, op.A)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.JordanMPO_AC_Hamiltonian) =
    _tensor_in_ptrs(ptrs, op.D) || _tensor_in_ptrs(ptrs, op.I) || _tensor_in_ptrs(ptrs, op.E) ||
    _tensor_in_ptrs(ptrs, op.C) || _tensor_in_ptrs(ptrs, op.B) ||
    _tensor_in_ptrs(ptrs, op.GL_I) || _tensor_in_ptrs(ptrs, op.GR_E) ||
    _op_in_ptrs(ptrs, op.A)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.JordanMPO_AC2_Hamiltonian) =
    _tensor_in_ptrs(ptrs, op.II) || _tensor_in_ptrs(ptrs, op.IC) || _tensor_in_ptrs(ptrs, op.ID) ||
    _tensor_in_ptrs(ptrs, op.CB) || _tensor_in_ptrs(ptrs, op.CA) || _tensor_in_ptrs(ptrs, op.AB) ||
    _tensor_in_ptrs(ptrs, op.BE) || _tensor_in_ptrs(ptrs, op.DE) || _tensor_in_ptrs(ptrs, op.EE) ||
    _tensor_in_ptrs(ptrs, op.GL_I) || _tensor_in_ptrs(ptrs, op.GR_E) ||
    _op_in_ptrs(ptrs, op.AA)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.ScratchOutputOperator) = _op_in_ptrs(ptrs, op.op)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.MultipliedOperator) = _op_in_ptrs(ptrs, op.op)
_op_in_ptrs(ptrs::Set{UInt}, op::Base.Fix2) = _op_in_ptrs(ptrs, op.f)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.LinearCombination) = any(o -> _op_in_ptrs(ptrs, o), op.opps)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.LazySum) = any(o -> _op_in_ptrs(ptrs, o), op.ops)
_op_in_ptrs(::Set{UInt}, _) = false

@inline function _op_aliases_host_env_cache(op)::Bool
    isempty(_HOST_ENV_DEV_CACHES) && return false
    return _op_aliases_host_env_cache_slow(op)
end
@noinline function _op_aliases_host_env_cache_slow(op)::Bool
    ptrs = _active_host_env_dev_ptrs()
    isempty(ptrs) && return false
    return _op_in_ptrs(ptrs, op)
end
