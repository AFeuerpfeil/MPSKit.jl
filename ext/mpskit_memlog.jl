# CUDA memory pool high-water instrumentation for E11 (`MPSKIT_MEMLOG`).

@inline _gpu_memlog_available()::Bool = CUDA.functional()
@inline MPSKit._is_oom_error(::CUDA.OutOfGPUMemoryError)::Bool = true
@inline MPSKit._oom_requested_bytes(err::CUDA.OutOfGPUMemoryError)::Int64 = Int64(err.sz)

function _memlog_resolve_pool_attr(names::Tuple)
    for nm in names
        isdefined(CUDA.CUDACore, nm) && return getfield(CUDA.CUDACore, nm)
        isdefined(CUDA, nm) && return getfield(CUDA, nm)
    end
    return nothing
end

const _MEMLOG_ATTR_HIGH = _memlog_resolve_pool_attr((:CU_MEMPOOL_ATTR_USED_MEM_HIGH, :MEMPOOL_ATTR_USED_MEM_HIGH))
const _MEMLOG_ATTR_CURR = _memlog_resolve_pool_attr((:CU_MEMPOOL_ATTR_USED_MEM_CURRENT, :MEMPOOL_ATTR_USED_MEM_CURRENT))
const _MEMLOG_ATTR_RESERVED = _memlog_resolve_pool_attr((:CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, :MEMPOOL_ATTR_RESERVED_MEM_CURRENT))

mutable struct _PreReclaimOOMSnapshot
    task_id::UInt
    ts::Float64
    gc_full_sweep::Int64
    drop_seen::Bool
    err_id::UInt
    snap::NamedTuple{
        (:peak, :current, :free, :total, :pool_alloc_bytes, :pool_reserved_bytes),
        NTuple{6, Int64},
    }
end

const _MEMLOG_OOM_LOCK = ReentrantLock()
const _MEMLOG_OOM_SNAP = Ref{Union{Nothing, _PreReclaimOOMSnapshot}}(nothing)
const _MEMLOG_IN_SNAPSHOT = Ref{Bool}(false)

function _gpu_memlog_reset_hwm!()::Nothing
    CUDA.functional() || return nothing
    _is_gemm_capturing() && return nothing
    try
        CUDA.synchronize()
        attr = _MEMLOG_ATTR_HIGH
        if !isnothing(attr)
            pool = CUDA.memory_pool(CUDA.device())
            CUDA.attribute!(pool, attr, UInt64(0))
        end
    catch err
        @debug "MPSKit memlog: failed to reset GPU pool high-water mark" exception = (err, catch_backtrace())
    end
    return nothing
end

function _gpu_memlog_snapshot(; sync::Bool = true)
    CUDA.functional() || return nothing
    if sync && !_is_gemm_capturing()
        try
            CUDA.synchronize()
        catch err
            @debug "MPSKit memlog: CUDA.synchronize() failed during snapshot" exception = (err, catch_backtrace())
        end
    end

    peak = Int64(-1)
    current = Int64(-1)
    pool_reserved = Int64(-1)
    try
        pool = CUDA.memory_pool(CUDA.device())
        if !isnothing(_MEMLOG_ATTR_HIGH)
            peak = Int64(CUDA.attribute(UInt64, pool, _MEMLOG_ATTR_HIGH))
        end
        if !isnothing(_MEMLOG_ATTR_CURR)
            current = Int64(CUDA.attribute(UInt64, pool, _MEMLOG_ATTR_CURR))
        end
        if !isnothing(_MEMLOG_ATTR_RESERVED)
            pool_reserved = Int64(CUDA.attribute(UInt64, pool, _MEMLOG_ATTR_RESERVED))
        end
    catch err
        @debug "MPSKit memlog: failed to query GPU pool attributes" exception = (err, catch_backtrace())
    end

    if current < 0
        try
            u = CUDA.used_memory()
            (ismissing(u) || isnothing(u)) || (current = Int64(u))
        catch err
            @debug "MPSKit memlog: CUDA.used_memory() failed" exception = (err, catch_backtrace())
        end
    end
    peak < 0 && (peak = current)

    free_b = Int64(-1)
    total_b = Int64(-1)
    try
        free_b = Int64(isdefined(CUDA, :free_memory) ? CUDA.free_memory() : CUDA.available_memory())
    catch err
        @debug "MPSKit memlog: failed to query free GPU memory" exception = (err, catch_backtrace())
    end
    try
        total_b = Int64(CUDA.total_memory())
    catch err
        @debug "MPSKit memlog: CUDA.total_memory() failed" exception = (err, catch_backtrace())
    end

    # CUDA.jl 6.x `memory_stats()` tracks heap GC stats (no `pool_alloc`/`pool_reserved` fields);
    # read stream-ordered pool usage directly from the driver attributes / `cached_memory()`.
    pool_alloc = current
    if pool_reserved < 0 && isdefined(CUDA, :cached_memory)
        try
            c = CUDA.cached_memory()
            (ismissing(c) || isnothing(c)) || (pool_reserved = Int64(c))
        catch err
            @debug "MPSKit memlog: CUDA.cached_memory() failed" exception = (err, catch_backtrace())
        end
    end

    return (;
        peak, current, free = free_b, total = total_b,
        pool_alloc_bytes = pool_alloc, pool_reserved_bytes = pool_reserved,
    )
end

function _memlog_in_explicit_reclaim(bt)::Bool
    for ip in bt
        for sf in Base.StackTraces.lookup(ip)
            sf.func === :retry_reclaim_slow && return false
            sf.func === :reclaim && return true
        end
    end
    return false
end

function _memlog_on_reclaim_purge!()::Nothing
    MPSKit.Defaults.memlog_enabled() || return nothing
    _MEMLOG_IN_SNAPSHOT[] && return nothing
    CUDA.functional() || return nothing
    _is_gemm_capturing() && return nothing
    _MEMLOG_IN_SNAPSHOT[] = true
    try
        _memlog_in_explicit_reclaim(backtrace()) && return nothing
        # Read driver pool attributes without synchronizing so queued async frees cannot
        # drain and shrink `current` before we record the pre-reclaim allocation state.
        snap = _gpu_memlog_snapshot(; sync = false)
        snap === nothing && return nothing
        tid = objectid(current_task())
        now_ts = Base.time()
        cur_gc = Int64(Base.gc_num().full_sweep)
        @lock _MEMLOG_OOM_LOCK begin
            prev = _MEMLOG_OOM_SNAP[]
            if prev !== nothing && prev.task_id == tid && prev.err_id == UInt(0) &&
                    (cur_gc == prev.gc_full_sweep + Int64(1) || prev.drop_seen) &&
                    snap.current <= prev.snap.current && (now_ts - prev.ts) < 30.0
                return nothing
            end
            _MEMLOG_OOM_SNAP[] = _PreReclaimOOMSnapshot(tid, now_ts, cur_gc, false, UInt(0), snap)
        end
    catch err
        @debug "MPSKit memlog: failed to capture pre-reclaim OOM snapshot" exception = (err, catch_backtrace())
    finally
        _MEMLOG_IN_SNAPSHOT[] = false
    end
    return nothing
end

function _memlog_on_reclaim_drop!()::Nothing
    MPSKit.Defaults.memlog_enabled() || return nothing
    tid = objectid(current_task())
    @lock _MEMLOG_OOM_LOCK begin
        prev = _MEMLOG_OOM_SNAP[]
        if prev !== nothing && prev.task_id == tid && prev.err_id == UInt(0)
            prev.drop_seen = true
        end
    end
    return nothing
end

function _gpu_memlog_clear_oom_snapshot!()::Nothing
    tid = objectid(current_task())
    @lock _MEMLOG_OOM_LOCK begin
        prev = _MEMLOG_OOM_SNAP[]
        if prev !== nothing && prev.task_id == tid
            _MEMLOG_OOM_SNAP[] = nothing
        end
    end
    return nothing
end

function _gpu_memlog_take_oom_snapshot!(err)
    tid = objectid(current_task())
    eid = objectid(err)
    @lock _MEMLOG_OOM_LOCK begin
        prev = _MEMLOG_OOM_SNAP[]
        prev === nothing && return nothing
        prev.task_id == tid || return nothing
        if prev.err_id == UInt(0)
            prev.err_id = eid
            return prev.snap
        elseif prev.err_id == eid
            return prev.snap
        end
        return nothing
    end
end

@static if isdefined(CUDA, :CUDACore) &&
        isdefined(CUDA.CUDACore, :Reclaimable) &&
        isdefined(CUDA.CUDACore, :register_reclaimable!)
    struct _MemlogPreReclaimHook <: CUDA.CUDACore.Reclaimable end
    const _MEMLOG_RECLAIM_HOOK = _MemlogPreReclaimHook()
    CUDA.CUDACore.purge!(::_MemlogPreReclaimHook) = _memlog_on_reclaim_purge!()
    CUDA.CUDACore.drop!(::_MemlogPreReclaimHook) = _memlog_on_reclaim_drop!()
end

function __init__()
    MPSKit._register_device_backend!(CUDABackend())
    MPSKit.Defaults._register_reload_hook!(_reset_host_env_pinned_cap_cache!)
    @static if isdefined(@__MODULE__, :_MEMLOG_RECLAIM_HOOK)
        CUDA.CUDACore.register_reclaimable!(_MEMLOG_RECLAIM_HOOK)
    end
    return nothing
end

# Cumulative H2D / D2H staging counters for per-phase throughput reporting in MEMLOG (E16b).
function _gpu_memlog_stage_stats()
    return _host_env_stage_stats()
end

# Host-memory breakdown counters owned by `MPSKitCUDAExt` for MEMLOG `host_breakdown` (E2).
function _gpu_memlog_host_breakdown()
    hs = _host_staged_basis_bytes()
    slots = _host_env_slot_bytes_breakdown()
    return (;
        pinned_pool_bytes = _total_pinned_pool_bytes(),
        pinned_staging_bytes = _host_env_pinned_staging_bytes(),
        registered_host_bytes = _host_env_registered_bytes(),
        registered_host_count = Int64(_host_env_registered_count()),
        host_slot_mem_bytes = slots.mem_bytes,
        host_slot_disk_bytes = slots.disk_bytes,
        krylov_basis_pinned_bytes = hs.pinned_bytes,
        krylov_basis_mmap_bytes = hs.mmap_bytes,
    )
end
