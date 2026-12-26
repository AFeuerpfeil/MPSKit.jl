# CUDA memory pool high-water instrumentation for E11 (`MPSKIT_MEMLOG`).

@inline _gpu_memlog_available()::Bool = CUDA.functional()
@inline MPSKit._is_oom_error(::CUDA.OutOfGPUMemoryError)::Bool = true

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

function _gpu_memlog_reset_hwm!()::Nothing
    CUDA.functional() || return nothing
    _is_gemm_capturing() && return nothing
    try
        CUDA.synchronize()
        attr = _MEMLOG_ATTR_HIGH
        if !isnothing(attr)
            pool = CUDA.memory_pool(CUDA.device())
            CUDA.CUDACore.attribute!(pool, attr, UInt64(0))
        end
    catch
    end
    return nothing
end

function _gpu_memlog_snapshot()
    CUDA.functional() || return nothing
    capturing = _is_gemm_capturing()
    capturing || try
        CUDA.synchronize()
    catch
    end

    peak = Int64(-1)
    current = Int64(-1)
    pool_reserved = Int64(-1)
    try
        pool = CUDA.memory_pool(CUDA.device())
        if !isnothing(_MEMLOG_ATTR_HIGH)
            peak = Int64(CUDA.CUDACore.attribute(UInt64, pool, _MEMLOG_ATTR_HIGH))
        end
        if !isnothing(_MEMLOG_ATTR_CURR)
            current = Int64(CUDA.CUDACore.attribute(UInt64, pool, _MEMLOG_ATTR_CURR))
        end
        if !isnothing(_MEMLOG_ATTR_RESERVED)
            pool_reserved = Int64(CUDA.CUDACore.attribute(UInt64, pool, _MEMLOG_ATTR_RESERVED))
        end
    catch
    end

    if current < 0
        try
            u = CUDA.used_memory()
            (ismissing(u) || isnothing(u)) || (current = Int64(u))
        catch
        end
    end
    peak < 0 && (peak = current)

    free_b = Int64(-1)
    total_b = Int64(-1)
    try
        free_b = Int64(isdefined(CUDA, :free_memory) ? CUDA.free_memory() : CUDA.available_memory())
    catch
    end
    try
        total_b = Int64(CUDA.total_memory())
    catch
    end

    # CUDA.jl 6.x `memory_stats()` tracks heap GC stats (no `pool_alloc`/`pool_reserved` fields);
    # read stream-ordered pool usage directly from the driver attributes / `cached_memory()`.
    pool_alloc = current
    if pool_reserved < 0 && isdefined(CUDA, :cached_memory)
        try
            c = CUDA.cached_memory()
            (ismissing(c) || isnothing(c)) || (pool_reserved = Int64(c))
        catch
        end
    end

    return (;
        peak, current, free = free_b, total = total_b,
        pool_alloc_bytes = pool_alloc, pool_reserved_bytes = pool_reserved,
    )
end
