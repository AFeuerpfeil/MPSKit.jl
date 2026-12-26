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
    try
        pool = CUDA.memory_pool(CUDA.device())
        if !isnothing(_MEMLOG_ATTR_HIGH)
            peak = Int64(CUDA.CUDACore.attribute(UInt64, pool, _MEMLOG_ATTR_HIGH))
        end
        if !isnothing(_MEMLOG_ATTR_CURR)
            current = Int64(CUDA.CUDACore.attribute(UInt64, pool, _MEMLOG_ATTR_CURR))
        end
    catch
    end

    if current < 0
        try
            u = CUDA.used_memory()
            ismissing(u) || (current = Int64(u))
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

    pool_alloc = Int64(-1)
    pool_reserved = Int64(-1)
    try
        ms = CUDA.memory_stats()
        if hasproperty(ms, :pool_alloc)
            pool_alloc = Int64(ms.pool_alloc)
        elseif hasproperty(ms, :pool_nalloc)
            pool_alloc = Int64(ms.pool_nalloc)
        end
        if hasproperty(ms, :pool_reserved)
            pool_reserved = Int64(ms.pool_reserved)
        elseif hasproperty(ms, :pool_nfree)
            pool_reserved = Int64(ms.pool_nfree)
        end
    catch
    end

    return (;
        peak, current, free = free_b, total = total_b,
        pool_alloc_bytes = pool_alloc, pool_reserved_bytes = pool_reserved,
    )
end
