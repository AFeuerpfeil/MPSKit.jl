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

