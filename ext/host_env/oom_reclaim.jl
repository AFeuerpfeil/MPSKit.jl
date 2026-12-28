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
    has_pins = !isempty(MPSKit._RECLAIM_PINNED_BUFFERS)
    if !has_pins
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
    # Active in-flight operand pins exist (e.g. OOM retry holding cached slot tensors):
    # evict and free only unpinned cache slots; keep caches containing any pinned tensor
    # alive so retry operands are never unsafe_free!d out from under the caller.
    caches = @lock _HOST_ENV_CACHE_LOCK begin
        collect(pairs(_HOST_ENV_DEV_CACHES))
    end
    ctxs = CUDA.CuContext[]
    _collect_valid_ctxs!(ctxs, (p.second for p in caches))
    synced = CUDA.CuContext[]
    for ctx in ctxs
        cs_ok = _sync_host_env_copy_stream!(ctx)
        ctx_ok = _sync_context!(ctx)
        (cs_ok && ctx_ok) && push!(synced, ctx)
    end
    to_clear = Any[]
    for (ckey, c) in caches
        ctx_synced = any(==(c.ctx), synced)
        drop_cache, v1_f, v2_f, pf_f = @lock c.lock begin
            multi = _note_task_locked!(c)
            synced_pf = ctx_synced && _sync_pf_events_locked!(c; sync_dma = true, sync_use = !multi)
            p1 = !isnothing(c.val1) && MPSKit._is_tensor_reclaim_pinned(c.val1)
            p2 = !isnothing(c.val2) && MPSKit._is_tensor_reclaim_pinned(c.val2)
            pp = !isnothing(c.pf_val) && MPSKit._is_tensor_reclaim_pinned(c.pf_val)
            if !(p1 || p2 || pp)
                (true, nothing, nothing, nothing)
            else
                pf_old = nothing
                if !pp && !isnothing(c.pf_val)
                    pf_old = (!multi && synced_pf) ? c.pf_val : nothing
                    c.pf_key = 0
                    c.pf_val = nothing
                    c.pf_busy = false
                    c.pf_pinned_busy = false
                    c.pf_need_use_wait = false
                end
                v1f = nothing
                if !p1 && !isnothing(c.val1)
                    old1 = c.val1
                    c.key1 = 0
                    c.val1 = nothing
                    (!multi && ctx_synced) && (v1f = old1)
                end
                v2f = nothing
                if !p2 && !isnothing(c.val2)
                    old2 = c.val2
                    c.key2 = 0
                    c.val2 = nothing
                    (!multi && ctx_synced) && (v2f = old2)
                end
                if c.key1 != 0 && !isnothing(c.val1)
                    c.mru = 0x01
                elseif c.key2 != 0 && !isnothing(c.val2)
                    c.mru = 0x02
                else
                    c.mru = 0x00
                end
                c.epoch += UInt64(1)
                (false, v1f, v2f, pf_old)
            end
        end
        if drop_cache
            removed = @lock _HOST_ENV_CACHE_LOCK begin
                if get(_HOST_ENV_DEV_CACHES, ckey, nothing) === c
                    delete!(_HOST_ENV_DEV_CACHES, ckey)
                    true
                else
                    false
                end
            end
            removed && push!(to_clear, c)
        elseif ctx_synced && _cuda_ctx_isvalid(c.ctx)
            _with_valid_ctx(c.ctx) do
                isnothing(v1_f) || MPSKit._free_temp_gpu_tensor!(v1_f)
                if !isnothing(v2_f) && v2_f !== v1_f
                    MPSKit._free_temp_gpu_tensor!(v2_f)
                end
                if !isnothing(pf_f) && pf_f !== v1_f && pf_f !== v2_f
                    MPSKit._free_temp_gpu_tensor!(pf_f)
                end
            end
        end
    end
    for c in to_clear
        _clear_dev_slot_cache!(c; free = any(==(c.ctx), synced), unregister_host = true)
    end
    isempty(_HOST_ENV_DEV_CACHES) && _unregister_all_host_ranges!()
    return nothing
end

