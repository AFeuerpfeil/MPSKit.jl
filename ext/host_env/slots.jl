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
    _sync_cache_active_keys_locked!(cache)
    to_free = (!multi && !isnothing(old) && old !== dev_val) ? old : nothing
    return dev_val, to_free
end

# Caller must hold `cache.lock`. Detach a destination slot for `k` without allocating on GPU
# while holding `cache.lock`. Returns `(reused_or_nothing, to_free)`.
function _detach_dev_dst_locked!(cache::_DevSlotCache{DT}, k::Int, V, src) where {DT}
    cache.cleared && return nothing, nothing
    multi = _note_task_locked!(cache)
    if cache.key1 == k
        v = cache.val1
        if !isnothing(v) && v !== src
            cache.key1 = 0
            cache.val1 = nothing
            cache.epoch += UInt64(1)
            _sync_cache_active_keys_locked!(cache)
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
            _sync_cache_active_keys_locked!(cache)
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
        _sync_cache_active_keys_locked!(cache)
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

# Caller must hold `cache.lock`. Reuse an existing slot tensor in-place for key `k` while keeping
# `ak1[]`/`ak2[]` published to `k` across `_copy_host_to_dev_sync_locked!` (including
# `_host_env_after_read!`), keeping `key1`/`key2` at `0` until copy completes.
@inline function _copy_reuse_slot_locked!(
        cache::_DevSlotCache, slot_idx::Int, old, h, slots, k::Int
    )::Nothing
    if slot_idx == 1
        cache.key1 = 0
        cache.ak1[] = k
    else
        cache.key2 = 0
        cache.ak2[] = k
    end
    try
        _copy_host_to_dev_sync_locked!(cache, old, h, slots, k)
    catch
        if slot_idx == 1
            cache.ak1[] = 0
        else
            cache.ak2[] = 0
        end
        rethrow()
    end
    if slot_idx == 1
        cache.key1 = k
        cache.mru = 0x01
    else
        cache.key2 = k
        cache.mru = 0x02
    end
    cache.epoch += UInt64(1)
    _sync_cache_active_keys_locked!(cache)
    return nothing
end

const _HOST_ENV_COMMIT_RETRY_HOOK = Ref{Any}(nothing)

@inline function _maybe_host_env_commit_retry_hook!(cache::_DevSlotCache, attempt::Int)::Nothing
    MPSKit.Defaults._test_hooks_enabled() || return nothing
    hook = _HOST_ENV_COMMIT_RETRY_HOOK[]
    isnothing(hook) || hook(cache, attempt)
    return nothing
end

# Commit `dev_val` into the live `_DevSlotCache` for `(slots, DT)` and (when `host_src !== nothing`)
# write `host_src` through to `slots[i]` under the live cache's lock. If `cache` was cleared
# concurrently, re-acquires the live cache via `_acquire_dev_cache` in a bounded retry loop so
# `slots[i]` stays serialized with any replacement cache and stale cached entries are never left.
function _commit_dev_slot_with_retry!(
        backing::MPSKit.EnvironmentStorage, slots, i, k::Int,
        dev_val::DT, host_src, cache::_DevSlotCache{DT}, ::Type{DT},
    ) where {DT}
    cur = cache
    owns_cur = false
    for attempt in 1:8
        done, committed, to_free, pf_free = try
            _maybe_host_env_commit_retry_hook!(cur, attempt)
            @lock cur.lock begin
                if cur.cleared
                    (false, dev_val, nothing, nothing)
                else
                    _note_task_locked!(cur)
                    pfo = _invalidate_pf_key_locked!(cur, k)
                    if !isnothing(host_src)
                        _write_through_host!(backing, slots, i, host_src, cur)
                    end
                    c, tf = _put_dev_slot_locked!(cur, k, dev_val)
                    (true, c, tf, pfo)
                end
            end
        finally
            owns_cur && _release_dev_cache!(cur)
        end
        done && return (committed::DT, to_free, pf_free)
        if attempt < 8
            cur = _acquire_dev_cache(slots, DT)
            owns_cur = true
        end
    end
    # Bounded fallback under extreme concurrent clear churn.
    if !isnothing(host_src)
        cur_fb = _acquire_dev_cache(slots, DT)
        fb_cleared = false
        try
            _maybe_host_env_commit_retry_hook!(cur_fb, 9)
            res = @lock cur_fb.lock begin
                if !cur_fb.cleared
                    _note_task_locked!(cur_fb)
                    pfo = _invalidate_pf_key_locked!(cur_fb, k)
                    _write_through_host!(backing, slots, i, host_src, cur_fb)
                    c, tf = _put_dev_slot_locked!(cur_fb, k, dev_val)
                    (c::DT, tf, pfo)
                else
                    _write_through_host!(backing, slots, i, host_src, nothing)
                    fb_cleared = true
                    nothing
                end
            end
            !isnothing(res) && return res
        finally
            _release_dev_cache!(cur_fb)
        end
        fb_cleared && _invalidate_host_env_dev_slot_ext!(slots, i)
    end
    return (dev_val, nothing, nothing)
end

function _get_dev_slot_sparse(slots, i, k::Int, ::Type{DT})::DT where {DT <: _CuEnvSparseBlockTensorMap}
    oom_attempt = 1
    cleared_retries = 0
    while oom_attempt <= 3 && cleared_retries < 8
        cache = _acquire_dev_cache(slots, DT)
        need_reclaim = false
        try
            hit, to_free, cleared1 = @lock cache.lock begin
                if cache.cleared
                    (nothing, nothing, true)
                else
                    multi = _note_task_locked!(cache)
                    if cache.key1 == k && !isnothing(cache.val1)
                        cache.mru = 0x01
                        (cache.val1::DT, nothing, false)
                    elseif cache.key2 == k && !isnothing(cache.val2)
                        cache.mru = 0x02
                        (cache.val2::DT, nothing, false)
                    else
                        tf = nothing
                        if !(cache.key1 == 0 || isnothing(cache.val1) || cache.key2 == 0 || isnothing(cache.val2))
                            if cache.mru == 0x01
                                old = cache.val2::DT
                                cache.key2 = 0
                                cache.val2 = nothing
                                cache.epoch += UInt64(1)
                                _sync_cache_active_keys_locked!(cache)
                                multi || (tf = old)
                            else
                                old = cache.val1::DT
                                cache.key1 = 0
                                cache.val1 = nothing
                                cache.epoch += UInt64(1)
                                _sync_cache_active_keys_locked!(cache)
                                multi || (tf = old)
                            end
                        end
                        (nothing, tf, false)
                    end
                end
            end
            if cleared1
                cleared_retries += 1
                continue
            end
            !isnothing(hit) && return hit::DT
            isnothing(to_free) || MPSKit._free_temp_gpu_tensor!(to_free)
            res = @lock cache.lock begin
                if cache.cleared
                    (nothing, nothing, true)
                else
                    _note_task_locked!(cache)
                    if cache.key1 == k && !isnothing(cache.val1)
                        cache.mru = 0x01
                        (cache.val1::DT, nothing, false)
                    elseif cache.key2 == k && !isnothing(cache.val2)
                        cache.mru = 0x02
                        (cache.val2::DT, nothing, false)
                    else
                        try
                            h_cur = @inbounds slots[i]
                            _maybe_dev_alloc_oom_hook(oom_attempt, DT, space(h_cur))
                            v = _to_device_like_tensor_raw(DT, h_cur)
                            if cache.cleared
                                (nothing, v, true)
                            else
                                dv, tf = _put_dev_slot_locked!(cache, k, v)
                                (dv, tf, false)
                            end
                        catch err
                            if oom_attempt <= 2 && _is_oom_recoverable(err)
                                need_reclaim = true
                                (nothing, nothing, false)
                            else
                                rethrow()
                            end
                        end
                    end
                end
            end
            if !need_reclaim
                dv, tf2, clr2 = res
                isnothing(tf2) || MPSKit._free_temp_gpu_tensor!(tf2)
                if clr2
                    cleared_retries += 1
                    continue
                end
                return dv::DT
            end
        finally
            _release_dev_cache!(cache)
        end
        _reclaim_for_gpu_oom!(; include_shared_caches = (oom_attempt == 2))
        oom_attempt += 1
    end
    # Bounded fallback under extreme concurrent clear churn.
    cache_fb = _acquire_dev_cache(slots, DT)
    h_fb = try
        @lock cache_fb.lock deepcopy(@inbounds slots[i])
    finally
        _release_dev_cache!(cache_fb)
    end
    return _to_device_like_tensor(DT, h_fb; include_shared_caches = false)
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
    for attempt in 1:8
        cache = _acquire_dev_cache(slots, DT)
        try
            hit, need_space, to_free, to_free_pf, prev_k, do_pf, cleared1 = @lock cache.lock begin
                if cache.cleared
                    (nothing, nothing, nothing, nothing, 0, false, true)
                else
                    multi = _note_task_locked!(cache)
                    if cache.key1 == k && !isnothing(cache.val1)
                        cache.mru = 0x01
                        pk = cache.last_key
                        k != pk && (cache.last_key = k)
                        (cache.val1::DT, nothing, nothing, nothing, pk, !multi && !capturing && k != pk, false)
                    elseif cache.key2 == k && !isnothing(cache.val2)
                        cache.mru = 0x02
                        pk = cache.last_key
                        k != pk && (cache.last_key = k)
                        (cache.val2::DT, nothing, nothing, nothing, pk, !multi && !capturing && k != pk, false)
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
                            _sync_cache_active_keys_locked!(cache)
                            (pv, nothing, nothing, nothing, pk, true, false)
                        else
                            stale_pv = _invalidate_pf_key_locked!(cache, k)
                            if cache.key1 == 0 || isnothing(cache.val1) || cache.key2 == 0 || isnothing(cache.val2)
                                (nothing, space(h), nothing, stale_pv, 0, false, false)
                            elseif cache.mru == 0x01
                                old = cache.val2::DT
                                if _can_reuse_dev_tensor(old, h)
                                    _copy_reuse_slot_locked!(cache, 2, old, h, slots, k)
                                    pk = cache.last_key
                                    k != pk && (cache.last_key = k)
                                    (old, nothing, nothing, stale_pv, pk, k != pk, false)
                                else
                                    cache.key2 = 0
                                    cache.val2 = nothing
                                    cache.epoch += UInt64(1)
                                    _sync_cache_active_keys_locked!(cache)
                                    (nothing, space(h), old, stale_pv, 0, false, false)
                                end
                            else
                                old = cache.val1::DT
                                if _can_reuse_dev_tensor(old, h)
                                    _copy_reuse_slot_locked!(cache, 1, old, h, slots, k)
                                    pk = cache.last_key
                                    k != pk && (cache.last_key = k)
                                    (old, nothing, nothing, stale_pv, pk, k != pk, false)
                                else
                                    cache.key1 = 0
                                    cache.val1 = nothing
                                    cache.epoch += UInt64(1)
                                    _sync_cache_active_keys_locked!(cache)
                                    (nothing, space(h), old, stale_pv, 0, false, false)
                                end
                            end
                        end
                    else
                        h = @inbounds slots[i]
                        if cache.key1 == 0 || isnothing(cache.val1) || cache.key2 == 0 || isnothing(cache.val2)
                            (nothing, space(h), nothing, nothing, 0, false, false)
                        elseif cache.mru == 0x01
                            old = cache.val2::DT
                            if !multi && _can_reuse_dev_tensor(old, h)
                                stale_pf = _invalidate_pf_key_locked!(cache, k)
                                _copy_reuse_slot_locked!(cache, 2, old, h, slots, k)
                                pk = cache.last_key
                                k != pk && (cache.last_key = k)
                                (old, nothing, nothing, stale_pf, pk, !capturing && k != pk, false)
                            else
                                cache.key2 = 0
                                cache.val2 = nothing
                                cache.epoch += UInt64(1)
                                _sync_cache_active_keys_locked!(cache)
                                (nothing, space(h), multi ? nothing : old, nothing, 0, false, false)
                            end
                        else
                            old = cache.val1::DT
                            if !multi && _can_reuse_dev_tensor(old, h)
                                stale_pf = _invalidate_pf_key_locked!(cache, k)
                                _copy_reuse_slot_locked!(cache, 1, old, h, slots, k)
                                pk = cache.last_key
                                k != pk && (cache.last_key = k)
                                (old, nothing, nothing, stale_pf, pk, !capturing && k != pk, false)
                            else
                                cache.key1 = 0
                                cache.val1 = nothing
                                cache.epoch += UInt64(1)
                                _sync_cache_active_keys_locked!(cache)
                                (nothing, space(h), multi ? nothing : old, nothing, 0, false, false)
                            end
                        end
                    end
                end
            end
            cleared1 && continue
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
                if cache.cleared
                    (nothing, v, nothing, true, 0, false)
                else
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
                            pub_slot = if cache.ak1[] == 0
                                cache.ak1[] = k
                                0x01
                            elseif cache.ak2[] == 0
                                cache.ak2[] = k
                                0x02
                            elseif cache.apk[] == 0
                                cache.apk[] = k
                                0x03
                            else
                                0x00
                            end
                            copy_ok = false
                            try
                                _copy_host_to_dev_sync_locked!(cache, v, h_cur, slots, k)
                                copy_ok = true
                            finally
                                if pub_slot == 0x01
                                    cache.ak1[] = 0
                                elseif pub_slot == 0x02
                                    cache.ak2[] = 0
                                elseif pub_slot == 0x03
                                    cache.apk[] = 0
                                end
                                copy_ok || MPSKit._free_temp_gpu_tensor!(v)
                            end
                            if cache.cleared
                                (nothing, v, nothing, true, 0, false)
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
            end
            isnothing(to_free2) || MPSKit._free_temp_gpu_tensor!(to_free2)
            if !isnothing(to_free_pf2) && to_free_pf2 !== to_free2
                MPSKit._free_temp_gpu_tensor!(to_free_pf2)
            end
            if !retry
                do_pf2 && _maybe_prefetch_next!(cache, slots, k, prev_k2)
                return res::DT
            end
        finally
            _release_dev_cache!(cache)
        end
    end
    # Bounded fallback under extreme concurrent space churn: copy under fresh cache lock without caching.
    cache_fb = _acquire_dev_cache(slots, DT)
    h_fb = try
        @lock cache_fb.lock deepcopy(@inbounds slots[i])
    finally
        _release_dev_cache!(cache_fb)
    end
    return _to_device_like_tensor(DT, h_fb; include_shared_caches = false)
end

function MPSKit._set_dev_slot!(
        storage::MPSKit.HostEnvStorage, slots, i, x::_CuEnvTensor
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(x))
    x_dev = (x isa DT ? x : convert(DT, x))::DT
    res = nothing
    k = MPSKit._canonical_slot_index(slots, i)
    try
        for attempt in 1:8
            cache = _acquire_dev_cache(slots, DT)
            try
                hit, pf_free, cleared1 = @lock cache.lock begin
                    if cache.cleared
                        (nothing, nothing, true)
                    else
                        _note_task_locked!(cache)
                        pf_old = _invalidate_pf_key_locked!(cache, k)
                        if cache.key1 == k && cache.val1 === x_dev
                            _write_through_host!(storage.backing, slots, i, x_dev, cache)
                            cache.epoch += UInt64(1)
                            cache.mru = 0x01
                            (x_dev, pf_old, false)
                        elseif cache.key2 == k && cache.val2 === x_dev
                            _write_through_host!(storage.backing, slots, i, x_dev, cache)
                            cache.epoch += UInt64(1)
                            cache.mru = 0x02
                            (x_dev, pf_old, false)
                        else
                            (nothing, pf_old, false)
                        end
                    end
                end
                if cleared1 && attempt < 8
                    continue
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
                    committed, to_free2, pf_free2 = _commit_dev_slot_with_retry!(
                        storage.backing, slots, i, k, dst, x_dev, cache, DT
                    )
                    (!isnothing(to_free2) && to_free2 !== x_dev) && MPSKit._free_temp_gpu_tensor!(to_free2)
                    (!isnothing(pf_free2) && pf_free2 !== x_dev && pf_free2 !== to_free2) &&
                        MPSKit._free_temp_gpu_tensor!(pf_free2)
                    committed
                end
                return res::DT
            finally
                _release_dev_cache!(cache)
            end
        end
        error("unreachable: _set_dev_slot! retry loop exhausted")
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
                cache = _acquire_dev_cache(slots, DT)
                try
                    k = MPSKit._canonical_slot_index(slots, i)
                    y = _acquire_dev_dst!(cache, k, W, x)
                    try
                        MPSKit._apply_inplace!(y, T, x)
                    catch
                        MPSKit._free_temp_gpu_tensor!(y)
                        rethrow()
                    end
                    res, tf2, pf_free = _commit_dev_slot_with_retry!(
                        storage.backing, slots, i, k, y, y, cache, DT
                    )
                    isnothing(tf2) || MPSKit._free_temp_gpu_tensor!(tf2)
                    isnothing(pf_free) || MPSKit._free_temp_gpu_tensor!(pf_free)
                    return res::DT
                finally
                    _release_dev_cache!(cache)
                end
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
                cache = _acquire_dev_cache(slots, DT)
                try
                    k = MPSKit._canonical_slot_index(slots, dst_idx)
                    y = _acquire_dev_dst!(cache, k, V, GBR)
                    try
                        MPSKit.transfer_right!(y, GBR, O, A_prop, Ab, α, Zero(); backend, allocator)
                        MPSKit.transfer_right!(y, GR, O, B, Ab, α, One(); backend, allocator)
                    catch
                        MPSKit._free_temp_gpu_tensor!(y)
                        rethrow()
                    end
                    res, tf2, pf_free = _commit_dev_slot_with_retry!(
                        storage.backing, slots, dst_idx, k, y, y, cache, DT
                    )
                    isnothing(tf2) || MPSKit._free_temp_gpu_tensor!(tf2)
                    isnothing(pf_free) || MPSKit._free_temp_gpu_tensor!(pf_free)
                    return res::DT
                finally
                    _release_dev_cache!(cache)
                end
            end
        end
    end
    GBR′ = MPSKit._qp_transfer_right(GBR, GR, O, A_prop, B, Ab, α; backend, allocator)
    res = MPSKit._set_dev_slot!(storage, slots, dst_idx, GBR′)
    GBR′ !== res && MPSKit._free_temp_gpu_tensor!(GBR′)
    return res
end

function MPSKit._zero_dev_slot!(
        storage::MPSKit.HostEnvStorage, slots, idx, ::Type{DT}
    )::DT where {DT <: _CuEnvTensor}
    k = MPSKit._canonical_slot_index(slots, idx)
    for attempt in 1:8
        cache = _acquire_dev_cache(slots, DT)
        try
            reused, target_space, pf_free, cleared1 = @lock cache.lock begin
                if cache.cleared
                    (nothing, nothing, nothing, true)
                else
                    ht = @inbounds slots[idx]
                    multi = _note_task_locked!(cache)
                    pf_old = _invalidate_pf_key_locked!(cache, k)
                    if !multi && cache.key1 == k && !isnothing(cache.val1) && _can_reuse_dev_tensor(cache.val1::DT, ht)
                        v = cache.val1::DT
                        zerovector!(v)
                        cache.epoch += UInt64(1)
                        cache.mru = 0x01
                        (v, nothing, pf_old, false)
                    elseif !multi && cache.key2 == k && !isnothing(cache.val2) && _can_reuse_dev_tensor(cache.val2::DT, ht)
                        v = cache.val2::DT
                        zerovector!(v)
                        cache.epoch += UInt64(1)
                        cache.mru = 0x02
                        (v, nothing, pf_old, false)
                    else
                        (nothing, space(ht), pf_old, false)
                    end
                end
            end
            cleared1 && continue
            isnothing(pf_free) || MPSKit._free_temp_gpu_tensor!(pf_free)
            !isnothing(reused) && return reused::DT
            V = something(target_space)
            v = _acquire_dev_dst!(cache, k, V, nothing)
            try
                zerovector!(v)
            catch
                MPSKit._free_temp_gpu_tensor!(v)
                rethrow()
            end
            committed, to_free2, pf_free2 = _commit_dev_slot_with_retry!(
                storage.backing, slots, idx, k, v, nothing, cache, DT
            )
            isnothing(to_free2) || MPSKit._free_temp_gpu_tensor!(to_free2)
            isnothing(pf_free2) || MPSKit._free_temp_gpu_tensor!(pf_free2)
            return committed::DT
        finally
            _release_dev_cache!(cache)
        end
    end
    # Bounded fallback under extreme concurrent clear churn.
    cache_fb = _acquire_dev_cache(slots, DT)
    try
        V = @lock cache_fb.lock space(@inbounds slots[idx])
        v = _alloc_dev_tensor_oom(DT, V; include_shared_caches = false)
        try
            zerovector!(v)
        catch
            MPSKit._free_temp_gpu_tensor!(v)
            rethrow()
        end
        return v
    finally
        _release_dev_cache!(cache_fb)
    end
end

# Write through a single MPO-level block `x_block` into host `slots[site][block_idx]` and
# keep any cached GPU slot for `site` coherent without staging or rewriting untouched levels.
function _set_dev_slot_block_ext!(
        storage::MPSKit.HostEnvStorage, slots, site, block_idx::Int, x_block::_CuEnvTensorMap
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(x_block))
    k = MPSKit._canonical_slot_index(slots, site)
    for attempt in 1:8
        cache = _acquire_dev_cache(slots, DT)
        try
            done, evicted_slot, pf_free = @lock cache.lock begin
                if cache.cleared
                    (false, nothing, nothing)
                else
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
                    _sync_cache_active_keys_locked!(cache)
                    (true, ev, pf_old)
                end
            end
            if !done && attempt < 8
                continue
            end
            if !done
                _write_through_host_block!(storage.backing, slots, site, block_idx, x_block, nothing)
                _invalidate_host_env_dev_slot_ext!(slots, site)
            end
            (!isnothing(evicted_slot) && evicted_slot !== x_block) &&
                MPSKit._free_temp_gpu_tensor!(evicted_slot)
            (!isnothing(pf_free) && pf_free !== x_block && pf_free !== evicted_slot) &&
                MPSKit._free_temp_gpu_tensor!(pf_free)
            return x_block
        finally
            _release_dev_cache!(cache)
        end
    end
    return x_block
end

# Zero host `slots[site][block_idx]` directly (no D2H transfer and no write-amplification to
# other levels) and invalidate any pending prefetch for `site`. Assumes `dev_slot[block_idx]`
# was already zeroed on device.
function _zero_dev_slot_block_ext!(
        ::MPSKit.HostEnvStorage, slots, site, block_idx::Int, dev_slot::_CuEnvTensor
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(dev_slot))
    k = MPSKit._canonical_slot_index(slots, site)
    for attempt in 1:8
        cache = _acquire_dev_cache(slots, DT)
        try
            done, pf_free = @lock cache.lock begin
                if cache.cleared
                    (false, nothing)
                else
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
                    (true, pf_old)
                end
            end
            if !done && attempt < 8
                continue
            end
            if !done
                zerovector!((@inbounds slots[site])[block_idx])
                _invalidate_host_env_dev_slot_ext!(slots, site)
            end
            (!isnothing(pf_free) && pf_free !== dev_slot) && MPSKit._free_temp_gpu_tensor!(pf_free)
            return dev_slot[block_idx]
        finally
            _release_dev_cache!(cache)
        end
    end
    return dev_slot[block_idx]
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
