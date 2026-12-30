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

const _DEV_ALLOC_OOM_HOOK = Ref{Any}(nothing)

@inline function _maybe_dev_alloc_oom_hook(attempt::Int, ::Type{DT}, V)::Nothing where {DT}
    MPSKit.Defaults._test_hooks_enabled() || return nothing
    hook = _DEV_ALLOC_OOM_HOOK[]
    isnothing(hook) || hook(attempt, DT, V)
    return nothing
end

function _alloc_dev_tensor_oom(::Type{DT}, V; include_shared_caches::Bool = false)::DT where {DT}
    try
        _maybe_dev_alloc_oom_hook(1, DT, V)
        return _alloc_dev_tensor(DT, V)
    catch err
        _is_oom_recoverable(err) || rethrow()
        _reclaim_for_gpu_oom!(; include_shared_caches)
        if include_shared_caches
            _maybe_dev_alloc_oom_hook(2, DT, V)
            return _alloc_dev_tensor(DT, V)
        end
        try
            _maybe_dev_alloc_oom_hook(2, DT, V)
            return _alloc_dev_tensor(DT, V)
        catch err2
            _is_oom_recoverable(err2) || rethrow()
            _reclaim_for_gpu_oom!(; include_shared_caches = true)
            _maybe_dev_alloc_oom_hook(3, DT, V)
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

function _record_env_slots_pins!(::MPSKit.DiskStorage, slots, delta::Int)::Nothing
    return nothing
end

function _record_env_slots_pins!(::MPSKit.MemoryStorage, slots, delta::Int)::Nothing
    raw = MPSKit._slot_container_key(slots)
    raw isa Vector || return nothing
    for i in eachindex(raw)
        if isassigned(raw, i)
            el = @inbounds raw[i]
            MPSKit._is_device_tensor(el) && MPSKit._record_reclaim_pins!(el, delta)
        end
    end
    return nothing
end

function _record_env_slots_pins!(::MPSKit.HostEnvStorage, slots, delta::Int)::Nothing
    _HOST_ENV_DEV_CACHES_COUNT[] == 0 && return nothing
    owner = MPSKit._slot_container_key(slots)
    oid = objectid(owner)
    matches = @lock _HOST_ENV_CACHE_LOCK begin
        out = nothing
        for (ckey, c) in _HOST_ENV_DEV_CACHES
            ckey[2] == oid || continue
            c.owner_ref.value === owner || continue
            out === nothing && (out = Any[])
            push!(out, c)
        end
        out
    end
    isnothing(matches) && return nothing
    for c in matches
        v1, v2, pv = @lock c.lock (c.val1, c.val2, c.pf_val)
        isnothing(v1) || MPSKit._record_reclaim_pins!(v1, delta)
        isnothing(v2) || MPSKit._record_reclaim_pins!(v2, delta)
        isnothing(pv) || MPSKit._record_reclaim_pins!(pv, delta)
    end
    return nothing
end

function MPSKit._record_reclaim_pins!(x::MPSKit.FiniteEnvironments, delta::Int)::Nothing
    _record_env_slots_pins!(x.storage, x.GLs, delta)
    _record_env_slots_pins!(x.storage, x.GRs, delta)
    return nothing
end
function MPSKit._record_reclaim_pins!(x::MPSKit.InfiniteEnvironments, delta::Int)::Nothing
    _record_env_slots_pins!(x.storage, x.GLs, delta)
    _record_env_slots_pins!(x.storage, x.GRs, delta)
    return nothing
end
function MPSKit._record_reclaim_pins!(x::MPSKit.RightQPEnvironments, delta::Int)::Nothing
    _record_env_slots_pins!(x.storage, x.rightBenvs, delta)
    return nothing
end
function MPSKit._record_reclaim_pins!(x::MPSKit.InfiniteQPEnvironments, delta::Int)::Nothing
    _record_env_slots_pins!(x.storage, x.leftBenvs, delta)
    _record_env_slots_pins!(x.storage, x.rightBenvs, delta)
    return nothing
end
function MPSKit._record_reclaim_pins!(x::MPSKit.MultipleEnvironments, delta::Int)::Nothing
    for e in x.envs
        MPSKit._record_reclaim_pins!(e, delta)
    end
    return nothing
end
MPSKit._record_reclaim_pins!(x::MPSKit.LazyLincoCache, delta::Int)::Nothing =
    MPSKit._record_reclaim_pins!(x.envs, delta)
function MPSKit._record_reclaim_pins!(x::MPSKit.Multiline, delta::Int)::Nothing
    for e in parent(x)
        MPSKit._record_reclaim_pins!(e, delta)
    end
    return nothing
end

function MPSKit._record_reclaim_pins!(x::MPSKit.MPODerivativeOperator, delta::Int)::Nothing
    MPSKit._record_reclaim_pins!(x.leftenv, delta)
    MPSKit._record_reclaim_pins!(x.operators, delta)
    MPSKit._record_reclaim_pins!(x.rightenv, delta)
    return nothing
end
function MPSKit._record_reclaim_pins!(x::MPSKit.PrecomputedDerivative, delta::Int)::Nothing
    MPSKit._record_reclaim_pins!(x.leftenv, delta)
    MPSKit._record_reclaim_pins!(x.rightenv, delta)
    MPSKit._record_reclaim_pins!(x.leftenv_fused, delta)
    MPSKit._record_reclaim_pins!(x.rightenv_fused, delta)
    return nothing
end
function MPSKit._record_reclaim_pins!(x::MPSKit.ProjectionDerivativeOperator, delta::Int)::Nothing
    MPSKit._record_reclaim_pins!(x.leftenv, delta)
    MPSKit._record_reclaim_pins!(x.As, delta)
    MPSKit._record_reclaim_pins!(x.rightenv, delta)
    return nothing
end
function MPSKit._record_reclaim_pins!(x::MPSKit.JordanMPO_C_Hamiltonian, delta::Int)::Nothing
    ismissing(x.I) || MPSKit._record_reclaim_pins!(x.I, delta)
    ismissing(x.E) || MPSKit._record_reclaim_pins!(x.E, delta)
    ismissing(x.A) || MPSKit._record_reclaim_pins!(x.A, delta)
    ismissing(x.GL_I) || MPSKit._record_reclaim_pins!(x.GL_I, delta)
    ismissing(x.GR_E) || MPSKit._record_reclaim_pins!(x.GR_E, delta)
    return nothing
end
function MPSKit._record_reclaim_pins!(x::MPSKit.JordanMPO_AC_Hamiltonian, delta::Int)::Nothing
    ismissing(x.D) || MPSKit._record_reclaim_pins!(x.D, delta)
    ismissing(x.I) || MPSKit._record_reclaim_pins!(x.I, delta)
    ismissing(x.E) || MPSKit._record_reclaim_pins!(x.E, delta)
    ismissing(x.C) || MPSKit._record_reclaim_pins!(x.C, delta)
    ismissing(x.B) || MPSKit._record_reclaim_pins!(x.B, delta)
    ismissing(x.A) || MPSKit._record_reclaim_pins!(x.A, delta)
    ismissing(x.GL_I) || MPSKit._record_reclaim_pins!(x.GL_I, delta)
    ismissing(x.GR_E) || MPSKit._record_reclaim_pins!(x.GR_E, delta)
    ismissing(x._C_perm) || MPSKit._record_reclaim_pins!(x._C_perm, delta)
    return nothing
end
function MPSKit._record_reclaim_pins!(x::MPSKit.JordanMPO_AC2_Hamiltonian, delta::Int)::Nothing
    ismissing(x.II) || MPSKit._record_reclaim_pins!(x.II, delta)
    ismissing(x.IC) || MPSKit._record_reclaim_pins!(x.IC, delta)
    ismissing(x.ID) || MPSKit._record_reclaim_pins!(x.ID, delta)
    ismissing(x.CB) || MPSKit._record_reclaim_pins!(x.CB, delta)
    ismissing(x.CA) || MPSKit._record_reclaim_pins!(x.CA, delta)
    ismissing(x.AB) || MPSKit._record_reclaim_pins!(x.AB, delta)
    ismissing(x.AA) || MPSKit._record_reclaim_pins!(x.AA, delta)
    ismissing(x.BE) || MPSKit._record_reclaim_pins!(x.BE, delta)
    ismissing(x.DE) || MPSKit._record_reclaim_pins!(x.DE, delta)
    ismissing(x.EE) || MPSKit._record_reclaim_pins!(x.EE, delta)
    ismissing(x.GL_I) || MPSKit._record_reclaim_pins!(x.GL_I, delta)
    ismissing(x.GR_E) || MPSKit._record_reclaim_pins!(x.GR_E, delta)
    ismissing(x._CA_perm) || MPSKit._record_reclaim_pins!(x._CA_perm, delta)
    ismissing(x._AB_perm) || MPSKit._record_reclaim_pins!(x._AB_perm, delta)
    return nothing
end
MPSKit._record_reclaim_pins!(x::MPSKit.MultipliedOperator, delta::Int)::Nothing =
    MPSKit._record_reclaim_pins!(x.op, delta)
MPSKit._record_reclaim_pins!(x::MPSKit.ScratchOutputOperator, delta::Int)::Nothing =
    MPSKit._record_reclaim_pins!(x.op, delta)
MPSKit._record_reclaim_pins!(x::MPSKit.LinearCombination, delta::Int)::Nothing =
    MPSKit._record_reclaim_pins!(x.opps, delta)
function MPSKit._record_reclaim_pins!(x::MPSKit.LazySum, delta::Int)::Nothing
    for op in x.ops
        MPSKit._record_reclaim_pins!(op, delta)
    end
    return nothing
end
MPSKit._record_reclaim_pins!(x::Base.Fix2, delta::Int)::Nothing =
    MPSKit._record_reclaim_pins!(x.f, delta)

function _reclaim_host_env_dev_caches!()::Nothing
    CUDA.functional() && _is_host_env_capturing() && return nothing
    pending_ctxs = nothing
    early_unreg_all = false
    early_exit = false
    # Single-pass scan under `_HOST_ENV_CACHE_LOCK` BEFORE syncing so live-busy-only contexts
    # are never synced and each eligible context is synced exactly once outside locks.
    dropped_owners = nothing
    dropped_list = nothing
    partial_candidates = nothing
    ctxs_to_sync = nothing
    any_has_done = false
    cur_stack = _current_task_dev_cache_stack()
    @lock _HOST_ENV_CACHE_LOCK begin
        pending_ctxs = _collect_pending_unsynced_ctxs_locked!(nothing)
        if isempty(_HOST_ENV_DEV_CACHES)
            if pending_ctxs === nothing && isempty(_HOST_ENV_DEFERRED_UNREG_OWNERS)
                if _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0 && _HOST_ENV_UNREGISTERING_ALL[] == 0
                    _HOST_ENV_UNREGISTERING_ALL[] += 1
                    early_unreg_all = true
                end
                early_exit = true
            elseif pending_ctxs !== nothing
                ctxs_to_sync = Set{CUDA.CuContext}(keys(pending_ctxs))
            end
        else
            # Single-pass scan under `_HOST_ENV_CACHE_LOCK` BEFORE syncing.
            ctxs_local = pending_ctxs === nothing ? nothing : Set{CUDA.CuContext}(keys(pending_ctxs))
            caches = collect(pairs(_HOST_ENV_DEV_CACHES))
            snap_dirty = false
            dlist = nothing
            downers = nothing
            pcands = nothing
            any_done = false
            try
                for (ckey, c) in caches
                    # Skip caches actively held by another task without blocking `_HOST_ENV_CACHE_LOCK`
                    # behind slow DMA/sync/mmap I/O under `c.lock`; same-task reclaim still proceeds.
                    own_users = 0
                    if cur_stack !== nothing
                        @inbounds for si in eachindex(cur_stack)
                            cur_stack[si] === c && (own_users += 1)
                        end
                    end
                    c.users[] > own_users && continue
                    @lock c.lock begin
                        live_busy, has_done = _scan_other_tasks_locked(c)
                        if !live_busy
                            gen = c.task_gen
                            if _cuda_ctx_isvalid(c.ctx)
                                ctxs_local === nothing && (ctxs_local = Set{CUDA.CuContext}())
                                push!(ctxs_local, c.ctx)
                            end
                            has_done && (any_done = true)
                            p1 = !isnothing(c.val1) && MPSKit._is_tensor_reclaim_pinned(c.val1)
                            p2 = !isnothing(c.val2) && MPSKit._is_tensor_reclaim_pinned(c.val2)
                            pp = !isnothing(c.pf_val) && MPSKit._is_tensor_reclaim_pinned(c.pf_val)
                            if !(p1 || p2 || pp)
                                # Delete from `_HOST_ENV_DEV_CACHES` and mark `cleared = true` while
                                # holding `_HOST_ENV_CACHE_LOCK` -> `c.lock` after confirming `c` is not
                                # in use by another live task, so no concurrent `_get_dev_cache` /
                                # `_acquire_dev_cache` can hand `c` out and orphan it. Track in-flight
                                # sync persistently until finalization so concurrent reclaims cannot
                                # unregister host ranges before sync finishes.
                                oid_k = ckey[2]
                                owner = c.owner_ref.value
                                dlist === nothing && (dlist = Tuple{Tuple{UInt, UInt, DataType}, Any, Bool, UInt}[])
                                if owner !== nothing
                                    downers === nothing && (downers = Dict{UInt, Any}())
                                    downers[oid_k] = owner
                                end
                                did_ctx = false
                                did_owner = false
                                did_push = false
                                try
                                    _inc_inflight_ctx_locked!(c.ctx)
                                    did_ctx = true
                                    if oid_k != UInt(0)
                                        _inc_inflight_owner_locked!(oid_k)
                                        did_owner = true
                                    end
                                    push!(dlist, (ckey, c, has_done, oid_k))
                                    did_push = true
                                    _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] += 1
                                catch
                                    did_push && pop!(dlist)
                                    did_owner && _dec_inflight_owner_locked!(oid_k)
                                    did_ctx && _dec_inflight_ctx_locked!(c.ctx)
                                    rethrow()
                                end
                                delete!(_HOST_ENV_DEV_CACHES, ckey)
                                snap_dirty = true
                                @atomic c.cleared = true
                            else
                                pcands === nothing && (pcands = Tuple{Any, Bool, UInt64}[])
                                push!(pcands, (c, has_done, gen))
                            end
                        end
                    end
                end
            catch
                if dlist !== nothing
                    for (ekey, ec, _, eoid) in dlist
                        _HOST_ENV_DEV_CACHES[ekey] = ec
                        @atomic ec.cleared = false
                        _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] -= 1
                        eoid != UInt(0) && _dec_inflight_owner_locked!(eoid)
                        _dec_inflight_ctx_locked!(ec.ctx)
                    end
                end
                rethrow()
            finally
                snap_dirty && _sync_dev_caches_snapshot_locked!()
            end
            ctxs_to_sync = ctxs_local
            dropped_list = dlist
            dropped_owners = downers
            partial_candidates = pcands
            any_has_done = any_done
        end
    end
    if early_exit
        if early_unreg_all
            try
                _unregister_all_host_ranges!()
            finally
                _release_teardown_reservations!(nothing, true)
            end
        end
        return nothing
    end
    synced_ctxs = Dict{CUDA.CuContext, Bool}()
    finalized_count = 0
    lru_drop_owners = nothing
    unreg_oids = nothing
    do_unreg_all = false
    deferred_oids = nothing
    try
        try
            if ctxs_to_sync !== nothing
                for ctx in ctxs_to_sync
                    synced_ctxs[ctx] = _sync_host_env_ctx!(ctx)
                end
                any_has_done && _maybe_reclaim_after_sync_hook!(nothing, :reclaim_done)
            end
            if dropped_list !== nothing
                for (_, c, _, _) in dropped_list
                    ctx_synced = get(synced_ctxs, c.ctx, false)
                    _clear_dev_slot_cache!(
                        c; free = ctx_synced, unregister_host = false, drop_lru = false,
                        protect_other_tasks = false,
                    )
                end
            end
            if partial_candidates !== nothing
                for (c, init_has_done, init_gen) in partial_candidates
                    ctx_synced = get(synced_ctxs, c.ctx, false)
                    has_done_sync = init_has_done && ctx_synced
                    synced_gen = init_gen
                    v1_f = nothing
                    v2_f = nothing
                    pf_f = nothing
                    do_free = false
                    # Run `_sync_pf_events_locked!` and unpinned-slot detachment outside `_HOST_ENV_CACHE_LOCK`
                    # under `c.lock` alone. Compare `c.task_gen == synced_gen` so a task that acquires,
                    # launches async GPU work, releases, and exits after the sync triggers one re-sync (or
                    # skips freeing/pruning this pass if a second late exit happens during re-sync).
                    for attempt in 1:2
                        rescan_sync = false
                        rescan_gen = UInt64(0)
                        v1_f, v2_f, pf_f, do_free, rescan_sync, rescan_gen = @lock c.lock begin
                            if c.cleared
                                (nothing, nothing, nothing, false, false, UInt64(0))
                            else
                                live_busy, has_done = _scan_other_tasks_locked(c)
                                if live_busy
                                    (nothing, nothing, nothing, false, false, UInt64(0))
                                elseif has_done && (!has_done_sync || c.task_gen != synced_gen)
                                    if attempt == 1
                                        (nothing, nothing, nothing, false, true, c.task_gen)
                                    else
                                        (nothing, nothing, nothing, false, false, UInt64(0))
                                    end
                                else
                                    if has_done
                                        _prune_done_tasks_after_sync_locked!(c)
                                    end
                                    p1 = !isnothing(c.val1) && MPSKit._is_tensor_reclaim_pinned(c.val1)
                                    p2 = !isnothing(c.val2) && MPSKit._is_tensor_reclaim_pinned(c.val2)
                                    pp = !isnothing(c.pf_val) && MPSKit._is_tensor_reclaim_pinned(c.pf_val)
                                    synced_pf = ctx_synced && _sync_pf_events_locked!(c; sync_dma = true, sync_use = true)
                                    pf_old = nothing
                                    if !pp && !isnothing(c.pf_val) && synced_pf
                                        pf_old = c.pf_val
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
                                        ctx_synced && (v1f = old1)
                                    end
                                    v2f = nothing
                                    if !p2 && !isnothing(c.val2)
                                        old2 = c.val2
                                        c.key2 = 0
                                        c.val2 = nothing
                                        ctx_synced && (v2f = old2)
                                    end
                                    if c.key1 != 0 && !isnothing(c.val1)
                                        c.mru = 0x01
                                    elseif c.key2 != 0 && !isnothing(c.val2)
                                        c.mru = 0x02
                                    else
                                        c.mru = 0x00
                                    end
                                    c.epoch += UInt64(1)
                                    _sync_cache_active_keys_locked!(c)
                                    (v1f, v2f, pf_old, ctx_synced, false, UInt64(0))
                                end
                            end
                        end
                        if rescan_sync
                            ctx_synced = _sync_host_env_ctx!(c.ctx)
                            has_done_sync = ctx_synced
                            synced_gen = rescan_gen
                            _maybe_reclaim_after_sync_hook!(c, :partial_resync)
                            !has_done_sync && break
                        else
                            break
                        end
                    end
                    if do_free && _cuda_ctx_isvalid(c.ctx)
                        let v1_d = v1_f, v2_d = v2_f, pf_d = pf_f
                            _with_valid_ctx(c.ctx) do
                                if !isnothing(v1_d) && !MPSKit._is_tensor_reclaim_pinned(v1_d)
                                    MPSKit._free_temp_gpu_tensor!(v1_d)
                                end
                                if !isnothing(v2_d) && v2_d !== v1_d && !MPSKit._is_tensor_reclaim_pinned(v2_d)
                                    MPSKit._free_temp_gpu_tensor!(v2_d)
                                end
                                if !isnothing(pf_d) && pf_d !== v1_d && pf_d !== v2_d && !MPSKit._is_tensor_reclaim_pinned(pf_d)
                                    MPSKit._free_temp_gpu_tensor!(pf_d)
                                end
                            end
                        end
                    end
                end
            end
            # Finalize persistent sync markers and reserve per-owner / global teardown inside `try`
            # so `finally` rolls back only unfinalized inflight counters on unwinding exceptions and
            # there is no unlocked gap between decrementing inflight counts and reserving teardown.
            @lock _HOST_ENV_CACHE_LOCK begin
                cleared_oids = _prune_synced_unsynced_ctxs_locked!(synced_ctxs, pending_ctxs; sync_snap = false)
                if dropped_list !== nothing
                    for idx in eachindex(dropped_list)
                        _, c, _, oid_k = @inbounds dropped_list[idx]
                        if !get(synced_ctxs, c.ctx, false)
                            _record_unsynced_ctx_locked!(oid_k, c.ctx; sync_snap = false)
                        end
                        finalized_count = idx
                        _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] -= 1
                        oid_k != UInt(0) && _dec_inflight_owner_locked!(oid_k)
                        _dec_inflight_ctx_locked!(c.ctx; sync_snap = false)
                    end
                end
                _sync_unsafe_ctxs_snapshot_locked!()
                no_unsynced_global = isempty(_HOST_ENV_UNSYNCED_GLOBAL_CTXS)
                if dropped_owners !== nothing
                    for (k, _) in _HOST_ENV_DEV_CACHES
                        delete!(dropped_owners, k[2])
                        isempty(dropped_owners) && break
                    end
                    for (oid, owner) in dropped_owners
                        haskey(_HOST_ENV_INFLIGHT_SYNC_OWNERS, oid) && continue
                        lru_drop_owners === nothing && (lru_drop_owners = Any[])
                        push!(lru_drop_owners, owner)
                        if !haskey(_HOST_ENV_UNSYNCED_OWNER_CTXS, oid) &&
                                get(_HOST_ENV_UNREGISTERING_OWNERS, oid, 0) == 0 &&
                                _HOST_ENV_UNREGISTERING_ALL[] == 0
                            unreg_oids === nothing && (unreg_oids = UInt[])
                            _HOST_ENV_UNREGISTERING_OWNERS[oid] = 1
                            try
                                push!(unreg_oids, oid)
                            catch
                                delete!(_HOST_ENV_UNREGISTERING_OWNERS, oid)
                                rethrow()
                            end
                            isempty(_HOST_ENV_DEFERRED_UNREG_OWNERS) || delete!(_HOST_ENV_DEFERRED_UNREG_OWNERS, oid)
                        end
                    end
                end
                if cleared_oids !== nothing
                    live_cleared = nothing
                    if length(cleared_oids) > 1
                        live_cleared = Set{UInt}()
                        for (k, _) in _HOST_ENV_DEV_CACHES
                            push!(live_cleared, k[2])
                        end
                    end
                    for oid in cleared_oids
                        haskey(_HOST_ENV_INFLIGHT_SYNC_OWNERS, oid) && continue
                        haskey(_HOST_ENV_UNSYNCED_OWNER_CTXS, oid) && continue
                        if live_cleared !== nothing
                            oid in live_cleared && continue
                        else
                            _owner_has_live_cache_locked(oid) && continue
                        end
                        if get(_HOST_ENV_UNREGISTERING_OWNERS, oid, 0) == 0 &&
                                _HOST_ENV_UNREGISTERING_ALL[] == 0
                            unreg_oids === nothing && (unreg_oids = UInt[])
                            _HOST_ENV_UNREGISTERING_OWNERS[oid] = 1
                            try
                                push!(unreg_oids, oid)
                            catch
                                delete!(_HOST_ENV_UNREGISTERING_OWNERS, oid)
                                rethrow()
                            end
                            isempty(_HOST_ENV_DEFERRED_UNREG_OWNERS) || delete!(_HOST_ENV_DEFERRED_UNREG_OWNERS, oid)
                        end
                    end
                end
                if !isempty(_HOST_ENV_DEFERRED_UNREG_OWNERS)
                    for oid in collect(_HOST_ENV_DEFERRED_UNREG_OWNERS)
                        haskey(_HOST_ENV_INFLIGHT_SYNC_OWNERS, oid) && continue
                        haskey(_HOST_ENV_UNSYNCED_OWNER_CTXS, oid) && continue
                        if _owner_has_live_cache_locked(oid)
                            delete!(_HOST_ENV_DEFERRED_UNREG_OWNERS, oid)
                            continue
                        end
                        if get(_HOST_ENV_UNREGISTERING_OWNERS, oid, 0) == 0 &&
                                _HOST_ENV_UNREGISTERING_ALL[] == 0
                            unreg_oids === nothing && (unreg_oids = UInt[])
                            _HOST_ENV_UNREGISTERING_OWNERS[oid] = 1
                            try
                                push!(unreg_oids, oid)
                            catch
                                delete!(_HOST_ENV_UNREGISTERING_OWNERS, oid)
                                rethrow()
                            end
                            delete!(_HOST_ENV_DEFERRED_UNREG_OWNERS, oid)
                        end
                    end
                end
                if isempty(_HOST_ENV_DEV_CACHES) &&
                        _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0 &&
                        no_unsynced_global &&
                        isempty(_HOST_ENV_UNSYNCED_OWNER_CTXS) &&
                        _HOST_ENV_UNREGISTERING_ALL[] == 0
                    _HOST_ENV_UNREGISTERING_ALL[] += 1
                    empty!(_HOST_ENV_DEFERRED_UNREG_OWNERS)
                    do_unreg_all = true
                end
            end
        finally
            if dropped_list !== nothing && finalized_count < length(dropped_list)
                @lock _HOST_ENV_CACHE_LOCK begin
                    for idx in (finalized_count + 1):length(dropped_list)
                        _, c, _, oid_k = @inbounds dropped_list[idx]
                        if !get(synced_ctxs, c.ctx, false)
                            _record_unsynced_ctx_locked!(oid_k, c.ctx; sync_snap = false)
                        end
                        _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] -= 1
                        oid_k != UInt(0) && _dec_inflight_owner_locked!(oid_k)
                        _dec_inflight_ctx_locked!(c.ctx; sync_snap = false)
                    end
                    _sync_unsafe_ctxs_snapshot_locked!()
                end
            end
        end
        if lru_drop_owners !== nothing || unreg_oids !== nothing || do_unreg_all
            if lru_drop_owners !== nothing
                for owner in lru_drop_owners
                    MPSKit._host_env_lru_drop_owner!(owner)
                end
            end
            if do_unreg_all
                _unregister_all_host_ranges!()
            elseif unreg_oids !== nothing
                for oid in unreg_oids
                    if MPSKit.Defaults._test_hooks_enabled()
                        hook = _HOST_ENV_BEFORE_UNREG_HOOK[]
                        isnothing(hook) || hook(oid)
                    end
                    _, skipped_owner = _unregister_host_ranges_for_owner_checked!(oid)
                    if skipped_owner
                        deferred_oids === nothing && (deferred_oids = UInt[])
                        push!(deferred_oids, oid)
                    end
                end
            end
        elseif _HOST_ENV_REG_RETIRED_FLAG[]
            _drain_retired_host_registrations!()
        end
    finally
        _release_teardown_reservations!(unreg_oids, do_unreg_all, deferred_oids)
    end
    return nothing
end

