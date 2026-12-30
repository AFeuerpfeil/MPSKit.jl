# Per-task stack of currently active `_DevSlotCache` operations (between `_acquire_dev_cache`
# and `_release_dev_cache!`), stored lazily in TLS so steady-state push/pop allocates 0 B.
const _DEV_CACHE_USERS_KEY = :mpskit_dev_cache_users

@inline function _get_task_dev_cache_stack()::Vector{Any}
    tls = current_task().storage
    if tls === nothing
        st = sizehint!(Any[], 4)
        task_local_storage(_DEV_CACHE_USERS_KEY, st)
        return st
    end
    st = get(tls, _DEV_CACHE_USERS_KEY, nothing)
    if st === nothing
        st_new = sizehint!(Any[], 4)
        tls[_DEV_CACHE_USERS_KEY] = st_new
        return st_new
    end
    return st::Vector{Any}
end

@inline function _current_task_dev_cache_stack()::Union{Nothing, Vector{Any}}
    tls = current_task().storage
    tls === nothing && return nothing
    st = get(tls, _DEV_CACHE_USERS_KEY, nothing)
    st === nothing && return nothing
    return st::Vector{Any}
end

# Per-container 2-slot GPU staging cache with explicit live-user & live-task tracking:
# - `users`: atomic count of tasks currently executing a cache slot operation
#   (`_acquire_dev_cache` .. `_release_dev_cache!`). Combined with the task-local stack
#   `_DEV_CACHE_USERS_KEY`, `users[] > _current_task_cache_user_count(c)` detects another task
#   mid-operation even before `c.lock` is acquired.
# - `last_task` & `other_tasks`: tasks that have obtained slot tensors from `c` since the last
#   clear and are still `!istaskdone(t)`. Because slot getters hand out raw device tensors that
#   callers may retain after returning, live tasks in `(last_task, other_tasks)` protect `c`
#   from OOM reclaim until those tasks finish; finished tasks (`istaskdone`) are pruned lazily.
# - `multi_task`: disables in-place reuse, immediate `unsafe_free!` on eviction, and async
#   1-step prefetch while multiple tasks share `c` (or when manually forced for testing).
#   Stays `true` across normal slot operations even if another task's CPU `Task` exited,
#   and only resets to `false` once GPU context/stream completion is verified during a synced
#   clear/prune (`_prune_done_tasks_after_sync_locked!`). Never blocks OOM reclaim after
#   other tasks finish.
# - `has_done_other`: tracks whether any finished (`istaskdone`) other task has touched `c`
#   since the last synced clear/prune; finished `Task` handles are eagerly swap-popped out of
#   `other_tasks` so only live tasks are retained (zero O(N²) growth).
# - `task_gen`: monotonic counter bumped whenever `last_task`, `other_tasks`, or `has_done_other`
#   transitions. Synced reclaim/clear captures `task_gen` before syncing `c.ctx` and verifies
#   `c.task_gen == synced_gen` after re-taking `c.lock` so a task that acquires, launches async
#   GPU work, and exits between the sync and lock re-acquisition never misses a sync.
mutable struct _DevSlotCache{DT}
    const ctx::CUDA.CuContext
    const ctx_id::UInt
    const owner_ref::WeakRef
    const lock::ReentrantLock
    const users::Threads.Atomic{Int}
    const staging_pinned_bytes::Threads.Atomic{Int64}
    const ak1::Threads.Atomic{Int}
    const ak2::Threads.Atomic{Int}
    const apk::Threads.Atomic{Int}
    key1::Int
    val1::Union{Nothing, DT}
    key2::Int
    val2::Union{Nothing, DT}
    mru::UInt8
    last_task::Union{Nothing, Task}
    other_tasks::Union{Nothing, Vector{Task}}
    multi_task::Bool
    has_done_other::Bool
    task_gen::UInt64
    epoch::UInt64
    @atomic cleared::Bool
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

const _RECLAIM_AFTER_SYNC_HOOK = Ref{Any}(nothing)
const _HOST_ENV_SYNC_FAIL_HOOK = Ref{Any}(nothing)

@inline function _maybe_reclaim_after_sync_hook!(c, phase::Symbol)::Nothing
    MPSKit.Defaults._test_hooks_enabled() || return nothing
    hook = _RECLAIM_AFTER_SYNC_HOOK[]
    isnothing(hook) || hook(c, phase)
    return nothing
end

@inline function _host_env_sync_forced_fail(ctx::CUDA.CuContext)::Bool
    MPSKit.Defaults._test_hooks_enabled() || return false
    hook = _HOST_ENV_SYNC_FAIL_HOOK[]
    return !isnothing(hook) && (hook(ctx) === true)
end

@inline function _sync_host_env_ctx!(ctx::CUDA.CuContext)::Bool
    _host_env_sync_forced_fail(ctx) && return false
    cs_ok = _sync_host_env_copy_stream!(ctx)
    ctx_ok = _sync_context!(ctx)
    return cs_ok && ctx_ok
end

const _HOST_ENV_CACHE_LOCK = ReentrantLock()
const _HOST_ENV_TEARDOWN_COND = Threads.Condition(_HOST_ENV_CACHE_LOCK)
# Keyed by `(ctx_id::UInt, objectid(owner_vector)::UInt, DT::DataType)` -> `_DevSlotCache{DT}`
const _HOST_ENV_DEV_CACHES = Dict{Tuple{UInt, UInt, DataType}, Any}()
const _HOST_ENV_DEV_CACHES_COUNT = Threads.Atomic{Int}(0)
# Persistent cross-reclaim tracking of dropped caches whose context sync is in flight or failed,
# plus active `cuMemHostUnregister` teardown reservations. All guarded by `_HOST_ENV_CACHE_LOCK`.
const _HOST_ENV_INFLIGHT_SYNC_OWNERS = Dict{UInt, Int}()
const _HOST_ENV_INFLIGHT_SYNC_CTXS = Dict{CUDA.CuContext, Int}()
const _HOST_ENV_INFLIGHT_SYNC_GLOBAL = Ref{Int}(0)
const _HOST_ENV_UNSYNCED_GEN = Ref{UInt64}(0)
const _HOST_ENV_UNSYNCED_OWNER_CTXS = Dict{UInt, Dict{CUDA.CuContext, UInt64}}()
const _HOST_ENV_UNSYNCED_GLOBAL_CTXS = Dict{CUDA.CuContext, UInt64}()
const _HOST_ENV_DEFERRED_UNREG_OWNERS = Set{UInt}()
const _HOST_ENV_UNREGISTERING_OWNERS = Dict{UInt, Int}()
const _HOST_ENV_UNREGISTERING_ALL = Ref{Int}(0)
const _HOST_ENV_TEARDOWN_TIMEOUT_SEC = Ref{Float64}(30.0)
const _HOST_ENV_TEARDOWN_WAIT_HOOK = Ref{Any}(nothing)
const _HOST_ENV_INC_INFLIGHT_HOOK = Ref{Any}(nothing)
const _HOST_ENV_BEFORE_UNREG_HOOK = Ref{Any}(nothing)

mutable struct _UnsafeCtxsSnapshotRef
    @atomic ctxs::Set{CUDA.CuContext}
end
const _HOST_ENV_UNSAFE_CTXS_EMPTY = Set{CUDA.CuContext}()
const _HOST_ENV_UNSAFE_CTXS_SNAPSHOT = _UnsafeCtxsSnapshotRef(_HOST_ENV_UNSAFE_CTXS_EMPTY)

@inline function _sync_unsafe_ctxs_snapshot_locked!()::Set{CUDA.CuContext}
    if isempty(_HOST_ENV_UNSYNCED_GLOBAL_CTXS) && isempty(_HOST_ENV_INFLIGHT_SYNC_CTXS)
        @atomic :release _HOST_ENV_UNSAFE_CTXS_SNAPSHOT.ctxs = _HOST_ENV_UNSAFE_CTXS_EMPTY
        return _HOST_ENV_UNSAFE_CTXS_EMPTY
    end
    s = Set{CUDA.CuContext}()
    for (ctx, _) in _HOST_ENV_UNSYNCED_GLOBAL_CTXS
        push!(s, ctx)
    end
    for (ctx, _) in _HOST_ENV_INFLIGHT_SYNC_CTXS
        push!(s, ctx)
    end
    @atomic :release _HOST_ENV_UNSAFE_CTXS_SNAPSHOT.ctxs = s
    return s
end

@inline function _current_unsafe_ctxs()::Set{CUDA.CuContext}
    return @atomic :acquire _HOST_ENV_UNSAFE_CTXS_SNAPSHOT.ctxs
end

@inline function _inc_inflight_owner_locked!(oid::UInt)::Nothing
    if MPSKit.Defaults._test_hooks_enabled()
        hook = _HOST_ENV_INC_INFLIGHT_HOOK[]
        isnothing(hook) || hook(oid)
    end
    _HOST_ENV_INFLIGHT_SYNC_OWNERS[oid] = get(_HOST_ENV_INFLIGHT_SYNC_OWNERS, oid, 0) + 1
    return nothing
end

@inline function _dec_inflight_owner_locked!(oid::UInt)::Nothing
    n = get(_HOST_ENV_INFLIGHT_SYNC_OWNERS, oid, 0) - 1
    if n <= 0
        delete!(_HOST_ENV_INFLIGHT_SYNC_OWNERS, oid)
    else
        _HOST_ENV_INFLIGHT_SYNC_OWNERS[oid] = n
    end
    return nothing
end

@inline function _inc_inflight_ctx_locked!(ctx::CUDA.CuContext)::Nothing
    _cuda_ctx_isvalid(ctx) || return nothing
    prev = get(_HOST_ENV_INFLIGHT_SYNC_CTXS, ctx, 0)
    _HOST_ENV_INFLIGHT_SYNC_CTXS[ctx] = prev + 1
    if prev == 0
        try
            _sync_unsafe_ctxs_snapshot_locked!()
        catch
            delete!(_HOST_ENV_INFLIGHT_SYNC_CTXS, ctx)
            rethrow()
        end
    end
    return nothing
end

@inline function _dec_inflight_ctx_locked!(ctx::CUDA.CuContext; sync_snap::Bool = true)::Bool
    prev = get(_HOST_ENV_INFLIGHT_SYNC_CTXS, ctx, 0)
    prev <= 0 && return false
    if prev == 1
        delete!(_HOST_ENV_INFLIGHT_SYNC_CTXS, ctx)
        sync_snap && _sync_unsafe_ctxs_snapshot_locked!()
        return true
    else
        _HOST_ENV_INFLIGHT_SYNC_CTXS[ctx] = prev - 1
        return false
    end
end

@inline function _record_unsynced_ctx_locked!(
        oid::UInt, ctx::CUDA.CuContext; sync_snap::Bool = true
    )::Nothing
    _cuda_ctx_isvalid(ctx) || return nothing
    already_global = haskey(_HOST_ENV_UNSYNCED_GLOBAL_CTXS, ctx)
    gen = (_HOST_ENV_UNSYNCED_GEN[] += UInt64(1))
    _HOST_ENV_UNSYNCED_GLOBAL_CTXS[ctx] = gen
    if oid != UInt(0)
        d = get(_HOST_ENV_UNSYNCED_OWNER_CTXS, oid, nothing)
        if d === nothing
            d = Dict{CUDA.CuContext, UInt64}()
            _HOST_ENV_UNSYNCED_OWNER_CTXS[oid] = d
        end
        d[ctx] = gen
    end
    sync_snap && !already_global && _sync_unsafe_ctxs_snapshot_locked!()
    return nothing
end

@inline function _collect_pending_unsynced_ctxs_locked!(
        ctxs::Union{Nothing, Dict{CUDA.CuContext, UInt64}}
    )::Union{Nothing, Dict{CUDA.CuContext, UInt64}}
    if !isempty(_HOST_ENV_UNSYNCED_GLOBAL_CTXS)
        ctxs === nothing && (ctxs = Dict{CUDA.CuContext, UInt64}())
        for (ctx, gen) in _HOST_ENV_UNSYNCED_GLOBAL_CTXS
            cur = get(ctxs, ctx, UInt64(0))
            gen > cur && (ctxs[ctx] = gen)
        end
    end
    if !isempty(_HOST_ENV_UNSYNCED_OWNER_CTXS)
        ctxs === nothing && (ctxs = Dict{CUDA.CuContext, UInt64}())
        for d in values(_HOST_ENV_UNSYNCED_OWNER_CTXS)
            for (ctx, gen) in d
                cur = get(ctxs, ctx, UInt64(0))
                gen > cur && (ctxs[ctx] = gen)
            end
        end
    end
    return ctxs
end

function _prune_synced_unsynced_ctxs_locked!(
        synced_ctxs::Dict{CUDA.CuContext, Bool},
        pending_ctxs::Union{Nothing, Dict{CUDA.CuContext, UInt64}};
        sync_snap::Bool = true,
    )::Union{Nothing, Vector{UInt}}
    pending_ctxs === nothing && return nothing
    global_changed = false
    for (ctx, cap_gen) in pending_ctxs
        if !_cuda_ctx_isvalid(ctx)
            haskey(_HOST_ENV_UNSYNCED_GLOBAL_CTXS, ctx) && (delete!(_HOST_ENV_UNSYNCED_GLOBAL_CTXS, ctx); global_changed = true)
        elseif get(synced_ctxs, ctx, false)
            cur_gen = get(_HOST_ENV_UNSYNCED_GLOBAL_CTXS, ctx, UInt64(0))
            if cur_gen != UInt64(0) && cur_gen <= cap_gen
                delete!(_HOST_ENV_UNSYNCED_GLOBAL_CTXS, ctx)
                global_changed = true
            end
        end
    end
    cleared_oids = nothing
    if !isempty(_HOST_ENV_UNSYNCED_OWNER_CTXS)
        for (oid, d) in collect(_HOST_ENV_UNSYNCED_OWNER_CTXS)
            for (ctx, cap_gen) in pending_ctxs
                if !_cuda_ctx_isvalid(ctx)
                    delete!(d, ctx)
                elseif get(synced_ctxs, ctx, false)
                    cur_gen = get(d, ctx, UInt64(0))
                    cur_gen != UInt64(0) && cur_gen <= cap_gen && delete!(d, ctx)
                end
            end
            if isempty(d)
                delete!(_HOST_ENV_UNSYNCED_OWNER_CTXS, oid)
                cleared_oids === nothing && (cleared_oids = UInt[])
                push!(cleared_oids, oid)
            end
        end
    end
    sync_snap && global_changed && _sync_unsafe_ctxs_snapshot_locked!()
    return cleared_oids
end

function _release_teardown_reservations!(
        unreg_oids::Union{Nothing, Vector{UInt}}, do_unreg_all::Bool,
        deferred_oids::Union{Nothing, Vector{UInt}} = nothing,
    )::Nothing
    (unreg_oids === nothing && !do_unreg_all && deferred_oids === nothing) && return nothing
    @lock _HOST_ENV_CACHE_LOCK begin
        if unreg_oids !== nothing
            for oid in unreg_oids
                n = get(_HOST_ENV_UNREGISTERING_OWNERS, oid, 0) - 1
                if n <= 0
                    delete!(_HOST_ENV_UNREGISTERING_OWNERS, oid)
                else
                    _HOST_ENV_UNREGISTERING_OWNERS[oid] = n
                end
            end
        end
        if deferred_oids !== nothing
            if length(deferred_oids) > 1
                live_owners = Set{UInt}()
                for (k, _) in _HOST_ENV_DEV_CACHES
                    push!(live_owners, k[2])
                end
                for oid in deferred_oids
                    oid in live_owners || push!(_HOST_ENV_DEFERRED_UNREG_OWNERS, oid)
                end
            else
                for oid in deferred_oids
                    _owner_has_live_cache_locked(oid) || push!(_HOST_ENV_DEFERRED_UNREG_OWNERS, oid)
                end
            end
        end
        if do_unreg_all && _HOST_ENV_UNREGISTERING_ALL[] > 0
            _HOST_ENV_UNREGISTERING_ALL[] -= 1
        end
        notify(_HOST_ENV_TEARDOWN_COND; all = true)
    end
    return nothing
end

@noinline function _wait_teardown_clear_locked!(oid::UInt)::Nothing
    timed_out = Ref(false)
    timeout_sec = MPSKit.Defaults._test_hooks_enabled() ? _HOST_ENV_TEARDOWN_TIMEOUT_SEC[] : 30.0
    timer = Timer(timeout_sec) do _
        try
            @lock _HOST_ENV_CACHE_LOCK begin
                timed_out[] = true
                notify(_HOST_ENV_TEARDOWN_COND; all = true)
            end
        catch
        end
    end
    try
        while _HOST_ENV_UNREGISTERING_ALL[] > 0 ||
                (!isempty(_HOST_ENV_UNREGISTERING_OWNERS) &&
                get(_HOST_ENV_UNREGISTERING_OWNERS, oid, 0) > 0)
            if timed_out[]
                error("Timed out waiting for HostEnvStorage teardown reservation on owner $(oid)")
            end
            if MPSKit.Defaults._test_hooks_enabled()
                hook = _HOST_ENV_TEARDOWN_WAIT_HOOK[]
                isnothing(hook) || hook(oid)
            end
            wait(_HOST_ENV_TEARDOWN_COND)
        end
    finally
        close(timer)
    end
    return nothing
end

function _owner_has_live_cache_locked(oid::UInt)::Bool
    for (k, _) in _HOST_ENV_DEV_CACHES
        k[2] == oid && return true
    end
    return false
end

mutable struct _DevCacheSnapshotRef
    @atomic caches::Vector{Any}
end
const _HOST_ENV_DEV_CACHES_SNAPSHOT = _DevCacheSnapshotRef(Any[])

@inline function _sync_dev_caches_snapshot_locked!()::Nothing
    @atomic :release _HOST_ENV_DEV_CACHES_SNAPSHOT.caches = collect(values(_HOST_ENV_DEV_CACHES))
    _HOST_ENV_DEV_CACHES_COUNT[] = length(_HOST_ENV_DEV_CACHES)
    return nothing
end

@inline function _sync_cache_active_keys_locked!(c::_DevSlotCache)::Nothing
    c.ak1[] = c.key1
    c.ak2[] = c.key2
    c.apk[] = c.pf_key
    return nothing
end

@inline function _sync_cache_staging_pinned_bytes_locked!(c::_DevSlotCache)::Nothing
    b = Int64(0)
    pp = c.pf_pinned
    if !isnothing(pp) && !pp.freed
        b += Int64(length(pp.data))
    end
    sp = c.sync_pinned
    if !isnothing(sp) && !sp.freed
        b += Int64(length(sp.data))
    end
    c.staging_pinned_bytes[] = b
    return nothing
end

@inline function _enter_dev_cache_user!(cache::_DevSlotCache)::Nothing
    st = _get_task_dev_cache_stack()
    push!(st, cache)
    Threads.atomic_add!(cache.users, 1)
    return nothing
end

@inline function _exit_dev_cache_user!(cache::_DevSlotCache)::Nothing
    st = _current_task_dev_cache_stack()
    if st !== nothing && !isempty(st)
        if @inbounds(st[end]) === cache
            pop!(st)
        else
            idx = 0
            @inbounds for i in length(st):-1:1
                if st[i] === cache
                    idx = i
                    break
                end
            end
            idx == 0 || deleteat!(st, idx)
        end
    end
    Threads.atomic_sub!(cache.users, 1)
    return nothing
end

@inline function _current_task_cache_user_count(cache::_DevSlotCache)::Int
    st = _current_task_dev_cache_stack()
    st === nothing && return 0
    n = 0
    @inbounds for i in eachindex(st)
        st[i] === cache && (n += 1)
    end
    return n
end

# Pure live/done other-task scan (`cache.lock` must be held).
# Swap-pops any finished (`istaskdone`) tasks from `(last_task, other_tasks)` into
# `has_done_other = true` (bumping `task_gen`) so `other_tasks` never retains dead `Task`s.
# Returns `(live_busy::Bool, has_done_other::Bool)`:
# - `live_busy`: true if another task is actively inside `_acquire_dev_cache` .. `_release_dev_cache!`
#   OR a `!istaskdone` task !== `current_task()` is recorded in `(last_task, other_tasks)`.
# - `has_done_other`: true if any `istaskdone` task !== `current_task()` has touched `cache`
#   since the last synced clear/prune.
@inline function _scan_other_tasks_locked(cache::_DevSlotCache)::Tuple{Bool, Bool}
    cache.users[] > _current_task_cache_user_count(cache) && return (true, false)
    cur = current_task()
    prev = cache.last_task
    if !isnothing(prev) && prev !== cur
        istaskdone(prev) || return (true, false)
        cache.last_task = nothing
        cache.has_done_other = true
        cache.multi_task = true
        cache.task_gen += UInt64(1)
    end
    ot = cache.other_tasks
    if !isnothing(ot)
        i = 1
        while i <= length(ot)
            t = @inbounds ot[i]
            if t === cur
                if cache.last_task === nothing
                    cache.last_task = cur
                    cache.task_gen += UInt64(1)
                end
                @inbounds ot[i] = ot[end]
                pop!(ot)
            elseif istaskdone(t)
                cache.has_done_other = true
                cache.multi_task = true
                cache.task_gen += UInt64(1)
                @inbounds ot[i] = ot[end]
                pop!(ot)
            else
                return (true, false)
            end
        end
        isempty(ot) && (cache.other_tasks = nothing)
    end
    return (false, cache.has_done_other)
end

# Prune finished (`istaskdone`) other tasks and reset `has_done_other` / `multi_task` when
# `other_tasks` drains. Caller MUST hold `cache.lock` AND have synchronized `cache.ctx`
# with `cache.task_gen == synced_gen`. Allocation-free swap-pop loop (no `Core.Box`).
@noinline function _prune_done_tasks_after_sync_locked!(cache::_DevSlotCache)::Nothing
    cur = current_task()
    prev = cache.last_task
    if !isnothing(prev) && prev !== cur && istaskdone(prev)
        cache.last_task = nothing
        cache.task_gen += UInt64(1)
    end
    ot = cache.other_tasks
    if !isnothing(ot)
        i = 1
        while i <= length(ot)
            t = @inbounds ot[i]
            if t === cur
                if cache.last_task === nothing
                    cache.last_task = cur
                    cache.task_gen += UInt64(1)
                end
                @inbounds ot[i] = ot[end]
                pop!(ot)
            elseif istaskdone(t) || t === cache.last_task
                cache.task_gen += UInt64(1)
                @inbounds ot[i] = ot[end]
                pop!(ot)
            else
                i += 1
            end
        end
        isempty(ot) && (cache.other_tasks = nothing)
    end
    if cache.has_done_other
        cache.has_done_other = false
        cache.task_gen += UInt64(1)
    end
    if isnothing(cache.other_tasks)
        cache.multi_task = false
    end
    return nothing
end

@inline function _cache_in_use_by_other_task_locked(cache::_DevSlotCache)::Bool
    live_busy, _ = _scan_other_tasks_locked(cache)
    return live_busy
end

@inline function _note_task_locked!(cache::_DevSlotCache)::Bool
    cur = current_task()
    prev = cache.last_task
    if prev === cur && isnothing(cache.other_tasks)
        return cache.multi_task
    end
    return _note_task_slow_locked!(cache, cur, prev)
end

@noinline function _note_task_slow_locked!(
        cache::_DevSlotCache, cur::Task, prev::Union{Nothing, Task}
    )::Bool
    ot = cache.other_tasks
    if !isnothing(ot)
        i = 1
        while i <= length(ot)
            t = @inbounds ot[i]
            if t === cur
                @inbounds ot[i] = ot[end]
                pop!(ot)
                cache.task_gen += UInt64(1)
            elseif istaskdone(t)
                cache.has_done_other = true
                cache.multi_task = true
                cache.task_gen += UInt64(1)
                @inbounds ot[i] = ot[end]
                pop!(ot)
            else
                i += 1
            end
        end
        if isempty(ot)
            cache.other_tasks = nothing
            ot = nothing
        end
    end
    if prev === cur
        return cache.multi_task
    elseif isnothing(prev)
        cache.last_task = cur
        cache.task_gen += UInt64(1)
        if !isnothing(ot) || cache.has_done_other
            cache.multi_task = true
            return true
        end
        return cache.multi_task
    elseif istaskdone(prev)
        # Never retain dead `Task` handles in `other_tasks`; flag `has_done_other` + `multi_task`
        # and bump `task_gen` so synced reclaim/clear knows to sync GPU before freeing/pruning.
        cache.has_done_other = true
        cache.multi_task = true
        cache.last_task = cur
        cache.task_gen += UInt64(1)
        return true
    else
        ot_vec = isnothing(ot) ? (cache.other_tasks = Task[]) : ot::Vector{Task}
        if !(prev in ot_vec)
            push!(ot_vec, prev)
        end
        cache.last_task = cur
        cache.multi_task = true
        cache.task_gen += UInt64(1)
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
            if _cuda_ctx_isvalid(ev.ctx) && _cuda_ctx_isvalid(cache.ctx) &&
                    !_is_host_env_capturing() && !_host_env_sync_forced_fail(cache.ctx)
                res = _with_valid_ctx(cache.ctx) do
                    CUDA.isdone(ev) || CUDA.synchronize(ev)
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
            if _cuda_ctx_isvalid(uev.ctx) && _cuda_ctx_isvalid(cache.ctx) &&
                    !_is_host_env_capturing() && !_host_env_sync_forced_fail(cache.ctx)
                res = _with_valid_ctx(cache.ctx) do
                    CUDA.isdone(uev) || CUDA.synchronize(uev)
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
    cache.apk[] = 0
    cache.epoch += UInt64(1)
    if multi || !synced
        cache.pf_val = nothing
        return nothing
    else
        cache.pf_val = nothing
        return old
    end
end

# Production callers must unlink `c` from `_HOST_ENV_DEV_CACHES` under `_HOST_ENV_CACHE_LOCK`
# before calling `_clear_dev_slot_cache!` (`cleared` is `@atomic` so direct test calls stay
# data-race-free). Unlink the tensors and staging buffers of `c`, and free them unless
# `free = false`, which leaves them to the garbage collector (for contexts that could not be
# synchronized). Also drop any `_HOST_ENV_LRU` entries owned by `c.owner_ref.value` (outside
# `c.lock`). Host `cuMemHostRegister` ranges are kept across routine device-cache clears so
# D2H/H2D stays on the direct DMA path across VUMPS/env steps; pass `unregister_host = true` only
# on environment release, explicit cache reclaim, or compaction.
function _clear_dev_slot_cache!(
        c::_DevSlotCache; free::Bool = true, sync_pf::Bool = false,
        unregister_host::Bool = false, drop_lru::Bool = true,
        protect_other_tasks::Bool = false,
    )::Bool
    init_free = free
    synced_done = false
    synced_gen = UInt64(0)
    if protect_other_tasks
        in_use, has_done, gen = @lock c.lock begin
            lb, hd = _scan_other_tasks_locked(c)
            (lb, hd, c.task_gen)
        end
        in_use && return false
        if free && has_done
            free = _sync_host_env_ctx!(c.ctx)
            synced_done = free
            synced_gen = gen
            _maybe_reclaim_after_sync_hook!(c, :clear)
        end
    end
    owner = c.owner_ref.value
    v1 = v2 = pv = pp = sp = nothing
    do_free = false
    cleared_ok = false
    for attempt in 1:2
        rescan_sync = false
        rescan_gen = UInt64(0)
        cleared_ok, rescan_sync, rescan_gen, v1, v2, pv, pp, sp, do_free = @lock c.lock begin
            can_unlink = true
            local_free = free
            if protect_other_tasks
                in_use2, has_done2 = _scan_other_tasks_locked(c)
                if in_use2
                    can_unlink = false
                elseif has_done2 && (!synced_done || c.task_gen != synced_gen)
                    if free && attempt == 1
                        rescan_sync = true
                        rescan_gen = c.task_gen
                        can_unlink = false
                    elseif !free
                        local_free = false
                    else
                        # Second late task exit during re-sync: do not prune/free/clear this pass.
                        can_unlink = false
                    end
                end
            end
            if !can_unlink
                (false, rescan_sync, rescan_gen, nothing, nothing, nothing, nothing, nothing, false)
            else
                synced = local_free
                if sync_pf && (c.pf_busy || c.pf_pinned_busy || c.pf_need_use_wait)
                    synced = _sync_pf_events_locked!(c; sync_dma = true, sync_use = true) && local_free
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
                c.other_tasks = nothing
                c.multi_task = false
                c.has_done_other = false
                c.task_gen += UInt64(1)
                c.epoch += UInt64(1)
                @atomic c.cleared = true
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
                _sync_cache_active_keys_locked!(c)
                c.staging_pinned_bytes[] = Int64(0)
                (true, false, UInt64(0), a, b, p, pbuf, sbuf, synced)
            end
        end
        if rescan_sync
            free = _sync_host_env_ctx!(c.ctx)
            synced_done = free
            synced_gen = rescan_gen
            _maybe_reclaim_after_sync_hook!(c, :clear_resync)
            continue
        end
        cleared_ok || return false
        break
    end
    # Defer LRU/host-range teardown until after `c.lock` confirms slot detachment and `do_free`
    # confirms both context sync and `_sync_pf_events_locked!` succeeded (same contract for both
    # `protect_other_tasks` modes). If sync failed (outside an active inflight-sync wrapper), record
    # `c.ctx` unsynced BEFORE any retired-registration drain runs.
    if !do_free && _cuda_ctx_isvalid(c.ctx)
        oid_u = owner === nothing ? UInt(0) : objectid(owner)
        @lock _HOST_ENV_CACHE_LOCK begin
            (init_free || !haskey(_HOST_ENV_INFLIGHT_SYNC_CTXS, c.ctx)) &&
                _record_unsynced_ctx_locked!(oid_u, c.ctx)
        end
    end
    if owner !== nothing
        drop_lru && MPSKit._host_env_lru_drop_owner!(owner)
        unregister_host && do_free && _unregister_host_ranges_for_owner!(objectid(owner))
    elseif _HOST_ENV_REG_RETIRED_FLAG[]
        _drain_retired_host_registrations!()
    end
    do_free || return true
    has_gpu = !(isnothing(v1) && isnothing(v2) && isnothing(pv))
    has_pin = !(isnothing(pp) && isnothing(sp))
    (has_gpu || has_pin) || return true
    _cuda_ctx_isvalid(c.ctx) || return true
    _with_valid_ctx(c.ctx) do
        if !isnothing(v1) && !MPSKit._is_tensor_reclaim_pinned(v1)
            MPSKit._free_temp_gpu_tensor!(v1)
        end
        if !isnothing(v2) && v2 !== v1 && !MPSKit._is_tensor_reclaim_pinned(v2)
            MPSKit._free_temp_gpu_tensor!(v2)
        end
        if !isnothing(pv) && pv !== v1 && pv !== v2 && !MPSKit._is_tensor_reclaim_pinned(pv)
            MPSKit._free_temp_gpu_tensor!(pv)
        end
        isnothing(pp) || _free_pinned_buf!(pp)
        if !isnothing(sp) && sp !== pp
            _free_pinned_buf!(sp)
        end
    end
    return true
end

@inline _get_dev_cache(slots, ::Type{DT}) where {DT} =
    _get_dev_cache_impl(slots, DT; acquire_user = false)

@inline _acquire_dev_cache(slots, ::Type{DT}) where {DT} =
    _get_dev_cache_impl(slots, DT; acquire_user = true)

@inline _release_dev_cache!(cache::_DevSlotCache)::Nothing = _exit_dev_cache_user!(cache)

function _get_dev_cache_impl(
        slots, ::Type{DT}; acquire_user::Bool
    )::_DevSlotCache{DT} where {DT}
    owner = MPSKit._slot_container_key(slots)
    ctx = _cuda_ctx()
    ctx_id = _gemm_ctx_id(ctx)
    oid = objectid(owner)
    ckey = (ctx_id, oid, DT)
    stale = nothing
    cache = @lock _HOST_ENV_CACHE_LOCK begin
        if _HOST_ENV_UNREGISTERING_ALL[] > 0 ||
                (!isempty(_HOST_ENV_UNREGISTERING_OWNERS) &&
                get(_HOST_ENV_UNREGISTERING_OWNERS, oid, 0) > 0)
            _wait_teardown_clear_locked!(oid)
        end
        isempty(_HOST_ENV_DEFERRED_UNREG_OWNERS) || delete!(_HOST_ENV_DEFERRED_UNREG_OWNERS, oid)
        existing = get(_HOST_ENV_DEV_CACHES, ckey, nothing)
        live = false
        if existing isa _DevSlotCache{DT} && existing.owner_ref.value === owner &&
                existing.ctx == ctx && _cuda_ctx_isvalid(existing.ctx)
            if acquire_user
                if !existing.cleared
                    _enter_dev_cache_user!(existing)
                    if !existing.cleared
                        live = true
                    else
                        _exit_dev_cache_user!(existing)
                    end
                end
            else
                live = !existing.cleared
            end
        end
        if live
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
                ctx, ctx_id, WeakRef(owner), ReentrantLock(), Threads.Atomic{Int}(0),
                Threads.Atomic{Int64}(Int64(0)),
                Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
                0, nothing, 0, nothing, 0x00,
                acquire_user ? current_task() : nothing, nothing, false, false, UInt64(0), UInt64(0), false,
                0, 0, nothing, nothing, nothing, false, false, false, nothing, nothing,
                nothing, nothing, 0, 0,
            )
            acquire_user && _enter_dev_cache_user!(c_new)
            _HOST_ENV_DEV_CACHES[ckey] = c_new
            _sync_dev_caches_snapshot_locked!()
            c_new
        end
    end
    if !isnothing(stale)
        try
            for s in stale
                _clear_dev_slot_cache!(s; sync_pf = true)
            end
        catch
            acquire_user && _exit_dev_cache_user!(cache)
            rethrow()
        end
    end
    return cache::_DevSlotCache{DT}
end

# Collect active `(objectid(owner), slot_idx)` keys from all live `_DevSlotCache` instances
# (the 2 cached GPU slots + pending prefetch target) so LRU eviction never drops hot slots.
# Lock-free safety: `_HOST_ENV_DEV_CACHES_SNAPSHOT.caches` is never mutated in place after publish
# (`@atomic :release` before `_HOST_ENV_DEV_CACHES_COUNT[]` update, read with `@atomic :acquire`),
# `owner_ref` is `const`, and `ak1`/`ak2`/`apk` are `const Threads.Atomic{Int}` fields (no Dict
# iteration and no torn reads).
function _collect_host_env_active_keys!(protected::Set{Tuple{UInt, Int}})
    _HOST_ENV_DEV_CACHES_COUNT[] == 0 && return protected
    caches = @atomic :acquire _HOST_ENV_DEV_CACHES_SNAPSHOT.caches
    @inbounds for i in eachindex(caches)
        c = caches[i]::_DevSlotCache
        owner = c.owner_ref.value
        owner === nothing && continue
        oid = objectid(owner)
        k1 = c.ak1[]
        k2 = c.ak2[]
        pk = c.apk[]
        k1 != 0 && push!(protected, (oid, k1))
        k2 != 0 && push!(protected, (oid, k2))
        pk != 0 && push!(protected, (oid, pk))
    end
    return protected
end

function _host_env_pinned_staging_bytes()::Int64
    _HOST_ENV_DEV_CACHES_COUNT[] == 0 && return Int64(0)
    caches = @atomic :acquire _HOST_ENV_DEV_CACHES_SNAPSHOT.caches
    total = Int64(0)
    @inbounds for i in eachindex(caches)
        c = caches[i]::_DevSlotCache
        total += c.staging_pinned_bytes[]
    end
    return total
end

function _total_host_env_pinned_bytes()::Int64
    return _host_env_pinned_staging_bytes() + _host_env_registered_bytes()
end

# Inspect live `HostEnvStorage` containers referenced by `_HOST_ENV_DEV_CACHES` to separate
# memory-backed host slot bytes from disk-backed (`MmapStorage`) host slot bytes (E2 MEMLOG).
function _host_env_slot_bytes_breakdown()
    _HOST_ENV_DEV_CACHES_COUNT[] == 0 && return (; mem_bytes = Int64(0), disk_bytes = Int64(0))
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

function _clear_host_env_dev_caches_ext!(
        slots; unregister_host::Bool = false, drop_lru::Bool = true
    )::Nothing
    CUDA.functional() && _is_host_env_capturing() && return nothing
    if _HOST_ENV_DEV_CACHES_COUNT[] == 0 &&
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
    evicted = Tuple{Tuple{UInt, UInt, DataType}, Any, UInt}[]
    @lock _HOST_ENV_CACHE_LOCK begin
        snap_dirty = false
        try
            for (k, c) in collect(_HOST_ENV_DEV_CACHES)
                if (k[2] in ids) || isnothing(c.owner_ref.value) || !_cuda_ctx_isvalid(c.ctx)
                    oid_k = k[2]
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
                        push!(evicted, (k, c, oid_k))
                        did_push = true
                        _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] += 1
                    catch
                        did_push && pop!(evicted)
                        did_owner && _dec_inflight_owner_locked!(oid_k)
                        did_ctx && _dec_inflight_ctx_locked!(c.ctx)
                        rethrow()
                    end
                    delete!(_HOST_ENV_DEV_CACHES, k)
                    snap_dirty = true
                end
            end
        catch
            for (ek, ec, eoid) in evicted
                _HOST_ENV_DEV_CACHES[ek] = ec
                _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] -= 1
                eoid != UInt(0) && _dec_inflight_owner_locked!(eoid)
                _dec_inflight_ctx_locked!(ec.ctx)
            end
            rethrow()
        finally
            snap_dirty && _sync_dev_caches_snapshot_locked!()
        end
    end
    unsynced_oids = nothing
    unreg_oids = nothing
    deferred_oids = nothing
    try
        if !isempty(evicted)
            ctxs = CUDA.CuContext[]
            synced = Dict{CUDA.CuContext, Bool}()
            finalized_count = 0
            try
                _collect_valid_ctxs!(ctxs, (p[2] for p in evicted))
                for ctx in ctxs
                    synced[ctx] = _sync_host_env_ctx!(ctx)
                end
                # Only free the device tensors and pinned buffers of contexts that synced, such that no
                # pending kernel or async DMA still uses them; caches on contexts that did not sync are only
                # unlinked, and their buffers left to the garbage collector. Never unregister host ranges
                # for any owner that had an unsynced evicted cache (even across synced sibling caches).
                for (_, c, oid_k) in evicted
                    c_synced = get(synced, c.ctx, false)
                    if !c_synced
                        owner = c.owner_ref.value
                        unsynced_oids === nothing && (unsynced_oids = Set{UInt}())
                        oid_k != UInt(0) && push!(unsynced_oids, oid_k)
                        owner !== nothing && push!(unsynced_oids, objectid(owner))
                    end
                    _clear_dev_slot_cache!(c; free = c_synced, unregister_host = false, drop_lru = false)
                end
                @lock _HOST_ENV_CACHE_LOCK begin
                    for idx in eachindex(evicted)
                        _, c, oid_k = @inbounds evicted[idx]
                        if !get(synced, c.ctx, false)
                            owner = c.owner_ref.value
                            _record_unsynced_ctx_locked!(
                                owner === nothing ? oid_k : objectid(owner), c.ctx; sync_snap = false,
                            )
                        end
                        finalized_count = idx
                        _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] -= 1
                        oid_k != UInt(0) && _dec_inflight_owner_locked!(oid_k)
                        _dec_inflight_ctx_locked!(c.ctx; sync_snap = false)
                    end
                    _sync_unsafe_ctxs_snapshot_locked!()
                    if unregister_host
                        live_owners = nothing
                        if length(ids) > 1
                            live_owners = Set{UInt}()
                            for (k, _) in _HOST_ENV_DEV_CACHES
                                push!(live_owners, k[2])
                            end
                        end
                        for oid in ids
                            (unsynced_oids !== nothing && (oid in unsynced_oids)) && continue
                            haskey(_HOST_ENV_UNSYNCED_OWNER_CTXS, oid) && continue
                            haskey(_HOST_ENV_INFLIGHT_SYNC_OWNERS, oid) && continue
                            if live_owners !== nothing
                                oid in live_owners && continue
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
                end
            finally
                if finalized_count < length(evicted)
                    @lock _HOST_ENV_CACHE_LOCK begin
                        for idx in (finalized_count + 1):length(evicted)
                            _, c, oid_k = @inbounds evicted[idx]
                            if !get(synced, c.ctx, false)
                                owner = c.owner_ref.value
                                _record_unsynced_ctx_locked!(
                                    owner === nothing ? oid_k : objectid(owner), c.ctx; sync_snap = false,
                                )
                            end
                            _HOST_ENV_INFLIGHT_SYNC_GLOBAL[] -= 1
                            oid_k != UInt(0) && _dec_inflight_owner_locked!(oid_k)
                            _dec_inflight_ctx_locked!(c.ctx; sync_snap = false)
                        end
                        _sync_unsafe_ctxs_snapshot_locked!()
                    end
                end
            end
        elseif unregister_host
            @lock _HOST_ENV_CACHE_LOCK begin
                live_owners = nothing
                if length(ids) > 1
                    live_owners = Set{UInt}()
                    for (k, _) in _HOST_ENV_DEV_CACHES
                        push!(live_owners, k[2])
                    end
                end
                for oid in ids
                    haskey(_HOST_ENV_UNSYNCED_OWNER_CTXS, oid) && continue
                    haskey(_HOST_ENV_INFLIGHT_SYNC_OWNERS, oid) && continue
                    if live_owners !== nothing
                        oid in live_owners && continue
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
        end
        if unreg_oids !== nothing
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
    finally
        _release_teardown_reservations!(unreg_oids, false, deferred_oids)
    end
    return nothing
end

# Evict device cache slots not in `keep` (`nothing` evicts `val1`, `val2`, and `pf_val`;
# an integer site key keeps only that canonical slot and evicts the other slot + `pf_val`).
# Keeps the `_DevSlotCache` struct and its host pinned staging buffers registered so
# subsequent write-throughs reuse `sync_pinned` without reallocating pinned memory.
function _trim_host_env_dev_cache_ext!(slots; keep = nothing)::Nothing
    CUDA.functional() && _is_host_env_capturing() && return nothing
    _HOST_ENV_DEV_CACHES_COUNT[] == 0 && return nothing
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
            if c.cleared
                (nothing, nothing, nothing, nothing)
            else
                multi = _note_task_locked!(c)
                synced_pf = _sync_pf_events_locked!(c; sync_dma = true, sync_use = !multi)
                pff = nothing
                if synced_pf && !isnothing(c.pf_val)
                    pf_old = c.pf_val
                    c.pf_key = 0
                    c.pf_val = nothing
                    c.pf_busy = false
                    c.pf_pinned_busy = false
                    c.pf_need_use_wait = false
                    multi || (pff = pf_old)
                end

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
                _sync_cache_active_keys_locked!(c)
                (v1f, v2f, pff, kept_val)
            end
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
            if _cuda_ctx_isvalid(ctx) && !MPSKit._is_tensor_reclaim_pinned(v)
                _with_valid_ctx(() -> MPSKit._free_temp_gpu_tensor!(v), ctx)
            end
        end
    end
    return nothing
end

@inline function _invalidate_host_env_dev_slot_ext!(slots, i)::Nothing
    _HOST_ENV_DEV_CACHES_COUNT[] == 0 && return nothing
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
            if c.cleared
                (nothing, nothing)
            else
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
                _sync_cache_active_keys_locked!(c)
                (v_old, pf_old)
            end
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

