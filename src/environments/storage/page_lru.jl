# Dropping / caching resident mmap pages for `HostEnvStorage` disk-backed slots
# ------------------------------------------------------------------------------
# Pages of a `MAP_SHARED` scratch mapping that were touched stay mapped into the process (and
# count towards `VmRSS` / `ru_maxrss` and the cgroup) until the kernel reclaims them.
# Previously (E2 / 93d86b14), `_release_host_tensor_pages!` ran `msync(MS_SYNC)` + `MADV_PAGEOUT`
# + `MADV_DONTNEED` after every single read and write, stalling on network filesystems and causing
# immediate re-faults on hot slots.
#
# In the default `:auto` mode, we maintain a budgeted LRU registry of disk-backed host slots:
# - Reads and writes touch the slot's LRU entry without blocking or dropping hot slots.
# - Eviction runs only when tracked resident disk bytes, or process/cgroup memory usage, exceeds
#   the configured budget (`MPSKIT_HOST_ENV_RESIDENT_FRACTION` * limit - pinned_bytes).
# - Active slots (the currently cached GPU slots and prefetch target) are never evicted.
# - Evicting a cold slot in `:auto` issues `MADV_DONTNEED` alone (data-preserving on `MAP_SHARED`
#   file mappings; dirty pages remain in the reclaimable page cache and write back asynchronously),
#   adding `MADV_PAGEOUT` only if still above budget, and `msync(MS_SYNC)` only when the cgroup is
#   near its hard limit (> 90% of `memory.max`).
# - Explicit modes `"sync"`, `"async"`, and `"off"` remain supported.

@static if Sys.islinux()
    const _MS_ASYNC = Cint(1)
    const _MS_SYNC = Cint(4)
    const _MADV_WILLNEED = Cint(3)
    const _MADV_DONTNEED = Cint(4)
    const _MADV_PAGEOUT = Cint(21)
end

# Returns `(usage, limit)` when a cgroup hard limit applies (or mocked), else `nothing`.
@inline function _host_env_cgroup_pressure()::Union{Nothing, Tuple{Int64, Int64}}
    lim_ov = _HOST_ENV_CGROUP_LIMIT_OVERRIDE[]
    use_ov = _HOST_ENV_CGROUP_USAGE_OVERRIDE[]
    if lim_ov >= 0 && use_ov >= 0
        return (use_ov, lim_ov)
    end
    lim = lim_ov >= 0 ? lim_ov : Defaults._cgroup_memory_limit_bytes()
    lim === nothing && return nothing
    use = use_ov >= 0 ? use_ov : Defaults._cgroup_memory_usage_bytes()
    use === nothing && return nothing
    return (use, lim)
end

@inline function _host_env_cgroup_near_limit()::Bool
    p = _host_env_cgroup_pressure()
    p === nothing && return false
    usage, limit = p
    limit <= 0 && return false
    return Float64(usage) > _HOST_ENV_MSYNC_CGROUP_FRACTION * Float64(limit)
end

@inline function _host_env_cgroup_critical()::Bool
    p = _host_env_cgroup_pressure()
    p === nothing && return false
    usage, limit = p
    limit <= 0 && return false
    return Float64(usage) > _HOST_ENV_NETWORK_DROP_CGROUP_FRACTION * Float64(limit)
end

# Checks whether `[p, p + nb)` lies completely within a live registered `MAP_SHARED` mapping
# and returns its backing directory string, or `nothing` if unregistered.
# Caller must NOT hold `_MMAP_REGISTRY_LOCK`.
function _registered_mmap_dir(p::UInt, nb::Int)::Union{Nothing, String}
    nb > 0 || return nothing
    _MMAP_REGISTRY_COUNT[] > 0 || return nothing
    p_end = p + UInt(nb)
    p_end < p && return nothing
    lock(_MMAP_REGISTRY_LOCK)
    try
        idx = _mmap_registry_search_locked(p)
        idx == 0 && return nothing
        e = @inbounds _MMAP_REGISTRY_SORTED[idx]
        if e.base <= p && p_end <= e.base + UInt(e.len)
            return e.dir
        end
        return nothing
    finally
        unlock(_MMAP_REGISTRY_LOCK)
    end
end

# Checks whether `[p, p + nb)` lies completely within a live registered `MAP_SHARED` mapping.
# Caller must NOT hold `_MMAP_REGISTRY_LOCK`.
function _is_registered_mmap_range(p::UInt, nb::Int)::Bool
    return _registered_mmap_dir(p, nb) !== nothing
end

# Outward page alignment (for `msync` and `MADV_WILLNEED`).
@inline function _mmap_page_align(p::UInt, nb::Int)
    ps = UInt(Mmap.PAGESIZE)
    lo = p & ~(ps - one(UInt))
    hi = (p + UInt(nb) + ps - one(UInt)) & ~(ps - one(UInt))
    return Ptr{Cvoid}(lo), Csize_t(hi - lo)
end

# Inward page alignment (for `MADV_DONTNEED` / `MADV_PAGEOUT`): only touches pages wholly
# contained within `[p, p + nb)` so neighbouring tensors sharing boundary pages are never evicted.
@inline function _mmap_page_align_inward(p::UInt, nb::Int)
    ps = UInt(Mmap.PAGESIZE)
    mask = ps - one(UInt)
    lo = (p + mask) & ~mask
    hi = (p + UInt(nb)) & ~mask
    hi <= lo && return (Ptr{Cvoid}(lo), Csize_t(0))
    return Ptr{Cvoid}(lo), Csize_t(hi - lo)
end

# Returns `true` iff `[p, p + nb)` lies in a live registered scratch mapping and its pages were
# released. Never touches memory outside registered `MAP_SHARED` mappings.
# In `:auto` mode on a `:network`/FUSE filesystem, never issues `MADV_DONTNEED` unless cgroup
# memory usage exceeds 95% of its hard limit (with a one-time warning).
function _release_mmap_range!(
        p::UInt, nb::Int, mode::Symbol = _host_env_drop_pages_mode();
        record_bytes::Bool = true,
    )::Bool
    @static if Sys.islinux()
        (nb > 0 && mode !== :off) || return false
        dir = _registered_mmap_dir(p, nb)
        dir === nothing && return false
        if mode === :auto && !isempty(dir) && Defaults.envdir_fstype(dir) === :network
            _host_env_cgroup_critical() || return false
            _warn_network_drop_once(dir)
        end
        msync_ptr, msync_len = _mmap_page_align(p, nb)
        drop_ptr, drop_len = _mmap_page_align_inward(p, nb)
        t0 = time_ns()
        if mode === :sync
            ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), msync_ptr, msync_len, _MS_SYNC)
            drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_PAGEOUT) # EINVAL on < 5.4
        elseif mode === :async
            ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), msync_ptr, msync_len, _MS_ASYNC)
        elseif mode === :dontneed
            # Pure MADV_DONTNEED: zero sync I/O; dirty pages remain in reclaimable page cache.
        elseif mode === :pageout
            drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_PAGEOUT) # EINVAL on < 5.4
        elseif mode === :sync_pageout
            ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), msync_ptr, msync_len, _MS_SYNC)
            drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_PAGEOUT)
        elseif mode === :auto
            # Direct call in :auto mode behaves like :dontneed (escalating only on cgroup pressure).
            if _host_env_cgroup_near_limit()
                ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), msync_ptr, msync_len, _MS_SYNC)
                drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_PAGEOUT)
            end
        end
        drop_len > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), drop_ptr, drop_len, _MADV_DONTNEED)
        dt = Int64(time_ns() - t0)
        _record_drop_timing!(dt, record_bytes ? Int64(drop_len) : Int64(0))
        return drop_len > 0
    else
        return false
    end
end

# Issue best-effort `MADV_WILLNEED` readahead on `[p, p + nb)` if registered in `_MMAP_REGISTRY`.
# Skipped on `:network`/FUSE filesystems to avoid unnecessary FUSE/RPC round trips.
function _willneed_mmap_range!(p::UInt, nb::Int)::Bool
    @static if Sys.islinux()
        nb > 0 || return false
        dir = _registered_mmap_dir(p, nb)
        dir === nothing && return false
        (!isempty(dir) && Defaults.envdir_fstype(dir) === :network) && return false
        ptr, len = _mmap_page_align(p, nb)
        ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), ptr, len, _MADV_WILLNEED)
        return true
    else
        return false
    end
end

# Collect `(ptr, nbytes)` pairs for all dense arrays of `t` that reside in live `MmapStorage`
# mappings. Returns `(ranges, total_bytes)`.
function _collect_mmap_ranges!(ranges::Vector{Tuple{UInt, Int}}, refs::Vector{Any}, t::TensorMap)::Int
    d = t.data
    d isa DenseArray || return 0
    nb = sizeof(d)
    nb > 0 || return 0
    p = UInt(pointer(d))
    _is_registered_mmap_range(p, nb) || return 0
    push!(ranges, (p, nb))
    push!(refs, d)
    return nb
end
function _collect_mmap_ranges!(ranges::Vector{Tuple{UInt, Int}}, refs::Vector{Any}, t::BlockTensorMap)::Int
    n = 0
    for b in parent(t)
        n += _collect_mmap_ranges!(ranges, refs, b)
    end
    return n
end
function _collect_mmap_ranges!(ranges::Vector{Tuple{UInt, Int}}, refs::Vector{Any}, t::SparseBlockTensorMap)::Int
    n = 0
    for b in nonzero_values(t)
        n += _collect_mmap_ranges!(ranges, refs, b)
    end
    return n
end
_collect_mmap_ranges!(::Vector{Tuple{UInt, Int}}, ::Vector{Any}, x)::Int = 0

"""
    _willneed_host_tensor_pages!(t) -> Int

Issue best-effort `madvise(MADV_WILLNEED)` readahead for the disk-backed (`MmapStorage`) ranges
of `t`, overlapping page-in with ongoing compute/DMA. Never touches heap memory. Returns the
number of bytes advised.
"""
function _willneed_host_tensor_pages!(t::TensorMap)::Int
    d = t.data
    d isa DenseArray || return 0
    nb = sizeof(d)
    advised = GC.@preserve d _willneed_mmap_range!(UInt(pointer(d)), nb)
    return advised ? nb : 0
end
function _willneed_host_tensor_pages!(t::BlockTensorMap)::Int
    n = 0
    for b in parent(t)
        n += _willneed_host_tensor_pages!(b)
    end
    return n
end
function _willneed_host_tensor_pages!(t::SparseBlockTensorMap)::Int
    n = 0
    for b in nonzero_values(t)
        n += _willneed_host_tensor_pages!(b)
    end
    return n
end
_willneed_host_tensor_pages!(x)::Int = 0

"""
    _release_host_tensor_pages!(t, mode = _host_env_drop_pages_mode()) -> Int

Release the resident pages of the host tensor `t` whose data lives in a disk-backed
[`MmapStorage`](@ref) scratch mapping (see [`_host_env_drop_pages_mode`](@ref)). Data in Julia's
heap (`MemoryStorage`, or a `DiskStorage` heap fallback) is never touched. Returns the number of
bytes whose pages were released. The contents of `t` are unchanged.
"""
function _release_host_tensor_pages!(t::TensorMap, mode::Symbol = _host_env_drop_pages_mode())::Int
    d = t.data
    d isa DenseArray || return 0
    nb = sizeof(d)
    released = GC.@preserve d _release_mmap_range!(UInt(pointer(d)), nb, mode)
    return released ? nb : 0
end
function _release_host_tensor_pages!(t::BlockTensorMap, mode::Symbol = _host_env_drop_pages_mode())::Int
    mode === :off && return 0
    n = 0
    for b in parent(t)
        n += _release_host_tensor_pages!(b, mode)
    end
    return n
end
function _release_host_tensor_pages!(t::SparseBlockTensorMap, mode::Symbol = _host_env_drop_pages_mode())::Int
    mode === :off && return 0
    n = 0
    for b in nonzero_values(t)
        n += _release_host_tensor_pages!(b, mode)
    end
    return n
end
_release_host_tensor_pages!(x, ::Symbol = :off)::Int = 0

# LRU tracker for disk-backed `HostEnvStorage` slots (`MPSKIT_HOST_ENV_DROP_PAGES=auto`)
# --------------------------------------------------------------------------------------
# Tracks resident slots keyed by `(objectid(container), canonical_slot_idx)`. Holds only a
# `WeakRef` to the backing host tensor/ranges metadata so it never prevents GC / munmap of
# retired mappings or cleared environments.
mutable struct _HostEnvLRUEntry
    const key::Tuple{UInt, Int}
    const owner_ref::WeakRef
    tensor_ref::WeakRef
    bytes::Int64
    last_touch::UInt64
    dirty::Bool
    pageout_done::Bool
    dir::String
    # Snapshot of mmap `(ptr, len)` ranges + WeakRefs to data arrays so eviction can release
    # pages even without holding strong refs to the host tensor.
    ranges::Vector{Tuple{UInt, Int}}
    data_refs::Vector{WeakRef}
end

mutable struct _HostEnvPageLRU
    const lock::ReentrantLock
    entries::Dict{Tuple{UInt, Int}, _HostEnvLRUEntry}
    tick::UInt64
    @atomic resident_bytes::Int64
    # Cumulative counters (reported in MEMLOG / verbosity >= 2)
    evictions::Int64
    pageouts::Int64
    msyncs::Int64
    evicted_bytes::Int64
    released_bytes::Int64
    drop_time_ns::Int64
    # Phase-scoped delta counters (reset when MEMLOG queries/drains phase stats)
    phase_evictions::Int64
    phase_pageouts::Int64
    phase_msyncs::Int64
    phase_evicted_bytes::Int64
    phase_released_bytes::Int64
    phase_drop_time_ns::Int64
    logged_policy::Bool
end

const _HOST_ENV_LRU = _HostEnvPageLRU(
    ReentrantLock(), Dict{Tuple{UInt, Int}, _HostEnvLRUEntry}(),
    UInt64(0), Int64(0),
    Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
    Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
    false,
)

# Optional hook registered by `MPSKitCUDAExt` or tests to report active slot keys that MUST NOT
# be evicted (currently cached GPU slots + prefetch target).
const _HOST_ENV_ACTIVE_KEYS_HOOK = Ref{Any}(nothing)
const _HOST_ENV_PINNED_BYTES_HOOK = Ref{Any}(nothing)

# Task-local solve-scope protection (E16): records every slot touched during the active
# `compute_leftenvs!`/`compute_rightenvs!`/`left_cyclethrough!`/`right_cyclethrough!`/GMRES
# solve so they are never evicted mid-solve as long as the budget allows (cold slots from other
# containers are evicted first; solve-touched slots are only evicted if the solve's own working
# set exceeds the budget or cgroup is near its hard limit).
const _HOST_ENV_SOLVE_SCOPE_KEY = :mpskit_host_env_solve_touched

function _with_host_env_solve_scope(f::F) where {F}
    tls = current_task().storage
    if tls !== nothing && haskey(tls, _HOST_ENV_SOLVE_SCOPE_KEY)
        return f()
    end
    return task_local_storage(f, _HOST_ENV_SOLVE_SCOPE_KEY, Set{Tuple{UInt, Int}}())
end
@inline _with_host_env_solve_scope(f::F, ::EnvironmentStorage) where {F} = f()
function _with_host_env_solve_scope(f::F, ::HostEnvStorage) where {F}
    return _with_host_env_solve_scope(f)
end

@inline function _host_env_solve_scope_set()::Union{Nothing, Set{Tuple{UInt, Int}}}
    tls = current_task().storage
    tls === nothing && return nothing
    s = get(tls, _HOST_ENV_SOLVE_SCOPE_KEY, nothing)
    return s isa Set{Tuple{UInt, Int}} ? s : nothing
end

function _record_drop_timing!(dt_ns::Int64, released_bytes::Int64 = Int64(0))::Nothing
    @lock _HOST_ENV_LRU.lock begin
        _HOST_ENV_LRU.drop_time_ns += dt_ns
        _HOST_ENV_LRU.phase_drop_time_ns += dt_ns
        if released_bytes > 0
            _HOST_ENV_LRU.released_bytes += released_bytes
            _HOST_ENV_LRU.phase_released_bytes += released_bytes
        end
    end
    return nothing
end

function _host_env_lru_reset!()::Nothing
    @lock _HOST_ENV_LRU.lock begin
        empty!(_HOST_ENV_LRU.entries)
        _HOST_ENV_LRU.tick = UInt64(0)
        @atomic _HOST_ENV_LRU.resident_bytes = Int64(0)
        _HOST_ENV_LRU.evictions = Int64(0)
        _HOST_ENV_LRU.pageouts = Int64(0)
        _HOST_ENV_LRU.msyncs = Int64(0)
        _HOST_ENV_LRU.evicted_bytes = Int64(0)
        _HOST_ENV_LRU.released_bytes = Int64(0)
        _HOST_ENV_LRU.drop_time_ns = Int64(0)
        _HOST_ENV_LRU.phase_evictions = Int64(0)
        _HOST_ENV_LRU.phase_pageouts = Int64(0)
        _HOST_ENV_LRU.phase_msyncs = Int64(0)
        _HOST_ENV_LRU.phase_evicted_bytes = Int64(0)
        _HOST_ENV_LRU.phase_released_bytes = Int64(0)
        _HOST_ENV_LRU.phase_drop_time_ns = Int64(0)
        _HOST_ENV_LRU.logged_policy = false
    end
    return nothing
end

function _host_env_lru_stats(; reset_phase::Bool = false)
    return @lock _HOST_ENV_LRU.lock begin
        st = (;
            mode = _host_env_drop_pages_mode(),
            resident_bytes = @atomic(_HOST_ENV_LRU.resident_bytes),
            resident_slots = length(_HOST_ENV_LRU.entries),
            evictions = _HOST_ENV_LRU.evictions,
            pageouts = _HOST_ENV_LRU.pageouts,
            msyncs = _HOST_ENV_LRU.msyncs,
            evicted_bytes = _HOST_ENV_LRU.evicted_bytes,
            released_bytes = _HOST_ENV_LRU.released_bytes,
            drop_time_ns = _HOST_ENV_LRU.drop_time_ns,
            phase_evictions = _HOST_ENV_LRU.phase_evictions,
            phase_pageouts = _HOST_ENV_LRU.phase_pageouts,
            phase_msyncs = _HOST_ENV_LRU.phase_msyncs,
            phase_evicted_bytes = _HOST_ENV_LRU.phase_evicted_bytes,
            phase_released_bytes = _HOST_ENV_LRU.phase_released_bytes,
            phase_drop_time_ns = _HOST_ENV_LRU.phase_drop_time_ns,
        )
        if reset_phase
            _HOST_ENV_LRU.phase_evictions = Int64(0)
            _HOST_ENV_LRU.phase_pageouts = Int64(0)
            _HOST_ENV_LRU.phase_msyncs = Int64(0)
            _HOST_ENV_LRU.phase_evicted_bytes = Int64(0)
            _HOST_ENV_LRU.phase_released_bytes = Int64(0)
            _HOST_ENV_LRU.phase_drop_time_ns = Int64(0)
        end
        st
    end
end

function _collect_protected_keys!(protected::Set{Tuple{UInt, Int}}, extra_keys)
    hook = _HOST_ENV_ACTIVE_KEYS_HOOK[]
    if hook !== nothing
        try
            hook(protected)
        catch
        end
    end
    if extra_keys !== nothing
        for k in extra_keys
            push!(protected, k)
        end
    end
    return protected
end

# Remove entries whose owner container or tensor WeakRef has been collected.
# Caller must hold `_HOST_ENV_LRU.lock`.
function _lru_prune_dead_locked!(lru::_HostEnvPageLRU)
    dead = nothing
    for (k, e) in lru.entries
        if e.owner_ref.value === nothing || e.tensor_ref.value === nothing
            dead === nothing && (dead = Tuple{UInt, Int}[])
            push!(dead, k)
        end
    end
    if dead !== nothing
        for k in dead
            e = pop!(lru.entries, k, nothing)
            e !== nothing && (@atomic lru.resident_bytes = max(Int64(0), @atomic(lru.resident_bytes) - e.bytes))
        end
    end
    return nothing
end

# Apply `mode` (`:dontneed`, `:pageout`, or `:sync_pageout`) to the still-live mmap ranges of `e`.
# Verifies every array WeakRef is alive (and `GC.@preserve`s it across `madvise`/`msync`) AND
# checks `_is_registered_mmap_range` so stale addresses can never be touched after GC/munmap.
function _apply_lru_entry_advise!(
        e::_HostEnvLRUEntry, mode::Symbol; record_bytes::Bool = true
    )::Int64
    @static if Sys.islinux()
        live_objs = Any[]
        sizehint!(live_objs, length(e.data_refs))
        live_ranges = Tuple{UInt, Int}[]
        sizehint!(live_ranges, length(e.ranges))
        for i in eachindex(e.ranges, e.data_refs)
            arr = e.data_refs[i].value
            arr === nothing && continue
            push!(live_objs, arr)
            push!(live_ranges, e.ranges[i])
        end
        isempty(live_ranges) && return Int64(0)
        released = Int64(0)
        GC.@preserve live_objs begin
            for (p, nb) in live_ranges
                if _release_mmap_range!(p, nb, mode; record_bytes)
                    released += Int64(nb)
                end
            end
        end
        return released
    else
        return Int64(0)
    end
end

"""
    _host_env_touch_slot!(owner, slot_idx::Int, t; dirty::Bool = false, mode::Symbol = _host_env_drop_pages_mode()) -> Int64

Record a read or write access to disk-backed host slot `(owner, slot_idx)` holding tensor `t`.
- In `:auto` mode: updates the LRU timestamp and resident byte count without dropping `t`.
- In `:sync` / `:async` / `:off`: does not insert into the LRU (callers keep legacy behavior).
Returns the tracked byte size of `t` in live `MmapStorage` mappings (or `0` if heap-backed).
"""
@inline function _lru_entry_matches_tensor(e::_HostEnvLRUEntry, t::TensorMap)::Bool
    e.tensor_ref.value === t || return false
    length(e.data_refs) == 1 || return false
    return (@inbounds e.data_refs[1].value) === t.data
end
@inline function _lru_entry_matches_tensor(e::_HostEnvLRUEntry, t::BlockTensorMap)::Bool
    e.tensor_ref.value === t || return false
    i = 0
    for b in parent(t)
        d = b.data
        d isa DenseArray || continue
        nb = sizeof(d)
        nb > 0 || continue
        i += 1
        i <= length(e.data_refs) || return false
        (@inbounds e.data_refs[i].value) === d || return false
    end
    return i == length(e.data_refs)
end
@inline function _lru_entry_matches_tensor(e::_HostEnvLRUEntry, t::SparseBlockTensorMap)::Bool
    e.tensor_ref.value === t || return false
    i = 0
    for b in nonzero_values(t)
        d = b.data
        d isa DenseArray || continue
        nb = sizeof(d)
        nb > 0 || continue
        i += 1
        i <= length(e.data_refs) || return false
        (@inbounds e.data_refs[i].value) === d || return false
    end
    return i == length(e.data_refs)
end
@inline _lru_entry_matches_tensor(e::_HostEnvLRUEntry, t)::Bool = false

function _host_env_touch_slot!(
        owner, slot_idx::Int, t;
        dirty::Bool = false, mode::Symbol = _host_env_drop_pages_mode()
    )::Int64
    mode === :auto || return Int64(0)
    _MMAP_REGISTRY_COUNT[] > 0 || return Int64(0)
    key = (objectid(owner), slot_idx)
    scope = _host_env_solve_scope_set()
    # Zero-allocation fast path when `(owner, slot_idx)` is already resident with the exact same
    # tensor and backing buffers.
    hit_bytes = @lock _HOST_ENV_LRU.lock begin
        prev = get(_HOST_ENV_LRU.entries, key, nothing)
        if prev !== nothing && _lru_entry_matches_tensor(prev, t)
            _HOST_ENV_LRU.tick += UInt64(1)
            prev.last_touch = _HOST_ENV_LRU.tick
            dirty && (prev.dirty = true)
            prev.pageout_done = false
            prev.bytes
        else
            Int64(-1)
        end
    end
    if hit_bytes >= 0
        scope !== nothing && push!(scope, key)
        return hit_bytes
    end
    # Miss path: check single `TensorMap` before allocating `ranges`/`refs`/`data_refs` so
    # heap-backed tensors remain zero-allocation.
    if t isa TensorMap
        d = t.data
        d isa DenseArray || return Int64(0)
        nb_i = sizeof(d)
        nb_i > 0 || return Int64(0)
        p = GC.@preserve d UInt(pointer(d))
        dir = _registered_mmap_dir(p, nb_i)
        dir === nothing && return Int64(0)
        nb = Int64(nb_i)
        ranges = Tuple{UInt, Int}[(p, nb_i)]
        data_refs = WeakRef[WeakRef(d)]
    else
        ranges = Tuple{UInt, Int}[]
        refs = Any[]
        nb = Int64(_collect_mmap_ranges!(ranges, refs, t))
        nb <= 0 && return Int64(0)
        dir = isempty(ranges) ? "" : something(_registered_mmap_dir(ranges[1][1], ranges[1][2]), "")
        data_refs = WeakRef[WeakRef(r) for r in refs]
    end
    scope !== nothing && push!(scope, key)
    @lock _HOST_ENV_LRU.lock begin
        # ... keep track of resident bytes accurately (even for small updates)
        if !_HOST_ENV_LRU.logged_policy && Defaults._memory_log_verbosity() >= 2
            _HOST_ENV_LRU.logged_policy = true
            budget = _host_env_resident_budget_bytes(_host_env_pinned_total_bytes())
            @info "HostEnvStorage page-cache LRU active (mode=auto, budget=$(Base.format_bytes(budget)), fraction=$(_host_env_resident_fraction()))"
        end
        _HOST_ENV_LRU.tick += UInt64(1)
        tick = _HOST_ENV_LRU.tick
        prev = get(_HOST_ENV_LRU.entries, key, nothing)
        if prev === nothing
            _HOST_ENV_LRU.entries[key] = _HostEnvLRUEntry(
                key, WeakRef(owner), WeakRef(t), nb, tick, dirty, false, dir, ranges, data_refs
            )
            @atomic _HOST_ENV_LRU.resident_bytes = @atomic(_HOST_ENV_LRU.resident_bytes) + nb
        else
            @atomic _HOST_ENV_LRU.resident_bytes = @atomic(_HOST_ENV_LRU.resident_bytes) + (nb - prev.bytes)
            prev.tensor_ref = WeakRef(t)
            prev.bytes = nb
            prev.last_touch = tick
            prev.dirty = prev.dirty || dirty
            prev.pageout_done = false
            prev.dir = dir
            prev.ranges = ranges
            prev.data_refs = data_refs
        end
    end
    return nb
end

# Evict LRU entries outside `protected` until resident_bytes <= budget AND host usage <= budget
# (or no evictable entries remain). In `:auto`:
#   - On `:network`/FUSE filesystems, never evicts (`MADV_DONTNEED` causes FUSE stalls) unless
#     cgroup memory usage exceeds 95% of its hard limit (with a one-time warning).
#   - Protects both hard-active slots (GPU cache + prefetch + just-accessed slot) and, as long as
#     the budget allows, all slots touched in the current solve scope (`cold_other` evicted before
#     `cold_solve`).
#   - Pass 1: `MADV_DONTNEED` on cold slots (no sync I/O; removes RSS, keeps clean/dirty page cache).
#   - Pass 2: if still over budget (or cgroup near hard limit), `MADV_PAGEOUT` on evicted candidates
#             (plus `msync(MS_SYNC)` when cgroup usage > 90% of `memory.max`).
function _host_env_evict_if_needed!(;
        active_keys = nothing,
        extra_key::Union{Nothing, Tuple{UInt, Int}} = nothing,
        pinned_bytes::Integer = _host_env_pinned_total_bytes(),
        force::Bool = false,
        mode::Symbol = _host_env_drop_pages_mode(),
    )::NamedTuple
    mode === :auto || return (; evicted = 0, pageouts = 0, msyncs = 0, bytes = Int64(0))
    res_bytes = @atomic _HOST_ENV_LRU.resident_bytes
    budget = _host_env_resident_budget_bytes(pinned_bytes)
    usage = _host_env_memory_usage_bytes()
    limit = _host_env_memory_limit_bytes()
    near_cg = _host_env_cgroup_near_limit()
    crit_cg = _host_env_cgroup_critical()
    # Threshold to trigger eviction: tracked resident disk bytes > budget, OR total memory use >
    # budget (when we have tracked disk slots to evict).
    over_budget = force || (res_bytes > budget) ||
        (usage > budget && res_bytes > 0) || near_cg
    over_budget || return (; evicted = 0, pageouts = 0, msyncs = 0, bytes = Int64(0))

    protected = _collect_protected_keys!(Set{Tuple{UInt, Int}}(), active_keys)
    extra_key !== nothing && push!(protected, extra_key)
    solve_scope = _host_env_solve_scope_set()

    cold_other, cold_solve = @lock _HOST_ENV_LRU.lock begin
        _lru_prune_dead_locked!(_HOST_ENV_LRU)
        if !force && @atomic(_HOST_ENV_LRU.resident_bytes) <= budget &&
                usage <= budget && !near_cg
            (_HostEnvLRUEntry[], _HostEnvLRUEntry[])
        else
            other = _HostEnvLRUEntry[]
            in_solve = _HostEnvLRUEntry[]
            for (k, e) in _HOST_ENV_LRU.entries
                (k in protected) && continue
                if solve_scope !== nothing && (k in solve_scope)
                    push!(in_solve, e)
                else
                    push!(other, e)
                end
            end
            sort!(other; by = e -> e.last_touch)
            sort!(in_solve; by = e -> e.last_touch)
            (other, in_solve)
        end
    end
    (isempty(cold_other) && isempty(cold_solve)) &&
        return (; evicted = 0, pageouts = 0, msyncs = 0, bytes = Int64(0))

    evicted_count = 0
    pageout_count = 0
    msync_count = 0
    freed_bytes = Int64(0)
    evicted_entries = _HostEnvLRUEntry[]

    # Determine the bytes we want to shed.
    excess_res = max(Int64(0), @atomic(_HOST_ENV_LRU.resident_bytes) - budget)
    excess_use = max(Int64(0), usage - budget)
    target_drop = force ? typemax(Int64) : max(excess_res, excess_use)
    if near_cg && !force
        # Under >90% cgroup pressure, target dropping down below 75% of the limit (at least budget excess).
        cg_p = _host_env_cgroup_pressure()
        if cg_p !== nothing
            cg_use, cg_lim = cg_p
            target_drop = max(target_drop, cg_use - floor(Int64, 0.75 * Float64(cg_lim)))
        end
    end
    target_drop <= 0 && !near_cg && return (; evicted = 0, pageouts = 0, msyncs = 0, bytes = Int64(0))

    # Evict `cold_other` first; only fall back to `cold_solve` if still above budget after
    # exhausting all non-solve entries (so solve-touched slots stay warm whenever budget allows).
    pass1_mode = near_cg ? :sync_pageout : :dontneed
    for tier in (cold_other, cold_solve)
        for e in tier
            (freed_bytes >= target_drop && !force) && break
            # On :network/FUSE filesystems, never MADV_DONTNEED in :auto unless cgroup > 95%.
            is_net = !isempty(e.dir) && Defaults.envdir_fstype(e.dir) === :network
            if is_net
                crit_cg || continue
                _warn_network_drop_once(e.dir)
            end
            # Remove from LRU first so concurrent touches re-insert cleanly.
            removed = @lock _HOST_ENV_LRU.lock begin
                cur = get(_HOST_ENV_LRU.entries, e.key, nothing)
                if cur === e && cur.last_touch == e.last_touch
                    delete!(_HOST_ENV_LRU.entries, e.key)
                    @atomic _HOST_ENV_LRU.resident_bytes = max(Int64(0), @atomic(_HOST_ENV_LRU.resident_bytes) - e.bytes)
                    true
                else
                    false
                end
            end
            removed || continue
            nb = _apply_lru_entry_advise!(e, pass1_mode; record_bytes = true)
            if nb > 0
                evicted_count += 1
                freed_bytes += nb
                push!(evicted_entries, e)
                if pass1_mode === :sync_pageout
                    msync_count += 1
                    pageout_count += 1
                end
            end
        end
        (freed_bytes >= target_drop && !force) && break
    end

    # Pass 2: if total host/cgroup usage is still above budget (e.g. reclaimed PTEs alone did not
    # drop cgroup file cache), escalate the evicted slots to MADV_PAGEOUT (and msync if near limit).
    if !isempty(evicted_entries) && pass1_mode === :dontneed
        usage_after = _host_env_memory_usage_bytes()
        near_cg_after = _host_env_cgroup_near_limit()
        if usage_after > budget || near_cg_after
            esc_mode = near_cg_after ? :sync_pageout : :pageout
            for e in evicted_entries
                nb = _apply_lru_entry_advise!(e, esc_mode; record_bytes = false)
                if nb > 0
                    pageout_count += 1
                    esc_mode === :sync_pageout && (msync_count += 1)
                end
            end
        end
    end

    if evicted_count > 0 || pageout_count > 0 || msync_count > 0
        @lock _HOST_ENV_LRU.lock begin
            _HOST_ENV_LRU.evictions += Int64(evicted_count)
            _HOST_ENV_LRU.pageouts += Int64(pageout_count)
            _HOST_ENV_LRU.msyncs += Int64(msync_count)
            _HOST_ENV_LRU.evicted_bytes += freed_bytes
            _HOST_ENV_LRU.phase_evictions += Int64(evicted_count)
            _HOST_ENV_LRU.phase_pageouts += Int64(pageout_count)
            _HOST_ENV_LRU.phase_msyncs += Int64(msync_count)
            _HOST_ENV_LRU.phase_evicted_bytes += freed_bytes
        end
        if Defaults._memory_log_verbosity() >= 2
            @info "HostEnvStorage LRU eviction" mode = mode evicted = evicted_count pageouts = pageout_count msyncs = msync_count freed = Base.format_bytes(freed_bytes) resident = Base.format_bytes(@atomic(_HOST_ENV_LRU.resident_bytes)) budget = Base.format_bytes(budget) usage = Base.format_bytes(usage) limit = Base.format_bytes(limit) near_cg = near_cg
        end
    end
    return (; evicted = evicted_count, pageouts = pageout_count, msyncs = msync_count, bytes = freed_bytes)
end

# Remove all LRU entries belonging to a cleared/reset container.
function _host_env_lru_drop_owner!(owner)::Nothing
    oid = objectid(owner)
    scope = _host_env_solve_scope_set()
    if scope !== nothing
        filter!(k -> k[1] != oid, scope)
    end
    @lock _HOST_ENV_LRU.lock begin
        to_del = nothing
        for (k, _) in _HOST_ENV_LRU.entries
            if k[1] == oid
                to_del === nothing && (to_del = Tuple{UInt, Int}[])
                push!(to_del, k)
            end
        end
        if to_del !== nothing
            for k in to_del
                e = pop!(_HOST_ENV_LRU.entries, k, nothing)
                e !== nothing && (
                    @atomic _HOST_ENV_LRU.resident_bytes = max(Int64(0), @atomic(_HOST_ENV_LRU.resident_bytes) - e.bytes)
                )
            end
        end
    end
    return nothing
end

# Legacy-compatible wrapper: on writes in `:auto`, touch + evict only if over budget;
# in `:sync` / `:async`, release immediately; in `:off`, no-op.
function _host_env_after_write!(owner, slot_idx::Int, t; active_keys = nothing)::Int64
    mode = _host_env_drop_pages_mode()
    mode === :off && return Int64(0)
    if mode === :auto
        nb = _host_env_touch_slot!(owner, slot_idx, t; dirty = true, mode = :auto)
        _host_env_evict_if_needed!(; active_keys, extra_key = (objectid(owner), slot_idx), mode = :auto)
        return nb
    end
    return Int64(_release_host_tensor_pages!(t, mode))
end

# Reads in `:auto` NEVER drop hot slots — only touch LRU and evict cold non-active slots if over budget.
# In `:sync` / `:async`, keep legacy per-access release; in `:off`, no-op.
function _host_env_after_read!(owner, slot_idx::Int, t; active_keys = nothing)::Int64
    mode = _host_env_drop_pages_mode()
    mode === :off && return Int64(0)
    if mode === :auto
        nb = _host_env_touch_slot!(owner, slot_idx, t; dirty = false, mode = :auto)
        _host_env_evict_if_needed!(; active_keys, extra_key = (objectid(owner), slot_idx), mode = :auto)
        return nb
    end
    return Int64(_release_host_tensor_pages!(t, mode))
end

