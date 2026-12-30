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

const _HOST_ENV_REGISTER_INSERT_HOOK = Ref{Any}(nothing)
const _HOST_ENV_UNREGISTER_FAIL_HOOK = Ref{Any}(nothing)

function _host_env_max_pinned_bytes()::Int
    ov = _HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[]
    ov >= 0 && return ov
    return _compute_host_env_max_pinned_bytes()
end

# Lazily computed host memory limit cache for pinned-cap sizing; invalidated via
# `MPSKit.Defaults._RELOAD_HOOKS` on `reload_config!()`.
const _HOST_ENV_PINNED_CAP_CACHE = Ref{Int}(-1)
const _HOST_ENV_PINNED_CAP_LOGGED = Threads.Atomic{Bool}(false)
_reset_host_env_pinned_cap_cache!() = (_HOST_ENV_PINNED_CAP_CACHE[] = -1; nothing)

function _cached_pinned_host_limit_bytes()::Int
    lim = _HOST_ENV_PINNED_CAP_CACHE[]
    lim > 0 && return lim
    lim = Int(MPSKit.Defaults._host_memory_limit_bytes())
    lim > 0 && (_HOST_ENV_PINNED_CAP_CACHE[] = lim)
    return lim
end

# Default per-buffer pinned cap: `min(64 MiB, limit / 512)` (≥ `_HOST_ENV_MIN_CHUNK_PINNED_BYTES`)
# where `limit = MPSKit.Defaults._host_memory_limit_bytes()` (cgroup/SLURM aware, NOT the node's
# free memory). Explicit `MPSKIT_HOST_ENV_MAX_PINNED_BYTES` / `with_config` values are clamped to
# `limit / 8`, since page-locked memory cannot be reclaimed and every cache holds up to two buffers.
function _compute_host_env_max_pinned_bytes()::Int
    limit = _cached_pinned_host_limit_bytes()
    parsed = MPSKit.Defaults._host_env_max_pinned_bytes_setting()
    cap = if !isnothing(parsed)
        min(max(parsed, 0), limit ÷ 8)
    else
        clamp(limit ÷ 512, _HOST_ENV_MIN_CHUNK_PINNED_BYTES, _HOST_ENV_MAX_PINNED_BYTES_DEFAULT)
    end
    if MPSKit.Defaults._memory_log_verbosity() >= 2 && !Threads.atomic_xchg!(_HOST_ENV_PINNED_CAP_LOGGED, true)
        @info "HostEnvStorage pinned staging cap: $(Base.format_bytes(cap)) per buffer (host memory limit $(Base.format_bytes(limit)), setting=$(repr(parsed)), drop pages: $(MPSKit._host_env_drop_pages_mode()))"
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
    return MPSKit.Defaults._host_env_register_mode() !== :off
end

function _host_env_max_registered_bytes()::Int64
    ov = _HOST_ENV_MAX_REGISTERED_BYTES_OVERRIDE[]
    ov >= 0 && return ov
    limit = Int64(_cached_pinned_host_limit_bytes())
    parsed = MPSKit.Defaults._host_env_max_registered_bytes_setting()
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
    p = MPSKit.Defaults._host_env_staging_threads_setting()
    p !== nothing && return min(nt_avail, p)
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
    const mem::CUDA.HostMemory
    const data_ref::WeakRef
    const owner_id::UInt
    unregistered::Bool
    counted::Bool
    @atomic retired::Bool
    users::Int
    pinned_data::Any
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
const _HOST_ENV_REG_COUNT = Threads.Atomic{Int}(0)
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

@inline function _unlink_reg_finalizer_locked!(reg::_RegisteredHostRange)::Nothing
    arr = reg.data_ref.value
    if arr !== nothing
        box = get(_HOST_ENV_REG_FINALIZED, arr, nothing)
        if box !== nothing && (@atomic box.reg) === reg
            @atomic box.reg = nothing
        end
    end
    return nothing
end

@inline function _pin_host_reg_locked!(reg::_RegisteredHostRange, d)::Nothing
    reg.users == 0 && (reg.pinned_data = d)
    reg.users += 1
    return nothing
end

@inline function _remove_reg_entry_locked!(key::Tuple{UInt, UInt}, reg::_RegisteredHostRange)::Nothing
    if get(_HOST_ENV_REG_MAP, key, nothing) === reg
        delete!(_HOST_ENV_REG_MAP, key)
        _unlink_reg_finalizer_locked!(reg)
    end
    if reg.counted
        reg.counted = false
        Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(reg.nbytes))
        Threads.atomic_sub!(_HOST_ENV_REG_COUNT, 1)
    end
    reg.pinned_data = nothing
    return nothing
end

# Caller MUST hold `_HOST_ENV_REG_LOCK`. Unregisters a freshly allocated private `HostMemory`
# handle not yet placed in `_HOST_ENV_REG_MAP` (never referenced by any DMA).
function _unregister_raw_mem_locked!(mem::CUDA.HostMemory, ctx::CUDA.CuContext)::Bool
    (CUDA.functional() && _cuda_ctx_isvalid(ctx)) || return true
    _is_host_env_capturing() && return false
    res = try
        _with_valid_ctx(() -> (CUDA.unregister(mem); true), ctx)
    catch err
        err isa InterruptException && rethrow()
        err isa CUDA.CuError || rethrow()
        false
    end
    return res === true
end

# Caller MUST hold `_HOST_ENV_REG_LOCK`. Atomically verifies `users == 0` (or dead ctx),
# runs `CUDA.unregister(reg.mem)` while still holding `_HOST_ENV_REG_LOCK`, and only removes
# `reg` from `_HOST_ENV_REG_MAP` / sets `unregistered = true` once unregistration actually ran
# (or the context is dead). On stream capture or `CuError`, keeps `reg` in the map marked retired.
function _try_unregister_entry_locked!(key::Tuple{UInt, UInt}, reg::_RegisteredHostRange)::Bool
    if reg.unregistered
        _remove_reg_entry_locked!(key, reg)
        return true
    end
    if !CUDA.functional() || !_cuda_ctx_isvalid(reg.ctx)
        # Dead context cannot execute DMA; drop even a leaked entry and release its strong ref.
        reg.unregistered = true
        _remove_reg_entry_locked!(key, reg)
        return true
    end
    if reg.users > 0
        # Caller must NOT re-set `_HOST_ENV_REG_RETIRED_FLAG` here; retire-on-unpin handles it.
        return false
    end
    if _is_host_env_capturing()
        @atomic reg.retired = true
        _HOST_ENV_REG_RETIRED_FLAG[] = true
        return false
    end
    unreg_ok = try
        res = _with_valid_ctx(reg.ctx) do
            if MPSKit.Defaults._test_hooks_enabled()
                hook = _HOST_ENV_UNREGISTER_FAIL_HOOK[]
                !isnothing(hook) && hook(reg) && throw(CUDA.CuError(CUDA.ERROR_INVALID_VALUE))
            end
            CUDA.unregister(reg.mem)
            true
        end
        res === true
    catch err
        err isa InterruptException && rethrow()
        err isa CUDA.CuError || rethrow()
        false
    end
    if !unreg_ok && _cuda_ctx_isvalid(reg.ctx)
        # Keep `reg` retired in `_HOST_ENV_REG_MAP` per A4, without re-arming
        # `_HOST_ENV_REG_RETIRED_FLAG` so a persistent `CuError` does not cause an O(N) drain storm.
        @atomic reg.retired = true
        return false
    end
    reg.unregistered = true
    _remove_reg_entry_locked!(key, reg)
    return true
end

function _unpin_host_reg!(reg::_RegisteredHostRange)::Nothing
    @lock _HOST_ENV_REG_LOCK begin
        reg.users > 0 || return nothing
        reg.users -= 1
        if reg.users == 0
            reg.pinned_data = nothing
            if (@atomic reg.retired) || reg.data_ref.value === nothing || !_cuda_ctx_isvalid(reg.ctx)
                _try_unregister_entry_locked!((reg.ctx_id, reg.ptr), reg)
            end
        end
    end
    return nothing
end

function _unpin_host_regs!(regs::Vector{_RegisteredHostRange})::Nothing
    isempty(regs) && return nothing
    eligible = nothing
    @lock _HOST_ENV_REG_LOCK begin
        for reg in regs
            reg.users > 0 || continue
            reg.users -= 1
            if reg.users == 0
                reg.pinned_data = nothing
                if (@atomic reg.retired) || reg.data_ref.value === nothing || !_cuda_ctx_isvalid(reg.ctx)
                    eligible === nothing && (eligible = _RegisteredHostRange[])
                    push!(eligible, reg)
                end
            end
        end
    end
    if eligible !== nothing
        try
            for reg in eligible
                @lock _HOST_ENV_REG_LOCK begin
                    reg.users == 0 || continue
                    key = (reg.ctx_id, reg.ptr)
                    get(_HOST_ENV_REG_MAP, key, nothing) === reg && _try_unregister_entry_locked!(key, reg)
                end
            end
        catch
            _HOST_ENV_REG_RETIRED_FLAG[] = true
            rethrow()
        end
    end
    return nothing
end

function _drain_retired_host_registrations!()::Int
    Threads.atomic_xchg!(_HOST_ENV_REG_RETIRED_FLAG, false) || return 0
    cands = @lock _HOST_ENV_REG_LOCK begin
        list = nothing
        for (k, reg) in _HOST_ENV_REG_MAP
            is_dead_ctx = !_cuda_ctx_isvalid(reg.ctx)
            is_ret = (@atomic reg.retired) || reg.data_ref.value === nothing
            if is_dead_ctx || (is_ret && reg.users == 0)
                list === nothing && (list = Tuple{Tuple{UInt, UInt}, _RegisteredHostRange}[])
                push!(list, (k, reg))
            end
        end
        list
    end
    cands === nothing && return 0
    removed = 0
    # Re-acquire `_HOST_ENV_REG_LOCK` per candidate (A7) so unrelated pin/unpin calls are not
    # stalled across a full batch of driver unregisters.
    try
        for (k, reg) in cands
            @lock _HOST_ENV_REG_LOCK begin
                if get(_HOST_ENV_REG_MAP, k, nothing) === reg
                    _try_unregister_entry_locked!(k, reg) && (removed += 1)
                end
            end
        end
    catch
        _HOST_ENV_REG_RETIRED_FLAG[] = true
        rethrow()
    end
    return removed
end

function _unregister_host_ranges_for_owner!(owner_id::UInt)::Int
    cands = @lock _HOST_ENV_REG_LOCK begin
        Threads.atomic_xchg!(_HOST_ENV_REG_RETIRED_FLAG, false)
        list = nothing
        for (k, reg) in _HOST_ENV_REG_MAP
            is_dead_ctx = !_cuda_ctx_isvalid(reg.ctx)
            is_ret = (@atomic reg.retired) || reg.data_ref.value === nothing
            if reg.owner_id == owner_id || is_ret || is_dead_ctx
                if reg.users > 0 && !is_dead_ctx
                    reg.owner_id == owner_id && (@atomic reg.retired = true)
                    continue
                end
                list === nothing && (list = Tuple{Tuple{UInt, UInt}, _RegisteredHostRange}[])
                push!(list, (k, reg))
            end
        end
        list
    end
    cands === nothing && return 0
    removed = 0
    try
        for (k, reg) in cands
            @lock _HOST_ENV_REG_LOCK begin
                if get(_HOST_ENV_REG_MAP, k, nothing) === reg
                    is_dead_ctx = !_cuda_ctx_isvalid(reg.ctx)
                    if reg.users > 0 && !is_dead_ctx
                        reg.owner_id == owner_id && (@atomic reg.retired = true)
                    else
                        _try_unregister_entry_locked!(k, reg) && (removed += 1)
                    end
                end
            end
        end
    catch
        _HOST_ENV_REG_RETIRED_FLAG[] = true
        rethrow()
    end
    return removed
end

function _unregister_all_host_ranges!()::Int
    cands = @lock _HOST_ENV_REG_LOCK begin
        Threads.atomic_xchg!(_HOST_ENV_REG_RETIRED_FLAG, false)
        list = nothing
        for (k, reg) in _HOST_ENV_REG_MAP
            if reg.users > 0 && _cuda_ctx_isvalid(reg.ctx)
                @atomic reg.retired = true
                continue
            end
            list === nothing && (list = Tuple{Tuple{UInt, UInt}, _RegisteredHostRange}[])
            push!(list, (k, reg))
        end
        list
    end
    cands === nothing && return 0
    removed = 0
    try
        for (k, reg) in cands
            @lock _HOST_ENV_REG_LOCK begin
                if get(_HOST_ENV_REG_MAP, k, nothing) === reg
                    if reg.users > 0 && _cuda_ctx_isvalid(reg.ctx)
                        @atomic reg.retired = true
                    else
                        _try_unregister_entry_locked!(k, reg) && (removed += 1)
                    end
                end
            end
        end
    catch
        _HOST_ENV_REG_RETIRED_FLAG[] = true
        rethrow()
    end
    return removed
end

function _unregister_host_vector!(d::Vector{T})::Nothing where {T}
    _HOST_ENV_REG_COUNT[] == 0 && return nothing
    ptr = GC.@preserve d UInt(pointer(d))
    cands = @lock _HOST_ENV_REG_LOCK begin
        list = nothing
        for (k, reg) in _HOST_ENV_REG_MAP
            if k[2] == ptr && reg.data_ref.value === d
                if reg.users > 0 && _cuda_ctx_isvalid(reg.ctx)
                    @atomic reg.retired = true
                    continue
                end
                list === nothing && (list = Tuple{Tuple{UInt, UInt}, _RegisteredHostRange}[])
                push!(list, (k, reg))
            end
        end
        list
    end
    cands === nothing && return nothing
    for (k, reg) in cands
        @lock _HOST_ENV_REG_LOCK begin
            if get(_HOST_ENV_REG_MAP, k, nothing) === reg
                if reg.users > 0 && _cuda_ctx_isvalid(reg.ctx)
                    @atomic reg.retired = true
                else
                    _try_unregister_entry_locked!(k, reg)
                end
            end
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
    )::Union{Nothing, _RegisteredHostRange} where {T}
    _host_env_register_enabled() || return nothing
    isbitstype(T) || return nothing
    nb = length(d) * sizeof(T)
    nb >= _HOST_ENV_REGISTER_MIN_BYTES || return nothing
    max_reg = _host_env_max_registered_bytes()
    Int64(nb) <= max_reg || return nothing
    _is_host_env_capturing() && return nothing

    ptr = GC.@preserve d UInt(pointer(d))
    # Never attempt `cuMemHostRegister` on `MmapStorage` file-backed `MAP_SHARED` ranges.
    MPSKit._is_registered_mmap_range(ptr, nb) && return nothing

    _HOST_ENV_REG_RETIRED_FLAG[] && _drain_retired_host_registrations!()

    key = (ctx_id, ptr)
    blocked = false
    hit_reg = @lock _HOST_ENV_REG_LOCK begin
        cur = get(_HOST_ENV_REG_MAP, key, nothing)
        if cur !== nothing
            if cur.data_ref.value === d && cur.nbytes == nb && !cur.unregistered &&
                    cur.ctx == ctx && !(@atomic cur.retired)
                _HOST_ENV_REG_TICK[] += UInt64(1)
                cur.last_touch = _HOST_ENV_REG_TICK[]
                _pin_host_reg_locked!(cur, d)
                cur
            elseif cur.users > 0 && _cuda_ctx_isvalid(cur.ctx)
                # Avoid doomed re-register (ALREADY_MAPPED -> drain -> retry) while in use.
                blocked = true
                nothing
            elseif !_try_unregister_entry_locked!(key, cur)
                blocked = true
                nothing
            else
                nothing
            end
        else
            nothing
        end
    end
    hit_reg !== nothing && return hit_reg
    blocked && return nothing

    # Evict LRU entries if adding `nb` would exceed the registered-host budget.
    if _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) > max_reg
        # Prune dead/retired entries first (skipping live pinned entries without flag storm).
        dead = @lock _HOST_ENV_REG_LOCK begin
            list = nothing
            for (k, r) in _HOST_ENV_REG_MAP
                is_dead_ctx = !_cuda_ctx_isvalid(r.ctx)
                is_ret = (@atomic r.retired) || r.data_ref.value === nothing
                if is_dead_ctx || (is_ret && r.users == 0)
                    list === nothing && (list = Tuple{Tuple{UInt, UInt}, _RegisteredHostRange}[])
                    push!(list, (k, r))
                end
            end
            list
        end
        if dead !== nothing
            for (k, r) in dead
                @lock _HOST_ENV_REG_LOCK begin
                    get(_HOST_ENV_REG_MAP, k, nothing) === r && _try_unregister_entry_locked!(k, r)
                end
            end
        end
        if _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) > max_reg
            cands = @lock _HOST_ENV_REG_LOCK begin
                list = Tuple{UInt64, _RegisteredHostRange}[]
                for (_, r) in _HOST_ENV_REG_MAP
                    (r.users > 0 || (@atomic r.retired)) && continue
                    push!(list, (r.last_touch, r))
                end
                list
            end
            sort!(cands; by = first)
            for (_, r) in cands
                _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) <= max_reg && break
                @lock _HOST_ENV_REG_LOCK begin
                    _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) <= max_reg && break
                    rk = (r.ctx_id, r.ptr)
                    get(_HOST_ENV_REG_MAP, rk, nothing) === r && _try_unregister_entry_locked!(rk, r)
                end
            end
        end
    end

    _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) <= max_reg || return nothing

    mem = GC.@preserve d begin
        try
            _with_valid_ctx(ctx) do
                CUDA.register(
                    CUDA.HostMemory, Ptr{Cvoid}(ptr), nb,
                    CUDA.MEMHOSTREGISTER_PORTABLE,
                )
            end
        catch err
            err isa InterruptException && rethrow()
            if err isa CUDA.CuError
                # Drain any retired registrations that might have held an overlapping address and retry once.
                if _drain_retired_host_registrations!() > 0
                    try
                        _with_valid_ctx(ctx) do
                            CUDA.register(
                                CUDA.HostMemory, Ptr{Cvoid}(ptr), nb,
                                CUDA.MEMHOSTREGISTER_PORTABLE,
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
    mem isa CUDA.HostMemory || return nothing

    if MPSKit.Defaults._test_hooks_enabled()
        hook = _HOST_ENV_REGISTER_INSERT_HOOK[]
        if !isnothing(hook)
            try
                hook(key, ctx, d)
            catch
                @lock _HOST_ENV_REG_LOCK _unregister_raw_mem_locked!(mem, ctx)
                rethrow()
            end
        end
    end
    return @lock _HOST_ENV_REG_LOCK begin
        _HOST_ENV_REG_TICK[] += UInt64(1)
        tick = _HOST_ENV_REG_TICK[]
        existing = get(_HOST_ENV_REG_MAP, key, nothing)
        if existing !== nothing
            if existing.data_ref.value === d && existing.nbytes == nb && !existing.unregistered &&
                    existing.ctx == ctx && !(@atomic existing.retired)
                existing.last_touch = tick
                if existing.ptr != ptr || existing.ctx != ctx
                    _unregister_raw_mem_locked!(mem, ctx)
                end
                _pin_host_reg_locked!(existing, d)
                return existing
            elseif existing.users > 0 && _cuda_ctx_isvalid(existing.ctx)
                if existing.ptr != ptr || existing.ctx != ctx
                    _unregister_raw_mem_locked!(mem, ctx)
                end
                return nothing
            elseif !_try_unregister_entry_locked!(key, existing)
                if existing.ptr != ptr || existing.ctx != ctx
                    _unregister_raw_mem_locked!(mem, ctx)
                end
                return nothing
            end
        end
        r_new = _RegisteredHostRange(
            ctx, ctx_id, ptr, nb, mem, WeakRef(d), owner_id, false, false, false, 0, nothing, tick,
        )
        inserted = false
        added_box = false
        prev_box_reg = nothing
        box_ref = nothing
        try
            _HOST_ENV_REG_MAP[key] = r_new
            inserted = true
            r_new.counted = true
            Threads.atomic_add!(_HOST_ENV_REG_TOTAL_BYTES, Int64(nb))
            Threads.atomic_add!(_HOST_ENV_REG_COUNT, 1)
            box = get(_HOST_ENV_REG_FINALIZED, d, nothing)
            if box === nothing
                box_new = _RegFinalizerBox(r_new)
                _HOST_ENV_REG_FINALIZED[d] = box_new
                added_box = true
                finalizer(box_new, d)
            else
                box_ref = box
                prev_box_reg = @atomic box.reg
                @atomic box.reg = r_new
            end
        catch
            if inserted
                delete!(_HOST_ENV_REG_MAP, key)
                if r_new.counted
                    r_new.counted = false
                    Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(nb))
                    Threads.atomic_sub!(_HOST_ENV_REG_COUNT, 1)
                end
            end
            if added_box
                delete!(_HOST_ENV_REG_FINALIZED, d)
            elseif box_ref !== nothing
                @atomic box_ref.reg = prev_box_reg
            end
            _unregister_raw_mem_locked!(mem, ctx)
            rethrow()
        end
        # Pin strictly LAST, after every fallible step.
        _pin_host_reg_locked!(r_new, d)
        return r_new
    end
end

