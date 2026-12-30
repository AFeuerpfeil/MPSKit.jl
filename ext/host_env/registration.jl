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
    @atomic retired::Bool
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

function _unregister_host_range!(reg::_RegisteredHostRange)::Nothing
    reg.unregistered && return nothing
    reg.unregistered = true
    if CUDA.functional() && _cuda_ctx_isvalid(reg.ctx) && !_is_host_env_capturing()
        try
            _with_valid_ctx(() -> CUDA.unregister(reg.mem), reg.ctx)
        catch err
            err isa InterruptException && rethrow()
            err isa CUDA.CuError || rethrow()
        end
    end
    return nothing
end

@inline _is_ctx_unsafe(ctx::CUDA.CuContext, unsafe_ctxs::Union{Nothing, Set{CUDA.CuContext}})::Bool =
    unsafe_ctxs !== nothing && !isempty(unsafe_ctxs) && _cuda_ctx_isvalid(ctx) && (ctx in unsafe_ctxs)

function _drain_retired_host_registrations!()::Int
    Threads.atomic_xchg!(_HOST_ENV_REG_RETIRED_FLAG, false) || return 0
    to_unreg = _RegisteredHostRange[]
    @lock _HOST_ENV_REG_LOCK begin
        unsafe_ctxs = _current_unsafe_ctxs()
        skipped_unsafe = false
        for (_, reg) in _HOST_ENV_REG_MAP
            if (@atomic reg.retired) || reg.data_ref.value === nothing || !_cuda_ctx_isvalid(reg.ctx)
                if _is_ctx_unsafe(reg.ctx, unsafe_ctxs)
                    skipped_unsafe = true
                else
                    push!(to_unreg, reg)
                end
            end
        end
        for reg in to_unreg
            key = (reg.ctx_id, reg.ptr)
            cur = get(_HOST_ENV_REG_MAP, key, nothing)
            if cur === reg
                delete!(_HOST_ENV_REG_MAP, key)
                Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(reg.nbytes))
                arr = reg.data_ref.value
                if arr !== nothing
                    box = get(_HOST_ENV_REG_FINALIZED, arr, nothing)
                    if box !== nothing && (@atomic box.reg) === reg
                        @atomic box.reg = nothing
                    end
                end
            end
        end
        skipped_unsafe && (_HOST_ENV_REG_RETIRED_FLAG[] = true)
    end
    for reg in to_unreg
        _unregister_host_range!(reg)
    end
    return length(to_unreg)
end

function _unregister_host_ranges_for_owner_checked!(owner_id::UInt)::Tuple{Int, Bool}
    _drain_retired_host_registrations!()
    evicted = _RegisteredHostRange[]
    skipped_owner = false
    @lock _HOST_ENV_REG_LOCK begin
        unsafe_ctxs = _current_unsafe_ctxs()
        skipped_unsafe_retired = false
        for (k, reg) in collect(_HOST_ENV_REG_MAP)
            is_retired = (@atomic reg.retired) || reg.data_ref.value === nothing
            is_dead_ctx = !_cuda_ctx_isvalid(reg.ctx)
            if reg.owner_id == owner_id || is_retired || is_dead_ctx
                if _is_ctx_unsafe(reg.ctx, unsafe_ctxs)
                    is_retired && (skipped_unsafe_retired = true)
                    reg.owner_id == owner_id && (skipped_owner = true)
                    continue
                end
                delete!(_HOST_ENV_REG_MAP, k)
                Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(reg.nbytes))
                arr = reg.data_ref.value
                if arr !== nothing
                    box = get(_HOST_ENV_REG_FINALIZED, arr, nothing)
                    if box !== nothing && (@atomic box.reg) === reg
                        @atomic box.reg = nothing
                    end
                end
                push!(evicted, reg)
            end
        end
        skipped_unsafe_retired && (_HOST_ENV_REG_RETIRED_FLAG[] = true)
    end
    for reg in evicted
        _unregister_host_range!(reg)
    end
    return (length(evicted), skipped_owner)
end

@inline function _unregister_host_ranges_for_owner!(owner_id::UInt)::Int
    return _unregister_host_ranges_for_owner_checked!(owner_id)[1]
end

function _unregister_all_host_ranges!()::Int
    _drain_retired_host_registrations!()
    evicted = _RegisteredHostRange[]
    @lock _HOST_ENV_REG_LOCK begin
        unsafe_ctxs = _current_unsafe_ctxs()
        skipped_unsafe_retired = false
        for (k, reg) in collect(_HOST_ENV_REG_MAP)
            if _is_ctx_unsafe(reg.ctx, unsafe_ctxs)
                ((@atomic reg.retired) || reg.data_ref.value === nothing) && (skipped_unsafe_retired = true)
                continue
            end
            delete!(_HOST_ENV_REG_MAP, k)
            Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(reg.nbytes))
            arr = reg.data_ref.value
            if arr !== nothing
                box = get(_HOST_ENV_REG_FINALIZED, arr, nothing)
                if box !== nothing && (@atomic box.reg) === reg
                    @atomic box.reg = nothing
                end
            end
            push!(evicted, reg)
        end
        skipped_unsafe_retired && (_HOST_ENV_REG_RETIRED_FLAG[] = true)
    end
    for reg in evicted
        _unregister_host_range!(reg)
    end
    return length(evicted)
end

function _unregister_host_vector!(d::Vector{T})::Nothing where {T}
    isempty(_HOST_ENV_REG_MAP) && return nothing
    ptr = GC.@preserve d UInt(pointer(d))
    evicted = nothing
    @lock _HOST_ENV_REG_LOCK begin
        unsafe_ctxs = _current_unsafe_ctxs()
        skipped_unsafe = false
        for (k, reg) in collect(_HOST_ENV_REG_MAP)
            if k[2] == ptr && reg.data_ref.value === d
                if _is_ctx_unsafe(reg.ctx, unsafe_ctxs)
                    @atomic reg.retired = true
                    skipped_unsafe = true
                    continue
                end
                delete!(_HOST_ENV_REG_MAP, k)
                Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(reg.nbytes))
                box = get(_HOST_ENV_REG_FINALIZED, d, nothing)
                if box !== nothing && (@atomic box.reg) === reg
                    @atomic box.reg = nothing
                end
                evicted === nothing && (evicted = _RegisteredHostRange[])
                push!(evicted, reg)
            end
        end
        skipped_unsafe && (_HOST_ENV_REG_RETIRED_FLAG[] = true)
    end
    if evicted !== nothing
        for reg in evicted
            _unregister_host_range!(reg)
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
        protected_ptrs::Union{Nothing, Set{UInt}} = nothing,
    )::Bool where {T}
    _host_env_register_enabled() || return false
    isbitstype(T) || return false
    nb = length(d) * sizeof(T)
    nb >= _HOST_ENV_REGISTER_MIN_BYTES || return false
    max_reg = _host_env_max_registered_bytes()
    Int64(nb) <= max_reg || return false
    _is_host_env_capturing() && return false

    ptr = GC.@preserve d UInt(pointer(d))
    # Never attempt `cuMemHostRegister` on `MmapStorage` file-backed `MAP_SHARED` ranges.
    MPSKit._is_registered_mmap_range(ptr, nb) && return false

    _HOST_ENV_REG_RETIRED_FLAG[] && _drain_retired_host_registrations!()

    key = (ctx_id, ptr)
    evicted = nothing
    blocked_unsafe = false
    hit = @lock _HOST_ENV_REG_LOCK begin
        unsafe_ctxs = _current_unsafe_ctxs()
        cur = get(_HOST_ENV_REG_MAP, key, nothing)
        if cur !== nothing
            if cur.data_ref.value === d && cur.nbytes == nb && !cur.unregistered && cur.ctx == ctx
                _HOST_ENV_REG_TICK[] += UInt64(1)
                cur.last_touch = _HOST_ENV_REG_TICK[]
                true
            elseif _is_ctx_unsafe(cur.ctx, unsafe_ctxs)
                blocked_unsafe = true
                false
            else
                delete!(_HOST_ENV_REG_MAP, key)
                Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(cur.nbytes))
                old_arr = cur.data_ref.value
                if old_arr !== nothing
                    old_box = get(_HOST_ENV_REG_FINALIZED, old_arr, nothing)
                    if old_box !== nothing && (@atomic old_box.reg) === cur
                        @atomic old_box.reg = nothing
                    end
                end
                evicted = _RegisteredHostRange[cur]
                false
            end
        else
            false
        end
    end
    hit && return true
    blocked_unsafe && return false

    # Evict LRU entries if adding `nb` would exceed the registered-host budget.
    if _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) > max_reg
        @lock _HOST_ENV_REG_LOCK begin
            unsafe_ctxs = _current_unsafe_ctxs()
            skipped_unsafe_retired = false
            # Prune dead entries first
            for (k, r) in collect(_HOST_ENV_REG_MAP)
                if (@atomic r.retired) || r.data_ref.value === nothing || !_cuda_ctx_isvalid(r.ctx)
                    if _is_ctx_unsafe(r.ctx, unsafe_ctxs)
                        ((@atomic r.retired) || r.data_ref.value === nothing) && (skipped_unsafe_retired = true)
                        continue
                    end
                    delete!(_HOST_ENV_REG_MAP, k)
                    Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(r.nbytes))
                    evicted === nothing && (evicted = _RegisteredHostRange[])
                    push!(evicted, r)
                end
            end
            if _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) > max_reg
                cands = _RegisteredHostRange[]
                for (_, r) in _HOST_ENV_REG_MAP
                    if (protected_ptrs !== nothing && (r.ptr in protected_ptrs)) ||
                            _is_ctx_unsafe(r.ctx, unsafe_ctxs)
                        continue
                    end
                    push!(cands, r)
                end
                sort!(cands; by = r -> r.last_touch)
                for r in cands
                    _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) <= max_reg && break
                    rk = (r.ctx_id, r.ptr)
                    if get(_HOST_ENV_REG_MAP, rk, nothing) === r
                        delete!(_HOST_ENV_REG_MAP, rk)
                        Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(r.nbytes))
                        arr = r.data_ref.value
                        if arr !== nothing
                            box = get(_HOST_ENV_REG_FINALIZED, arr, nothing)
                            if box !== nothing && (@atomic box.reg) === r
                                @atomic box.reg = nothing
                            end
                        end
                        evicted === nothing && (evicted = _RegisteredHostRange[])
                        push!(evicted, r)
                    end
                end
            end
            skipped_unsafe_retired && (_HOST_ENV_REG_RETIRED_FLAG[] = true)
        end
    end

    if evicted !== nothing
        for r in evicted
            _unregister_host_range!(r)
        end
    end

    _HOST_ENV_REG_TOTAL_BYTES[] + Int64(nb) <= max_reg || return false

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
    mem isa CUDA.HostMemory || return false

    if MPSKit.Defaults._test_hooks_enabled()
        hook = _HOST_ENV_REGISTER_INSERT_HOOK[]
        isnothing(hook) || hook(key, ctx, d)
    end
    dup = false
    blocked_existing = false
    replaced_existing = nothing
    @lock _HOST_ENV_REG_LOCK begin
        unsafe_ctxs = _current_unsafe_ctxs()
        _HOST_ENV_REG_TICK[] += UInt64(1)
        tick = _HOST_ENV_REG_TICK[]
        existing = get(_HOST_ENV_REG_MAP, key, nothing)
        if existing !== nothing
            if existing.data_ref.value === d && existing.nbytes == nb && !existing.unregistered && existing.ctx == ctx
                existing.last_touch = tick
                dup = true
            elseif _is_ctx_unsafe(existing.ctx, unsafe_ctxs)
                blocked_existing = true
            else
                delete!(_HOST_ENV_REG_MAP, key)
                Threads.atomic_sub!(_HOST_ENV_REG_TOTAL_BYTES, Int64(existing.nbytes))
                old_arr = existing.data_ref.value
                if old_arr !== nothing
                    old_box = get(_HOST_ENV_REG_FINALIZED, old_arr, nothing)
                    if old_box !== nothing && (@atomic old_box.reg) === existing
                        @atomic old_box.reg = nothing
                    end
                end
                replaced_existing = existing
            end
        end
        if !dup && !blocked_existing
            r_new = _RegisteredHostRange(ctx, ctx_id, ptr, nb, mem, WeakRef(d), owner_id, false, false, tick)
            _HOST_ENV_REG_MAP[key] = r_new
            Threads.atomic_add!(_HOST_ENV_REG_TOTAL_BYTES, Int64(nb))
            box = get(_HOST_ENV_REG_FINALIZED, d, nothing)
            if box === nothing
                box_new = _RegFinalizerBox(r_new)
                _HOST_ENV_REG_FINALIZED[d] = box_new
                finalizer(box_new, d)
            else
                @atomic box.reg = r_new
            end
        end
    end
    if replaced_existing !== nothing
        _unregister_host_range!(replaced_existing)
    end
    if dup || blocked_existing
        # Unregister the duplicate/aborted handle we just created (unlikely under per-cache lock).
        try
            _with_valid_ctx(() -> CUDA.unregister(mem), ctx)
        catch err
            err isa CUDA.CuError || rethrow()
        end
        return !blocked_existing
    end
    return true
end

