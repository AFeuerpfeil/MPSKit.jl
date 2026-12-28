# Per-phase memory high-water logging (E11), host breakdown (E2), and tier decision logging (E3).

const _MEMLOG_LOCK = ReentrantLock()
const _DECISION_LOG_LOCK = ReentrantLock()
const _DECISION_LOG_GLOBAL = Set{Any}()
const _DECISION_LOG_GLOBAL_CAP = 512

const _LAST_MEMLOG_INFO = Ref{NamedTuple}(
    (;
        phase = :none, iter = -1, site = -1,
        peak_bytes = Int64(-1), current_bytes = Int64(-1),
        free_bytes = Int64(-1), total_bytes = Int64(-1),
        host_rss_bytes = Int64(0), host_hwm_bytes = Int64(0),
        live_heap_bytes = Int64(0),
    )
)

# Device hooks (dispatched through `MPSKit.AbstractDeviceBackend` / `active_device_backend()`).
@inline _gpu_memlog_available()::Bool =
    MPSKit.device_memlog_available(MPSKit.active_device_backend())
@inline _gpu_memlog_reset_hwm!()::Nothing =
    MPSKit.device_memlog_reset_hwm!(MPSKit.active_device_backend())
@inline _gpu_memlog_snapshot() =
    MPSKit.device_memlog_snapshot(MPSKit.active_device_backend())
@inline _gpu_memlog_clear_oom_snapshot!()::Nothing =
    MPSKit.device_memlog_clear_oom_snapshot!(MPSKit.active_device_backend())
@inline _gpu_memlog_take_oom_snapshot!(err) =
    MPSKit.device_memlog_take_oom_snapshot!(MPSKit.active_device_backend(), err)
@inline _gpu_memlog_stage_stats() =
    MPSKit.device_memlog_stage_stats(MPSKit.active_device_backend())
@inline _gpu_memlog_host_breakdown() =
    MPSKit.device_memlog_host_breakdown(MPSKit.active_device_backend())
@inline _is_oom_error(err)::Bool = false
@inline _oom_requested_bytes(err)::Int64 = Int64(-1)

# Extract the innermost non-memlog MPSKit/MPSKitCUDAExt frame from a raw backtrace.
function _memlog_innermost_callsite(bt)::String
    isnothing(bt) && return ""
    try
        for ip in bt
            for sf in Base.StackTraces.lookup(ip)
                file = replace(String(sf.file), '\\' => '/')
                (
                    endswith(file, "memlog.jl") ||
                        endswith(file, "mpskit_memlog.jl") ||
                        occursin("/src/memlog/", file)
                ) && continue
                linfo = sf.linfo
                modname = if linfo isa Core.MethodInstance && linfo.def isa Method
                    String(nameof(linfo.def.module))
                elseif linfo isa Core.CodeInfo
                    ""
                else
                    ""
                end
                if modname == "MPSKit" || modname == "MemLog" || modname == "MPSKitCUDAExt" || occursin("MPSKit", file)
                    return "$(sf.func) at $(basename(file)):$(sf.line)"
                end
            end
        end
    catch
    end
    return ""
end

@inline function _effective_verbosity()::Int
    return Defaults._memory_log_verbosity()
end

@inline function _with_verbosity_hint(f::F, verbosity::Integer) where {F}
    Defaults._refresh_config_if_env_changed!()
    return task_local_storage(f, :mpskit_verbosity, Int(verbosity))
end

@inline function _tier_log_enabled()::Bool
    return Defaults.memlog_enabled() || _effective_verbosity() >= 2
end

function _with_decision_log_scope(f::F) where {F}
    Defaults._refresh_config_if_env_changed!()
    return task_local_storage(f, :mpskit_decision_log, Set{Any}())
end

function _reset_decision_log!()::Nothing
    @lock _DECISION_LOG_LOCK empty!(_DECISION_LOG_GLOBAL)
    tls = current_task().storage
    if tls !== nothing && haskey(tls, :mpskit_decision_log)
        s = tls[:mpskit_decision_log]
        s isa Set && empty!(s)
    end
    return nothing
end

function _should_log_decision(category::Symbol, key)::Bool
    entry = (category, key)
    tls = current_task().storage
    if tls !== nothing && haskey(tls, :mpskit_decision_log)
        scope = tls[:mpskit_decision_log]
        if scope isa Set{Any}
            entry in scope && return false
            push!(scope, entry)
            return true
        end
    end
    @lock _DECISION_LOG_LOCK begin
        entry in _DECISION_LOG_GLOBAL && return false
        if length(_DECISION_LOG_GLOBAL) >= _DECISION_LOG_GLOBAL_CAP
            empty!(_DECISION_LOG_GLOBAL)
        end
        push!(_DECISION_LOG_GLOBAL, entry)
        return true
    end
end

function _collect_host_breakdown(is_dev::Bool, rss::Int64, hwm::Int64, live_heap::Int64, host_env_lru)
    gpu_hb = (is_dev || _gpu_memlog_available()) ? _gpu_memlog_host_breakdown() : nothing
    pinned_pool_bytes = gpu_hb === nothing ? Int64(0) : gpu_hb.pinned_pool_bytes
    pinned_staging_bytes = gpu_hb === nothing ? Int64(0) : gpu_hb.pinned_staging_bytes
    registered_host_bytes = gpu_hb === nothing ? Int64(0) : gpu_hb.registered_host_bytes
    registered_host_count = gpu_hb === nothing ? Int64(0) : gpu_hb.registered_host_count
    host_slot_mem_bytes = gpu_hb === nothing ? Int64(0) : gpu_hb.host_slot_mem_bytes
    host_slot_disk_bytes = gpu_hb === nothing ? Int64(0) : gpu_hb.host_slot_disk_bytes
    krylov_basis_pinned_bytes = gpu_hb === nothing ? Int64(0) : gpu_hb.krylov_basis_pinned_bytes
    krylov_basis_mmap_bytes = gpu_hb === nothing ? Int64(0) : gpu_hb.krylov_basis_mmap_bytes
    krylov_basis_host_bytes = krylov_basis_pinned_bytes + krylov_basis_mmap_bytes
    mmap_total_bytes = _mmap_registry_total_bytes()
    host_slot_disk_resident_bytes = host_env_lru.resident_bytes
    prepared_op_host_bytes = MPSKit._tracked_prepared_host_op_bytes()
    buffer_allocator_bytes = MPSKit._tracked_host_buffer_allocator_bytes()
    mi = _read_glibc_mallinfo2()
    anon_bytes = _read_proc_smaps_anon_bytes()
    file_rss_bytes = anon_bytes > 0 ? max(Int64(0), rss - anon_bytes) : Int64(0)
    return (;
        host_rss_bytes = rss,
        host_hwm_bytes = hwm,
        host_anon_bytes = anon_bytes,
        host_file_rss_bytes = file_rss_bytes,
        pinned_pool_bytes,
        pinned_staging_bytes,
        registered_host_bytes,
        registered_host_count,
        host_slot_mem_bytes,
        host_slot_disk_bytes,
        host_slot_disk_resident_bytes,
        mmap_total_bytes,
        krylov_basis_host_bytes,
        krylov_basis_pinned_bytes,
        krylov_basis_mmap_bytes,
        prepared_op_host_bytes,
        buffer_allocator_bytes,
        live_heap_bytes = live_heap,
        malloc_allocated_bytes = mi.allocated_bytes,
        malloc_free_arena_bytes = mi.free_arena_bytes,
        malloc_mmap_bytes = mi.mmap_bytes,
    )
end

const _HOST_BREAKDOWN_MAJOR_PHASES = (
    :vumps_env_init, :vumps_env, :vumps_env_finalize,
    :recalculate, :expand_optimal, :changebonds_envs,
)

const _CACHE_HOST_BREAKDOWN = Defaults._CachedConfig{Symbol}(:auto)

@inline function _host_breakdown_mode()::Symbol
    ov = Defaults._current_config_override(:memlog_host_breakdown)
    ov !== nothing && return ov::Symbol
    return Defaults._get_cached_config(_CACHE_HOST_BREAKDOWN) do
        raw = lowercase(strip(get(ENV, "MPSKIT_MEMLOG_HOST_BREAKDOWN", "")))
        (isempty(raw) || raw == "auto") && return :auto
        raw in ("1", "true", "yes", "on") && return :all
        raw in ("0", "false", "no", "off") && return :off
        return :auto
    end
end

@inline function _should_emit_host_breakdown(event::Symbol, phase::Symbol)::Bool
    m = _host_breakdown_mode()
    m === :off && return false
    m === :all && return true
    return event === :oom || phase in _HOST_BREAKDOWN_MAJOR_PHASES
end

function _emit_host_breakdown_event(
        phase::Symbol, iter::Int, site::Int, is_dev::Bool,
        rss::Int64, hwm::Int64, live_heap::Int64, host_env_lru, ts::Float64,
    )
    hb = _collect_host_breakdown(is_dev, rss, hwm, live_heap, host_env_lru)
    @info "MEMLOG host_breakdown" phase iter site host_rss_bytes = hb.host_rss_bytes host_hwm_bytes = hb.host_hwm_bytes host_anon_bytes = hb.host_anon_bytes host_file_rss_bytes = hb.host_file_rss_bytes pinned_pool_bytes = hb.pinned_pool_bytes registered_host_bytes = hb.registered_host_bytes host_slot_mem_bytes = hb.host_slot_mem_bytes host_slot_disk_bytes = hb.host_slot_disk_bytes host_slot_disk_resident_bytes = hb.host_slot_disk_resident_bytes mmap_total_bytes = hb.mmap_total_bytes krylov_basis_host_bytes = hb.krylov_basis_host_bytes prepared_op_host_bytes = hb.prepared_op_host_bytes buffer_allocator_bytes = hb.buffer_allocator_bytes live_heap_bytes = hb.live_heap_bytes malloc_allocated_bytes = hb.malloc_allocated_bytes malloc_free_arena_bytes = hb.malloc_free_arena_bytes malloc_mmap_bytes = hb.malloc_mmap_bytes _group = :mpskit_memlog
    path = Defaults.memlog_path()
    if path !== nothing
        _append_memlog_json(
            path, (
                :timestamp => ts,
                :event => :host_breakdown,
                :phase => phase,
                :iter => iter,
                :site => site,
                :device => is_dev ? :gpu : :cpu,
                :host_rss_bytes => hb.host_rss_bytes,
                :host_hwm_bytes => hb.host_hwm_bytes,
                :host_anon_bytes => hb.host_anon_bytes,
                :host_file_rss_bytes => hb.host_file_rss_bytes,
                :pinned_pool_bytes => hb.pinned_pool_bytes,
                :pinned_staging_bytes => hb.pinned_staging_bytes,
                :registered_host_bytes => hb.registered_host_bytes,
                :registered_host_count => hb.registered_host_count,
                :host_slot_mem_bytes => hb.host_slot_mem_bytes,
                :host_slot_disk_bytes => hb.host_slot_disk_bytes,
                :host_slot_disk_resident_bytes => hb.host_slot_disk_resident_bytes,
                :mmap_total_bytes => hb.mmap_total_bytes,
                :krylov_basis_host_bytes => hb.krylov_basis_host_bytes,
                :krylov_basis_pinned_bytes => hb.krylov_basis_pinned_bytes,
                :krylov_basis_mmap_bytes => hb.krylov_basis_mmap_bytes,
                :prepared_op_host_bytes => hb.prepared_op_host_bytes,
                :buffer_allocator_bytes => hb.buffer_allocator_bytes,
                :live_heap_bytes => hb.live_heap_bytes,
                :malloc_allocated_bytes => hb.malloc_allocated_bytes,
                :malloc_free_arena_bytes => hb.malloc_free_arena_bytes,
                :malloc_mmap_bytes => hb.malloc_mmap_bytes,
            )
        )
    end
    return hb
end

# Best-effort tensor/env byte estimate for peak/v reporting (only called when MEMLOG is on).
_memlog_tensor_bytes(t::TensorMap)::Int64 = Int64(length(t.data)) * Int64(sizeof(eltype(t.data)))
function _memlog_tensor_bytes(t::AbstractBlockTensorMap)::Int64
    total = Int64(0)
    for b in BlockTensorKit.nonzero_values(t)
        total += _memlog_tensor_bytes(b)
    end
    return total
end
_memlog_tensor_bytes(::Any)::Int64 = Int64(0)

function _memlog_v_bytes(envs, mps = nothing)::Int64
    if envs !== nothing && hasproperty(envs, :GLs)
        GLs = getproperty(envs, :GLs)
        if !isempty(GLs)
            p = parent(GLs)
            if isassigned(p, firstindex(p))
                b = _memlog_tensor_bytes(p[firstindex(p)])
                b > 0 && return b
            end
        end
    end
    if mps !== nothing && hasproperty(mps, :AC)
        AC = getproperty(mps, :AC)
        if !isempty(AC)
            p = parent(AC)
            if isassigned(p, firstindex(p))
                return _memlog_tensor_bytes(p[firstindex(p)])
            end
        end
    end
    return Int64(0)
end

function _compute_stage_delta(st0, st1)
    if st0 === nothing || st1 === nothing
        return (;
            h2d_bytes = Int64(0), h2d_time_s = 0.0, h2d_gbps = 0.0, h2d_direct_bytes = Int64(0),
            d2h_bytes = Int64(0), d2h_time_s = 0.0, d2h_gbps = 0.0, d2h_direct_bytes = Int64(0),
        )
    end
    h2d_b = max(Int64(0), st1.h2d_bytes - st0.h2d_bytes)
    h2d_ns = max(Int64(0), st1.h2d_ns - st0.h2d_ns)
    h2d_dir = max(Int64(0), st1.h2d_direct_bytes - st0.h2d_direct_bytes)
    d2h_b = max(Int64(0), st1.d2h_bytes - st0.d2h_bytes)
    d2h_ns = max(Int64(0), st1.d2h_ns - st0.d2h_ns)
    d2h_dir = max(Int64(0), st1.d2h_direct_bytes - st0.d2h_direct_bytes)
    h2d_s = Float64(h2d_ns) * 1.0e-9
    d2h_s = Float64(d2h_ns) * 1.0e-9
    h2d_gbps = h2d_ns > 0 ? (Float64(h2d_b) / Float64(h2d_ns)) : 0.0
    d2h_gbps = d2h_ns > 0 ? (Float64(d2h_b) / Float64(d2h_ns)) : 0.0
    return (;
        h2d_bytes = h2d_b, h2d_time_s = h2d_s, h2d_gbps, h2d_direct_bytes = h2d_dir,
        d2h_bytes = d2h_b, d2h_time_s = d2h_s, d2h_gbps, d2h_direct_bytes = d2h_dir,
    )
end

# E19: per-phase host-staged Krylov basis time split (Givens vs orthogonalisation; Givens
# flushes ≈ GMRES restarts). Emitted only when a host-staged basis did work in this phase.
function _emit_host_basis_perf(phase::Symbol, iter::Int, site::Int, st0, st1)
    (st0 === nothing || st1 === nothing) && return nothing
    flushes = get(st1, :hs_givens_flushes, Int64(0)) - get(st0, :hs_givens_flushes, Int64(0))
    orth_ns = get(st1, :hs_orth_ns, Int64(0)) - get(st0, :hs_orth_ns, Int64(0))
    (flushes > 0 || orth_ns > 0) || return nothing
    givens_s = (get(st1, :hs_givens_ns, Int64(0)) - get(st0, :hs_givens_ns, Int64(0))) * 1.0e-9
    @info "MEMLOG host_basis" phase iter site givens_s givens_flushes = flushes orth_s = orth_ns * 1.0e-9 _group = :mpskit_memlog
    return nothing
end

function _emit_memlog_event(
        event::Symbol, phase::Symbol, iter::Int, site::Int, v_bytes::Int64, is_dev::Bool,
        err = nothing, bt = nothing, stage_start = nothing,
    )
    rss, hwm = _read_proc_status_bytes()
    live_heap = Int64(Base.gc_live_bytes())
    gpu_post = (is_dev && _gpu_memlog_available()) ? _gpu_memlog_snapshot() : nothing
    gpu_pre = (event === :oom && is_dev && _gpu_memlog_available()) ?
        _gpu_memlog_take_oom_snapshot!(err) : nothing
    gpu = isnothing(gpu_pre) ? gpu_post : gpu_pre
    pre_captured = !isnothing(gpu_pre)
    stage_end = (is_dev && _gpu_memlog_available()) ? _gpu_memlog_stage_stats() : nothing
    sd = _compute_stage_delta(stage_start, stage_end)
    _emit_host_basis_perf(phase, iter, site, stage_start, stage_end)
    ts = Base.time()
    host_env_lru = MPSKit._host_env_lru_stats(; reset_phase = true)
    envdir_fs = Defaults.envdir_fstype()
    envdir_sub = Defaults.envdir_fs_subtype()
    phase_drop_time_s = host_env_lru.phase_drop_time_ns * 1.0e-9
    total_drop_time_s = host_env_lru.drop_time_ns * 1.0e-9

    if gpu !== nothing
        peak_bytes = (pre_captured && gpu_post !== nothing) ? max(gpu_pre.peak, gpu_post.peak) : gpu.peak
        current_bytes = gpu.current
        free_bytes = gpu.free
        total_bytes = gpu.total
        peak_over_v = (v_bytes > 0 && peak_bytes >= 0) ? Float64(peak_bytes) / Float64(v_bytes) : nothing
        _LAST_MEMLOG_INFO[] = (;
            phase, iter, site, peak_bytes, current_bytes, free_bytes, total_bytes,
            host_rss_bytes = rss, host_hwm_bytes = hwm, live_heap_bytes = live_heap,
            h2d_bytes = sd.h2d_bytes, h2d_time_s = sd.h2d_time_s, h2d_gbps = sd.h2d_gbps,
            d2h_bytes = sd.d2h_bytes, d2h_time_s = sd.d2h_time_s, d2h_gbps = sd.d2h_gbps,
        )
        req_bytes = event === :oom ? _oom_requested_bytes(err) : Int64(-1)
        callsite = event === :oom ? _memlog_innermost_callsite(bt) : ""
        post_curr = gpu_post !== nothing ? gpu_post.current : Int64(-1)
        post_free = gpu_post !== nothing ? gpu_post.free : Int64(-1)
        if event === :oom
            @error "MEMLOG OOM" phase iter site v_bytes requested_bytes = req_bytes callsite pre_reclaim_captured = pre_captured peak_bytes peak_over_v current_bytes free_bytes total_bytes pool_alloc_bytes = gpu.pool_alloc_bytes pool_reserved_bytes = gpu.pool_reserved_bytes post_reclaim_current_bytes = post_curr post_reclaim_free_bytes = post_free host_rss_bytes = rss host_hwm_bytes = hwm live_heap_bytes = live_heap host_env_drop_mode = host_env_lru.mode host_env_resident_bytes = host_env_lru.resident_bytes host_env_phase_evictions = host_env_lru.phase_evictions host_env_phase_released_bytes = host_env_lru.phase_released_bytes host_env_phase_drop_time_s = phase_drop_time_s envdir_fstype = envdir_fs envdir_fs_subtype = envdir_sub h2d_bytes = sd.h2d_bytes h2d_time_s = sd.h2d_time_s h2d_gbps = sd.h2d_gbps d2h_bytes = sd.d2h_bytes d2h_time_s = sd.d2h_time_s d2h_gbps = sd.d2h_gbps err = typeof(err) _group = :mpskit_memlog
        else
            @info "MEMLOG" phase iter site v_bytes peak_bytes peak_over_v current_bytes free_bytes total_bytes host_rss_bytes = rss host_hwm_bytes = hwm live_heap_bytes = live_heap host_env_drop_mode = host_env_lru.mode host_env_resident_bytes = host_env_lru.resident_bytes host_env_phase_evictions = host_env_lru.phase_evictions host_env_phase_released_bytes = host_env_lru.phase_released_bytes host_env_phase_drop_time_s = phase_drop_time_s envdir_fstype = envdir_fs envdir_fs_subtype = envdir_sub h2d_bytes = sd.h2d_bytes h2d_time_s = sd.h2d_time_s h2d_gbps = sd.h2d_gbps d2h_bytes = sd.d2h_bytes d2h_time_s = sd.d2h_time_s d2h_gbps = sd.d2h_gbps _group = :mpskit_memlog
        end
        path = Defaults.memlog_path()
        if path !== nothing
            base_pairs = Any[
                :timestamp => ts,
                :event => event,
                :phase => phase,
                :iter => iter,
                :site => site,
                :device => :gpu,
                :v_bytes => v_bytes,
                :peak_bytes => peak_bytes,
                :peak_over_v => peak_over_v,
                :current_bytes => current_bytes,
                :free_bytes => free_bytes,
                :total_bytes => total_bytes,
                :pool_alloc_bytes => gpu.pool_alloc_bytes,
                :pool_reserved_bytes => gpu.pool_reserved_bytes,
                :host_rss_bytes => rss,
                :host_hwm_bytes => hwm,
                :live_heap_bytes => live_heap,
                :host_env_drop_mode => host_env_lru.mode,
                :host_env_resident_bytes => host_env_lru.resident_bytes,
                :host_env_resident_slots => host_env_lru.resident_slots,
                :host_env_phase_evictions => host_env_lru.phase_evictions,
                :host_env_phase_pageouts => host_env_lru.phase_pageouts,
                :host_env_phase_msyncs => host_env_lru.phase_msyncs,
                :host_env_phase_evicted_bytes => host_env_lru.phase_evicted_bytes,
                :host_env_phase_released_bytes => host_env_lru.phase_released_bytes,
                :host_env_phase_drop_time_s => phase_drop_time_s,
                :host_env_drop_time_s => total_drop_time_s,
                :envdir_fstype => envdir_fs,
                :envdir_fs_subtype => envdir_sub,
                :h2d_bytes => sd.h2d_bytes,
                :h2d_time_s => sd.h2d_time_s,
                :h2d_gbps => sd.h2d_gbps,
                :h2d_direct_bytes => sd.h2d_direct_bytes,
                :d2h_bytes => sd.d2h_bytes,
                :d2h_time_s => sd.d2h_time_s,
                :d2h_gbps => sd.d2h_gbps,
                :d2h_direct_bytes => sd.d2h_direct_bytes,
            ]
            if event === :oom
                push!(base_pairs, :requested_bytes => req_bytes)
                push!(base_pairs, :callsite => callsite)
                push!(base_pairs, :pre_reclaim_captured => pre_captured)
                push!(base_pairs, :pre_reclaim_current_bytes => (pre_captured ? gpu_pre.current : Int64(-1)))
                push!(base_pairs, :pre_reclaim_free_bytes => (pre_captured ? gpu_pre.free : Int64(-1)))
                push!(base_pairs, :pre_reclaim_pool_alloc_bytes => (pre_captured ? gpu_pre.pool_alloc_bytes : Int64(-1)))
                push!(base_pairs, :pre_reclaim_pool_reserved_bytes => (pre_captured ? gpu_pre.pool_reserved_bytes : Int64(-1)))
                push!(base_pairs, :post_reclaim_current_bytes => post_curr)
                push!(base_pairs, :post_reclaim_free_bytes => post_free)
            end
            _append_memlog_json(path, base_pairs)
        end
    else
        _LAST_MEMLOG_INFO[] = (;
            phase, iter, site,
            peak_bytes = Int64(-1), current_bytes = Int64(-1),
            free_bytes = Int64(-1), total_bytes = Int64(-1),
            host_rss_bytes = rss, host_hwm_bytes = hwm, live_heap_bytes = live_heap,
            h2d_bytes = Int64(0), h2d_time_s = 0.0, h2d_gbps = 0.0,
            d2h_bytes = Int64(0), d2h_time_s = 0.0, d2h_gbps = 0.0,
        )
        if event === :oom
            @error "MEMLOG OOM" phase iter site host_rss_bytes = rss host_hwm_bytes = hwm live_heap_bytes = live_heap host_env_drop_mode = host_env_lru.mode host_env_resident_bytes = host_env_lru.resident_bytes host_env_phase_evictions = host_env_lru.phase_evictions host_env_phase_released_bytes = host_env_lru.phase_released_bytes host_env_phase_drop_time_s = phase_drop_time_s envdir_fstype = envdir_fs envdir_fs_subtype = envdir_sub err = typeof(err) _group = :mpskit_memlog
        else
            @info "MEMLOG" phase iter site host_rss_bytes = rss host_hwm_bytes = hwm live_heap_bytes = live_heap host_env_drop_mode = host_env_lru.mode host_env_resident_bytes = host_env_lru.resident_bytes host_env_phase_evictions = host_env_lru.phase_evictions host_env_phase_released_bytes = host_env_lru.phase_released_bytes host_env_phase_drop_time_s = phase_drop_time_s envdir_fstype = envdir_fs envdir_fs_subtype = envdir_sub _group = :mpskit_memlog
        end
        path = Defaults.memlog_path()
        if path !== nothing
            _append_memlog_json(
                path, (
                    :timestamp => ts,
                    :event => event,
                    :phase => phase,
                    :iter => iter,
                    :site => site,
                    :device => :cpu,
                    :v_bytes => v_bytes,
                    :host_rss_bytes => rss,
                    :host_hwm_bytes => hwm,
                    :live_heap_bytes => live_heap,
                    :host_env_drop_mode => host_env_lru.mode,
                    :host_env_resident_bytes => host_env_lru.resident_bytes,
                    :host_env_resident_slots => host_env_lru.resident_slots,
                    :host_env_phase_evictions => host_env_lru.phase_evictions,
                    :host_env_phase_pageouts => host_env_lru.phase_pageouts,
                    :host_env_phase_msyncs => host_env_lru.phase_msyncs,
                    :host_env_phase_evicted_bytes => host_env_lru.phase_evicted_bytes,
                    :host_env_phase_released_bytes => host_env_lru.phase_released_bytes,
                    :host_env_phase_drop_time_s => phase_drop_time_s,
                    :host_env_drop_time_s => total_drop_time_s,
                    :envdir_fstype => envdir_fs,
                    :envdir_fs_subtype => envdir_sub,
                )
            )
        end
    end
    if _should_emit_host_breakdown(event, phase)
        _emit_host_breakdown_event(phase, iter, site, is_dev, rss, hwm, live_heap, host_env_lru, ts)
    end
    return nothing
end

struct _PhaseState
    phase::Symbol
    iter::Int
    site::Int
    v_bytes::Int64
    is_dev::Bool
    gpu_on::Bool
    prev_had_depth::Bool
    prev_depth::Int
    has_stage::Bool
    h2d_bytes::Int64
    h2d_ns::Int64
    h2d_direct_bytes::Int64
    d2h_bytes::Int64
    d2h_ns::Int64
    d2h_direct_bytes::Int64
end

@inline function _phase_restore_depth(st::_PhaseState)::Nothing
    tls = current_task().storage
    if tls !== nothing
        if st.prev_had_depth
            tls[:mpskit_memlog_depth] = st.prev_depth
        else
            delete!(tls, :mpskit_memlog_depth)
        end
    end
    return nothing
end

@inline function _phase_stage_start(st::_PhaseState)
    st.has_stage || return nothing
    return (;
        h2d_bytes = st.h2d_bytes, h2d_ns = st.h2d_ns, h2d_direct_bytes = st.h2d_direct_bytes,
        d2h_bytes = st.d2h_bytes, d2h_ns = st.d2h_ns, d2h_direct_bytes = st.d2h_direct_bytes,
    )
end

@noinline function _phase_enter(
        phase::Symbol, iter::Int, site::Int, is_dev::Bool, v_bytes::Int64,
    )::_PhaseState
    tls = current_task().storage
    prev_had = tls !== nothing && haskey(tls, :mpskit_memlog_depth)
    prev_depth = prev_had ? (tls[:mpskit_memlog_depth]::Int) : 0
    gpu_on = is_dev && _gpu_memlog_available()
    stage_start = gpu_on ? _gpu_memlog_stage_stats() : nothing
    if gpu_on
        _gpu_memlog_reset_hwm!()
        prev_depth == 0 && _gpu_memlog_clear_oom_snapshot!()
    end
    task_local_storage(:mpskit_memlog_depth, prev_depth + 1)
    if stage_start === nothing
        return _PhaseState(
            phase, iter, site, v_bytes, is_dev, gpu_on, prev_had, prev_depth,
            false, Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        )
    end
    return _PhaseState(
        phase, iter, site, v_bytes, is_dev, gpu_on, prev_had, prev_depth,
        true,
        Int64(stage_start.h2d_bytes), Int64(stage_start.h2d_ns), Int64(stage_start.h2d_direct_bytes),
        Int64(stage_start.d2h_bytes), Int64(stage_start.d2h_ns), Int64(stage_start.d2h_direct_bytes),
    )
end

@noinline function _phase_catch(st::_PhaseState, err, bt)::Nothing
    _phase_restore_depth(st)
    if _is_oom_error(err)
        _emit_memlog_event(
            :oom, st.phase, st.iter, st.site, st.v_bytes, st.is_dev,
            err, bt, _phase_stage_start(st),
        )
    end
    return nothing
end

@noinline function _phase_exit(st::_PhaseState)::Nothing
    _phase_restore_depth(st)
    st.gpu_on && st.prev_depth == 0 && _gpu_memlog_clear_oom_snapshot!()
    _emit_memlog_event(
        :phase_end, st.phase, st.iter, st.site, st.v_bytes, st.is_dev,
        nothing, nothing, _phase_stage_start(st),
    )
    return nothing
end

function _with_memlog_active(
        f::F, phase::Symbol, iter::Int, v_bytes::Int64, is_dev::Bool, site::Int,
    ) where {F}
    st = _phase_enter(phase, iter, site, is_dev, v_bytes)
    local res
    try
        res = f()
    catch err
        _phase_catch(st, err, catch_backtrace())
        rethrow()
    end
    _phase_exit(st)
    return res
end

"""
    _with_memlog(f, phase::Symbol; iter = -1, v_bytes = 0, is_dev = false, site = -1)

Execute `f()`. When `MPSKIT_MEMLOG` is disabled (default), executes `f()` directly with zero
overhead (no allocations, no CUDA syncs, no try/catch). When enabled, resets the CUDA pool
high-water mark before `f()` on device phases, logs pool high-water / current / free / host
RSS / live heap at phase end (and appends JSON lines if `MPSKIT_MEMLOG=<path>`), and catches
`OutOfGPUMemoryError` to log the failing phase and last high-water stats before rethrowing.
"""
@inline function _with_memlog(
        f::F, phase::Symbol;
        iter::Int = -1, v_bytes::Int64 = Int64(0), is_dev::Bool = false, site::Int = -1,
    ) where {F}
    Defaults.memlog_enabled() || return f()
    return _with_memlog_active(f, phase, iter, v_bytes, is_dev, site)
end

"""
    with_phase(f, phase::Symbol; iter = -1, site = -1, state = nothing, envs = nothing, is_dev = nothing, v_bytes = nothing)

Observer hook wrapping a solver/algorithm phase `phase`. Zero-cost pass-through to `f()` when
`Defaults.memlog_enabled()` is `false` (neither `is_dev` nor `v_bytes` is evaluated).
"""
@inline function with_phase(
        f::F, phase::Symbol;
        iter::Int = -1, site::Int = -1, state = nothing, envs = nothing,
        is_dev::Union{Nothing, Bool} = nothing, v_bytes::Union{Nothing, Integer} = nothing,
    ) where {F}
    Defaults.memlog_enabled() || return f()
    dev = is_dev === nothing ? (state === nothing ? false : MPSKit._is_device_storage(MPSKit.TensorKit.storagetype(state))) : is_dev
    vb = v_bytes === nothing ? (state === nothing ? Int64(0) : _memlog_v_bytes(envs, state)) : Int64(v_bytes)
    return _with_memlog_active(f, phase, iter, vb, dev, site)
end

"""
    @phase phase [iter=...] [site=...] [state=...] [envs=...] [is_dev=...] [v_bytes=...] expr

Zero-closure observer hook for solver phases. When `Defaults.memlog_enabled()` is `false`,
executes `expr` inline with zero allocations, no `try/catch`, no closure capture, and without
evaluating metadata arguments (`state`, `envs`, `is_dev`, `v_bytes`).
"""
macro phase(phase, args...)
    isempty(args) && throw(ArgumentError("@phase expects a phase symbol and a body expression"))
    body = args[end]
    iter_expr = :(-1)
    site_expr = :(-1)
    state_expr = nothing
    envs_expr = nothing
    is_dev_expr = nothing
    v_bytes_expr = nothing
    for ex in args[1:(end - 1)]
        (ex isa Expr && ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol) ||
            throw(ArgumentError("@phase keyword arguments must have `key = val` form, got $(repr(ex))"))
        k = ex.args[1]::Symbol
        v = ex.args[2]
        if k === :iter
            iter_expr = v
        elseif k === :site
            site_expr = v
        elseif k === :state
            state_expr = v
        elseif k === :envs
            envs_expr = v
        elseif k === :is_dev
            is_dev_expr = v
        elseif k === :v_bytes
            v_bytes_expr = v
        else
            throw(ArgumentError("unknown @phase keyword $(repr(k))"))
        end
    end
    dev_calc = if is_dev_expr !== nothing
        :(Bool($(esc(is_dev_expr))))
    elseif state_expr !== nothing
        :($(GlobalRef(MPSKit, :_is_device_storage))($(GlobalRef(MPSKit.TensorKit, :storagetype))($(esc(state_expr)))))
    else
        false
    end
    vb_calc = if v_bytes_expr !== nothing
        :(Int64($(esc(v_bytes_expr))))
    elseif state_expr !== nothing
        :($(GlobalRef(@__MODULE__, :_memlog_v_bytes))($(envs_expr === nothing ? :nothing : esc(envs_expr)), $(esc(state_expr))))
    else
        :(Int64(0))
    end
    @gensym st res err
    return quote
        if !$(GlobalRef(Defaults, :memlog_enabled))()
            $(esc(body))
        else
            $st = $(GlobalRef(@__MODULE__, :_phase_enter))(
                $(esc(phase)), Int($(esc(iter_expr))), Int($(esc(site_expr))),
                $dev_calc, $vb_calc,
            )
            local $res
            try
                $res = $(esc(body))
            catch $err
                $(GlobalRef(@__MODULE__, :_phase_catch))($st, $err, catch_backtrace())
                rethrow()
            end
            $(GlobalRef(@__MODULE__, :_phase_exit))($st)
            $res
        end
    end
end

@noinline function _emit_tier_decision(category::Symbol, key, msg::AbstractString, fields::NamedTuple)
    _should_log_decision(category, key) || return nothing
    memlog_on = Defaults.memlog_enabled()
    grp = memlog_on ? :mpskit_memlog : :mpskit_tier
    logger = Base.CoreLogging.current_logger()
    if Base.CoreLogging.min_enabled_level(logger) <= Base.CoreLogging.Info &&
            Base.CoreLogging.shouldlog(logger, Base.CoreLogging.Info, @__MODULE__, grp, key)
        Base.CoreLogging.handle_message(
            logger, Base.CoreLogging.Info, msg, @__MODULE__, grp, key, @__FILE__, @__LINE__;
            fields...,
        )
    end
    if memlog_on
        path = Defaults.memlog_path()
        if path !== nothing
            pairs = Any[:timestamp => Base.time(), :event => :decision, :category => category]
            for (k, v) in Base.pairs(fields)
                push!(pairs, k => v)
            end
            _append_memlog_json(path, pairs)
        end
    end
    return nothing
end

@inline function _log_tier_decision(category::Symbol, key, msg::AbstractString; kwargs...)
    _tier_log_enabled() || return nothing
    return _emit_tier_decision(category, key, msg, values(kwargs))
end
