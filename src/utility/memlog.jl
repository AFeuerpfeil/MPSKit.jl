# Opt-in per-phase memory high-water logging (E11) and once-per-solve tier logging (E3).
# Zero-allocation fast path when `Defaults.memlog_enabled()` is false.

using Base.Libc: Libdl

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

# GPU hooks (delegated to `MPSKitCUDAExt` via `Base.get_extension` to avoid zero-arg method overwrites)
@inline function _gpu_memlog_available()::Bool
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    return !isnothing(ext) && ext._gpu_memlog_available()
end
@inline function _gpu_memlog_reset_hwm!()::Nothing
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    isnothing(ext) || ext._gpu_memlog_reset_hwm!()
    return nothing
end
@inline function _gpu_memlog_snapshot()
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    return isnothing(ext) ? nothing : ext._gpu_memlog_snapshot()
end
@inline function _gpu_memlog_clear_oom_snapshot!()::Nothing
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    isnothing(ext) || ext._gpu_memlog_clear_oom_snapshot!()
    return nothing
end
@inline function _gpu_memlog_take_oom_snapshot!(err)
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    return isnothing(ext) ? nothing : ext._gpu_memlog_take_oom_snapshot!(err)
end
@inline function _gpu_memlog_stage_stats()
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    return isnothing(ext) ? nothing : ext._gpu_memlog_stage_stats()
end
@inline function _gpu_memlog_host_breakdown()
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    return isnothing(ext) ? nothing : ext._gpu_memlog_host_breakdown()
end
@inline _is_oom_error(err)::Bool = false
@inline _oom_requested_bytes(err)::Int64 = Int64(-1)

# Extract the innermost non-memlog MPSKit/MPSKitCUDAExt frame from a raw backtrace.
function _memlog_innermost_callsite(bt)::String
    isnothing(bt) && return ""
    try
        for ip in bt
            for sf in Base.StackTraces.lookup(ip)
                file = String(sf.file)
                (endswith(file, "memlog.jl") || endswith(file, "mpskit_memlog.jl")) && continue
                linfo = sf.linfo
                modname = if linfo isa Core.MethodInstance && linfo.def isa Method
                    String(nameof(linfo.def.module))
                elseif linfo isa Core.CodeInfo
                    ""
                else
                    ""
                end
                if modname == "MPSKit" || modname == "MPSKitCUDAExt" || occursin("MPSKit", file)
                    return "$(sf.func) at $(basename(file)):$(sf.line)"
                end
            end
        end
    catch
    end
    return ""
end

@inline function _effective_verbosity()::Int
    tls = current_task().storage
    tls === nothing && return Defaults.verbosity
    return get(tls, :mpskit_verbosity, Defaults.verbosity)::Int
end

@inline function _with_verbosity_hint(f::F, verbosity::Integer) where {F}
    return task_local_storage(f, :mpskit_verbosity, Int(verbosity))
end

@inline function _tier_log_enabled()::Bool
    return Defaults.memlog_enabled() || _effective_verbosity() >= 2
end

function _with_decision_log_scope(f::F) where {F}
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

# Read Linux VmRSS / VmHWM from /proc/self/status (bytes); falls back to Sys.maxrss().
function _read_proc_status_bytes()::Tuple{Int64, Int64}
    rss, hwm = if isfile("/proc/self/status")
        try
            open("/proc/self/status", "r") do io
                r = Int64(0)
                h = Int64(0)
                for line in eachline(io)
                    if startswith(line, "VmRSS:")
                        parts = split(line)
                        if length(parts) >= 2
                            v = tryparse(Int64, parts[2])
                            v !== nothing && (r = v * Int64(1024))
                        end
                    elseif startswith(line, "VmHWM:")
                        parts = split(line)
                        if length(parts) >= 2
                            v = tryparse(Int64, parts[2])
                            v !== nothing && (h = v * Int64(1024))
                        end
                    end
                    (r > 0 && h > 0) && break
                end
                return (r, h)
            end
        catch
            (Int64(0), Int64(0))
        end
    else
        (Int64(0), Int64(0))
    end
    if hwm == 0
        hwm = try
            Int64(Sys.maxrss())
        catch
            Int64(0)
        end
    end
    return rss, hwm
end

# Best-effort Linux anonymous vs file RSS from `/proc/self/smaps_rollup` and glibc `mallinfo2`
# (never uses slow `Base.summarysize`; < 0.2 ms, only called when MEMLOG is enabled).
const _MALLINFO2_SYM = Ref{Ptr{Cvoid}}(Ptr{Cvoid}(-1))

function _read_glibc_mallinfo2()
    @static if Sys.islinux()
        ptr = _MALLINFO2_SYM[]
        if ptr == Ptr{Cvoid}(-1)
            ptr = try
                h = Libdl.dlopen_e("libc.so.6")
                h == C_NULL ? C_NULL : Libdl.dlsym_e(h, :mallinfo2)
            catch
                C_NULL
            end
            _MALLINFO2_SYM[] = ptr
        end
        ptr == C_NULL && return (; allocated_bytes = Int64(0), free_arena_bytes = Int64(0), mmap_bytes = Int64(0))
        return try
            # glibc struct mallinfo2 has 10 Csize_t fields:
            # (arena, ordblks, smblks, hblks, hblkhd, usmblks, fsmblks, uordblks, fordblks, keepcost)
            mi = ccall(ptr, NTuple{10, Csize_t}, ())
            (; allocated_bytes = Int64(mi[8]), free_arena_bytes = Int64(mi[9]), mmap_bytes = Int64(mi[5]))
        catch
            (; allocated_bytes = Int64(0), free_arena_bytes = Int64(0), mmap_bytes = Int64(0))
        end
    else
        return (; allocated_bytes = Int64(0), free_arena_bytes = Int64(0), mmap_bytes = Int64(0))
    end
end

function _read_proc_smaps_anon_bytes()::Int64
    @static if Sys.islinux()
        isfile("/proc/self/smaps_rollup") || return Int64(0)
        return try
            open("/proc/self/smaps_rollup", "r") do io
                for line in eachline(io)
                    if startswith(line, "Anonymous:")
                        parts = split(line)
                        if length(parts) >= 2
                            v = tryparse(Int64, parts[2])
                            v !== nothing && return v * Int64(1024)
                        end
                    end
                end
                return Int64(0)
            end
        catch
            Int64(0)
        end
    else
        return Int64(0)
    end
end

function _mmap_registry_total_bytes()::Int64
    _MMAP_REGISTRY_COUNT[] > 0 || return Int64(0)
    total = Int64(0)
    lock(_MMAP_REGISTRY_LOCK)
    try
        for e in _MMAP_REGISTRY_SORTED
            total += Int64(e.len)
        end
    finally
        unlock(_MMAP_REGISTRY_LOCK)
    end
    return total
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
    prepared_op_host_bytes = _tracked_prepared_host_op_bytes()
    buffer_allocator_bytes = _tracked_host_buffer_allocator_bytes()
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

function _json_escape(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif UInt32(c) < 0x20
            print(io, "\\u", lpad(string(UInt32(c); base = 16), 4, '0'))
        else
            print(io, c)
        end
    end
    print(io, '"')
    return nothing
end

function _json_write_val(io::IO, v)
    if v === nothing || v === missing
        print(io, "null")
    elseif v isa Bool
        print(io, v ? "true" : "false")
    elseif v isa Integer
        print(io, v)
    elseif v isa AbstractFloat
        if isfinite(v)
            print(io, v)
        else
            print(io, "null")
        end
    elseif v isa Symbol
        _json_escape(io, String(v))
    elseif v isa AbstractString
        _json_escape(io, v)
    else
        _json_escape(io, string(v))
    end
    return nothing
end

function _append_memlog_json(path::AbstractString, pairs)
    buf = IOBuffer()
    print(buf, '{')
    first_item = true
    for (k, v) in pairs
        first_item || print(buf, ',')
        first_item = false
        _json_escape(buf, String(k))
        print(buf, ':')
        _json_write_val(buf, v)
    end
    print(buf, "}\n")
    line = String(take!(buf))
    @lock _MEMLOG_LOCK begin
        dir = dirname(path)
        if !isempty(dir) && !isdir(dir)
            mkpath(dir)
        end
        open(path, "a") do io
            write(io, line)
            flush(io)
        end
    end
    return nothing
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
    ts = Base.time()
    host_env_lru = _host_env_lru_stats(; reset_phase = true)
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

function _with_memlog_active(
        f::F, phase::Symbol, iter::Int, v_bytes::Int64, is_dev::Bool, site::Int,
    ) where {F}
    tls = current_task().storage
    depth = tls === nothing ? 0 : get(tls, :mpskit_memlog_depth, 0)::Int
    gpu_on = is_dev && _gpu_memlog_available()
    stage_start = gpu_on ? _gpu_memlog_stage_stats() : nothing
    if gpu_on
        _gpu_memlog_reset_hwm!()
        depth == 0 && _gpu_memlog_clear_oom_snapshot!()
    end
    res = task_local_storage(:mpskit_memlog_depth, depth + 1) do
        try
            f()
        catch err
            if _is_oom_error(err)
                _emit_memlog_event(:oom, phase, iter, site, v_bytes, is_dev, err, catch_backtrace(), stage_start)
            end
            rethrow()
        end
    end
    gpu_on && depth == 0 && _gpu_memlog_clear_oom_snapshot!()
    _emit_memlog_event(:phase_end, phase, iter, site, v_bytes, is_dev, nothing, nothing, stage_start)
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
