function warn_scratch_failure(dir, err)
    @warn "could not create a scratch file in $(repr(dir)) for the environments (`MPSKIT_ENV_DIR`), keeping them in memory" exception = err _id = (:mpskit_scratch_failure, String(dir)) maxlog = 1
    return nothing
end

function warn_compact_skipped(dir, required::Integer, available::Integer, err = nothing)
    if isnothing(err)
        @warn "skipping environment compaction in $(repr(dir)): need $(Base.format_bytes(required)) but only $(Base.format_bytes(available)) available; keeping existing tensors intact" _id = (:mpskit_compact_enospc, String(dir)) maxlog = 1
    else
        @warn "skipping environment compaction in $(repr(dir)): could not create a new scratch file ($(Base.format_bytes(required)) needed); keeping existing tensors intact" exception = err _id = (:mpskit_compact_failed, String(dir)) maxlog = 1
    end
    return nothing
end
function _warn_network_drop_once(dir::AbstractString)::Nothing
    sub = Defaults.envdir_fs_subtype(dir)
    fs_desc = isempty(sub) ? "network/FUSE" : "network/FUSE ($sub)"
    cg_p = _host_env_cgroup_pressure()
    pct_str = if cg_p !== nothing && cg_p[2] > 0
        " ($(Base.format_bytes(cg_p[1])) / $(Base.format_bytes(cg_p[2])), $(round(100.0 * cg_p[1] / cg_p[2]; digits = 1))%)"
    else
        ""
    end
    @warn "HostEnvStorage is dropping mmap pages (`MADV_DONTNEED`) on a $fs_desc filesystem $(repr(String(dir))) because cgroup memory usage$pct_str exceeds $(round(Int, 100 * _HOST_ENV_NETWORK_DROP_CGROUP_FRACTION))% of its hard limit; page re-faults on network/FUSE storage will be slow. Point `MPSKIT_ENV_DIR` to a node-local disk or set `MPSKIT_ENV_STORAGE=memory`." _id = :mpskit_host_env_network_drop maxlog = 1
    return nothing
end

@noinline function _emit_env_storage_log(env_kind::Symbol, storage::EnvironmentStorage)::Nothing
    memlog_on = Defaults.memlog_enabled()
    grp = memlog_on ? :mpskit_memlog : :mpskit_tier
    is_host = storage isa HostEnvStorage
    backing = is_host ? storage.backing : storage
    is_disk = backing isa DiskStorage
    kind = is_host ? (is_disk ? :host_disk : :host_memory) : (is_disk ? :disk : :memory)
    dir = is_disk ? backing.dir : nothing
    fstype = is_disk ? Defaults.envdir_fstype(backing.dir) : :memory
    fs_subtype = is_disk ? Defaults.envdir_fs_subtype(backing.dir) : ""
    drop_mode = (is_host && is_disk) ? _host_env_drop_pages_mode() : :none
    fields = (;
        env_kind,
        storage = kind,
        storage_type = string(typeof(storage)),
        disk = is_disk,
        dir,
        fstype,
        fs_subtype,
        drop_mode,
        env_storage_setting = Defaults.environment_storage_kind(),
    )
    logger = Base.CoreLogging.current_logger()
    log_id = (:mpskit_env_storage, env_kind, kind)
    if Base.CoreLogging.min_enabled_level(logger) <= Base.CoreLogging.Info &&
            Base.CoreLogging.shouldlog(logger, Base.CoreLogging.Info, @__MODULE__, grp, log_id)
        Base.CoreLogging.handle_message(
            logger, Base.CoreLogging.Info, "Environment storage", @__MODULE__, grp,
            log_id, @__FILE__, @__LINE__;
            fields...,
        )
    end
    if memlog_on
        path = Defaults.memlog_path()
        if path !== nothing
            pairs = Any[:timestamp => Base.time(), :event => :env_storage]
            for (k, v) in Base.pairs(fields)
                push!(pairs, k => v)
            end
            _append_memlog_json(path, pairs)
        end
    end
    return nothing
end

@inline function _log_env_storage(env_kind::Symbol, storage::EnvironmentStorage)::Nothing
    _env_storage_log_enabled() || return nothing
    return _emit_env_storage_log(env_kind, storage)
end

