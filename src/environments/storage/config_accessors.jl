function _disk_available_bytes(dir::AbstractString)::UInt64
    p = abspath(String(dir))
    while !ispath(p)
        parent = dirname(p)
        parent == p && break
        p = parent
    end
    return try
        UInt64(Base.Filesystem.diskstat(p).available)
    catch
        typemax(UInt64)
    end
end
"""
    _host_env_disk_default() -> Bool

Whether [`HostEnvStorage()`](@ref) defaults to `disk = true` (backing host slots with
[`DiskStorage`](@ref) in [`Defaults.envdir()`](@ref MPSKit.Defaults.envdir) instead of
[`MemoryStorage`](@ref)).

Controlled by `MPSKIT_HOST_ENV_DISK` and `MPSKIT_ENV_STORAGE` (`Defaults.environment_storage_kind()`):
- `"auto"` or unset / empty (default): `false` whenever `MPSKIT_ENV_STORAGE=memory` (or the
  `"env_storage"` preference is `:memory`); otherwise `true` whenever `Defaults.envdir_configured()`
  is true (`MPSKIT_ENV_DIR` or `"envdir"` LocalPreference) and `Defaults.envdir_fstype()` is not
  `:tmpfs` (and `REFCOUNTED_MMAP` is supported), and `false` otherwise. Note: an unconfigured
  `tempdir()` stays `disk = false` for `HostEnvStorage()` by default, while Krylov basis
  auto-tiering can still engage a `:local` `tempdir()` under host-RAM pressure.
- `"1"` / `"true"` / `"yes"` / `"on"`: always `true` (using `Defaults.envdir()`); warns once if
  `MPSKIT_ENV_STORAGE=memory` is also active.
- `"0"` / `"false"` / `"no"` / `"off"`: always `false` (memory-backed, even if `MPSKIT_ENV_DIR`
  is set).
- Any other non-empty value throws an `ArgumentError`.
"""
function _host_env_disk_default()::Bool
    ov = Defaults._current_config_override(:host_env_disk)
    if ov !== nothing
        mode = ov::Symbol
        if mode === :auto
            Defaults.environment_storage_kind() === :memory && return false
            return REFCOUNTED_MMAP && Defaults.envdir_configured() &&
                Defaults.envdir_fstype() !== :tmpfs
        elseif mode === :on
            if Defaults.environment_storage_kind() === :memory
                @warn "Conflicting environment storage settings: `MPSKIT_ENV_STORAGE=memory` (or `env_storage=:memory` preference) is active, but `with_config(host_env_disk=:on)` explicitly requests disk-backed `HostEnvStorage`. Honoring explicit `host_env_disk` (`disk = true`)." _id = :mpskit_host_env_disk_storage_conflict maxlog = 1
            end
            return true
        else
            return false
        end
    end
    env = get(ENV, "MPSKIT_HOST_ENV_DISK", "")
    val = lowercase(strip(env))
    if isempty(env) || val == "auto"
        Defaults.environment_storage_kind() === :memory && return false
        return REFCOUNTED_MMAP && Defaults.envdir_configured() &&
            Defaults.envdir_fstype() !== :tmpfs
    end
    if val in ("1", "true", "yes", "on")
        if Defaults.environment_storage_kind() === :memory
            @warn "Conflicting environment storage settings: `MPSKIT_ENV_STORAGE=memory` (or `env_storage=:memory` preference) is active, but `MPSKIT_HOST_ENV_DISK=$(repr(env))` explicitly requests disk-backed `HostEnvStorage`. Honoring explicit `MPSKIT_HOST_ENV_DISK` (`disk = true`); unset `MPSKIT_HOST_ENV_DISK` or set it to `0`/`auto` to keep `HostEnvStorage` in memory." _id = :mpskit_host_env_disk_storage_conflict maxlog = 1
        end
        return true
    end
    val in ("0", "false", "no", "off") && return false
    throw(
        ArgumentError(
            "invalid `MPSKIT_HOST_ENV_DISK` value $(repr(env)), expected \"auto\" or one of \"true\", \"false\", \"1\", \"0\", \"yes\", \"no\", \"on\", \"off\""
        )
    )
end

"""
    default_tmpdir_path() -> String

Public alias for [`Defaults.envdir`](@ref MPSKit.Defaults.envdir). Returns the directory used
for memory-mapped environment and Krylov basis scratch files.

Precedence: `MPSKIT_ENV_DIR` env var > `"envdir"` LocalPreference > `tempdir()` (on SLURM
clusters, `TMPDIR` typically points to node-local scratch).
"""
default_tmpdir_path()::String = Defaults.envdir()

"""
    set_default_tmpdir_path!(dir::AbstractString)

Public alias for [`Defaults.set_envdir!`](@ref MPSKit.Defaults.set_envdir!). Persistently sets
the default scratch directory for memory-mapped environments and Krylov bases in
`LocalPreferences.toml`. Pass `""` to reset to `tempdir()` (on SLURM clusters, `TMPDIR` usually
points to node-local scratch).
"""
set_default_tmpdir_path!(dir::AbstractString) = Defaults.set_envdir!(dir)

const _HOST_ENV_DEFAULT_RESIDENT_FRACTION = 0.5
const _HOST_ENV_MSYNC_CGROUP_FRACTION = 0.90
const _HOST_ENV_NETWORK_DROP_CGROUP_FRACTION = 0.95

# Optional test overrides (negative / `nothing` disables the override).
const _HOST_ENV_MEMORY_LIMIT_OVERRIDE = Ref{Int64}(-1)
const _HOST_ENV_MEMORY_USAGE_OVERRIDE = Ref{Int64}(-1)
const _HOST_ENV_BUDGET_OVERRIDE = Ref{Int64}(-1)
const _HOST_ENV_CGROUP_LIMIT_OVERRIDE = Ref{Int64}(-1)
const _HOST_ENV_CGROUP_USAGE_OVERRIDE = Ref{Int64}(-1)

"""
    _host_env_drop_pages_mode() -> Symbol

How host pages of disk-backed (`MmapStorage`) environment tensors are managed for
`HostEnvStorage`, controlled by `MPSKIT_HOST_ENV_DROP_PAGES`:
- `"auto"` (default): LRU-tracked, budgeted eviction with `MADV_DONTNEED` (no synchronous `msync`
  in the hot path; `MADV_PAGEOUT` only if still over budget; `msync(MS_SYNC)` only when cgroup
  usage exceeds 90% of `memory.max`). Reads never drop hot slots.
- `"sync"`: legacy per-access `msync(MS_SYNC)` + `madvise(MADV_PAGEOUT)` + `madvise(MADV_DONTNEED)`.
- `"async"`: per-access `msync(MS_ASYNC)` + `madvise(MADV_DONTNEED)`.
- `"off"` / `"0"` / `"false"` / `"no"`: never release pages.
"""
const _CACHE_HOST_ENV_DROP_PAGES = Defaults._CachedConfig{Symbol}(:auto)

@inline function _host_env_drop_pages_mode()::Symbol
    ov = Defaults._current_config_override(:host_env_drop_pages)
    ov !== nothing && return ov::Symbol
    return Defaults._get_cached_config(_CACHE_HOST_ENV_DROP_PAGES) do
        raw = lowercase(strip(get(ENV, "MPSKIT_HOST_ENV_DROP_PAGES", "")))
        (isempty(raw) || raw == "auto") && return :auto
        raw in ("sync", "1", "true", "yes", "on") && return :sync
        raw == "async" && return :async
        raw in ("off", "0", "false", "no") && return :off
        throw(
            ArgumentError(
                "invalid `MPSKIT_HOST_ENV_DROP_PAGES` value $(repr(raw)), expected \"auto\", \"sync\", \"async\" or \"off\""
            )
        )
    end
end

"""
    _host_env_resident_fraction() -> Float64

Fraction of host memory limit (`Defaults._host_memory_limit_bytes()`, minus pinned staging buffers)
allocated as the resident page-cache budget for `HostEnvStorage` disk-backed slots under
`MPSKIT_HOST_ENV_DROP_PAGES=auto`. Controlled by `MPSKIT_HOST_ENV_RESIDENT_FRACTION` (default `0.5`).
"""
const _CACHE_HOST_ENV_RESIDENT_FRAC = Defaults._CachedConfig{Float64}(_HOST_ENV_DEFAULT_RESIDENT_FRACTION)

@inline function _host_env_resident_fraction()::Float64
    ov = Defaults._current_config_override(:host_env_resident_fraction)
    if ov !== nothing
        val = Defaults._parse_float_override(ov, "with_config(host_env_resident_fraction)")
        if !isfinite(val) || val < 0.0 || val > 1.0
            throw(
                ArgumentError(
                    "invalid `host_env_resident_fraction` value $(repr(ov)), expected Float64 in [0.0, 1.0]"
                )
            )
        end
        return val
    end
    return Defaults._get_cached_config(_CACHE_HOST_ENV_RESIDENT_FRAC) do
        raw = strip(get(ENV, "MPSKIT_HOST_ENV_RESIDENT_FRACTION", ""))
        isempty(raw) && return _HOST_ENV_DEFAULT_RESIDENT_FRACTION
        val = tryparse(Float64, raw)
        if val === nothing || !isfinite(val) || val < 0.0 || val > 1.0
            throw(
                ArgumentError(
                    "invalid `MPSKIT_HOST_ENV_RESIDENT_FRACTION` value $(repr(raw)), expected Float64 in [0.0, 1.0]"
                )
            )
        end
        return val
    end
end

@inline function _host_env_memory_limit_bytes()::Int64
    ov = _HOST_ENV_MEMORY_LIMIT_OVERRIDE[]
    ov >= 0 && return ov
    return Defaults._host_memory_limit_bytes()
end

@inline function _host_env_memory_usage_bytes()::Int64
    ov = _HOST_ENV_MEMORY_USAGE_OVERRIDE[]
    ov >= 0 && return ov
    # Use cgroup `memory.current` only when an actual cgroup limit applies (otherwise the root
    # `/sys/fs/cgroup/memory.current` counts unrelated system processes and would falsely exceed
    # this process's budget). Fall back to process `VmRSS` when there is no enclosing cgroup limit.
    if Defaults._cgroup_memory_limit_bytes() !== nothing
        cg = Defaults._cgroup_memory_usage_bytes()
        cg !== nothing && return cg
    end
    return Defaults._self_rss_bytes()
end

function _host_env_resident_budget_bytes(pinned_bytes::Integer = 0)::Int64
    ov = _HOST_ENV_BUDGET_OVERRIDE[]
    ov >= 0 && return ov
    limit = _host_env_memory_limit_bytes()
    frac = _host_env_resident_fraction()
    raw_budget = floor(Int64, frac * Float64(limit))
    return max(Int64(0), raw_budget - Int64(max(pinned_bytes, 0)))
end

function _host_env_pinned_total_bytes()::Int64
    hook = _HOST_ENV_PINNED_BYTES_HOOK[]
    hook === nothing && return Int64(0)
    return try
        Int64(hook())
    catch
        Int64(0)
    end
end

data_bytes(t::TensorMap) = sizeof(t.data)
data_bytes(t::AbstractBlockTensorMap) = sum(data_bytes, _stored_blocks(t); init = 0)
data_bytes(t) = 0

# Per-environment storage diagnostic logging (E15): emits once per environment construction
# when `MPSKIT_MEMLOG` is enabled, `MPSKIT_VERBOSITY >= 2`, or the enclosing algorithm's
# verbosity hint is `>= 2`. Zero-overhead fast path otherwise.
@inline function _env_storage_log_enabled()::Bool
    Defaults.memlog_enabled() && return true
    Defaults._memory_log_verbosity() >= 2 && return true
    tls = current_task().storage
    if tls !== nothing && haskey(tls, :mpskit_verbosity)
        return (tls[:mpskit_verbosity]::Int) >= 2
    end
    return false
end

const _ENV_EAGER_FREE_PREFERENCE = Ref{Union{Nothing, Bool}}(nothing)

"""
    _env_eager_free() -> Bool

Whether device-backed [`MemoryStorage`](@ref) eagerly frees (or overwrites in place) replaced
environment slot tensors in `setslot!`/`update_slot!`. Defaults to `true` on device storage
(irrelevant on CPU, which never frees). Controlled by the `MPSKIT_ENV_EAGER_FREE` environment
variable (takes precedence) or the `"env_eager_free"` preference.
"""
const _CACHE_ENV_EAGER_FREE = Defaults._CachedConfig{Int8}(Int8(-1))

@inline function _env_eager_free()::Bool
    ov = Defaults._current_config_override(:env_eager_free)
    ov !== nothing && return ov::Bool
    env = Defaults._get_cached_config(_CACHE_ENV_EAGER_FREE) do
        raw = get(ENV, "MPSKIT_ENV_EAGER_FREE", "")
        isempty(raw) && return Int8(-1)
        return Defaults._parse_bool_setting(raw, "`MPSKIT_ENV_EAGER_FREE`") ? Int8(1) : Int8(0)
    end
    env >= Int8(0) && return env != Int8(0)
    return Defaults.cached_preference(_ENV_EAGER_FREE_PREFERENCE, "env_eager_free", true)
end

