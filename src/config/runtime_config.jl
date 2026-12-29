# Lock-free generation-invalidated runtime configuration cache, unified mode/alias parsers,
# task-local `with_config` overrides (Julia 1.10+ compatible), internal test-hook switch,
# preference caches, and all `Defaults` accessors / setters (C9).

const _CONFIG_LOCK = ReentrantLock()
const _CONFIG_GENERATION = Threads.Atomic{UInt64}(UInt64(1))

# Internal test-hook switch guarding test-only knobs (e.g. `MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES`).
const _TEST_HOOKS_ENABLED = Threads.Atomic{Bool}(false)

@inline _test_hooks_enabled()::Bool = _TEST_HOOKS_ENABLED[]

"""
    _with_test_hooks(f)

Execute `f()` with internal test-only configuration hooks enabled (e.g.
`MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES`). Restores the previous state on exit.
"""
function _with_test_hooks(f::F) where {F}
    prev = Threads.atomic_xchg!(_TEST_HOOKS_ENABLED, true)
    try
        return f()
    finally
        _TEST_HOOKS_ENABLED[] = prev
    end
end

# Task-local / task-inherited overrides via `with_config(f; kwargs...)`.
# On Julia 1.11+, backed by `Base.ScopedValues.ScopedValue` so overrides are automatically
# inherited by spawned tasks (`Threads.@spawn`, `OhMyThreads.tforeach`/`tmap`). On Julia 1.10,
# backed by `task_local_storage` and propagated across MPSKit's own spawn sites via
# `_capture_config` / `_with_inherited_config` / `_spawn_with_config` and the MPSKit
# `tforeach`/`tmap`/`tmap!` wrappers (not threaded loops inside TensorKit/KrylovKit).
# When no `with_config` block is active, runtime accessors execute with zero allocations (~1 ns).
const _ACTIVE_CONFIG_OVERRIDES = Threads.Atomic{Int}(0)
const _CONFIG_OVERRIDES_KEY = :mpskit_config_overrides

@static if isdefined(Base, :ScopedValues)
    # Use `ScopedValue{Any}` rather than `Union{Nothing, Dict{Symbol, Any}}`: on Julia 1.12.7,
    # reading a small-Union `ScopedValue` boxes (16 B/call), whereas `ScopedValue{Any}` is 0 B
    # without needing an `_ACTIVE_CONFIG_OVERRIDES` guard (which would race with spawned tasks
    # that inherit the `ScopedValue` across `with_config` exit).
    const _CONFIG_OVERRIDES_SCOPED = Base.ScopedValues.ScopedValue{Any}(nothing)

    @inline function _current_config_dict()::Union{Nothing, Dict{Symbol, Any}}
        ov = _CONFIG_OVERRIDES_SCOPED[]
        return ov === nothing ? nothing : ov::Dict{Symbol, Any}
    end

    @inline function _install_config_scope(f::F, cfg::Dict{Symbol, Any}) where {F}
        return Base.ScopedValues.with(f, _CONFIG_OVERRIDES_SCOPED => cfg)
    end
else
    @inline function _current_config_dict()::Union{Nothing, Dict{Symbol, Any}}
        _ACTIVE_CONFIG_OVERRIDES[] == 0 && return nothing
        tls = current_task().storage
        tls === nothing && return nothing
        ov = get(tls, _CONFIG_OVERRIDES_KEY, nothing)
        ov === nothing && return nothing
        return ov::Dict{Symbol, Any}
    end

    @inline function _install_config_scope(f::F, cfg::Dict{Symbol, Any}) where {F}
        return task_local_storage(f, _CONFIG_OVERRIDES_KEY, cfg)
    end
end

@inline function _current_config_override(name::Symbol)
    ov = _current_config_dict()
    ov === nothing && return nothing
    return get(ov, name, nothing)
end

@inline function _has_config_override(name::Symbol)::Bool
    ov = _current_config_dict()
    ov === nothing && return false
    return haskey(ov, name)
end

"""
    _capture_config() -> Union{Nothing, Dict{Symbol, Any}}

Capture the active `with_config` override dictionary (if any) from the current task so it can
be re-installed in worker tasks via [`_with_inherited_config`](@ref). Returns `nothing` when no
`with_config` scope is active.
"""
@inline _capture_config()::Union{Nothing, Dict{Symbol, Any}} = _current_config_dict()

@inline _with_inherited_config(f::F, ::Nothing) where {F} = f()
function _with_inherited_config(f::F, cfg::Dict{Symbol, Any}) where {F}
    _current_config_dict() === cfg && return f()
    Threads.atomic_add!(_ACTIVE_CONFIG_OVERRIDES, 1)
    try
        return _install_config_scope(f, cfg)
    finally
        Threads.atomic_sub!(_ACTIVE_CONFIG_OVERRIDES, 1)
    end
end

struct _InheritedConfigFunc{F}
    f::F
    cfg::Dict{Symbol, Any}
end

@inline function (g::_InheritedConfigFunc)()
    _current_config_dict() === g.cfg && return g.f()
    return _with_inherited_config(g.f, g.cfg)
end
@inline function (g::_InheritedConfigFunc)(x)
    _current_config_dict() === g.cfg && return g.f(x)
    return _with_inherited_config(() -> g.f(x), g.cfg)
end
@inline function (g::_InheritedConfigFunc)(args...)
    _current_config_dict() === g.cfg && return g.f(args...)
    return _with_inherited_config(() -> g.f(args...), g.cfg)
end

"""
    _with_inherited_config(f)
    _with_inherited_config(f, cfg)

Capture the current task's `with_config` overrides (1-arg form, returning a wrapped callable)
or execute `f()` with a previously captured override dict `cfg` installed (2-arg form).
"""
@inline function _with_inherited_config(f::F) where {F}
    cfg = _capture_config()
    return cfg === nothing ? f : _InheritedConfigFunc{F}(f, cfg)
end

@noinline function _spawn_with_config_slow(f::F, cfg::Dict{Symbol, Any}) where {F}
    g = _InheritedConfigFunc{F}(f, cfg)
    return Threads.@spawn g()
end

"""
    _spawn_with_config(f) -> Task

Spawn `f()` on a worker task (`Threads.@spawn`), preserving any active `with_config` overrides
across Julia 1.10–1.13. Zero extra overhead when no `with_config` block is active.
"""
@inline function _spawn_with_config(f::F) where {F}
    cfg = _capture_config()
    cfg === nothing && return Threads.@spawn f()
    return _spawn_with_config_slow(f, cfg)
end

"""
    with_config(f; kwargs...)

Execute `f()` with scoped overrides for one or more runtime configuration knobs defined in
[`KNOBS`](@ref) (for example `prepare = :never`, `memlog = true`,
`transfer_blockwise = :off`, `derivative_blockwise = :on`, `krylov_scratch = :off`,
`cpu_buffer_trim = :off`, `cpu_temp_allocator = :manual`, `tk_cache_trim = :off`,
`vumps_tol_schedule = :legacy`, `cuda_graph = true`, `exact_svd_tol = 0.0`,
`krylov_basis_storage = :off`, `env_storage = :memory`, `verbosity = 2`).

Overrides are inherited by child tasks spawned at MPSKit's own spawn sites (including
`OhMyThreads` `tforeach`/`tmap`/`tmap!` wrappers and `Defaults._spawn_with_config` on
Julia 1.10+, and all `Threads.@spawn` tasks on Julia 1.11+ via `Base.ScopedValues`), and are
safely restored on return or exception. On Julia 1.10, `with_config` does not reach threaded
loops inside external dependencies such as TensorKit or KrylovKit.
Compile-time preference knobs (`:buffering`, `:precompile_workload`) cannot be overridden at
runtime and throw an `ArgumentError`.

When no `with_config` block is active, runtime accessors pay zero allocations (~1 ns).
"""
function with_config(f::F; kwargs...) where {F}
    isempty(kwargs) && return f()
    prev = _current_config_dict()
    merged = prev === nothing ? Dict{Symbol, Any}() : copy(prev)
    for (k, v) in kwargs
        spec = knob_spec(k)
        spec === nothing && throw(ArgumentError("unknown MPSKit config knob $(repr(k))"))
        spec.overridable || throw(
            ArgumentError(
                "MPSKit config knob $(repr(k)) is a compile-time preference and cannot be overridden via `with_config`"
            )
        )
        if spec.parser === :mode && !isempty(spec.modes)
            merged[k] = _parse_mode_setting(spec, v, "with_config($k)")
        elseif spec.parser === :bool
            merged[k] = _parse_bool_setting(v, "with_config($k)")
        elseif spec.parser === :memlog
            merged[k] = v isa Bool ? v : _parse_memlog_env(String(v))
        else
            merged[k] = v
        end
    end
    Threads.atomic_add!(_ACTIVE_CONFIG_OVERRIDES, 1)
    try
        return _install_config_scope(f, merged)
    finally
        Threads.atomic_sub!(_ACTIVE_CONFIG_OVERRIDES, 1)
    end
end

mutable struct _ConfigBox{T}
    const gen::UInt64
    const value::T
end

mutable struct _CachedConfig{T}
    @atomic box::_ConfigBox{T}
end

_CachedConfig{T}(initial::T) where {T} = _CachedConfig{T}(_ConfigBox{T}(UInt64(0), initial))

@noinline function _get_cached_config_slow(compute::F, slot::_CachedConfig{T}, cur::UInt64)::T where {F, T}
    val = compute()::T
    @lock _CONFIG_LOCK begin
        if _CONFIG_GENERATION[] === cur
            b = @atomic :acquire slot.box
            b.gen === cur && return b.value
            @atomic :release slot.box = _ConfigBox{T}(cur, val)
        end
    end
    return val
end

@inline function _get_cached_config(compute::F, slot::_CachedConfig{T})::T where {F, T}
    cur = _CONFIG_GENERATION[]
    b = @atomic :acquire slot.box
    b.gen === cur && return b.value
    return _get_cached_config_slow(compute, slot, cur)
end

function _bump_config_generation!()::UInt64
    @lock _CONFIG_LOCK begin
        return Threads.atomic_add!(_CONFIG_GENERATION, UInt64(1)) + UInt64(1)
    end
end

# Track deprecated alias warnings so each (knob, alias) warns at most once.
const _DEPRECATED_MODE_WARNED = Set{Tuple{Symbol, Symbol}}()
const _DEPRECATED_MODE_LOCK = ReentrantLock()

@noinline function _warn_deprecated_mode_alias(name::Symbol, old::Symbol, canonical::Symbol, source::AbstractString)
    key = (name, old)
    already = @lock _DEPRECATED_MODE_LOCK begin
        old_in = key in _DEPRECATED_MODE_WARNED
        old_in || push!(_DEPRECATED_MODE_WARNED, key)
        old_in
    end
    already && return nothing
    @warn "Deprecated value :$old for $source; use :$canonical instead" maxlog = 1 _id = (:mpskit_deprecated_mode, name, old)
    return nothing
end

# Canonical mode parser backed by `KnobSpec.modes` and `KnobSpec.mode_aliases`.
function _parse_mode_setting(spec::KnobSpec, raw, source::AbstractString)::Symbol
    sym = if raw isa Bool
        raw ? Symbol("true") : Symbol("false")
    elseif raw isa Symbol
        raw
    elseif raw isa AbstractString
        Symbol(lowercase(strip(raw)))
    else
        throw(ArgumentError("invalid $source value $(repr(raw)), expected one of $(spec.modes)"))
    end
    sym in spec.modes && return sym
    for (alias, canonical) in spec.mode_aliases
        if sym === alias
            # Only emit deprecation warning for non-boolean spelling drift (e.g. :always -> :on,
            # :on -> :always, :off -> :never), not established numeric/bool synonyms like 1/0/true/false/yes/no.
            if !(alias in (Symbol("1"), Symbol("0"), Symbol("true"), Symbol("false"), :yes, :no))
                _warn_deprecated_mode_alias(spec.name, alias, canonical, source)
            end
            return canonical
        end
    end
    throw(ArgumentError("invalid $source value $(repr(raw)), expected one of $(join((":$m" for m in spec.modes), ", "))"))
end

# Parse an optional non-negative/bounded `Int` env var; warn and return `-1` (sentinel for
# "use fallback default") when malformed or below `min_val`.
function _parse_int_env_warn(key::AbstractString, min_val::Int)::Int
    env = strip(get(ENV, key, ""))
    isempty(env) && return -1
    val = tryparse(Int, env)
    if val === nothing || val < min_val
        @warn "Ignoring invalid $key=$(repr(env)), expected integer >= $min_val; falling back to default"
        return -1
    end
    return val
end

function _parse_bool_setting(raw, source::AbstractString)::Bool
    raw isa Bool && return raw
    if raw isa AbstractString
        val = lowercase(strip(raw))
        val in ("1", "true", "yes", "on") && return true
        val in ("0", "false", "no", "off") && return false
    end
    throw(
        ArgumentError(
            "invalid $source value $(repr(raw)), expected a Bool or one of \"true\", \"false\", \"1\", \"0\", \"yes\", \"no\", \"on\", \"off\""
        )
    )
end

function _parse_host_fraction_setting(raw, source::AbstractString)::Float64
    val = if raw isa Real && !(raw isa Bool)
        Float64(raw)
    elseif raw isa AbstractString
        parsed = tryparse(Float64, strip(raw))
        parsed === nothing && throw(
            ArgumentError("invalid $source value $(repr(raw)), expected a non-negative finite Float64 or Inf")
        )
        parsed
    else
        throw(ArgumentError("invalid $source value $(repr(raw)), expected a non-negative Float64"))
    end
    if isnan(val) || val < 0.0
        throw(ArgumentError("invalid $source value $(repr(raw)), expected a non-negative Float64"))
    end
    return val
end

function _parse_pool_slots_setting(raw, source::AbstractString)::Int
    val = if raw isa Integer && !(raw isa Bool)
        Int(raw)
    elseif raw isa AbstractString
        s = strip(raw)
        parsed = tryparse(Int, s)
        parsed === nothing && throw(
            ArgumentError("invalid $source value $(repr(raw)), expected an integer >= 2")
        )
        parsed
    else
        throw(ArgumentError("invalid $source value $(repr(raw)), expected an integer >= 2"))
    end
    val >= 2 || throw(ArgumentError("invalid $source value $val, expected an integer >= 2"))
    return val
end

function _parse_chunk_cols_setting(raw, source::AbstractString)::Int
    val = if raw isa Integer && !(raw isa Bool)
        Int(raw)
    elseif raw isa AbstractString
        s = strip(raw)
        parsed = tryparse(Int, s)
        parsed === nothing && throw(
            ArgumentError("invalid $source value $(repr(raw)), expected an integer >= 0")
        )
        parsed
    else
        throw(ArgumentError("invalid $source value $(repr(raw)), expected an integer >= 0"))
    end
    val >= 0 || throw(ArgumentError("invalid $source value $val, expected an integer >= 0"))
    return val
end

function _parse_int_override(raw::Integer, source::AbstractString)::Int
    raw isa Bool && throw(ArgumentError("invalid $source value $(repr(raw)), expected an integer"))
    return Int(raw)
end
function _parse_int_override(raw::AbstractString, source::AbstractString)::Int
    val = tryparse(Int, strip(raw))
    val === nothing && throw(ArgumentError("invalid $source value $(repr(raw)), expected an integer"))
    return val
end
function _parse_int_override(raw, source::AbstractString)::Int
    throw(ArgumentError("invalid $source value $(repr(raw)), expected an integer"))
end

function _parse_int64_override(raw::Integer, source::AbstractString)::Int64
    raw isa Bool && throw(ArgumentError("invalid $source value $(repr(raw)), expected an integer"))
    return Int64(raw)
end
function _parse_int64_override(raw::AbstractString, source::AbstractString)::Int64
    val = tryparse(Int64, strip(raw))
    val === nothing && throw(ArgumentError("invalid $source value $(repr(raw)), expected an integer"))
    return val
end
function _parse_int64_override(raw, source::AbstractString)::Int64
    throw(ArgumentError("invalid $source value $(repr(raw)), expected an integer"))
end

function _parse_float_override(raw::Real, source::AbstractString)::Float64
    raw isa Bool && throw(ArgumentError("invalid $source value $(repr(raw)), expected a Float64"))
    return Float64(raw)
end
function _parse_float_override(raw::AbstractString, source::AbstractString)::Float64
    val = tryparse(Float64, strip(raw))
    val === nothing && throw(ArgumentError("invalid $source value $(repr(raw)), expected a Float64"))
    return val
end
function _parse_float_override(raw, source::AbstractString)::Float64
    throw(ArgumentError("invalid $source value $(repr(raw)), expected a Float64"))
end

function _read_nonneg_int_env(env_key::AbstractString, default_val::Int)::Int
    raw = strip(get(ENV, env_key, ""))
    val = isempty(raw) ? default_val : tryparse(Int, raw)
    if val === nothing || val < 0
        throw(ArgumentError("invalid $env_key=$(repr(raw)), expected non-negative Int"))
    end
    return val
end

function _parse_memlog_env(raw::AbstractString)::Union{Bool, String}
    s = strip(String(raw))
    isempty(s) && return false
    sl = lowercase(s)
    sl in ("0", "false", "no", "off") && return false
    sl in ("1", "true", "yes", "on") && return true
    return String(s)
end

@noinline _memlog_enabled_slow(raw::AbstractString)::Bool = _parse_memlog_env(raw) !== false

# Cached KnobSpec references for fast parser dispatch.
const _SPEC_ENV_STORAGE = _KNOB_BY_NAME[:env_storage]
const _SPEC_KRYLOV_BASIS_STORAGE = _KNOB_BY_NAME[:krylov_basis_storage]
const _SPEC_DEVICE_KRYLOV_BASIS = _KNOB_BY_NAME[:device_krylov_basis]
const _SPEC_PREPARE = _KNOB_BY_NAME[:prepare]
const _SPEC_KRYLOV_SCRATCH = _KNOB_BY_NAME[:krylov_scratch]
const _SPEC_TRANSFER_BLOCKWISE = _KNOB_BY_NAME[:transfer_blockwise]
const _SPEC_DERIVATIVE_BLOCKWISE = _KNOB_BY_NAME[:derivative_blockwise]
const _SPEC_CPU_BUFFER_TRIM = _KNOB_BY_NAME[:cpu_buffer_trim]
const _SPEC_CPU_TEMP_ALLOCATOR = _KNOB_BY_NAME[:cpu_temp_allocator]
const _SPEC_TK_CACHE_TRIM = _KNOB_BY_NAME[:tk_cache_trim]
const _SPEC_VUMPS_TOL_SCHEDULE = _KNOB_BY_NAME[:vumps_tol_schedule]

# Compatibility parser wrappers (used by callers and tests).
_parse_krylov_basis_storage_setting(raw, source::AbstractString)::Symbol =
    _parse_mode_setting(_SPEC_KRYLOV_BASIS_STORAGE, raw, source)
_parse_prepare_mode(raw, source::AbstractString)::Symbol =
    _parse_mode_setting(_SPEC_PREPARE, raw, source)
_parse_krylov_scratch_mode(raw, source::AbstractString)::Symbol =
    _parse_mode_setting(_SPEC_KRYLOV_SCRATCH, raw, source)
_parse_transfer_blockwise_mode(raw, source::AbstractString)::Symbol =
    _parse_mode_setting(_SPEC_TRANSFER_BLOCKWISE, raw, source)
_parse_derivative_blockwise_mode(raw, source::AbstractString)::Symbol =
    _parse_mode_setting(_SPEC_DERIVATIVE_BLOCKWISE, raw, source)
_parse_cpu_buffer_trim_mode(raw, source::AbstractString)::Symbol =
    _parse_mode_setting(_SPEC_CPU_BUFFER_TRIM, raw, source)
_parse_cpu_temp_allocator_mode(raw, source::AbstractString)::Symbol =
    _parse_mode_setting(_SPEC_CPU_TEMP_ALLOCATOR, raw, source)
_parse_tk_cache_trim_mode(raw, source::AbstractString)::Symbol =
    _parse_mode_setting(_SPEC_TK_CACHE_TRIM, raw, source)
_parse_vumps_tol_schedule(raw, source::AbstractString)::Symbol =
    _parse_mode_setting(_SPEC_VUMPS_TOL_SCHEDULE, raw, source)

# Generation-cached ENV slots — strictly for `hot = true` knobs in `KNOBS`.
# Cold knobs (`hot = false`) read `ENV` directly on every call so runtime `ENV` mutations take
# effect immediately without calling `reload_config!()`.
const _CACHE_KRYLOV_BASIS_STORAGE = _CachedConfig{Symbol}(:__unset__)
const _CACHE_PREPARE = _CachedConfig{Symbol}(:__unset__)
const _CACHE_KRYLOV_SCRATCH = _CachedConfig{Symbol}(:__unset__)
const _CACHE_TRANSFER_BLOCKWISE = _CachedConfig{Symbol}(:__unset__)
const _CACHE_TRANSFER_CHUNKS = _CachedConfig{Int}(-1)
const _CACHE_TRANSFER_MIN_BYTES = _CachedConfig{Int}(-1)
const _CACHE_TRANSFER_VRAM_FRAC = _CachedConfig{Float64}(-1.0)
const _CACHE_DERIVATIVE_BLOCKWISE = _CachedConfig{Symbol}(:__unset__)
const _CACHE_DERIVATIVE_CHUNKS = _CachedConfig{Int}(-1)
const _CACHE_DERIVATIVE_MIN_BYTES = _CachedConfig{Int}(-1)
const _CACHE_DERIVATIVE_VRAM_FRAC = _CachedConfig{Float64}(-1.0)
const _CACHE_CPU_BUFFER_TRIM = _CachedConfig{Symbol}(:__unset__)
const _CACHE_CPU_TEMP_ALLOCATOR = _CachedConfig{Symbol}(:__unset__)
const _CACHE_TK_CACHE_TRIM = _CachedConfig{Symbol}(:__unset__)
const _CACHE_VUMPS_TOL_SCHEDULE = _CachedConfig{Symbol}(:__unset__)
const _CACHE_EXACT_SVD_TOL = _CachedConfig{Float64}(-1.0)
const _CACHE_MEMLOG_ENABLED = _CachedConfig{Int8}(Int8(-1))
const _CACHE_MEMLOG = _CachedConfig{Union{Nothing, Bool, String}}(nothing)

# Preference caches (read lazily on first use, updated by setters).
const ENVDIR_PREFERENCE = Ref{Union{Nothing, String}}(nothing)
const ENV_STORAGE_PREFERENCE = Ref{Union{Nothing, String}}(nothing)
const KRYLOV_BASIS_STORAGE_PREFERENCE = Ref{Union{Nothing, Symbol}}(nothing)
const KRYLOV_BASIS_POOL_SLOTS_PREFERENCE = Ref{Union{Nothing, Int}}(nothing)
const KRYLOV_BASIS_HOST_FRACTION_PREFERENCE = Ref{Union{Nothing, Float64}}(nothing)
const KRYLOV_BASIS_RAM_FRACTION_PREFERENCE = Ref{Union{Nothing, Float64}}(nothing)
const DEVICE_KRYLOV_BASIS_PREFERENCE = Ref{Union{Nothing, String}}(nothing)
const STRIDED_BASIS_CHUNK_COLS_PREFERENCE = Ref{Union{Nothing, Int}}(nothing)

function cached_preference(cache::Ref{Union{Nothing, String}}, key::String, default::String)
    value = cache[]
    value === nothing || return value
    value = Preferences.load_preference(@__MODULE__, key, default)::String
    cache[] = value
    return value
end

function cached_preference(cache::Ref{Union{Nothing, Bool}}, key::String, default::Bool)
    value = cache[]
    value === nothing || return value
    raw = Preferences.load_preference(@__MODULE__, key, default)
    value = _parse_bool_setting(raw, "preference `$key`")
    cache[] = value
    return value
end

# -----------------------------------------------------------------------------
# Storage & Environment Directory
# -----------------------------------------------------------------------------

"""
    envdir() -> String

The directory in which [`MPSKit.DiskStorage`](@ref) creates its memory-mapped scratch files by
default.

Precedence:
1. Task-local override via [`with_config`](@ref)`(; env_dir = ...)`.
2. Environment variable `MPSKIT_ENV_DIR` (if set and non-empty).
3. `"envdir"` LocalPreference (set via [`set_envdir!`](@ref) or
   [`MPSKit.set_default_tmpdir_path!`](@ref)).
4. `tempdir()` (on SLURM clusters, `TMPDIR` typically points to node-local scratch).

!!! warning
    Disk-backed environments only relieve memory if this directory is on an actual disk, preferably
    a node-local one on clusters. In particular, `/tmp` is a memory-backed `tmpfs` on some systems,
    in which case the scratch files take up just as much memory as regular environments would.
"""
@inline _raw_env_dir()::String = String(get(ENV, "MPSKIT_ENV_DIR", ""))

function envdir()
    ov = _current_config_override(:env_dir)
    if ov !== nothing
        d = String(ov)
        return isempty(d) ? tempdir() : d
    end
    dir = _raw_env_dir()
    isempty(dir) || return dir
    dir = cached_preference(ENVDIR_PREFERENCE, "envdir", "")
    return isempty(dir) ? tempdir() : dir
end

"""
    envdir_configured() -> Bool

Whether a scratch directory was explicitly configured via either the `MPSKIT_ENV_DIR`
environment variable or the `"envdir"` LocalPreference (see [`set_envdir!`](@ref) and
[`MPSKit.set_default_tmpdir_path!`](@ref)).
"""
function envdir_configured()::Bool
    ov = _current_config_override(:env_dir)
    ov !== nothing && return !isempty(String(ov))
    isempty(_raw_env_dir()) || return true
    dir = cached_preference(ENVDIR_PREFERENCE, "envdir", "")
    return !isempty(dir)
end

"""
    set_envdir!(dir::AbstractString)

Set the default directory for memory-mapped environment scratch files, see [`envdir`](@ref).
An empty string restores the default, `tempdir()` (on SLURM clusters, `TMPDIR` usually points to
node-local scratch).

This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml`, and
takes effect immediately. The environment variable `MPSKIT_ENV_DIR` takes precedence over it.
"""
function set_envdir!(dir::AbstractString)
    @set_preferences!("envdir" => String(dir))
    ENVDIR_PREFERENCE[] = String(dir)
    _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
    _ENVDIR_FSSUBTYPE_CACHE[] = ("", "")
    _ENVDIR_FSTYPE_LOGGED[] = false
    _bump_config_generation!()
    return dir
end

"""
    environment_storage_kind() -> Symbol

The kind of storage that [`environment_storage`](@ref) is requested to produce, `:disk` or
`:memory`.

This is taken from the environment variable `MPSKIT_ENV_STORAGE` if it is set, from the
`"env_storage"` preference otherwise - see [`set_environment_storage!`](@ref) - and is `:disk` if neither
is set. Note that `:disk` only has an effect where memory-mapped storage is supported.
"""
function environment_storage_kind()
    ov = _current_config_override(:env_storage)
    ov !== nothing && return ov::Symbol
    raw = get(ENV, "MPSKIT_ENV_STORAGE", "")
    if !isempty(raw)
        k = lowercase(strip(raw))
        k in ("disk", "memory") ||
            throw(ArgumentError("invalid environment storage `$k`, expected `disk` or `memory`"))
        return Symbol(k)
    end
    kind = lowercase(strip(cached_preference(ENV_STORAGE_PREFERENCE, "env_storage", "disk")))
    kind in ("disk", "memory") ||
        throw(ArgumentError("invalid environment storage `$kind`, expected `disk` or `memory`"))
    return Symbol(kind)
end

"""
    const environment_threshold

The number of bytes of tensors, below which the default disk storage of [`environment_storage`](@ref)
keeps the environments on the heap instead of creating a scratch file for them.
"""
const environment_threshold = 1 << 20

"""
    environment_storage() -> EnvironmentStorage

The storage in which [`environments`](@ref) are constructed unless the keyword `storage` says
otherwise: a fresh [`DiskStorage`](@ref MPSKit.DiskStorage), or [`MemoryStorage`](@ref MPSKit.MemoryStorage)
where disk storage is not supported (Julia before 1.11, or no Unix system) or switched off.

The default is disk storage, and can be switched off with the environment variable
`MPSKIT_ENV_STORAGE=memory`, or persistently with [`set_environment_storage!`](@ref)`(:memory)`.
Every call returns a new object, such that environments never share a storage. The scratch file of
an environments object is created lazily, and only for environments of more than
[`environment_threshold`](@ref) bytes; if it cannot be created, for instance because [`envdir`](@ref)
is missing or not writable, a single warning is logged and the environments stay in memory.

Environments that algorithms construct for their own temporary use (expectation values,
excitation environments, ...) are always held in memory, and are not affected by this setting.
For tensors that disk storage cannot hold, such as those on a GPU, environments are held in memory as well.

!!! note
    Disk storage lets the operating system page environments out under memory pressure, but costs some
    time, and gives no memory benefit if [`envdir`](@ref) is on a `tmpfs`. See
    [`MPSKit.DiskStorage`](@ref) for details.
"""
function environment_storage()
    return environment_storage_kind() === :disk && MPSKit.REFCOUNTED_MMAP ?
        MPSKit.DiskStorage(; threshold = environment_threshold, fallback = true) :
        MPSKit.MemoryStorage()
end

"""
    set_environment_storage!(kind::Union{Symbol, AbstractString})

Set the default storage of environments, see [`environment_storage`](@ref), to `:disk` or `:memory`.
`set_environment_storage!(:memory)` restores the behavior from before disk storage became the default.

This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml`, and
takes effect immediately. The environment variable `MPSKIT_ENV_STORAGE` takes precedence over it.
"""
function set_environment_storage!(kind::Union{Symbol, AbstractString})
    kind = lowercase(String(kind))
    kind in ("disk", "memory") ||
        throw(ArgumentError("invalid environment storage `$kind`, expected `disk` or `memory`"))
    @set_preferences!("env_storage" => kind)
    ENV_STORAGE_PREFERENCE[] = kind
    _bump_config_generation!()
    return Symbol(kind)
end

# -----------------------------------------------------------------------------
# Krylov Basis & Scratch
# -----------------------------------------------------------------------------

"""
    krylov_basis_storage_mode() -> Symbol

Effective storage-driven Krylov basis mode: `:auto` (default), `:on`, `:off`, or `:disk`.

- `:auto` (default): 3-tier policy for device-backed environment solves:
  1. Keep device `OrthonormalBasisSpec()` if `(krylovdim + 1) * v <= host_fraction * free_vram`.
  2. Else select pinned host RAM [`HostStagedBasisSpec(; disk = false)`](@ref MPSKit.HostStagedBasisSpec)
     if `(krylovdim + 2) * v <= ram_fraction * _host_available_memory_bytes()` (cgroup/SLURM aware;
     and not tight with disk-backed envs).
  3. Else select disk-backed `HostStagedBasisSpec(; disk = true)` when `MPSKIT_ENV_DIR` is set
     (or fall back to host RAM with a warning).
  CPU solves and small/medium GPU solves stay on `OrthonormalBasisSpec()`.
- `:on` (`1`/`true`/`yes`/`on`): always attaches storage-driven bases (`MmapBasisSpec` for
  `DiskStorage`, `HostStagedBasisSpec(; disk = false)` for `HostEnvStorage` on GPU).
- `:disk`: forces disk-backed `HostStagedBasisSpec(; disk = true)` for device solves (and
  `MmapBasisSpec` for CPU `DiskStorage`).
- `:off` (`0`/`false`/`no`/`off`): disables automatic storage-driven basis selection.

Controlled by `MPSKIT_KRYLOV_BASIS_STORAGE` (takes precedence) or the `"krylov_basis_storage"`
preference via [`set_krylov_basis_storage!`](@ref).
"""
@noinline function _load_krylov_basis_storage_preference()::Symbol
    raw = Preferences.load_preference(@__MODULE__, "krylov_basis_storage", "auto")
    mode = _parse_krylov_basis_storage_setting(raw, "preference `krylov_basis_storage`")
    KRYLOV_BASIS_STORAGE_PREFERENCE[] = mode
    return mode
end

@inline function krylov_basis_storage_mode()::Symbol
    ov = _current_config_override(:krylov_basis_storage)
    ov !== nothing && return ov::Symbol
    env = _get_cached_config(_CACHE_KRYLOV_BASIS_STORAGE) do
        raw = get(ENV, "MPSKIT_KRYLOV_BASIS_STORAGE", "")
        isempty(raw) && return :__unset__
        return _parse_krylov_basis_storage_setting(raw, "`MPSKIT_KRYLOV_BASIS_STORAGE`")
    end
    env === :__unset__ || return env
    cached = KRYLOV_BASIS_STORAGE_PREFERENCE[]
    cached === nothing && return _load_krylov_basis_storage_preference()
    return cached
end

"""
    krylov_basis_storage() -> Bool

Whether unconditional storage-driven Krylov basis selection (`:on`) is enabled.
Returns `true` only when [`krylov_basis_storage_mode`](@ref) `=== :on` (use
[`krylov_basis_storage_mode`](@ref) to distinguish `:auto` from `:off`).
"""
krylov_basis_storage()::Bool = krylov_basis_storage_mode() === :on

"""
    set_krylov_basis_storage!(mode::Union{Bool, Symbol, AbstractString}) -> Symbol

Set the storage-driven Krylov basis policy (`:auto`, `:on`/`true`, or `:off`/`false`) in
[`MPSKit.resolve_environment_solver`](@ref), see [`krylov_basis_storage_mode`](@ref).

This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml`, and
takes effect immediately. The environment variable `MPSKIT_KRYLOV_BASIS_STORAGE` takes precedence
over it.
"""
function set_krylov_basis_storage!(mode::Union{Bool, Symbol, AbstractString})
    m = _parse_krylov_basis_storage_setting(mode, "krylov_basis_storage")
    pref_val = m === :auto ? "auto" : (m === :disk ? "disk" : (m === :on))
    @set_preferences!("krylov_basis_storage" => pref_val)
    KRYLOV_BASIS_STORAGE_PREFERENCE[] = m
    _bump_config_generation!()
    return m
end

"""
    krylov_basis_ram_fraction() -> Float64

Fraction of free host RAM ([`_host_available_memory_bytes`](@ref), i.e. cgroup/SLURM aware)
above which [`krylov_basis_storage_mode`](@ref)` === :auto` switches a host-staged GPU Krylov
basis from pinned host RAM (`disk = false`) to file-backed mmap (`disk = true`, when
`MPSKIT_ENV_DIR` is set). Defaults to `0.5`.

Controlled by `MPSKIT_KRYLOV_BASIS_RAM_FRACTION` (takes precedence) or the
`"krylov_basis_ram_fraction"` preference via [`set_krylov_basis_ram_fraction!`](@ref).
"""
function krylov_basis_ram_fraction()::Float64
    ov = _current_config_override(:krylov_basis_ram_fraction)
    ov !== nothing && return _parse_host_fraction_setting(ov, "with_config(krylov_basis_ram_fraction)")
    raw = get(ENV, "MPSKIT_KRYLOV_BASIS_RAM_FRACTION", "")
    isempty(raw) || return _parse_host_fraction_setting(raw, "`MPSKIT_KRYLOV_BASIS_RAM_FRACTION`")
    cached = KRYLOV_BASIS_RAM_FRACTION_PREFERENCE[]
    cached === nothing || return cached
    raw_pref = Preferences.load_preference(@__MODULE__, "krylov_basis_ram_fraction", _DEFAULT_KRYLOV_BASIS_RAM_FRACTION)
    val = _parse_host_fraction_setting(raw_pref, "preference `krylov_basis_ram_fraction`")
    KRYLOV_BASIS_RAM_FRACTION_PREFERENCE[] = val
    return val
end

"""
    set_krylov_basis_ram_fraction!(frac::Real) -> Float64

Set the default host RAM fraction threshold used by `MPSKIT_KRYLOV_BASIS_STORAGE=auto`, see
[`krylov_basis_ram_fraction`](@ref).
"""
function set_krylov_basis_ram_fraction!(frac::Real)::Float64
    val = _parse_host_fraction_setting(frac, "krylov_basis_ram_fraction")
    @set_preferences!("krylov_basis_ram_fraction" => val)
    KRYLOV_BASIS_RAM_FRACTION_PREFERENCE[] = val
    _bump_config_generation!()
    return val
end

"""
    krylov_basis_host_fraction() -> Float64

Fraction of free device VRAM above which [`krylov_basis_storage_mode`](@ref)` === :auto`
automatically switches device-backed environment solves to
[`HostStagedBasisSpec`](@ref MPSKit.HostStagedBasisSpec). Defaults to `0.35`.

Set `MPSKIT_KRYLOV_BASIS_HOST_FRACTION=0` to always prefer host staging on GPU under `:auto`,
or `Inf` to disable automatic host staging. Controlled by `MPSKIT_KRYLOV_BASIS_HOST_FRACTION`
(takes precedence) or the `"krylov_basis_host_fraction"` preference via
[`set_krylov_basis_host_fraction!`](@ref).
"""
function krylov_basis_host_fraction()::Float64
    ov = _current_config_override(:krylov_basis_host_fraction)
    ov !== nothing && return _parse_host_fraction_setting(ov, "with_config(krylov_basis_host_fraction)")
    raw = get(ENV, "MPSKIT_KRYLOV_BASIS_HOST_FRACTION", "")
    isempty(raw) || return _parse_host_fraction_setting(raw, "`MPSKIT_KRYLOV_BASIS_HOST_FRACTION`")
    cached = KRYLOV_BASIS_HOST_FRACTION_PREFERENCE[]
    cached === nothing || return cached
    raw_pref = Preferences.load_preference(@__MODULE__, "krylov_basis_host_fraction", _DEFAULT_KRYLOV_BASIS_HOST_FRACTION)
    val = _parse_host_fraction_setting(raw_pref, "preference `krylov_basis_host_fraction`")
    KRYLOV_BASIS_HOST_FRACTION_PREFERENCE[] = val
    return val
end

"""
    set_krylov_basis_host_fraction!(frac::Real) -> Float64

Set the default VRAM fraction threshold used by `MPSKIT_KRYLOV_BASIS_STORAGE=auto`, see
[`krylov_basis_host_fraction`](@ref).
"""
function set_krylov_basis_host_fraction!(frac::Real)::Float64
    val = _parse_host_fraction_setting(frac, "krylov_basis_host_fraction")
    @set_preferences!("krylov_basis_host_fraction" => val)
    KRYLOV_BASIS_HOST_FRACTION_PREFERENCE[] = val
    _bump_config_generation!()
    return val
end

"""
    krylov_basis_pool_slots() -> Int

Device staging-ring slot count forwarded to [`HostStagedBasisSpec`](@ref MPSKit.HostStagedBasisSpec)
when [`krylov_basis_storage`](@ref) is enabled for [`HostEnvStorage`](@ref MPSKit.HostEnvStorage)
on GPU states. Defaults to `2`.

Controlled by the `MPSKIT_KRYLOV_BASIS_POOL_SLOTS` environment variable (takes precedence; must
be an integer `>= 2`) or the `"krylov_basis_pool_slots"` preference via
[`set_krylov_basis_pool_slots!`](@ref).
"""
function krylov_basis_pool_slots()::Int
    ov = _current_config_override(:krylov_basis_pool_slots)
    ov !== nothing && return _parse_pool_slots_setting(ov, "with_config(krylov_basis_pool_slots)")
    raw = get(ENV, "MPSKIT_KRYLOV_BASIS_POOL_SLOTS", "")
    isempty(raw) || return _parse_pool_slots_setting(raw, "`MPSKIT_KRYLOV_BASIS_POOL_SLOTS`")
    cached = KRYLOV_BASIS_POOL_SLOTS_PREFERENCE[]
    cached === nothing || return cached
    raw_pref = Preferences.load_preference(@__MODULE__, "krylov_basis_pool_slots", 2)
    val = _parse_pool_slots_setting(raw_pref, "preference `krylov_basis_pool_slots`")
    KRYLOV_BASIS_POOL_SLOTS_PREFERENCE[] = val
    return val
end

"""
    set_krylov_basis_pool_slots!(slots::Integer) -> Int

Set the default `pool_slots` forwarded to [`HostStagedBasisSpec`](@ref MPSKit.HostStagedBasisSpec)
when [`krylov_basis_storage`](@ref) is enabled, see [`krylov_basis_pool_slots`](@ref).

This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml`, and
takes effect immediately. The environment variable `MPSKIT_KRYLOV_BASIS_POOL_SLOTS` takes
precedence over it.
"""
function set_krylov_basis_pool_slots!(slots::Integer)::Int
    val = _parse_pool_slots_setting(slots, "krylov_basis_pool_slots")
    @set_preferences!("krylov_basis_pool_slots" => val)
    KRYLOV_BASIS_POOL_SLOTS_PREFERENCE[] = val
    _bump_config_generation!()
    return val
end

"""
    device_krylov_basis_kind() -> Symbol

The default Krylov basis used by [`MPSKit.environment_alg`](@ref) for device-backed (e.g.
`CuArray`) states when no explicit `basis` keyword is passed: `:orthonormal` (the default,
`KrylovKit.OrthonormalBasisSpec()`) or `:strided` (opt-in, `KrylovKit.StridedBasisSpec()`).

Controlled by the `MPSKIT_DEVICE_KRYLOV_BASIS` environment variable (takes precedence) or
the `"device_krylov_basis"` preference via [`set_device_krylov_basis!`](@ref).
"""
function device_krylov_basis_kind()::Symbol
    ov = _current_config_override(:device_krylov_basis)
    ov !== nothing && return ov::Symbol
    raw = strip(get(ENV, "MPSKIT_DEVICE_KRYLOV_BASIS", ""))
    if !isempty(raw)
        k = lowercase(raw)
        k in ("strided", "orthonormal") ||
            throw(ArgumentError("invalid device Krylov basis `$k`, expected `strided` or `orthonormal`"))
        return Symbol(k)
    end
    kind = lowercase(strip(cached_preference(DEVICE_KRYLOV_BASIS_PREFERENCE, "device_krylov_basis", "orthonormal")))
    kind in ("strided", "orthonormal") ||
        throw(ArgumentError("invalid device Krylov basis `$kind`, expected `strided` or `orthonormal`"))
    return Symbol(kind)
end

"""
    set_device_krylov_basis!(kind::Union{Symbol, AbstractString}) -> Symbol

Set the default Krylov basis for device-backed environment solves to `:strided` or
`:orthonormal`, see [`device_krylov_basis_kind`](@ref).

This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml`, and
takes effect immediately. The environment variable `MPSKIT_DEVICE_KRYLOV_BASIS` takes precedence
over it.
"""
function set_device_krylov_basis!(kind::Union{Symbol, AbstractString})
    k = lowercase(strip(String(kind)))
    k in ("strided", "orthonormal") ||
        throw(ArgumentError("invalid device Krylov basis `$k`, expected `strided` or `orthonormal`"))
    @set_preferences!("device_krylov_basis" => k)
    DEVICE_KRYLOV_BASIS_PREFERENCE[] = k
    _bump_config_generation!()
    return Symbol(k)
end

"""
    strided_basis_chunk_cols() -> Int

Column chunk width forwarded to `KrylovKit.StridedBasisSpec(; chunk_cols)` on device-backed
states when `MPSKIT_DEVICE_KRYLOV_BASIS=strided` is enabled. Defaults to `1` (one column
allocation per chunk, reused across restarts) so fragmented GPU pools do not need a single
contiguous `(krylovdim + 1) * v` block. Set to `0` to restore the contiguous legacy layout.

Controlled by the `MPSKIT_STRIDED_BASIS_CHUNK_COLS` environment variable (takes precedence;
must be an integer `>= 0`) or the `"strided_basis_chunk_cols"` preference via
[`set_strided_basis_chunk_cols!`](@ref).
"""
function strided_basis_chunk_cols()::Int
    ov = _current_config_override(:strided_basis_chunk_cols)
    ov !== nothing && return _parse_chunk_cols_setting(ov, "with_config(strided_basis_chunk_cols)")
    raw = strip(get(ENV, "MPSKIT_STRIDED_BASIS_CHUNK_COLS", ""))
    isempty(raw) || return _parse_chunk_cols_setting(raw, "`MPSKIT_STRIDED_BASIS_CHUNK_COLS`")
    cached = STRIDED_BASIS_CHUNK_COLS_PREFERENCE[]
    cached === nothing || return cached
    raw_pref = Preferences.load_preference(
        @__MODULE__, "strided_basis_chunk_cols", _DEFAULT_STRIDED_BASIS_CHUNK_COLS
    )
    val = _parse_chunk_cols_setting(raw_pref, "preference `strided_basis_chunk_cols`")
    STRIDED_BASIS_CHUNK_COLS_PREFERENCE[] = val
    return val
end

"""
    set_strided_basis_chunk_cols!(chunk_cols::Integer) -> Int

Set the default `chunk_cols` forwarded to `KrylovKit.StridedBasisSpec(; chunk_cols)` on
device-backed states (`0` = contiguous legacy, `>= 1` = chunked columns), see
[`strided_basis_chunk_cols`](@ref).
"""
function set_strided_basis_chunk_cols!(chunk_cols::Integer)::Int
    val = _parse_chunk_cols_setting(chunk_cols, "strided_basis_chunk_cols")
    @set_preferences!("strided_basis_chunk_cols" => val)
    STRIDED_BASIS_CHUNK_COLS_PREFERENCE[] = val
    _bump_config_generation!()
    return val
end

const graph_capture = Ref(false)

"""
    graph_capture_enabled() -> Bool

Whether `fixedpoint` and `integrate` wrap GPU operators in `GraphCapturedOperator` by default.
Controlled by the `MPSKIT_CUDA_GRAPH` environment variable (takes precedence) or
[`set_graph_capture!`](@ref); defaults to `false`.
"""
@inline function graph_capture_enabled()::Bool
    ov = _current_config_override(:cuda_graph)
    ov !== nothing && return ov::Bool
    raw = get(ENV, "MPSKIT_CUDA_GRAPH", "")
    isempty(raw) && return graph_capture[]
    return _parse_bool_setting(raw, "`MPSKIT_CUDA_GRAPH`")
end

"""
    set_graph_capture!(enabled::Bool) -> Bool

Toggle opt-in CUDA Graph capture inside `fixedpoint` and `integrate` for the current session.
"""
function set_graph_capture!(enabled::Bool)
    graph_capture[] = enabled
    _bump_config_generation!()
    return enabled
end

"""
    const prepare = Ref{Symbol}(:auto)

Default operator-preparation policy for local derivative operators
([`AC_hamiltonian`](@ref MPSKit.AC_hamiltonian), [`AC2_hamiltonian`](@ref MPSKit.AC2_hamiltonian),
[`C_hamiltonian`](@ref MPSKit.C_hamiltonian)) constructed by MPSKit algorithms such as
[`VUMPS`](@ref MPSKit.VUMPS), [`IDMRG`](@ref MPSKit.IDMRG), [`IDMRG2`](@ref MPSKit.IDMRG2),
[`DMRG`](@ref MPSKit.DMRG), [`DMRG2`](@ref MPSKit.DMRG2), [`TDVP`](@ref MPSKit.TDVP),
[`TDVP2`](@ref MPSKit.TDVP2), and [`VUMPSSvdCut`](@ref MPSKit.VUMPSSvdCut).

Valid values:
- `:auto` (default): preserve the existing behavior (prepare operators on CPU unless
  `MPSKIT_PREPARE_RAM_FRACTION` is exceeded; on GPU skip the prepared bulk environment when it
  exceeds `MPSKIT_PREPARE_VRAM_FRACTION` of free VRAM; reuse `PreparedHalves` when present).
- `:never`: skip operator preparation (`fold = false`, no `_C_perm`/`_CA_perm`/`_AB_perm`, no
  `prepare_operator!!`, and do not read/populate cached `PreparedHalves`).
- `:always`: always prepare operators and bypass VRAM/RAM fraction budgets (while still honoring
  `has_halves(envs)` when cached prepared halves exist).

Controlled by the `MPSKIT_PREPARE` environment variable (takes precedence) or
[`set_prepare!`](@ref).

!!! note "Why not on `fixedpoint`?"
    `fixedpoint`, `eigsolve`, and `exponentiate` receive an already-constructed linear operator
    (`Hac`, `Hac2`, `Hc`), so operator preparation has already happened by the time they are
    called. The switch therefore lives on the algorithms and derivative constructors that build
    the operator.
"""
const prepare = Ref{Symbol}(:auto)

"""
    prepare_mode() -> Symbol

Return the effective operator-preparation policy (`:auto`, `:never`, or `:always`).
Reads `ENV["MPSKIT_PREPARE"]` if set and non-empty (validating it), otherwise `Defaults.prepare[]`.
See [`prepare`](@ref) and [`set_prepare!`](@ref).
"""
@inline function prepare_mode()::Symbol
    ov = _current_config_override(:prepare)
    ov !== nothing && return ov::Symbol
    env = _get_cached_config(_CACHE_PREPARE) do
        raw = get(ENV, "MPSKIT_PREPARE", "")
        isempty(raw) && return :__unset__
        return _parse_prepare_mode(raw, "`MPSKIT_PREPARE`")
    end
    return env === :__unset__ ? prepare[] : env
end

"""
    set_prepare!(mode::Union{Symbol, AbstractString}) -> Symbol

Set the session default operator-preparation policy (`:auto`, `:never`, or `:always`).
See [`prepare`](@ref) and [`prepare_mode`](@ref).
"""
function set_prepare!(mode::Union{Symbol, AbstractString})
    m = _parse_prepare_mode(mode, "prepare")
    prepare[] = m
    _bump_config_generation!()
    return m
end

"""
    const krylov_scratch = Ref{Symbol}(:auto)

Default policy for using a `BufferAllocator` scratch output wrapper (`ScratchOutputOperator`)
inside `_with_krylov_context`:
- `:auto` (default): use the operator's `BufferAllocator` scratch space for eligible `Lanczos`
  solves (preserving existing behavior).
- `:off`: bypass `BufferAllocator` scratch output wrapping and fall back to plain heap
  allocations (trading more allocations/GC pressure for lower resident peak memory).

Controlled by the `MPSKIT_KRYLOV_SCRATCH` environment variable (`auto|off`, takes precedence)
or [`set_krylov_scratch!`](@ref).
"""
const krylov_scratch = Ref{Symbol}(:auto)

"""
    krylov_scratch_mode() -> Symbol

Return the effective Krylov scratch policy (`:auto` or `:off`). Reads
`ENV["MPSKIT_KRYLOV_SCRATCH"]` if set and non-empty (validating it), otherwise
`Defaults.krylov_scratch[]`. See [`krylov_scratch`](@ref) and [`set_krylov_scratch!`](@ref).
"""
@inline function krylov_scratch_mode()::Symbol
    ov = _current_config_override(:krylov_scratch)
    ov !== nothing && return ov::Symbol
    env = _get_cached_config(_CACHE_KRYLOV_SCRATCH) do
        raw = get(ENV, "MPSKIT_KRYLOV_SCRATCH", "")
        isempty(raw) && return :__unset__
        return _parse_krylov_scratch_mode(raw, "`MPSKIT_KRYLOV_SCRATCH`")
    end
    return env === :__unset__ ? krylov_scratch[] : env
end

"""
    set_krylov_scratch!(mode::Union{Symbol, AbstractString}) -> Symbol

Set the session default Krylov scratch policy (`:auto` or `:off`).
See [`krylov_scratch`](@ref) and [`krylov_scratch_mode`](@ref).
"""
function set_krylov_scratch!(mode::Union{Symbol, AbstractString})
    m = _parse_krylov_scratch_mode(mode, "krylov_scratch")
    krylov_scratch[] = m
    _bump_config_generation!()
    return m
end

# -----------------------------------------------------------------------------
# Blockwise Transfer & Derivative
# -----------------------------------------------------------------------------

"""
    const transfer_blockwise = Ref{Symbol}(:auto)

Policy for blockwise MPO transfer execution ([`transfer_left!`](@ref MPSKit.transfer_left!) /
[`transfer_right!`](@ref MPSKit.transfer_right!) on dense `O::MPOTensor` blocks):
- `:auto` (default): leave CPU paths bit-identical; on device-backed tensors, keep the fast
  unchunked fused path when its estimated intermediate peak (`≈ 8v`) fits within
  `transfer_blockwise_vram_fraction` (default `0.5`) of free GPU VRAM at call time, and
  otherwise pick the smallest chunk count `K ∈ {2, 4, 8, 16}` whose estimated peak fits.
- `:off`: always use the standard fused `@tensor` / `@plansor` contraction.
- `:always`: enable blockwise transfer on eligible CPU and GPU tensors (using
  `transfer_chunk_count()`, default `8`; useful for parity tests and graph-capture tests).

Controlled by `MPSKIT_TRANSFER_BLOCKWISE` (`auto|off|always`, takes precedence) or
[`set_transfer_blockwise!`](@ref), and `MPSKIT_TRANSFER_BLOCKWISE_VRAM_FRACTION` (default `0.5`).
"""
const transfer_blockwise = Ref{Symbol}(:auto)
const transfer_blockwise_chunks = Ref{Int}(_DEFAULT_TRANSFER_CHUNKS)
const transfer_blockwise_min_bytes = Ref{Int}(_DEFAULT_TRANSFER_MIN_BYTES)
const transfer_blockwise_vram_fraction = Ref{Float64}(_DEFAULT_TRANSFER_VRAM_FRACTION)

"""
    transfer_blockwise_mode() -> Symbol

Return the effective blockwise transfer policy (`:auto`, `:off`, or `:always`).
Reads `ENV["MPSKIT_TRANSFER_BLOCKWISE"]` if set and non-empty, otherwise
`Defaults.transfer_blockwise[]`.
"""
@inline function transfer_blockwise_mode()::Symbol
    ov = _current_config_override(:transfer_blockwise)
    ov !== nothing && return ov::Symbol
    env = _get_cached_config(_CACHE_TRANSFER_BLOCKWISE) do
        raw = get(ENV, "MPSKIT_TRANSFER_BLOCKWISE", "")
        isempty(raw) && return :__unset__
        return _parse_transfer_blockwise_mode(raw, "`MPSKIT_TRANSFER_BLOCKWISE`")
    end
    return env === :__unset__ ? transfer_blockwise[] : env
end

"""
    set_transfer_blockwise!(mode::Union{Symbol, AbstractString}) -> Symbol

Set the session default blockwise transfer policy (`:auto`, `:off`, or `:always`).
"""
function set_transfer_blockwise!(mode::Union{Symbol, AbstractString})
    m = _parse_transfer_blockwise_mode(mode, "transfer_blockwise")
    transfer_blockwise[] = m
    _bump_config_generation!()
    return m
end

"""
    transfer_chunk_count() -> Int

Target number of outer-bond chunks `K` for blockwise transfer applications.
Reads `ENV["MPSKIT_TRANSFER_CHUNKS"]` if set and non-empty, otherwise
`Defaults.transfer_blockwise_chunks[]` (default `8`).
"""
@inline function transfer_chunk_count()::Int
    ov = _current_config_override(:transfer_chunks)
    if ov !== nothing
        k = _parse_int_override(ov, "with_config(transfer_chunks)")
        k >= 1 || throw(ArgumentError("invalid transfer chunk count $k, expected >= 1"))
        return k
    end
    env = _get_cached_config(_CACHE_TRANSFER_CHUNKS) do
        return _parse_int_env_warn("MPSKIT_TRANSFER_CHUNKS", 1)
    end
    k = env >= 1 ? env : transfer_blockwise_chunks[]
    k >= 1 || throw(ArgumentError("invalid transfer chunk count $k, expected >= 1"))
    return k
end

"""
    set_transfer_chunk_count!(k::Integer) -> Int

Set the session default target chunk count `K` for blockwise transfer applications.
"""
function set_transfer_chunk_count!(k::Integer)
    k >= 1 || throw(ArgumentError("invalid transfer chunk count $k, expected >= 1"))
    transfer_blockwise_chunks[] = Int(k)
    _bump_config_generation!()
    return transfer_blockwise_chunks[]
end

"""
    transfer_min_bytes() -> Int

Minimum input tensor size (in bytes) for enabling blockwise transfer under `:auto` mode on
device-backed storage. Reads `ENV["MPSKIT_TRANSFER_MIN_BYTES"]` if set and non-empty,
otherwise `Defaults.transfer_blockwise_min_bytes[]` (default `1 MiB`).
"""
@inline function transfer_min_bytes()::Int
    ov = _current_config_override(:transfer_min_bytes)
    if ov !== nothing
        b = _parse_int_override(ov, "with_config(transfer_min_bytes)")
        b >= 0 || throw(ArgumentError("invalid transfer min bytes $b, expected >= 0"))
        return b
    end
    env = _get_cached_config(_CACHE_TRANSFER_MIN_BYTES) do
        return _parse_int_env_warn("MPSKIT_TRANSFER_MIN_BYTES", 0)
    end
    b = env >= 0 ? env : transfer_blockwise_min_bytes[]
    b >= 0 || throw(ArgumentError("invalid transfer min bytes $b, expected >= 0"))
    return b
end

"""
    set_transfer_min_bytes!(bytes::Integer) -> Int

Set the session default minimum input size (in bytes) for `:auto` blockwise transfer on GPU.
"""
function set_transfer_min_bytes!(bytes::Integer)
    bytes >= 0 || throw(ArgumentError("invalid transfer min bytes $bytes, expected >= 0"))
    transfer_blockwise_min_bytes[] = Int(bytes)
    _bump_config_generation!()
    return transfer_blockwise_min_bytes[]
end

"""
    transfer_blockwise_vram_frac() -> Float64

Fraction of free device VRAM reserved as the peak-intermediate budget for choosing between
the fast unchunked transfer path (`≈ 8v`) and blockwise chunk counts `K ∈ {2, 4, 8, 16}` under
`:auto` mode. Reads `ENV["MPSKIT_TRANSFER_BLOCKWISE_VRAM_FRACTION"]` if set and non-empty,
otherwise `Defaults.transfer_blockwise_vram_fraction[]` (default `0.5`).
"""
@inline function transfer_blockwise_vram_frac()::Float64
    ov = _current_config_override(:transfer_blockwise_vram_fraction)
    ov !== nothing && return _parse_host_fraction_setting(ov, "with_config(transfer_blockwise_vram_fraction)")
    env = _get_cached_config(_CACHE_TRANSFER_VRAM_FRAC) do
        raw = strip(get(ENV, "MPSKIT_TRANSFER_BLOCKWISE_VRAM_FRACTION", ""))
        isempty(raw) && return -1.0
        val = tryparse(Float64, raw)
        if val === nothing || isnan(val) || val < 0.0
            throw(ArgumentError("invalid transfer_blockwise_vram_fraction=$(repr(raw)), expected non-negative Float64"))
        end
        return val
    end
    return env >= 0.0 ? env : transfer_blockwise_vram_fraction[]
end

"""
    set_transfer_blockwise_vram_fraction!(frac::Real) -> Float64

Set the session default free-VRAM fraction budget for `:auto` blockwise transfer selection.
"""
function set_transfer_blockwise_vram_fraction!(frac::Real)
    val = Float64(frac)
    if isnan(val) || val < 0.0
        throw(ArgumentError("invalid transfer_blockwise_vram_fraction=$(repr(frac)), expected non-negative Float64"))
    end
    transfer_blockwise_vram_fraction[] = val
    _bump_config_generation!()
    return val
end

"""
    const derivative_blockwise = Ref{Symbol}(:auto)

Policy for blockwise unprepared MPO derivative execution (`MPO_C_Hamiltonian`,
`MPO_AC_Hamiltonian`, `MPO_AC2_Hamiltonian`, including the unprepared bulk block of
`JordanMPO_*_Hamiltonian`):
- `:auto` (default): leave CPU paths bit-identical; on device-backed tensors, keep the fast
  unchunked `@plansor` path when its estimated intermediate peak fits within
  `derivative_blockwise_vram_fraction` (default `0.25`) of free GPU VRAM at call time, and
  otherwise iterate over MPO-leg blocks and pick the smallest outer-bond chunk count
  `K ∈ {2, 4, 8, 16, 32}` whose estimated peak fits.
- `:off`: always use the standard unchunked `@plansor` contraction.
- `:on`: enable blockwise derivative on eligible CPU and GPU tensors (using
  `derivative_chunk_count()`, default `8`; useful for parity tests and benchmarks).

Controlled by `MPSKIT_DERIVATIVE_BLOCKWISE` (`auto|on|off`, takes precedence; `always` is
accepted as a deprecated alias for `on`) or [`set_derivative_blockwise!`](@ref),
`MPSKIT_DERIVATIVE_CHUNKS` (default `8`), `MPSKIT_DERIVATIVE_MIN_BYTES` (default `1 MiB`),
and `MPSKIT_DERIVATIVE_BLOCKWISE_VRAM_FRACTION` (legacy alias `MPSKIT_DERIVATIVE_VRAM_FRACTION`,
default `0.25`).
"""
const derivative_blockwise = Ref{Symbol}(:auto)
const derivative_blockwise_chunks = Ref{Int}(_DEFAULT_DERIVATIVE_CHUNKS)
const derivative_blockwise_min_bytes = Ref{Int}(_DEFAULT_DERIVATIVE_MIN_BYTES)
const derivative_blockwise_vram_fraction = Ref{Float64}(_DEFAULT_DERIVATIVE_VRAM_FRACTION)

"""
    derivative_blockwise_mode() -> Symbol

Return the effective blockwise derivative policy (`:auto`, `:on`, or `:off`).
Reads `ENV["MPSKIT_DERIVATIVE_BLOCKWISE"]` if set and non-empty, otherwise
`Defaults.derivative_blockwise[]`.
"""
@inline function derivative_blockwise_mode()::Symbol
    ov = _current_config_override(:derivative_blockwise)
    ov !== nothing && return ov::Symbol
    env = _get_cached_config(_CACHE_DERIVATIVE_BLOCKWISE) do
        raw = get(ENV, "MPSKIT_DERIVATIVE_BLOCKWISE", "")
        isempty(raw) && return :__unset__
        return _parse_derivative_blockwise_mode(raw, "`MPSKIT_DERIVATIVE_BLOCKWISE`")
    end
    return env === :__unset__ ? derivative_blockwise[] : env
end

"""
    set_derivative_blockwise!(mode::Union{Symbol, AbstractString}) -> Symbol

Set the session default blockwise derivative policy (`:auto`, `:on`, or `:off`).
"""
function set_derivative_blockwise!(mode::Union{Symbol, AbstractString})
    m = _parse_derivative_blockwise_mode(mode, "derivative_blockwise")
    derivative_blockwise[] = m
    _bump_config_generation!()
    return m
end

"""
    derivative_chunk_count() -> Int

Target number of outer-bond chunks `K` for blockwise derivative applications under `:on` mode.
Reads `ENV["MPSKIT_DERIVATIVE_CHUNKS"]` if set and non-empty, otherwise
`Defaults.derivative_blockwise_chunks[]` (default `8`).
"""
@inline function derivative_chunk_count()::Int
    ov = _current_config_override(:derivative_chunks)
    if ov !== nothing
        k = _parse_int_override(ov, "with_config(derivative_chunks)")
        k >= 1 || throw(ArgumentError("invalid derivative chunk count $k, expected >= 1"))
        return k
    end
    env = _get_cached_config(_CACHE_DERIVATIVE_CHUNKS) do
        return _parse_int_env_warn("MPSKIT_DERIVATIVE_CHUNKS", 1)
    end
    k = env >= 1 ? env : derivative_blockwise_chunks[]
    k >= 1 || throw(ArgumentError("invalid derivative chunk count $k, expected >= 1"))
    return k
end

"""
    set_derivative_chunk_count!(k::Integer) -> Int

Set the session default target chunk count `K` for blockwise derivative applications.
"""
function set_derivative_chunk_count!(k::Integer)
    k >= 1 || throw(ArgumentError("invalid derivative chunk count $k, expected >= 1"))
    derivative_blockwise_chunks[] = Int(k)
    _bump_config_generation!()
    return derivative_blockwise_chunks[]
end

"""
    derivative_min_bytes() -> Int

Minimum environment tensor size (in bytes) for enabling blockwise derivative under `:auto`
mode on device-backed storage. Reads `ENV["MPSKIT_DERIVATIVE_MIN_BYTES"]` if set and
non-empty, otherwise `Defaults.derivative_blockwise_min_bytes[]` (default `1 MiB`).
"""
@inline function derivative_min_bytes()::Int
    ov = _current_config_override(:derivative_min_bytes)
    if ov !== nothing
        b = _parse_int_override(ov, "with_config(derivative_min_bytes)")
        b >= 0 || throw(ArgumentError("invalid derivative min bytes $b, expected >= 0"))
        return b
    end
    env = _get_cached_config(_CACHE_DERIVATIVE_MIN_BYTES) do
        return _parse_int_env_warn("MPSKIT_DERIVATIVE_MIN_BYTES", 0)
    end
    b = env >= 0 ? env : derivative_blockwise_min_bytes[]
    b >= 0 || throw(ArgumentError("invalid derivative min bytes $b, expected >= 0"))
    return b
end

"""
    set_derivative_min_bytes!(bytes::Integer) -> Int

Set the session default minimum environment size (in bytes) for `:auto` blockwise derivative on GPU.
"""
function set_derivative_min_bytes!(bytes::Integer)
    bytes >= 0 || throw(ArgumentError("invalid derivative min bytes $bytes, expected >= 0"))
    derivative_blockwise_min_bytes[] = Int(bytes)
    _bump_config_generation!()
    return derivative_blockwise_min_bytes[]
end

"""
    derivative_blockwise_vram_frac() -> Float64

Fraction of free device VRAM reserved as the peak-intermediate budget for choosing between
the unchunked derivative path and blockwise chunk counts `K ∈ {2, 4, 8, 16, 32}` under
`:auto` mode. Reads `ENV["MPSKIT_DERIVATIVE_BLOCKWISE_VRAM_FRACTION"]` /
`ENV["MPSKIT_DERIVATIVE_VRAM_FRACTION"]` if set and non-empty, otherwise
`Defaults.derivative_blockwise_vram_fraction[]` (default `0.25`).
"""
@inline function derivative_blockwise_vram_frac()::Float64
    ov = _current_config_override(:derivative_blockwise_vram_fraction)
    ov !== nothing && return _parse_host_fraction_setting(ov, "with_config(derivative_blockwise_vram_fraction)")
    env = _get_cached_config(_CACHE_DERIVATIVE_VRAM_FRAC) do
        raw = strip(get(ENV, "MPSKIT_DERIVATIVE_BLOCKWISE_VRAM_FRACTION", ""))
        isempty(raw) && (raw = strip(get(ENV, "MPSKIT_DERIVATIVE_VRAM_FRACTION", "")))
        isempty(raw) && return -1.0
        val = tryparse(Float64, raw)
        if val === nothing || isnan(val) || val < 0.0
            throw(ArgumentError("invalid derivative_blockwise_vram_fraction=$(repr(raw)), expected non-negative Float64"))
        end
        return val
    end
    return env >= 0.0 ? env : derivative_blockwise_vram_fraction[]
end

"""
    set_derivative_blockwise_vram_fraction!(frac::Real) -> Float64

Set the session default free-VRAM fraction budget for `:auto` blockwise derivative selection.
"""
function set_derivative_blockwise_vram_fraction!(frac::Real)
    val = Float64(frac)
    if isnan(val) || val < 0.0
        throw(ArgumentError("invalid derivative_blockwise_vram_fraction=$(repr(frac)), expected non-negative Float64"))
    end
    derivative_blockwise_vram_fraction[] = val
    _bump_config_generation!()
    return val
end

# -----------------------------------------------------------------------------
# Host & TensorKit Memory Management
# -----------------------------------------------------------------------------

"""
    const cpu_buffer_trim = Ref{Symbol}(:auto)

Default policy for releasing CPU [`BufferAllocator`](@ref) backing storage at phase boundaries
(end of environment solves, VUMPS iterations, and `changebonds!`):
- `:auto` (default): shrink idle CPU `BufferAllocator` buffers back to zero length and reset
  `max_offset = 0` via [`MPSKit._release_allocator!`](@ref) so peak-sized scratch buffers are
  not retained across phases.
- `:off`: retain CPU `BufferAllocator` backing buffers across phases (legacy behavior).

Controlled by the `MPSKIT_CPU_BUFFER_TRIM` environment variable (`auto|off`, takes precedence)
or [`set_cpu_buffer_trim!`](@ref).
"""
const cpu_buffer_trim = Ref{Symbol}(:auto)

"""
    cpu_buffer_trim_mode() -> Symbol

Return the effective CPU buffer trimming policy (`:auto` or `:off`). Reads
`ENV["MPSKIT_CPU_BUFFER_TRIM"]` if set and non-empty (validating it), otherwise
`Defaults.cpu_buffer_trim[]`. See [`cpu_buffer_trim`](@ref) and [`set_cpu_buffer_trim!`](@ref).
"""
@inline function cpu_buffer_trim_mode()::Symbol
    ov = _current_config_override(:cpu_buffer_trim)
    ov !== nothing && return ov::Symbol
    env = _get_cached_config(_CACHE_CPU_BUFFER_TRIM) do
        raw = get(ENV, "MPSKIT_CPU_BUFFER_TRIM", "")
        isempty(raw) && return :__unset__
        return _parse_cpu_buffer_trim_mode(raw, "`MPSKIT_CPU_BUFFER_TRIM`")
    end
    return env === :__unset__ ? cpu_buffer_trim[] : env
end

"""
    set_cpu_buffer_trim!(mode::Union{Symbol, AbstractString}) -> Symbol

Set the session default CPU buffer trimming policy (`:auto` or `:off`).
See [`cpu_buffer_trim`](@ref) and [`cpu_buffer_trim_mode`](@ref).
"""
function set_cpu_buffer_trim!(mode::Union{Symbol, AbstractString})
    m = _parse_cpu_buffer_trim_mode(mode, "cpu_buffer_trim")
    cpu_buffer_trim[] = m
    _bump_config_generation!()
    return m
end

"""
    const cpu_temp_allocator = Ref{Symbol}(:auto)

Default policy for CPU contraction-temporary allocator selection:
- `:auto` (default): preserve type-stable [`MPSKit.default_allocator`](@ref) (`BufferAllocator`
  for `SerialScheduler`, `ManualAllocator` for spawning schedulers) with phase-boundary trimming
  controlled by [`cpu_buffer_trim`](@ref).
- `:gc`: use `DefaultAllocator()` (Julia GC).
- `:manual`: use `ManualAllocator()` (`Libc.malloc`/`Libc.free` for temporaries).

Controlled by the `MPSKIT_CPU_TEMP_ALLOCATOR` environment variable (`auto|gc|manual`, takes
precedence) or [`set_cpu_temp_allocator!`](@ref).
"""
const cpu_temp_allocator = Ref{Symbol}(:auto)

"""
    cpu_temp_allocator_mode() -> Symbol

Return the effective CPU temporary-allocator policy (`:auto`, `:gc`, or `:manual`). Reads
`ENV["MPSKIT_CPU_TEMP_ALLOCATOR"]` if set and non-empty (validating it), otherwise
`Defaults.cpu_temp_allocator[]`.
"""
@inline function cpu_temp_allocator_mode()::Symbol
    ov = _current_config_override(:cpu_temp_allocator)
    ov !== nothing && return ov::Symbol
    env = _get_cached_config(_CACHE_CPU_TEMP_ALLOCATOR) do
        raw = get(ENV, "MPSKIT_CPU_TEMP_ALLOCATOR", "")
        isempty(raw) && return :__unset__
        return _parse_cpu_temp_allocator_mode(raw, "`MPSKIT_CPU_TEMP_ALLOCATOR`")
    end
    return env === :__unset__ ? cpu_temp_allocator[] : env
end

"""
    set_cpu_temp_allocator!(mode::Union{Symbol, AbstractString}) -> Symbol

Set the session default CPU temporary-allocator policy (`:auto`, `:gc`, or `:manual`).
"""
function set_cpu_temp_allocator!(mode::Union{Symbol, AbstractString})
    m = _parse_cpu_temp_allocator_mode(mode, "cpu_temp_allocator")
    cpu_temp_allocator[] = m
    _bump_config_generation!()
    return m
end

"""
    const tk_cache_trim = Ref{Symbol}(:auto)

Default policy for trimming TensorKit's KrylovKit inner-product weights cache
(`TensorKitKrylovKitExt._WEIGHTS_CACHE`) at [`MPSKit.reclaim_device_memory!`](@ref),
`_maybe_auto_reclaim!`, and CPU phase-boundary [`MPSKit._release_allocator!`](@ref) calls:
- `:auto` (default): clear only the weights cache when its tracked bytes strictly exceed
  [`tk_cache_trim_threshold_bytes`](@ref) (default `256 MiB`), leaving `MemoizationKit`
  structure and tree-transformer caches intact.
- `:off`: never automatically trim TensorKit's weights cache (explicit `clear_host_caches = true`
  in `reclaim_device_memory!` still clears all TensorKit global caches).

Controlled by `MPSKIT_TK_CACHE_TRIM` (`auto|off`, takes precedence) or
[`set_tk_cache_trim!`](@ref), and `MPSKIT_TK_CACHE_TRIM_BYTES` (default `256 * 1024 * 1024`).
"""
const tk_cache_trim = Ref{Symbol}(:auto)
const tk_cache_trim_bytes = Ref{Int}(_DEFAULT_TK_CACHE_TRIM_BYTES)
const tk_device_cache_trim_bytes = Ref{Int}(_DEFAULT_TK_DEVICE_CACHE_TRIM_BYTES)

"""
    tk_cache_trim_mode() -> Symbol

Return the effective TensorKit weights-cache trimming policy (`:auto` or `:off`). Reads
`ENV["MPSKIT_TK_CACHE_TRIM"]` if set and non-empty (validating it), otherwise
`Defaults.tk_cache_trim[]`.
"""
@inline function tk_cache_trim_mode()::Symbol
    ov = _current_config_override(:tk_cache_trim)
    ov !== nothing && return ov::Symbol
    env = _get_cached_config(_CACHE_TK_CACHE_TRIM) do
        raw = get(ENV, "MPSKIT_TK_CACHE_TRIM", "")
        isempty(raw) && return :__unset__
        return _parse_tk_cache_trim_mode(raw, "`MPSKIT_TK_CACHE_TRIM`")
    end
    return env === :__unset__ ? tk_cache_trim[] : env
end

"""
    set_tk_cache_trim!(mode::Union{Symbol, AbstractString}) -> Symbol

Set the session default TensorKit weights-cache trimming policy (`:auto` or `:off`).
"""
function set_tk_cache_trim!(mode::Union{Symbol, AbstractString})
    m = _parse_tk_cache_trim_mode(mode, "tk_cache_trim")
    tk_cache_trim[] = m
    _bump_config_generation!()
    return m
end

"""
    tk_cache_trim_threshold_bytes() -> Int

Byte threshold above which TensorKit's KrylovKit inner-product weights cache is cleared when
[`tk_cache_trim_mode`](@ref) is `:auto`. Reads `ENV["MPSKIT_TK_CACHE_TRIM_BYTES"]` if set and
non-empty (validating it), otherwise `Defaults.tk_cache_trim_bytes[]` (default `256 MiB`).
Setting `0` clears the weights cache whenever it is non-empty; to disable trimming completely,
set `MPSKIT_TK_CACHE_TRIM=off`.
"""
function tk_cache_trim_threshold_bytes()::Int
    ov = _current_config_override(:tk_cache_trim_bytes)
    if ov !== nothing
        b = _parse_int_override(ov, "with_config(tk_cache_trim_bytes)")
        b >= 0 || throw(ArgumentError("invalid tk_cache_trim_bytes=$(repr(ov)), expected non-negative Int"))
        return b
    end
    raw = strip(get(ENV, "MPSKIT_TK_CACHE_TRIM_BYTES", ""))
    isempty(raw) && return tk_cache_trim_bytes[]
    return _read_nonneg_int_env("MPSKIT_TK_CACHE_TRIM_BYTES", 0)
end

"""
    set_tk_cache_trim_bytes!(bytes::Integer) -> Int

Set the session default byte threshold for bounded TensorKit weights-cache trimming.
"""
function set_tk_cache_trim_bytes!(bytes::Integer)
    bytes >= 0 || throw(ArgumentError("invalid tk_cache_trim_bytes=$(repr(bytes)), expected non-negative Int"))
    tk_cache_trim_bytes[] = Int(bytes)
    _bump_config_generation!()
    return tk_cache_trim_bytes[]
end

"""
    tk_device_cache_trim_threshold_bytes() -> Int

Byte threshold above which TensorKit's GPU device tree-transformer caches are cleared when
[`tk_cache_trim_mode`](@ref) is `:auto`. Reads `ENV["MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES"]` if
set and non-empty (validating it), otherwise `Defaults.tk_device_cache_trim_bytes[]`
(default `256 MiB`). Setting `0` clears the device tree caches whenever they are non-empty;
to disable trimming completely, set `MPSKIT_TK_CACHE_TRIM=off`.
"""
function tk_device_cache_trim_threshold_bytes()::Int
    ov = _current_config_override(:tk_device_cache_trim_bytes)
    if ov !== nothing
        b = _parse_int_override(ov, "with_config(tk_device_cache_trim_bytes)")
        b >= 0 || throw(ArgumentError("invalid tk_device_cache_trim_bytes=$(repr(ov)), expected non-negative Int"))
        return b
    end
    raw = strip(get(ENV, "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES", ""))
    isempty(raw) && return tk_device_cache_trim_bytes[]
    return _read_nonneg_int_env("MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES", 0)
end

"""
    set_tk_device_cache_trim_bytes!(bytes::Integer) -> Int

Set the session default byte threshold for bounded TensorKit device tree-transformer cache trimming.
"""
function set_tk_device_cache_trim_bytes!(bytes::Integer)
    bytes >= 0 || throw(ArgumentError("invalid tk_device_cache_trim_bytes=$(repr(bytes)), expected non-negative Int"))
    tk_device_cache_trim_bytes[] = Int(bytes)
    _bump_config_generation!()
    return tk_device_cache_trim_bytes[]
end

# -----------------------------------------------------------------------------
# Solver Policies
# -----------------------------------------------------------------------------

"""
    const vumps_tol_schedule = Ref{Symbol}(:auto)

Default VUMPS subproblem tolerance schedule:
- `:auto` (default): preserve the legacy `eigs_tolfactor`/`envs_tolfactor` convergence quality in
  the tail (`g_global < 1e-2`), damp extreme over-solving in the coarse transient (`g_global >= 1e-2`,
  `tol_floor = min(max(default_tol_min(T), 1e-2 * g_global), 1e-4)` for `alg_eigsolve`/`alg_environments`)
  and in gauging (`tol_floor = min(max(default_tol_min(T), 1e-4 * g_global), 1e-6)`), and skip the
  redundant initial `recalculate!` when `VUMPS` builds fresh environments internally.
- `:legacy`: restore the exact pre-E5b tolerance behavior and unconditional initial
  `recalculate!`.

Controlled by `MPSKIT_VUMPS_TOL_SCHEDULE` (`auto|legacy`, takes precedence) or
[`set_vumps_tol_schedule!`](@ref).
"""
const vumps_tol_schedule = Ref{Symbol}(:auto)

"""
    vumps_tol_schedule_mode() -> Symbol

Return the effective VUMPS tolerance schedule policy (`:auto` or `:legacy`). Reads
`ENV["MPSKIT_VUMPS_TOL_SCHEDULE"]` if set and non-empty (validating it), otherwise
`Defaults.vumps_tol_schedule[]`.
"""
@inline function vumps_tol_schedule_mode()::Symbol
    ov = _current_config_override(:vumps_tol_schedule)
    ov !== nothing && return ov::Symbol
    env = _get_cached_config(_CACHE_VUMPS_TOL_SCHEDULE) do
        raw = get(ENV, "MPSKIT_VUMPS_TOL_SCHEDULE", "")
        isempty(raw) && return :__unset__
        return _parse_vumps_tol_schedule(raw, "`MPSKIT_VUMPS_TOL_SCHEDULE`")
    end
    return env === :__unset__ ? vumps_tol_schedule[] : env
end

"""
    set_vumps_tol_schedule!(mode::Union{Symbol, AbstractString}) -> Symbol

Set the session default VUMPS tolerance schedule policy (`:auto` or `:legacy`).
"""
function set_vumps_tol_schedule!(mode::Union{Symbol, AbstractString})
    m = _parse_vumps_tol_schedule(mode, "vumps_tol_schedule")
    vumps_tol_schedule[] = m
    _bump_config_generation!()
    return m
end

# -----------------------------------------------------------------------------
# GPU Precision Policy
# -----------------------------------------------------------------------------

const exact_svd_tol_f64 = 1.0e-6
const exact_svd_tol_f32 = 1.0e-4

"""
    exact_svd_tol(T = Float64) -> Float64

Tolerance threshold (in singular-value units `σ` / `‖σ_discarded‖_p`, not `σ²` weights) below
which GPU SVD resolution automatically switches from the fast tiered solver (`TieredGPUSVD`) to
the machine-precision exact solver (`_default_gpu_exact_svd_alg`: Tier-1 CPU LAPACK for small
blocks, cuSOLVER `QRIteration()` for large blocks).

- Default: `1e-6` for `Float64`/`ComplexF64`, `1e-4` for `Float32`/`ComplexF32`, and
  `max(1e-6, 64 * sqrt(eps(real(T))))` for other real precisions.
- Controlled by `ENV["MPSKIT_EXACT_SVD_TOL"]` (parsed as a non-negative finite `Float64`;
  `0` disables automatic exact routing).
"""
@inline function exact_svd_tol(::Type{T} = Float64)::Float64 where {T <: Number}
    ov = _current_config_override(:exact_svd_tol)
    if ov !== nothing
        val = _parse_float_override(ov, "with_config(exact_svd_tol)")
        (isnan(val) || val < 0.0 || !isfinite(val)) &&
            throw(ArgumentError("invalid exact_svd_tol=$(repr(ov)), expected a non-negative finite Float64"))
        return val
    end
    env = _get_cached_config(_CACHE_EXACT_SVD_TOL) do
        raw = strip(get(ENV, "MPSKIT_EXACT_SVD_TOL", ""))
        isempty(raw) && return -1.0
        val = tryparse(Float64, raw)
        if val === nothing || isnan(val) || val < 0.0 || !isfinite(val)
            throw(
                ArgumentError(
                    "invalid MPSKIT_EXACT_SVD_TOL=$(repr(raw)), expected a non-negative finite Float64 (0 disables)"
                )
            )
        end
        return val
    end
    env >= 0.0 && return env
    R = real(T)
    R === Float64 && return exact_svd_tol_f64
    R === Float32 && return exact_svd_tol_f32
    return max(exact_svd_tol_f64, Float64(64 * sqrt(eps(R))))
end

# -----------------------------------------------------------------------------
# Memory Logging
# -----------------------------------------------------------------------------

"""
    const memlog = Ref{Union{Bool, String}}(false)

Opt-in per-phase memory high-water logging (E11) and forced decision logging (E3):
- `false` (default): disabled with zero overhead.
- `true`: enabled; emit structured `@info` phase summaries (and catch/report
  `OutOfGPUMemoryError` with phase and last pool high-water values before rethrowing).
- `path::String`: enabled; also append one JSON line per event to `path`.

Controlled by the `MPSKIT_MEMLOG` environment variable (`1|true|on|yes` to enable,
`0|false|off|no` or empty to disable, or a file path to also append JSON lines; takes precedence)
or [`set_memlog!`](@ref).
"""
const memlog = Ref{Union{Bool, String}}(false)

"""
    memlog_enabled() -> Bool

Return whether per-phase memory high-water logging is enabled. Zero-allocation fast path when
`MPSKIT_MEMLOG` is unset and `Defaults.memlog[] === false`.
"""
@inline function memlog_enabled()::Bool
    ov = _current_config_override(:memlog)
    ov !== nothing && return ov !== false
    env = _get_cached_config(_CACHE_MEMLOG_ENABLED) do
        haskey(ENV, "MPSKIT_MEMLOG") || return Int8(-1)
        return _memlog_enabled_slow(ENV["MPSKIT_MEMLOG"]) ? Int8(1) : Int8(0)
    end
    env >= Int8(0) && return env != Int8(0)
    return memlog[] !== false
end

"""
    memlog_path() -> Union{Nothing, String}

Return the JSON-lines output path when `MPSKIT_MEMLOG` (or `Defaults.memlog[]`) is set to a
file path, or `nothing` otherwise.
"""
function memlog_path()::Union{Nothing, String}
    ov = _current_config_override(:memlog)
    ov !== nothing && return ov isa String ? ov : nothing
    env = _get_cached_config(_CACHE_MEMLOG) do
        haskey(ENV, "MPSKIT_MEMLOG") || return nothing
        return _parse_memlog_env(ENV["MPSKIT_MEMLOG"])
    end
    val = env === nothing ? memlog[] : env
    return val isa String ? val : nothing
end

"""
    set_memlog!(val::Union{Bool, AbstractString})

Set the session default memory-logging mode (`false`, `true`, or a JSON-lines file path).
"""
function set_memlog!(val::Union{Bool, AbstractString})
    if val isa Bool
        memlog[] = val
    else
        memlog[] = _parse_memlog_env(val)
    end
    _bump_config_generation!()
    return memlog[]
end

# -----------------------------------------------------------------------------
# Cold GPU / HostEnv Extension Config Accessors (also usable without CUDA)
# -----------------------------------------------------------------------------

function _host_env_max_pinned_bytes_setting()::Union{Nothing, Int}
    ov = _current_config_override(:host_env_max_pinned_bytes)
    if ov !== nothing
        val = _parse_int_override(ov, "with_config(host_env_max_pinned_bytes)")
        val >= 0 || throw(ArgumentError("invalid host_env_max_pinned_bytes=$(repr(ov)), expected non-negative Int"))
        return val
    end
    raw = get(ENV, "MPSKIT_HOST_ENV_MAX_PINNED_BYTES", nothing)
    isnothing(raw) && return nothing
    s = strip(raw)
    isempty(s) && return nothing
    parsed = tryparse(Int, s)
    return isnothing(parsed) ? nothing : max(parsed, 0)
end

function _host_env_register_mode()::Symbol
    ov = _current_config_override(:host_env_register)
    ov !== nothing && return ov::Symbol
    raw = lowercase(strip(get(ENV, "MPSKIT_HOST_ENV_REGISTER", "")))
    isempty(raw) && return :auto
    raw == "auto" && return :auto
    raw in ("1", "true", "yes", "on") && return :on
    raw in ("0", "false", "no", "off") && return :off
    throw(
        ArgumentError(
            "invalid `MPSKIT_HOST_ENV_REGISTER` value $(repr(raw)), expected \"auto\", \"on\"/\"1\", or \"off\"/\"0\""
        )
    )
end

function _host_env_max_registered_bytes_setting()::Union{Nothing, Int64}
    ov = _current_config_override(:host_env_max_registered_bytes)
    if ov !== nothing
        val = _parse_int64_override(ov, "with_config(host_env_max_registered_bytes)")
        val >= Int64(0) || throw(ArgumentError("invalid host_env_max_registered_bytes=$(repr(ov)), expected non-negative Int64"))
        return val
    end
    raw = get(ENV, "MPSKIT_HOST_ENV_MAX_REGISTERED_BYTES", nothing)
    isnothing(raw) && return nothing
    s = strip(raw)
    isempty(s) && return nothing
    parsed = tryparse(Int64, s)
    return isnothing(parsed) ? nothing : max(parsed, Int64(0))
end

function _host_env_staging_threads_setting()::Union{Nothing, Int}
    ov = _current_config_override(:host_env_staging_threads)
    if ov !== nothing
        val = _parse_int_override(ov, "with_config(host_env_staging_threads)")
        val >= 1 || throw(ArgumentError("invalid host_env_staging_threads=$(repr(ov)), expected integer >= 1"))
        return val
    end
    raw = strip(get(ENV, "MPSKIT_HOST_ENV_STAGING_THREADS", ""))
    isempty(raw) && return nothing
    p = tryparse(Int, raw)
    return (p !== nothing && p >= 1) ? p : nothing
end

function _gpu_fp64_mode()::Symbol
    ov = _current_config_override(:gpu_fp64_mode)
    ov !== nothing && return ov::Symbol
    raw = get(ENV, "MPSKIT_GPU_FP64_MODE", "")
    isempty(raw) && return :auto
    mode = lowercase(strip(raw))
    mode == "auto" && return :auto
    mode == "always" && return :always
    mode == "low_fp64" && return :low_fp64
    @warn "Ignoring unrecognized MPSKIT_GPU_FP64_MODE (expected auto|always|low_fp64)" value = raw maxlog = 1
    return :auto
end

function _cutensor_cache_bytes()::Int
    ov = _current_config_override(:cutensor_cache_bytes)
    if ov !== nothing
        val = _parse_int_override(ov, "with_config(cutensor_cache_bytes)")
        val >= 0 || throw(ArgumentError("invalid cutensor_cache_bytes=$(repr(ov)), expected non-negative Int"))
        return val
    end
    raw = get(ENV, "MPSKIT_CUTENSOR_CACHE_BYTES", nothing)
    if raw !== nothing && !isempty(strip(raw))
        parsed = tryparse(Int, strip(raw))
        if parsed !== nothing && parsed >= 0
            return parsed
        end
        @warn "Ignoring invalid MPSKIT_CUTENSOR_CACHE_BYTES (expected non-negative integer bytes)" value = raw maxlog = 1
    end
    return _DEFAULT_CUTENSOR_CACHE_BYTES
end

# -----------------------------------------------------------------------------
# Reload Hooks & Coarse Hot-ENV Change Detection
# -----------------------------------------------------------------------------

# Zero-argument callbacks invoked on `reload_config!()` (and when `_refresh_config_if_env_changed!()`
# detects a runtime `ENV` change). Other modules/extensions register their cache resets here so
# `reload_config!()` invalidates derived caches (such as cached cgroup/SLURM host memory limits).
const _RELOAD_HOOKS = Function[]

"""
    _register_reload_hook!(f::Function) -> Function

Register a zero-argument callback `f` to be invoked whenever [`reload_config!`](@ref) runs
(or when a coarse algorithm entry detects a runtime `ENV` change for a hot knob). Deduplicates
by object identity (`===`).
"""
function _register_reload_hook!(f::Function)
    @lock _CONFIG_LOCK begin
        any(h -> h === f, _RELOAD_HOOKS) || push!(_RELOAD_HOOKS, f)
    end
    return f
end

function _run_reload_hooks(hooks::Vector{Function})::Nothing
    for hook in hooks
        hook()
    end
    return nothing
end

# Static list of hot `MPSKIT_*` env keys (plus SLURM memory limit env vars) watched by
# `_refresh_config_if_env_changed!()` at coarse algorithm/environment/solve entries.
const _HOT_ENV_KEYS = let keys = String[]
    for k in KNOBS
        k.hot || continue
        k.env !== nothing && push!(keys, k.env)
        for a in k.env_aliases
            push!(keys, a)
        end
    end
    append!(keys, ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE"))
    keys
end

const _HOT_ENV_FINGERPRINT = Threads.Atomic{UInt64}(UInt64(0))
const _HOT_ENV_FINGERPRINT_VALID = Threads.Atomic{Bool}(false)

# Zero-allocation C `getenv` byte hash on Unix so `_refresh_config_if_env_changed!()` allocates
# 0 bytes even when SLURM / `MPSKIT_*` hot variables are set in `ENV`.
# Note on locking: Julia 1.10, 1.12, and 1.13 have NO `ENV` lock on Unix (`Base/env.jl`
# only guards Windows' `env_dict`, and `Base.ENV` documents "Mutating the environment is not
# thread-safe"). Only read bytes from `p` immediately inside this helper without retaining `p`.
@inline function _hash_env_var(k::String, h::UInt64)::UInt64
    @static if Sys.isunix()
        p = ccall(:getenv, Ptr{UInt8}, (Cstring,), k)
        p == C_NULL && return hash(UInt8(0), h)
        h = hash(k, h)
        h = hash(UInt8(1), h)
        # Note: length/terminator-safe FNV-1a mix over the NUL-terminated C string bytes
        i = 1
        while true
            b = unsafe_load(p, i)
            b == 0x00 && break
            h = xor(h, UInt64(b)) * UInt64(0x00000100000001b3)
            i += 1
        end
        return h
    else
        v = get(ENV, k, nothing)
        if v !== nothing
            h = hash(k, h)
            h = hash(v, h)
            return hash(UInt8(1), h)
        end
        return hash(UInt8(0), h)
    end
end

function _hot_env_fingerprint()::UInt64
    h = UInt64(0x9e3779b97f4a7c15)
    for k in _HOT_ENV_KEYS
        h = _hash_env_var(k, h)
    end
    return h
end

function _reload_config_locked!()::Vector{Function}
    _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
    _ENVDIR_FSSUBTYPE_CACHE[] = ("", "")
    Threads.atomic_add!(_CONFIG_GENERATION, UInt64(1))
    return copy(_RELOAD_HOOKS)
end

"""
    _refresh_config_if_env_changed!() -> Bool

Cheap coarse-boundary check (~1–2 μs) that hashes all hot `MPSKIT_*` (and SLURM memory limit)
environment variables and invalidates `_CachedConfig` slots + registered `_RELOAD_HOOKS` if
any value changed since the last check or [`reload_config!`](@ref). Returns `true` if a reload
was triggered.
"""
function _refresh_config_if_env_changed!()::Bool
    fp = _hot_env_fingerprint()
    if _HOT_ENV_FINGERPRINT_VALID[] && _HOT_ENV_FINGERPRINT[] === fp
        return false
    end
    hooks = @lock _CONFIG_LOCK begin
        if _HOT_ENV_FINGERPRINT_VALID[] && _HOT_ENV_FINGERPRINT[] === fp
            return false
        end
        _HOT_ENV_FINGERPRINT[] = fp
        _HOT_ENV_FINGERPRINT_VALID[] = true
        _reload_config_locked!()
    end
    _run_reload_hooks(hooks)
    return true
end

"""
    reload_config!()

Invalidate all cached hot `MPSKIT_*` runtime configuration values, clear [`envdir_fstype`](@ref)
caches, and invoke all callbacks registered in `_RELOAD_HOOKS` (including cached cgroup/SLURM
host memory limits). Thread-safe.

## Runtime `ENV["MPSKIT_*"]` Semantics

- **Cold knobs** (`hot = false` in [`KNOBS`](@ref), e.g. `MPSKIT_ENV_DIR`, `MPSKIT_ENV_STORAGE`,
  `MPSKIT_CUDA_GRAPH`, `MPSKIT_VERBOSITY`, `MPSKIT_VUMPS_STAGNATION`, `MPSKIT_GPU_FP64_MODE`,
  `MPSKIT_CUTENSOR_CACHE_BYTES`) read `ENV` directly on every call, so
  runtime `ENV` mutations take effect **immediately** without calling `reload_config!()`.
- **Hot knobs** (`hot = true` in [`KNOBS`](@ref), e.g. `MPSKIT_PREPARE`, `MPSKIT_MEMLOG`,
  `MPSKIT_TRANSFER_BLOCKWISE`, `MPSKIT_DERIVATIVE_BLOCKWISE`, `MPSKIT_TRANSFER_CHUNKS`,
  `MPSKIT_TRANSFER_MIN_BYTES`, `MPSKIT_TRANSFER_BLOCKWISE_VRAM_FRACTION`,
  `MPSKIT_DERIVATIVE_CHUNKS`, `MPSKIT_DERIVATIVE_MIN_BYTES`,
  `MPSKIT_DERIVATIVE_BLOCKWISE_VRAM_FRACTION`, `MPSKIT_KRYLOV_SCRATCH`,
  `MPSKIT_CPU_BUFFER_TRIM`, `MPSKIT_HOST_ENV_DROP_PAGES`, `MPSKIT_ENV_EAGER_FREE`) are cached in
  lock-free `_CachedConfig` slots (zero allocations on warm reads). Runtime `ENV` changes to hot
  knobs are detected and refreshed **automatically** at coarse algorithm, environment, and Krylov
  solve entries (`find_groundstate`, `leading_boundary`, `timestep`/`timestep!`, `excitations`,
  `approximate`, `environments`, `recalculate!`, `fixedpoint`/`integrate`). Call `reload_config!()`
  explicitly if you mutate a hot `ENV["MPSKIT_*"]` variable and query its low-level accessor
  directly before entering an algorithm (or prefer [`with_config`](@ref) for scoped overrides).
"""
function reload_config!()::Nothing
    fp = _hot_env_fingerprint()
    hooks = @lock _CONFIG_LOCK begin
        _HOT_ENV_FINGERPRINT[] = fp
        _HOT_ENV_FINGERPRINT_VALID[] = true
        _reload_config_locked!()
    end
    _run_reload_hooks(hooks)
    return nothing
end
