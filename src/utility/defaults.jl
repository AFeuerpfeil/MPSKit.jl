"""
    module Defaults

Some default values and settings for MPSKit.
"""
module Defaults

import KrylovKit: KrylovKit, GMRES, CG, Arnoldi, Lanczos
using OhMyThreads
using ..MPSKit: DynamicTol, AdaptiveKrylov
import ..MPSKit
using Preferences: Preferences, @load_preference, @set_preferences!
using TensorKit: TensorKit
using TensorOperations: DefaultBackend
using MatrixAlgebraKit: DefaultAlgorithm, Householder

const VERBOSE_NONE = 0
const VERBOSE_WARN = 1
const VERBOSE_CONV = 2
const VERBOSE_ITER = 3
const VERBOSE_ALL = 4

const eltype = ComplexF64
const maxiter = 200
const tolgauge = 1.0e-13
const tol = 1.0e-10
const verbosity = VERBOSE_ITER
const dynamic_tols = true
const tol_min = 1.0e-14
const tol_max = 1.0e-4
const eigs_tolfactor = 1.0e-3
const gauge_tolfactor = 1.0e-6
const envs_tolfactor = 1.0e-4
const krylovdim = 30
const device_krylovdim = 10

"""
    default_tol(T = Defaults.eltype) -> Float64

Precision-aware default solver tolerance: `1e-10` for `Float64`/`ComplexF64`, and
`max(Float64(eps(real(T))^(3/4)), Float64(100 * eps(real(T))))` for other scalar types
(e.g. `~1.19e-5` for `Float32`, ensuring `default_tol(T) >= default_tol_min(T)`).
"""
default_tol(::Type{T} = eltype) where {T <: Number} =
    real(T) === Float64 ? tol : max(Float64(eps(real(T))^(3 / 4)), Float64(100 * eps(real(T))))

"""
    default_tol_min(T = Defaults.eltype) -> Float64

Precision-aware minimum dynamic tolerance: `1e-14` for `Float64`/`ComplexF64`, and
`Float64(100 * eps(real(T)))` for other scalar types (e.g. `~1.19e-5` for `Float32`,
reachable at large `χ` / GPU reductions).
"""
default_tol_min(::Type{T} = eltype) where {T <: Number} =
    real(T) === Float64 ? tol_min : Float64(100 * eps(real(T)))

"""
    default_tolgauge(T = Defaults.eltype) -> Float64

Precision-aware default gauge tolerance: `1e-13` for `Float64`/`ComplexF64`, and
`Float64(100 * eps(real(T)))` for other scalar types (e.g. `~1.19e-5` for `Float32`,
reachable at large `χ` / GPU reductions).
"""
default_tolgauge(::Type{T} = eltype) where {T <: Number} =
    real(T) === Float64 ? tolgauge : Float64(100 * eps(real(T)))

_finalize(iter, state, opp, envs) = (state, envs)

const linearsolver = GMRES(; tol, maxiter)
const eigsolver = Arnoldi(; tol, maxiter, eager = true)

# Default algorithms
# ------------------

alg_svd() = DefaultAlgorithm()
alg_orth() = Householder(; positive = true)

"""
    backend()

The default backend for tensor contractions and index manipulations.

`TensorOperations.DefaultBackend` is a placeholder rather than a CPU backend: the actual
implementation is selected from the types of the tensors involved, so this is already the right
choice for GPU-backed states.
"""
backend() = DefaultBackend()

function alg_gauge(
        ::Type{T} = eltype;
        tol = default_tolgauge(T), maxiter = maxiter, verbosity = VERBOSE_WARN,
        alg_orth = alg_orth(),
        dynamic_tols = dynamic_tols, tol_min = default_tol_min(T), tol_max = tol_max,
        tol_factor = gauge_tolfactor
    ) where {T <: Number}
    alg = (; tol, maxiter, verbosity, alg_orth)
    return dynamic_tols ? DynamicTol(alg, tol_min, max(tol_max, tol_min), tol_factor) : alg
end

function alg_eigsolve(
        ::Type{T} = eltype;
        ishermitian = true, tol = default_tol(T), maxiter = maxiter, verbosity = 0,
        eager = true, krylovdim = krylovdim, dynamic_tols = dynamic_tols,
        tol_min = default_tol_min(T), tol_max = tol_max, tol_factor = eigs_tolfactor,
        basis = KrylovKit.KrylovDefaults.basis,
        adaptive = false, adaptive_kwargs...
    ) where {T <: Number}
    adaptive && return AdaptiveKrylov(T; ishermitian, basis, adaptive_kwargs...)
    alg = ishermitian ? Lanczos(; tol, maxiter, eager, krylovdim, verbosity, basis) :
        Arnoldi(; tol, maxiter, eager, krylovdim, verbosity, basis)
    return dynamic_tols ? DynamicTol(alg, tol_min, max(tol_max, tol_min), tol_factor) : alg
end

function alg_linsolve(
        ::Type{T} = eltype;
        isposdef = false, tol = default_tol(T), maxiter = maxiter,
        krylovdim = krylovdim, verbosity = 0, dynamic_tols = dynamic_tols,
        tol_min = default_tol_min(T), tol_max = tol_max, tol_factor = eigs_tolfactor,
        truncation_factor = 1.0e-1,
        basis = KrylovKit.KrylovDefaults.basis
    ) where {T <: Number}
    # KrylovKit has no `linsolve` for `MINRES`, so the hermitian-indefinite case also uses GMRES
    base = isposdef ? CG(; tol, maxiter, verbosity) :
        GMRES(; tol, maxiter, krylovdim, verbosity, basis)
    return dynamic_tols ? DynamicTol(base, tol_min, max(tol_max, tol_min), tol_factor, truncation_factor) : base
end

"""
    alg_environments(T = eltype; tol = default_tol(T), maxiter = maxiter, verbosity = 0,
                     krylovdim = nothing, eager = true, dynamic_tols = dynamic_tols,
                     tol_min = default_tol_min(T), tol_max = tol_max, tol_factor = envs_tolfactor,
                     basis = nothing)

Default solver configuration for infinite and quasiparticle environment solves.

When `krylovdim` is omitted (`nothing`), [`MPSKit.environment_alg`](@ref) picks
[`Defaults.krylovdim`](@ref) (`30`) on CPU and [`Defaults.device_krylovdim`](@ref) (`10`) on
device-backed (e.g. `CuArray`) states to bound VRAM usage (`(krylovdim + 1)v` per solve).
When `basis` is omitted (`nothing`), [`MPSKit.resolve_environment_solver`](@ref) selects
`KrylovKit.OrthonormalBasisSpec()` on both CPU and device-backed states by default. Opt in to
`KrylovKit.StridedBasisSpec()` on device-backed states via `MPSKIT_DEVICE_KRYLOV_BASIS=strided`,
[`set_device_krylov_basis!`](@ref), or an explicit `basis = KrylovKit.StridedBasisSpec()`.

!!! note "Basis precedence"
    In [`MPSKit.resolve_environment_solver`](@ref), an explicit `basis` passed via
    `alg_environments(; basis = ...)`, `environments(...; basis = ...)`,
    `recalculate!(...; basis = ...)`, or a concrete solver (e.g. `GMRES(; basis = ...)`) always
    takes precedence over `MPSKIT_KRYLOV_BASIS_STORAGE` and the device default (`OrthonormalBasisSpec()`).

!!! note "GPU VRAM usage"
    With `krylovdim = 10` on GPU, the device-resident `StridedBasis` allocates one contiguous
    `(n, krylovdim + 1)` buffer reused across GMRES restarts. Pass an explicit smaller
    `krylovdim` (via `alg_environments(; krylovdim = K)` so `VUMPS` rebuilds also honor `K`) to
    lower peak VRAM further. To offload the Krylov basis to pinned host memory
    ([`HostStagedBasisSpec`](@ref MPSKit.HostStagedBasisSpec)), both the toggle
    (`MPSKIT_KRYLOV_BASIS_STORAGE=1` / [`set_krylov_basis_storage!`](@ref)) **and** environments
    built with `storage = HostEnvStorage(...)` are required; the default `DiskStorage` selects
    `MmapBasisSpec`, which falls back to `OrthonormalBasisSpec` for device vectors.
"""
function alg_environments(
        ::Type{T} = eltype;
        tol = default_tol(T), maxiter = maxiter, verbosity = 0, krylovdim = nothing, eager = true,
        dynamic_tols = dynamic_tols, tol_min = default_tol_min(T), tol_max = tol_max,
        tol_factor = envs_tolfactor, basis = nothing
    ) where {T <: Number}
    kw = (; tol, maxiter, verbosity, eager)
    isnothing(krylovdim) || (kw = (; kw..., krylovdim))
    isnothing(basis) || (kw = (; kw..., basis))
    alg = DefaultAlgorithm(; kw...)
    return dynamic_tols ? DynamicTol(alg, tol_min, max(tol_max, tol_min), tol_factor) : alg
end

function alg_expsolve(
        ::Type{T} = eltype;
        tol = default_tol(T), maxiter = maxiter, verbosity = 0, ishermitian = true,
        eager::Bool = true, krylovdim = krylovdim
    ) where {T <: Number}
    return ishermitian ? Lanczos(; tol, maxiter, krylovdim, eager, verbosity) :
        Arnoldi(; tol, maxiter, krylovdim, eager, verbosity)
end

"""
   const scheduler

The current settings for multi-threading, typically used to parallelize over unitcells.
This value is best controlled using [`set_scheduler!`](@ref).
"""
const scheduler = Ref{Scheduler}()

"""
    set_scheduler!([scheduler]; kwargs...)

Set the `OhMyThreads` multi-threading scheduler parameters.

The function either accepts a `scheduler` as an `OhMyThreads.Scheduler` or as a symbol where the corresponding parameters are specified as keyword arguments.
For a detailed description of all schedulers and their keyword arguments consult the [`OhMyThreads` documentation](https://juliafolds2.github.io/OhMyThreads.jl/stable/refs/api/#Schedulers).
"""
function set_scheduler!(sc = OhMyThreads.Implementation.NotGiven(); kwargs...)
    if isempty(kwargs) && sc isa OhMyThreads.Implementation.NotGiven
        # default value: Serial if single-threaded, Dynamic otherwise
        scheduler[] = Threads.nthreads() == 1 ? SerialScheduler() : DynamicScheduler()
    else
        scheduler[] = OhMyThreads.Implementation._scheduler_from_userinput(sc; kwargs...)
    end
    return scheduler[]
end

"""
    const buffering

Whether local updates serve their scratch space from a dedicated allocator.

This is a compile-time preference, best controlled using [`set_buffering!`](@ref).
"""
const buffering = @load_preference("buffering", true)::Bool

"""
    set_buffering!(b::Bool)

Enable or disable dedicated scratch space for local updates.

When enabled - the default - the tensor contractions of a local update serve their intermediates
from an allocator that bypasses Julia's memory manager, which cuts both the allocation count and the
garbage-collection time substantially. Disabling it trades that back for lower memory use, which is
worthwhile when memory rather than time is the binding constraint.

This only affects CPU host memory (`BufferAllocator`). When `MPSKitCUDAExt` is loaded,
`CuArray` storage always uses the stateless `TensorOperations.CUDAAllocator{M, M, M}()`
under every scheduler regardless of `buffering`, freeing temporaries eagerly via
`unsafe_free!`; graph-captured operators use their own dedicated `CUDABufferAllocator`s.
See [`MPSKit.default_allocator`](@ref).

!!! note
    This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml` and is
    read when MPSKit is compiled, so Julia has to be restarted for a change to take effect.
"""
function set_buffering!(b::Bool)
    @set_preferences!("buffering" => b)
    @info "Buffering set to $b; restart Julia for this to take effect."
    return b
end

# Lock-free read, generation-invalidated lazy cache for `MPSKIT_*` runtime configuration.
# Readers perform two atomic loads (pointer-sized, zero allocation, zero lock) and hit the fast
# path unless `reload_config!()` or a `set_*!` setter has bumped `_CONFIG_GENERATION`.
# `compute` runs lazily outside `_CONFIG_LOCK` so invalid `ENV` values still throw at the
# specific accessor call site rather than at `reload_config!()` or package load, and nested
# accessor calls cannot deadlock.
const _CONFIG_LOCK = ReentrantLock()
const _CONFIG_GENERATION = Threads.Atomic{UInt64}(UInt64(1))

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

const _CACHE_ENV_DIR = _CachedConfig{String}("")
const _CACHE_ENV_STORAGE = _CachedConfig{Symbol}(:__unset__)
const _CACHE_KRYLOV_BASIS_STORAGE = _CachedConfig{Symbol}(:__unset__)
const _CACHE_VERBOSITY = _CachedConfig{Int}(1)
const _CACHE_KRYLOV_BASIS_RAM_FRAC = _CachedConfig{Float64}(-1.0)
const _CACHE_KRYLOV_BASIS_HOST_FRAC = _CachedConfig{Float64}(-1.0)
const _CACHE_KRYLOV_BASIS_POOL_SLOTS = _CachedConfig{Int}(-1)
const _CACHE_DEVICE_KRYLOV_BASIS = _CachedConfig{Symbol}(:__unset__)
const _CACHE_STRIDED_BASIS_CHUNK_COLS = _CachedConfig{Int}(-1)
const _CACHE_CUDA_GRAPH = _CachedConfig{Int8}(Int8(-1))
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
const _CACHE_TK_CACHE_TRIM_BYTES = _CachedConfig{Int}(-1)
const _CACHE_TK_DEVICE_CACHE_TRIM_BYTES = _CachedConfig{Int}(-1)
const _CACHE_VUMPS_TOL_SCHEDULE = _CachedConfig{Symbol}(:__unset__)
const _CACHE_EXACT_SVD_TOL = _CachedConfig{Float64}(-1.0)
const _CACHE_MEMLOG_ENABLED = _CachedConfig{Int8}(Int8(-1))
const _CACHE_MEMLOG = _CachedConfig{Union{Nothing, Bool, String}}(nothing)

# Looking up a preference is slow compared to the creation of small environments, so the ones that are
# read at runtime are cached: read on first use, and updated by their setters.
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

function cached_preference(cache::Ref{Union{Nothing, Bool}}, key::String, default::Bool)
    value = cache[]
    value === nothing || return value
    raw = Preferences.load_preference(@__MODULE__, key, default)
    value = _parse_bool_setting(raw, "preference `$key`")
    cache[] = value
    return value
end

"""
    envdir() -> String

The directory in which [`MPSKit.DiskStorage`](@ref) creates its memory-mapped scratch files by
default.

Precedence:
1. Environment variable `MPSKIT_ENV_DIR` (if set and non-empty).
2. `"envdir"` LocalPreference (set via [`set_envdir!`](@ref) or
   [`MPSKit.set_default_tmpdir_path!`](@ref)).
3. `tempdir()` (on SLURM clusters, `TMPDIR` typically points to node-local scratch).

!!! warning
    Disk-backed environments only relieve memory if this directory is on an actual disk, preferably
    a node-local one on clusters. In particular, `/tmp` is a memory-backed `tmpfs` on some systems,
    in which case the scratch files take up just as much memory as regular environments would.
"""
@inline _cached_env_dir()::String = _get_cached_config(_CACHE_ENV_DIR) do
    String(get(ENV, "MPSKIT_ENV_DIR", ""))
end

function envdir()
    dir = _cached_env_dir()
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
    isempty(_cached_env_dir()) || return true
    dir = cached_preference(ENVDIR_PREFERENCE, "envdir", "")
    return !isempty(dir)
end

# Linux statfs(2) filesystem magic numbers (`f_type`) for classifying `envdir()`.
const _FS_MAGIC_TMPFS = Int64(0x01021994)
const _FS_MAGIC_RAMFS = Int64(0x858458f6)
const _FS_MAGIC_NFS = Int64(0x6969)
const _FS_MAGIC_LUSTRE = Int64(0x0bd00bd0)
const _FS_MAGIC_CEPH = Int64(0x00c36400)
const _FS_MAGIC_GPFS = Int64(0x47504653)
const _FS_MAGIC_CIFS = Int64(0xff534d42)
const _FS_MAGIC_SMB2 = Int64(0xfe534d42)
const _FS_MAGIC_FUSE = Int64(0x65735546) # FUSE / fuseblk / fuse.* (e.g. fuse.ceph-fuse)

# Optional test overrides.
# `_ENVDIR_FSTYPE_OVERRIDE`: when non-nothing, directly returns that Symbol (`:local`, `:tmpfs`, `:network`, `:unknown`).
# `_STATFS_F_TYPE_OVERRIDE`: when non-nothing, an `Integer` or callable `dir -> Union{Nothing, Int64}` mocking `statfs(2)`.
# `_PROC_SELF_MOUNTINFO`: path to mountinfo table (defaults to `"/proc/self/mountinfo"`).
const _ENVDIR_FSTYPE_OVERRIDE = Ref{Union{Nothing, Symbol}}(nothing)
const _STATFS_F_TYPE_OVERRIDE = Ref{Any}(nothing)
const _PROC_SELF_MOUNTINFO = Ref("/proc/self/mountinfo")
const _ENVDIR_FSTYPE_CACHE = Ref{Tuple{String, Symbol}}(("", :uninit))
const _ENVDIR_FSSUBTYPE_CACHE = Ref{Tuple{String, String}}(("", ""))
const _ENVDIR_FSTYPE_LOGGED = Threads.Atomic{Bool}(false)

function _classify_statfs_magic(f_type::Integer)::Symbol
    ft = Int64(f_type)
    (ft == _FS_MAGIC_TMPFS || ft == _FS_MAGIC_RAMFS) && return :tmpfs
    (
        ft == _FS_MAGIC_NFS || ft == _FS_MAGIC_LUSTRE || ft == _FS_MAGIC_CEPH ||
            ft == _FS_MAGIC_GPFS || ft == _FS_MAGIC_CIFS || ft == _FS_MAGIC_SMB2 ||
            ft == _FS_MAGIC_FUSE
    ) && return :network
    return :local
end

function _unescape_mountinfo_path(s::AbstractString)::String
    occursin('\\', s) || return String(s)
    s2 = replace(
        String(s),
        "\\040" => " ",
        "\\011" => "\t",
        "\\012" => "\n",
        "\\043" => "#",
        "\\134" => "\\",
    )
    return s2
end

# Look up the filesystem type (and subtype, e.g. `"fuse.ceph-fuse"`, `"fuseblk"`, `"ext4"`)
# backing `path` via longest-prefix match in `/proc/self/mountinfo` (or a test fixture).
function _mountinfo_fstype(
        path::AbstractString, mountinfo_path::AbstractString = _PROC_SELF_MOUNTINFO[]
    )::Union{Nothing, String}
    if !Sys.islinux() && mountinfo_path == "/proc/self/mountinfo"
        return nothing
    end
    isfile(mountinfo_path) || return nothing
    p = abspath(String(path))
    if mountinfo_path == "/proc/self/mountinfo"
        probe = p
        while !ispath(probe)
            parent = dirname(probe)
            parent == probe && break
            probe = parent
        end
        if ispath(probe)
            rp = try
                realpath(probe)
            catch
                probe
            end
            if rp != probe
                p = probe == p ? rp : joinpath(rp, relpath(p, probe))
            end
        end
    end
    p = p == "/" ? "/" : rstrip(p, '/')
    best_len = -1
    best_fs = nothing
    try
        open(mountinfo_path, "r") do io
            for line in eachline(io)
                tokens = split(line)
                sep = findfirst(==("-"), tokens)
                (sep === nothing || sep < 6 || sep + 1 > length(tokens)) && continue
                mp = _unescape_mountinfo_path(tokens[5])
                mp = mp == "/" ? "/" : rstrip(mp, '/')
                matched = (mp == "/") || (p == mp) || startswith(p, mp * "/")
                if matched && ncodeunits(mp) >= best_len
                    best_len = ncodeunits(mp)
                    best_fs = String(tokens[sep + 1])
                end
            end
        end
    catch
        return nothing
    end
    return best_fs
end

# Classify a `/proc/self/mountinfo` fstype string (including FUSE subtypes like `"fuse.ceph-fuse"`
# and `"fuseblk"`). Returns `:tmpfs`, `:network`, or `nothing` (defer to `statfs`).
function _classify_mountinfo_fstype(fstype::AbstractString)::Union{Nothing, Symbol}
    fs = lowercase(strip(fstype))
    isempty(fs) && return nothing
    (fs == "tmpfs" || fs == "ramfs") && return :tmpfs
    (fs == "fuse" || fs == "fuseblk" || startswith(fs, "fuse.")) && return :network
    (
        fs in (
            "nfs", "nfs4", "lustre", "ceph", "gpfs", "cifs", "smb", "smb2", "smb3",
            "panfs", "glusterfs", "beegfs", "pvfs2", "9p",
        )
    ) && return :network
    return nothing
end

# Query Linux `statfs(path, &buf)` and return `f_type` (`Clong`, first field of `struct statfs`
# on Linux x86_64/aarch64/ppc64le), or `nothing` on error / non-Linux.
function _statfs_f_type(path::AbstractString)::Union{Nothing, Int64}
    ov = _STATFS_F_TYPE_OVERRIDE[]
    if ov !== nothing
        ov isa Integer && return Int64(ov)
        r = ov(path)
        return r === nothing ? nothing : Int64(r)
    end
    @static if Sys.islinux()
        p = abspath(String(path))
        while !ispath(p)
            parent = dirname(p)
            parent == p && break
            p = parent
        end
        buf = zeros(UInt8, 128)
        rc = GC.@preserve buf ccall(:statfs, Cint, (Cstring, Ptr{Cvoid}), p, pointer(buf))
        rc == 0 || return nothing
        ft = GC.@preserve buf unsafe_load(Ptr{Clong}(pointer(buf)))
        return Int64(ft)
    else
        return nothing
    end
end

function _detect_envdir_fstype_and_subtype(dir::AbstractString)::Tuple{Symbol, String}
    ov = _ENVDIR_FSTYPE_OVERRIDE[]
    ov !== nothing && return (ov, "")
    sub = something(_mountinfo_fstype(dir), "")
    mount_kind = isempty(sub) ? nothing : _classify_mountinfo_fstype(sub)
    ft = _statfs_f_type(dir)
    magic_kind = ft === nothing ? :unknown : _classify_statfs_magic(ft)
    if magic_kind === :tmpfs || mount_kind === :tmpfs
        return (:tmpfs, sub)
    elseif magic_kind === :network || mount_kind === :network
        return (:network, sub)
    elseif magic_kind === :local
        return (:local, sub)
    end
    return (:unknown, sub)
end

function _detect_envdir_fstype(dir::AbstractString)::Symbol
    return _detect_envdir_fstype_and_subtype(dir)[1]
end

"""
    envdir_fstype(dir::AbstractString = envdir()) -> Symbol

Classify the filesystem backing `dir` via `statfs(2)` `f_type` and `/proc/self/mountinfo`:
- `:tmpfs` — RAM-backed (`tmpfs` / `ramfs`); disk offload gives NO memory relief.
- `:network` — network or FUSE filesystem (`NFS`, `Lustre`, `Ceph`, `GPFS`, `CIFS`/`SMB2`,
  `FUSE` / `fuseblk` / `fuse.*` such as `fuse.ceph-fuse`).
- `:local` — real local disk (e.g. `ext4`, `xfs`, `btrfs`, NVMe scratch).
- `:unknown` — `statfs` unavailable or failed (e.g. non-Linux).

Result is cached per directory path and logged once at `MPSKIT_VERBOSITY >= 2` or when
`MPSKIT_MEMLOG` is enabled. Warns once if `dir` is on `tmpfs`/`ramfs`.
"""
function envdir_fstype(dir::AbstractString = envdir())::Symbol
    ov = _ENVDIR_FSTYPE_OVERRIDE[]
    ov !== nothing && return ov
    d = String(dir)
    cached_d, cached_t = _ENVDIR_FSTYPE_CACHE[]
    if cached_t !== :uninit && cached_d == d
        return cached_t
    end
    kind, sub = _detect_envdir_fstype_and_subtype(d)
    _ENVDIR_FSTYPE_CACHE[] = (d, kind)
    _ENVDIR_FSSUBTYPE_CACHE[] = (d, sub)
    if kind === :tmpfs
        @warn "MPSKit envdir $(repr(d)) is on a RAM-backed filesystem (`tmpfs`/`ramfs`); disk-backed environments and Krylov bases will NOT relieve host memory. Set `MPSKIT_ENV_DIR` (or `MPSKit.set_default_tmpdir_path!(dir)`) to a node-local disk (on SLURM, `TMPDIR` usually points to node-local scratch)." _id = (:mpskit_envdir_tmpfs, d) maxlog = 1
    end
    if (_memory_log_verbosity() >= 2 || memlog_enabled()) && !Threads.atomic_xchg!(_ENVDIR_FSTYPE_LOGGED, true)
        @info "MPSKit envdir filesystem" dir = d fstype = kind subtype = sub configured = envdir_configured()
    end
    return kind
end

"""
    envdir_fs_subtype(dir::AbstractString = envdir()) -> String

Return the `/proc/self/mountinfo` filesystem type/subtype backing `dir` (e.g. `"fuse.ceph-fuse"`,
`"fuseblk"`, `"ext4"`), or `""` if unavailable or overridden via `_ENVDIR_FSTYPE_OVERRIDE`.
"""
function envdir_fs_subtype(dir::AbstractString = envdir())::String
    _ENVDIR_FSTYPE_OVERRIDE[] !== nothing && return ""
    d = String(dir)
    cached_d, cached_t = _ENVDIR_FSTYPE_CACHE[]
    if cached_t !== :uninit && cached_d == d
        sub_d, sub = _ENVDIR_FSSUBTYPE_CACHE[]
        sub_d == d && return sub
    end
    envdir_fstype(d)
    sub_d, sub = _ENVDIR_FSSUBTYPE_CACHE[]
    return sub_d == d ? sub : ""
end

"""
    envdir_usable_for_auto_disk() -> Bool

Whether `envdir()` is a usable disk-backed target for automatic offload decisions:
- `false` when `envdir_fstype()` is `:tmpfs` (RAM-backed; gives no memory relief).
- `true` when explicitly configured (`envdir_configured() == true`) and not `:tmpfs`.
- When unconfigured (falling back to `tempdir()`), `true` iff `envdir_fstype()` is `:local`
  (never `:tmpfs` or `:network` unprompted).
"""
function envdir_usable_for_auto_disk()::Bool
    kind = envdir_fstype()
    kind === :tmpfs && return false
    envdir_configured() && return true
    return kind === :local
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
    env = _get_cached_config(_CACHE_ENV_STORAGE) do
        raw = get(ENV, "MPSKIT_ENV_STORAGE", "")
        isempty(raw) && return :__unset__
        k = lowercase(strip(raw))
        k in ("disk", "memory") ||
            throw(ArgumentError("invalid environment storage `$k`, expected `disk` or `memory`"))
        return Symbol(k)
    end
    env === :__unset__ || return env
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

function _parse_krylov_basis_storage_setting(raw, source::AbstractString)::Symbol
    raw isa Bool && return raw ? :on : :off
    raw isa Symbol && raw in (:auto, :on, :off, :disk) && return raw
    if raw isa AbstractString
        val = lowercase(strip(raw))
        val == "auto" && return :auto
        val == "disk" && return :disk
        val in ("1", "true", "yes", "on") && return :on
        val in ("0", "false", "no", "off") && return :off
    end
    throw(
        ArgumentError(
            "invalid $source value $(repr(raw)), expected :auto/:on/:off/:disk, a Bool, or one of \"auto\", \"disk\", \"true\", \"false\", \"1\", \"0\", \"yes\", \"no\", \"on\", \"off\""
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

# Host memory limits (cgroup / SLURM aware)
# ----------------------------------------
# Path overrides (internal; used by tests to mock `/proc/self/cgroup` and `/sys/fs/cgroup`).
const _CGROUP_ROOT = Ref("/sys/fs/cgroup")
const _PROC_SELF_CGROUP = Ref("/proc/self/cgroup")
# cgroup v1 reports "unlimited" as a huge page-rounded value (≈ 2^63).
const _CGROUP_UNLIMITED_THRESHOLD = Int64(1) << 60

function _read_cgroup_bytes(path::AbstractString)::Union{Nothing, Int64}
    raw = try
        isfile(path) || return nothing
        strip(read(path, String))
    catch
        return nothing
    end
    (isempty(raw) || raw == "max") && return nothing
    v = tryparse(Int64, raw)
    (isnothing(v) || v <= 0 || v >= _CGROUP_UNLIMITED_THRESHOLD) && return nothing
    return v
end

# Candidate cgroup directories (leaf first, then ancestors, then the namespace root) for the
# controller file `fname` (`memory.max` on v2, `memory/memory.limit_in_bytes` on v1).
function _cgroup_dirs(v1::Bool)::Vector{String}
    root = _CGROUP_ROOT[]
    base = v1 ? joinpath(root, "memory") : root
    rels = String[]
    try
        if isfile(_PROC_SELF_CGROUP[])
            for line in eachline(_PROC_SELF_CGROUP[])
                parts = split(line, ':'; limit = 3)
                length(parts) == 3 || continue
                if v1 ? ("memory" in split(parts[2], ',')) : (parts[1] == "0" && isempty(parts[2]))
                    push!(rels, String(parts[3]))
                end
            end
        end
    catch
    end
    dirs = String[]
    for rel in rels
        p = rstrip(rel, '/')
        while !isempty(p)
            push!(dirs, base * p)
            p = String(dirname(p))
            p == "/" && break
        end
    end
    push!(dirs, base)
    return unique!(dirs)
end

function _cgroup_file_min(fname::AbstractString, v1::Bool)::Union{Nothing, Int64}
    best = nothing
    for d in _cgroup_dirs(v1)
        v = _read_cgroup_bytes(joinpath(d, fname))
        isnothing(v) && continue
        best = isnothing(best) ? v : min(best, v)
    end
    return best
end

"""
    _cgroup_memory_limit_bytes() -> Union{Nothing, Int64}

Memory limit of the enclosing cgroup: the minimum of `memory.max` (cgroup v2) over the process
cgroup and its ancestors, or of `memory.limit_in_bytes` (cgroup v1). `nothing` when unlimited or
unavailable.
"""
function _cgroup_memory_limit_bytes()::Union{Nothing, Int64}
    v2 = _cgroup_file_min("memory.max", false)
    isnothing(v2) || return v2
    return _cgroup_file_min("memory.limit_in_bytes", true)
end

# Current cgroup memory usage (`memory.current` on v2, `memory.usage_in_bytes` on v1) of the
# cgroup that sets the limit (leaf-most cgroup reporting a usage).
function _cgroup_memory_usage_bytes()::Union{Nothing, Int64}
    for (fname, v1) in (("memory.current", false), ("memory.usage_in_bytes", true))
        for d in _cgroup_dirs(v1)
            v = _read_cgroup_bytes(joinpath(d, fname))
            isnothing(v) || return v
        end
    end
    return nothing
end

"""
    _slurm_memory_limit_bytes() -> Union{Nothing, Int64}

SLURM job memory limit from `SLURM_MEM_PER_NODE` (MiB), or `SLURM_MEM_PER_CPU` (MiB) times
`SLURM_CPUS_ON_NODE`. `nothing` when unset, zero or unparsable.
"""
function _slurm_memory_limit_bytes()::Union{Nothing, Int64}
    mb = tryparse(Int64, strip(get(ENV, "SLURM_MEM_PER_NODE", "")))
    if isnothing(mb) || mb <= 0
        per_cpu = tryparse(Int64, strip(get(ENV, "SLURM_MEM_PER_CPU", "")))
        ncpu = tryparse(Int64, strip(get(ENV, "SLURM_CPUS_ON_NODE", "")))
        (isnothing(per_cpu) || isnothing(ncpu) || per_cpu <= 0 || ncpu <= 0) && return nothing
        mb = per_cpu * ncpu
    end
    return mb * Int64(1024)^2
end

"""
    _host_memory_limit_bytes() -> Int64

Effective host memory limit of this process: `min(cgroup limit, SLURM limit, Sys.total_memory())`.
Use this (or [`_host_available_memory_bytes`](@ref)) instead of `Sys.total_memory()` /
`Sys.free_memory()` for all host-RAM sizing decisions, since on cluster nodes the job is confined
to a cgroup much smaller than the node.
"""
function _host_memory_limit_bytes()::Int64
    lim = Int64(Sys.total_memory())
    cg = _cgroup_memory_limit_bytes()
    isnothing(cg) || (lim = min(lim, cg))
    sl = _slurm_memory_limit_bytes()
    isnothing(sl) || (lim = min(lim, sl))
    _log_host_memory_limit_once(lim, cg, sl)
    return lim
end

"""
    _host_available_memory_bytes() -> Int64

Host memory still available to this process: `min(Sys.free_memory(), limit - used)` where `limit`
is [`_host_memory_limit_bytes`](@ref) and `used` is the cgroup usage (`memory.current`) when a
cgroup/SLURM limit applies, else the process RSS (`Sys.maxrss()` is not used, it is a peak).
"""
function _host_available_memory_bytes()::Int64
    free = Int64(Sys.free_memory())
    lim = _host_memory_limit_bytes()
    lim >= Int64(Sys.total_memory()) && return free
    used = _cgroup_memory_usage_bytes()
    if isnothing(used)
        used = _self_rss_bytes()
    end
    return max(Int64(0), min(free, lim - used))
end

function _self_rss_bytes()::Int64
    @static if Sys.islinux()
        try
            for line in eachline("/proc/self/status")
                if startswith(line, "VmRSS:")
                    kb = tryparse(Int64, split(line)[2])
                    isnothing(kb) || return kb * 1024
                end
            end
        catch
        end
    end
    return Int64(0)
end

# Memory-sizing diagnostics are logged when the effective verbosity is `>= 2` (default `1`).
# Honors task-local `with_verbosity` overrides (`:mpskit_verbosity`) over `MPSKIT_VERBOSITY`.
@inline function _memory_log_verbosity()::Int
    tls = current_task().storage
    if tls !== nothing && haskey(tls, :mpskit_verbosity)
        return tls[:mpskit_verbosity]::Int
    end
    return _get_cached_config(_CACHE_VERBOSITY) do
        v = tryparse(Int, strip(get(ENV, "MPSKIT_VERBOSITY", "")))
        return isnothing(v) ? 1 : v
    end
end

const _HOST_MEMORY_LIMIT_LOGGED = Threads.Atomic{Bool}(false)
function _log_host_memory_limit_once(lim, cg, sl)::Nothing
    _memory_log_verbosity() >= 2 || return nothing
    Threads.atomic_xchg!(_HOST_MEMORY_LIMIT_LOGGED, true) && return nothing
    fmt(x) = isnothing(x) ? "none" : Base.format_bytes(x)
    @info "MPSKit host memory limit: $(Base.format_bytes(lim)) (cgroup: $(fmt(cg)), SLURM: $(fmt(sl)), Sys.total_memory: $(Base.format_bytes(Sys.total_memory())))"
    return nothing
end

const _DEFAULT_KRYLOV_BASIS_RAM_FRACTION = 0.5

"""
    krylov_basis_ram_fraction() -> Float64

Fraction of free host RAM ([`_host_available_memory_bytes`](@ref), i.e. cgroup/SLURM aware)
above which
[`krylov_basis_storage_mode`](@ref)` === :auto` switches a host-staged GPU Krylov basis from
pinned host RAM (`disk = false`) to file-backed mmap (`disk = true`, when `MPSKIT_ENV_DIR` is
set). Defaults to `0.5`.

Controlled by `MPSKIT_KRYLOV_BASIS_RAM_FRACTION` (takes precedence) or the
`"krylov_basis_ram_fraction"` preference via [`set_krylov_basis_ram_fraction!`](@ref).
"""
function krylov_basis_ram_fraction()::Float64
    env = _get_cached_config(_CACHE_KRYLOV_BASIS_RAM_FRAC) do
        raw = get(ENV, "MPSKIT_KRYLOV_BASIS_RAM_FRACTION", "")
        isempty(raw) && return -1.0
        return _parse_host_fraction_setting(raw, "`MPSKIT_KRYLOV_BASIS_RAM_FRACTION`")
    end
    env >= 0.0 && return env
    cached = KRYLOV_BASIS_RAM_FRACTION_PREFERENCE[]
    cached === nothing || return cached
    raw = Preferences.load_preference(@__MODULE__, "krylov_basis_ram_fraction", _DEFAULT_KRYLOV_BASIS_RAM_FRACTION)
    val = _parse_host_fraction_setting(raw, "preference `krylov_basis_ram_fraction`")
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

const _DEFAULT_KRYLOV_BASIS_HOST_FRACTION = 0.35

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
    env = _get_cached_config(_CACHE_KRYLOV_BASIS_HOST_FRAC) do
        raw = get(ENV, "MPSKIT_KRYLOV_BASIS_HOST_FRACTION", "")
        isempty(raw) && return -1.0
        return _parse_host_fraction_setting(raw, "`MPSKIT_KRYLOV_BASIS_HOST_FRACTION`")
    end
    env >= 0.0 && return env
    cached = KRYLOV_BASIS_HOST_FRACTION_PREFERENCE[]
    cached === nothing || return cached
    raw = Preferences.load_preference(@__MODULE__, "krylov_basis_host_fraction", _DEFAULT_KRYLOV_BASIS_HOST_FRACTION)
    val = _parse_host_fraction_setting(raw, "preference `krylov_basis_host_fraction`")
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
    env = _get_cached_config(_CACHE_KRYLOV_BASIS_POOL_SLOTS) do
        raw = get(ENV, "MPSKIT_KRYLOV_BASIS_POOL_SLOTS", "")
        isempty(raw) && return -1
        return _parse_pool_slots_setting(raw, "`MPSKIT_KRYLOV_BASIS_POOL_SLOTS`")
    end
    env >= 0 && return env
    cached = KRYLOV_BASIS_POOL_SLOTS_PREFERENCE[]
    cached === nothing || return cached
    raw = Preferences.load_preference(@__MODULE__, "krylov_basis_pool_slots", 2)
    val = _parse_pool_slots_setting(raw, "preference `krylov_basis_pool_slots`")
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
    env = _get_cached_config(_CACHE_DEVICE_KRYLOV_BASIS) do
        raw = strip(get(ENV, "MPSKIT_DEVICE_KRYLOV_BASIS", ""))
        isempty(raw) && return :__unset__
        k = lowercase(raw)
        k in ("strided", "orthonormal") ||
            throw(ArgumentError("invalid device Krylov basis `$k`, expected `strided` or `orthonormal`"))
        return Symbol(k)
    end
    env === :__unset__ || return env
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

const _DEFAULT_STRIDED_BASIS_CHUNK_COLS = 1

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
    env = _get_cached_config(_CACHE_STRIDED_BASIS_CHUNK_COLS) do
        raw = strip(get(ENV, "MPSKIT_STRIDED_BASIS_CHUNK_COLS", ""))
        isempty(raw) && return -1
        return _parse_chunk_cols_setting(raw, "`MPSKIT_STRIDED_BASIS_CHUNK_COLS`")
    end
    env >= 0 && return env
    cached = STRIDED_BASIS_CHUNK_COLS_PREFERENCE[]
    cached === nothing || return cached
    raw = Preferences.load_preference(
        @__MODULE__, "strided_basis_chunk_cols", _DEFAULT_STRIDED_BASIS_CHUNK_COLS
    )
    val = _parse_chunk_cols_setting(raw, "preference `strided_basis_chunk_cols`")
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
    env = _get_cached_config(_CACHE_CUDA_GRAPH) do
        raw = get(ENV, "MPSKIT_CUDA_GRAPH", "")
        isempty(raw) && return Int8(-1)
        return _parse_bool_setting(raw, "`MPSKIT_CUDA_GRAPH`") ? Int8(1) : Int8(0)
    end
    return env >= Int8(0) ? (env != Int8(0)) : graph_capture[]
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

function _parse_prepare_mode(raw, source::AbstractString)::Symbol
    s = lowercase(strip(String(raw)))
    s in ("auto", "never", "always") ||
        throw(ArgumentError("invalid $source value $(repr(raw)), expected :auto, :never, or :always"))
    return Symbol(s)
end

"""
    prepare_mode() -> Symbol

Return the effective operator-preparation policy (`:auto`, `:never`, or `:always`).
Reads `ENV["MPSKIT_PREPARE"]` if set and non-empty (validating it), otherwise `Defaults.prepare[]`.
See [`prepare`](@ref) and [`set_prepare!`](@ref).
"""
@inline function prepare_mode()::Symbol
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

function _parse_krylov_scratch_mode(raw, source::AbstractString)::Symbol
    raw === :auto && return :auto
    raw === :off && return :off
    s = lowercase(strip(String(raw)))
    s in ("auto", "off") ||
        throw(ArgumentError("invalid $source value $(repr(raw)), expected :auto or :off"))
    return Symbol(s)
end

"""
    krylov_scratch_mode() -> Symbol

Return the effective Krylov scratch policy (`:auto` or `:off`). Reads
`ENV["MPSKIT_KRYLOV_SCRATCH"]` if set and non-empty (validating it), otherwise
`Defaults.krylov_scratch[]`. See [`krylov_scratch`](@ref) and [`set_krylov_scratch!`](@ref).
"""
@inline function krylov_scratch_mode()::Symbol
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
const transfer_blockwise_chunks = Ref{Int}(8)
const transfer_blockwise_min_bytes = Ref{Int}(1 << 20)
const transfer_blockwise_vram_fraction = Ref{Float64}(0.5)

function _parse_transfer_blockwise_mode(raw, source::AbstractString)::Symbol
    s = lowercase(strip(String(raw)))
    s in ("auto", "off", "always") ||
        throw(ArgumentError("invalid $source value $(repr(raw)), expected :auto, :off, or :always"))
    return Symbol(s)
end

"""
    transfer_blockwise_mode() -> Symbol

Return the effective blockwise transfer policy (`:auto`, `:off`, or `:always`).
Reads `ENV["MPSKIT_TRANSFER_BLOCKWISE"]` if set and non-empty, otherwise
`Defaults.transfer_blockwise[]`.
"""
@inline function transfer_blockwise_mode()::Symbol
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
function transfer_chunk_count()::Int
    env = _get_cached_config(_CACHE_TRANSFER_CHUNKS) do
        _parse_int_env_warn("MPSKIT_TRANSFER_CHUNKS", 1)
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
function transfer_min_bytes()::Int
    env = _get_cached_config(_CACHE_TRANSFER_MIN_BYTES) do
        _parse_int_env_warn("MPSKIT_TRANSFER_MIN_BYTES", 0)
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
function transfer_blockwise_vram_frac()::Float64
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
accepted as an alias for `on`) or [`set_derivative_blockwise!`](@ref),
`MPSKIT_DERIVATIVE_CHUNKS` (default `8`), `MPSKIT_DERIVATIVE_MIN_BYTES` (default `1 MiB`),
and `MPSKIT_DERIVATIVE_VRAM_FRACTION` (default `0.25`).
"""
const derivative_blockwise = Ref{Symbol}(:auto)
const derivative_blockwise_chunks = Ref{Int}(8)
const derivative_blockwise_min_bytes = Ref{Int}(1 << 20)
const derivative_blockwise_vram_fraction = Ref{Float64}(0.25)

function _parse_derivative_blockwise_mode(raw, source::AbstractString)::Symbol
    s = lowercase(strip(String(raw)))
    s == "always" && return :on
    s in ("auto", "off", "on") ||
        throw(ArgumentError("invalid $source value $(repr(raw)), expected :auto, :on, or :off"))
    return Symbol(s)
end

"""
    derivative_blockwise_mode() -> Symbol

Return the effective blockwise derivative policy (`:auto`, `:on`, or `:off`).
Reads `ENV["MPSKIT_DERIVATIVE_BLOCKWISE"]` if set and non-empty, otherwise
`Defaults.derivative_blockwise[]`.
"""
@inline function derivative_blockwise_mode()::Symbol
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
function derivative_chunk_count()::Int
    env = _get_cached_config(_CACHE_DERIVATIVE_CHUNKS) do
        _parse_int_env_warn("MPSKIT_DERIVATIVE_CHUNKS", 1)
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
function derivative_min_bytes()::Int
    env = _get_cached_config(_CACHE_DERIVATIVE_MIN_BYTES) do
        _parse_int_env_warn("MPSKIT_DERIVATIVE_MIN_BYTES", 0)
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
function derivative_blockwise_vram_frac()::Float64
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

function _parse_cpu_buffer_trim_mode(raw, source::AbstractString)::Symbol
    raw === :auto && return :auto
    raw === :off && return :off
    s = lowercase(strip(String(raw)))
    s in ("auto", "off") ||
        throw(ArgumentError("invalid $source value $(repr(raw)), expected :auto or :off"))
    return Symbol(s)
end

"""
    cpu_buffer_trim_mode() -> Symbol

Return the effective CPU buffer trimming policy (`:auto` or `:off`). Reads
`ENV["MPSKIT_CPU_BUFFER_TRIM"]` if set and non-empty (validating it), otherwise
`Defaults.cpu_buffer_trim[]`. See [`cpu_buffer_trim`](@ref) and [`set_cpu_buffer_trim!`](@ref).
"""
@inline function cpu_buffer_trim_mode()::Symbol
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

function _parse_cpu_temp_allocator_mode(raw, source::AbstractString)::Symbol
    raw === :auto && return :auto
    raw === :gc && return :gc
    raw === :manual && return :manual
    s = lowercase(strip(String(raw)))
    s in ("auto", "gc", "manual") ||
        throw(ArgumentError("invalid $source value $(repr(raw)), expected :auto, :gc, or :manual"))
    return Symbol(s)
end

"""
    cpu_temp_allocator_mode() -> Symbol

Return the effective CPU temporary-allocator policy (`:auto`, `:gc`, or `:manual`). Reads
`ENV["MPSKIT_CPU_TEMP_ALLOCATOR"]` if set and non-empty (validating it), otherwise
`Defaults.cpu_temp_allocator[]`.
"""
@inline function cpu_temp_allocator_mode()::Symbol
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
const tk_cache_trim_bytes = Ref{Int}(256 * 1024 * 1024)
const tk_device_cache_trim_bytes = Ref{Int}(256 * 1024 * 1024)

function _parse_tk_cache_trim_mode(raw, source::AbstractString)::Symbol
    raw === :auto && return :auto
    raw === :off && return :off
    s = lowercase(strip(String(raw)))
    s in ("auto", "off") ||
        throw(ArgumentError("invalid $source value $(repr(raw)), expected :auto or :off"))
    return Symbol(s)
end

"""
    tk_cache_trim_mode() -> Symbol

Return the effective TensorKit weights-cache trimming policy (`:auto` or `:off`). Reads
`ENV["MPSKIT_TK_CACHE_TRIM"]` if set and non-empty (validating it), otherwise
`Defaults.tk_cache_trim[]`.
"""
@inline function tk_cache_trim_mode()::Symbol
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

function _read_nonneg_int_env(env_key::AbstractString, default_val::Int)::Int
    raw = strip(get(ENV, env_key, ""))
    val = isempty(raw) ? default_val : tryparse(Int, raw)
    if val === nothing || val < 0
        throw(ArgumentError("invalid $env_key=$(repr(raw)), expected non-negative Int"))
    end
    return val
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
    env = _get_cached_config(_CACHE_TK_CACHE_TRIM_BYTES) do
        raw = strip(get(ENV, "MPSKIT_TK_CACHE_TRIM_BYTES", ""))
        isempty(raw) && return -1
        return _read_nonneg_int_env("MPSKIT_TK_CACHE_TRIM_BYTES", 0)
    end
    return env >= 0 ? env : tk_cache_trim_bytes[]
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
    const vumps_tol_schedule = Ref{Symbol}(:auto)

Default VUMPS subproblem tolerance schedule:
- `:auto` (default): preserve the legacy `eigs_tolfactor`/`envs_tolfactor` convergence quality in
  the tail (`g_global < 1e-2`), damp extreme over-solving in the coarse transient (`g_global >= 1e-2`,
  `tol_floor = min(max(default_tol_min(T), 1e-2 * g_global), 1e-4)` for `alg_eigsolve`/`alg_environments`)
  and in gauging (`tol_floor = min(max(default_tol_min(T), 1e-4 * g_global), 1e-6)`), and skip the
  redundant initial `recalculate!` when `VUMPS` builds fresh environments internally.
- `:legacy`: restore the exact pre-E5b tolerance behavior and unconditional initial
  `recalculate!`.

Note on bitwise identity (`:auto` vs `:legacy` on CPU): the diagonal delta environment
cyclethrough runs unconditionally in both modes. On `Float64`/`ComplexF64`, both modes are
bit-identical once `g_global <= 1e-10` (so the gauge floor clamps to `tol_min = 1e-14`) **and**
environments are passed in (`envs !== nothing`). For `1e-10 < g_global < 1e-2` the gauge floor
remains `1e-4 * g_global` (`100×` looser than `gauge_tolfactor * g_global`), and when
`envs === nothing` the skipped initial `recalculate!` can introduce `O(1e-15..1e-12)` differences.

Controlled by `MPSKIT_VUMPS_TOL_SCHEDULE` (`auto|legacy`, takes precedence) or
[`set_vumps_tol_schedule!`](@ref).
"""
const vumps_tol_schedule = Ref{Symbol}(:auto)

function _parse_vumps_tol_schedule(raw, source::AbstractString)::Symbol
    raw === :auto && return :auto
    raw === :legacy && return :legacy
    s = lowercase(strip(String(raw)))
    s in ("auto", "legacy") ||
        throw(ArgumentError("invalid $source value $(repr(raw)), expected :auto or :legacy"))
    return Symbol(s)
end

"""
    vumps_tol_schedule_mode() -> Symbol

Return the effective VUMPS tolerance schedule policy (`:auto` or `:legacy`). Reads
`ENV["MPSKIT_VUMPS_TOL_SCHEDULE"]` if set and non-empty (validating it), otherwise
`Defaults.vumps_tol_schedule[]`.
"""
@inline function vumps_tol_schedule_mode()::Symbol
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

"""
    tk_device_cache_trim_threshold_bytes() -> Int

Byte threshold above which TensorKit's GPU device tree-transformer caches are cleared when
[`tk_cache_trim_mode`](@ref) is `:auto`. Reads `ENV["MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES"]` if
set and non-empty (validating it), otherwise `Defaults.tk_device_cache_trim_bytes[]`
(default `256 MiB`). Setting `0` clears the device tree caches whenever they are non-empty;
to disable trimming completely, set `MPSKIT_TK_CACHE_TRIM=off`.
"""
function tk_device_cache_trim_threshold_bytes()::Int
    env = _get_cached_config(_CACHE_TK_DEVICE_CACHE_TRIM_BYTES) do
        raw = strip(get(ENV, "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES", ""))
        isempty(raw) && return -1
        return _read_nonneg_int_env("MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES", 0)
    end
    return env >= 0 ? env : tk_device_cache_trim_bytes[]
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

function _parse_memlog_env(raw::AbstractString)::Union{Bool, String}
    s = strip(String(raw))
    isempty(s) && return false
    sl = lowercase(s)
    sl in ("0", "false", "no", "off") && return false
    sl in ("1", "true", "yes", "on") && return true
    return String(s)
end

@noinline _memlog_enabled_slow(raw::AbstractString)::Bool = _parse_memlog_env(raw) !== false

const exact_svd_tol_f64 = 1.0e-6
const exact_svd_tol_f32 = 1.0e-4

"""
    exact_svd_tol(T = Float64) -> Float64

Tolerance threshold (in singular-value units `σ` / `‖σ_discarded‖_p`, not `σ²` weights) below
which GPU SVD resolution automatically switches from the fast tiered solver (`TieredGPUSVD`) to
the machine-precision exact solver (`_default_gpu_exact_svd_alg`: Tier-1 CPU LAPACK for small
blocks, cuSOLVER `QRIteration()` for large blocks).

- Default: `1e-6` for `Float64`/`ComplexF64` (`≈ 67 * sqrt(eps(Float64))`, matching the Tier-2
  Gram `cond_guard` so `trunctol`/`truncerror` cutoffs near `sqrt(eps)` bypass both the Gram
  noise floor and Tier-3 `gesvdp` rank-deficient tail noise), `1e-4` for `Float32`/`ComplexF32`
  (tighter than `sqrt(eps(Float32)) ≈ 3.5e-4` because `TieredGPUSVD` defaults to
  `promote_f64 = true` and runs its Gram tier in `Float64`; when `promote_f64 = false`,
  `TieredGPUSVD` refuses native `Float32` Gram directly at `1e-2`), and
  `max(1e-6, 64 * sqrt(eps(real(T))))` for other real precisions.
- Controlled by `ENV["MPSKIT_EXACT_SVD_TOL"]` (parsed as a non-negative finite `Float64`;
  `0` disables automatic exact routing).
"""
@inline function exact_svd_tol(::Type{T} = Float64)::Float64 where {T <: Number}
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

"""
    memlog_enabled() -> Bool

Return whether per-phase memory high-water logging is enabled. Zero-allocation fast path when
`MPSKIT_MEMLOG` is unset and `Defaults.memlog[] === false`.
"""
@inline function memlog_enabled()::Bool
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

"""
    reload_config!()

Invalidate all cached `MPSKIT_*` runtime configuration values so subsequent calls to
configuration accessors lazily re-read `ENV` (and clear [`envdir_fstype`](@ref) caches).
Thread-safe. Call this after mutating `ENV["MPSKIT_*"]` at runtime (for example, inside
`withenv` blocks in tests).
"""
function reload_config!()::Nothing
    @lock _CONFIG_LOCK begin
        _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
        _ENVDIR_FSSUBTYPE_CACHE[] = ("", "")
        Threads.atomic_add!(_CONFIG_GENERATION, UInt64(1))
    end
    return nothing
end

end
