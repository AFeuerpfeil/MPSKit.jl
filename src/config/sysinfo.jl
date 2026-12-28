# Host memory, cgroup, SLURM, and filesystem probing (C9).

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
    return replace(
        String(s),
        "\\040" => " ",
        "\\011" => "\t",
        "\\012" => "\n",
        "\\043" => "#",
        "\\134" => "\\",
    )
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
# Honors task-local `with_verbosity` overrides (`:mpskit_verbosity`) and `with_config(; verbosity=...)`
# over `MPSKIT_VERBOSITY` (cold knob: reads `ENV` directly on each call).
@inline function _memory_log_verbosity()::Int
    tls = current_task().storage
    if tls !== nothing && haskey(tls, :mpskit_verbosity)
        return tls[:mpskit_verbosity]::Int
    end
    ov = _current_config_override(:verbosity)
    ov !== nothing && return _parse_int_override(ov, "with_config(verbosity)")
    v = tryparse(Int, strip(get(ENV, "MPSKIT_VERBOSITY", "")))
    return isnothing(v) ? 1 : v
end

const _HOST_MEMORY_LIMIT_LOGGED = Threads.Atomic{Bool}(false)
function _log_host_memory_limit_once(lim, cg, sl)::Nothing
    _memory_log_verbosity() >= 2 || return nothing
    Threads.atomic_xchg!(_HOST_MEMORY_LIMIT_LOGGED, true) && return nothing
    fmt(x) = isnothing(x) ? "none" : Base.format_bytes(x)
    @info "MPSKit host memory limit: $(Base.format_bytes(lim)) (cgroup: $(fmt(cg)), SLURM: $(fmt(sl)), Sys.total_memory: $(Base.format_bytes(Sys.total_memory())))"
    return nothing
end
