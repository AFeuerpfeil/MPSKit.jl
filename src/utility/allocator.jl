# Scratch space for local updates
# -------------------------------
# The local updates of an MPS algorithm allocate a fair number of intermediates, all of which die
# before the next update. Serving them from an allocator rather than from Julia's memory manager
# keeps them out of the garbage collector's way; which allocator is appropriate depends on where the
# tensors live and on whether more than one task will be sharing it.

"""
    default_allocator(x, scheduler) -> allocator

The allocator that serves the scratch space of local updates on `x`, for work scheduled with
`scheduler`.

`x` is anything with a `storagetype`, typically the state being operated on. Host memory gets a
`TensorOperations.BufferAllocator`, which serves intermediates from a reusable buffer, when a single
task owns the allocator, and a `TensorOperations.ManualAllocator`, which `malloc`s and `free`s them
one by one, when the allocator is shared between tasks - a buffer is not thread-safe, whereas a
manual allocator holds no state at all. Any other storage type falls back on
`TensorOperations.DefaultAllocator`, which allocates through the storage type itself and is
therefore correct on any device, at the cost of leaving intermediates to the garbage collector.
When `MPSKitCUDAExt` is loaded, it overrides `default_allocator` for `CuArray` storage to
unconditionally return the stateless `TensorOperations.CUDAAllocator{M, M, M}()` under every
scheduler, independent of `MPSKit.Defaults.buffering`; temporaries are freed eagerly via
`unsafe_free!`. `MPSKit.Defaults.buffering` now only affects CPU (`BufferAllocator`).
Graph-captured operators allocate and manage their own dedicated `CUDABufferAllocator`s.

Extend this function to serve a storage type that MPSKit does not know about. Dedicated CPU
scratch space can be turned off with `MPSKit.Defaults.set_buffering!`.

!!! warning
    An allocator obtained for a `SerialScheduler` must not be shared between tasks. Sites that spawn
    should pass the scheduler they spawn with, so that the allocator matches the concurrency.
"""
default_allocator(x, scheduler::Scheduler) = default_allocator(storagetype(x), scheduler)

# `Memory` only exists from Julia 1.11, and `BufferAllocator`'s own storage follows suit, so the
# host-storage test is taken from TensorOperations rather than hardcoded
const HostStorage = @static isdefined(Core, :Memory) ? Union{Array, Memory} : Array
# Host byte-buffer storage used by CPU `TensorOperations.BufferAllocator`.
const _HostByteBuffer = @static isdefined(Core, :Memory) ?
    Union{Memory{UInt8}, Vector{UInt8}} : Vector{UInt8}

# Per-allocator accounting for process-wide idle CPU `BufferAllocator` retention budget.
# Each tracked allocator holds an atomic `retained` byte count so `_HOST_RETAINED_BYTES` stays
# exact across repeated `_release_allocator!` calls, buffer resizes, and GC finalization (without
# acquiring locks or allocating inside finalizers).
const _HOST_RETAINED_BYTES = Threads.Atomic{Int64}(Int64(0))

mutable struct _HostAllocAcct
    const retained::Threads.Atomic{Int64}
    no_retain::Bool
end
_HostAllocAcct(; no_retain::Bool = false) =
    _HostAllocAcct(Threads.Atomic{Int64}(Int64(0)), no_retain)

struct _HostAllocFinalizer
    acct::_HostAllocAcct
end
function (f::_HostAllocFinalizer)(_)
    prev = Threads.atomic_xchg!(f.acct.retained, Int64(0))
    prev > 0 && Threads.atomic_sub!(_HOST_RETAINED_BYTES, prev)
    return nothing
end

# Weak registry of MPSKit-owned host `BufferAllocator`s for E2 MEMLOG `host_breakdown`
# and process-wide retained-bytes accounting.
const _TRACKED_HOST_ALLOC_LOCK = ReentrantLock()
const _TRACKED_HOST_ALLOCATORS = WeakKeyDict{Any, _HostAllocAcct}()

@inline _retained_host_buffer_bytes()::Int64 = max(Int64(0), _HOST_RETAINED_BYTES[])

function _ensure_tracked_host_allocator(alloc; no_retain::Bool = false)::_HostAllocAcct
    @lock _TRACKED_HOST_ALLOC_LOCK begin
        existing = get(_TRACKED_HOST_ALLOCATORS, alloc, nothing)
        if existing !== nothing
            no_retain && (existing.no_retain = true)
            return existing
        end
        acct = _HostAllocAcct(; no_retain)
        _TRACKED_HOST_ALLOCATORS[alloc] = acct
        finalizer(_HostAllocFinalizer(acct), alloc)
        return acct
    end
end

@inline function _lookup_host_alloc_acct(alloc)::Union{Nothing, _HostAllocAcct}
    @lock _TRACKED_HOST_ALLOC_LOCK begin
        return get(_TRACKED_HOST_ALLOCATORS, alloc, nothing)
    end
end

function _track_host_buffer_allocator(alloc::A)::A where {A}
    _ensure_tracked_host_allocator(alloc)
    return alloc
end

@inline _mark_allocator_no_retain!(alloc) = alloc
function _mark_allocator_no_retain!(alloc::BufferAllocator{<:_HostByteBuffer})
    _ensure_tracked_host_allocator(alloc; no_retain = true)
    return alloc
end

@inline function _unaccount_retained_bytes!(acct::_HostAllocAcct)::Nothing
    prev = Threads.atomic_xchg!(acct.retained, Int64(0))
    prev > 0 && Threads.atomic_sub!(_HOST_RETAINED_BYTES, prev)
    return nothing
end

@inline function _try_reserve_retained_bytes!(
        acct::_HostAllocAcct, nb::Int64, budget::Int64
    )::Bool
    while true
        prev = acct.retained[]
        delta = nb - prev
        cur = _HOST_RETAINED_BYTES[]
        next = cur + delta
        next > budget && return false
        delta == Int64(0) && return true
        next_clamped = max(Int64(0), next)
        if Threads.atomic_cas!(_HOST_RETAINED_BYTES, cur, next_clamped) == cur
            acct.retained[] = nb
            return true
        end
    end
end

function _tracked_host_buffer_allocator_bytes()::Int64
    total = Int64(0)
    @lock _TRACKED_HOST_ALLOC_LOCK begin
        for alloc in keys(_TRACKED_HOST_ALLOCATORS)
            if alloc isa BufferAllocator
                total += Int64(length(alloc.buffer))
            end
        end
    end
    return total
end

# Gated glibc `malloc_trim(0)` on Linux to return freed heap arenas back to the OS (E2).
# Controlled by `MPSKIT_HOST_MALLOC_TRIM` (`auto` [default, enabled on Linux], `off`/`0`/`false`).
const _CACHE_HOST_MALLOC_TRIM = Defaults._CachedConfig{Bool}(true)

@noinline function _read_host_malloc_trim_env()::Bool
    raw = lowercase(strip(get(ENV, "MPSKIT_HOST_MALLOC_TRIM", "")))
    (isempty(raw) || raw == "auto" || raw in ("1", "true", "yes", "on")) && return true
    raw in ("0", "false", "no", "off") && return false
    return true
end

@inline function _host_malloc_trim_enabled()::Bool
    @static if Sys.islinux()
        ov = Defaults._current_config_override(:host_malloc_trim)
        ov !== nothing && return (ov::Symbol) !== :off
        return Defaults._get_cached_config(_read_host_malloc_trim_env, _CACHE_HOST_MALLOC_TRIM)
    else
        return false
    end
end

function _host_malloc_trim!()::Bool
    @static if Sys.islinux()
        _host_malloc_trim_enabled() || return false
        return try
            ccall(:malloc_trim, Cint, (Csize_t,), Csize_t(0)) != 0
        catch
            false
        end
    else
        return false
    end
end

# Gating thresholds for automatic CPU buffer trimming and Linux `GC.gc(false)` + `malloc_trim(0)`.
# Avoids trimming `BufferAllocator` scratch buffers and invoking GC/`malloc_trim` on every solver
# iteration while still protecting against runaway RSS growth and memory pressure.
# Effective per-allocator threshold is `min(env_or_default, limit ÷ 50)` (2% of cgroup/SLURM/host
# RAM limit) and process-wide retained budget is `min(env_or_default, limit ÷ 20)` (5% of limit,
# default 1 GiB) so many concurrent environments (e.g. `LazySum`) stay OOM-safe.
const _HOST_TRIM_DEFAULT_ALLOC_BYTES = 256 * 1024 * 1024
const _HOST_TRIM_DEFAULT_GLOBAL_BYTES = Int64(1024) * 1024 * 1024
const _HOST_TRIM_DEFAULT_RSS_GROWTH_BYTES = Int64(256 * 1024 * 1024)
const _HOST_TRIM_RAM_FRACTION_DIVISOR = Int64(50)
const _HOST_TRIM_GLOBAL_RAM_FRACTION_DIVISOR = Int64(20)
const _HOST_TRIM_RSS_PRESSURE_FRACTION = 0.70
const _HOST_TRIM_RSS_PROBE_MIN_ALLOC_BYTES = 1 << 20
const _HOST_TRIM_RSS_PROBE_INTERVAL_NS = UInt64(250_000_000) # 250 ms
const _HOST_TRIM_LAST_RSS = Threads.Atomic{Int64}(Int64(0))
const _HOST_TRIM_MEM_LIMIT_CACHE = Threads.Atomic{Int64}(Int64(0))
const _HOST_TRIM_MEM_LIMIT_GEN = Threads.Atomic{UInt64}(UInt64(0))
const _HOST_TRIM_RSS_CACHE_BYTES = Threads.Atomic{Int64}(Int64(0))
const _HOST_TRIM_RSS_CACHE_NS = Threads.Atomic{UInt64}(UInt64(0))
const _HOST_TRIM_RSS_CACHE_GEN = Threads.Atomic{UInt64}(UInt64(0))
const _TK_WEIGHTS_TRIM_CHECK_NS = Threads.Atomic{UInt64}(UInt64(0))
const _TK_WEIGHTS_TRIM_CHECK_GEN = Threads.Atomic{UInt64}(UInt64(0))

const _PROC_STATUS_BUF_LOCK = ReentrantLock()
const _PROC_STATUS_BUF = Vector{UInt8}(undef, 4096)
const _PROC_SELF_STATUS_PATH = "/proc/self/status"

const _CACHE_CPU_BUFFER_TRIM_BYTES = Defaults._CachedConfig{Int}(_HOST_TRIM_DEFAULT_ALLOC_BYTES)
const _CACHE_CPU_BUFFER_TRIM_GLOBAL_BYTES = Defaults._CachedConfig{Int64}(_HOST_TRIM_DEFAULT_GLOBAL_BYTES)
const _CACHE_HOST_MALLOC_TRIM_GROWTH_BYTES = Defaults._CachedConfig{Int64}(_HOST_TRIM_DEFAULT_RSS_GROWTH_BYTES)

function _reset_host_trim_caches!()::Nothing
    _HOST_TRIM_MEM_LIMIT_CACHE[] = Int64(0)
    _HOST_TRIM_MEM_LIMIT_GEN[] = UInt64(0)
    _HOST_TRIM_RSS_CACHE_NS[] = UInt64(0)
    _HOST_TRIM_RSS_CACHE_BYTES[] = Int64(0)
    _HOST_TRIM_RSS_CACHE_GEN[] = UInt64(0)
    _TK_WEIGHTS_TRIM_CHECK_NS[] = UInt64(0)
    _TK_WEIGHTS_TRIM_CHECK_GEN[] = UInt64(0)
    return nothing
end
Defaults._register_reload_hook!(_reset_host_trim_caches!)

@noinline function _refresh_host_memory_limit_bytes!(gen::UInt64)::Int64
    lim = Defaults._host_memory_limit_bytes()
    if lim > 0
        _HOST_TRIM_MEM_LIMIT_CACHE[] = lim
        _HOST_TRIM_MEM_LIMIT_GEN[] = gen
    end
    return lim
end

@inline function _cached_host_memory_limit_bytes()::Int64
    gen = Defaults._CONFIG_GENERATION[]
    if _HOST_TRIM_MEM_LIMIT_GEN[] == gen
        lim = _HOST_TRIM_MEM_LIMIT_CACHE[]
        lim > 0 && return lim
    end
    return _refresh_host_memory_limit_bytes!(gen)
end

# Zero-allocation byte parser for `VmRSS:` in Linux `/proc/self/status`.
function _parse_vmrss_kb(buf::Vector{UInt8}, n::Int)::Int64
    i = 1
    @inbounds while i + 5 <= n
        if buf[i] == UInt8('V') && buf[i + 1] == UInt8('m') && buf[i + 2] == UInt8('R') &&
                buf[i + 3] == UInt8('S') && buf[i + 4] == UInt8('S') && buf[i + 5] == UInt8(':')
            j = i + 6
            while j <= n && (buf[j] == UInt8(' ') || buf[j] == UInt8('\t'))
                j += 1
            end
            kb = Int64(0)
            has_digit = false
            while j <= n
                b = buf[j]
                if UInt8('0') <= b <= UInt8('9')
                    kb = kb * Int64(10) + Int64(b - UInt8('0'))
                    has_digit = true
                    j += 1
                else
                    return has_digit ? kb : Int64(-1)
                end
            end
            # Reached end of read chunk before delimiter; wait for full token.
            return Int64(-1)
        end
        while i <= n && buf[i] != UInt8('\n')
            i += 1
        end
        i += 1
    end
    return Int64(-1)
end

function _read_self_rss_bytes_fast()::Int64
    @static if Sys.islinux()
        buf = _PROC_STATUS_BUF
        n = @lock _PROC_STATUS_BUF_LOCK begin
            fd = ccall(:open, Cint, (Cstring, Cint), _PROC_SELF_STATUS_PATH, Cint(0))
            fd < 0 && return Int64(0)
            total = 0
            kb = Int64(-1)
            try
                while total < length(buf)
                    nr = GC.@preserve buf ccall(
                        :read, Cssize_t, (Cint, Ptr{UInt8}, Csize_t),
                        fd, pointer(buf, total + 1), Csize_t(length(buf) - total),
                    )
                    nr <= 0 && break
                    total += Int(nr)
                    kb = _parse_vmrss_kb(buf, total)
                    kb >= 0 && break
                end
            finally
                ccall(:close, Cint, (Cint,), fd)
            end
            kb >= 0 && return kb * Int64(1024)
            total
        end
        return n >= length(buf) ? Defaults._self_rss_bytes() : Int64(0)
    else
        return Int64(0)
    end
end

@noinline function _refresh_self_rss_bytes!(now::UInt64, gen::UInt64)::Int64
    rss = _read_self_rss_bytes_fast()
    _HOST_TRIM_RSS_CACHE_BYTES[] = rss
    _HOST_TRIM_RSS_CACHE_GEN[] = gen
    _HOST_TRIM_RSS_CACHE_NS[] = now == UInt64(0) ? UInt64(1) : now
    return rss
end

@inline function _cached_self_rss_bytes(; force::Bool = false)::Int64
    @static if Sys.islinux()
        now = time_ns()
        gen = Defaults._CONFIG_GENERATION[]
        if !force
            last_ns = _HOST_TRIM_RSS_CACHE_NS[]
            if last_ns != UInt64(0) && _HOST_TRIM_RSS_CACHE_GEN[] == gen &&
                    (now - last_ns) < _HOST_TRIM_RSS_PROBE_INTERVAL_NS
                return _HOST_TRIM_RSS_CACHE_BYTES[]
            end
        end
        return _refresh_self_rss_bytes!(now, gen)
    else
        return Int64(0)
    end
end

@noinline function _parse_cpu_buffer_trim_bytes_override(ov)::Int
    val = Defaults._parse_int_override(ov, "with_config(cpu_buffer_trim_bytes)")
    val >= 0 || throw(ArgumentError("invalid `cpu_buffer_trim_bytes` value $(repr(ov)), expected non-negative Int"))
    return val
end

@noinline function _read_cpu_buffer_trim_bytes_env()::Int
    raw = strip(get(ENV, "MPSKIT_CPU_BUFFER_TRIM_BYTES", ""))
    isempty(raw) && return _HOST_TRIM_DEFAULT_ALLOC_BYTES
    parsed = tryparse(Int, raw)
    if parsed === nothing || parsed < 0
        throw(ArgumentError("invalid `MPSKIT_CPU_BUFFER_TRIM_BYTES` value $(repr(raw)), expected non-negative Int"))
    end
    return parsed
end

@inline function _cpu_buffer_trim_threshold_bytes(
        limit::Int64 = _cached_host_memory_limit_bytes(),
    )::Int
    ov = Defaults._current_config_override(:cpu_buffer_trim_bytes)
    base = ov !== nothing ? _parse_cpu_buffer_trim_bytes_override(ov) :
        Defaults._get_cached_config(_read_cpu_buffer_trim_bytes_env, _CACHE_CPU_BUFFER_TRIM_BYTES)
    if limit > 0
        cap = Int(min(Int64(typemax(Int)), limit ÷ _HOST_TRIM_RAM_FRACTION_DIVISOR))
        return min(base, cap)
    end
    return base
end

@noinline function _parse_cpu_buffer_trim_global_bytes_override(ov)::Int64
    val = Defaults._parse_int64_override(ov, "with_config(cpu_buffer_trim_global_bytes)")
    val >= Int64(0) || throw(ArgumentError("invalid `cpu_buffer_trim_global_bytes` value $(repr(ov)), expected non-negative Int64"))
    return val
end

@noinline function _read_cpu_buffer_trim_global_bytes_env()::Int64
    raw = strip(get(ENV, "MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES", ""))
    isempty(raw) && return _HOST_TRIM_DEFAULT_GLOBAL_BYTES
    parsed = tryparse(Int64, raw)
    if parsed === nothing || parsed < 0
        throw(ArgumentError("invalid `MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES` value $(repr(raw)), expected non-negative Int64"))
    end
    return parsed
end

@inline function _cpu_buffer_global_trim_budget_bytes(
        limit::Int64 = _cached_host_memory_limit_bytes(),
    )::Int64
    ov = Defaults._current_config_override(:cpu_buffer_trim_global_bytes)
    base = ov !== nothing ? _parse_cpu_buffer_trim_global_bytes_override(ov) :
        Defaults._get_cached_config(
            _read_cpu_buffer_trim_global_bytes_env, _CACHE_CPU_BUFFER_TRIM_GLOBAL_BYTES
        )
    if limit > 0
        cap = limit ÷ _HOST_TRIM_GLOBAL_RAM_FRACTION_DIVISOR
        return min(base, cap)
    end
    return base
end

@noinline function _read_host_malloc_trim_growth_bytes_env()::Int64
    raw = strip(get(ENV, "MPSKIT_HOST_MALLOC_TRIM_GROWTH_BYTES", ""))
    isempty(raw) && return _HOST_TRIM_DEFAULT_RSS_GROWTH_BYTES
    parsed = tryparse(Int64, raw)
    if parsed === nothing || parsed < 0
        throw(ArgumentError("invalid `MPSKIT_HOST_MALLOC_TRIM_GROWTH_BYTES` value $(repr(raw)), expected non-negative Int64"))
    end
    return parsed
end

@noinline function _parse_host_malloc_trim_growth_bytes_override(ov)::Int64
    val = Defaults._parse_int64_override(ov, "with_config(host_malloc_trim_growth_bytes)")
    val >= Int64(0) || throw(ArgumentError("invalid `host_malloc_trim_growth_bytes` value $(repr(ov)), expected non-negative Int64"))
    return val
end

@inline function _host_malloc_trim_growth_bytes(
        limit::Int64 = _cached_host_memory_limit_bytes(),
    )::Int64
    ov = Defaults._current_config_override(:host_malloc_trim_growth_bytes)
    base = ov !== nothing ? _parse_host_malloc_trim_growth_bytes_override(ov) :
        Defaults._get_cached_config(
            _read_host_malloc_trim_growth_bytes_env, _CACHE_HOST_MALLOC_TRIM_GROWTH_BYTES
        )
    if limit > 0
        cap = limit ÷ _HOST_TRIM_RAM_FRACTION_DIVISOR
        return min(base, cap)
    end
    return base
end

@inline function _host_rss_under_pressure(
        rss::Int64 = _cached_self_rss_bytes(),
        limit::Int64 = _cached_host_memory_limit_bytes(),
    )::Bool
    rss <= 0 && return false
    return limit > 0 && Float64(rss) >= _HOST_TRIM_RSS_PRESSURE_FRACTION * Float64(limit)
end

# Cheap minor GC followed by glibc `malloc_trim(0)` on Linux to return freed host heap arenas
# back to the OS at major release/iteration boundaries (E2). In default mode, gated on host RSS
# pressure (>= 70% of memory limit) or RSS growth since the previous trim/baseline
# (`MPSKIT_HOST_MALLOC_TRIM_GROWTH_BYTES`, default 256 MiB) so hot CPU loops do not run GC +
# `malloc_trim` on every iteration. No-op on non-Linux or when `MPSKIT_HOST_MALLOC_TRIM=off`.
@inline function _maybe_host_gc_trim!(; force::Bool = false)::Bool
    @static if Sys.islinux()
        _host_malloc_trim_enabled() || return false
        if !force
            rss = _cached_self_rss_bytes()
            growth = _host_malloc_trim_growth_bytes()
            if growth > 0 && !_host_rss_under_pressure(rss)
                last = _HOST_TRIM_LAST_RSS[]
                if last <= 0
                    Threads.atomic_cas!(_HOST_TRIM_LAST_RSS, last, rss)
                    return false
                elseif rss < last
                    _HOST_TRIM_LAST_RSS[] = rss
                    return false
                elseif rss - last < growth
                    return false
                end
            end
        end
        GC.gc(false)
        trimmed = _host_malloc_trim!()
        _HOST_TRIM_LAST_RSS[] = _cached_self_rss_bytes(; force = true)
        return trimmed
    else
        return false
    end
end

# The scheduler is what knows whether the allocator will be shared, so it - rather than the author of
# any individual sweep - decides between a buffer and a manual allocator.
if Defaults.buffering
    default_allocator(::Type{<:HostStorage}, ::SerialScheduler) =
        _track_host_buffer_allocator(BufferAllocator())
    default_allocator(::Type{<:HostStorage}, ::Scheduler) = ManualAllocator()
end
default_allocator(::Type, ::Scheduler) = DefaultAllocator()

# Device-storage execution traits and cleanup hooks (delegated via `device_interface.jl`).
@inline _excitation_scheduler(x, scheduler) =
    is_device(device_backend(storagetype(x))) ? SerialScheduler() : scheduler
@inline _release_allocator!(alloc; force::Bool = false) = nothing
@inline _release_allocator_force!(alloc::BufferAllocator{<:_HostByteBuffer}) =
    _release_allocator!(alloc; force = true)
@inline _release_allocator_force!(alloc) = _release_allocator!(alloc)
@inline function _maybe_trim_tk_weights_cache_throttled!(; force::Bool = false)::Nothing
    now = time_ns()
    gen = Defaults._CONFIG_GENERATION[]
    if !force
        last_ns = _TK_WEIGHTS_TRIM_CHECK_NS[]
        if last_ns != UInt64(0) && _TK_WEIGHTS_TRIM_CHECK_GEN[] == gen &&
                (now - last_ns) < _HOST_TRIM_RSS_PROBE_INTERVAL_NS
            return nothing
        end
    end
    _TK_WEIGHTS_TRIM_CHECK_GEN[] = gen
    _TK_WEIGHTS_TRIM_CHECK_NS[] = now == UInt64(0) ? UInt64(1) : now
    return _maybe_trim_tk_weights_cache!()
end

function _release_allocator!(alloc::BufferAllocator{<:_HostByteBuffer}; force::Bool = false)
    isempty(alloc) || return nothing
    should_trim = false
    if force || Defaults.cpu_buffer_trim_mode() === :auto
        acct = _lookup_host_alloc_acct(alloc)
        nb = length(alloc.buffer)
        if nb > 0
            no_retain = acct !== nothing && acct.no_retain
            should_trim = force || no_retain
            if !should_trim
                thresh = _cpu_buffer_trim_threshold_bytes()
                should_trim = (nb > thresh) ||
                    (nb >= _HOST_TRIM_RSS_PROBE_MIN_ALLOC_BYTES && _host_rss_under_pressure())
            end
            if !should_trim
                budget = _cpu_buffer_global_trim_budget_bytes()
                if Int64(nb) > budget
                    should_trim = true
                else
                    acct_eff = acct === nothing ? _ensure_tracked_host_allocator(alloc) : acct
                    if !_try_reserve_retained_bytes!(acct_eff, Int64(nb), budget)
                        should_trim = true
                    end
                end
            end
            if should_trim
                acct !== nothing && _unaccount_retained_bytes!(acct)
                resize!(alloc, 0)
                alloc.max_offset = 0
            end
        else
            acct !== nothing && _unaccount_retained_bytes!(acct)
            alloc.max_offset = 0
        end
    end
    _maybe_trim_tk_weights_cache_throttled!(; force = force || should_trim)
    return nothing
end
@inline _free_temp_gpu_tensor!(x) = device_free!(x)
@inline function _free_temp_tensor!(x, allocator)
    isnothing(x) && return nothing
    if _has_device_storage(x)
        return _free_temp_gpu_tensor!(x)
    elseif allocator isa ManualAllocator
        return TensorOperations.tensorfree!(x, allocator)
    end
    return nothing
end
@inline _is_freed(x) = false
const _WrappedArray = Union{
    SubArray, Base.ReshapedArray, Base.ReinterpretArray, PermutedDimsArray,
    LinearAlgebra.Adjoint, LinearAlgebra.Transpose,
}
@inline _is_freed(x::_WrappedArray) = _is_freed(parent(x))
@inline _buffer_dataids(x) = Base.dataids(x)
@inline _buffer_dataids(x::_WrappedArray) = _buffer_dataids(parent(x))

@inline function _unwrap_alias_tensor(x)
    x isa TensorKit.AdjointTensorMap && return parent(x)
    return x
end

@inline function _dataids_overlap(ids_a::Tuple, ids_b::Tuple)::Bool
    for ida in ids_a
        ida in ids_b && return true
    end
    return false
end

"""
    _tensor_aliases_data(a, b) -> Bool

Check whether `a` and `b` share backing storage across known tensor and container types.

- Returns `true` if `a === b` or (for `TensorMap` / numeric `AbstractArray`) `a.data === b.data`
  or their buffer `dataids` overlap (`MPSKitCUDAExt` overrides `_buffer_dataids(::CuArray)` to
  key on `GPUArrays.DataRef.rc` so offset views are caught without dereferencing freed memory).
- Unwraps `AdjointTensorMap` via `parent`.
- Recurses into `AbstractBlockTensorMap` via `nonzero_values`, `Tuple`, and non-numeric
  `AbstractVector` (e.g. `info.residual` from `eigsolve`/`schursolve`), returning `true`
  if any pair aliases.
- Short-circuits to `false` when either side's backing buffer is already freed (`_is_freed`).
- Returns `false` for unknown types (NOT conservative); callers needing conservative behavior
  for custom wrapper types must use their own wrapper.
"""
@inline function _tensor_aliases_data(a, b)::Bool
    a === b && return true
    (isnothing(a) || isnothing(b)) && return false
    a = _unwrap_alias_tensor(a)
    b = _unwrap_alias_tensor(b)
    a === b && return true
    if a isa AbstractBlockTensorMap
        for ba in nonzero_values(a)
            _tensor_aliases_data(ba, b) && return true
        end
        return false
    elseif b isa AbstractBlockTensorMap
        for bb in nonzero_values(b)
            _tensor_aliases_data(a, bb) && return true
        end
        return false
    elseif a isa Tuple
        for ea in a
            _tensor_aliases_data(ea, b) && return true
        end
        return false
    elseif b isa Tuple
        for eb in b
            _tensor_aliases_data(a, eb) && return true
        end
        return false
    elseif a isa AbstractVector && !(a isa AbstractArray{<:Number})
        for ea in a
            _tensor_aliases_data(ea, b) && return true
        end
        return false
    elseif b isa AbstractVector && !(b isa AbstractArray{<:Number})
        for eb in b
            _tensor_aliases_data(a, eb) && return true
        end
        return false
    elseif a isa DiagonalTensorMap || b isa DiagonalTensorMap
        return _tensor_aliases_data(
            a isa DiagonalTensorMap ? a.data : a,
            b isa DiagonalTensorMap ? b.data : b,
        )
    elseif a isa TensorMap && b isa TensorMap
        a.data === b.data && return true
        (_is_freed(a.data) || _is_freed(b.data)) && return false
        return _dataids_overlap(_buffer_dataids(a.data), _buffer_dataids(b.data))
    elseif a isa AbstractArray{<:Number} && b isa AbstractArray{<:Number}
        (_is_freed(a) || _is_freed(b)) && return false
        return _dataids_overlap(_buffer_dataids(a), _buffer_dataids(b))
    end
    return false
end

@inline _any_aliases_data(t, protected::Tuple)::Bool =
    any(p -> _tensor_aliases_data(t, p), protected)

function _free_non_aliasing_tensor_dedup!(t, allocator, protected::Tuple, seen::IdDict{Any, Nothing})
    isnothing(t) && return nothing
    t = _unwrap_alias_tensor(t)
    if t isa AbstractBlockTensorMap
        for b in nonzero_values(t)
            _free_non_aliasing_tensor_dedup!(b, allocator, protected, seen)
        end
    elseif t isa Tuple
        for e in t
            _free_non_aliasing_tensor_dedup!(e, allocator, protected, seen)
        end
    elseif t isa AbstractVector && !(t isa AbstractArray{<:Number})
        for e in t
            _free_non_aliasing_tensor_dedup!(e, allocator, protected, seen)
        end
    elseif t isa DiagonalTensorMap
        haskey(seen, t.data) && return nothing
        _any_aliases_data(t, protected) && return nothing
        seen[t.data] = nothing
        isnothing(allocator) ? _free_temp_gpu_tensor!(t) : _free_temp_tensor!(t, allocator)
    elseif t isa TensorMap
        haskey(seen, t.data) && return nothing
        _any_aliases_data(t, protected) && return nothing
        seen[t.data] = nothing
        isnothing(allocator) ? _free_temp_gpu_tensor!(t) : _free_temp_tensor!(t, allocator)
    else
        _any_aliases_data(t, protected) && return nothing
        isnothing(allocator) ? _free_temp_gpu_tensor!(t) : _free_temp_tensor!(t, allocator)
    end
    return nothing
end

_free_non_aliasing_gpu_tensor_dedup!(t, protected::Tuple, seen::IdDict{Any, Nothing}) =
    _free_non_aliasing_tensor_dedup!(t, nothing, protected, seen)

"""
    _free_non_aliasing_tensor!(t, allocator, protected...)

Allocator-aware eager free for exclusively owned non-aliasing temporaries.
On device-backed tensors, delegates to [`_free_non_aliasing_gpu_tensor!`](@ref).
On CPU with `ManualAllocator`, recursively calls `TensorOperations.tensorfree!(leaf, allocator)`
(which frees `PtrArray`-backed malloc temporaries immediately and is a no-op for GC-managed
`Array`/`Memory` tensors). With `DefaultAllocator` or `BufferAllocator`, this is a zero-cost
no-op on CPU (`BufferAllocator` memory is reclaimed by `allocator_reset!` / `_release_allocator!`).
"""
@inline function _free_non_aliasing_tensor!(t, allocator, protected...)
    isnothing(t) && return nothing
    if _has_device_storage(t)
        return _free_non_aliasing_gpu_tensor_dedup!(t, protected, IdDict{Any, Nothing}())
    elseif allocator isa ManualAllocator
        return _free_non_aliasing_tensor_dedup!(t, allocator, protected, IdDict{Any, Nothing}())
    end
    return nothing
end

@inline _has_device_storage(::Nothing)::Bool = false
@inline _has_device_storage(t::TensorKit.AdjointTensorMap)::Bool = _has_device_storage(parent(t))
@inline _has_device_storage(t::TensorMap)::Bool = _is_device_storage(storagetype(t))
@inline _has_device_storage(t::DiagonalTensorMap)::Bool = _has_device_storage(t.data)
@inline _has_device_storage(t::AbstractBlockTensorMap)::Bool = _is_device_storage(storagetype(t))
@inline function _has_device_storage(t::AbstractArray{<:Number})::Bool
    t isa _WrappedArray && return _has_device_storage(parent(t))
    return _is_device_storage(typeof(t))
end
@inline function _has_device_storage(t::AbstractVector{<:Number})::Bool
    t isa _WrappedArray && return _has_device_storage(parent(t))
    return _is_device_storage(typeof(t))
end
@inline _has_device_storage(t::Tuple)::Bool = any(_has_device_storage, t)
@inline function _has_device_storage(t::AbstractVector)::Bool
    t isa _WrappedArray && return _has_device_storage(parent(t))
    for e in t
        _has_device_storage(e) && return true
    end
    return false
end
@inline function _has_device_storage(t)::Bool
    t isa _WrappedArray && return _has_device_storage(parent(t))
    return false
end

"""
    _free_non_aliasing_gpu_tensor!(t, protected...)

Eagerly free GPU buffers inside `t` (recursing through `AdjointTensorMap`,
`AbstractBlockTensorMap`, `Tuple`, and non-numeric `AbstractVector`) except for any
block/element that aliases any object in `protected...`. Deduplicates repeated `t.data`
objects within a single call. No-op on CPU tensors (returns immediately without allocating
`IdDict`).
"""
@inline function _free_non_aliasing_gpu_tensor!(t, protected...)
    isnothing(t) && return nothing
    _has_device_storage(t) || return nothing
    return _free_non_aliasing_gpu_tensor_dedup!(t, protected, IdDict{Any, Nothing}())
end

"""
    _free_temp_qp_xs!(qp)

Deterministically release the device storage backing the variational `qp.Xs` tensors of an
owned GPU quasiparticle state (`LeftGaugedQP` / `RightGaugedQP`). On CPU this is a zero-cost
no-op.

# Contract & Ownership
- **Invalidated aliases**: any external reference to a site tensor `X = qp.Xs[i]` or its
  `X.data` buffer becomes invalid once `_free_temp_qp_xs!(qp)` returns; do not read or write
  `qp` or any aliased `qp.Xs[i]` afterward.
- **Ground-state tensors untouched**: `qp.left_gs`, `qp.right_gs`, and `qp.VLs` / `qp.VRs`
  are never modified or freed.
- **Explicit ownership**: only contiguous GPU packs registered by MPSKit's packing path
  (`_qp_pack_contiguous_xs`) are freed as a pack. Borrowed views into foreign buffers
  (including `KrylovKit.StridedBasis` column views, `HostStagedBasis` staging-ring slots, and
  `HostStagedBasis.proto`) are never freed.
- **Thread safety**: not thread-safe when called concurrently on the same `qp` instance.
  Idempotent on sequential repeated calls.
"""
@inline _free_temp_qp_xs!(qp) = nothing
@inline _propagate_operator_allocator(alloc) = alloc isa BufferAllocator
@inline _gpu_regularize_bond!(v, lvec, rvec) = nothing
@inline _inner_tensor(x, y) = inner(x, y)
@inline _scale_tensor!(dst, α) = scale!(dst, α)
@inline _scale_tensor!(dst, src, α) = scale!(dst, src, α)
@inline _add_tensor!(dst, src, α) = add!(dst, src, α)
@inline _add_tensor!(dst, src, α, β) = add!(dst, src, α, β)
