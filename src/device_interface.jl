# Device backend trait & extension hook protocol
# ==============================================
#
# Core `MPSKit` code is device-agnostic: it dispatches backend-specific operations through
# `AbstractDeviceBackend` (defaulting to `HostBackend()`, whose hooks are compile-time no-ops)
# rather than querying device extensions directly.
#
# Device extensions (such as `MPSKitCUDAExt`) define a concrete `AbstractDeviceBackend`
# singleton (e.g. `struct CUDABackend <: AbstractDeviceBackend end`), specialize
# `device_backend(::Type{<:CuArray}) = CUDABackend()`, implement the hooks below for their
# backend type, and register themselves via `_register_device_backend!(CUDABackend())` inside
# `__init__()`.

"""
    AbstractDeviceBackend

Abstract supertype for execution-device backend traits in `MPSKit` (such as [`HostBackend`](@ref)
or `CUDABackend` defined by `MPSKitCUDAExt`). Distinct from `TensorOperations.AbstractBackend`
(contraction engine backend).
"""
abstract type AbstractDeviceBackend end

"""
    HostBackend <: AbstractDeviceBackend

Default CPU host execution backend trait. All device hooks have zero-cost no-op defaults on
`HostBackend`.
"""
struct HostBackend <: AbstractDeviceBackend end

# Active device backend registry
# ------------------------------
# Holds the currently registered accelerator backend (or `HostBackend()` when no device
# extension is loaded). Accessed only at coarse boundaries (memlog, reclaim, OOM fallback,
# `cached_cutensor_backend`, `gpu_fp32_to_fp64_ratio`, `HostEnvStorage` cache maintenance),
# never inside tight inner tensor contraction loops.
const _ACTIVE_DEVICE_BACKEND = Ref{AbstractDeviceBackend}(HostBackend())
const _ACTIVE_DEVICE_BACKEND_LOCK = ReentrantLock()

"""
    active_device_backend() -> AbstractDeviceBackend

Return the currently registered accelerator [`AbstractDeviceBackend`](@ref), or `HostBackend()`
if no device extension is loaded.
"""
@inline active_device_backend()::AbstractDeviceBackend = _ACTIVE_DEVICE_BACKEND[]

"""
    _register_device_backend!(b::AbstractDeviceBackend; force::Bool = false) -> AbstractDeviceBackend

Register `b` as the active accelerator backend (called from a device extension's `__init__`).
Emits a warning if overwriting a different active non-host device backend unless `force = true`.
"""
function _register_device_backend!(
        b::AbstractDeviceBackend; force::Bool = false
    )::AbstractDeviceBackend
    @lock _ACTIVE_DEVICE_BACKEND_LOCK begin
        cur = _ACTIVE_DEVICE_BACKEND[]
        if !force && is_device(cur) && cur !== b
            @warn "Overwriting active device backend $(typeof(cur)) with $(typeof(b)); only one active accelerator backend is supported at a time." _group = :mpskit_warning
        end
        _ACTIVE_DEVICE_BACKEND[] = b
        return b
    end
end

@noinline function _unimplemented_device_hook(hook::Symbol, b::AbstractDeviceBackend)
    throw(ArgumentError("device backend $(typeof(b)) must implement `MPSKit.$hook`"))
end

# Trait queries
# -------------

"""
    device_backend(x) -> AbstractDeviceBackend
    device_backend(::Type{M}) -> AbstractDeviceBackend

Return the [`AbstractDeviceBackend`](@ref) associated with storage type `M` or tensor/array `x`.
Defaults to `HostBackend()`.
"""
@inline device_backend(::Type) = HostBackend()
@inline device_backend(x::AbstractArray) = device_backend(typeof(x))
@inline device_backend(x::TensorMap) = device_backend(storagetype(x))
@inline device_backend(x::TensorKit.DiagonalTensorMap) = device_backend(x.data)
@inline device_backend(x::AbstractBlockTensorMap) = device_backend(storagetype(x))
@inline device_backend(x::TensorKit.AdjointTensorMap) = device_backend(parent(x))
@inline device_backend(x) = HostBackend()

"""
    is_device(b::AbstractDeviceBackend) -> Bool
    is_device(x) -> Bool

Return `true` if `b` (or `device_backend(x)`) represents a non-host accelerator device.
"""
@inline is_device(::HostBackend)::Bool = false
@inline is_device(::AbstractDeviceBackend)::Bool = true
@inline is_device(x)::Bool = is_device(device_backend(x))
@inline is_device(::Type{T}) where {T} = is_device(device_backend(T))

# Backward-compatible thin wrapper over `device_backend` / `is_device`.
@inline _is_device_storage(::Type{M}) where {M} = is_device(device_backend(M))

# Device memory, stream & synchronization hooks (HostBackend no-op defaults)
# --------------------------------------------------------------------------

"""
    device_free!(b::AbstractDeviceBackend, x) -> Nothing
    device_free!(x) -> Nothing

Eagerly free exclusively owned device storage backing `x`. No-op on `HostBackend`; throws
`ArgumentError` if an accelerator backend fails to implement it.
"""
@inline device_free!(::HostBackend, x)::Nothing = nothing
device_free!(b::AbstractDeviceBackend, x)::Nothing = _unimplemented_device_hook(:device_free!, b)
@inline device_free!(x)::Nothing = device_free!(device_backend(x), x)

"""
    device_reclaim_caches!(b::AbstractDeviceBackend; include_pinned::Bool = false) -> Nothing

Reclaim idle device scratch, factorization, GEMM, and contraction plan caches for backend `b`.
No-op on `HostBackend`; throws `ArgumentError` if an accelerator backend fails to implement it.
"""
@inline device_reclaim_caches!(::HostBackend; include_pinned::Bool = false)::Nothing = nothing
device_reclaim_caches!(b::AbstractDeviceBackend; include_pinned::Bool = false)::Nothing =
    _unimplemented_device_hook(:device_reclaim_caches!, b)

"""
    device_reclaim_pool!(b::AbstractDeviceBackend) -> Nothing

Return freed blocks to the device memory pool for backend `b`. No-op on `HostBackend`; throws
`ArgumentError` if an accelerator backend fails to implement it.
"""
@inline device_reclaim_pool!(::HostBackend)::Nothing = nothing
device_reclaim_pool!(b::AbstractDeviceBackend)::Nothing =
    _unimplemented_device_hook(:device_reclaim_pool!, b)

"""
    device_reclaim!(b::AbstractDeviceBackend; include_pinned::Bool = false) -> Nothing

Reclaim both idle device caches and the device memory pool for backend `b`. No-op on `HostBackend`.
"""
@inline function device_reclaim!(b::AbstractDeviceBackend; include_pinned::Bool = false)::Nothing
    device_reclaim_caches!(b; include_pinned)
    device_reclaim_pool!(b)
    return nothing
end

"""
    device_free_bytes(b::AbstractDeviceBackend) -> Union{Nothing, Int}
    device_free_bytes(::Type{M}) -> Union{Nothing, Int}

Query currently available device memory in bytes for backend `b` (or storage type `M`),
returning `nothing` on `HostBackend` or when unavailable.
"""
@inline device_free_bytes(::HostBackend) = nothing
@inline device_free_bytes(::AbstractDeviceBackend) = nothing
@inline device_free_bytes(::Type{M}) where {M} = device_free_bytes(device_backend(M))

"""
    device_sync!(b::AbstractDeviceBackend) -> Nothing

Synchronize the active device stream/context for backend `b`. No-op on `HostBackend`; throws
`ArgumentError` if an accelerator backend fails to implement it.
"""
@inline device_sync!(::HostBackend)::Nothing = nothing
device_sync!(b::AbstractDeviceBackend)::Nothing = _unimplemented_device_hook(:device_sync!, b)

"""
    is_capturing(b::AbstractDeviceBackend) -> Bool

Return `true` if backend `b` is currently recording a device graph/stream capture.
Always `false` on `HostBackend`.
"""
@inline is_capturing(::HostBackend)::Bool = false
@inline is_capturing(::AbstractDeviceBackend)::Bool = false

"""
    device_is_device_error(b::AbstractDeviceBackend, err) -> Bool

Return `true` if `err` is a backend/driver runtime error (such as `CUDA.CuError` or
`CUDA.OutOfGPUMemoryError`) that cleanup helpers must rethrow rather than swallow.
Defaults to `false`.
"""
@inline device_is_device_error(::HostBackend, err)::Bool = false
@inline device_is_device_error(::AbstractDeviceBackend, err)::Bool = false

"""
    device_cutensor_backend(b::AbstractDeviceBackend; kwargs...) -> TensorOperations.AbstractBackend

Return a cached contraction backend for device backend `b`, or `DefaultBackend()` on `HostBackend`.
"""
@inline device_cutensor_backend(::HostBackend; kwargs...) = DefaultBackend()
@inline device_cutensor_backend(::AbstractDeviceBackend; kwargs...) = DefaultBackend()

"""
    device_fp32_to_fp64_ratio(b::AbstractDeviceBackend) -> Float64

Return the active device's FP32-to-FP64 throughput ratio (`t_fp64 / t_fp32`), or `1.0` on `HostBackend`.
"""
@inline device_fp32_to_fp64_ratio(::HostBackend)::Float64 = 1.0
@inline device_fp32_to_fp64_ratio(::AbstractDeviceBackend)::Float64 = 1.0

# HostEnvStorage device staging cache hooks (HostBackend no-op defaults; non-host backends must implement)
# ---------------------------------------------------------------------------------------------------------
@inline device_clear_host_env_caches!(
    ::HostBackend, slots; unregister_host::Bool = false, drop_lru::Bool = true
)::Nothing = nothing
device_clear_host_env_caches!(
    b::AbstractDeviceBackend, slots; unregister_host::Bool = false, drop_lru::Bool = true
)::Nothing = _unimplemented_device_hook(:device_clear_host_env_caches!, b)

@inline device_invalidate_host_env_slot!(::HostBackend, slots, i)::Nothing = nothing
device_invalidate_host_env_slot!(b::AbstractDeviceBackend, slots, i)::Nothing =
    _unimplemented_device_hook(:device_invalidate_host_env_slot!, b)

@inline device_trim_host_env_cache!(::HostBackend, slots; keep = nothing)::Nothing = nothing
device_trim_host_env_cache!(b::AbstractDeviceBackend, slots; keep = nothing)::Nothing =
    _unimplemented_device_hook(:device_trim_host_env_cache!, b)

function device_set_slot_block!(
        ::AbstractDeviceBackend, storage, slots, site, block_idx::Int, x_block
    )
    throw(ArgumentError("HostEnvStorage device staging is not implemented for $(typeof(x_block))"))
end

function device_zero_slot_block!(
        ::AbstractDeviceBackend, storage, slots, site, block_idx::Int, dev_slot
    )
    throw(ArgumentError("HostEnvStorage device staging is not implemented for $(typeof(dev_slot))"))
end

# Device MemLog instrumentation hooks (HostBackend no-op defaults)
# ----------------------------------------------------------------
@inline device_memlog_available(::HostBackend)::Bool = false
@inline device_memlog_available(::AbstractDeviceBackend)::Bool = false

@inline device_memlog_reset_hwm!(::HostBackend)::Nothing = nothing
@inline device_memlog_reset_hwm!(::AbstractDeviceBackend)::Nothing = nothing

@inline device_memlog_snapshot(::HostBackend) = nothing
@inline device_memlog_snapshot(::AbstractDeviceBackend) = nothing

@inline device_memlog_clear_oom_snapshot!(::HostBackend)::Nothing = nothing
@inline device_memlog_clear_oom_snapshot!(::AbstractDeviceBackend)::Nothing = nothing

@inline device_memlog_take_oom_snapshot!(::HostBackend, err) = nothing
@inline device_memlog_take_oom_snapshot!(::AbstractDeviceBackend, err) = nothing

@inline device_memlog_stage_stats(::HostBackend) = nothing
@inline device_memlog_stage_stats(::AbstractDeviceBackend) = nothing

@inline device_memlog_host_breakdown(::HostBackend) = nothing
@inline device_memlog_host_breakdown(::AbstractDeviceBackend) = nothing
