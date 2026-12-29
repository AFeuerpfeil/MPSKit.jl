# E17: single MPSKit-cache reclaim + retry for transfer-buffer allocations (`_apply_buffered`
# outputs / intermediates and the in-place `ProductTransferMatrix` Krylov apply), plus the
# VUMPS → L-BFGS hand-off device-cache release.
#
# CUDA.jl's allocator already walks its own purge/sync/GC/trim/drop ladder before throwing
# `OutOfGPUMemoryError`, but MPSKit's device caches (blockwise plans, cuTENSOR plans,
# `HostEnvStorage` device caches, TensorKit device caches) are not CUDA `Reclaimable`s, so the
# explicit `_transfer_oom_reclaim!` (shared with the blockwise transfer OOM retry) can free
# memory the driver-level retry cannot. The contraction itself (`_apply_inplace!` →
# `transfer_left!` / `transfer_right!`) is already blockwise-routed with its own chunked OOM
# retry; the output buffer of a transfer is the result itself, so there is no smaller fallback
# for it once the retry fails and the error is rethrown.

# Test-only hook: callable `(site::Symbol, bytes::Int64) -> nothing` invoked before every guarded
# device allocation (may throw `CUDA.OutOfGPUMemoryError`). Consulted only inside
# `Defaults._with_test_hooks`.
const _TRANSFER_ALLOC_OOM_HOOK = Ref{Any}(nothing)

# Number of reclaim+retry attempts taken and the outcome of the last one (`:none`, `:ok`, `:failed`).
const _TRANSFER_ALLOC_RETRY_COUNT = Threads.Atomic{Int}(0)
const _TRANSFER_ALLOC_RETRY_LAST = Ref{Symbol}(:none)

@inline function _maybe_transfer_alloc_hook(site::Symbol, V, ::Type{T})::Nothing where {T}
    Defaults._test_hooks_enabled() || return nothing
    hook = _TRANSFER_ALLOC_OOM_HOOK[]
    isnothing(hook) || hook(site, _transfer_alloc_bytes(V, T))
    return nothing
end

function _transfer_alloc_bytes(V, ::Type{T})::Int64 where {T}
    return try
        _transfer_space_bytes(V, T)
    catch err
        err isa InterruptException && rethrow()
        Int64(-1)
    end
end

@inline _snapshot_i64(::Nothing, ::Symbol)::Int64 = Int64(-1)
@inline _snapshot_i64(s::NamedTuple, k::Symbol)::Int64 = Int64(get(s, k, -1))

"""
    _with_transfer_alloc_retry(f, ::Type{M}, site::Symbol, V, ::Type{T}, pins::Tuple = ())

Run the allocation thunk `f()` (an output / intermediate buffer of space `V` and scalar type
`T` in storage `M`). Host storage calls `f()` directly. On device storage, an
`OutOfGPUMemoryError` triggers one `_transfer_oom_reclaim!(pins)` (MPSKit device caches + pool
trim via `CUDA.reclaim()`, preserving any buffers referenced by `pins`) and a single retry;
the outcome is logged as a MEMLOG / tier decision (`category = :transfer_alloc_oom_retry`,
`retry = :ok | :failed`, in-allocation pre-reclaim, pre and post free/current/pool-reserved
bytes). A second OOM is rethrown.
"""
@inline function _with_transfer_alloc_retry(
        f::F, ::Type{M}, site::Symbol, V, ::Type{T}, pins::Tuple = ()
    ) where {F, M, T}
    _is_device_storage(M) || return f()
    return _transfer_alloc_retry_device(f, site, V, T, pins)
end

function _transfer_alloc_retry_device(
        f::F, site::Symbol, V, ::Type{T}, pins::Tuple = ()
    ) where {F, T}
    try
        _maybe_transfer_alloc_hook(site, V, T)
        return f()
    catch err
        (_is_oom_error(err) && !is_capturing(active_device_backend())) || rethrow()
        return _transfer_alloc_retry_slow(f, site, V, T, err, pins)
    end
end

@noinline function _transfer_alloc_retry_slow(
        f::F, site::Symbol, V, ::Type{T}, err, pins::Tuple = ()
    ) where {F, T}
    # Pre-reclaim snapshot recorded inside the failing allocation (CUDA reclaim purge hook,
    # MEMLOG only), then the state after CUDA's own retry ladder, then after our reclaim.
    inalloc = _gpu_memlog_take_oom_snapshot!(err)
    pre = _gpu_memlog_snapshot()
    _transfer_oom_reclaim!(pins)
    post = _gpu_memlog_snapshot()
    req_bytes = _oom_requested_bytes(err)
    req_bytes < 0 && (req_bytes = _transfer_alloc_bytes(V, T))
    try
        _maybe_transfer_alloc_hook(site, V, T)
        res = f()
        _log_transfer_alloc_retry(site, req_bytes, :ok, inalloc, pre, post)
        _gpu_memlog_clear_oom_snapshot!()
        return res
    catch err2
        _is_oom_error(err2) || rethrow()
        _log_transfer_alloc_retry(site, req_bytes, :failed, inalloc, pre, post)
        rethrow()
    end
end

@noinline function _log_transfer_alloc_retry(
        site::Symbol, req_bytes::Int64, outcome::Symbol, inalloc, pre, post
    )::Nothing
    n = Threads.atomic_add!(_TRANSFER_ALLOC_RETRY_COUNT, 1) + 1
    _TRANSFER_ALLOC_RETRY_LAST[] = outcome
    _tier_log_enabled() || return nothing
    _emit_tier_decision(
        :transfer_alloc_oom_retry, (site, n, outcome), "Transfer buffer OOM reclaim+retry",
        (;
            site, retry = outcome, req_bytes, retry_count = n, is_device = true,
            inalloc_current_bytes = _snapshot_i64(inalloc, :current),
            inalloc_free_bytes = _snapshot_i64(inalloc, :free),
            inalloc_pool_reserved_bytes = _snapshot_i64(inalloc, :pool_reserved_bytes),
            pre_current_bytes = _snapshot_i64(pre, :current),
            pre_free_bytes = _snapshot_i64(pre, :free),
            pre_pool_reserved_bytes = _snapshot_i64(pre, :pool_reserved_bytes),
            post_current_bytes = _snapshot_i64(post, :current),
            post_free_bytes = _snapshot_i64(post, :free),
            post_pool_reserved_bytes = _snapshot_i64(post, :pool_reserved_bytes),
            total_bytes = _snapshot_i64(post, :total),
        ),
    )
    return nothing
end

"""
    _release_vumps_device_caches!(envs, scratch)

Release VUMPS-only device memory before the VUMPS → L-BFGS stagnation hand-off: transient
`HostEnvStorage` device caches of `envs`, the buffers of the VUMPS scratch allocators
(`scratch.serial` and every idle `scratch.pairs` entry), and — on device backends outside
stream capture — unreferenced prepared operators and MPSKit GPU cache slots via
`reclaim_device_memory!(; gc = true)`.
"""
function _release_vumps_device_caches!(envs, scratch::NamedTuple)::Nothing
    _clear_env_dev_caches!(envs)
    _release_allocator!(scratch.serial)
    for _ in 1:Base.n_avail(scratch.pairs)
        pair = take!(scratch.pairs)
        try
            _release_allocator!(pair[1])
            _release_allocator!(pair[2])
        finally
            put!(scratch.pairs, pair)
        end
    end
    b = active_device_backend()
    (is_device(b) && !is_capturing(b)) && reclaim_device_memory!(; gc = true)
    return nothing
end
