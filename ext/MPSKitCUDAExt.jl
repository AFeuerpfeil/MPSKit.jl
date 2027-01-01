module MPSKitCUDAExt

using MPSKit
using MPSKit: TieredGPUSVD, TieredGPUQR, _promote_f64_type
using CUDA
using CUDA.cuBLAS
using CUDA.cuSOLVER
using KrylovKit
using TensorOperations
using TensorKit
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, SumSpace, nonzero_values, nonzero_pairs, undef_blocks
using LinearAlgebra
using VectorInterface

const _MAK = MPSKit.MatrixAlgebraKit

include("cuda_compat.jl")

struct CUDABackend <: MPSKit.AbstractDeviceBackend end

@inline MPSKit.device_backend(::Type{<:CuArray}) = CUDABackend()
@inline MPSKit._propagate_operator_allocator(::TensorOperations.CUDAAllocator) = true
@inline function MPSKit._device_default_basis_spec(::Type{<:CuArray})
    return MPSKit.Defaults.device_krylov_basis_kind() === :strided ?
        KrylovKit.StridedBasisSpec(; chunk_cols = MPSKit.Defaults.strided_basis_chunk_cols()) :
        KrylovKit.OrthonormalBasisSpec()
end

# Unconditionally use `TensorOperations.CUDAAllocator{M, M, M}()` for CuArray storage across
# all schedulers: it is stateless/thread-safe, keeps temporaries in memory space `M`, frees
# them eagerly via `CUDACore.unsafe_free!` (including inside `ProductTransferMatrix`'s
# `_apply_buffered`), and avoids retaining multi-GiB `CUDABufferAllocator` buffers on GPU.
# `GraphCapturedOperator` / `LazyGraphCapturedOperator` allocate their own dedicated
# `CUDABufferAllocator`s and rebind all leaves via `_with_backend_and_allocator`, so
# `CUDAAllocator`'s `unsafe_free!` is never invoked under active stream capture.
function MPSKit.default_allocator(
        ::Type{<:CuArray{<:Any, <:Any, M}}, ::MPSKit.Scheduler
    ) where {M}
    return TensorOperations.CUDAAllocator{M, M, M}()
end

function MPSKit._release_allocator!(alloc::TensorOperations.BufferAllocator{<:CuArray})
    empty!(alloc)
    if !isempty(alloc.buffer)
        _safe_unsafe_free!(alloc.buffer)
        alloc.buffer = similar(alloc.buffer, 0)
    end
    alloc.max_offset = 0
    return nothing
end

const _GPU_SCRATCH_IDLE_CAP_BYTES = 64 * 1024 * 1024
const _GPU_SCRATCH_HYSTERESIS_FACTOR = 2

function _trim_alloc_to_cap!(alloc::TensorOperations.BufferAllocator{<:CuArray}, cap::Int)::Nothing
    empty!(alloc)
    if cap <= 0
        MPSKit._release_allocator!(alloc)
    elseif sizeof(alloc.buffer) > cap
        old = alloc.buffer
        alloc.buffer = similar(old, 0)
        alloc.max_offset = 0
        _safe_unsafe_free!(old)
        try
            alloc.buffer = similar(alloc.buffer, cap)
        catch e
            (e isa CUDA.OutOfGPUMemoryError || e isa CUDA.CuError) || rethrow()
        end
    end
    return nothing
end

function _trim_alloc_pair_idle!(
        ctx::CUDA.CuContext, a1, a2 = nothing;
        cap::Int = _GPU_SCRATCH_IDLE_CAP_BYTES,
        hysteresis::Int = _GPU_SCRATCH_HYSTERESIS_FACTOR,
        stream_ordered::Bool = false,
    )::Nothing
    trigger = cap > 0 ? cap * max(1, hysteresis) : 0
    over1 = a1 isa TensorOperations.BufferAllocator{<:CuArray} && sizeof(a1.buffer) > trigger
    over2 = a2 isa TensorOperations.BufferAllocator{<:CuArray} && sizeof(a2.buffer) > trigger
    (over1 || over2) || return nothing
    if stream_ordered
        # Stream-keyed pools (`_QR_POOL`, `_SVD_F64_POOL`) are only used on their owning
        # stream, and CUDA's async memory pool honors stream order on `unsafe_free!`.
        (_cuda_ctx_isvalid(ctx) && !_is_gemm_capturing()) || return nothing
    else
        # Non-stream-keyed pools (`_EXCI_ALLOC_POOL`, `_GRAPH_ALLOC_POOL`) may be reused on
        # another stream; synchronize only the current stream instead of draining the context.
        (_cuda_ctx_isvalid(ctx) && !_is_gemm_capturing()) || return nothing
        try
            CUDA.synchronize(CUDA.stream())
        catch e
            e isa CUDA.CuError || rethrow()
            return nothing
        end
    end
    over1 && _trim_alloc_to_cap!(a1, cap)
    over2 && _trim_alloc_to_cap!(a2, cap)
    return nothing
end

@inline _is_derived_cu_vec(v::CuVector)::Bool = _cu_is_derived_geometry(v)

@inline MPSKit._is_freed(x::CuArray)::Bool = _cu_is_freed(x)
# Use `GPUArrays.DataRef` (`data.rc`) identity instead of `CUDACore.dataids(::CuArray)`
# (which dereferences `A.data[].mem` and throws on freed refs). Catches offset/derived views
# sharing the same `Managed` allocation without throwing.
@inline MPSKit._buffer_dataids(x::CuArray) = Base.dataids(_cu_storage(x))

# Fallback for non-owned/view/host objects passed to `CUDABackend` (e.g. `SubArray` views
# or `nothing`): `CUDABackend` explicitly implements `device_free!` for owned CUDA buffers
# below and leaves borrowed views / non-CUDA values untouched.
@inline MPSKit.device_free!(::CUDABackend, x)::Nothing = nothing
function MPSKit.device_free!(::CUDABackend, x::CuArray)::Nothing
    !isempty(x) && x.offset == 0 && x.maxsize <= length(x) * sizeof(eltype(x)) && _safe_unsafe_free!(x)
    return nothing
end
function MPSKit.device_free!(::CUDABackend, t::TensorKit.AdjointTensorMap)::Nothing
    return MPSKit.device_free!(CUDABackend(), parent(t))
end
function MPSKit.device_free!(::CUDABackend, t::TensorMap{<:Any, <:Any, <:Any, <:Any, <:CuVector})::Nothing
    # Never free a derived/offset view (e.g. StridedBasis column backed by a shared CuMatrix
    # allocation): `unsafe_free!` would release the entire shared `Managed` buffer!
    !isempty(t.data) && !_is_derived_cu_vec(t.data) && _safe_unsafe_free!(t.data)
    return nothing
end
function MPSKit.device_free!(::CUDABackend, t::TensorKit.DiagonalTensorMap{<:Any, <:Any, <:CuVector})::Nothing
    !isempty(t.data) && !_is_derived_cu_vec(t.data) && _safe_unsafe_free!(t.data)
    return nothing
end
function MPSKit.device_free!(::CUDABackend, t::BlockTensorMap{<:TensorMap{<:Any, <:Any, <:Any, <:Any, <:CuVector}})::Nothing
    for b in parent(t)
        !isempty(b.data) && !_is_derived_cu_vec(b.data) && _safe_unsafe_free!(b.data)
    end
    return nothing
end
function MPSKit.device_free!(::CUDABackend, t::SparseBlockTensorMap{<:TensorMap{<:Any, <:Any, <:Any, <:Any, <:CuVector}})::Nothing
    for b in nonzero_values(t)
        !isempty(b.data) && !_is_derived_cu_vec(b.data) && _safe_unsafe_free!(b.data)
    end
    return nothing
end
function MPSKit.device_free!(::CUDABackend, t::MPSKit.AbstractBlockTensorMap)::Nothing
    for b in nonzero_values(t)
        MPSKit.device_free!(CUDABackend(), b)
    end
    return nothing
end

# CUDA Graph replay operator
# --------------------------
_memory_type(::CuArray{<:Any, <:Any, M}) where {M} = M
_memory_type(a::Union{SubArray, Base.ReshapedArray}) = _memory_type(parent(a))

const _CAPTURE_USES_MODE = :mode in Base.kwarg_decl(first(methods(CUDA.capture, Tuple{Function})))

function _cuda_capture(f::Function, cap_stream::CUDA.CuStream, mode)
    return if _CAPTURE_USES_MODE
        CUDA.capture(f; stream = cap_stream, mode, throw_error = false)
    else
        CUDA.stream!(cap_stream) do
            CUDA.capture(f; flags = mode, throw_error = false)
        end
    end
end

const _CuDenseTensor{T, S, N₁, N₂} = TensorMap{T, S, N₁, N₂, <:CuVector{T}}
const _CuAdjDenseTensor{T, S, N₁, N₂} = TensorKit.AdjointTensorMap{T, S, N₁, N₂, <:_CuDenseTensor}
const _CuGemmTensor = Union{_CuDenseTensor, _CuAdjDenseTensor}

@inline _cu_data(t::_CuDenseTensor) = t.data
@inline _cu_data(t::_CuAdjDenseTensor) = parent(t).data

# Shared grouped-GEMM types & adapter forwarders targeting TensorKit's documented internal CUDA adapter API
# (single unified cache across TensorKit and MPSKit; `_is_entry_pinned` stays local so
# `mpskit_cutensor_cache.jl` can define `_is_entry_pinned(::_CuTensorPlanEntry)` without conflict).
const _GEMM_SUPPORTED_T = TensorKit.GemmSupportedEltype
const GemmBlockDesc = TensorKit.GemmBlockDesc
const _GemmPlan = TensorKit.AbstractGemmPlan

@inline _cuda_ctx() = CUDA.context()
@inline _gemm_ctx_id(ctx) = TensorKit.gemm_ctx_id(ctx)
@inline _cuda_ctx_id() = TensorKit.gemm_ctx_id(CUDA.context())
@inline _cuda_ctx_isvalid(ctx) = TensorKit.cuda_ctx_isvalid(ctx)
@inline _is_gemm_capturing() = CUDA.is_capturing(CUDA.stream())
@inline _is_gemm_capturing(st) = TensorKit.is_gemm_capturing(st)
@inline _gemm_stream_id() = TensorKit.gemm_stream_id(CUDA.stream())
@inline _gemm_stream_id(st) = TensorKit.gemm_stream_id(st)
@inline _cuda_stream_id() = TensorKit.gemm_stream_id(CUDA.stream())
@inline _gemm_device_id(data) = TensorKit.gemm_device_id(data)
@inline _with_gemm_dev(f, dev_or_data) = TensorKit.with_gemm_dev(f, dev_or_data)
@inline _with_gemm_dev(f, did::Int) = TensorKit.with_gemm_dev(f, CUDA.CuDevice(did))
@inline _gemm_scalar(::Type{T}, x) where {T} = TensorKit.gemm_scalar(T, x)
@inline _raw_cu_ptr(x) = TensorKit.raw_cu_ptr(x)
@inline _drain_retired_streams!() = TensorKit.drain_retired_streams!()
@inline _is_stream_live(wr) = TensorKit.is_stream_live(wr)
@inline _alloc_on_helper_stream(f, ctx = _cuda_ctx()) = TensorKit.alloc_on_helper_stream(f, ctx)
@inline _ensure_gemm_scalars_seeded!(ctx, ::Type{T}) where {T} = TensorKit.ensure_gemm_scalars_seeded!(ctx, T)
@inline _gemm_scalar_ref(ctx, ::Type{T}, val) where {T} = TensorKit.gemm_scalar_ref(ctx, T, val)
@inline _get_ptr_scratch(ctx, nl::Int; lease::Bool = false) = TensorKit.get_ptr_scratch(ctx, nl; lease)
@inline _lookup_gemm_plan(key, st, capturing::Bool = false, sid::UInt64 = UInt64(0); lease::Bool = false) =
    TensorKit.lookup_gemm_plan(key, st, capturing, sid; lease)
@inline _cache_gemm_plan!(key, plan; lease::Bool = false) = TensorKit.cache_gemm_plan!(key, plan; lease)
@inline _release_gemm_plan!(plan) = TensorKit.release_gemm_plan!(plan)
@inline _in_flight_count(plan) = TensorKit.gemm_in_flight_count(plan)
@inline _build_gemm_plan(descs, ctx) = TensorKit.build_gemm_plan(descs, ctx)
@inline _execute_gemm_plan!(plan, dataC, dataA, dataB, α, β, transA::Bool, transB::Bool) =
    TensorKit.execute_gemm_plan!(plan, dataC, dataA, dataB, α, β, transA, transB)
@inline _get_dense_mul_plan(bsA, bsB, bsC, adjA::Bool, adjB::Bool, ::Type{T}, ctx; lease::Bool = false) where {T} =
    TensorKit.get_dense_mul_plan(bsA, bsB, bsC, adjA, adjB, T, ctx; lease)
@inline _cu_buffers_overlap(a, b) = TensorKit.cu_buffers_overlap(a, b)
@inline _with_valid_ctx(f, ctx) = TensorKit.with_valid_ctx(f, ctx)
@inline _collect_valid_ctxs!(ctxs, entries) = TensorKit.collect_valid_ctxs!(ctxs, entries)
@inline _sync_context!(ctx) = TensorKit.sync_context!(ctx)
@inline _safe_unsafe_free!(v) = TensorKit.safe_unsafe_free!(v)
@inline _free_gemm_plan!(plan) = TensorKit.free_gemm_plan!(plan)

include("mpskit_cutensor_cache.jl")
include("mpskit_cutensor_backend.jl")
include("mpskit_gpu_gemm.jl")
include("mpskit_gpu_contract.jl")
include("mpskit_blockwise_transfer.jl")

# Reusable page-locked host scratch buffers backed by CUDA.HostMemory
const _PINNED_ALLOC_BYTES = Threads.Atomic{Int64}(Int64(0))

mutable struct _PinnedHostBuf{T}
    data::Vector{T}
    mem::CUDA.HostMemory
    ctx::CUDA.CuContext
    nbytes::Int64
    freed::Bool
end

function _free_pinned_buf!(buf::_PinnedHostBuf)
    buf.freed && return nothing
    buf.freed = true
    nb = buf.nbytes
    if nb > 0
        buf.nbytes = Int64(0)
        Threads.atomic_sub!(_PINNED_ALLOC_BYTES, nb)
    end
    mem = buf.mem
    if pointer(mem) != C_NULL && _cuda_ctx_isvalid(buf.ctx)
        try
            CUDA.context!(() -> CUDA.free(mem), buf.ctx)
        catch e
            e isa CUDA.CuError || rethrow()
        end
    end
    return nothing
end

function _alloc_pinned_buf(::Type{T}, n::Int)::_PinnedHostBuf{T} where {T}
    need = max(n, 1); ctx = _cuda_ctx()
    nbytes = Int64(need) * Int64(sizeof(T))
    mem = CUDA.alloc(CUDA.HostMemory, Int(nbytes))
    data = unsafe_wrap(Array, convert(Ptr{T}, pointer(mem)), (need,); own = false)
    Threads.atomic_add!(_PINNED_ALLOC_BYTES, nbytes)
    buf = _PinnedHostBuf{T}(data, mem, ctx, nbytes, false)
    finalizer(_free_pinned_buf!, buf)
    return buf
end

@inline _total_pinned_pool_bytes()::Int64 = max(Int64(0), _PINNED_ALLOC_BYTES[])

include("gpu_pools.jl")
include("mpskit_krylov_vec.jl")
include("host_basis/flat_traits.jl")
include("host_basis/basis.jl")
include("host_basis/primitives.jl")
include("host_basis/kernels.jl")
include("mpskit_gpu_hw_probe.jl")
include("mpskit_gpu_kernels.jl")
include("mpskit_gpu_qr.jl")
include("mpskit_gpu_svd_f64.jl")
include("mpskit_gpu_svd.jl")
include("host_env/registration.jl")
include("host_env/dev_cache.jl")
include("host_env/staging.jl")
include("host_env/oom_reclaim.jl")
include("host_env/slots.jl")
include("mpskit_memlog.jl")

function _reclaim_idle_gpu_caches!(; include_pinned::Bool = false, include_shared_caches::Bool = true)::Nothing
    _reclaim_host_scratch!()
    _reclaim_qr_scratch!()
    _reclaim_svd_params!()
    _reclaim_svd_f64_scratch!()
    _reclaim_reduce_scratch!()
    _reclaim_alloc_pair_pool!(_EXCI_ALLOC_POOL, _EXCI_ALLOC_LOCK)
    _reclaim_alloc_pair_pool!(_GRAPH_ALLOC_POOL, _GRAPH_ALLOC_LOCK)
    if include_shared_caches
        TensorKit._reclaim_gpu_gemm_caches!(; include_pinned)
        _reclaim_all_cutensor_caches!(include_pinned)
        _reclaim_blockwise_plans!(; include_pinned)
    end
    return nothing
end

function reclaim_gpu_caches!(; include_pinned::Bool = false)::Nothing
    _reclaim_idle_gpu_caches!(; include_pinned)
    _reclaim_capture_events!()
    _reclaim_capture_streams!()
    _reclaim_host_env_dev_caches!()
    return nothing
end

@inline function _is_cuda_stream_capturing()::Bool
    CUDA.functional() || return false
    st = CUDA.stream()
    CUDA.is_capturing(st) && return true
    ds = CUDA.default_stream()
    return st != ds && CUDA.is_capturing(ds)
end

function _cuda_reclaim_pool!()::Nothing
    CUDA.functional() || return nothing
    CUDA.reclaim()
    return nothing
end

# AbstractDeviceBackend hook implementations for CUDABackend
@inline MPSKit.device_reclaim_caches!(::CUDABackend; include_pinned::Bool = false)::Nothing =
    reclaim_gpu_caches!(; include_pinned)
@inline MPSKit.device_reclaim_pool!(::CUDABackend)::Nothing = _cuda_reclaim_pool!()
@inline MPSKit.is_capturing(::CUDABackend)::Bool = _is_cuda_stream_capturing()
@inline MPSKit.device_is_device_error(::CUDABackend, err)::Bool =
    err isa CUDA.CuError || err isa CUDA.OutOfGPUMemoryError
@inline function MPSKit.device_sync!(::CUDABackend)::Nothing
    CUDA.functional() && !_is_cuda_stream_capturing() && CUDA.synchronize()
    return nothing
end
@inline function MPSKit.device_free_bytes(::CUDABackend)
    CUDA.functional() || return nothing
    try
        return Int(isdefined(CUDA, :free_memory) ? CUDA.free_memory() : CUDA.available_memory())
    catch
        return nothing
    end
end
@inline MPSKit.device_cutensor_backend(::CUDABackend; kwargs...) =
    _cached_cutensor_backend(; kwargs...)
@inline MPSKit.device_fp32_to_fp64_ratio(::CUDABackend)::Float64 = gpu_fp32_to_fp64_ratio()
@inline MPSKit.device_clear_host_env_caches!(
    ::CUDABackend, slots; unregister_host::Bool = false, drop_lru::Bool = true
)::Nothing = _clear_host_env_dev_caches_ext!(slots; unregister_host, drop_lru)
@inline MPSKit.device_invalidate_host_env_slot!(::CUDABackend, slots, i)::Nothing =
    _invalidate_host_env_dev_slot_ext!(slots, i)
@inline MPSKit.device_trim_host_env_cache!(::CUDABackend, slots; keep = nothing)::Nothing =
    _trim_host_env_dev_cache_ext!(slots; keep)
@inline MPSKit.device_set_slot_block!(
    ::CUDABackend, storage, slots, site, block_idx::Int, x_block
) = _set_dev_slot_block_ext!(storage, slots, site, block_idx, x_block)
@inline MPSKit.device_zero_slot_block!(
    ::CUDABackend, storage, slots, site, block_idx::Int, dev_slot
) = _zero_dev_slot_block_ext!(storage, slots, site, block_idx, dev_slot)
@inline MPSKit.device_memlog_available(::CUDABackend)::Bool = _gpu_memlog_available()
@inline MPSKit.device_memlog_reset_hwm!(::CUDABackend)::Nothing = _gpu_memlog_reset_hwm!()
@inline MPSKit.device_memlog_snapshot(::CUDABackend) = _gpu_memlog_snapshot()
@inline MPSKit.device_memlog_clear_oom_snapshot!(::CUDABackend)::Nothing =
    _gpu_memlog_clear_oom_snapshot!()
@inline MPSKit.device_memlog_take_oom_snapshot!(::CUDABackend, err) =
    _gpu_memlog_take_oom_snapshot!(err)
@inline MPSKit.device_memlog_stage_stats(::CUDABackend) = _gpu_memlog_stage_stats()
@inline MPSKit.device_memlog_host_breakdown(::CUDABackend) = _gpu_memlog_host_breakdown()

const _ALLOC_PAIR_POOL_MAX_PER_KEY = 4
const _ALLOC_PAIR_POOL_MAX_TOTAL = 16
const _ALLOC_PAIR_IDLE_CAP_BYTES = _GPU_SCRATCH_IDLE_CAP_BYTES
const _EXCI_ALLOC_POOL = Dict{Tuple{UInt, DataType}, Vector{Tuple{Any, Any}}}()
const _EXCI_ALLOC_LOCK = ReentrantLock()
const _GRAPH_ALLOC_POOL = Dict{Tuple{UInt, DataType}, Vector{Tuple{Any, Any}}}()
const _GRAPH_ALLOC_LOCK = ReentrantLock()

function _free_alloc_pair!(a1, a2)
    isnothing(a1) || MPSKit._release_allocator!(a1)
    isnothing(a2) || MPSKit._release_allocator!(a2)
    return nothing
end

function _checkout_alloc_pair!(pool, lock, ctx_id::UInt, ::Type{M}) where {M}
    key = (ctx_id, M)
    pair = @lock lock begin
        stack = get(pool, key, nothing)
        if !isnothing(stack) && !isempty(stack)
            p = pop!(stack)
            isempty(stack) && delete!(pool, key)
            p
        else
            nothing
        end
    end
    if isnothing(pair)
        return (
            TensorOperations.CUDABufferAllocator(; memory = M),
            TensorOperations.CUDABufferAllocator(; memory = M),
        )
    end
    a1, a2 = pair
    empty!(a1)
    empty!(a2)
    return a1, a2
end

function _checkin_alloc_pair!(
        pool, lock, ctx::CUDA.CuContext, ctx_id::UInt, ::Type{M}, a1, a2
    ) where {M}
    if !_cuda_ctx_isvalid(ctx)
        @lock lock begin
            for k in collect(keys(pool))
                k[1] == ctx_id && delete!(pool, k)
            end
        end
        return nothing
    end
    if _cuda_ctx_id() != ctx_id
        CUDA.context!(ctx) do
            _free_alloc_pair!(a1, a2)
        end
        return nothing
    end
    isnothing(a1) || empty!(a1)
    isnothing(a2) || empty!(a2)
    capturing = _is_gemm_capturing()
    capturing || _trim_alloc_pair_idle!(ctx, a1, a2; cap = _ALLOC_PAIR_IDLE_CAP_BYTES)
    evicted = Tuple{Any, Any}[]
    stored = false
    if !isnothing(a1) && !isnothing(a2)
        key = (ctx_id, M)
        stored = @lock lock begin
            stack = get(pool, key, nothing)
            if !isnothing(stack) && length(stack) >= _ALLOC_PAIR_POOL_MAX_PER_KEY
                false
            else
                total = sum(length, values(pool); init = 0)
                while total >= _ALLOC_PAIR_POOL_MAX_TOTAL
                    victim_key = nothing
                    for (k, st) in pool
                        isempty(st) && continue
                        if k != key
                            victim_key = k
                            break
                        elseif isnothing(victim_key)
                            victim_key = k
                        end
                    end
                    isnothing(victim_key) && break
                    vst = pool[victim_key]
                    ev_pair = popfirst!(vst)
                    isempty(vst) && delete!(pool, victim_key)
                    total -= 1
                    victim_key[1] == ctx_id && push!(evicted, ev_pair)
                end
                dst = get!(pool, key) do
                    Tuple{Any, Any}[]
                end
                if length(dst) < _ALLOC_PAIR_POOL_MAX_PER_KEY
                    push!(dst, (a1, a2))
                    true
                else
                    false
                end
            end
        end
    end
    for (ev1, ev2) in evicted
        _free_alloc_pair!(ev1, ev2)
    end
    stored || _free_alloc_pair!(a1, a2)
    return nothing
end

function _reclaim_alloc_pair_pool!(pool, lock)::Nothing
    CUDA.functional() && _is_gemm_capturing() && return nothing
    entries = @lock lock begin
        out = Tuple{UInt, Any, Any}[]
        for ((cid, _), stack) in pool
            for (a1, a2) in stack
                push!(out, (cid, a1, a2))
            end
        end
        empty!(pool)
        out
    end
    isempty(entries) && return nothing
    cur_cid = CUDA.functional() ? _cuda_ctx_id() : UInt(0)
    for (cid, a1, a2) in entries
        cid == cur_cid && _free_alloc_pair!(a1, a2)
    end
    return nothing
end

if MPSKit.Defaults.buffering
    function MPSKit._acquire_excitation_allocators!(
            ::MPSKit.ExcitationScratch, ::MPSKit.QP, ::Type{<:CuArray{<:Any, 1, M}},
            ::MPSKit.SerialScheduler
        ) where {M}
        ctx = _cuda_ctx()
        ctx_id = _gemm_ctx_id(ctx)
        a1, a2 = _checkout_alloc_pair!(_EXCI_ALLOC_POOL, _EXCI_ALLOC_LOCK, ctx_id, M)
        return (a1, a2), (a2,), (ctx, ctx_id, M, a1, a2)
    end
end

function MPSKit._release_excitation_allocators!(
        ::MPSKit.ExcitationScratch,
        token::Tuple{CUDA.CuContext, UInt, DataType, Any, Any},
    )
    ctx, ctx_id, M, a1, a2 = token
    _checkin_alloc_pair!(_EXCI_ALLOC_POOL, _EXCI_ALLOC_LOCK, ctx, ctx_id, M, a1, a2)
    return nothing
end

# Keep capture CuStreams alive in a per-context pool so CUDA.jl's pool_free finalizers
# for CuRefValue / temporary GPU allocations made on cap_stream never target a destroyed stream.
const _CAPTURE_STREAM_POOL_MAX_PER_CTX = 16
const _CAPTURE_STREAM_POOL = Dict{UInt, Vector{CUDA.CuStream}}()
const _CAPTURE_STREAM_LOCK = ReentrantLock()
const _CAPTURE_EVENT_POOL = Dict{UInt, Vector{CUDA.CuEvent}}()
const _CAPTURE_EVENT_LOCK = ReentrantLock()

function _checkout_capture_event(ctx_id::UInt)
    ev = @lock _CAPTURE_EVENT_LOCK begin
        stack = get(_CAPTURE_EVENT_POOL, ctx_id, nothing)
        picked = nothing
        if !isnothing(stack)
            while !isempty(stack)
                cand = pop!(stack)
                if _cuda_ctx_isvalid(cand.ctx) && _gemm_ctx_id(cand.ctx) == ctx_id
                    picked = cand
                    break
                end
            end
            isempty(stack) && delete!(_CAPTURE_EVENT_POOL, ctx_id)
        end
        picked
    end
    return isnothing(ev) ? CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING) : ev
end

function _checkin_capture_event!(ctx::CUDA.CuContext, ctx_id::UInt, ev::Union{Nothing, CUDA.CuEvent})
    isnothing(ev) && return nothing
    if !_cuda_ctx_isvalid(ctx)
        @lock _CAPTURE_EVENT_LOCK delete!(_CAPTURE_EVENT_POOL, ctx_id)
        return nothing
    end
    (_cuda_ctx_isvalid(ev.ctx) && _gemm_ctx_id(ev.ctx) == ctx_id && _cuda_ctx_id() == ctx_id) || return nothing
    @lock _CAPTURE_EVENT_LOCK begin
        stack = get!(_CAPTURE_EVENT_POOL, ctx_id) do
            CUDA.CuEvent[]
        end
        length(stack) < 16 && push!(stack, ev)
    end
    return nothing
end

function _reclaim_capture_events!()::Nothing
    @lock _CAPTURE_EVENT_LOCK empty!(_CAPTURE_EVENT_POOL)
    return nothing
end

function _checkout_capture_stream(ctx_id::UInt)
    s = @lock _CAPTURE_STREAM_LOCK begin
        stack = get(_CAPTURE_STREAM_POOL, ctx_id, nothing)
        picked = nothing
        if !isnothing(stack)
            while !isempty(stack)
                cand = pop!(stack)
                if _cuda_ctx_isvalid(cand.ctx) && _gemm_ctx_id(cand.ctx) == ctx_id
                    picked = cand
                    break
                end
            end
            isempty(stack) && delete!(_CAPTURE_STREAM_POOL, ctx_id)
        end
        picked
    end
    return isnothing(s) ? CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING) : s
end

function _checkin_capture_stream!(ctx::CUDA.CuContext, ctx_id::UInt, s::Union{Nothing, CUDA.CuStream})
    isnothing(s) && return nothing
    if !_cuda_ctx_isvalid(ctx)
        @lock _CAPTURE_STREAM_LOCK delete!(_CAPTURE_STREAM_POOL, ctx_id)
        return nothing
    end
    (_cuda_ctx_isvalid(s.ctx) && _gemm_ctx_id(s.ctx) == ctx_id) || return nothing
    @lock _CAPTURE_STREAM_LOCK begin
        stack = get!(_CAPTURE_STREAM_POOL, ctx_id) do
            CUDA.CuStream[]
        end
        length(stack) < _CAPTURE_STREAM_POOL_MAX_PER_CTX && push!(stack, s)
    end
    return nothing
end

function _reclaim_capture_streams!()::Nothing
    @lock _CAPTURE_STREAM_LOCK empty!(_CAPTURE_STREAM_POOL)
    return nothing
end

_checkout_graph_allocators(ctx_id::UInt, ::Type{M}) where {M} =
    _checkout_alloc_pair!(_GRAPH_ALLOC_POOL, _GRAPH_ALLOC_LOCK, ctx_id, M)
_checkin_graph_allocators!(ctx::CUDA.CuContext, ctx_id::UInt, ::Type{M}, ws_alloc, out_alloc) where {M} =
    _checkin_alloc_pair!(_GRAPH_ALLOC_POOL, _GRAPH_ALLOC_LOCK, ctx, ctx_id, M, ws_alloc, out_alloc)

# Shared CUDA Graph runtime state & lifecycle helpers for `GraphCapturedOperator` and
# `LazyGraphCapturedOperator`.
#
# Ownership contract:
# - `x_buf`, `y_buf` (when not backed by `out_alloc`), `graph_exec`: owned and released on `release!`.
# - `ws_alloc`, `out_alloc`, `stream`: checked out from module pools and returned on `release!`.
# - `plan_backend`: freed on `release!` iff `owns_plan_backend == true` (true when eagerly
#   created via `CachedCuTENSORBackend()`; false when borrowing an existing or shared cached backend).
mutable struct _GraphCaptureState{X, Y, A, S}
    x_buf::Union{Nothing, X}
    y_buf::Union{Nothing, Y}
    ws_alloc::Union{Nothing, A}
    out_alloc::Union{Nothing, A}
    plan_backend::Union{Nothing, CachedCuTENSORBackend}
    owns_plan_backend::Bool
    graph_exec::Union{Nothing, CUDA.CuGraphExec}
    stream::Union{Nothing, S}
    replay_stream::Union{Nothing, CUDA.CuStream}
    const ctx::CUDA.CuContext
    const ctx_id::UInt
    const mem_type::DataType
end

function _sync_graph_state_streams(st::_GraphCaptureState)
    cur_stream = CUDA.stream()
    CUDA.synchronize(cur_stream)
    rs = st.replay_stream
    if !isnothing(rs) && rs !== cur_stream
        CUDA.synchronize(rs)
    end
    if !isnothing(st.stream) && st.stream !== cur_stream && st.stream !== rs
        CUDA.synchronize(st.stream)
    end
    return nothing
end

function _graph_state_has_resources(st::_GraphCaptureState)::Bool
    return !isnothing(st.graph_exec) || !isnothing(st.plan_backend) ||
        !isnothing(st.x_buf) || !isnothing(st.y_buf) ||
        !isnothing(st.ws_alloc) || !isnothing(st.out_alloc) ||
        !isnothing(st.stream) || !isnothing(st.replay_stream)
end

function _release_graph_state!(st::_GraphCaptureState)::Nothing
    _graph_state_has_resources(st) || return nothing
    ctx_valid = _cuda_ctx_isvalid(st.ctx)
    if ctx_valid
        # Synchronize current stream, last replay stream, and capture stream inside `st.ctx`
        # before freeing or returning pooled buffers, preventing races with in-flight replays.
        CUDA.context!(st.ctx) do
            _sync_graph_state_streams(st)
        end
    end

    exec = st.graph_exec
    st.graph_exec = nothing
    isnothing(exec) || finalize(exec)

    pb = st.plan_backend
    owns_pb = st.owns_plan_backend
    st.plan_backend = nothing
    st.owns_plan_backend = false
    if owns_pb && !isnothing(pb)
        if ctx_valid && !isnothing(st.stream)
            CUDA.context!(st.ctx) do
                CUDA.stream!(st.stream) do
                    MPSKit.release!(pb)
                end
            end
        else
            MPSKit.release!(pb)
        end
    end
    isnothing(st.stream) || _unpin_mpskit_graph_stream!(st.stream)

    if ctx_valid
        y_in_out = !isnothing(st.y_buf) && !isnothing(st.out_alloc) &&
            MPSKit.in_scratch(st.y_buf, st.out_alloc)
        if !isnothing(st.y_buf) && !y_in_out && !isempty(st.y_buf.data)
            _safe_unsafe_free!(st.y_buf.data)
        end
        if !isnothing(st.x_buf) && !isempty(st.x_buf.data)
            _safe_unsafe_free!(st.x_buf.data)
        end
    end
    for alloc in (st.ws_alloc, st.out_alloc)
        !isnothing(alloc) && empty!(alloc)
    end
    _checkin_graph_allocators!(st.ctx, st.ctx_id, st.mem_type, st.ws_alloc, st.out_alloc)
    _checkin_capture_stream!(st.ctx, st.ctx_id, st.stream)
    st.x_buf = nothing
    st.y_buf = nothing
    st.ws_alloc = nothing
    st.out_alloc = nothing
    st.stream = nothing
    st.replay_stream = nothing
    return nothing
end

function _warmup_graph_op!(op_ws, x_buf, ws_alloc, out_alloc, cap_stream)
    y_warm = nothing
    CUDA.stream!(cap_stream) do
        for _ in 1:3
            empty!(ws_alloc)
            empty!(out_alloc)
            y_warm = MPSKit.apply_into_scratch(op_ws, x_buf, out_alloc)
            CUDA.synchronize(cap_stream)
            need_resize = false
            if ws_alloc.max_offset > length(ws_alloc)
                empty!(ws_alloc)
                resize!(ws_alloc, ws_alloc.max_offset)
                need_resize = true
            end
            if out_alloc.max_offset > length(out_alloc)
                empty!(out_alloc)
                resize!(out_alloc, out_alloc.max_offset)
                need_resize = true
            end
            need_resize || break
        end
    end
    return y_warm
end

function _capture_graph_exec(op_ws, x_buf, ws_alloc, out_alloc, cap_stream, mode, ::Type{YC}, label::AbstractString; upload::Bool = false) where {YC}
    y_cap = Ref{Union{Nothing, YC}}(nothing)
    alloc0 = _CAPTURE_USES_MODE ? 0 : _cuda_alloc_count()
    graph = _cuda_capture(cap_stream, mode) do
        empty!(ws_alloc)
        empty!(out_alloc)
        y_cap[] = MPSKit.apply_into_scratch(op_ws, x_buf, out_alloc)
    end
    alloc1 = _CAPTURE_USES_MODE ? 0 : _cuda_alloc_count()
    dalloc = alloc1 - alloc0
    if isnothing(graph)
        @debug "$label: CUDA.capture returned nothing; falling back" op = typeof(op_ws)
        return nothing, nothing
    elseif _graph_has_alloc_nodes(graph) || (!_CAPTURE_USES_MODE && dalloc > 0)
        @debug "$label: rejecting graph with allocations during capture" op = typeof(op_ws) dalloc
        y_cap[] = nothing
        finalize(graph)
        CUDA.synchronize(cap_stream)
        empty!(ws_alloc)
        empty!(out_alloc)
        return nothing, nothing
    else
        exec = CUDA.instantiate(graph)
        finalize(graph)
        if upload && isdefined(CUDA, :upload)
            CUDA.upload(exec, cap_stream)
            CUDA.synchronize(cap_stream)
        end
        empty!(ws_alloc)
        empty!(out_alloc)
        return exec, y_cap[]
    end
end

@inline function _launch_graph_replay!(st::_GraphCaptureState, x::TensorMap)
    xb = st.x_buf
    yb = st.y_buf
    x.data === xb.data || copy!(xb, x)
    s = CUDA.stream()
    st.replay_stream = s
    CUDA.launch(st.graph_exec::CUDA.CuGraphExec, s)
    return yb
end

"""
    GraphCapturedOperator(op, x_template; mode = CUDA.STREAM_CAPTURE_MODE_RELAXED)

Wrap a GPU linear operator `op` with a captured `CUDA.CuGraphExec` backed by fixed input/output
buffers (`x_buf`, `y_buf`) and dedicated `CUDABufferAllocator` scratch (`ws_alloc`, `out_alloc`)
isolated from any Krylov basis allocator.

`mode` defaults to `CUDA.STREAM_CAPTURE_MODE_RELAXED` because `cuBLAS` on CUDA.jl 6.4.x /
CUDA 13.x invalidates capture in `GLOBAL`/`THREAD_LOCAL` modes (matching CUDA.jl 6.5's default).
Construction runs warmup pass(es) outside capture to initialize library handles, kernels, plan
caches, persistent scalar refs, and buffer sizes, then captures a single pass into a CUDA graph.
If capture fails or returns `nothing`, `active[]` is set to `false` and calls transparently fall
back to `op(x)`.
"""
mutable struct GraphCapturedOperator{O, X, Y, A, S} <: MPSKit.DerivativeOperator
    op::O
    core::_GraphCaptureState{X, Y, A, S}
    active::Base.RefValue{Bool}
end

function Base.getproperty(g::GraphCapturedOperator, name::Symbol)
    if name === :op || name === :core || name === :active
        return getfield(g, name)
    end
    return getproperty(getfield(g, :core), name)
end

function Base.setproperty!(g::GraphCapturedOperator, name::Symbol, val)
    if name === :op || name === :core || name === :active
        return setfield!(g, name, val)
    end
    return setproperty!(getfield(g, :core), name, val)
end

@inline function _cuda_alloc_count()
    cc = CUDA.CUDACore
    if isdefined(cc, :alloc_stats)
        return cc.alloc_stats.alloc_count
    end
    return 0
end

function _graph_has_alloc_nodes(graph::CUDA.CuGraph)
    cc = CUDA.CUDACore
    count = Ref{Csize_t}(0)
    cc.cuGraphGetNodes(graph, C_NULL, count)
    n = Int(count[])
    n == 0 && return false
    handles = Vector{cc.CUgraphNode}(undef, n)
    cc.cuGraphGetNodes(graph, handles, count)
    n_actual = min(n, Int(count[]))
    ntype = Ref{cc.CUgraphNodeType}()
    for i in 1:n_actual
        cc.cuGraphNodeGetType(handles[i], ntype)
        t = ntype[]
        if t == cc.CU_GRAPH_NODE_TYPE_MEM_ALLOC || t == cc.CU_GRAPH_NODE_TYPE_MEM_FREE
            return true
        end
    end
    return false
end

function GraphCapturedOperator(
        op, x_template::TensorMap;
        mode = CUDA.STREAM_CAPTURE_MODE_RELAXED,
    )
    data = x_template.data
    data isa CuArray || throw(ArgumentError("GraphCapturedOperator requires a CuArray-backed TensorMap"))
    M = _memory_type(data)
    ctx = _cuda_ctx()
    ctx_id = UInt(ctx.handle)
    x_buf = similar(x_template)
    copy!(x_buf, x_template)
    ws_alloc, out_alloc = _checkout_graph_allocators(ctx_id, M)
    # Dedicated plan cache owned by this operator so its CuTensorPlan workspaces are never
    # evicted while `graph_exec` is active and are freed cleanly only after `finalize(graph_exec)`.
    # Only allocate a dedicated plan cache when at least one leaf upgrades; custom backends
    # (e.g. QSGpuMPSBackend) are preserved intact while rebinding allocator to `ws_alloc`.
    plan_backend = _needs_plan_backend(op) ? CachedCuTENSORBackend() : nothing
    owns_plan_backend = !isnothing(plan_backend)
    op_ws = _with_backend_and_allocator(op, plan_backend, ws_alloc)
    cap_stream = _checkout_capture_stream(ctx_id)
    # Ensure any pending writes to `op` environments or `x_template` complete before warmup on `cap_stream`.
    CUDA.synchronize(CUDA.stream())

    y_buf = nothing
    graph_exec = nothing
    active = Ref(false)
    try
        y_buf = _warmup_graph_op!(op_ws, x_buf, ws_alloc, out_alloc, cap_stream)
        exec, y_cap = _capture_graph_exec(
            op_ws, x_buf, ws_alloc, out_alloc, cap_stream, mode, Any, "GraphCapturedOperator";
            upload = true,
        )
        if !isnothing(exec)
            graph_exec = exec
            isnothing(y_cap) || (y_buf = y_cap)
            active[] = true
        end
    catch err
        err isa InterruptException && rethrow()
        @debug "GraphCapturedOperator: capture failed; falling back to uncaptured operator" op = typeof(op) exception = (err, catch_backtrace())
        graph_exec = nothing
        active[] = false
    end

    Y = isnothing(y_buf) ? Any : typeof(y_buf)
    core = _GraphCaptureState{typeof(x_buf), Y, typeof(ws_alloc), typeof(cap_stream)}(
        x_buf, y_buf, ws_alloc, out_alloc, plan_backend, owns_plan_backend,
        graph_exec, cap_stream, nothing, ctx, ctx_id, M,
    )
    g = GraphCapturedOperator{typeof(op), typeof(x_buf), Y, typeof(ws_alloc), typeof(cap_stream)}(
        op, core, active,
    )
    active[] || MPSKit.release!(g)
    return g
end

@inline function _can_replay_input(g::GraphCapturedOperator, x)
    core = g.core
    return g.active[] && !isnothing(core.graph_exec) &&
        !isnothing(core.x_buf) && !isnothing(core.y_buf) &&
        x isa TensorMap &&
        space(x) == space(core.x_buf) &&
        scalartype(x) === scalartype(core.x_buf) &&
        TensorKit.storagetype(x) === TensorKit.storagetype(core.x_buf)
end

@inline _replay!(g::GraphCapturedOperator, x) = _launch_graph_replay!(g.core, x)

function (g::GraphCapturedOperator)(x)
    if _can_replay_input(g, x)
        return copy(_replay!(g, x))
    end
    return g.op(x)
end
function (g::GraphCapturedOperator)(x, t::Number)
    g.op isa Base.Fix2 && return g.op.x == t ? g(x) : g.op.f(x, t)
    g.op isa MPSKit.DerivativeOperator && return g(x)
    return g.op(x, t)
end

function MPSKit.apply_into_scratch(g::GraphCapturedOperator, x, out::MPSKit.BufferAllocator)
    if _can_replay_input(g, x)
        y_src = _replay!(g, x)
        y = TensorOperations.tensoralloc(typeof(y_src), space(y_src), Val(true), out)
        return y.data === y_src.data ? y : copy!(y, y_src)
    end
    return MPSKit.apply_into_scratch(g.op, x, out)
end

function LinearAlgebra.mul!(y::TensorMap, g::GraphCapturedOperator, x::TensorMap)
    yb = g.core.y_buf
    if _can_replay_input(g, x) &&
            space(y) == space(yb) &&
            scalartype(y) === scalartype(yb) &&
            TensorKit.storagetype(y) === TensorKit.storagetype(yb)
        y_src = _replay!(g, x)
        return y.data === y_src.data ? y : copy!(y, y_src)
    end
    return copy!(y, g.op(x))
end

_inner_op(op::Base.Fix2) = _inner_op(op.f)
_inner_op(op::MPSKit.MultipliedOperator) = _inner_op(op.op)
_inner_op(op) = op

TensorKit.domain(g::GraphCapturedOperator) = TensorKit.domain(_inner_op(g.op))
TensorKit.codomain(g::GraphCapturedOperator) = TensorKit.codomain(_inner_op(g.op))
VectorInterface.scalartype(g::GraphCapturedOperator) = VectorInterface.scalartype(_inner_op(g.op))

function MPSKit.release!(g::GraphCapturedOperator)
    g.active[] = false
    _release_graph_state!(g.core)
    return g
end

function Base.show(io::IO, g::GraphCapturedOperator)
    status = g.active[] ? "active" : "inactive"
    xb = g.core.x_buf
    print(io, "GraphCapturedOperator(", status, ", op=", typeof(g.op))
    isnothing(xb) || print(io, ", space=", space(xb))
    print(io, ")")
    return nothing
end

MPSKit._is_graph_captured(::GraphCapturedOperator) = true

@noinline function _build_graph_captured_operator(op, x_template, mode)
    return GraphCapturedOperator(Base.inferencebarrier(op), Base.inferencebarrier(x_template); mode)
end

function MPSKit.graph_captured_operator(
        op, x_template::TensorMap;
        mode = CUDA.STREAM_CAPTURE_MODE_RELAXED,
    )
    x_template.data isa CuArray || return op
    _op_aliases_host_env_cache(op) && return op
    if op isa MPSKit.ScratchOutputOperator
        op′ = MPSKit.graph_captured_operator(op.op, x_template; mode)
        op′ === op.op && return op
        return MPSKit.ScratchOutputOperator(op′, op.allocator, op.remaining)
    end
    # Scalar multiply on `MultipliedOperator` (and unbound/bound `TimedOperator`) allocates
    # outside `apply_into_scratch`; keep `CachedCuTENSORBackend` instead of graph-capturing it.
    (op isa MPSKit.MultipliedOperator || op isa Base.Fix2{<:MPSKit.MultipliedOperator}) && return op
    op isa GraphCapturedOperator && return op
    return _build_graph_captured_operator(op, x_template, mode)
end

# Lazy type-stable CUDA Graph capture operator (zero Core.Box, scalar-promotion-safe)
# ----------------------------------------------------------------------------------
const _CaptureMode = typeof(CUDA.STREAM_CAPTURE_MODE_RELAXED)
const _GRAPH_UNINIT = UInt8(0x00)
const _GRAPH_ACTIVE = UInt8(0x01)
const _GRAPH_FALLBACK = UInt8(0x02)

@inline function _tensor_type_for(::Type{TensorMap{T0, S, N1, N2, M0}}, ::Type{T}) where {T0, S, N1, N2, M0, T}
    T === T0 && return TensorMap{T0, S, N1, N2, M0}
    M = TensorKit.similarstoragetype(M0, T)
    return TensorMap{T, S, N1, N2, M}
end

@inline _supports_capture_type(::Type{<:MPSKit.PrecomputedCDerivative}, ::Type{X}) where {X} = X <: MPSKit.MPSBondTensor
@inline _supports_capture_type(::Type{<:MPSKit.PrecomputedACDerivative}, ::Type{X}) where {X} = X <: MPSKit.MPSTensor
@inline _supports_capture_type(::Type{<:MPSKit.PrecomputedAC2Derivative}, ::Type{X}) where {X} = X <: MPSKit.MPOTensor
@inline _supports_capture_type(::Type{<:MPSKit.JordanMPO_C_Hamiltonian}, ::Type{X}) where {X} = X <: MPSKit.MPSBondTensor
@inline _supports_capture_type(::Type{<:MPSKit.JordanMPO_AC_Hamiltonian{<:Any, <:Any, O3}}, ::Type{X}) where {O3, X} =
    !(O3 <: MPSKit.MPODerivativeOperator) && X <: MPSKit.MPSTensor
@inline _supports_capture_type(::Type{<:MPSKit.JordanMPO_AC2_Hamiltonian{<:Any, <:Any, <:Any, O4}}, ::Type{X}) where {O4, X} =
    !(O4 <: MPSKit.MPODerivativeOperator) && X <: MPSKit.MPOTensor
@inline _supports_capture_type(::Type{<:MPSKit.SingleTransferMatrix}, ::Type{X}) where {X} = X <: TensorMap
@inline _supports_capture_type(::Type{<:MPSKit.ProductTransferMatrix}, ::Type{X}) where {X} = X <: TensorMap
@inline _supports_capture_type(::Type{Base.Fix2{F, T}}, ::Type{X}) where {F <: MPSKit.DerivativeOperator, T <: Number, X} =
    _supports_capture_type(F, X)
@inline _supports_capture_type(::Type{<:MPSKit.RegTransferMatrix}, ::Type) = false
@inline _supports_capture_type(::Type{<:MPSKit.MPODerivativeOperator}, ::Type) = false
@inline _supports_capture_type(::Type{<:MPSKit.ProjectionDerivativeOperator}, ::Type) = false
@inline _supports_capture_type(::Type{<:MPSKit.MultipliedOperator}, ::Type) = false
@inline _supports_capture_type(::Type{<:MPSKit.LinearCombination}, ::Type) = false
@inline _supports_capture_type(::Type{<:MPSKit.LazySum}, ::Type) = false
@inline _supports_capture_type(::Type{O}, ::Type) where {O} = MPSKit._supports_scratch_output(O)

@inline function MPSKit._can_graph_capture(
        ::Type{O}, ::Type{X}
    ) where {O, X <: TensorMap{<:Any, <:Any, <:Any, <:Any, <:CuArray}}
    return _supports_capture_type(O, X)
end

const _GRAPH_CAPTURE_AFTER = Ref(4)
@inline _graph_capture_after() = _GRAPH_CAPTURE_AFTER[]
function _set_graph_capture_after!(n::Int)
    n >= 1 || throw(ArgumentError("capture_after must be >= 1, got $n"))
    _GRAPH_CAPTURE_AFTER[] = n
    return n
end

@inline _worth_graph_capture(alg) = true
@inline function _worth_graph_capture(alg::Union{KrylovKit.Lanczos, KrylovKit.Arnoldi})
    return !(alg.maxiter == 1 && alg.krylovdim <= 8)
end

@inline MPSKit._can_graph_capture_instance(op, ::TensorMap) = !_op_aliases_host_env_cache(op)
@inline function MPSKit._can_graph_capture_instance(op, x::TensorMap, alg)
    # Never graph-capture solves whose Krylov basis uses host-staged or non-default GPU storage
    # (`project!!` / `_ensure_buf!` perform D2H transfers / lazy allocations — R-MEM7).
    if hasproperty(alg, :basis) && !(alg.basis isa KrylovKit.OrthonormalBasisSpec)
        return false
    end
    return _worth_graph_capture(alg) && MPSKit._can_graph_capture_instance(op, x)
end
@inline MPSKit._can_graph_capture_instance(::MPSKit.JordanMPO_C_Hamiltonian, ::TensorMap) = false
@inline MPSKit._can_graph_capture_instance(op::MPSKit.SingleTransferMatrix, x::TensorMap) =
    !isnothing(MPSKit._transfer_space(op, space(x)))
@inline function MPSKit._can_graph_capture_instance(op::MPSKit.ProductTransferMatrix, x::TensorMap)
    isempty(op.tms) && return false
    V = space(x)
    for k in reverse(eachindex(op.tms))
        tm = op.tms[k]
        tm isa MPSKit.SingleTransferMatrix || return false
        V = MPSKit._transfer_space(tm, V)
        isnothing(V) && return false
    end
    return true
end
@inline MPSKit._can_graph_capture_instance(op::Base.Fix2, x::TensorMap) =
    MPSKit._can_graph_capture_instance(op.f, x)

mutable struct LazyGraphCapturedOperator{O, X <: TensorMap, Y <: TensorMap, A, S} <: MPSKit.DerivativeOperator
    const op::O
    const mode::_CaptureMode
    const capture_after::Int
    calls::Int
    captures::Int
    replays::Int
    fallbacks::Int
    state::UInt8
    const core::_GraphCaptureState{X, Y, A, S}
end

function Base.getproperty(g::LazyGraphCapturedOperator, name::Symbol)
    if name === :op || name === :mode || name === :capture_after ||
            name === :calls || name === :captures || name === :replays ||
            name === :fallbacks || name === :state || name === :core
        return getfield(g, name)
    end
    return getproperty(getfield(g, :core), name)
end

function Base.setproperty!(g::LazyGraphCapturedOperator, name::Symbol, val)
    if name === :calls || name === :captures || name === :replays ||
            name === :fallbacks || name === :state
        return setfield!(g, name, val)
    end
    return setproperty!(getfield(g, :core), name, val)
end

function LazyGraphCapturedOperator(
        op, x_template::TensorMap, ::Type{T_krylov} = scalartype(x_template);
        mode = CUDA.STREAM_CAPTURE_MODE_RELAXED,
        capture_after::Int = _graph_capture_after(),
    ) where {T_krylov}
    x_template.data isa CuArray || throw(ArgumentError("LazyGraphCapturedOperator requires a CuArray-backed TensorMap"))
    M = _memory_type(x_template.data)
    ctx = _cuda_ctx()
    ctx_id = UInt(ctx.handle)
    T_eff = (T_krylov isa DataType && T_krylov <: Number) ? T_krylov : scalartype(x_template)
    X = _tensor_type_for(typeof(x_template), T_eff)
    Y = X
    A = typeof(TensorOperations.CUDABufferAllocator(; memory = M))
    core = _GraphCaptureState{X, Y, A, CUDA.CuStream}(
        nothing, nothing, nothing, nothing, nothing, false, nothing, nothing, nothing,
        ctx, ctx_id, M,
    )
    return LazyGraphCapturedOperator{typeof(op), X, Y, A, CUDA.CuStream}(
        op, mode, max(1, capture_after),
        0, 0, 0, 0, _GRAPH_UNINIT, core,
    )
end

function MPSKit._lazy_graph_captured_operator(
        op, x_template::TensorMap, ::Type{T_krylov}
    ) where {T_krylov}
    _op_aliases_host_env_cache(op) && return op
    return LazyGraphCapturedOperator(op, x_template, T_krylov)
end

MPSKit._is_graph_captured(::LazyGraphCapturedOperator) = true
MPSKit._supports_scratch_output(::Type{<:LazyGraphCapturedOperator}) = true

@inline function _can_replay_input(g::LazyGraphCapturedOperator{O, X, Y}, x) where {O, X, Y}
    g.state == _GRAPH_ACTIVE || return false
    core = g.core
    xb = core.x_buf
    yb = core.y_buf
    return !isnothing(core.graph_exec) &&
        !isnothing(xb) && !isnothing(yb) &&
        x isa X &&
        space(x) == space(xb) &&
        TensorKit.storagetype(x) === TensorKit.storagetype(xb)
end

@inline function _replay!(g::LazyGraphCapturedOperator{O, X, Y}, x::TensorMap) where {O, X, Y}
    yb = _launch_graph_replay!(g.core, x)::Y
    g.replays += 1
    return yb
end

@noinline function _capture_and_apply!(
        g::LazyGraphCapturedOperator{O, X, Y, A, S}, x::TensorMap, out
    ) where {O, X, Y, A, S}
    (x isa X && x.data isa CuArray) || return nothing
    core = g.core
    caller_stream = CUDA.stream()
    x_buf = similar(x)
    copy!(x_buf, x)

    ws_alloc, out_alloc = _checkout_graph_allocators(core.ctx_id, core.mem_type)
    # Borrow existing or shared cached plan_backend (`owns_plan_backend = false`) so cached
    # plans stay alive across short-lived LazyGraphCapturedOperators.
    plan_backend = if _needs_plan_backend(g.op)
        existing_pb = _extract_plan_backend(g.op)
        isnothing(existing_pb) ? MPSKit.cached_cutensor_backend() : existing_pb
    else
        nothing
    end
    op_ws = _with_backend_and_allocator(g.op, plan_backend, ws_alloc)
    cap_stream = _checkout_capture_stream(core.ctx_id)

    # Entry stream handoff (caller_stream -> cap_stream) without blocking host CPU.
    ev_in = _checkout_capture_event(core.ctx_id)
    CUDA.record(ev_in, caller_stream)
    CUDA.wait(ev_in, cap_stream)

    core.x_buf = x_buf
    core.ws_alloc = ws_alloc
    core.out_alloc = out_alloc
    core.plan_backend = plan_backend
    core.owns_plan_backend = false
    core.stream = cap_stream

    y_warm = nothing
    y_out = nothing
    try
        y_warm = _warmup_graph_op!(op_ws, x_buf, ws_alloc, out_alloc, cap_stream)

        # Materialize the warmup result onto `y_out` BEFORE capture (saves 1 replay on capture call
        # and keeps `y_out` valid even if capture is rejected and `release!` frees `out_alloc`).
        if y_warm isa TensorMap
            yo = isnothing(out) ? similar(y_warm) :
                TensorOperations.tensoralloc(typeof(y_warm), space(y_warm), Val(true), out)
            y_out = yo.data === y_warm.data ? yo : copy!(yo, y_warm)
        end

        if y_warm isa Y
            exec, yc = _capture_graph_exec(
                op_ws, x_buf, ws_alloc, out_alloc, cap_stream, g.mode, Y,
                "LazyGraphCapturedOperator"; upload = false,
            )
            if !isnothing(exec)
                core.graph_exec = exec
                core.y_buf = isnothing(yc) ? y_warm : yc
                g.state = _GRAPH_ACTIVE
                g.captures += 1
            end
        end
    catch err
        err isa InterruptException && rethrow()
        @debug "LazyGraphCapturedOperator: capture failed; falling back" op = typeof(g.op) exception = (err, catch_backtrace())
        g.state = _GRAPH_FALLBACK
    finally
        _checkin_capture_event!(core.ctx, core.ctx_id, ev_in)
    end

    g.state == _GRAPH_ACTIVE || MPSKit.release!(g)
    return y_out
end

function (g::LazyGraphCapturedOperator{O, X, Y})(x) where {O, X, Y}
    if _can_replay_input(g, x)
        return copy(_replay!(g, x))
    end
    if x isa TensorMap
        g.calls += 1
        if g.state == _GRAPH_UNINIT && g.calls >= g.capture_after && (x isa X)
            y_out = _capture_and_apply!(g, x, nothing)
            isnothing(y_out) || return y_out
        end
    end
    g.fallbacks += 1
    return g.op(x)
end
function (g::LazyGraphCapturedOperator)(x, t::Number)
    g.op isa Base.Fix2 && return g.op.x == t ? g(x) : g.op.f(x, t)
    g.op isa MPSKit.DerivativeOperator && return g(x)
    return g.op(x, t)
end

function MPSKit.apply_into_scratch(
        g::LazyGraphCapturedOperator{O, X, Y}, x, out::MPSKit.BufferAllocator
    ) where {O, X, Y}
    if _can_replay_input(g, x)
        y_src = _replay!(g, x)
        y = TensorOperations.tensoralloc(Y, space(y_src), Val(true), out)
        return y.data === y_src.data ? y : copy!(y, y_src)
    end
    if x isa TensorMap
        g.calls += 1
        if g.state == _GRAPH_UNINIT && g.calls >= g.capture_after && (x isa X)
            y_out = _capture_and_apply!(g, x, out)
            isnothing(y_out) || return y_out
        end
    end
    g.fallbacks += 1
    return MPSKit.apply_into_scratch(g.op, x, out)
end

function LinearAlgebra.mul!(y::TensorMap, g::LazyGraphCapturedOperator, x::TensorMap)
    if _can_replay_input(g, x)
        y_src = _replay!(g, x)
        if space(y) == space(y_src) && scalartype(y) === scalartype(y_src) &&
                TensorKit.storagetype(y) === TensorKit.storagetype(y_src)
            return y.data === y_src.data ? y : copy!(y, y_src)
        end
    end
    return copy!(y, g(x))
end

TensorKit.domain(g::LazyGraphCapturedOperator) = TensorKit.domain(_inner_op(g.op))
TensorKit.codomain(g::LazyGraphCapturedOperator) = TensorKit.codomain(_inner_op(g.op))
VectorInterface.scalartype(g::LazyGraphCapturedOperator) = VectorInterface.scalartype(_inner_op(g.op))

function MPSKit.release!(g::LazyGraphCapturedOperator)
    g.state = _GRAPH_FALLBACK
    _release_graph_state!(g.core)
    return g
end

function Base.show(io::IO, g::LazyGraphCapturedOperator)
    status = g.state == _GRAPH_ACTIVE ? "active" :
        (g.state == _GRAPH_UNINIT ? "pending" : "inactive")
    xb = g.core.x_buf
    print(io, "LazyGraphCapturedOperator(", status, ", op=", typeof(g.op))
    isnothing(xb) || print(io, ", space=", space(xb))
    print(io, ")")
    return nothing
end

# Zero-piracy GPU linalg defaults for CuArray-backed tensors
const _GPUBlasTensorMap{T <: LinearAlgebra.BlasFloat, S, N₁, N₂} =
    TensorMap{T, S, N₁, N₂, <:CuVector{T}}
const _GPUBlasAdjointTensorMap{T <: LinearAlgebra.BlasFloat, S, N₁, N₂} =
    TensorKit.AdjointTensorMap{T, S, N₁, N₂, <:TensorMap{T, S, N₂, N₁, <:CuVector{T}}}
const _GPUBlasBlockTensorMap{T <: LinearAlgebra.BlasFloat, S, N₁, N₂} =
    BlockTensorMap{<:TensorMap{T, S, N₁, N₂, <:CuVector{T}}, T, S, N₁, N₂}

@inline function _bt_can_fuse(t::BlockTensorMap)::Bool
    V = space(t)
    return all(MPSKit._sumspace_same_duality, codomain(V).spaces) &&
        all(MPSKit._sumspace_same_duality, domain(V).spaces)
end

@inline MPSKit._default_gpu_svd_alg(::_GPUBlasTensorMap) = TieredGPUSVD()
@inline MPSKit._default_gpu_svd_alg(::_GPUBlasAdjointTensorMap) = TieredGPUSVD()
@inline MPSKit._default_gpu_svd_alg(t::_GPUBlasBlockTensorMap) =
    _bt_can_fuse(t) ? TieredGPUSVD() : nothing
@inline MPSKit._default_gpu_orth_alg(::_GPUBlasTensorMap; positive::Bool = true) =
    TieredGPUQR(; positive)
@inline MPSKit._default_gpu_orth_alg(::_GPUBlasAdjointTensorMap; positive::Bool = true) =
    TieredGPUQR(; positive)
@inline MPSKit._default_gpu_orth_alg(t::_GPUBlasBlockTensorMap; positive::Bool = true) =
    _bt_can_fuse(t) ? TieredGPUQR(; positive) : nothing

# Machine-precision GPU SVD/QR resolvers for MPO canonicalization and rank-revealing SvdCut.
# Avoids `gesvdp` / Gram `eigh` / CholeskyQR2, which can leave spurious singular values above
# `Defaults.tolgauge` (1e-13) on rank-deficient Jordan MPO blocks: uses Tier-1 CPU LAPACK for
# small blocks and cuSOLVER `QRIteration()` (`gesvd`) / `Householder()` (`geqrf`) for large blocks.
@inline function MPSKit._default_gpu_exact_svd_alg(t::_GPUBlasTensorMap)
    _, descs, total_elems = _collect_block_descs(space(t))
    if total_elems <= 131072 && all(d -> d.minmn == 1 || d.len <= 49152, descs)
        return TieredGPUSVD(; cpu_max_elems = 49152, cpu_total_max = 131072, gram_max_dim = 0)
    end
    return _MAK.QRIteration()
end
@inline MPSKit._default_gpu_exact_svd_alg(t::_GPUBlasAdjointTensorMap) =
    MPSKit._default_gpu_exact_svd_alg(adjoint(t))
@inline MPSKit._default_gpu_exact_svd_alg(t::_GPUBlasBlockTensorMap) =
    _bt_can_fuse(t) ?
    (length(parent(t)) == 1 ? MPSKit._default_gpu_exact_svd_alg(only(parent(t))) : _MAK.QRIteration()) :
    nothing
@inline MPSKit._default_gpu_exact_orth_alg(::_GPUBlasTensorMap; positive::Bool = true) =
    TieredGPUQR(; use_cholesky_qr2 = false, positive)
@inline MPSKit._default_gpu_exact_orth_alg(::_GPUBlasAdjointTensorMap; positive::Bool = true) =
    TieredGPUQR(; use_cholesky_qr2 = false, positive)
@inline MPSKit._default_gpu_exact_orth_alg(t::_GPUBlasBlockTensorMap; positive::Bool = true) =
    _bt_can_fuse(t) ? TieredGPUQR(; use_cholesky_qr2 = false, positive) : nothing

function _bt_to_tm_and_owned(t::_GPUBlasBlockTensorMap)
    if length(parent(t)) == 1
        return only(parent(t)), false
    end
    return TensorMap(t), true
end

function _with_bt_tm(f::F, t::_GPUBlasBlockTensorMap, p1::Int, p2::Int) where {F}
    tm, owned = _bt_to_tm_and_owned(t)
    tm_freed = false
    return try
        res = f(tm)
        if owned
            tm_freed = true
            MPSKit._free_non_aliasing_gpu_tensor!(tm, res[p1], res[p2])
        end
        res
    finally
        owned && !tm_freed && MPSKit._free_non_aliasing_gpu_tensor!(tm)
    end
end

@inline function _to_bt_releasing!(src, V, prot...)
    bt = nothing
    return try
        bt = MPSKit._to_blocktensor(src, V)
        bt
    finally
        if bt !== nothing
            MPSKit._free_non_aliasing_gpu_tensor!(src, bt, prot...)
        else
            MPSKit._free_non_aliasing_gpu_tensor!(src, prot...)
        end
    end
end

function _to_bt_pair!(f1, V1, f2, V2, prot)
    b1 = nothing
    b2 = nothing
    ok = false
    return try
        try
            b1 = _to_bt_releasing!(f1, V1, f2, prot...)
        catch
            f2 === f1 || MPSKit._free_non_aliasing_gpu_tensor!(f2, prot...)
            rethrow()
        end
        b2 = _to_bt_releasing!(f2, V2, b1, prot...)
        ok = true
        (b1, b2)
    finally
        if !ok
            b1 !== nothing && MPSKit._free_non_aliasing_gpu_tensor!(b1, prot...)
            b2 !== nothing && MPSKit._free_non_aliasing_gpu_tensor!(b2, prot...)
        end
    end
end

function _MAK.svd_trunc!(
        t::_GPUBlasBlockTensorMap, out, alg::_MAK.TruncatedAlgorithm{TieredGPUSVD}
    )
    _bt_can_fuse(t) || return invoke(
        _MAK.svd_trunc!,
        Tuple{MPSKit.BlockTensorKit.AbstractBlockTensorMap, Any, _MAK.TruncatedAlgorithm{TieredGPUSVD}},
        t, out, alg,
    )
    U, S, Vh, ϵ = _with_bt_tm(tm -> _MAK.svd_trunc!(tm, nothing, alg), t, 1, 3)
    V_trunc = space(S, 1)
    prot = out === nothing ? (t,) : (out[1], out[2], out[3], t)
    U_bt, Vh_bt = try
        _to_bt_pair!(U, codomain(t) ← SumSpace(V_trunc), Vh, SumSpace(V_trunc) ← domain(t), prot)
    catch
        MPSKit._free_non_aliasing_gpu_tensor!(S, prot...)
        rethrow()
    end
    if out !== nothing
        try
            copy!(out[1], U_bt); copy!(out[2], S); copy!(out[3], Vh_bt)
        finally
            MPSKit._free_non_aliasing_gpu_tensor!(U_bt, prot...)
            MPSKit._free_non_aliasing_gpu_tensor!(S, prot...)
            MPSKit._free_non_aliasing_gpu_tensor!(Vh_bt, prot...)
        end
        return out[1], out[2], out[3], ϵ
    end
    return U_bt, S, Vh_bt, ϵ
end

function _MAK.svd_trunc_no_error!(
        t::_GPUBlasBlockTensorMap, out, alg::_MAK.TruncatedAlgorithm{TieredGPUSVD}
    )
    U, S, Vh, _ = _MAK.svd_trunc!(t, out, alg)
    return U, S, Vh
end

function _MAK.qr_compact!(t::_GPUBlasBlockTensorMap, out, alg::TieredGPUQR)
    _bt_can_fuse(t) || return invoke(
        _MAK.qr_compact!,
        Tuple{MPSKit.BlockTensorKit.AbstractBlockTensorMap, Any, TieredGPUQR},
        t, out, alg,
    )
    Q, R = _with_bt_tm(tm -> _MAK.qr_compact!(tm, nothing, alg), t, 1, 2)
    V_Q = domain(Q)[1]
    prot = out === nothing ? (t,) : (out[1], out[2], t)
    Q_bt, R_bt = _to_bt_pair!(Q, codomain(t) ← SumSpace(V_Q), R, SumSpace(V_Q) ← domain(t), prot)
    if out !== nothing
        try
            copy!(out[1], Q_bt); copy!(out[2], R_bt)
        finally
            MPSKit._free_non_aliasing_gpu_tensor!(Q_bt, prot...)
            MPSKit._free_non_aliasing_gpu_tensor!(R_bt, prot...)
        end
        return out
    end
    return Q_bt, R_bt
end

function _MAK.lq_compact!(t::_GPUBlasBlockTensorMap, out, alg::TieredGPUQR)
    _bt_can_fuse(t) || return invoke(
        _MAK.lq_compact!,
        Tuple{MPSKit.BlockTensorKit.AbstractBlockTensorMap, Any, TieredGPUQR},
        t, out, alg,
    )
    L, Q = _with_bt_tm(tm -> _MAK.lq_compact!(tm, nothing, alg), t, 1, 2)
    V_Q = codomain(Q)[1]
    prot = out === nothing ? (t,) : (out[1], out[2], t)
    L_bt, Q_bt = _to_bt_pair!(L, codomain(t) ← SumSpace(V_Q), Q, SumSpace(V_Q) ← domain(t), prot)
    if out !== nothing
        try
            copy!(out[1], L_bt); copy!(out[2], Q_bt)
        finally
            MPSKit._free_non_aliasing_gpu_tensor!(L_bt, prot...)
            MPSKit._free_non_aliasing_gpu_tensor!(Q_bt, prot...)
        end
        return out
    end
    return L_bt, Q_bt
end

# Opt GPU Krylov wrappers into KrylovKit's idle-residual release (active by default when supported)
@static if isdefined(KrylovKit, :_releases_storage)
    KrylovKit._releases_storage(::GPUKrylovVec) = true
    KrylovKit._releases_storage(::GPUKrylovQPVec) = true
end

end
