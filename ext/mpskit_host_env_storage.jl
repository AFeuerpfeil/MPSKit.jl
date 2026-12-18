# -----------------------------------------------------------------------------
# Fixed 2-Slot Per-Container GPU Staging Cache for `HostEnvStorage`
# -----------------------------------------------------------------------------

const _CuEnvTensorMap = TensorMap{<:Any, <:Any, <:Any, <:Any, <:CuVector}
const _CuEnvBlockTensorMap = BlockTensorMap{<:_CuEnvTensorMap}
const _CuEnvSparseBlockTensorMap = SparseBlockTensorMap{<:_CuEnvTensorMap}
const _CuEnvTensor = Union{_CuEnvTensorMap, _CuEnvBlockTensorMap, _CuEnvSparseBlockTensorMap}

mutable struct _DevSlotCache{DT}
    const ctx::CUDA.CuContext
    const ctx_id::UInt
    const owner_ref::WeakRef
    key1::Int
    val1::Union{Nothing, DT}
    key2::Int
    val2::Union{Nothing, DT}
    mru::UInt8
end

const _HOST_ENV_CACHE_LOCK = ReentrantLock()
# Keyed by `(ctx_id::UInt, objectid(owner_vector)::UInt, DT::DataType)` -> `_DevSlotCache{DT}`
const _HOST_ENV_DEV_CACHES = Dict{Tuple{UInt, UInt, DataType}, Any}()

function _clear_dev_slot_cache!(c::_DevSlotCache)::Nothing
    v1 = c.val1
    v2 = c.val2
    c.key1 = 0
    c.val1 = nothing
    c.key2 = 0
    c.val2 = nothing
    c.mru = 0x00
    (isnothing(v1) && isnothing(v2)) && return nothing
    _cuda_ctx_isvalid(c.ctx) || return nothing
    _with_valid_ctx(c.ctx) do
        isnothing(v1) || MPSKit._free_temp_gpu_tensor!(v1)
        if !isnothing(v2) && v2 !== v1
            MPSKit._free_temp_gpu_tensor!(v2)
        end
    end
    return nothing
end

function _get_dev_cache(slots, ::Type{DT})::_DevSlotCache{DT} where {DT}
    owner = MPSKit._slot_container_key(slots)
    ctx = _cuda_ctx()
    ctx_id = _gemm_ctx_id(ctx)
    ckey = (ctx_id, objectid(owner), DT)
    stale = nothing
    cache = @lock _HOST_ENV_CACHE_LOCK begin
        existing = get(_HOST_ENV_DEV_CACHES, ckey, nothing)
        if !isnothing(existing) && existing.owner_ref.value === owner
            existing
        else
            if !isnothing(existing)
                stale = Any[existing]
                delete!(_HOST_ENV_DEV_CACHES, ckey)
            end
            if length(_HOST_ENV_DEV_CACHES) >= 16
                for (k, c) in collect(_HOST_ENV_DEV_CACHES)
                    if isnothing(c.owner_ref.value) || !_cuda_ctx_isvalid(c.ctx)
                        delete!(_HOST_ENV_DEV_CACHES, k)
                        stale === nothing && (stale = Any[])
                        push!(stale, c)
                    end
                end
            end
            c_new = _DevSlotCache{DT}(ctx, ctx_id, WeakRef(owner), 0, nothing, 0, nothing, 0x00)
            _HOST_ENV_DEV_CACHES[ckey] = c_new
            c_new
        end
    end
    if !isnothing(stale)
        for s in stale
            _clear_dev_slot_cache!(s)
        end
    end
    return cache::_DevSlotCache{DT}
end

@inline _alloc_dev_tensor(::Type{DT}, V) where {DT <: Union{_CuEnvTensorMap, _CuEnvBlockTensorMap}} =
    DT(undef, V)
@inline _alloc_dev_tensor(::Type{DT}, V) where {DT <: _CuEnvSparseBlockTensorMap} =
    DT(undef_blocks, V)

function _to_device_like_tensor(::Type{DT}, src::TensorMap) where {DT <: _CuEnvTensorMap}
    dst = DT(undef, space(src))
    return MPSKit._copy_tensor_data!(dst, src)
end
function _to_device_like_tensor(::Type{DT}, src::BlockTensorMap) where {DT <: _CuEnvBlockTensorMap}
    dst = DT(undef, space(src))
    return MPSKit._copy_tensor_data!(dst, src)
end
function _to_device_like_tensor(::Type{DT}, src::SparseBlockTensorMap) where {DT <: _CuEnvSparseBlockTensorMap}
    dst = DT(undef_blocks, space(src))
    BT = eltype(DT)
    for (I, b) in nonzero_pairs(src)
        dst[I] = _to_device_like_tensor(BT, b)
    end
    return dst
end

@inline _can_reuse_dev_tensor(old::TensorMap, src::TensorMap) = space(old) == space(src)
@inline _can_reuse_dev_tensor(old::BlockTensorMap, src::BlockTensorMap) = space(old) == space(src)
@inline _can_reuse_dev_tensor(_, _) = false

@inline _can_reuse_dev_space(old::Union{_CuEnvTensorMap, _CuEnvBlockTensorMap}, V) = space(old) == V
@inline _can_reuse_dev_space(_, _) = false

@inline _can_copy_host_inplace(y_host::TensorMap{T}, x_dev::TensorMap{T}) where {T} =
    space(y_host) == space(x_dev)
@inline _can_copy_host_inplace(
    y_host::BlockTensorMap{<:TensorMap{T}, T}, x_dev::BlockTensorMap{<:TensorMap{T}, T}
) where {T} = space(y_host) == space(x_dev)
@inline _can_copy_host_inplace(_, _) = false

function _write_through_host!(backing::MPSKit.EnvironmentStorage, slots, i, x_dev)
    y_host = @inbounds slots[i]
    if _can_copy_host_inplace(y_host, x_dev)
        MPSKit._copy_tensor_data!(y_host, x_dev)
    else
        @inbounds slots[i] = MPSKit._to_host_tensor(backing, x_dev)
    end
    return nothing
end

function _put_dev_slot!(cache::_DevSlotCache{DT}, k::Int, dev_val::DT)::DT where {DT}
    if cache.key1 == k
        old = cache.val1
        cache.val1 = dev_val
        cache.mru = 0x01
        if !isnothing(old) && old !== dev_val
            MPSKit._free_temp_gpu_tensor!(old)
        end
        return dev_val
    elseif cache.key2 == k
        old = cache.val2
        cache.val2 = dev_val
        cache.mru = 0x02
        if !isnothing(old) && old !== dev_val
            MPSKit._free_temp_gpu_tensor!(old)
        end
        return dev_val
    elseif cache.key1 == 0 || isnothing(cache.val1)
        cache.key1 = k
        cache.val1 = dev_val
        cache.mru = 0x01
        return dev_val
    elseif cache.key2 == 0 || isnothing(cache.val2)
        cache.key2 = k
        cache.val2 = dev_val
        cache.mru = 0x02
        return dev_val
    elseif cache.mru == 0x01
        old = cache.val2
        cache.key2 = k
        cache.val2 = dev_val
        cache.mru = 0x02
        if !isnothing(old) && old !== dev_val
            MPSKit._free_temp_gpu_tensor!(old)
        end
        return dev_val
    else
        old = cache.val1
        cache.key1 = k
        cache.val1 = dev_val
        cache.mru = 0x01
        if !isnothing(old) && old !== dev_val
            MPSKit._free_temp_gpu_tensor!(old)
        end
        return dev_val
    end
end

# Acquire a detached GPU destination tensor of type `DT` and space `V` for slot `k` without
# aliasing or evicting `src`. Caller must either commit it via `_put_dev_slot!` or free it on error.
function _acquire_dev_dst!(cache::_DevSlotCache{DT}, k::Int, V, src)::DT where {DT}
    if cache.key1 == k
        v = cache.val1
        if !isnothing(v) && v !== src
            cache.key1 = 0
            cache.val1 = nothing
            _can_reuse_dev_space(v, V) && return v
            MPSKit._free_temp_gpu_tensor!(v)
        end
        return _alloc_dev_tensor(DT, V)
    elseif cache.key2 == k
        v = cache.val2
        if !isnothing(v) && v !== src
            cache.key2 = 0
            cache.val2 = nothing
            _can_reuse_dev_space(v, V) && return v
            MPSKit._free_temp_gpu_tensor!(v)
        end
        return _alloc_dev_tensor(DT, V)
    elseif cache.key1 == 0 || isnothing(cache.val1) || cache.key2 == 0 || isnothing(cache.val2)
        return _alloc_dev_tensor(DT, V)
    else
        ev = (cache.val1 === src) ? 0x02 : ((cache.val2 === src) ? 0x01 : (cache.mru == 0x01 ? 0x02 : 0x01))
        if ev == 0x01
            old = cache.val1
            cache.key1 = 0
            cache.val1 = nothing
        else
            old = cache.val2
            cache.key2 = 0
            cache.val2 = nothing
        end
        if !isnothing(old) && old !== src
            _can_reuse_dev_space(old, V) && return old
            MPSKit._free_temp_gpu_tensor!(old)
        end
        return _alloc_dev_tensor(DT, V)
    end
end

function MPSKit._get_dev_slot(
        ::MPSKit.HostEnvStorage, slots, i, ::Type{DT}
    )::DT where {DT <: _CuEnvTensor}
    cache = _get_dev_cache(slots, DT)
    k = MPSKit._canonical_slot_index(slots, i)
    if cache.key1 == k && !isnothing(cache.val1)
        cache.mru = 0x01
        return cache.val1::DT
    elseif cache.key2 == k && !isnothing(cache.val2)
        cache.mru = 0x02
        return cache.val2::DT
    end
    ht = @inbounds slots[i]
    if cache.key1 == 0 || isnothing(cache.val1)
        v = _to_device_like_tensor(DT, ht)
        cache.key1 = k
        cache.val1 = v
        cache.mru = 0x01
        return v
    elseif cache.key2 == 0 || isnothing(cache.val2)
        v = _to_device_like_tensor(DT, ht)
        cache.key2 = k
        cache.val2 = v
        cache.mru = 0x02
        return v
    elseif cache.mru == 0x01
        old = cache.val2::DT
        if _can_reuse_dev_tensor(old, ht)
            cache.key2 = 0
            MPSKit._copy_tensor_data!(old, ht)
            cache.key2 = k
            cache.mru = 0x02
            return old
        end
        cache.key2 = 0
        cache.val2 = nothing
        MPSKit._free_temp_gpu_tensor!(old)
        v = _to_device_like_tensor(DT, ht)
        cache.key2 = k
        cache.val2 = v
        cache.mru = 0x02
        return v
    else
        old = cache.val1::DT
        if _can_reuse_dev_tensor(old, ht)
            cache.key1 = 0
            MPSKit._copy_tensor_data!(old, ht)
            cache.key1 = k
            cache.mru = 0x01
            return old
        end
        cache.key1 = 0
        cache.val1 = nothing
        MPSKit._free_temp_gpu_tensor!(old)
        v = _to_device_like_tensor(DT, ht)
        cache.key1 = k
        cache.val1 = v
        cache.mru = 0x01
        return v
    end
end

function MPSKit._set_dev_slot!(
        storage::MPSKit.HostEnvStorage, slots, i, x::_CuEnvTensor
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(x))
    x_dev = (x isa DT ? x : convert(DT, x))::DT
    cache = _get_dev_cache(slots, DT)
    k = MPSKit._canonical_slot_index(slots, i)
    if (cache.val1 === x_dev && cache.key1 != k) || (cache.val2 === x_dev && cache.key2 != k)
        x_dev = copy(x_dev)::DT
    end
    _write_through_host!(storage.backing, slots, i, x_dev)
    return _put_dev_slot!(cache, k, x_dev)
end

function MPSKit._update_dev_slot!(
        storage::MPSKit.HostEnvStorage, slots, i, T, x::_CuEnvTensor
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(x))
    if T isa MPSKit.SingleTransferMatrix && x isa Union{TensorMap, BlockTensorMap}
        W = MPSKit._transfer_space(T, space(x))
        if !isnothing(W)
            Ty = MPSKit._transfer_scalartype(x, T.middle, T.above, T.below)
            TT = MPSKit._transfer_tensortype(W, TensorKit.similarstoragetype(TensorKit.storagetype(x), Ty))
            if TT === DT
                cache = _get_dev_cache(slots, DT)
                k = MPSKit._canonical_slot_index(slots, i)
                y = _acquire_dev_dst!(cache, k, W, x)
                try
                    MPSKit._apply_inplace!(y, T, x)
                catch
                    MPSKit._free_temp_gpu_tensor!(y)
                    rethrow()
                end
                _write_through_host!(storage.backing, slots, i, y)
                return _put_dev_slot!(cache, k, y)
            end
        end
    end
    return MPSKit._set_dev_slot!(storage, slots, i, T(x))
end

function MPSKit._update_qp_right_dev_slot!(
        storage::MPSKit.HostEnvStorage, slots, dst_idx, GBR::_CuEnvTensor, GR, O, A_prop, B, Ab, α;
        backend, allocator
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(GBR))
    if GBR isa Union{TensorMap, BlockTensorMap}
        V = MPSKit._transfer_right_space(space(GBR), O, A_prop, Ab)
        if !isnothing(V) && MPSKit._transfer_right_space(space(GR), O, B, Ab) == V
            T_out = promote_type(
                MPSKit._transfer_scalartype(GBR, O, A_prop, Ab),
                MPSKit._transfer_scalartype(GR, O, B, Ab),
                typeof(α),
            )
            TT = MPSKit._transfer_tensortype(V, TensorKit.similarstoragetype(TensorKit.storagetype(GBR), T_out))
            if TT === DT
                cache = _get_dev_cache(slots, DT)
                k = MPSKit._canonical_slot_index(slots, dst_idx)
                y = _acquire_dev_dst!(cache, k, V, GBR)
                try
                    MPSKit.transfer_right!(y, GBR, O, A_prop, Ab, α, Zero(); backend, allocator)
                    MPSKit.transfer_right!(y, GR, O, B, Ab, α, One(); backend, allocator)
                catch
                    MPSKit._free_temp_gpu_tensor!(y)
                    rethrow()
                end
                _write_through_host!(storage.backing, slots, dst_idx, y)
                return _put_dev_slot!(cache, k, y)
            end
        end
    end
    GBR′ = MPSKit._qp_transfer_right(GBR, GR, O, A_prop, B, Ab, α; backend, allocator)
    return MPSKit._set_dev_slot!(storage, slots, dst_idx, GBR′)
end

function MPSKit._zero_dev_slot!(
        ::MPSKit.HostEnvStorage, slots, idx, ::Type{DT}
    )::DT where {DT <: _CuEnvTensor}
    cache = _get_dev_cache(slots, DT)
    k = MPSKit._canonical_slot_index(slots, idx)
    ht = @inbounds slots[idx]
    if cache.key1 == k && !isnothing(cache.val1)
        v = cache.val1::DT
        if _can_reuse_dev_tensor(v, ht)
            zerovector!(v)
            cache.mru = 0x01
            return v
        end
    elseif cache.key2 == k && !isnothing(cache.val2)
        v = cache.val2::DT
        if _can_reuse_dev_tensor(v, ht)
            zerovector!(v)
            cache.mru = 0x02
            return v
        end
    end
    v = _acquire_dev_dst!(cache, k, space(ht), nothing)
    try
        zerovector!(v)
    catch
        MPSKit._free_temp_gpu_tensor!(v)
        rethrow()
    end
    return _put_dev_slot!(cache, k, v)
end

function MPSKit._clear_host_env_dev_caches!(slots)::Nothing
    isempty(_HOST_ENV_DEV_CACHES) && return nothing
    ids = Set{UInt}()
    for (c, _) in slots
        push!(ids, objectid(MPSKit._slot_container_key(c)))
    end
    isempty(ids) && return nothing
    evicted = Any[]
    @lock _HOST_ENV_CACHE_LOCK begin
        for (k, c) in collect(_HOST_ENV_DEV_CACHES)
            if (k[2] in ids) || isnothing(c.owner_ref.value) || !_cuda_ctx_isvalid(c.ctx)
                delete!(_HOST_ENV_DEV_CACHES, k)
                push!(evicted, c)
            end
        end
    end
    for c in evicted
        _clear_dev_slot_cache!(c)
    end
    return nothing
end

@inline function MPSKit._invalidate_host_env_dev_slot!(slots, i)::Nothing
    isempty(_HOST_ENV_DEV_CACHES) && return nothing
    return _invalidate_host_env_dev_slot_slow!(slots, i)
end

@noinline function _invalidate_host_env_dev_slot_slow!(slots, i)::Nothing
    owner = MPSKit._slot_container_key(slots)
    oid = objectid(owner)
    k = MPSKit._canonical_slot_index(slots, i)
    to_free = nothing
    @lock _HOST_ENV_CACHE_LOCK begin
        for (ckey, c) in _HOST_ENV_DEV_CACHES
            ckey[2] == oid || continue
            c.owner_ref.value === owner || continue
            if c.key1 == k
                v = c.val1
                c.key1 = 0
                c.val1 = nothing
                if !isnothing(v)
                    to_free === nothing && (to_free = Tuple{CUDA.CuContext, Any}[])
                    push!(to_free, (c.ctx, v))
                end
            elseif c.key2 == k
                v = c.val2
                c.key2 = 0
                c.val2 = nothing
                if !isnothing(v)
                    to_free === nothing && (to_free = Tuple{CUDA.CuContext, Any}[])
                    push!(to_free, (c.ctx, v))
                end
            end
        end
    end
    if !isnothing(to_free)
        for (ctx, v) in to_free
            _cuda_ctx_isvalid(ctx) && _with_valid_ctx(() -> MPSKit._free_temp_gpu_tensor!(v), ctx)
        end
    end
    return nothing
end

function _reclaim_host_env_dev_caches!()::Nothing
    CUDA.functional() && _is_gemm_capturing() && return nothing
    isempty(_HOST_ENV_DEV_CACHES) && return nothing
    evicted = @lock _HOST_ENV_CACHE_LOCK begin
        out = collect(values(_HOST_ENV_DEV_CACHES))
        empty!(_HOST_ENV_DEV_CACHES)
        out
    end
    for c in evicted
        _clear_dev_slot_cache!(c)
    end
    return nothing
end

# -----------------------------------------------------------------------------
# CUDA Graph Capture Safety Guard for HostEnvStorage-Staged Operators
# -----------------------------------------------------------------------------

function _collect_dev_ptrs!(ptrs::Set{UInt}, t::_CuEnvTensorMap)
    isempty(t.data) || push!(ptrs, reinterpret(UInt, pointer(t.data)))
    return ptrs
end
function _collect_dev_ptrs!(ptrs::Set{UInt}, t::_CuEnvBlockTensorMap)
    for b in parent(t)
        _collect_dev_ptrs!(ptrs, b)
    end
    return ptrs
end
function _collect_dev_ptrs!(ptrs::Set{UInt}, t::_CuEnvSparseBlockTensorMap)
    for b in nonzero_values(t)
        _collect_dev_ptrs!(ptrs, b)
    end
    return ptrs
end
_collect_dev_ptrs!(ptrs::Set{UInt}, _) = ptrs

function _active_host_env_dev_ptrs()::Set{UInt}
    ptrs = Set{UInt}()
    @lock _HOST_ENV_CACHE_LOCK begin
        for c in values(_HOST_ENV_DEV_CACHES)
            isnothing(c.val1) || _collect_dev_ptrs!(ptrs, c.val1)
            isnothing(c.val2) || _collect_dev_ptrs!(ptrs, c.val2)
        end
    end
    return ptrs
end

function _tensor_in_ptrs(ptrs::Set{UInt}, t::_CuEnvTensorMap)::Bool
    return !isempty(t.data) && (reinterpret(UInt, pointer(t.data)) in ptrs)
end
_tensor_in_ptrs(ptrs::Set{UInt}, t::TensorKit.AdjointTensorMap)::Bool =
    _tensor_in_ptrs(ptrs, parent(t))
function _tensor_in_ptrs(ptrs::Set{UInt}, t::BlockTensorMap)::Bool
    for b in parent(t)
        _tensor_in_ptrs(ptrs, b) && return true
    end
    return false
end
function _tensor_in_ptrs(ptrs::Set{UInt}, t::SparseBlockTensorMap)::Bool
    for b in nonzero_values(t)
        _tensor_in_ptrs(ptrs, b) && return true
    end
    return false
end
_tensor_in_ptrs(::Set{UInt}, _) = false

_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.MPODerivativeOperator) =
    _tensor_in_ptrs(ptrs, op.leftenv) || _tensor_in_ptrs(ptrs, op.rightenv)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.PrecomputedDerivative) =
    _tensor_in_ptrs(ptrs, op.leftenv) || _tensor_in_ptrs(ptrs, op.rightenv) ||
    _tensor_in_ptrs(ptrs, op.leftenv_fused) || _tensor_in_ptrs(ptrs, op.rightenv_fused)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.JordanMPO_C_Hamiltonian) =
    _tensor_in_ptrs(ptrs, op.I) || _tensor_in_ptrs(ptrs, op.E) ||
    _tensor_in_ptrs(ptrs, op.GL_I) || _tensor_in_ptrs(ptrs, op.GR_E) ||
    _op_in_ptrs(ptrs, op.A)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.JordanMPO_AC_Hamiltonian) =
    _tensor_in_ptrs(ptrs, op.D) || _tensor_in_ptrs(ptrs, op.I) || _tensor_in_ptrs(ptrs, op.E) ||
    _tensor_in_ptrs(ptrs, op.C) || _tensor_in_ptrs(ptrs, op.B) ||
    _tensor_in_ptrs(ptrs, op.GL_I) || _tensor_in_ptrs(ptrs, op.GR_E) ||
    _op_in_ptrs(ptrs, op.A)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.JordanMPO_AC2_Hamiltonian) =
    _tensor_in_ptrs(ptrs, op.II) || _tensor_in_ptrs(ptrs, op.IC) || _tensor_in_ptrs(ptrs, op.ID) ||
    _tensor_in_ptrs(ptrs, op.CB) || _tensor_in_ptrs(ptrs, op.CA) || _tensor_in_ptrs(ptrs, op.AB) ||
    _tensor_in_ptrs(ptrs, op.BE) || _tensor_in_ptrs(ptrs, op.DE) || _tensor_in_ptrs(ptrs, op.EE) ||
    _tensor_in_ptrs(ptrs, op.GL_I) || _tensor_in_ptrs(ptrs, op.GR_E) ||
    _op_in_ptrs(ptrs, op.AA)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.ScratchOutputOperator) = _op_in_ptrs(ptrs, op.op)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.MultipliedOperator) = _op_in_ptrs(ptrs, op.op)
_op_in_ptrs(ptrs::Set{UInt}, op::Base.Fix2) = _op_in_ptrs(ptrs, op.f)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.LinearCombination) = any(o -> _op_in_ptrs(ptrs, o), op.opps)
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.LazySum) = any(o -> _op_in_ptrs(ptrs, o), op.ops)
_op_in_ptrs(::Set{UInt}, _) = false

@inline function _op_aliases_host_env_cache(op)::Bool
    isempty(_HOST_ENV_DEV_CACHES) && return false
    return _op_aliases_host_env_cache_slow(op)
end
@noinline function _op_aliases_host_env_cache_slow(op)::Bool
    ptrs = _active_host_env_dev_ptrs()
    isempty(ptrs) && return false
    return _op_in_ptrs(ptrs, op)
end
