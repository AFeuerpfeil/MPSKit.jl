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
    const lock::ReentrantLock
    key1::Int
    val1::Union{Nothing, DT}
    key2::Int
    val2::Union{Nothing, DT}
    mru::UInt8
    last_task::Union{Nothing, Task}
    multi_task::Bool
end

const _HOST_ENV_CACHE_LOCK = ReentrantLock()
# Keyed by `(ctx_id::UInt, objectid(owner_vector)::UInt, DT::DataType)` -> `_DevSlotCache{DT}`
const _HOST_ENV_DEV_CACHES = Dict{Tuple{UInt, UInt, DataType}, Any}()

@inline function _note_task_locked!(cache::_DevSlotCache)::Bool
    cur = current_task()
    prev = cache.last_task
    if prev === cur
        return cache.multi_task
    elseif isnothing(prev) || istaskdone(prev)
        cache.last_task = cur
        return cache.multi_task
    else
        cache.multi_task = true
        cache.last_task = cur
        return true
    end
end

function _clear_dev_slot_cache!(c::_DevSlotCache)::Nothing
    v1, v2 = @lock c.lock begin
        a = c.val1
        b = c.val2
        c.key1 = 0
        c.val1 = nothing
        c.key2 = 0
        c.val2 = nothing
        c.mru = 0x00
        c.last_task = nothing
        c.multi_task = false
        (a, b)
    end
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
        if !isnothing(existing) && existing.owner_ref.value === owner &&
                existing.ctx == ctx && _cuda_ctx_isvalid(existing.ctx)
            existing
        else
            if !isnothing(existing)
                stale = Any[existing]
                delete!(_HOST_ENV_DEV_CACHES, ckey)
            end
            for (k, c) in collect(_HOST_ENV_DEV_CACHES)
                if isnothing(c.owner_ref.value) || !_cuda_ctx_isvalid(c.ctx)
                    delete!(_HOST_ENV_DEV_CACHES, k)
                    stale === nothing && (stale = Any[])
                    push!(stale, c)
                end
            end
            c_new = _DevSlotCache{DT}(
                ctx, ctx_id, WeakRef(owner), ReentrantLock(),
                0, nothing, 0, nothing, 0x00, nothing, false,
            )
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

# Caller must hold `cache.lock`. Returns `(dev_val, to_free)` where `to_free` should be freed
# outside `cache.lock` (always `nothing` when `multi_task` is active).
function _put_dev_slot_locked!(cache::_DevSlotCache{DT}, k::Int, dev_val::DT) where {DT}
    multi = _note_task_locked!(cache)
    old = nothing
    if cache.key1 == k
        old = cache.val1
        cache.val1 = dev_val
        cache.mru = 0x01
    elseif cache.key2 == k
        old = cache.val2
        cache.val2 = dev_val
        cache.mru = 0x02
    elseif cache.key1 == 0 || isnothing(cache.val1)
        cache.key1 = k
        cache.val1 = dev_val
        cache.mru = 0x01
    elseif cache.key2 == 0 || isnothing(cache.val2)
        cache.key2 = k
        cache.val2 = dev_val
        cache.mru = 0x02
    elseif cache.mru == 0x01
        old = cache.val2
        cache.key2 = k
        cache.val2 = dev_val
        cache.mru = 0x02
    else
        old = cache.val1
        cache.key1 = k
        cache.val1 = dev_val
        cache.mru = 0x01
    end
    to_free = (!multi && !isnothing(old) && old !== dev_val) ? old : nothing
    return dev_val, to_free
end

# Caller must hold `cache.lock`. Acquire a detached GPU destination tensor of type `DT` and
# space `V` for slot `k` without aliasing or evicting `src`. Returns `(dst::DT, to_free)`.
function _acquire_dev_dst_locked!(cache::_DevSlotCache{DT}, k::Int, V, src) where {DT}
    multi = _note_task_locked!(cache)
    if cache.key1 == k
        v = cache.val1
        if !isnothing(v) && v !== src
            cache.key1 = 0
            cache.val1 = nothing
            if !multi
                _can_reuse_dev_space(v, V) && return v, nothing
                return _alloc_dev_tensor(DT, V), v
            end
        end
        return _alloc_dev_tensor(DT, V), nothing
    elseif cache.key2 == k
        v = cache.val2
        if !isnothing(v) && v !== src
            cache.key2 = 0
            cache.val2 = nothing
            if !multi
                _can_reuse_dev_space(v, V) && return v, nothing
                return _alloc_dev_tensor(DT, V), v
            end
        end
        return _alloc_dev_tensor(DT, V), nothing
    elseif cache.key1 == 0 || isnothing(cache.val1) || cache.key2 == 0 || isnothing(cache.val2)
        return _alloc_dev_tensor(DT, V), nothing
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
        if !multi && !isnothing(old) && old !== src
            _can_reuse_dev_space(old, V) && return old, nothing
            return _alloc_dev_tensor(DT, V), old
        end
        return _alloc_dev_tensor(DT, V), nothing
    end
end

function MPSKit._get_dev_slot(
        ::MPSKit.HostEnvStorage, slots, i, ::Type{DT}
    )::DT where {DT <: _CuEnvTensor}
    cache = _get_dev_cache(slots, DT)
    k = MPSKit._canonical_slot_index(slots, i)
    to_free = nothing
    res = @lock cache.lock begin
        multi = _note_task_locked!(cache)
        if cache.key1 == k && !isnothing(cache.val1)
            cache.mru = 0x01
            cache.val1::DT
        elseif cache.key2 == k && !isnothing(cache.val2)
            cache.mru = 0x02
            cache.val2::DT
        else
            ht = @inbounds slots[i]
            if cache.key1 == 0 || isnothing(cache.val1)
                v = _to_device_like_tensor(DT, ht)
                cache.key1 = k
                cache.val1 = v
                cache.mru = 0x01
                v
            elseif cache.key2 == 0 || isnothing(cache.val2)
                v = _to_device_like_tensor(DT, ht)
                cache.key2 = k
                cache.val2 = v
                cache.mru = 0x02
                v
            elseif cache.mru == 0x01
                old = cache.val2::DT
                if !multi && _can_reuse_dev_tensor(old, ht)
                    cache.key2 = 0
                    MPSKit._copy_tensor_data!(old, ht)
                    cache.key2 = k
                    cache.mru = 0x02
                    old
                else
                    cache.key2 = 0
                    cache.val2 = nothing
                    multi || (to_free = old)
                    v = _to_device_like_tensor(DT, ht)
                    cache.key2 = k
                    cache.val2 = v
                    cache.mru = 0x02
                    v
                end
            else
                old = cache.val1::DT
                if !multi && _can_reuse_dev_tensor(old, ht)
                    cache.key1 = 0
                    MPSKit._copy_tensor_data!(old, ht)
                    cache.key1 = k
                    cache.mru = 0x01
                    old
                else
                    cache.key1 = 0
                    cache.val1 = nothing
                    multi || (to_free = old)
                    v = _to_device_like_tensor(DT, ht)
                    cache.key1 = k
                    cache.val1 = v
                    cache.mru = 0x01
                    v
                end
            end
        end
    end
    isnothing(to_free) || MPSKit._free_temp_gpu_tensor!(to_free)
    return res::DT
end

function MPSKit._set_dev_slot!(
        storage::MPSKit.HostEnvStorage, slots, i, x::_CuEnvTensor
    )
    DT = MPSKit._like_tensortype(eltype(slots), TensorKit.storagetype(x))
    x_dev = (x isa DT ? x : convert(DT, x))::DT
    cache = _get_dev_cache(slots, DT)
    k = MPSKit._canonical_slot_index(slots, i)
    to_free1 = nothing
    to_free2 = nothing
    res = @lock cache.lock begin
        _note_task_locked!(cache)
        if cache.key1 == k && cache.val1 === x_dev
            _write_through_host!(storage.backing, slots, i, x_dev)
            cache.mru = 0x01
            x_dev
        elseif cache.key2 == k && cache.val2 === x_dev
            _write_through_host!(storage.backing, slots, i, x_dev)
            cache.mru = 0x02
            x_dev
        else
            # External caller-owned tensor: never store `x_dev` directly in `_DevSlotCache` so
            # future evictions/reuses cannot mutate or free the caller's GPU buffer.
            _write_through_host!(storage.backing, slots, i, x_dev)
            dst = if DT <: _CuEnvSparseBlockTensorMap
                copy(x_dev)::DT
            else
                d, tf1 = _acquire_dev_dst_locked!(cache, k, space(x_dev), nothing)
                to_free1 = tf1
                try
                    MPSKit._copy_tensor_data!(d, x_dev)
                catch
                    MPSKit._free_temp_gpu_tensor!(d)
                    rethrow()
                end
                d
            end
            committed, tf2 = _put_dev_slot_locked!(cache, k, dst)
            to_free2 = tf2
            committed
        end
    end
    isnothing(to_free1) || MPSKit._free_temp_gpu_tensor!(to_free1)
    isnothing(to_free2) || MPSKit._free_temp_gpu_tensor!(to_free2)
    if x_dev !== x && x_dev !== res
        MPSKit._free_temp_gpu_tensor!(x_dev)
    end
    return res::DT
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
            if DT <: TT
                cache = _get_dev_cache(slots, DT)
                k = MPSKit._canonical_slot_index(slots, i)
                y, tf1 = @lock cache.lock _acquire_dev_dst_locked!(cache, k, W, x)
                isnothing(tf1) || MPSKit._free_temp_gpu_tensor!(tf1)
                try
                    MPSKit._apply_inplace!(y, T, x)
                catch
                    MPSKit._free_temp_gpu_tensor!(y)
                    rethrow()
                end
                res, tf2 = @lock cache.lock begin
                    _write_through_host!(storage.backing, slots, i, y)
                    _put_dev_slot_locked!(cache, k, y)
                end
                isnothing(tf2) || MPSKit._free_temp_gpu_tensor!(tf2)
                return res::DT
            end
        end
    end
    tmp = T(x)
    res = MPSKit._set_dev_slot!(storage, slots, i, tmp)
    tmp !== res && MPSKit._free_temp_gpu_tensor!(tmp)
    return res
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
            if DT <: TT
                cache = _get_dev_cache(slots, DT)
                k = MPSKit._canonical_slot_index(slots, dst_idx)
                y, tf1 = @lock cache.lock _acquire_dev_dst_locked!(cache, k, V, GBR)
                isnothing(tf1) || MPSKit._free_temp_gpu_tensor!(tf1)
                try
                    MPSKit.transfer_right!(y, GBR, O, A_prop, Ab, α, Zero(); backend, allocator)
                    MPSKit.transfer_right!(y, GR, O, B, Ab, α, One(); backend, allocator)
                catch
                    MPSKit._free_temp_gpu_tensor!(y)
                    rethrow()
                end
                res, tf2 = @lock cache.lock begin
                    _write_through_host!(storage.backing, slots, dst_idx, y)
                    _put_dev_slot_locked!(cache, k, y)
                end
                isnothing(tf2) || MPSKit._free_temp_gpu_tensor!(tf2)
                return res::DT
            end
        end
    end
    GBR′ = MPSKit._qp_transfer_right(GBR, GR, O, A_prop, B, Ab, α; backend, allocator)
    res = MPSKit._set_dev_slot!(storage, slots, dst_idx, GBR′)
    GBR′ !== res && MPSKit._free_temp_gpu_tensor!(GBR′)
    return res
end

function MPSKit._zero_dev_slot!(
        ::MPSKit.HostEnvStorage, slots, idx, ::Type{DT}
    )::DT where {DT <: _CuEnvTensor}
    cache = _get_dev_cache(slots, DT)
    k = MPSKit._canonical_slot_index(slots, idx)
    ht = @inbounds slots[idx]
    to_free1 = nothing
    to_free2 = nothing
    res = @lock cache.lock begin
        multi = _note_task_locked!(cache)
        if !multi && cache.key1 == k && !isnothing(cache.val1) && _can_reuse_dev_tensor(cache.val1::DT, ht)
            v = cache.val1::DT
            zerovector!(v)
            cache.mru = 0x01
            v
        elseif !multi && cache.key2 == k && !isnothing(cache.val2) && _can_reuse_dev_tensor(cache.val2::DT, ht)
            v = cache.val2::DT
            zerovector!(v)
            cache.mru = 0x02
            v
        else
            v, tf1 = _acquire_dev_dst_locked!(cache, k, space(ht), nothing)
            to_free1 = tf1
            try
                zerovector!(v)
            catch
                MPSKit._free_temp_gpu_tensor!(v)
                rethrow()
            end
            committed, tf2 = _put_dev_slot_locked!(cache, k, v)
            to_free2 = tf2
            committed
        end
    end
    isnothing(to_free1) || MPSKit._free_temp_gpu_tensor!(to_free1)
    isnothing(to_free2) || MPSKit._free_temp_gpu_tensor!(to_free2)
    return res::DT
end

function _clear_host_env_dev_caches_ext!(slots)::Nothing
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

@inline function _invalidate_host_env_dev_slot_ext!(slots, i)::Nothing
    isempty(_HOST_ENV_DEV_CACHES) && return nothing
    return _invalidate_host_env_dev_slot_slow!(slots, i)
end

@noinline function _invalidate_host_env_dev_slot_slow!(slots, i)::Nothing
    owner = MPSKit._slot_container_key(slots)
    oid = objectid(owner)
    k = MPSKit._canonical_slot_index(slots, i)
    matches = nothing
    @lock _HOST_ENV_CACHE_LOCK begin
        for (ckey, c) in _HOST_ENV_DEV_CACHES
            ckey[2] == oid || continue
            c.owner_ref.value === owner || continue
            matches === nothing && (matches = Any[])
            push!(matches, c)
        end
    end
    isnothing(matches) && return nothing
    to_free = nothing
    for c in matches
        v = @lock c.lock begin
            multi = _note_task_locked!(c)
            if c.key1 == k
                old = c.val1
                c.key1 = 0
                c.val1 = nothing
                multi ? nothing : old
            elseif c.key2 == k
                old = c.val2
                c.key2 = 0
                c.val2 = nothing
                multi ? nothing : old
            else
                nothing
            end
        end
        if !isnothing(v)
            to_free === nothing && (to_free = Tuple{CUDA.CuContext, Any}[])
            push!(to_free, (c.ctx, v))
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
    isempty(evicted) && return nothing
    ctxs = CUDA.CuContext[]
    _collect_valid_ctxs!(ctxs, evicted)
    for ctx in ctxs
        _sync_context!(ctx)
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
    caches = @lock _HOST_ENV_CACHE_LOCK collect(values(_HOST_ENV_DEV_CACHES))
    ptrs = Set{UInt}()
    for c in caches
        v1, v2 = @lock c.lock (c.val1, c.val2)
        isnothing(v1) || _collect_dev_ptrs!(ptrs, v1)
        isnothing(v2) || _collect_dev_ptrs!(ptrs, v2)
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
_op_in_ptrs(ptrs::Set{UInt}, op::MPSKit.ProjectionDerivativeOperator) =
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
