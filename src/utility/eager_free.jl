# Helpers for memory-safe eager GPU freeing of exclusively owned outputs.
# On CPU (`_is_device_storage(...) == false`), callers guard on `_is_device_storage` so
# these helpers are never invoked and CPU execution stays bit-identical with zero overhead.

@inline function _arrays_may_alias(a::DenseArray, b::DenseArray)::Bool
    a === b && return true
    (isempty(a) || isempty(b)) && return false
    pa = UInt(pointer(a))
    pb = UInt(pointer(b))
    ea = pa + UInt(length(a)) * UInt(sizeof(eltype(a)))
    eb = pb + UInt(length(b)) * UInt(sizeof(eltype(b)))
    return (pa < eb) & (pb < ea)
end
@inline function _arrays_may_alias(a::AbstractArray, b::AbstractArray)::Bool
    a === b && return true
    pa = parent(a)
    pb = parent(b)
    (pa === a && pb === b) && return true
    return _arrays_may_alias(pa, pb)
end

# Recursively check whether `container` may retain a reference to or alias any storage buffer
# belonging to `target`. Unknown types return `true` conservatively so we never free a GPU
# tensor that could still be reachable through an opaque returned wrapper.
@inline _may_alias_tensor(container, target)::Bool = container === target ? true : true
@inline _may_alias_tensor(::Nothing, ::Any)::Bool = false
@inline _may_alias_tensor(::Missing, ::Any)::Bool = false
@inline _may_alias_tensor(::Number, ::Any)::Bool = false
@inline _may_alias_tensor(::Symbol, ::Any)::Bool = false
@inline function _may_alias_tensor(a::AbstractArray{<:Number}, target::TensorMap)::Bool
    return _arrays_may_alias(a, target.data)
end
@inline function _may_alias_tensor(a::AbstractArray{<:Number}, target::AbstractBlockTensorMap)::Bool
    for b in _eager_free_leaves(target)
        _may_alias_tensor(a, b) && return true
    end
    return false
end
@inline function _may_alias_tensor(t::TensorMap, target::TensorMap)::Bool
    return t === target || _arrays_may_alias(t.data, target.data)
end
@inline function _may_alias_tensor(t::TensorMap, target::AbstractBlockTensorMap)::Bool
    for b in _eager_free_leaves(target)
        _may_alias_tensor(t, b) && return true
    end
    return false
end
@inline function _may_alias_tensor(t::TensorKit.AdjointTensorMap, target)::Bool
    return _may_alias_tensor(parent(t), target)
end
@inline function _may_alias_tensor(t::BlockTensorMap, target)::Bool
    for b in parent(t)
        _may_alias_tensor(b, target) && return true
    end
    return false
end
@inline function _may_alias_tensor(t::SparseBlockTensorMap, target)::Bool
    for b in nonzero_values(t)
        _may_alias_tensor(b, target) && return true
    end
    return false
end
@inline function _may_alias_tensor(t::Tuple, target)::Bool
    for x in t
        _may_alias_tensor(x, target) && return true
    end
    return false
end
@inline function _may_alias_tensor(v::AbstractVector, target)::Bool
    for i in eachindex(v)
        if isassigned(v, i)
            _may_alias_tensor(@inbounds(v[i]), target) && return true
        end
    end
    return false
end
@inline function _may_alias_tensor(b::KrylovKit.Block, target)::Bool
    return _may_alias_tensor(b.vec, target)
end
@inline function _may_alias_tensor(info::KrylovKit.ConvergenceInfo, target)::Bool
    return _may_alias_tensor(info.residual, target)
end
@inline _may_alias_tensor(s::DiagonalTensorMap, target)::Bool =
    _may_alias_tensor(s.data, target)
@inline _may_alias_tensor(t::TensorMap, target::DiagonalTensorMap)::Bool =
    _may_alias_tensor(t, target.data)
@inline _may_alias_tensor(s::DiagonalTensorMap, target::DiagonalTensorMap)::Bool =
    s === target || _may_alias_tensor(s.data, target.data)
@inline _may_alias_tensor(t::TensorMap, target::AbstractArray{<:Number})::Bool =
    _arrays_may_alias(t.data, target)
@inline _may_alias_tensor(a::AbstractArray{<:Number}, target::AbstractArray{<:Number})::Bool =
    _arrays_may_alias(a, target)
@inline _may_alias_tensor(::AbstractBlockTensorMap, ::DiagonalTensorMap)::Bool = false

@inline _eager_free_leaves(t::BlockTensorMap) = parent(t)
@inline _eager_free_leaves(t::SparseBlockTensorMap) = nonzero_values(t)

# Free an exclusively owned temporary allocated through `allocator` (or `copy`/`similar`
# when `allocator isa DefaultAllocator` on device). No-op on CPU.
@inline function _free_scratch_output!(t, allocator)
    if allocator isa DefaultAllocator
        _is_device_storage(storagetype(t)) && _free_temp_gpu_tensor!(t)
    else
        TensorOperations.tensorfree!(t, allocator)
    end
    return nothing
end

# Release exclusively owned device buffers inside a prepared derivative operator (e.g. `Hac`
# / `Hc` constructed per VUMPS local update). Never frees user-owned `operator` blocks (`D`),
# environment slices (`I`, `E`, `GL_I`, `GR_E`), or anything that may alias `keep...`.
# No-op on CPU and for unrecognized operator types.
_free_prepared!(op, keep...) = nothing

function _free_prepared_precomputed!(op, free_lr::Bool, keep...)
    _is_device_storage(storagetype(op.leftenv_fused)) || return nothing
    lf, rf = op.leftenv_fused, op.rightenv_fused
    l, r = op.leftenv, op.rightenv
    (_may_alias_tensor(l, lf) || _may_alias_tensor(r, lf) || _may_alias_tensor(keep, lf)) ||
        _free_temp_gpu_tensor!(lf)
    (_may_alias_tensor(l, rf) || _may_alias_tensor(r, rf) ||
        _may_alias_tensor(lf, rf) || _may_alias_tensor(keep, rf)) ||
        _free_temp_gpu_tensor!(rf)
    if free_lr
        (_may_alias_tensor(r, l) || _may_alias_tensor(keep, l)) || _free_temp_gpu_tensor!(l)
        _may_alias_tensor(keep, r) || _free_temp_gpu_tensor!(r)
    end
    return nothing
end

# Clear HostEnvStorage's transient device staging caches for `envs` (no-op for other storages).
@inline function _clear_env_dev_caches!(envs)
    envs isa InfiniteEnvironments && envs.storage isa HostEnvStorage &&
        _clear_host_env_dev_caches!(tensor_slots(envs.GLs, envs.GRs))
    return nothing
end
