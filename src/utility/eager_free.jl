# Helpers for memory-safe eager GPU freeing of exclusively owned outputs.
# On CPU (`_is_device_storage(...) == false`), callers guard on `_is_device_storage` so
# these helpers are never invoked and CPU execution stays bit-identical with zero overhead.

# Recursively and conservatively check whether `container` may retain a reference to or
# alias any backing storage belonging to `target`.
#
# - Delegates TensorMap / numeric-array leaf checks to the canonical freed-safe
#   `_tensor_aliases_data` in `src/utility/allocator.jl` (never dereferencing freed CuArrays
#   and never scalar-indexing numeric arrays).
# - Unwraps `AdjointTensorMap` and `DiagonalTensorMap`.
# - Recurses into `Tuple`, `KrylovKit.ConvergenceInfo`, `KrylovKit.Block`,
#   `AbstractBlockTensorMap` (via `nonzero_values`, never `parent()` on undef blocks),
#   and non-numeric `AbstractArray`s (checking `isassigned`).
# - Returns `false` for `Nothing`, `Missing`, `Number`, and `Symbol`.
# - Returns `true` conservatively for all unknown container/target types so we never free a
#   GPU tensor that could still be reachable through an opaque wrapper.
#
# Single-method entry point (no multi-argument dispatch zoo -> zero method ambiguities).
function _may_alias_conservative(container, target)::Bool
    container === target && return true
    (isnothing(container) || ismissing(container) || container isa Number || container isa Symbol) &&
        return false
    (isnothing(target) || ismissing(target) || target isa Number || target isa Symbol) &&
        return false

    # Unwrap transparent wrappers on either side.
    if container isa TensorKit.AdjointTensorMap
        return _may_alias_conservative(parent(container), target)
    elseif container isa DiagonalTensorMap
        return _may_alias_conservative(container.data, target)
    elseif target isa TensorKit.AdjointTensorMap
        return _may_alias_conservative(container, parent(target))
    elseif target isa DiagonalTensorMap
        return _may_alias_conservative(container, target.data)
    end

    # Recurse into known container types on `container`.
    if container isa Tuple
        for x in container
            _may_alias_conservative(x, target) && return true
        end
        return false
    elseif container isa KrylovKit.ConvergenceInfo
        return _may_alias_conservative(container.residual, target)
    elseif container isa KrylovKit.Block
        return _may_alias_conservative(container.vec, target)
    elseif container isa AbstractBlockTensorMap
        for b in nonzero_values(container)
            _may_alias_conservative(b, target) && return true
        end
        return false
    elseif container isa AbstractArray && !(container isa AbstractArray{<:Number})
        for i in eachindex(container)
            if isassigned(container, i)
                _may_alias_conservative(@inbounds(container[i]), target) && return true
            end
        end
        return false
    end

    # Recurse into known container types on `target`.
    if target isa Tuple
        for x in target
            _may_alias_conservative(container, x) && return true
        end
        return false
    elseif target isa KrylovKit.ConvergenceInfo
        return _may_alias_conservative(container, target.residual)
    elseif target isa KrylovKit.Block
        return _may_alias_conservative(container, target.vec)
    elseif target isa AbstractBlockTensorMap
        for b in nonzero_values(target)
            _may_alias_conservative(container, b) && return true
        end
        return false
    elseif target isa AbstractArray && !(target isa AbstractArray{<:Number})
        for i in eachindex(target)
            if isassigned(target, i)
                _may_alias_conservative(container, @inbounds(target[i])) && return true
            end
        end
        return false
    end

    # Leaf TensorMap / numeric AbstractArray checks: delegate to freed-safe canonical helper.
    if (container isa TensorMap || container isa AbstractArray{<:Number}) &&
            (target isa TensorMap || target isa AbstractArray{<:Number})
        c_leaf = container isa TensorMap ? container.data : container
        t_leaf = target isa TensorMap ? target.data : target
        return _tensor_aliases_data(c_leaf, t_leaf)
    end

    # Unknown type on either side: conservative true.
    return true
end

@inline _is_device_tensor(x) = false
@inline _is_device_tensor(x::Union{TensorMap, AbstractBlockTensorMap}) =
    _is_device_storage(storagetype(x))
@inline _is_device_tensor(x::TensorKit.AdjointTensorMap) = _is_device_tensor(parent(x))
@inline function _is_device_tensor(x::AbstractArray)
    x isa AbstractArray{<:Number} && return _is_device_storage(typeof(x))
    for i in eachindex(x)
        if isassigned(x, i)
            return _is_device_tensor(@inbounds(x[i]))
        end
    end
    return false
end

# Release exclusively owned device buffers inside a prepared derivative operator (e.g. `Hac`
# / `Hc` constructed per VUMPS local update). Never frees user-owned `operator` blocks (`D`),
# environment slices (`I`, `E`, `GL_I`, `GR_E`), staged `HostEnvStorage` caches, or anything
# that may alias `keep...`. No-op on CPU and for unrecognized operator types.
_free_prepared!(op, keep...) = nothing
_free_prepared!(op, free_lr::Bool, keep...) = _free_prepared!(op, keep...)

function _free_prepared_precomputed!(op, free_lr::Bool, keep...)
    _is_device_tensor(op.leftenv_fused) || return nothing
    lf, rf = op.leftenv_fused, op.rightenv_fused
    l, r = op.leftenv, op.rightenv

    # Compute ALL alias flags BEFORE freeing anything so we never touch freed buffers
    # or skip deduplication between aliased fields.
    free_lf = !(_may_alias_conservative(l, lf) || _may_alias_conservative(r, lf) ||
        _may_alias_conservative(keep, lf))
    free_rf = !(_may_alias_conservative(l, rf) || _may_alias_conservative(r, rf) ||
        _may_alias_conservative(lf, rf) || _may_alias_conservative(keep, rf))
    free_l = free_lr && !(_may_alias_conservative(r, l) || _may_alias_conservative(keep, l))
    free_r = free_lr && !_may_alias_conservative(keep, r)

    free_lf && _free_temp_gpu_tensor!(lf)
    free_rf && _free_temp_gpu_tensor!(rf)
    free_l && _free_temp_gpu_tensor!(l)
    free_r && _free_temp_gpu_tensor!(r)
    return nothing
end

# Free `x` conservatively on device: check `_may_alias_conservative` against every protected
# object first (which handles unknown wrapper types as conservatively aliasing), and then
# delegate per-element / per-block deduplicated freeing to `_free_non_aliasing_gpu_tensor!`.
function _free_gpu_if_unaliased!(x, protected...)
    isnothing(x) && return nothing
    for p in protected
        _may_alias_conservative(p, x) && return nothing
    end
    return _free_non_aliasing_gpu_tensor!(x, protected...)
end

# Clear HostEnvStorage's transient device staging caches for `envs` (no-op for other storages).
@inline function _clear_env_dev_caches!(envs)
    if envs isa InfiniteEnvironments && envs.storage isa HostEnvStorage
        try
            _clear_host_env_dev_caches!(tensor_slots(envs.GLs, envs.GRs))
        catch err
            @warn "Failed to clear HostEnvStorage transient device caches" exception = (err, catch_backtrace()) _group = :mpskit_warning
        end
    end
    return nothing
end
