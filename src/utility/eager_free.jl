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
@inline _is_device_tensor(x::TensorKit.DiagonalTensorMap) = _has_device_storage(x.data)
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
    (x isa TensorMap || x isa DiagonalTensorMap) && !_has_device_storage(x) && return nothing
    for p in protected
        _may_alias_conservative(p, x) && return nothing
    end
    if x isa TensorMap || x isa DiagonalTensorMap
        return _free_temp_gpu_tensor!(x)
    end
    return _free_non_aliasing_gpu_tensor!(x, protected...)
end

# Allocator-aware temporary release helper: when `allocator` is `DefaultAllocator`, frees
# device-backed tensors via `_free_temp_gpu_tensor!` (no-op on CPU); otherwise delegates to
# `TensorOperations.tensorfree!(t, allocator)`.
@inline function _free_temp_or_alloc!(t, allocator)
    isnothing(t) && return nothing
    if allocator isa DefaultAllocator
        _has_device_storage(t) && _free_temp_gpu_tensor!(t)
    else
        TensorOperations.tensorfree!(t, allocator)
    end
    return nothing
end

function _free_temp_tensors!(temps::Tuple, protected::Tuple, allocator)
    is_manual = allocator isa ManualAllocator
    (_has_device_storage(temps) || is_manual) || return nothing
    seen = IdDict{Any, Nothing}()
    for t in temps
        isnothing(t) && continue
        any(p -> _may_alias_conservative(p, t), protected) && continue
        if is_manual && !_has_device_storage(t)
            _free_non_aliasing_tensor_dedup!(t, allocator, protected, seen)
        else
            _free_non_aliasing_gpu_tensor_dedup!(t, protected, seen)
        end
    end
    return nothing
end

"""
    with_temp_tensors(f, temps; protect = (), allocator = DefaultAllocator())

Run `f()` and eagerly release temporary device-backed (or `ManualAllocator`-backed) tensors
in `temps` on return or exception, skipping any tensor that may alias `protect` or the
return value of `f()`. On CPU with `DefaultAllocator`/`BufferAllocator`, compiles away with
zero `try/finally` overhead.
"""
@inline function with_temp_tensors(
        f::F, temps::Tuple;
        protect::Tuple = (), allocator = DefaultAllocator(),
    ) where {F}
    if !(_has_device_storage(temps) || allocator isa ManualAllocator)
        return f()
    end
    local res = nothing
    try
        res = f()
        return res
    finally
        _free_temp_tensors!(temps, (protect..., res), allocator)
    end
end
@inline with_temp_tensors(f::F, t; protect::Tuple = (), allocator = DefaultAllocator()) where {F} =
    with_temp_tensors(f, (t,); protect, allocator)

"""
    with_tensoralloc(f, TT, V, init, allocator)

Allocate a temporary tensor of type `TT` and space `V` via `TensorOperations.tensoralloc`,
pass it to `f(t)`, and release it via `TensorOperations.tensorfree!(t, allocator)` in
`finally`.
"""
@inline function with_tensoralloc(f::F, ::Type{TT}, V, init, allocator) where {F, TT}
    t = TensorOperations.tensoralloc(TT, V, init, allocator)
    try
        return f(t)
    finally
        TensorOperations.tensorfree!(t, allocator)
    end
end

# Dynamic temporary tensor scope for multi-step algorithms (`changebonds`, etc.).
# On CPU with non-manual allocators (`is_dev == false`), `with_temp_scope` passes `nothing`
# so `_track!`, `_keep!`, and `_free_now!` compile away with zero allocations and zero
# `try/finally` blocks.
struct _TempScope{A}
    allocator::A
    temps::Vector{Any}
    protected::Vector{Any}
    freed::IdDict{Any, Nothing}
end
_TempScope(allocator) = _TempScope(allocator, Any[], Any[], IdDict{Any, Nothing}())

@inline _track!(::Nothing, x) = x
@inline _track!(s::_TempScope, x) = (isnothing(x) || push!(s.temps, x); x)

@inline _keep!(::Nothing, x) = x
@inline _keep!(s::_TempScope, x) = (isnothing(x) || push!(s.protected, x); x)

@inline _free_now!(::Nothing, x) = nothing
function _free_now!(s::_TempScope, x)
    isnothing(x) && return nothing
    haskey(s.freed, x) && return nothing
    _may_alias_conservative(s.protected, x) && return nothing
    prot = (s.protected,)
    if s.allocator isa ManualAllocator && !_has_device_storage(x)
        _free_non_aliasing_tensor_dedup!(x, s.allocator, prot, s.freed)
    else
        _free_non_aliasing_gpu_tensor_dedup!(x, prot, s.freed)
    end
    s.freed[x] = nothing
    return nothing
end

function _release_temp_scope!(s::_TempScope)
    isempty(s.temps) && return nothing
    is_manual = s.allocator isa ManualAllocator
    prot = (s.protected,)
    for i in length(s.temps):-1:1
        t = s.temps[i]
        isnothing(t) && continue
        haskey(s.freed, t) && continue
        _may_alias_conservative(s.protected, t) && continue
        if is_manual && !_has_device_storage(t)
            _free_non_aliasing_tensor_dedup!(t, s.allocator, prot, s.freed)
        else
            _free_non_aliasing_gpu_tensor_dedup!(t, prot, s.freed)
        end
        s.freed[t] = nothing
    end
    return nothing
end

@inline function with_temp_scope(
        f::F, is_dev::Bool; allocator = DefaultAllocator(),
    ) where {F}
    if !(is_dev || allocator isa ManualAllocator)
        return f(nothing)
    end
    scope = _TempScope(allocator)
    try
        return f(scope)
    finally
        _release_temp_scope!(scope)
    end
end
