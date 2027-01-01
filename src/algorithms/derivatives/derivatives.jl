# Given a state and its environments, we can act on it
Base.:*(h::DerivativeOperator, v) = h(v)
(h::DerivativeOperator)(v, ::Number) = h(v)
apply_into_scratch(f_t::Base.Fix2{<:DerivativeOperator, <:Number}, x, allocator) =
    apply_into_scratch(f_t.f, x, allocator)

# Generic constructors
# --------------------

@doc """
    C_hamiltonian(site, below, operator, above, envs)::DerivativeOperator

Effective zero-site local operator acting at `site`.

```
 ┌─   ─┐ 
 │     │ 
┌┴┐   ┌┴┐
│ ├───┤ │
└┬┘   └┬┘
 │     │ 
 └─   ─┘ 
```

See also [`C_projection`](@ref).
""" C_hamiltonian

@doc """
    AC_hamiltonian(site, below, operator, above, envs)::DerivativeOperator

Effective one-site local operator acting at `site`.

```
 ┌───   ───┐ 
 │    │    │ 
┌┴┐ ┌─┴─┐ ┌┴┐
│ ├─┤   ├─┤ │
└┬┘ └─┬─┘ └┬┘
 │    │    │ 
 └───   ───┘ 
```

See also [`AC_projection`](@ref).
""" AC_hamiltonian

@doc """
    AC2_hamiltonian(site, below, operator, above, envs)

Effective two-site local operator acting at `site`.

```
 ┌──        ──┐ 
 │   │    │   │ 
┌┴┐┌─┴─┐┌─┴─┐┌┴┐
│ ├┤   ├┤   ├┤ │
└┬┘└─┬─┘└─┬─┘└┬┘
 │   │    │   │ 
 └──        ──┘ 
```

See also [`AC2_projection`](@ref).
""" AC2_hamiltonian

# boilerplate for the derivative operators
for hamiltonian in (:C_hamiltonian, :AC_hamiltonian, :AC2_hamiltonian)
    @eval function $hamiltonian(
            site::CartesianIndex{2}, below, operator::MultilineMPO, above, envs;
            kwargs...
        )
        row, col = Tuple(site)
        return $hamiltonian(col, below[row + 1], operator[row], above[row], envs[row]; kwargs...)
    end
    @eval function $hamiltonian(col::Int, below, operator::MultilineMPO, above, envs; kwargs...)
        Hs = map(1:size(operator, 1)) do row
            return $hamiltonian(CartesianIndex(row, col), below, operator, above, envs; kwargs...)
        end
        return Multiline(Hs)
    end
    @eval function $hamiltonian(site::Int, below, operator::MultipliedOperator, above, envs; kwargs...)
        H = $hamiltonian(site, below, operator.op, above, envs; kwargs...)
        return MultipliedOperator(H, operator.f)
    end
    @eval function $hamiltonian(site::Int, below, operator::LinearCombination, above, envs; kwargs...)
        Hs = map(operator.opps, envs.envs) do o, env
            return $hamiltonian(site, below, o, above, env; kwargs...)
        end
        return LinearCombination(Hs, operator.coeffs)
    end
    @eval function $hamiltonian(
            site::Int, below, operator::LazySum, above, envs::MultipleEnvironments;
            kwargs...
        )
        Hs = map(operator.ops, envs.envs) do o, env
            return $hamiltonian(site, below, o, above, env; kwargs...)
        end
        elT = Union{D, MultipliedOperator{D}} where {D <: DerivativeOperator}
        return LazySum{elT}(Hs)
    end
end

# Projection operators
# --------------------
@doc """
    C_projection(site, below, operator, above, envs)

Application of the effective zero-site local operator at a given site.

```
   ┌─┐   
 ┌─┤ ├─┐ 
 │ └─┘ │ 
┌┴┐   ┌┴┐
│ ├───┤ │
└┬┘   └┬┘
 │     │ 
 └─   ─┘ 
```

See also [`C_hamiltonian`](@ref).
""" C_projection

@doc """
    AC_projection(site, below, operator, above, envs)

Application of the effective one-site local operator at a given site.

```
    ┌───┐    
 ┌──┤   ├──┐ 
 │  └─┬─┘  │ 
┌┴┐ ┌─┴─┐ ┌┴┐
│ ├─┤   ├─┤ │
└┬┘ └─┬─┘ └┬┘
 │    │    │ 
 └──     ──┘ 
```

See also [`AC_hamiltonian`](@ref).
""" AC_projection

@doc """
    AC2_projection(site, below, operator, above, envs)

Application of the effective two-site local operator at a given site.

```
    ┌──────┐    
 ┌──┤      ├──┐ 
 │  └┬────┬┘  │ 
┌┴┐┌─┴─┐┌─┴─┐┌┴┐
│ ├┤   ├┤   ├┤ │
└┬┘└─┬─┘└─┬─┘└┬┘
 │   │    │   │ 
 └──        ──┘ 
```

See also [`AC2_hamiltonian`](@ref).
""" AC2_projection

# boilerplate for the projection actions
for kind in (:C, :AC, :AC2)
    projection = Symbol(kind, "_projection")
    hamiltonian = Symbol(kind, "_hamiltonian")

    @eval function $projection(site, below, above::Tuple, envs; kwargs...)
        return $projection(site, below, above..., envs; kwargs...)
    end
    @eval function $projection(site, below, above::AbstractMPS, envs; kwargs...)
        return $projection(site, below, nothing, above, envs; kwargs...)
    end
    @eval function $projection(
            site::CartesianIndex{2}, below::MultilineMPS, operator,
            above::MultilineMPS, envs; kwargs...
        )
        row, col = Tuple(site)
        return $projection(
            col, below[row + 1], operator[row], above[row], envs[row];
            kwargs...
        )
    end
    @eval function $projection(site, below, above::LazySum, envs; kwargs...)
        return sum(zip(above.ops, envs.envs)) do x
            return $projection(site, below, x...; kwargs...)
        end
    end
end

function C_projection(
        site, below, operator, above, envs;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    C = above isa Multiline ? above.C[:, site] : above.C[site]
    H = C_hamiltonian(site, below, operator, above, envs; prepare = false, backend, allocator)
    return with_prepared(H, envs, C, _is_device_tensor(C)) do H_eff
        H_eff * C
    end
end
function AC_projection(
        site, below, operator, above, envs;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    AC = above isa Multiline ? above.AC[:, site] : above.AC[site]
    H = AC_hamiltonian(site, below, operator, above, envs; prepare = false, backend, allocator)
    return with_prepared(H, envs, AC, _is_device_tensor(AC)) do H_eff
        H_eff * AC
    end
end
function AC2_projection(
        site::Int, below, operator, above, envs;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(), kwargs...
    )
    ac2 = AC2(above, site; kwargs...)
    return with_temp_tensors(ac2) do
        H = AC2_hamiltonian(site, below, operator, above, envs; prepare = false, backend, allocator)
        with_prepared(H, envs, ac2, _is_device_tensor(ac2)) do H_eff
            H_eff * ac2
        end
    end
end

# Multiline
# ---------
function (H::Multiline{<:DerivativeOperator})(x::AbstractVector)
    return [H[row - 1] * x[mod1(row - 1, end)] for row in 1:size(H, 1)]
end
Base.:*(H::Multiline{<:DerivativeOperator}, x::AbstractVector) = H(x)

# time dependent derivative operators
const DerivativeOrMultiplied{D <: DerivativeOperator} = Union{MultipliedOperator{D}, D}

(h::UntimedOperator{<:DerivativeOperator})(y, args...) = h.f * h.op(y)
(h::TimedOperator{<:DerivativeOperator})(y, t::Number) = h.f(t) * h.op(y)
(x::LazySum{<:DerivativeOrMultiplied})(y, t::Number) = sum(O -> O(y, t), x)
(x::LazySum{<:DerivativeOrMultiplied})(y) = sum(O -> O(y), x)
Base.:*(h::LazySum{<:Union{DerivativeOrMultiplied}}, v) = h(v)

# Operator preparation
# --------------------
"""
    prepare_operator!!(O) -> O′

Given an operator, try to construct a more efficient representation of that operator.
This typically consists of precomputing some parts of the application,
and is expected to only pay off for repeated applications.

The backend and allocator to use are taken from `O` itself, which is where the resulting
operator's own contractions will read them from as well.
"""
prepare_operator!!(O) = O

const _CLEANUP_PREPARED_WARNED = Set{DataType}()
const _CLEANUP_PREPARED_WARN_LOCK = ReentrantLock()

@noinline function _cleanup_debug_enabled()::Bool
    dbg = strip(get(ENV, "JULIA_DEBUG", ""))
    isempty(dbg) && return false
    for tok in split(dbg, ',')
        t = strip(tok)
        (t == "all" || t == "MPSKit" || t == "derivatives") && return true
    end
    return false
end

@noinline function _should_rethrow_cleanup_error(err)::Bool
    return err isa InterruptException ||
        err isa OutOfMemoryError ||
        _is_oom_error(err) ||
        device_is_device_error(active_device_backend(), err) ||
        Defaults._test_hooks_enabled() ||
        _cleanup_debug_enabled()
end

@noinline function _warn_cleanup_prepared_once(err, bt)::Nothing
    T = typeof(err)
    already = @lock _CLEANUP_PREPARED_WARN_LOCK begin
        seen = T in _CLEANUP_PREPARED_WARNED
        seen || push!(_CLEANUP_PREPARED_WARNED, T)
        seen
    end
    already && return nothing
    @warn "Failed to eagerly free prepared derivative operator" exception = (err, bt) _group = :mpskit_warning _id = (:mpskit_cleanup_prepared_failed, T) maxlog = 1
    return nothing
end

# Release exclusively owned device buffers inside a one-shot prepared derivative operator
# after a local solve (`DMRG`, `DMRG2`, `IDMRG`, `IDMRG2`, `TDVP`, `TDVP2`, `VUMPS`).
# No-op on CPU, when `envs` caches `PreparedHalves` (shared across sweeps), or for
# unrecognized environment types. Only enables `free_lr` on `MemoryStorage` where
# `envs.GLs`/`envs.GRs` are directly visible to `_may_alias_conservative`.
@inline function _cleanup_prepared!(H, envs, x₀, x, is_dev::Bool)
    is_dev || return nothing
    has_halves(envs) && return nothing
    envs isa Union{FiniteEnvironments, InfiniteEnvironments} || return nothing
    try
        free_lr = envs.storage isa MemoryStorage
        _free_prepared!(H, free_lr, envs.GLs, envs.GRs, x₀, x)
    catch err
        _should_rethrow_cleanup_error(err) && rethrow()
        _warn_cleanup_prepared_once(err, catch_backtrace())
    end
    return nothing
end
@inline function _cleanup_prepared!(
        H::Multiline, envs::MultilineEnvironments, x₀, x, is_dev::Bool
    )
    is_dev || return nothing
    length(H) == length(envs) || return nothing
    for row in eachindex(H)
        _cleanup_prepared!(H[row], envs[row], x₀, x, is_dev)
    end
    return nothing
end

@inline function with_prepared(f::F, H, envs, x₀, is_dev::Bool) where {F}
    is_dev || return f(H)
    local out = nothing
    try
        out = f(H)
        return out
    finally
        _cleanup_prepared!(H, envs, x₀, out, true)
    end
end
