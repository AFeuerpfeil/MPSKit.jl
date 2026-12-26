# wrapper around KrylovKit.jl's eigsolve function

function fixedpoint(A, x₀, which::Symbol; kwargs...)
    alg = KrylovKit.eigselector(A, scalartype(x₀); kwargs...)
    return fixedpoint(A, x₀, which, alg)
end

"""
    fixedpoint(A, x₀, which::Symbol; kwargs...) -> val, vec, info
    fixedpoint(A, x₀, which::Symbol, alg) -> val, vec, info

Compute the fixed point of a given linear operator `A` with initial guess `x₀`.
The dominant eigenvector is assumed to be unique.

When supplying `alg` explicitly, pass a concrete `KrylovKit.Lanczos` or `KrylovKit.Arnoldi`
instance, or a `DynamicTol` / `AdaptiveKrylov` wrapper (which is lowered via
`adapt_solver(alg)`; without iteration context `DynamicTol` lowers to `tol_min` and
`AdaptiveKrylov` uses cold-start dimensions `krylovdim_min`/`iter_min` and `tol_min`).
"""
function _fixedpoint(A, x₀, which::Symbol, alg::Lanczos)
    vals, vecs, info = eigsolve(A, x₀, 1, which, alg)
    return vals[1], vecs[1], info
end
function _fixedpoint(A, x₀, which::Symbol, alg::Arnoldi)
    TT, vecs, vals, info = schursolve(A, x₀, 1, which, alg)
    size(TT, 2) > 1 && TT[2, 1] != 0 && @warn "non-unique fixed point detected" _group = :mpskit_warning
    return vals[1], vecs[1], info
end

function fixedpoint(A, x₀, which::Symbol, alg::Union{Lanczos, Arnoldi})
    return _with_krylov_context(A, x₀, alg) do op, x
        _fixedpoint(op, x, which, alg)
    end
end
function fixedpoint(A, x₀, which::Symbol, alg::Union{DynamicTol, AdaptiveKrylov})
    return fixedpoint(A, x₀, which, adapt_solver(alg))
end
function fixedpoint(A, x₀, which::Symbol, alg)
    throw(
        ArgumentError(
            "Unsupported eigensolver `alg` of type $(typeof(alg)) for `fixedpoint`. " *
            "Expected `KrylovKit.Lanczos`, `KrylovKit.Arnoldi`, `MPSKit.DynamicTol`, " *
            "or `MPSKit.AdaptiveKrylov` (or lower custom solver wrappers with `adapt_solver(alg)` first)."
        )
    )
end

# Scratch-backed local solves
# ---------------------------
# A Krylov solve applies the effective operator many times, and every output is a tensor of the
# size of the vector it acts on. When a `BufferAllocator` is supplied, those outputs are carved
# out of it instead of the heap: the whole solve runs between a checkpoint and a reset of the
# buffer, and whatever the solver returns that still lives in the buffer is copied out before
# the reset.
#
# How much of the Krylov basis ends up in the buffer depends on the solver and basis spec
# (KrylovKit 0.10.7). On the default `OrthonormalBasis`, `pushscaled!!` calls `scale!!` in place
# and pushes `r` without copying it, so `Lanczos`, `Arnoldi`, and `GMRES` would all retain
# scratch-backed operator outputs in the Krylov basis (whereas copy-in basis specs such as
# `StridedBasisSpec`, `MmapBasisSpec`, and `HostStagedBasisSpec` copy into their own basis
# storage). The M3 guard in `_run_krylov_direct` therefore wraps operators in
# `ScratchOutputOperator` only for `Lanczos` with `OrthonormalBasisSpec`, keeping scratch-backed
# vectors out of the Krylov basis of `Arnoldi` and `GMRES` (and avoiding unnecessary wrapping for
# copy-in basis specs). Note: `Lanczos` itself uses a bounded short recurrence only when
# `keepvecs = false`; with `keepvecs = true` (as in `eigsolve`), `OrthonormalBasis` retains up to
# `krylovdim` scratch-backed vectors until the checkpoint reset at the end of the solve.

"""
    ScratchOutputOperator(op, allocator, limit)

Wraps the linear operator `op` such that its first `limit` outputs are allocated from
`allocator`, which is reset once the solve that uses the wrapper has finished. See
[`apply_into_scratch`](@ref).

The scratch space is only released as a whole, so `limit` bounds how much of it a solve that
restarts many times can claim; it is meant to cover the applications that build up one Krylov
subspace. Further outputs are regular allocations.
"""
struct ScratchOutputOperator{O, A}
    op::O
    allocator::A
    remaining::Base.RefValue{Int}
end
ScratchOutputOperator(op, allocator, limit::Int) =
    ScratchOutputOperator(op, allocator, Ref(limit))
function (S::ScratchOutputOperator)(x)
    S.remaining[] > 0 || return S.op(x)
    S.remaining[] -= 1
    return apply_into_scratch(S.op, x, S.allocator)
end
(S::ScratchOutputOperator)(x, t::Number) = S(x)

# the number of applications that build up a Krylov subspace of `alg`, plus the initial residual
scratch_outputs(alg) = hasproperty(alg, :krylovdim) ? alg.krylovdim + 2 : Defaults.krylovdim + 2

"""
    apply_into_scratch(op, x, allocator)

Apply `op` to `x`, allocating the result from `allocator` as a temporary when `op` supports
this. The result may therefore only be used until `allocator` is reset. The fallback simply
calls `op(x)`.
"""
apply_into_scratch(op, x, allocator) = op(x)

"""
    fixedpoint(A, x₀, which::Symbol, alg, scratch) -> val, vec, info

Variant of `fixedpoint` that serves the outputs of `A` from the scratch allocator `scratch`.
Only `Lanczos` with `OrthonormalBasisSpec` wraps `A` in [`ScratchOutputOperator`](@ref);
`Arnoldi` and copy-in basis specs do not, because on KrylovKit 0.10.7 `pushscaled!!` reuses `r` in
place on the default `OrthonormalBasis` rather than copying it. Only a
`TensorOperations.BufferAllocator` is used this way; any other allocator falls back on the plain
solve. The returned vectors never refer to the scratch space.
"""
fixedpoint(A, x₀, which::Symbol, alg, scratch) = fixedpoint(A, x₀, which, alg)
function fixedpoint(A, x₀, which::Symbol, alg::Union{Lanczos, Arnoldi}, scratch::BufferAllocator)
    return _with_krylov_context(A, x₀, alg; scratch) do op, x
        _fixedpoint(op, x, which, alg)
    end
end
function fixedpoint(
        A, x₀, which::Symbol, alg::Union{DynamicTol, AdaptiveKrylov}, scratch::BufferAllocator
    )
    return fixedpoint(A, x₀, which, adapt_solver(alg), scratch)
end

"""
    linsolve_scratch(A, b, x₀, alg, a₀, a₁, scratch) -> x, info

Variant of `KrylovKit.linsolve` that serves the outputs of `A` from the scratch allocator
`scratch`, in the same way as [`fixedpoint`](@ref) does. `_run_krylov_direct` does not wrap `A`
in [`ScratchOutputOperator`](@ref) for `GMRES` (on KrylovKit 0.10.7, `pushscaled!!` reuses `r`
in place on the default `OrthonormalBasis` rather than copying it).
"""
linsolve_scratch(A, b, x₀, alg, a₀, a₁, scratch) = linsolve(A, b, x₀, alg, a₀, a₁)
function linsolve_scratch(A, b, x₀, alg, a₀, a₁, scratch::BufferAllocator)
    return _with_krylov_context(
        A, (b, x₀), alg; scratch, extra_scalars = (a₀, a₁)
    ) do op, (b_k, x_k)
        linsolve(op, b_k, x_k, alg, a₀, a₁)
    end
end

# `f(t′)` for a temporary copy `t′` of `t`, which lives in `allocator` if that is a buffer.
# On device storage (where `allocator` is `CUDAAllocator` / `DefaultAllocator`, not a
# `BufferAllocator`), `t′` is exclusively owned by this call and eagerly freed on return or
# exception unless the return value may alias `t′` (unknown return types are treated
# conservatively by `_may_alias_conservative`). On CPU this returns `f(copy(t))` directly.
with_scratch_copy(f, t, allocator) = f(copy(t))
function with_scratch_copy(f, t::Union{TensorMap, AbstractBlockTensorMap}, allocator)
    _is_device_storage(storagetype(t)) || return f(copy(t))
    t′ = copy(t)
    res = nothing
    try
        res = f(t′)
        return res
    finally
        _may_alias_conservative(res, t′) || _free_non_aliasing_gpu_tensor!(t′, t, res)
    end
end
function with_scratch_copy(f, t::TensorMap, allocator::BufferAllocator)
    cp = allocator_checkpoint!(allocator)
    try
        t′ = TensorOperations.tensoralloc(typeof(t), space(t), Val(true), allocator)
        return f(copy!(t′, t))
    finally
        allocator_reset!(allocator, cp)
    end
end

"""
    with_scratch(f, allocator)

Run `f()` between a checkpoint and a reset of `allocator`, copying anything in the result that
still refers to the scratch space of `allocator` out of it first.
"""
with_scratch(f, allocator) = f()
function with_scratch(f, allocator::BufferAllocator)
    cp = allocator_checkpoint!(allocator)
    result = try
        detach_scratch(f(), allocator)
    finally
        allocator_reset!(allocator, cp)
    end
    return result
end

# Identity-preserving recursive mapper shared by `detach_scratch` and `_unwrap_krylov_vec`
@inline _map_krylov_result(f::F, x) where {F} = f(x)
@inline _map_krylov_result(::F, x::Number) where {F} = x
@inline _map_krylov_result(::F, x::AbstractArray{<:Number}) where {F} = x
@inline function _map_krylov_result(f::F, x::Tuple{A, B}) where {F, A, B}
    a = _map_krylov_result(f, x[1])
    b = _map_krylov_result(f, x[2])
    return (a === x[1] && b === x[2]) ? x : (a, b)
end
@inline function _map_krylov_result(f::F, x::Tuple{A, B, C}) where {F, A, B, C}
    a = _map_krylov_result(f, x[1])
    b = _map_krylov_result(f, x[2])
    c = _map_krylov_result(f, x[3])
    return (a === x[1] && b === x[2] && c === x[3]) ? x : (a, b, c)
end
@inline function _map_krylov_result(f::F, x::Tuple{A, B, C, D}) where {F, A, B, C, D}
    a = _map_krylov_result(f, x[1])
    b = _map_krylov_result(f, x[2])
    c = _map_krylov_result(f, x[3])
    d = _map_krylov_result(f, x[4])
    return (a === x[1] && b === x[2] && c === x[3] && d === x[4]) ? x : (a, b, c, d)
end
function _map_krylov_result(f::F, x::Tuple) where {F}
    out = map(y -> _map_krylov_result(f, y), x)
    return all(splat(===), zip(out, x)) ? x : out
end
@inline _widen_krylov_eltype(::Type{A}, ::Type{B}) where {A, B} =
    (A === Nothing || B === Nothing || A === Missing || B === Missing) ? Union{A, B} : typejoin(A, B)

function _map_krylov_result_widen(
        f::F, x::AbstractVector, prev::AbstractVector,
        split_idx, y_split, fail_idx, fail_val,
    ) where {F}
    Tnew = _widen_krylov_eltype(eltype(prev), typeof(fail_val))
    out = similar(x, Tnew)
    seen_fail = false
    seen_split = false
    for j in eachindex(x)
        if j == split_idx
            seen_split = true
        end
        if !seen_fail
            if j == fail_idx
                seen_fail = true
                @inbounds out[j] = fail_val
            else
                @inbounds out[j] = prev[j]
            end
        else
            val = j == split_idx ? y_split :
                (!seen_split ? (@inbounds x[j]) : _map_krylov_result(f, @inbounds x[j]))
            if !(val isa eltype(out))
                return _map_krylov_result_widen(f, x, out, split_idx, y_split, j, val)
            end
            @inbounds out[j] = val
        end
    end
    return out
end

function _map_krylov_result_rest(f::F, x::AbstractVector, split_idx, y_split) where {F}
    T0 = typeof(y_split)
    out = similar(x, T0)
    if split_idx == firstindex(x)
        @inbounds out[split_idx] = y_split
        first_skipped = false
        for j in eachindex(x)
            if !first_skipped
                first_skipped = true
                continue
            end
            yj = _map_krylov_result(f, @inbounds x[j])
            if !(yj isa T0)
                return _map_krylov_result_widen(f, x, out, split_idx, y_split, j, yj)
            end
            @inbounds out[j] = yj
        end
        return out
    end
    seen_split = false
    for j in eachindex(x)
        if j == split_idx
            val = y_split
            seen_split = true
        elseif !seen_split
            val = @inbounds x[j]
        else
            val = _map_krylov_result(f, @inbounds x[j])
        end
        if !(val isa T0)
            return _map_krylov_result_widen(f, x, out, split_idx, y_split, j, val)
        end
        @inbounds out[j] = val
    end
    return out
end

function _map_krylov_result(f::F, x::AbstractVector) where {F}
    for i in eachindex(x)
        xi = @inbounds x[i]
        yi = _map_krylov_result(f, xi)
        if yi !== xi
            return _map_krylov_result_rest(f, x, i, yi)
        end
    end
    return x
end
function _map_krylov_result(f::F, b::KrylovKit.Block) where {F}
    vec = _map_krylov_result(f, b.vec)
    return vec === b.vec ? b : KrylovKit.Block(vec)
end
@inline function _map_krylov_result(f::F, info::KrylovKit.ConvergenceInfo) where {F}
    residual = _map_krylov_result(f, info.residual)
    residual === info.residual && return info
    return KrylovKit.ConvergenceInfo(
        info.converged, residual, info.normres, info.numiter, info.numops
    )
end

# copy anything that refers to the buffer's memory out of it
@inline _detach_scratch_leaf(x, ::BufferAllocator) = x
@inline _detach_scratch_leaf(t::TensorMap, buffer::BufferAllocator) = in_scratch(t, buffer) ? copy(t) : t
@inline _detach_scratch_leaf(t::AbstractBlockTensorMap, buffer::BufferAllocator) = in_scratch(t, buffer) ? copy(t) : t
@inline function _detach_scratch_leaf(t::TensorKit.AdjointTensorMap, buffer::BufferAllocator)
    p = _detach_scratch_leaf(parent(t), buffer)
    return p === parent(t) ? t : adjoint(p)
end
@inline detach_scratch(x, buffer::BufferAllocator) = _map_krylov_result(Base.Fix2(_detach_scratch_leaf, buffer), x)

in_scratch(t::TensorMap, buffer::BufferAllocator) = in_scratch(t.data, buffer)
in_scratch(t::AbstractBlockTensorMap, buffer::BufferAllocator) =
    any(b -> in_scratch(b, buffer), nonzero_values(t))
in_scratch(t::JordanMPOTensor, buffer::BufferAllocator) =
    any(b -> in_scratch(b, buffer), nonzero_values(t.tensors))
function in_scratch(data::DenseArray, buffer::BufferAllocator)
    isempty(data) && return false
    lo = UInt(pointer(buffer.buffer))
    hi = lo + UInt(length(buffer))
    p = UInt(pointer(data))
    return lo ≤ p < hi
end
in_scratch(data, ::BufferAllocator) = false
