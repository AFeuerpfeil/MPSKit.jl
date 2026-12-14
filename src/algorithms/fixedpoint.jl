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

# Scratch-backed local solves
# ---------------------------
# A Krylov solve applies the effective operator many times, and every output is a tensor of the
# size of the vector it acts on. When a `BufferAllocator` is supplied, those outputs are carved
# out of it instead of the heap: the whole solve runs between a checkpoint and a reset of the
# buffer, and whatever the solver returns that still lives in the buffer is copied out before
# the reset.
#
# How much of the Krylov basis ends up in the buffer depends on the solver (KrylovKit 0.10.4).
# Lanczos orthogonalizes an output in place and reuses it as the next basis vector. Arnoldi, and
# GMRES which is built on it, instead push a rescaled copy, `push!(V, scale(r, 1 / β))`, which
# lives on the heap, so for them the buffer only serves the operator outputs themselves.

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
    graph_captured_operator(op, x_template; kwargs...) -> op′

Wrap the linear operator `op` in a CUDA Graph replay wrapper (`GraphCapturedOperator` in
`MPSKitCUDAExt`) when `CUDA` is loaded and `x_template` resides on a GPU. Returns `op`
unchanged on CPU, for unbound `TimedOperator`s, or when `CUDA` is not loaded.
"""
graph_captured_operator(op, x_template; kwargs...) = op

"""
    release!(op) -> op

Release backend resources (such as CUDA graphs and dedicated scratch buffers) owned by an
operator wrapper like `GraphCapturedOperator`. A no-op for ordinary operators.
"""
release!(op) = op
release!(S::ScratchOutputOperator) = release!(S.op)

"""
    cached_cutensor_backend(; max_entries = 512, shared = true) -> backend

Return a `TensorOperations.AbstractBackend` that caches `cuTENSOR` plans across calls when
both `CUDA` and `cuTENSOR` are loaded, or `DefaultBackend()` otherwise.
"""
function cached_cutensor_backend(; kwargs...)
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    return isnothing(ext) ? DefaultBackend() : ext._cached_cutensor_backend(; kwargs...)
end

_is_graph_captured(op) = false
_is_graph_captured(op::Base.Fix2) = _is_graph_captured(op.f)

_with_cached_cutensor(op, x) = op

_wrap_krylov_problem(op, x) = (op, x)
@inline _unwrap_krylov_vec(x) = x
@inline _unwrap_krylov_vec(x::AbstractArray{<:Number}) = x
@inline _unwrap_krylov_vec(x::AbstractTensorMap) = x
@inline function _unwrap_krylov_vec(x::Tuple{A, B}) where {A, B}
    a = _unwrap_krylov_vec(x[1])
    b = _unwrap_krylov_vec(x[2])
    return (a === x[1] && b === x[2]) ? x : (a, b)
end
@inline function _unwrap_krylov_vec(x::Tuple{A, B, C}) where {A, B, C}
    a = _unwrap_krylov_vec(x[1])
    b = _unwrap_krylov_vec(x[2])
    c = _unwrap_krylov_vec(x[3])
    return (a === x[1] && b === x[2] && c === x[3]) ? x : (a, b, c)
end
@inline function _unwrap_krylov_vec(x::Tuple{A, B, C, D}) where {A, B, C, D}
    a = _unwrap_krylov_vec(x[1])
    b = _unwrap_krylov_vec(x[2])
    c = _unwrap_krylov_vec(x[3])
    d = _unwrap_krylov_vec(x[4])
    return (a === x[1] && b === x[2] && c === x[3] && d === x[4]) ? x : (a, b, c, d)
end
function _unwrap_krylov_vec(x::Tuple)
    out = map(_unwrap_krylov_vec, x)
    return all(splat(===), zip(out, x)) ? x : out
end
function _unwrap_krylov_vec(x::AbstractVector)
    for i in eachindex(x)
        xi = @inbounds x[i]
        ui = _unwrap_krylov_vec(xi)
        if ui !== xi
            out = Vector{typeof(ui)}(undef, length(x))
            for j in eachindex(x)
                @inbounds out[j] = j < i ? x[j] : (j == i ? ui : _unwrap_krylov_vec(x[j]))
            end
            return out
        end
    end
    return x
end
function _unwrap_krylov_vec(b::KrylovKit.Block)
    vec = _unwrap_krylov_vec(b.vec)
    return vec === b.vec ? b : KrylovKit.Block(vec)
end
@inline function _unwrap_krylov_vec(info::KrylovKit.ConvergenceInfo)
    residual = _unwrap_krylov_vec(info.residual)
    residual === info.residual && return info
    return KrylovKit.ConvergenceInfo(
        info.converged, residual, info.normres, info.numiter, info.numops
    )
end

"""
    fixedpoint(A, x₀, which::Symbol, alg, scratch) -> val, vec, info

Variant of `fixedpoint` that serves the outputs of `A` from the scratch allocator `scratch`.
With `Lanczos` these outputs become the Krylov basis vectors, whereas `Arnoldi` keeps heap
copies of them as its basis. Only a `TensorOperations.BufferAllocator` is used this way; any
other allocator falls back on the plain solve. The returned vectors never refer to the scratch
space.
"""
fixedpoint(A, x₀, which::Symbol, alg, scratch) = fixedpoint(A, x₀, which, alg)
function fixedpoint(A, x₀, which::Symbol, alg::Union{Lanczos, Arnoldi}, scratch::BufferAllocator)
    return _with_krylov_context(A, x₀, alg; scratch) do op, x
        _fixedpoint(op, x, which, alg)
    end
end

"""
    linsolve_scratch(A, b, x₀, alg, a₀, a₁, scratch) -> x, info

Variant of `KrylovKit.linsolve` that serves the outputs of `A` from the scratch allocator
`scratch`, in the same way as [`fixedpoint`](@ref) does. Note that `GMRES` keeps heap copies of
these outputs as its Krylov basis.
"""
linsolve_scratch(A, b, x₀, alg, a₀, a₁, scratch) = linsolve(A, b, x₀, alg, a₀, a₁)
function linsolve_scratch(A, b, x₀, alg, a₀, a₁, scratch::BufferAllocator)
    return _with_krylov_context(
        A, (b, x₀), alg; scratch, extra_scalars = (a₀, a₁)
    ) do op, (b_k, x_k)
        linsolve(op, b_k, x_k, alg, a₀, a₁)
    end
end

# `f(t′)` for a temporary copy `t′` of `t`, which lives in `allocator` if that is a buffer
with_scratch_copy(f, t, allocator) = f(copy(t))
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

# copy anything that refers to the buffer's memory out of it
@inline detach_scratch(x, ::BufferAllocator) = x
@inline detach_scratch(x::AbstractArray{<:Number}, ::BufferAllocator) = x
@inline function detach_scratch(x::Tuple{A, B}, buffer::BufferAllocator) where {A, B}
    a = detach_scratch(x[1], buffer)
    b = detach_scratch(x[2], buffer)
    return (a === x[1] && b === x[2]) ? x : (a, b)
end
@inline function detach_scratch(x::Tuple{A, B, C}, buffer::BufferAllocator) where {A, B, C}
    a = detach_scratch(x[1], buffer)
    b = detach_scratch(x[2], buffer)
    c = detach_scratch(x[3], buffer)
    return (a === x[1] && b === x[2] && c === x[3]) ? x : (a, b, c)
end
@inline function detach_scratch(x::Tuple{A, B, C, D}, buffer::BufferAllocator) where {A, B, C, D}
    a = detach_scratch(x[1], buffer)
    b = detach_scratch(x[2], buffer)
    c = detach_scratch(x[3], buffer)
    d = detach_scratch(x[4], buffer)
    return (a === x[1] && b === x[2] && c === x[3] && d === x[4]) ? x : (a, b, c, d)
end
detach_scratch(x::Tuple, buffer::BufferAllocator) = map(y -> detach_scratch(y, buffer), x)
function detach_scratch(x::AbstractVector, buffer::BufferAllocator)
    for i in eachindex(x)
        xi = @inbounds x[i]
        di = detach_scratch(xi, buffer)
        if di !== xi
            out = similar(x)
            for j in eachindex(x)
                @inbounds out[j] = j < i ? x[j] : (j == i ? di : detach_scratch(x[j], buffer))
            end
            return out
        end
    end
    return x
end
function detach_scratch(b::KrylovKit.Block, buffer::BufferAllocator)
    vec = detach_scratch(b.vec, buffer)
    return vec === b.vec ? b : KrylovKit.Block(vec)
end
detach_scratch(x::Number, ::BufferAllocator) = x
function detach_scratch(t::TensorMap, buffer::BufferAllocator)
    return in_scratch(t, buffer) ? copy(t) : t
end
function detach_scratch(t::AbstractBlockTensorMap, buffer::BufferAllocator)
    return in_scratch(t, buffer) ? copy(t) : t
end
function detach_scratch(t::TensorKit.AdjointTensorMap, buffer::BufferAllocator)
    p = detach_scratch(parent(t), buffer)
    return p === parent(t) ? t : adjoint(p)
end
function detach_scratch(info::KrylovKit.ConvergenceInfo, buffer::BufferAllocator)
    residual = detach_scratch(info.residual, buffer)
    residual === info.residual && return info
    return KrylovKit.ConvergenceInfo(
        info.converged, residual, info.normres, info.numiter, info.numops
    )
end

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
