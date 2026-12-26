# Zero-overhead Krylov solver routing and exact-algorithm KrylovKit dispatches.

const _RoutableMPSOp = Union{
    AbstractMPSOperator,
    MultipliedOperator{<:DerivativeOperator},
    LinearCombination{<:Tuple{Vararg{DerivativeOperator}}},
    LazySum{<:DerivativeOrMultiplied},
}

# Zero-cost wrapper breaking recursion back into KrylovKit (NOT <: _RoutableMPSOp).
struct _KrylovRawOp{O}
    op::O
end
@inline (w::_KrylovRawOp)(x) = w.op(x)
@inline (w::_KrylovRawOp)(x, t::Number) = w.op(x, t)
@inline (w::_KrylovRawOp)(x, flag::Val) = w.op(x, flag)
@inline KrylovKit._supports_inplace_apply(w::_KrylovRawOp, x::Union{TensorMap, BlockTensorMap}) =
    KrylovKit._supports_inplace_apply(w.op, x)
@inline KrylovKit._apply_inplace!(
    y::Union{TensorMap, BlockTensorMap}, w::_KrylovRawOp, x::Union{TensorMap, BlockTensorMap}
) = KrylovKit._apply_inplace!(y, w.op, x)
@inline KrylovKit._supports_inplace_apply(S::ScratchOutputOperator, x::Union{TensorMap, BlockTensorMap}) =
    KrylovKit._supports_inplace_apply(S.op, x)
@inline KrylovKit._apply_inplace!(
    y::Union{TensorMap, BlockTensorMap}, S::ScratchOutputOperator, x::Union{TensorMap, BlockTensorMap}
) = KrylovKit._apply_inplace!(y, S.op, x)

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
    cached_cutensor_backend(; max_entries = 512, max_workspace_bytes = 256 MiB, shared = true) -> backend

Return a `TensorOperations.AbstractBackend` that caches `cuTENSOR` plans across calls when
both `CUDA` and `cuTENSOR` are loaded, or `DefaultBackend()` otherwise.
The plan cache bounds both entry count (`max_entries`) and total private workspace bytes
(`max_workspace_bytes`, default `256 MiB`, overridable via `ENV["MPSKIT_CUTENSOR_CACHE_BYTES"]`).
Plans whose workspace exceeds `max_workspace_bytes` run uncached and are destroyed after a stream
synchronization on every call (and cannot be CUDA graph-captured).
"""
function cached_cutensor_backend(; kwargs...)
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    return isnothing(ext) ? DefaultBackend() : ext._cached_cutensor_backend(; kwargs...)
end

_is_graph_captured(op) = false
_is_graph_captured(op::Base.Fix2) = _is_graph_captured(op.f)

_with_cached_cutensor(op, x) = op

_wrap_krylov_problem(op, x) = (op, x)
@inline _unwrap_krylov_leaf(x) = x
@inline _unwrap_krylov_vec(x) = _map_krylov_result(_unwrap_krylov_leaf, x)

# Pure compile-time / zero-alloc operator traits
@inline _operator_allocator(op::MPODerivativeOperator) = op.allocator
@inline _operator_allocator(op::PrecomputedDerivative) = op.allocator
@inline _operator_allocator(op::ProjectionDerivativeOperator) = op.allocator
@inline _operator_allocator(op::JordanMPO_C_Hamiltonian) = op.allocator
@inline _operator_allocator(op::JordanMPO_AC_Hamiltonian) = op.allocator
@inline _operator_allocator(op::JordanMPO_AC2_Hamiltonian) = op.allocator
@inline _operator_allocator(op::SingleTransferMatrix) = op.allocator
@inline function _operator_allocator(op::ProductTransferMatrix)
    isempty(op.tms) && return DefaultAllocator()
    alloc = _operator_allocator(last(op.tms))
    _propagate_operator_allocator(alloc) || return DefaultAllocator()
    for tm in op.tms
        _operator_allocator(tm) === alloc || return DefaultAllocator()
    end
    return alloc
end
@inline _operator_allocator(op::RegTransferMatrix) = _operator_allocator(op.tm)
@inline _operator_allocator(op::MultipliedOperator) = _operator_allocator(op.op)
@inline _operator_allocator(op::Base.Fix2) = _operator_allocator(op.f)
@inline _operator_allocator(op::ScratchOutputOperator) = op.allocator
@inline _operator_allocator(_) = DefaultAllocator()

@inline _supports_scratch_output(::Type{<:PrecomputedDerivative}) = true
@inline _supports_scratch_output(::Type{<:JordanMPO_C_Hamiltonian}) = true
@inline _supports_scratch_output(::Type{<:JordanMPO_AC_Hamiltonian}) = true
@inline _supports_scratch_output(::Type{<:JordanMPO_AC2_Hamiltonian}) = true
@inline _supports_scratch_output(::Type{<:AbstractTransferMatrix}) = true
@inline _supports_scratch_output(::Type{Base.Fix2{F, T}}) where {F, T} = _supports_scratch_output(F)
@inline _supports_scratch_output(::Type) = false

@inline function _default_scratch(op::O) where {O}
    Defaults.krylov_scratch_mode() === :off && return DefaultAllocator()
    return _supports_scratch_output(O) ? _operator_allocator(op) : DefaultAllocator()
end

# Overridden in MPSKitCUDAExt ONLY for CuArray-backed TensorMap and capture-safe operators.
# On CPU, `_can_graph_capture` const-folds to `false`, dead-code-eliminating GPU/graph paths.
@inline _can_graph_capture(::Type, ::Type) = false
@inline _can_graph_capture_instance(op, x) = false
@inline _can_graph_capture_instance(op, x, alg) = false
@inline _lazy_graph_captured_operator(op, x_template, ::Type) = op

# Safe scalar-type extraction for Krylov basis scalar promotion
@inline _op_scalartype(op::AbstractMPSOperator) = VectorInterface.scalartype(op)
@inline function _op_scalartype(op::MultipliedOperator)
    return op.f isa Number ? promote_type(_op_scalartype(op.op), typeof(op.f)) : _op_scalartype(op.op)
end
@inline function _op_scalartype(op::LinearCombination)
    T = Bool
    for o in op.opps
        T = promote_type(T, _op_scalartype(o))
    end
    for c in op.coeffs
        T = promote_type(T, typeof(c))
    end
    return T
end
@inline function _op_scalartype(op::LazySum)
    T = Bool
    for o in op.ops
        T = promote_type(T, _op_scalartype(o))
    end
    return T
end
@inline _op_scalartype(op::Base.Fix2) = _op_scalartype(op.f)
@inline _op_scalartype(op::Base.Fix1) = _op_scalartype(op.f)
@inline _op_scalartype(_) = Bool

@inline _safe_vec_scalartype(x::AbstractTensorMap) = scalartype(x)
@inline _safe_vec_scalartype(x::AbstractArray{<:Number}) = scalartype(x)
@inline _safe_vec_scalartype(_) = Bool

@inline _lead_vec(x) = x
@inline _lead_vec(vecs::Tuple) = first(vecs)
@inline _lead_vec(b::KrylovKit.Block) = first(b.vec)

@inline _vecs_scalartype(x) = _safe_vec_scalartype(x)
@inline _vecs_scalartype(::Tuple{}) = Bool
@inline function _vecs_scalartype(vecs::Tuple)
    return promote_type(_safe_vec_scalartype(first(vecs)), _vecs_scalartype(Base.tail(vecs)))
end
@inline function _vecs_scalartype(b::KrylovKit.Block)
    T = Bool
    for v in b.vec
        T = promote_type(T, _safe_vec_scalartype(v))
    end
    return T
end

@inline function _promoted_krylov_scalartype(op, vecs, extra_scalars::Tuple)
    T = promote_type(_op_scalartype(op), _vecs_scalartype(vecs))
    for s in extra_scalars
        T = promote_type(T, typeof(s))
    end
    return T
end

function _run_krylov_direct(solver::F, op::O, vecs, alg, scratch::BufferAllocator) where {F, O}
    cp = allocator_checkpoint!(scratch)
    return try
        use_scratch_out = _supports_scratch_output(O) && !(op isa ScratchOutputOperator) &&
            alg isa KrylovKit.Lanczos && alg.basis isa KrylovKit.OrthonormalBasisSpec
        op_s = use_scratch_out ?
            ScratchOutputOperator(op, scratch, scratch_outputs(alg)) : op
        op_k, vecs_k = _wrap_krylov_problem(op_s, vecs)
        detach_scratch(_unwrap_krylov_vec(solver(_KrylovRawOp(op_k), vecs_k)), scratch)
    finally
        allocator_reset!(scratch, cp)
    end
end
function _run_krylov_direct(solver::F, op, vecs, alg, scratch) where {F}
    op_k, vecs_k = _wrap_krylov_problem(op, vecs)
    return _unwrap_krylov_vec(solver(_KrylovRawOp(op_k), vecs_k))
end

function _run_krylov_with_graph(
        solver::F, op, vecs, alg, scratch, extra_scalars::Tuple
    ) where {F}
    x₀ = _lead_vec(vecs)
    T_krylov = _promoted_krylov_scalartype(op, vecs, extra_scalars)
    op_gc = _lazy_graph_captured_operator(op, x₀, T_krylov)
    return try
        _run_krylov_direct(solver, op_gc, vecs, alg, scratch)
    finally
        op_gc !== op && release!(op_gc)
    end
end

function _with_krylov_context(
        solver::F, op::O, vecs, alg;
        scratch = _default_scratch(op),
        extra_scalars::Tuple = (),
        graph_capture::Bool = true,
    ) where {F, O}
    x₀ = _lead_vec(vecs)
    op_cached = _with_cached_cutensor(op, x₀)
    scratch_eff = Defaults.krylov_scratch_mode() === :off ? DefaultAllocator() : scratch
    if graph_capture &&
            _can_graph_capture(typeof(op_cached), typeof(x₀)) &&
            Defaults.graph_capture_enabled() &&
            _can_graph_capture_instance(op_cached, x₀, alg)
        return _run_krylov_with_graph(solver, op_cached, vecs, alg, scratch_eff, extra_scalars)
    else
        return _run_krylov_direct(solver, op_cached, vecs, alg, scratch_eff)
    end
end

# Exact-algorithm KrylovKit dispatches on MPSKit-owned operator types (zero piracy, zero ambiguities)
for Alg in (:(KrylovKit.Lanczos), :(KrylovKit.Arnoldi))
    @eval function KrylovKit.eigsolve(
            A::_RoutableMPSOp, x₀, howmany::Int, which::KrylovKit.Selector, alg::$Alg;
            kwargs...
        )
        return _with_krylov_context(A, x₀, alg) do op, x
            KrylovKit.eigsolve(op, x, howmany, which, alg; kwargs...)
        end
    end
end

function KrylovKit.eigsolve(
        A::_RoutableMPSOp, x₀::KrylovKit.Block, howmany::Int, which::KrylovKit.Selector,
        alg::KrylovKit.BlockLanczos; kwargs...
    )
    return _with_krylov_context(A, x₀, alg) do op, x
        KrylovKit.eigsolve(op, x, howmany, which, alg; kwargs...)
    end
end

function KrylovKit.schursolve(
        A::_RoutableMPSOp, x₀, howmany::Int, which::KrylovKit.Selector, alg::KrylovKit.Arnoldi
    )
    return _with_krylov_context(A, x₀, alg) do op, x
        KrylovKit.schursolve(op, x, howmany, which, alg)
    end
end

for Alg in (:(KrylovKit.Lanczos), :(KrylovKit.Arnoldi))
    @eval function KrylovKit.exponentiate(
            A::_RoutableMPSOp, dt::Number, x₀, alg::$Alg
        )
        return _with_krylov_context(A, x₀, alg; extra_scalars = (dt,)) do op, x
            KrylovKit.exponentiate(op, dt, x, alg)
        end
    end
    @eval function KrylovKit.expintegrator(
            A::_RoutableMPSOp, t::Number, u::Tuple, alg::$Alg
        )
        return _with_krylov_context(A, u, alg; extra_scalars = (t,)) do op, u_k
            KrylovKit.expintegrator(op, t, u_k, alg)
        end
    end
end

for Alg in (:(KrylovKit.GMRES), :(KrylovKit.BiCGStab))
    @eval function KrylovKit.linsolve(
            A::_RoutableMPSOp, b, x₀, alg::$Alg, a₀::Number = 0, a₁::Number = 1;
            kwargs...
        )
        return _with_krylov_context(A, (b, x₀), alg; extra_scalars = (a₀, a₁)) do op, (b_k, x_k)
            KrylovKit.linsolve(op, b_k, x_k, alg, a₀, a₁; kwargs...)
        end
    end
end

function KrylovKit.linsolve(
        A::_RoutableMPSOp, b, x₀, alg::KrylovKit.CG, a₀::Real = 0, a₁::Real = 1;
        kwargs...
    )
    return _with_krylov_context(A, (b, x₀), alg; extra_scalars = (a₀, a₁)) do op, (b_k, x_k)
        KrylovKit.linsolve(op, b_k, x_k, alg, a₀, a₁; kwargs...)
    end
end

function KrylovKit.lssolve(
        A::_RoutableMPSOp, b, alg::KrylovKit.LSMR, λ::Real = 0
    )
    return _with_krylov_context(
        A, b, alg; scratch = DefaultAllocator(), extra_scalars = (λ,), graph_capture = false
    ) do op, b_k
        KrylovKit.lssolve(op, b_k, alg, λ)
    end
end
