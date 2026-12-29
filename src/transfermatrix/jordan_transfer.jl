# ------------------------------------------------------------------
# | specialized transfers for `BraidingTensor` (zero materialization) |
# ------------------------------------------------------------------
# Using literal `τ`/`τ'` lets `@plansor` eliminate the braiding completely on `Bosonic`
# (2 contractions, zero `TensorMap(O)` materialization) and apply planar braiding on
# non-`Bosonic` (`Fermionic`, `FibonacciAnyon`, ...).
@inline function _check_braiding_spaces(::Val{:left}, x, O::BraidingTensor, A, Ab)
    (space(O, 1) == space(x, 2)' && space(O, 2) == space(Ab, 2) && space(O, 3)' == space(A, 2)) ||
        throw(SpaceMismatch("Incompatible spaces for braiding transfer_left: $(space(O))"))
    return nothing
end
@inline function _check_braiding_spaces(::Val{:right}, v, O::BraidingTensor, A, Ab)
    (space(O, 4)' == space(v, 2) && space(O, 2) == space(Ab, 2) && space(O, 3)' == space(A, 2)) ||
        throw(SpaceMismatch("Incompatible spaces for braiding transfer_right: $(space(O))"))
    return nothing
end

function transfer_left!(
        y::TensorMap{<:Any, S, 2, 1}, x::TensorMap{<:Any, S, 2, 1},
        O::BraidingTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 1}, Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    _check_braiding_spaces(Val(:left), x, O, A, Ab)
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend_eff allocator α β y[-1 -2; -3] := x[1 -2; 4] * A[4 3; -3] * conj(Ab[1 3; -1])
    elseif !O.adjoint
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * τ[2 3; 5 -2] * conj(Ab[1 3; -1])
    else
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * τ'[2 3; 5 -2] * conj(Ab[1 3; -1])
    end
end
function transfer_right!(
        y::TensorMap{<:Any, S, 2, 1}, v::TensorMap{<:Any, S, 2, 1},
        O::BraidingTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 1}, Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    _check_braiding_spaces(Val(:right), v, O, A, Ab)
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend_eff allocator α β y[-1 -2; -3] := A[-1 4; 1] * v[1 -2; 5] * conj(Ab[-3 4; 5])
    elseif !O.adjoint
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3] := A[-1 2; 1] * v[1 3; 5] * τ[-2 4; 2 3] * conj(Ab[-3 4; 5])
    else
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3] := A[-1 2; 1] * v[1 3; 5] * τ'[-2 4; 2 3] * conj(Ab[-3 4; 5])
    end
end

function transfer_left!(
        y::TensorMap{<:Any, S, 2, 2}, v::TensorMap{<:Any, S, 2, 1},
        O::BraidingTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 2}, Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    _check_braiding_spaces(Val(:left), v, O, A, Ab)
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := v[4 -2; 1] * A[1 5; -3 -4] * conj(Ab[4 5; -1])
    elseif !O.adjoint
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := v[4 2; 1] * A[1 3; -3 -4] * τ[2 5; 3 -2] * conj(Ab[4 5; -1])
    else
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := v[4 2; 1] * A[1 3; -3 -4] * τ'[2 5; 3 -2] * conj(Ab[4 5; -1])
    end
end
function transfer_right!(
        y::TensorMap{<:Any, S, 2, 2}, v::TensorMap{<:Any, S, 2, 1},
        O::BraidingTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 2}, Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    _check_braiding_spaces(Val(:right), v, O, A, Ab)
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := A[-1 2; -3 5] * v[5 -2; 1] * conj(Ab[-4 2; 1])
    elseif !O.adjoint
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := A[-1 4; -3 5] * v[5 3; 1] * τ[-2 2; 4 3] * conj(Ab[-4 2; 1])
    else
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := A[-1 4; -3 5] * v[5 3; 1] * τ'[-2 2; 4 3] * conj(Ab[-4 2; 1])
    end
end

function transfer_left!(
        y::TensorMap{<:Any, S, 2, 2}, v::TensorMap{<:Any, S, 2, 2},
        O::BraidingTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 1}, Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    _check_braiding_spaces(Val(:left), v, O, A, Ab)
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := v[4 -2; -3 1] * A[1 5; -4] * conj(Ab[4 5; -1])
    elseif !O.adjoint
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := v[4 2; -3 1] * A[1 3; -4] * τ[2 5; 3 -2] * conj(Ab[4 5; -1])
    else
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := v[4 2; -3 1] * A[1 3; -4] * τ'[2 5; 3 -2] * conj(Ab[4 5; -1])
    end
end
function transfer_right!(
        y::TensorMap{<:Any, S, 2, 2}, v::TensorMap{<:Any, S, 2, 2},
        O::BraidingTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 1}, Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    _check_braiding_spaces(Val(:right), v, O, A, Ab)
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := A[-1 2; 5] * v[5 -2; -3 1] * conj(Ab[-4 2; 1])
    elseif !O.adjoint
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := A[-1 4; 5] * v[5 3; -3 1] * τ[-2 2; 4 3] * conj(Ab[-4 2; 1])
    else
        return @_plansor_inplace backend_eff allocator α β y[-1 -2; -3 -4] := A[-1 4; 5] * v[5 3; -3 1] * τ'[-2 2; 4 3] * conj(Ab[-4 2; 1])
    end
end

function _alloc_transfer_out(::Val{dir}, x, O, A, Ab) where {dir}
    V = dir === :left ? _transfer_left_space(space(x), O, A, Ab) :
        _transfer_right_space(space(x), O, A, Ab)
    T = _transfer_scalartype(x, O, A, Ab)
    M = TensorKit.promote_storagetype(T, x, A, Ab)
    return _transfer_tensortype(V, M)(undef, V)
end

for (Nx, NA) in ((1, 1), (1, 2), (2, 1))
    @eval function transfer_left(
            x::TensorMap{<:Any, S, 2, $Nx}, O::BraidingTensor{<:Any, S},
            A::TensorMap{<:Any, S, 2, $NA}, Ab::TensorMap{<:Any, S, 2, 1};
            backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
        ) where {S}
        y = _alloc_transfer_out(Val(:left), x, O, A, Ab)
        return transfer_left!(y, x, O, A, Ab, One(), Zero(); backend, allocator)
    end
    @eval function transfer_right(
            x::TensorMap{<:Any, S, 2, $Nx}, O::BraidingTensor{<:Any, S},
            A::TensorMap{<:Any, S, 2, $NA}, Ab::TensorMap{<:Any, S, 2, 1};
            backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
        ) where {S}
        y = _alloc_transfer_out(Val(:right), x, O, A, Ab)
        return transfer_right!(y, x, O, A, Ab, One(), Zero(); backend, allocator)
    end
end

# ------------------------------------------------------------------
# | specialized factorized transfers for `JordanMPOTensor`          |
# ------------------------------------------------------------------
function _jordan_edge_plan_mask(O::JordanMPOTensor, ::Val{dir}) where {dir}
    n_src, n_dst = dir === :left ? (size(O, 1), size(O, 4)) : (size(O, 4), size(O, 1))
    in_count = zeros(Int, n_dst)
    tensor_masks = zeros(UInt64, n_src)
    scalar_masks = zeros(UInt64, n_src)
    for I in nonzero_keys(O.tensors)
        s, k = dir === :left ? (I[1], I[4]) : (I[4], I[1])
        @inbounds tensor_masks[s] |= UInt64(1) << (k - 1)
        @inbounds in_count[k] += 1
    end
    for (K, c) in O.scalars
        iszero(c) && continue
        s, k = dir === :left ? (K[1], K[4]) : (K[4], K[1])
        @inbounds scalar_masks[s] |= UInt64(1) << (k - 1)
        @inbounds in_count[k] += 1
    end
    return in_count, tensor_masks, scalar_masks
end

function _jordan_edge_plan_adj(O::JordanMPOTensor, ::Val{dir}) where {dir}
    n_src, n_dst = dir === :left ? (size(O, 1), size(O, 4)) : (size(O, 4), size(O, 1))
    in_count = zeros(Int, n_dst)
    tensor_adj = [Vector{Pair{Int, eltype(O)}}() for _ in 1:n_src]
    scalar_adj = [Vector{Pair{Int, scalartype(O)}}() for _ in 1:n_src]
    for (I, o) in nonzero_pairs(O.tensors)
        s, k = dir === :left ? (I[1], I[4]) : (I[4], I[1])
        @inbounds push!(tensor_adj[s], k => o)
        @inbounds in_count[k] += 1
    end
    for (K, c) in O.scalars
        iszero(c) && continue
        s, k = dir === :left ? (K[1], K[4]) : (K[4], K[1])
        @inbounds push!(scalar_adj[s], k => c)
        @inbounds in_count[k] += 1
    end
    return in_count, tensor_adj, scalar_adj
end

@inline _has_active_edges(s::Int, tm::Vector{UInt64}, sm::Vector{UInt64}) =
    (@inbounds (tm[s] | sm[s])) != 0
@inline _has_active_edges(s::Int, tm::Vector{<:Vector}, sm::Vector{<:Vector}) =
    @inbounds (!isempty(tm[s]) || !isempty(sm[s]))

@noinline function _prepermute_A_left(A::TensorMap, backend, allocator)
    p = ((1,), (2, 3))
    if TensorKit.has_shared_permute(A, p)
        return TensorKit.permute(A, p; copy = false), false
    end
    A_p = TensorOperations.tensoralloc_add(scalartype(A), A, p, false, Val(true), allocator)
    TensorKit.permute!(A_p, A, p, One(), Zero(), backend, allocator)
    return A_p, true
end

@inline function _scale_or_zero!(dst, β)
    if _iszero_scalar(β)
        zerovector!(dst)
    elseif !isone(β)
        _scale_tensor!(dst, β)
    end
    return dst
end

# General (non-Bosonic or QP) Jordan transfer: iterates nonzero entries via `_jordan_entry`,
# avoiding dense materialization of identity `BraidingTensor` entries.
function _jordan_transfer_general!(
        ::Val{dir}, y, x, O::JordanMPOTensor, A, Ab, α::Number, β::Number,
        backend, allocator
    ) where {dir}
    if _iszero_scalar(α)
        for k in eachindex(y)
            _scale_or_zero!(y[k], β)
        end
        return y
    end
    n_dst = dir === :left ? size(O, 4) : size(O, 1)
    written = falses(n_dst)
    f! = dir === :left ? transfer_left! : transfer_right!
    for (I, o) in nonzero_pairs(O.tensors)
        s, k = dir === :left ? (I[1], I[4]) : (I[4], I[1])
        if @inbounds written[k]
            f!(y[k], x[s], o, A, Ab, α, One(); backend, allocator)
        else
            f!(y[k], x[s], o, A, Ab, α, β; backend, allocator)
        end
        @inbounds written[k] = true
    end
    for (K, c) in O.scalars
        iszero(c) && continue
        s, k = dir === :left ? (K[1], K[4]) : (K[4], K[1])
        o = similar_braidingtensor(O, eachspace(O)[K])
        if @inbounds written[k]
            f!(y[k], x[s], o, A, Ab, α * c, One(); backend, allocator)
        else
            f!(y[k], x[s], o, A, Ab, α * c, β; backend, allocator)
        end
        @inbounds written[k] = true
    end
    for k in 1:n_dst
        @inbounds written[k] || _scale_or_zero!(y[k], β)
    end
    return y
end

@inline function _jordan_acc_space(::Val{:left}, yk, A, Ab)
    return (space(Ab, 1) ⊗ space(yk, 2)) ← (space(Ab, 2)' ⊗ right_virtualspace(A))
end
@inline function _jordan_acc_space(::Val{:right}, yk, A, Ab)
    return (space(A, 1) ⊗ space(Ab, 2)) ← (space(yk, 2)' ⊗ right_virtualspace(Ab))
end

@noinline function _jordan_contract_xA!(::Val{:left}, T_s, xs, A_p, backend, allocator)
    return TensorOperations.tensorcontract!(
        T_s, xs, ((1, 2), (3,)), false, A_p, ((1,), (2, 3)), false, ((1, 2), (3, 4)),
        One(), Zero(), backend, allocator
    )
end
@noinline function _jordan_contract_xA!(::Val{:right}, T_s, xs, A, backend, allocator)
    return TensorOperations.tensorcontract!(
        T_s, A, ((1, 2), (3,)), false, xs, ((1,), (2, 3)), false, ((1, 2), (3, 4)),
        One(), Zero(), backend, allocator
    )
end

@noinline function _jordan_contract_op!(::Val{:left}, dst, T_s, o, β, backend, allocator)
    return TensorOperations.tensorcontract!(
        dst, T_s, ((1, 4), (2, 3)), false, o, ((1, 3), (2, 4)), false, ((1, 4), (3, 2)),
        One(), β, backend, allocator
    )
end
@noinline function _jordan_contract_op!(::Val{:right}, dst, T_s, o, β, backend, allocator)
    return TensorOperations.tensorcontract!(
        dst, T_s, ((1, 4), (2, 3)), false, o, ((3, 4), (1, 2)), false, ((1, 4), (3, 2)),
        One(), β, backend, allocator
    )
end

@noinline function _jordan_contract_Ab!(::Val{:left}, dst, Ab_adj, src, α, β, backend, allocator)
    return TensorOperations.tensorcontract!(
        dst, Ab_adj, ((1,), (2, 3)), false, src, ((1, 3), (2, 4)), false, ((1, 2), (3,)),
        α, β, backend, allocator
    )
end
@noinline function _jordan_contract_Ab!(::Val{:right}, dst, Ab_adj, src, α, β, backend, allocator)
    return TensorOperations.tensorcontract!(
        dst, src, ((1, 3), (4, 2)), false, Ab_adj, ((1, 3), (2,)), false, ((1, 2), (3,)),
        α, β, backend, allocator
    )
end

function _jordan_apply_scalar_edge!(
        ::Val{dir}, y, accs, acc_written, in_count, k::Int, c, T_s, Ab_adj, α, β_eff, backend, allocator
    ) where {dir}
    if @inbounds(in_count[k]) == 1
        _jordan_contract_Ab!(Val(dir), y[k], Ab_adj, T_s, α * c, β_eff, backend, allocator)
    else
        acc = @inbounds accs[k]
        if @inbounds acc_written[k]
            _add_tensor!(acc, T_s, c)
        else
            isone(c) ? copy!(acc, T_s) : _scale_tensor!(acc, T_s, c)
            @inbounds acc_written[k] = true
        end
    end
    return nothing
end

function _jordan_apply_tensor_edge!(
        ::Val{dir}, ::Type{TT_acc}, y, accs, acc_written, in_count, k::Int, o, T_s, A, Ab, Ab_adj,
        α, β_eff, backend, allocator
    ) where {dir, TT_acc}
    if @inbounds(in_count[k]) == 1
        V_tmp = _jordan_acc_space(Val(dir), y[k], A, Ab)
        tmp = TensorOperations.tensoralloc(TT_acc, V_tmp, Val(true), allocator)
        try
            _jordan_contract_op!(Val(dir), tmp, T_s, o, Zero(), backend, allocator)
            _jordan_contract_Ab!(Val(dir), y[k], Ab_adj, tmp, α, β_eff, backend, allocator)
        finally
            TensorOperations.tensorfree!(tmp, allocator)
        end
    else
        acc = @inbounds accs[k]
        β_acc = @inbounds acc_written[k] ? One() : Zero()
        _jordan_contract_op!(Val(dir), acc, T_s, o, β_acc, backend, allocator)
        @inbounds acc_written[k] = true
    end
    return nothing
end

function _jordan_apply_edges_for_source!(
        ::Val{dir}, ::Type{TT_acc}, s::Int, O::JordanMPOTensor,
        scalar_edges::Vector{UInt64}, tensor_edges::Vector{UInt64},
        y, accs, acc_written, in_count, T_s, A, Ab, Ab_adj, α, β_eff, backend, allocator
    ) where {dir, TT_acc}
    m = @inbounds scalar_edges[s]
    while m != 0
        k = trailing_zeros(m) + 1
        m &= m - UInt64(1)
        K = dir === :left ? CartesianIndex(s, 1, 1, k) : CartesianIndex(k, 1, 1, s)
        _jordan_apply_scalar_edge!(
            Val(dir), y, accs, acc_written, in_count, k, O.scalars[K], T_s, Ab_adj,
            α, β_eff, backend, allocator
        )
    end
    m = @inbounds tensor_edges[s]
    while m != 0
        k = trailing_zeros(m) + 1
        m &= m - UInt64(1)
        I = dir === :left ? CartesianIndex(s, 1, 1, k) : CartesianIndex(k, 1, 1, s)
        _jordan_apply_tensor_edge!(
            Val(dir), TT_acc, y, accs, acc_written, in_count, k, O.tensors[I], T_s, A, Ab, Ab_adj,
            α, β_eff, backend, allocator
        )
    end
    return nothing
end

function _jordan_apply_edges_for_source!(
        ::Val{dir}, ::Type{TT_acc}, s::Int, ::JordanMPOTensor,
        scalar_edges::Vector{<:Vector}, tensor_edges::Vector{<:Vector},
        y, accs, acc_written, in_count, T_s, A, Ab, Ab_adj, α, β_eff, backend, allocator
    ) where {dir, TT_acc}
    for (k, c) in @inbounds scalar_edges[s]
        _jordan_apply_scalar_edge!(
            Val(dir), y, accs, acc_written, in_count, k, c, T_s, Ab_adj,
            α, β_eff, backend, allocator
        )
    end
    for (k, o) in @inbounds tensor_edges[s]
        _jordan_apply_tensor_edge!(
            Val(dir), TT_acc, y, accs, acc_written, in_count, k, o, T_s, A, Ab, Ab_adj,
            α, β_eff, backend, allocator
        )
    end
    return nothing
end

@noinline function _jordan_process_source!(
        ::Val{dir}, ::Type{TT_xA}, ::Type{TT_acc}, s::Int, O::JordanMPOTensor,
        scalar_edges, tensor_edges, y, x, A, A_p, Ab, Ab_adj,
        accs, acc_written, in_count, α, β_eff, backend, allocator
    ) where {dir, TT_xA, TT_acc}
    cp_src = allocator_checkpoint!(allocator)
    xs = x[s]
    V_Ts = dir === :left ? (codomain(xs) ← domain(A_p)) :
        (codomain(A) ← (space(xs, 2)' ⊗ domain(xs)[1]))
    T_s = TensorOperations.tensoralloc(TT_xA, V_Ts, Val(true), allocator)
    try
        _jordan_contract_xA!(Val(dir), T_s, xs, dir === :left ? A_p : A, backend, allocator)
        _jordan_apply_edges_for_source!(
            Val(dir), TT_acc, s, O, scalar_edges, tensor_edges,
            y, accs, acc_written, in_count, T_s, A, Ab, Ab_adj, α, β_eff, backend, allocator
        )
    finally
        TensorOperations.tensorfree!(T_s, allocator)
        allocator_reset!(allocator, cp_src)
    end
    return nothing
end

# Row/column-factorized Bosonic transfer for `JordanMPOTensor`:
# contracts `x[s] * A` ONCE per active source channel `s`, accumulates multi-edge targets
# into `acc[k]` (via zero-contraction `copy!`/`add!` for `O.scalars` and O(χ² d²) `O.tensors`),
# and contracts `acc[k] * Ab'` ONCE per destination channel `k`.
function _jordan_transfer_bosonic!(
        ::Val{dir},
        y::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        x::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        O::JordanMPOTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 1},
        Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number,
        backend, allocator
    ) where {dir, S}
    if _iszero_scalar(α)
        for k in eachindex(y)
            _scale_or_zero!(y[k], β)
        end
        return y
    end
    n_src, n_dst = dir === :left ? (size(O, 1), size(O, 4)) : (size(O, 4), size(O, 1))
    @boundscheck (length(x) == n_src && length(y) == n_dst) ||
        throw(SpaceMismatch("JordanMPOTensor transfer channel mismatch: x=$(length(x)) vs $n_src, y=$(length(y)) vs $n_dst"))

    if n_dst <= 64
        in_count, tensor_edges, scalar_edges = _jordan_edge_plan_mask(O, Val(dir))
        return _jordan_transfer_bosonic_exec!(
            Val(dir), y, x, O, A, Ab, α, β, backend, allocator,
            n_src, n_dst, in_count, tensor_edges, scalar_edges
        )
    else
        in_count, tensor_edges, scalar_edges = _jordan_edge_plan_adj(O, Val(dir))
        return _jordan_transfer_bosonic_exec!(
            Val(dir), y, x, O, A, Ab, α, β, backend, allocator,
            n_src, n_dst, in_count, tensor_edges, scalar_edges
        )
    end
end

function _jordan_transfer_bosonic_exec!(
        ::Val{dir},
        y::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        x::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        O::JordanMPOTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 1},
        Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number,
        backend, allocator,
        n_src::Int, n_dst::Int,
        in_count::Vector{Int}, tensor_edges, scalar_edges
    ) where {dir, S}
    β_eff = _iszero_scalar(β) ? Zero() : β
    Ab_adj = Ab'

    T_xA = TensorKit.promote_permute(TensorOperations.promote_contract(scalartype(x), scalartype(A)), sectortype(x))
    M_xA = TensorKit.promote_storagetype(T_xA, x, A)
    TT_xA = tensormaptype(S, 2, 2, M_xA)

    T_acc = TensorKit.promote_permute(TensorOperations.promote_contract(T_xA, scalartype(O)), sectortype(x))
    M_acc = TensorKit.similarstoragetype(M_xA, T_acc)
    TT_acc = tensormaptype(S, 2, 2, M_acc)

    cp_all = allocator_checkpoint!(allocator)
    A_p, A_p_alloc = dir === :left ? _prepermute_A_left(A, backend, allocator) : (A, false)
    accs = Vector{Union{Nothing, TT_acc}}(nothing, n_dst)
    acc_written = falses(n_dst)
    try
        for k in 1:n_dst
            if @inbounds(in_count[k]) >= 2
                V_acc = _jordan_acc_space(Val(dir), y[k], A, Ab)
                @inbounds accs[k] = TensorOperations.tensoralloc(TT_acc, V_acc, Val(true), allocator)
            end
        end

        for s in 1:n_src
            _has_active_edges(s, tensor_edges, scalar_edges) || continue
            _jordan_process_source!(
                Val(dir), TT_xA, TT_acc, s, O, scalar_edges, tensor_edges,
                y, x, A, A_p, Ab, Ab_adj, accs, acc_written, in_count,
                α, β_eff, backend, allocator
            )
        end

        for k in 1:n_dst
            cnt = @inbounds in_count[k]
            if cnt == 0
                _scale_or_zero!(y[k], β)
            elseif cnt >= 2
                acc = @inbounds accs[k]
                cp_fin = allocator_checkpoint!(allocator)
                try
                    _jordan_contract_Ab!(Val(dir), y[k], Ab_adj, acc, α, β_eff, backend, allocator)
                finally
                    allocator_reset!(allocator, cp_fin)
                end
            end
        end
    finally
        for k in 1:n_dst
            acc = @inbounds accs[k]
            acc === nothing || TensorOperations.tensorfree!(acc, allocator)
        end
        A_p_alloc && TensorOperations.tensorfree!(A_p, allocator)
        allocator_reset!(allocator, cp_all)
    end
    return y
end

function _jordan_should_use_general_blockwise(y, x, O::JordanMPOTensor, A)::Bool
    mode = Defaults.transfer_blockwise_mode()
    mode === :off && return false
    isempty(nonzero_keys(O.tensors)) && return false
    M = storagetype(y)
    _is_device_storage(M) || return false
    mode === :always && return true
    max_bytes = Int64(0)
    for b in nonzero_values(x)
        nb = Int64(length(b.data)) * Int64(sizeof(scalartype(b)))
        nb > max_bytes && (max_bytes = nb)
    end
    for b in nonzero_values(y)
        nb = Int64(length(b.data)) * Int64(sizeof(scalartype(b)))
        nb > max_bytes && (max_bytes = nb)
    end
    min_bytes = Int64(Defaults.transfer_min_bytes())
    max_bytes < min_bytes && return false
    free_b = _device_free_vram_bytes(M)
    free_i64 = isnothing(free_b) ? nothing : Int64(free_b)
    frac = Defaults.transfer_blockwise_vram_frac()
    d_in = dim(space(A, 2))
    return _choose_auto_blockwise_chunks(max_bytes, free_i64, frac, d_in; min_bytes) > 0
end

function transfer_left!(
        y::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        x::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        O::JordanMPOTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 1}, Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
    is_dev = _is_device_storage(storagetype(y))
    if BraidingStyle(sectortype(S)) isa Bosonic
        if _jordan_should_use_general_blockwise(y, x, O, A)
            return is_dev ?
                _with_reclaim_pins(
                    () -> _jordan_transfer_general!(Val(:left), y, x, O, A, Ab, α, β, backend_eff, allocator),
                    (y, x, O, A, Ab),
                ) :
                _jordan_transfer_general!(Val(:left), y, x, O, A, Ab, α, β, backend_eff, allocator)
        end
        if !is_dev || Defaults.transfer_blockwise_mode() === :off
            return _jordan_transfer_bosonic!(Val(:left), y, x, O, A, Ab, α, β, backend_eff, allocator)
        end
        return _with_reclaim_pins((y, x, O, A, Ab)) do
            try
                return _jordan_transfer_bosonic!(Val(:left), y, x, O, A, Ab, α, β, backend_eff, allocator)
            catch err
                if _is_oom_error(err) && _iszero_scalar(β) && _transfer_oom_reclaim!()
                    return _jordan_transfer_general!(Val(:left), y, x, O, A, Ab, α, β, backend_eff, allocator)
                end
                rethrow()
            end
        end
    else
        return is_dev ?
            _with_reclaim_pins(
                () -> _jordan_transfer_general!(Val(:left), y, x, O, A, Ab, α, β, backend_eff, allocator),
                (y, x, O, A, Ab),
            ) :
            _jordan_transfer_general!(Val(:left), y, x, O, A, Ab, α, β, backend_eff, allocator)
    end
end
function transfer_right!(
        y::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        x::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        O::JordanMPOTensor{<:Any, S},
        A::TensorMap{<:Any, S, 2, 1}, Ab::TensorMap{<:Any, S, 2, 1},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
    is_dev = _is_device_storage(storagetype(y))
    if BraidingStyle(sectortype(S)) isa Bosonic
        if _jordan_should_use_general_blockwise(y, x, O, A)
            return is_dev ?
                _with_reclaim_pins(
                    () -> _jordan_transfer_general!(Val(:right), y, x, O, A, Ab, α, β, backend_eff, allocator),
                    (y, x, O, A, Ab),
                ) :
                _jordan_transfer_general!(Val(:right), y, x, O, A, Ab, α, β, backend_eff, allocator)
        end
        if !is_dev || Defaults.transfer_blockwise_mode() === :off
            return _jordan_transfer_bosonic!(Val(:right), y, x, O, A, Ab, α, β, backend_eff, allocator)
        end
        return _with_reclaim_pins((y, x, O, A, Ab)) do
            try
                return _jordan_transfer_bosonic!(Val(:right), y, x, O, A, Ab, α, β, backend_eff, allocator)
            catch err
                if _is_oom_error(err) && _iszero_scalar(β) && _transfer_oom_reclaim!()
                    return _jordan_transfer_general!(Val(:right), y, x, O, A, Ab, α, β, backend_eff, allocator)
                end
                rethrow()
            end
        end
    else
        return is_dev ?
            _with_reclaim_pins(
                () -> _jordan_transfer_general!(Val(:right), y, x, O, A, Ab, α, β, backend_eff, allocator),
                (y, x, O, A, Ab),
            ) :
            _jordan_transfer_general!(Val(:right), y, x, O, A, Ab, α, β, backend_eff, allocator)
    end
end

# QP Jordan transfers (kicked-bond `A::TensorMap{..., 2, 2}` and propagating `x::BlockTensorMap{..., 2, 2}`)
for (Nx, NA) in ((1, 2), (2, 1))
    @eval function transfer_left!(
            y::BlockTensorMap{<:TensorMap, <:Any, S, 2, 2},
            x::BlockTensorMap{<:TensorMap, <:Any, S, 2, $Nx},
            O::JordanMPOTensor{<:Any, S},
            A::TensorMap{<:Any, S, 2, $NA}, Ab::TensorMap{<:Any, S, 2, 1},
            α::Number, β::Number;
            backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
        ) where {S}
        backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
        return _jordan_transfer_general!(Val(:left), y, x, O, A, Ab, α, β, backend_eff, allocator)
    end
    @eval function transfer_right!(
            y::BlockTensorMap{<:TensorMap, <:Any, S, 2, 2},
            x::BlockTensorMap{<:TensorMap, <:Any, S, 2, $Nx},
            O::JordanMPOTensor{<:Any, S},
            A::TensorMap{<:Any, S, 2, $NA}, Ab::TensorMap{<:Any, S, 2, 1},
            α::Number, β::Number;
            backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
        ) where {S}
        backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, A) : backend
        return _jordan_transfer_general!(Val(:right), y, x, O, A, Ab, α, β, backend_eff, allocator)
    end
end

for (Nx, NA) in ((1, 1), (1, 2), (2, 1))
    @eval function transfer_left(
            x::BlockTensorMap{<:TensorMap, <:Any, S, 2, $Nx},
            O::JordanMPOTensor{<:Any, S},
            A::TensorMap{<:Any, S, 2, $NA}, Ab::TensorMap{<:Any, S, 2, 1};
            backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
        ) where {S}
        y = _alloc_transfer_out(Val(:left), x, O, A, Ab)
        return transfer_left!(y, x, O, A, Ab, One(), Zero(); backend, allocator)
    end
    @eval function transfer_right(
            x::BlockTensorMap{<:TensorMap, <:Any, S, 2, $Nx},
            O::JordanMPOTensor{<:Any, S},
            A::TensorMap{<:Any, S, 2, $NA}, Ab::TensorMap{<:Any, S, 2, 1};
            backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
        ) where {S}
        y = _alloc_transfer_out(Val(:right), x, O, A, Ab)
        return transfer_right!(y, x, O, A, Ab, One(), Zero(); backend, allocator)
    end
end
