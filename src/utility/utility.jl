function _transpose_front(t::AbstractTensorMap; copy::Bool = false)
    return repartition(t, numind(t) - 1, 1; copy)
end
function _transpose_tail(t::AbstractTensorMap; copy::Bool = false) # make TensorMap{S,1,N₁+N₂-1}
    return repartition(t, 1, numind(t) - 1; copy)
end
function _transpose_as(t1::AbstractTensorMap, t2::AbstractTensorMap; copy::Bool = false)
    return repartition(t1, numout(t2), numin(t2); copy)
end

_mul_front(C, A) = mul_front(C, A) # _transpose_front(C * _transpose_tail(A))
_mul_tail(A, C) = mul_tail(A, C) # A * C

@inline _unwrap_backend_target(x::TensorKit.AdjointTensorMap) = parent(x)
@inline _unwrap_backend_target(x) = x

"""
    project_complement!(Y, X; backend = DefaultBackend(), allocator = DefaultAllocator()) -> Y

In-place projection of `Y` onto the orthogonal complement of the range of the left-isometry `X`
(`X' X = I`): `Y ← (I - X X') Y = Y - X (X' Y)`. `Y` is overwritten and returned.

See also [`project_complement_right!`](@ref).
"""
project_complement!(Y, X) = mul!(Y, X, X' * Y, -1, +1)
function project_complement!(
        Y::AbstractTensorMap, X::AbstractTensorMap;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
    )
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, _unwrap_backend_target(Y)) : backend
    W = TensorKit.compose(space(X'), space(Y))
    T = promote_type(scalartype(X), scalartype(Y))
    if allocator isa BufferAllocator && Y isa TensorMap
        cp = allocator_checkpoint!(allocator)
        try
            E = TensorKit.similarstoragetype(TensorKit.storagetype(Y), T)
            tmp = TensorOperations.tensoralloc(tensormaptype(spacetype(Y), numout(W), numin(W), E), W, Val(true), allocator)
            try
                _block_mul!(tmp, X', Y, true, false, backend_eff)
                return _block_mul!(Y, X, tmp, -1, +1, backend_eff)
            finally
                TensorOperations.tensorfree!(tmp, allocator)
            end
        finally
            allocator_reset!(allocator, cp)
        end
    end
    tmp = similar(Y, T, W)
    return with_temp_tensors(tmp; protect = (Y, X), allocator) do
        _block_mul!(tmp, X', Y, true, false, backend_eff)
        return _block_mul!(Y, X, tmp, -1, +1, backend_eff)
    end
end

"""
    project_complement_right!(Y, X; backend = DefaultBackend(), allocator = DefaultAllocator()) -> Y

In-place projection of `Y` onto the orthogonal complement of the co-range of the right-isometry
`X` (`X X' = I`): `Y ← Y (I - X' X) = Y - (Y X') X`. `Y` is overwritten and returned.

See also [`project_complement!`](@ref).
"""
project_complement_right!(Y, X) = mul!(Y, Y * X', X, -1, +1)
function project_complement_right!(
        Y::AbstractTensorMap, X::AbstractTensorMap;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
    )
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, _unwrap_backend_target(Y)) : backend
    W = TensorKit.compose(space(Y), space(X'))
    T = promote_type(scalartype(Y), scalartype(X))
    if allocator isa BufferAllocator && Y isa TensorMap
        cp = allocator_checkpoint!(allocator)
        try
            E = TensorKit.similarstoragetype(TensorKit.storagetype(Y), T)
            tmp = TensorOperations.tensoralloc(tensormaptype(spacetype(Y), numout(W), numin(W), E), W, Val(true), allocator)
            try
                _block_mul!(tmp, Y, X', true, false, backend_eff)
                return _block_mul!(Y, tmp, X, -1, +1, backend_eff)
            finally
                TensorOperations.tensorfree!(tmp, allocator)
            end
        finally
            allocator_reset!(allocator, cp)
        end
    end
    tmp = similar(Y, T, W)
    return with_temp_tensors(tmp; protect = (Y, X), allocator) do
        _block_mul!(tmp, Y, X', true, false, backend_eff)
        return _block_mul!(Y, tmp, X, -1, +1, backend_eff)
    end
end

function _similar_tail(A::AbstractTensorMap)
    cod = _firstspace(A)
    dom = ⊗(dual(_lastspace(A)), dual.(space.(Ref(A), reverse(2:(numind(A) - 1))))...)
    return similar(A, cod ← dom)
end

_firstspace(t::AbstractTensorMap) = space(t, 1)
_lastspace(t::AbstractTensorMap) = space(t, numind(t))

"""
    bond_change(C_old, C_new)

Norm of the change of a bond tensor. If the bond space changed, both tensors are compared on
their common subspace, i.e. after restricting them with `isometry(V, infimum(V_old, V_new))`.
For vectors of bond tensors, such as a column of a multiline MPS, the changes are summed.
"""
@inline function _release_subview!(v, base)
    if v isa SubArray
        p = parent(v)
        p !== base && TensorKit.release_blockview!(p)
    elseif v !== base
        TensorKit.release_blockview!(v)
    end
    return nothing
end

function bond_change(C_old::AbstractTensorMap, C_new::AbstractTensorMap)
    V_old, V_new = _firstspace(C_old), _firstspace(C_new)
    V_old == V_new && return norm(C_new - C_old)
    # the isometry onto a subspace selects the leading rows and columns of every block
    V = infimum(V_old, V_new)
    ϵ² = zero(real(scalartype(C_new)))
    rel_old = TensorKit.blockview_releasable(C_old)
    rel_new = TensorKit.blockview_releasable(C_new)
    for c in sectors(V)
        d = dim(V, c)
        b_old_full = TensorKit.blockview(C_old, c)
        try
            b_new_full = TensorKit.blockview(C_new, c)
            try
                b_old = view(b_old_full, 1:d, 1:d)
                try
                    b_new = view(b_new_full, 1:d, 1:d)
                    try
                        ϵ² += dim(c) * norm(b_new - b_old)^2
                    finally
                        rel_new && _release_subview!(b_new, b_new_full)
                    end
                finally
                    rel_old && _release_subview!(b_old, b_old_full)
                end
            finally
                rel_new && TensorKit.release_blockview!(b_new_full)
            end
        finally
            rel_old && TensorKit.release_blockview!(b_old_full)
        end
    end
    return sqrt(ϵ²)
end
bond_change(C_old::AbstractVector, C_new::AbstractVector) =
    sum(splat(bond_change), zip(C_old, C_new))

"""
    similar_scalartype(T::Type{<:AbstractTensorMap}, S::Type{<:Number})

Tensor map type with the same space type and rank as `T`, but with scalar type `S`.
"""
function similar_scalartype(::Type{T}, ::Type{S}) where {T <: AbstractTensorMap, S <: Number}
    E = TensorKit.similarstoragetype(TensorKit.storagetype(T), S)
    return tensormaptype(spacetype(T), numout(T), numin(T), E)
end

#given a Hamiltonian with unit legs on the side, decompose it using svds to form a "localmpo"
function decompose_localmpo(
        inpmpo::AbstractTensorMap{T, PS, N, N}, trunc = trunctol(; atol = eps(real(T))^(3 / 4))
    ) where {T, PS, N}
    N == 2 && return [inpmpo]

    leftind = (N + 1, 1, 2)
    rightind = (ntuple(x -> x + N + 1, N - 1)..., reverse(ntuple(x -> x + 2, N - 2))...)
    V, C = left_orth!(transpose(inpmpo, (leftind, rightind); copy = true); trunc)

    A = transpose(V, ((2, 3), (1, 4)))
    B = transpose(C, ((1, reverse(ntuple(x -> x + N, N - 2))...), ntuple(x -> x + 1, N - 1)))
    return [A; decompose_localmpo(B)]
end

# given a state with util legs on the side, decompose using svds to form an array of mpstensors
function decompose_localmps(
        state::AbstractTensorMap{T, PS, N, 1}, trunc = trunctol(; atol = eps(real(T))^(3 / 4))
    ) where {T, PS, N}
    N == 2 && return [state]

    leftind = (1, 2)
    rightind = reverse(ntuple(x -> x + 2, N - 1))
    A, C = left_orth!(transpose(state, (leftind, rightind); copy = true); trunc)
    B = _transpose_front(C)
    return [A; decompose_localmps(B)]
end

"""
    add_util_leg(tensor::AbstractTensorMap{T, S, N1, N2}) where {T, S, N1, N2}
        -> AbstractTensorMap{T, S, N1+1, N2+1}

Add trivial one-dimensional utility spaces with trivial sector to the left and right of a
given tensor map, i.e. as the first space of the codomain and the last space of the domain.
"""
function add_util_leg(tensor::AbstractTensorMap{T, S, N1, N2}) where {T, S, N1, N2}
    return insertrightunit(insertleftunit(tensor, 1), numind(tensor) + 1)
end

function union_split(a::AbstractArray)
    T = reduce((a, b) -> Union{a, b}, typeof.(a))
    nA = similar(a, T)
    return copy!(nA, a)
end
union_types(x::Union) = (x.a, union_types(x.b)...)
union_types(x::Type) = (x,)

function _embedders(spaces)
    totalspace = reduce(⊕, spaces)

    maps = [isometry(totalspace, first(spaces))]
    restmap = left_null(first(maps))

    for sp in spaces[2:end]
        cm = isometry(domain(restmap), sp)

        push!(maps, restmap * cm)
        restmap = restmap * left_null(cm)
    end

    return maps
end

#=
map every element in the tensormap to dfun(E)
allows us to create random tensormaps for any storagetype
=#
function fill_data!(a::TensorMap, dfun)
    return _fill_data_storage!(a.data, a, dfun)
end

function _fill_data_storage!(::Any, a::TensorMap, dfun)
    TensorKit._foreachblock(a) do _, (v,)
        map!(x -> dfun(typeof(x)), v, v)
    end

    return a
end
randomize!(a::TensorMap) = fill_data!(a, randn)
function randomize!(a::AbstractBlockTensorMap)
    for t in nonzero_values(a)
        randomize!(t)
    end
    return a
end

_totuple(t) = t isa Tuple ? t : (t isa Symbol ? tuple(t) : Tuple(t))

"""
    tensorexpr(name, ind_out, [ind_in])

Generates expressions for use within [`@tensor`](@extref TensorOperations.@tensor) environments
of the form `name[ind_out...; ind_in]`.
"""
tensorexpr(name, inds) = Expr(:ref, name, _totuple(inds)...)
function tensorexpr(name, indout, indin)
    return Expr(
        :typed_vcat, name, Expr(:row, _totuple(indout)...), Expr(:row, _totuple(indin)...)
    )
end

function check_length(a, b...)
    L = length(a)
    all(==(L), length.(b)) || throw(ArgumentError("lengths must match"))
    return L
end

function fuser(::Type{TorA}, V1, V2) where {TorA}
    return isomorphism(TorA, fuse(V1 ⊗ V2), V1 ⊗ V2)
end

"""
    check_unambiguous_braiding(::Type{Bool}, V::VectorSpace)::Bool
    check_unambiguous_braiding(V::VectorSpace)

Verify that the braiding of a vector space is unambiguous. This is the case if the braiding
is symmetric or if all sectors are trivial. The signature with `Type{Bool}` is used to check
while the signature without is used to throw an error if the braiding is ambiguous.
"""
function check_unambiguous_braiding(::Type{Bool}, V::VectorSpace)
    I = sectortype(V)
    BraidingStyle(I) isa SymmetricBraiding && return true
    return all(isone, sectors(V))
end
function check_unambiguous_braiding(V::VectorSpace)
    return check_unambiguous_braiding(Bool, V) ||
        throw(ArgumentError("cannot unambiguously braid $V"))
end

"""
    matrix_contract(
        A::AbstractTensorMap, B::AbstractTensorMap{T, S, 1, 1}, i::Int,
        α::Number = One(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator();
        transpose::Bool = false
    )

Compute the tensor contraction `α * A * B`, where the (1, 1) - tensor `B` is attached to index `i` of `A`.
Whenever `transpose = true`, this contraction (lazily) uses `transpose(B)` instead.

See also [`matrix_contract!`](@ref).
"""
function matrix_contract(
        A::AbstractTensorMap, B::AbstractTensorMap{<:Any, <:Any, 1, 1}, i::Int,
        α::Number = One(), backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator();
        transpose::Bool = false
    )
    if i <= numout(A)
        cod = ProductSpace(TT.setindex(codomain(A).spaces, space(B, transpose ? 1 : 2), i))
        dom = domain(A)
    else
        cod = codomain(A)
        dom = ProductSpace(TT.setindex(domain(A).spaces, space(B, transpose ? 1 : 2)', i - numout(A)))
    end
    T = TensorOperations.promote_contract(scalartype(A), scalartype(B), scalartype(α))
    C = similar(A, T, cod ← dom)
    return matrix_contract!(C, A, B, i, α, Zero(), backend, allocator; transpose)
end

"""
    matrix_contract!(
        C::AbstractTensorMap, A::AbstractTensorMap, B::AbstractTensorMap{T, S, 1, 1}, i::Int,
        α::Number = One(), β::Number = Zero(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator();
        transpose::Bool = false
    )

Compute the tensor contraction `C ← β * C + α * A * B`, where the (1, 1) - tensor `B` is attached to index `i` of `A`,
and the result is added into `C`. Whenever `transpose = true`, this contraction (lazily) uses `transpose(B)` instead.

See also [`matrix_contract`](@ref).
"""
function matrix_contract!(
        C::AbstractTensorMap, A::AbstractTensorMap, B::AbstractTensorMap{<:Any, <:Any, 1, 1}, i::Int,
        α::Number = One(), β::Number = Zero(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator();
        transpose::Bool = false
    )

    @boundscheck for k in 1:numind(C)
        numin(C) == numin(A) && numout(C) == numout(A) || throw(ArgumentError("Invalid number of dimensions"))
        if k == i
            space(C, k) == space(B, transpose ? 1 : 2) || throw(SpaceMismatch())
            space(A, k) == space(B, transpose ? 2 : 1)' || throw(SpaceMismatch())
        else
            space(C, k) == space(A, k) || throw(SpaceMismatch())
        end
    end

    N, N₁ = numind(C), numout(C)
    pA = (TT.deleteat(ntuple(identity, N), i), (i,))
    pB = transpose ? ((2,), (1,)) : ((1,), (2,))
    pAB = TensorKit._canonicalize(TT.insertafter(ntuple(identity, N - 1), i - 1, (N,)), C)

    rel_B = TensorKit._blockview_releasable(B)
    for ((f₁, f₂), c) in subblocks(C)
        uncoupled_i = i <= N₁ ? f₁.uncoupled[i] : f₂.uncoupled[i - N₁]
        transpose && (uncoupled_i = dual(uncoupled_i))
        if TensorKit.hasblock(B, uncoupled_i)
            a = A[f₁, f₂]
            b_blk = TensorKit._blockview(B, uncoupled_i)
            try
                b = B isa TensorMap ? TensorKit.StridedView(b_blk) : b_blk
                TensorOperations.tensorcontract!(c, a, pA, false, b, pB, false, pAB, α, β, backend, allocator)
            finally
                rel_B && TensorKit._release_blockview!(b_blk)
            end
        else
            scale!(c, β)
        end
    end

    return C
end

function mul_front(
        A::AbstractTensorMap, B::AbstractTensorMap,
        α::Number = One(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    cod = prod(i -> i == 1 ? space(A, 1) : space(B, i), 1:numout(B))
    dom = domain(B)
    T = TensorOperations.promote_contract(scalartype(A), scalartype(B), scalartype(α))
    C = similar(A, T, cod ← dom)
    return mul_front!(C, A, B, α, Zero(), backend, allocator)
end

@inline _blasscalar(x::Number) = x
@inline _blasscalar(::One) = true
@inline _blasscalar(::Zero) = false

@inline _mat_mul!(C, A, B, α, β, backend) = LinearAlgebra.mul!(C, A, B, α, β)

@inline function _is_mat_col_2to1(sz::NTuple{3, Int}, str::NTuple{3, Int})
    return (sz[1] == 1 || str[1] == 1) && (sz[2] == 1 || str[2] == sz[1])
end
@inline function _is_contiguous_2to1(sz::NTuple{3, Int}, str::NTuple{3, Int})
    return _is_mat_col_2to1(sz, str) && (sz[3] == 1 || str[3] == sz[1] * sz[2])
end

function mul_front!(
        C::AbstractTensorMap, A::AbstractTensorMap, B::AbstractTensorMap,
        α::Number = One(), β::Number = Zero(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    (numin(C) == numin(B) && numout(C) == numout(B) && numin(A) == numout(A) == 1) ||
        throw(SpaceMismatch())

    numout(B) == 1 && return mul!(C, A, B, α, β)

    cp = allocator_checkpoint!(allocator)

    rel_A = TensorKit._blockview_releasable(A)
    Bstructure = TensorKit.subblockstructure(space(B))
    is_gemm_candidate = numout(B) == 2 && numin(B) == 1 &&
        A isa TensorMap && B isa TensorMap && C isa TensorMap &&
        scalartype(A) === scalartype(B) === scalartype(C) &&
        !Base.mightalias(C.data, A.data) && !Base.mightalias(C.data, B.data)
    α_blas = _blasscalar(α)
    β_blas = _blasscalar(β)
    pA = ((1,), (2,))
    pB = ((1,), ntuple(i -> i + 1, numind(B) - 1))
    pAB = (ntuple(identity, numout(C)), ntuple(i -> i + numout(C), numin(C)))

    for ((f₁, f₂), c) in subblocks(C)
        # fetch A block
        u = first(f₁.uncoupled)
        if !TensorKit.hasblock(A, u)
            scale!(c, β)
            continue
        end
        a = TensorKit._blockview(A, u)
        try
            if isempty(a)
                scale!(c, β)
                continue
            end

            # fetch B block via token lookup to avoid rebuilding `subblockstructure`
            found, token = TensorKit.gettoken(Bstructure, (f₁, f₂))
            if !found
                scale!(c, β)
                continue
            end
            szB, strB, offB = TensorKit.gettokenvalue(Bstructure, token)

            if is_gemm_candidate && c.op === identity &&
                    _is_contiguous_2to1(szB, strB) && _is_contiguous_2to1(c.size, c.strides)
                m, k = size(a)
                (szB[1] == k && c.size == (m, szB[2], szB[3])) || throw(SpaceMismatch())
                n = szB[2] * szB[3]
                c_mat = reshape(view(c.parent, (c.offset + 1):(c.offset + m * n)), m, n)
                b_mat = reshape(view(B.data, (offB + 1):(offB + k * n)), k, n)
                _mat_mul!(c_mat, a, b_mat, α_blas, β_blas, backend)
            else
                a_view = A isa TensorMap ? TensorKit.StridedView(a) : a
                b = B isa TensorMap ? TensorKit.StridedView(B.data, szB, strB, offB) : B[f₁, f₂]
                tensorcontract!(
                    c,
                    a_view, pA, false,
                    b, pB, false,
                    pAB,
                    α, β, backend, allocator
                )
            end
        finally
            rel_A && TensorKit._release_blockview!(a)
        end
    end
    allocator_reset!(allocator, cp)

    return C
end

function mul_tail(
        A::AbstractTensorMap, B::AbstractTensorMap,
        α::Number = One(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    cod = codomain(A)
    dom = prod(i -> i == 1 ? domain(B)[1] : domain(A)[i], 1:numin(A))
    T = TensorOperations.promote_contract(scalartype(A), scalartype(B), scalartype(α))
    C = similar(A, T, cod ← dom)
    return mul_tail!(C, A, B, α, Zero(), backend, allocator)
end

function mul_tail!(
        C::AbstractTensorMap, A::AbstractTensorMap, B::AbstractTensorMap,
        α::Number = One(), β::Number = Zero(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    (numin(C) == numin(A) && numout(C) == numout(A) && numin(B) == numout(B) == 1) ||
        throw(SpaceMismatch())

    numin(A) == 1 && return mul!(C, A, B, α, β)

    cp = allocator_checkpoint!(allocator)

    N₁, N₂ = numout(A), numin(A)
    N = N₁ + N₂
    pA = (TT.deleteat(ntuple(identity, N), N₁ + 1), (N₁ + 1,))
    pB = ((1,), (2,))
    pAB = (ntuple(identity, N₁), (N, ntuple(i -> i + N₁, N₂ - 1)...))

    Astructure = TensorKit.subblockstructure(space(A))
    rel_B = TensorKit._blockview_releasable(B)
    for ((f₁, f₂), c) in subblocks(C)
        # fetch B block
        u = first(f₂.uncoupled)
        if !TensorKit.hasblock(B, u)
            scale!(c, β)
            continue
        end
        b = TensorKit._blockview(B, u)
        try
            if isempty(b)
                scale!(c, β)
                continue
            end

            # fetch A block via token lookup to avoid rebuilding `subblockstructure`
            found, token = TensorKit.gettoken(Astructure, (f₁, f₂))
            if !found
                scale!(c, β)
                continue
            end
            a = if A isa TensorMap
                szA, strA, offA = TensorKit.gettokenvalue(Astructure, token)
                TensorKit.StridedView(A.data, szA, strA, offA)
            else
                A[f₁, f₂]
            end

            b_view = B isa TensorMap ? TensorKit.StridedView(b) : b
            tensorcontract!(
                c,
                a, pA, false,
                b_view, pB, false,
                pAB,
                α, β, backend, allocator
            )
        finally
            rel_B && TensorKit._release_blockview!(b)
        end
    end

    allocator_reset!(allocator, cp)
    return C
end

@inline fuse_legs(x::TensorMap, N₁::Int, N₂::Int) = fuse_legs(x, Val(N₁), Val(N₂))
function fuse_legs(x::TensorMap, ::Val{N₁}, ::Val{N₂}) where {N₁, N₂}
    ((0 <= N₁ <= numout(x)) && (0 <= N₂ <= numin(x))) ||
        throw(ArgumentError("invalid fusing scheme: ($N₁, $N₂) for $(typeof(x))"))
    init = one(spacetype(x))

    cod = if N₁ > 1
        cod_spaces = codomain(x).spaces
        fuse(prod(TT.getindices(cod_spaces, ntuple(identity, N₁)))) ⊗
            prod(TT.getindices(cod_spaces, ntuple(i -> i + N₁, numout(x) - N₁)); init)
    else
        codomain(x)
    end

    dom = if N₂ > 1
        dom_spaces = domain(x).spaces
        dom = fuse(prod(TT.getindices(dom_spaces, ntuple(identity, N₂)); init)) ⊗
            prod(TT.getindices(domain(x).spaces, ntuple(i -> i + N₂, numin(x) - N₂)); init)
    else
        domain(x)
    end

    return TensorMap{scalartype(x), spacetype(x), length(cod), length(dom), typeof(x.data)}(
        x.data, cod ← dom
    )
end

"""
    _wait_all_rethrow_first(tasks; first_err = nothing) -> Nothing

Wait for every `Task` in `tasks` to finish before throwing the first exception encountered
in `tasks` iteration order (with `first_err` taking precedence if already non-`nothing`),
preserving `TaskFailedException` semantics from `wait`. Prevents early unwind while
sibling worker tasks still access shared scratch or output buffers.
"""
function _wait_all_rethrow_first(tasks; first_err = nothing)::Nothing
    @nospecialize first_err
    err1 = first_err
    self = current_task()
    for t in tasks
        while true
            try
                wait(t)
                break
            catch err
                t === self && rethrow()
                err1 === nothing && (err1 = err)
                istaskdone(t) && break
            end
        end
    end
    err1 === nothing || throw(err1)
    return nothing
end
