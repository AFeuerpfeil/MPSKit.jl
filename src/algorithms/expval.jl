"""
    expectation_value(ψ, O, [environments]) -> val
    expectation_value(ψ, inds => O) -> val
    expectation_value(ψ, (mpo, site => O), [environments]) -> val

Compute the expectation value of an operator `O` on a state `ψ`, normalized by `⟨ψ|ψ⟩`.
Optionally, it is possible to make the computations more efficient by also passing in
previously calculated `environments`.

In general, the operator `O` may consist of an arbitrary MPO `O <: AbstractMPO` that acts
on all sites, a local operator `O = inds => operator` acting on a subset of sites, or a local MPO tensor
acting on a site within a network whose environment is determined by another MPO `mpo`.
In the second case, `inds` is a tuple of indices that specify the sites on which the operator
acts, while the operator is either a `AbstractTensorMap` or a `FiniteMPO`. In the latter case,
the operator is a `AbstractTensorMap` that acts on the physical space of a single site.

# Arguments

- `ψ::AbstractMPS`: the state on which to compute the expectation value
- `O::Union{AbstractMPO, Pair, AbstractTensorMap}`: the operator to compute the expectation value of.
    This can either be an `AbstractMPO`, a pair of indices and local operator, or a local MPO tensor
    represented as a `AbstractTensorMap`.
- `environments::AbstractMPSEnvironments`: the environments to use for the calculation. If not given, they will be calculated.
    Depending on the type of `O`, these will be the environments of the operator `O` or the MPO `mpo`.

# Returns

- `val::Number`: the (normalized) expectation value `⟨ψ|O|ψ⟩ / ⟨ψ|ψ⟩`.

!!! note "Finite Hamiltonians without environments"
    For a [`FiniteMPS`](@ref) and a `FiniteMPOHamiltonian`, or a `LinearCombination` or `LazySum`
    thereof, leaving out `environments` is also lighter on memory: only the environment that is
    currently needed is kept, instead of those at all sites. This case accepts the keywords
    `backend` and `allocator` for the tensor contractions of a single `FiniteMPOHamiltonian`.

!!! note "Infinite operators"
    For an infinite state and an infinite operator (e.g. an `InfiniteMPOHamiltonian`), the
    return value is the total over one unit cell; divide by `length(ψ)` to obtain a
    per-site value.

!!! note "Multiline operators"
    There is no method for a `MultilineMPS` `ψ` with a `MultilineMPO` `O`; use
    [`leading_eigenvalue`](@ref) instead.

    The lines of `ψ` are not independent states. Line `i + 1` is the boundary obtained by
    applying row `i` of `O` to line `i`, i.e. `O[i] * ψ[i] ∝ ψ[i + 1]`. Contracting row `i`
    therefore gives `⟨ψ[i + 1]|O[i]|ψ[i]⟩`, with a different state as bra and ket. This
    number is a factor of the eigenvalue of the transfer operator, not an expectation value
    `⟨ϕ|O|ϕ⟩` of any state `ϕ`.

    An expectation value in a two-dimensional network needs the boundaries on both sides
    of the operator: the fixed point from above, and a second [`leading_boundary`](@ref) run
    for the fixed point from below, contracted together through mixed environments.
    This is not implemented.

    For a single-line `InfiniteMPS` and `InfiniteMPO`, bra and ket are the same state.
    The eigenvalue and the expectation value then coincide, which is why this method
    returns the dominant eigenvalue for that pair.

# Examples

```jldoctest
julia> ψ = FiniteMPS(ones(Float64, (ℂ^2)^4));

julia> S_x = TensorMap(Float64[0 1; 1 0], ℂ^2, ℂ^2);

julia> round(expectation_value(ψ, 2 => S_x))
1.0

julia> round(expectation_value(ψ, (2, 3) => S_x ⊗ S_x))
1.0
```
"""
function expectation_value end

# Local operators
# ---------------
function expectation_value(ψ::AbstractMPS, (inds, O)::Pair)
    @boundscheck foreach(Base.Fix1(Base.checkbounds, ψ), inds)

    # special cases that can be handled more efficiently
    if length(inds) == 1
        return local_expectation_value1(ψ, inds[1], O)
    elseif length(inds) == 2 && eltype(inds) <: Integer && inds[1] + 1 == inds[2]
        return local_expectation_value2(ψ, inds[1], O)
    end

    # generic case: convert to MPO and write as Vl * T^N * Vr
    sites, local_mpo = instantiate_operator(ψ, inds => O)

    # left side
    Vl = insertrightunit(l_LL(ψ, sites[1]), 1; dual = true)

    # middle
    allocator = default_allocator(ψ, SerialScheduler())
    M = try
        foldl(zip(sites, local_mpo); init = Vl) do v, (site, o)
            if o isa Number
                return scale!(v * TransferMatrix(ψ.AL[site], ψ.AL[site]; allocator), o)
            else
                return v * TransferMatrix(ψ.AL[site], o, ψ.AL[site]; allocator)
            end
        end
    finally
        _release_allocator!(allocator)
    end

    # right side
    E = @plansor removeunit(M, 2)[1; 2] * ψ.C[sites[end]][2; 3] * conj(ψ.C[sites[end]][1; 3])
    return _normalize_expval(E, ψ)
end

function local_expectation_value1(ψ::AbstractMPS, site, O)
    E = contract_mpo_expval1(ψ.AC[site], O, ψ.AC[site])
    return _normalize_expval(E, ψ)
end
function local_expectation_value2(ψ::AbstractMPS, site, O)
    AC = ψ.AC[site]
    AR = ψ.AR[site + 1]
    E = contract_mpo_expval2(AC, AR, O, AC, AR)
    return _normalize_expval(E, ψ)
end

# MPOHamiltonian
# --------------
function contract_mpo_expval(
        AC::TensorMap{<:Any, S, 2, 1}, GL::TensorMap{<:Any, S, 2, 1},
        O::BraidingTensor{<:Any, S}, GR::TensorMap{<:Any, S, 2, 1},
        ACbar::TensorMap{<:Any, S, 2, 1} = AC;
        backend::AbstractBackend = Defaults.backend(), allocator = DefaultAllocator(),
    ) where {S}
    (
        space(O, 1) == space(GL, 2)' && space(O, 2) == space(ACbar, 2) &&
            space(O, 3)' == space(AC, 2) && space(O, 4)' == space(GR, 2)
    ) || throw(SpaceMismatch("Incompatible spaces for braiding contract_mpo_expval: $(space(O))"))
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, AC) : backend
    val = if BraidingStyle(sectortype(S)) isa Bosonic
        @tensor backend = backend_eff allocator = allocator GL[1 2; 3] * AC[3 4; 5] * GR[5 2; 6] * conj(ACbar[1 4; 6])
    elseif !O.adjoint
        @plansor backend = backend_eff allocator = allocator GL[1 2; 3] * AC[3 7; 5] * τ[2 4; 7 8] * GR[5 8; 6] * conj(ACbar[1 4; 6])
    else
        @plansor backend = backend_eff allocator = allocator GL[1 2; 3] * AC[3 7; 5] * τ'[2 4; 7 8] * GR[5 8; 6] * conj(ACbar[1 4; 6])
    end
    T = TensorOperations.promote_contract(scalartype(AC), scalartype(GL), scalartype(O), scalartype(GR), scalartype(ACbar))
    return convert(T, val)
end

@noinline function _contract_expval_gr!(dst, src, GRk, α, β, backend, allocator)
    return TensorOperations.tensorcontract!(
        dst, src, ((1, 3), (4, 2)), false, GRk, ((1, 2), (3,)), false, ((1, 2), (3,)),
        α, β, backend, allocator
    )
end

function _expval_apply_scalar_edge!(out, accs, acc_written, in_count, k::Int, c, T_s, GR, backend_eff, allocator)
    if @inbounds(in_count[k]) == 1
        _contract_expval_gr!(out, T_s, GR[k], c, One(), backend_eff, allocator)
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

function _expval_apply_tensor_edge!(
        ::Type{TT_acc}, out, accs, acc_written, in_count, k::Int, o, T_s, AC, ACbar, GR, backend_eff, allocator
    ) where {TT_acc}
    if @inbounds(in_count[k]) == 1
        V_tmp = (space(ACbar, 1) ⊗ space(GR[k], 2)') ← (space(ACbar, 2)' ⊗ right_virtualspace(AC))
        tmp = TensorOperations.tensoralloc(TT_acc, V_tmp, Val(true), allocator)
        try
            _jordan_contract_op!(Val(:left), tmp, T_s, o, Zero(), backend_eff, allocator)
            _contract_expval_gr!(out, tmp, GR[k], One(), One(), backend_eff, allocator)
        finally
            TensorOperations.tensorfree!(tmp, allocator)
        end
    else
        acc = @inbounds accs[k]
        β_acc = @inbounds acc_written[k] ? One() : Zero()
        _jordan_contract_op!(Val(:left), acc, T_s, o, β_acc, backend_eff, allocator)
        @inbounds acc_written[k] = true
    end
    return nothing
end

function _expval_apply_edges_for_source!(
        ::Type{TT_acc}, s::Int, O::JordanMPOTensor,
        scalar_edges::Vector{UInt64}, tensor_edges::Vector{UInt64},
        out, accs, acc_written, in_count, T_s, AC, ACbar, GR, backend_eff, allocator
    ) where {TT_acc}
    m = @inbounds scalar_edges[s]
    while m != 0
        k = trailing_zeros(m) + 1
        m &= m - UInt64(1)
        K = CartesianIndex(s, 1, 1, k)
        _expval_apply_scalar_edge!(out, accs, acc_written, in_count, k, O.scalars[K], T_s, GR, backend_eff, allocator)
    end
    m = @inbounds tensor_edges[s]
    while m != 0
        k = trailing_zeros(m) + 1
        m &= m - UInt64(1)
        I = CartesianIndex(s, 1, 1, k)
        _expval_apply_tensor_edge!(TT_acc, out, accs, acc_written, in_count, k, O.tensors[I], T_s, AC, ACbar, GR, backend_eff, allocator)
    end
    return nothing
end

function _expval_apply_edges_for_source!(
        ::Type{TT_acc}, s::Int, ::JordanMPOTensor,
        scalar_edges::Vector{<:Vector}, tensor_edges::Vector{<:Vector},
        out, accs, acc_written, in_count, T_s, AC, ACbar, GR, backend_eff, allocator
    ) where {TT_acc}
    for (k, c) in @inbounds scalar_edges[s]
        _expval_apply_scalar_edge!(out, accs, acc_written, in_count, k, c, T_s, GR, backend_eff, allocator)
    end
    for (k, o) in @inbounds tensor_edges[s]
        _expval_apply_tensor_edge!(TT_acc, out, accs, acc_written, in_count, k, o, T_s, AC, ACbar, GR, backend_eff, allocator)
    end
    return nothing
end

@noinline function _expval_process_source!(
        ::Type{TT_xA}, ::Type{TT_acc}, s::Int, O::JordanMPOTensor,
        scalar_edges, tensor_edges, out, GL, AC, A_p, ACbar, GR,
        accs, acc_written, in_count, backend_eff, allocator
    ) where {TT_xA, TT_acc}
    cp_src = allocator_checkpoint!(allocator)
    GLs = GL[s]
    T_s = TensorOperations.tensoralloc(TT_xA, codomain(GLs) ← domain(A_p), Val(true), allocator)
    try
        _jordan_contract_xA!(Val(:left), T_s, GLs, A_p, backend_eff, allocator)
        _expval_apply_edges_for_source!(
            TT_acc, s, O, scalar_edges, tensor_edges,
            out, accs, acc_written, in_count, T_s, AC, ACbar, GR, backend_eff, allocator
        )
    finally
        TensorOperations.tensorfree!(T_s, allocator)
        allocator_reset!(allocator, cp_src)
    end
    return nothing
end

function contract_mpo_expval(
        AC::TensorMap{<:Any, S, 2, 1},
        GL::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        O::JordanMPOTensor{<:Any, S},
        GR::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        ACbar::TensorMap{<:Any, S, 2, 1} = AC;
        backend::AbstractBackend = Defaults.backend(), allocator = DefaultAllocator(),
    ) where {S}
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, AC) : backend
    T_res = TensorOperations.promote_contract(
        scalartype(AC), scalartype(GL), scalartype(O), scalartype(GR), scalartype(ACbar)
    )
    if !(BraidingStyle(sectortype(S)) isa Bosonic)
        val = zero(T_res)
        for (I, o) in nonzero_pairs(O.tensors)
            val += contract_mpo_expval(AC, GL[I[1]], o, GR[I[4]], ACbar; backend = backend_eff, allocator)
        end
        for (K, c) in O.scalars
            iszero(c) && continue
            o = similar_braidingtensor(O, eachspace(O)[K])
            val += c * contract_mpo_expval(AC, GL[K[1]], o, GR[K[4]], ACbar; backend = backend_eff, allocator)
        end
        return convert(T_res, val)
    end

    n_src, n_dst = size(O, 1), size(O, 4)
    if n_dst <= 64
        in_count, tensor_edges, scalar_edges = _jordan_edge_plan_mask(O, Val(:left))
        return _contract_mpo_expval_bosonic(
            AC, GL, O, GR, ACbar, T_res, backend_eff, allocator,
            n_src, n_dst, in_count, tensor_edges, scalar_edges
        )
    else
        in_count, tensor_edges, scalar_edges = _jordan_edge_plan_adj(O, Val(:left))
        return _contract_mpo_expval_bosonic(
            AC, GL, O, GR, ACbar, T_res, backend_eff, allocator,
            n_src, n_dst, in_count, tensor_edges, scalar_edges
        )
    end
end

function _contract_mpo_expval_bosonic(
        AC::TensorMap{<:Any, S, 2, 1},
        GL::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        O::JordanMPOTensor{<:Any, S},
        GR::BlockTensorMap{<:TensorMap, <:Any, S, 2, 1},
        ACbar::TensorMap{<:Any, S, 2, 1},
        ::Type{T_res},
        backend_eff, allocator,
        n_src::Int, n_dst::Int,
        in_count::Vector{Int}, tensor_edges, scalar_edges
    ) where {S, T_res}
    all(iszero, in_count) && return zero(T_res)

    T_xA = TensorKit.promote_permute(TensorOperations.promote_contract(scalartype(GL), scalartype(AC)), sectortype(AC))
    M_xA = TensorKit.promote_storagetype(T_xA, GL, AC)
    TT_xA = tensormaptype(S, 2, 2, M_xA)

    T_acc = TensorKit.promote_permute(TensorOperations.promote_contract(T_xA, scalartype(O)), sectortype(AC))
    M_acc = TensorKit.similarstoragetype(M_xA, T_acc)
    TT_acc = tensormaptype(S, 2, 2, M_acc)

    T_out = TensorKit.promote_permute(TensorOperations.promote_contract(T_acc, scalartype(GR)), sectortype(AC))
    M_out = TensorKit.similarstoragetype(M_xA, T_out)
    TT_out = tensormaptype(S, 2, 1, M_out)

    cp_all = allocator_checkpoint!(allocator)
    A_p, A_p_alloc = _prepermute_A_left(AC, backend_eff, allocator)
    accs = Vector{Union{Nothing, TT_acc}}(nothing, n_dst)
    acc_written = falses(n_dst)
    out = TensorOperations.tensoralloc(TT_out, space(ACbar), Val(true), allocator)
    zerovector!(out)
    val = zero(T_res)
    try
        for k in 1:n_dst
            if @inbounds(in_count[k]) >= 2
                V_acc = (space(ACbar, 1) ⊗ space(GR[k], 2)') ← (space(ACbar, 2)' ⊗ right_virtualspace(AC))
                @inbounds accs[k] = TensorOperations.tensoralloc(TT_acc, V_acc, Val(true), allocator)
            end
        end

        for s in 1:n_src
            _has_active_edges(s, tensor_edges, scalar_edges) || continue
            _expval_process_source!(
                TT_xA, TT_acc, s, O, scalar_edges, tensor_edges,
                out, GL, AC, A_p, ACbar, GR, accs, acc_written, in_count,
                backend_eff, allocator
            )
        end

        for k in 1:n_dst
            if @inbounds(in_count[k]) >= 2
                acc = @inbounds accs[k]
                cp_fin = allocator_checkpoint!(allocator)
                try
                    _contract_expval_gr!(out, acc, GR[k], One(), One(), backend_eff, allocator)
                finally
                    allocator_reset!(allocator, cp_fin)
                end
            end
        end

        val = convert(T_res, _is_device_tensor(AC) ? _inner_tensor(ACbar, out) : dot(ACbar, out))
    finally
        for k in 1:n_dst
            acc = @inbounds accs[k]
            acc === nothing || TensorOperations.tensorfree!(acc, allocator)
        end
        TensorOperations.tensorfree!(out, allocator)
        A_p_alloc && TensorOperations.tensorfree!(A_p, allocator)
        allocator_reset!(allocator, cp_all)
    end
    return val
end

function contract_mpo_expval(
        AC::MPSTensor, GL::MPSTensor, O::MPOTensor, GR::MPSTensor, ACbar::MPSTensor = AC;
        backend::AbstractBackend = Defaults.backend(), allocator = DefaultAllocator(),
    )
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, AC) : backend
    if _is_device_tensor(AC) && _is_device_tensor(ACbar)
        @plansor backend = backend_eff allocator = allocator begin
            tmp[-1 -2; -3] ≔ GL[-1 2; 3] * AC[3 7; 5] * GR[5 8; -3] * O[2 -2; 7 8]
        end
        tmp_t = tmp isa AbstractBlockTensorMap ? only(tmp) : tmp
        return with_temp_tensors(tmp; protect = (AC, GL, O, GR, ACbar)) do
            _inner_tensor(ACbar, tmp_t)
        end
    end
    return @plansor backend = backend_eff allocator = allocator GL[1 2; 3] * AC[3 7; 5] * GR[5 8; 6] * O[2 4; 7 8] * conj(ACbar[1 4; 6])
end
# generic fallback
function contract_mpo_expval(
        AC, GL, O, GR, ACbar = AC;
        backend::AbstractBackend = Defaults.backend(), allocator = DefaultAllocator(),
    )
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, AC) : backend
    return dot(ACbar, MPO_AC_Hamiltonian(GL, O, GR, backend_eff, allocator) * AC)
end

function contract_mpo_expval1(AC::MPSTensor, O::AbstractTensorMap, ACbar::MPSTensor = AC)
    numin(O) == numout(O) == 1 || throw(ArgumentError("O is not a single-site operator"))
    return @plansor conj(ACbar[2 3; 4]) * O[3; 1] * AC[2 1; 4]
end
function contract_mpo_expval1(
        AC::GenericMPSTensor{S, 3}, O::AbstractTensorMap{<:Any, S},
        ACbar::GenericMPSTensor{S, 3} = AC
    ) where {S}
    numin(O) == numout(O) == 1 || throw(ArgumentError("O is not a single-site operator"))
    return @plansor conj(ACbar[2 3 4; 5]) * O[3; 1] * AC[2 1 4; 5]
end

function contract_mpo_expval2(
        A1::MPSTensor, A2::MPSTensor, O::AbstractTensorMap,
        A1bar::MPSTensor = A1, A2bar::MPSTensor = A2
    )
    numin(O) == numout(O) == 2 || throw(ArgumentError("O is not a two-site operator"))
    return @plansor conj(A1bar[4 5; 6]) * conj(A2bar[6 7; 8]) * O[5 7; 2 3] * A1[4 2; 1] *
        A2[1 3; 8]
end
# the ancilla braid needs to be inverted due to handedness of converting MPO to MPS
function contract_mpo_expval2(
        A1::GenericMPSTensor{S, 3}, A2::GenericMPSTensor{S, 3},
        O::AbstractTensorMap{<:Any, S},
        A1bar::GenericMPSTensor{S, 3} = A1, A2bar::GenericMPSTensor{S, 3} = A2
    ) where {S}
    numin(O) == numout(O) == 2 || throw(ArgumentError("O is not a two-site operator"))
    return @plansor conj(A1bar[8 3 4; 11]) * conj(A2bar[11 12 13; 14]) * τ'[9 6; 1 2] *
        τ[3 4; 9 10] * A1[8 1 2; 5] * A2[5 7 13; 14] * O[10 12; 6 7]
end

function expectation_value(
        ψ::FiniteMPS, H::FiniteMPOHamiltonian, envs::AbstractMPSEnvironments
    )
    return _normalize_expval(dot(ψ, H, ψ, envs), ψ)
end
function expectation_value(
        ψ::FiniteMPS, H::FiniteMPOHamiltonian;
        backend::AbstractBackend = Defaults.backend(),
        allocator = nothing
    )
    own_alloc = allocator === nothing
    alloc = own_alloc ? default_allocator(ψ, SerialScheduler()) : allocator
    E = try
        _streaming_expval(ψ, H; backend, allocator = alloc)
    finally
        own_alloc && _release_allocator!(alloc)
    end
    return _normalize_expval(E, ψ)
end

# `⟨ψ|H|ψ⟩`, contracted at the first site, as `dot` does with freshly constructed environments.
# The right environments are only needed one after the other, so none of them are stored.
function _streaming_expval(ψ::FiniteMPS, H::FiniteMPOHamiltonian; backend, allocator)
    AC = ψ.AC[1] # first, as this moves the gauge center all the way to the left
    GR0 = finite_rightstart(ψ, H, ψ)
    GR = GR0
    is_dev = _is_device_tensor(GR)
    owned = false
    try
        for site in length(ψ):-1:2
            AR = ψ.AR[site]
            GR_next = TransferMatrix(AR, H[site], AR; backend, allocator) * GR
            old = GR
            was_owned = owned
            GR = GR_next
            owned = is_dev && !_may_alias_conservative(GR0, GR)
            if is_dev && was_owned && !_may_alias_conservative(GR, old) &&
                    !_may_alias_conservative(GR0, old)
                _free_non_aliasing_gpu_tensor!(old, GR, GR0)
            end
        end
        return contract_mpo_expval(AC, finite_leftstart(ψ, H, ψ), H[1], GR, AC; backend, allocator)
    finally
        if is_dev && owned && !_may_alias_conservative(GR0, GR)
            _free_non_aliasing_gpu_tensor!(GR, GR0)
        end
    end
end

function expectation_value(
        ψ::WindowMPS, H::WindowMPOHamiltonian,
        envs::AbstractMPSEnvironments = environments(ψ, H; storage = MemoryStorage())
    )
    return _normalize_expval(dot(ψ, H, ψ, envs), ψ)
end

function expectation_value(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian,
        envs::AbstractMPSEnvironments = environments(ψ, H, ψ; storage = MemoryStorage())
    )
    T = TensorOperations.promote_contract(scalartype(ψ), scalartype(H))
    s = zero(T)
    st = environment_storage(envs)
    for site in 1:length(ψ)
        s += contract_mpo_expval(
            ψ.AC[site], getslot(st, envs.GLs, site, ψ), H[site][:, 1, 1, end],
            getslot(st, envs.GRs, site, ψ)[end]
        )::T
    end
    return s
end

# MPO tensor
#-----------
function expectation_value(
        ψ::InfiniteMPS, mpo_pair::Tuple{InfiniteMPO, Pair{Int, <:MPOTensor}},
        envs::AbstractMPSEnvironments = environments(ψ, first(mpo_pair), ψ; storage = MemoryStorage())
    )
    O_mpo, (site, O) = mpo_pair
    st = environment_storage(envs)
    return contract_mpo_expval(
        ψ.AC[site], getslot(st, envs.GLs, site, ψ), O, getslot(st, envs.GRs, site, ψ)
    ) /
        expectation_value(ψ, O_mpo, envs)
end

# DenseMPO
# --------
function expectation_value(ψ::FiniteMPS, mpo::FiniteMPO)
    return _normalize_expval(dot(ψ, mpo, ψ), ψ)
end
function expectation_value(ψ::FiniteQP, mpo::FiniteMPO)
    return expectation_value(convert(FiniteMPS, ψ), mpo)
end
function expectation_value(ψ::InfiniteMPS, mpo::InfiniteMPO, envs...)
    return leading_eigenvalue(ψ, mpo, envs...)
end
# fallback
function expectation_value(ψ::AbstractMPS, mpo::AbstractMPO, envs...)
    return _normalize_expval(dot(ψ, mpo, ψ), ψ)
end

# Dominant eigenvalues
# --------------------
"""
    leading_eigenvalue(ψ, O, [environments]) -> λ

Eigenvalue of the transfer operator `O` for the boundary MPS `ψ`, accumulated over one unit
cell of the network. See the manual at [One fixed point, many lines](@ref) on how to
interpret the role of the lines in a `MultilineMPS` and how the eigenvalue is
accumulated over them.

# Arguments

- `ψ::Union{InfiniteMPS, MultilineMPS}`: the boundary MPS
- `O::Union{InfiniteMPO, MultilineMPO}`: the transfer operator
- `environments`: the environments to use, calculated if not given

# Returns

- `λ::Number`: the eigenvalue for one unit cell. Complex in general, since a transfer
    operator need not be Hermitian.

!!! note "This is not an expectation value"
    For a [`MultilineMPO`](@ref) with more than one row this is not an overlap. The
    contraction pairs row `i` of the operator with line `i` of `ψ` as the ket and line
    `i + 1` as the bra, so no `⟨ϕ|O|ϕ⟩` is computed anywhere.
    A genuine expectation value of a two-dimensional operator additionally requires the
    fixed point on the other side of the network, which is a separate
    [`leading_boundary`](@ref) run, contracted through mixed environments.

    For a single line the bra and the ket coincide and the two notions agree, which is why
    [`expectation_value`](@ref) forwards here for `InfiniteMPS`/`InfiniteMPO`.

# See also

[`leading_boundary`](@ref), [`expectation_value`](@ref)
"""
function leading_eigenvalue(ψ::InfiniteMPS, O::InfiniteMPO)
    return leading_eigenvalue(convert(MultilineMPS, ψ), convert(MultilineMPO, O))
end
function leading_eigenvalue(ψ::InfiniteMPS, O::InfiniteMPO, envs::AbstractMPSEnvironments)
    return leading_eigenvalue(
        convert(MultilineMPS, ψ), convert(MultilineMPO, O), convert(MultilineEnvironments, envs)
    )
end
function leading_eigenvalue(
        ψ::InfiniteMultilineMPS, O::InfiniteMultilineMPO,
        envs::MultilineEnvironments = environments(ψ, O, ψ; storage = MemoryStorage())
    )
    #TODO: a true overlap needs the top and bottom fixed points with mixed environments
    return prod(product(1:length(ψ), 1:width(ψ))) do (i, j)
        st = environment_storage(envs[i])
        GL = getslot(st, envs[i].GLs, j, ψ.AC[i, j])
        GR = getslot(st, envs[i].GRs, j, ψ.AC[i, j])
        return contract_mpo_expval(ψ.AC[i, j], GL, O[i, j], GR, ψ.AC[i + 1, j])
    end
end

# Lazy operators
# --------------
function expectation_value(ψ, op::UntimedOperator, args...)
    return op.f * expectation_value(ψ, op.op, args...)
end

function expectation_value(ψ, ops::LazySum)
    return sum(op -> expectation_value(ψ, op), ops.ops)
end
function expectation_value(ψ, ops::LazySum, envs::MultipleEnvironments)
    return sum(((op, env),) -> expectation_value(ψ, op, env), zip(ops.ops, envs))
end

# for now we also have LinearCombination
# the summands of a finite state are evaluated one by one, without keeping their environments
function expectation_value(ψ::FiniteMPS, H::LinearCombination)
    return sum(((c, op),) -> c * expectation_value(ψ, op), zip(H.coeffs, H.opps))
end
function expectation_value(ψ, H::LinearCombination, envs::LazyLincoCache = environments(ψ, H; storage = MemoryStorage()))
    return sum(
        ((c, op, env),) -> c * expectation_value(ψ, op, env),
        zip(H.coeffs, H.opps, envs.envs)
    )
end

# ProjectionOperator
# ------------------
function expectation_value(
        ψ::FiniteMPS, O::ProjectionOperator,
        envs::FiniteEnvironments = environments(ψ, O, ψ; storage = MemoryStorage())
    )
    ens = zeros(scalartype(ψ), length(ψ))
    for i in 1:length(ψ)
        ens[i] = dot(ψ.AC[i], AC_projection(i, ψ, O, ψ, envs))
    end
    return _normalize_expval(sum(ens) / length(ψ), ψ)
end

# Density matrices
# ----------------
function expectation_value(ρ::FiniteMPO, args...)
    return expectation_value(convert(FiniteMPS, ρ), args...)
end
function expectation_value(ρ::InfiniteMPO, args...)
    return expectation_value(convert(InfiniteMPS, ρ), args...)
end
