"""
$(TYPEDEF)

An algorithm that uses truncated SVD to change the bond dimension of a state or operator.
This is achieved by a sweeping algorithm that locally performs (optimal) truncations in a gauged basis.

# Fields

$(TYPEDFIELDS)

# Truncation scale

For an `MPO` the norm is gauged out and spread evenly over the sites, so every truncated bond sees the same reference scale `‖O‖^(2/length(mpo))`.
An `MPOHamiltonian` is instead truncated in the Jordan basis with the identity level projected out, where the singular values carry the scale of the interactions crossing that bond.

# See also

Used as the `algorithm` argument of [`changebonds`](@ref) and [`changebonds!`](@ref).

# References

* [Parker et al. Phys. Rev. B 102 (2020)](@cite parker2020)
"""
@kwdef struct SvdCut{S} <: Algorithm
    "algorithm used for the singular value decomposition"
    alg_svd::S = Defaults.alg_svd()

    "algorithm used for [truncation](@extref MatrixAlgebraKit.TruncationStrategy) of the gauge tensors"
    trunc::TruncationStrategy
end

function changebonds(ψ::AbstractFiniteMPS, alg::SvdCut; kwargs...)
    return changebonds!(copy(ψ), alg; kwargs...)
end
function _changebonds_svdcut!(ψ::AbstractFiniteMPS, alg::SvdCut, envs; normalize::Bool = true)
    ctx = _finite_sweep_free_ctx(ψ, envs)
    cs_vec = _mutable_state_slots(ψ)[4]
    for i in (length(ψ) - 1):-1:1
        old_C = ψ.C[i]
        U, S, Vᴴ = svd_trunc(old_C; trunc = alg.trunc, alg = _resolve_svd_alg(alg.alg_svd, old_C, alg.trunc))
        old_AL = ψ.AL[i]
        AL′ = old_AL * U
        old_AR = ψ.AR[i + 1]
        ar_tail = _transpose_tail(old_AR)
        prod_ar = Vᴴ * ar_tail
        AR′ = _transpose_front(prod_ar)
        ψ.AC[i] = (AL′, S)
        ψ.AC[i + 1] = (S, AR′)
        if ctx !== nothing
            if !ctx.nonlocal
                _free_temps_gpu_local!(
                    (U, Vᴴ, S, ar_tail, prod_ar, old_C, old_AL, old_AR),
                    ctx.seen, ctx.fixed_ids, (), ctx.mutable_arrays, i - 2, i + 3,
                )
            else
                _free_temps_gpu_local!(
                    (U, Vᴴ, S, prod_ar),
                    ctx.seen, ctx.fixed_ids, (AL′, cs_vec[i + 1], AR′),
                )
            end
        end
    end
    return normalize ? normalize!(ψ) : ψ
end
changebonds!(ψ::AbstractFiniteMPS, alg::SvdCut; normalize::Bool = true) =
    _changebonds_svdcut!(ψ, alg, nothing; normalize)

# finite environments notice by themselves which tensors were replaced, and recalculate what
# depends on those when queried
changebonds!(ψ::AbstractFiniteMPS, H, alg::SvdCut, envs; normalize::Bool = true) =
    _changebonds_svdcut!(ψ, alg, envs; normalize), envs

_changebonds_uses_envs(::SvdCut) = false

changebonds(mpo::FiniteMPO, alg::SvdCut) = changebonds!(copy(mpo), alg)
function changebonds!(mpo::FiniteMPO, alg::SvdCut)
    N = length(mpo)
    N == 1 && return mpo
    is_dev = _is_device_tensor(mpo[1])
    counts = is_dev ? Dict{UInt, Int}() : nothing
    counts_ok = is_dev ? _add_buffer_ids!(counts, parent(mpo), 1) : false
    seen = is_dev ? IdDict{Any, Nothing}() : nothing

    # gauge left to right, keeping the total norm out of band
    logS = zero(float(real(scalartype(mpo))))
    local carry
    for i in 1:(N - 1)
        old_mi = @inbounds mpo[i]
        if i == 1
            A = transpose(old_mi, ((3, 1, 2), (4,)))
            prev_carry = nothing
        else
            prev_carry = carry
            @plansor A[-3 -1 -2; -4] := prev_carry[-1; 1] * old_mi[1 -2; -3 -4]
        end
        Q, carry = left_orth!(A; alg = _resolve_orth_alg(Defaults.alg_orth(), A))
        logS += _extract_norm!(carry)
        new_mi = transpose(Q, ((2, 3), (1, 4)))
        @inbounds mpo[i] = new_mi
        if counts_ok
            counts_ok = _add_buffer_ids!(counts, old_mi, -1) &&
                _add_buffer_ids!(counts, new_mi, 1)
            counts_ok && _free_temps_gpu_local!((prev_carry, A, Q, old_mi), seen, counts, (carry,))
        end
    end
    old_mN = @inbounds mpo[N]
    @plansor A[-1 -2; -3 -4] := carry[-1; 1] * old_mN[1 -2; -3 -4]
    logS += _extract_norm!(A)
    @inbounds mpo[N] = A
    if counts_ok
        counts_ok = _add_buffer_ids!(counts, old_mN, -1) &&
            _add_buffer_ids!(counts, A, 1)
        counts_ok && _free_temps_gpu_local!((carry, old_mN), seen, counts)
    end

    # spread it evenly, so that every bond of the truncation sweep sees the same scale
    f = exp(logS / N)
    for i in 1:N
        @inbounds scale!(mpo[i], f)
    end

    # truncate right to left, splitting the carry norm evenly across each bond
    O = transpose(mpo[N], ((1,), (3, 4, 2)))
    for i in (N - 1):-1:1
        old_O = O
        U, S, Vᴴ = svd_trunc!(old_O; trunc = alg.trunc, alg = _resolve_svd_alg(alg.alg_svd, old_O, alg.trunc))
        n = sqrt(norm(S))
        _warn_empty_bond(i, space(S, 1), n)
        n <= sqrt(eps(real(one(n)))) && (n = one(n))
        old_mip1 = @inbounds mpo[i + 1]
        new_mip1 = transpose(scale!(Vᴴ, n), ((1, 4), (2, 3)))
        @inbounds mpo[i + 1] = new_mip1
        old_m1 = nothing
        if i > 1
            @plansor O[-1; -3 -4 -2] := mpo[i][-1 -2; -3 2] * U[2; 1] * S[1; -4] / n
        else
            old_m1 = @inbounds mpo[1]
            @plansor mpo[1][-1 -2; -3 -4] := old_m1[-1 -2; -3 2] * U[2; 1] * S[1; -4] / n
        end
        if counts_ok
            counts_ok = _add_buffer_ids!(counts, old_mip1, -1) &&
                _add_buffer_ids!(counts, new_mip1, 1)
            if i == 1
                counts_ok = counts_ok &&
                    _add_buffer_ids!(counts, old_m1, -1) &&
                    _add_buffer_ids!(counts, @inbounds(mpo[1]), 1)
            end
            counts_ok && _free_temps_gpu_local!(
                (old_O, U, S, Vᴴ, old_mip1, old_m1),
                seen, counts, i > 1 ? (O,) : (),
            )
        end
    end

    return mpo
end

# scale `t` to unit norm, returning the log of the factor that was divided out
function _extract_norm!(t)
    n = norm(t)
    (iszero(n) || !isfinite(n)) && return zero(float(real(typeof(n))))
    scale!(t, inv(n))
    return log(n)
end

function _warn_empty_bond(bond::Int, V, n)
    if dim(V) == 0
        @warn "`SvdCut` truncated the bond between sites $bond and $(bond + 1) down to zero dimensions; the resulting operator is identically zero. Loosen `trunc` or check the scale of the input operator."
    elseif n <= sqrt(eps(real(one(n))))
        @warn "`SvdCut` truncated the bond between sites $bond and $(bond + 1) down to a near-zero norm ($n); the rescaled tensor may lose numerical precision. Loosen `trunc` or check the scale of the input operator."
    end
    return nothing
end

# TODO: this assumes the MPO is infinite, and does weird things for finite MPOs.
function changebonds(mpo::InfiniteMPO, alg::SvdCut)
    return convert(InfiniteMPO, changebonds(convert(InfiniteMPS, mpo), alg))
end
function changebonds(mpo::MultilineMPO, alg::SvdCut)
    return Multiline(map(Base.Fix2(changebonds, alg), parent(mpo)))
end
function changebonds(ψ::MultilineMPS, alg::SvdCut)
    return Multiline(map(Base.Fix2(changebonds, alg), parent(ψ)))
end
function changebonds(ψ::InfiniteMPS, alg::SvdCut)
    copied = copy.(ψ.AL)
    ncr = ψ.C[1]
    owns_ncr = false
    C₀ = nothing
    newψ = nothing
    try
        for i in 1:length(ψ)
            with_temp_scope(_is_device_storage(TensorKit.storagetype(ψ))) do ts
                _keep!(ts, ψ.C[1]); _keep!(ts, ψ.C[i])
                U, S_new, Vᴴ = svd_trunc(ψ.C[i]; trunc = alg.trunc, alg = _resolve_svd_alg(alg.alg_svd, ψ.C[i], alg.trunc))
                _track!(ts, U); _track!(ts, Vᴴ)
                old_ncr = ncr
                was_owned = owns_ncr
                ncr = S_new
                owns_ncr = true
                _keep!(ts, ncr)
                was_owned && _free_non_aliasing_gpu_tensor!(old_ncr, ψ.C[1], ncr)

                old_left = _track!(ts, copied[i])
                new_left = _keep!(ts, old_left * U)
                copied[i] = new_left

                old_right = _track!(ts, copied[i + 1])
                old_right_t = _track!(ts, _transpose_tail(old_right))
                prod_right = _track!(ts, U' * old_right_t)
                new_right = _keep!(ts, _transpose_front(prod_right))
                copied[i + 1] = new_right
            end
        end

        # make sure everything is full rank:
        makefullrank!(copied)

        # if the bond dimension is not changed, we can keep the same center, otherwise recompute
        newψ = if space(ncr, 1) != space(copied[1], 1)
            InfiniteMPS(copied)
        else
            C₀ = ncr isa TensorMap ? ncr : TensorMap(ncr)
            InfiniteMPS(copied, C₀)
        end
        return normalize!(newψ)
    finally
        if _is_device_storage(TensorKit.storagetype(ψ))
            protected = _collect_assigned_mps_tensors!(Any[], ψ)
            isnothing(newψ) || _collect_assigned_mps_tensors!(protected, newψ)
            seen = IdDict{Any, Nothing}()
            _free_assigned_tensor_array!(parent(copied), (protected,), seen)
            if owns_ncr
                _free_non_aliasing_gpu_tensor_dedup!(ncr, (protected,), seen)
            end
            if !isnothing(C₀) && C₀ !== ncr
                _free_non_aliasing_gpu_tensor_dedup!(C₀, (protected,), seen)
            end
        end
    end
end

function changebonds(ψ::AbstractFiniteMPS, H, alg::SvdCut, envs = nothing)
    newψ = changebonds(ψ, alg)
    return newψ, environments(newψ, H, newψ; storage = environment_storage(envs))
end
function changebonds(
        ψ, H, alg::SvdCut, envs = nothing;
        envs_policy::Symbol = _default_envs_policy(ψ, envs)
    )
    _validate_envs_policy(envs_policy)
    newψ = changebonds(ψ, alg)
    return newψ, _finish_changebonds_envs(
        newψ, H, envs, envs_policy; invalidate_on_none = false
    )
end
function changebonds!(
        ψ::Union{InfiniteMPS, MultilineMPS}, H, alg::SvdCut, envs;
        envs_policy::Symbol = :reuse_inplace
    )
    _validate_envs_policy(envs_policy)
    envs_policy === :reuse_inplace && _check_reuse_inplace_supported(envs)
    newψ = changebonds(ψ, alg)
    _assign_mps_tensors!(ψ, newψ)
    envs = _finish_changebonds_envs(ψ, H, envs, envs_policy; invalidate_on_none = true)
    return ψ, envs
end

changebonds(mpo::FiniteMPOHamiltonian, alg::SvdCut) = changebonds!(copy(mpo), alg)
function changebonds!(H::FiniteMPOHamiltonian, alg::SvdCut)
    # orthogonality center to the left
    right_canonicalize!(H)

    # a Jordan bond has a start and a finish level on top of its interaction channels
    channels_before = [dim(left_virtualspace(H, i)) - 2 for i in 2:length(H)]

    alg_trunc = MatrixAlgebraKit.TruncatedAlgorithm(alg.alg_svd, alg.trunc)
    left_canonicalize!(H; alg = MatrixAlgebraKit.LeftOrthViaSVD(alg_trunc))
    # TODO: do we really need this double sweep?
    right_canonicalize!(H; alg = MatrixAlgebraKit.RightOrthViaSVD(alg_trunc))

    emptied = findall(
        i -> channels_before[i] > 0 && dim(left_virtualspace(H, i + 1)) - 2 == 0,
        eachindex(channels_before)
    )
    isempty(emptied) || @warn "`SvdCut` discarded every interaction crossing bond(s) $(emptied .+ 1); those terms are gone from the compressed operator. Loosen `trunc` or check the scale of the input Hamiltonian."

    return H
end

changebonds(H::InfiniteMPOHamiltonian, alg::SvdCut) = changebonds!(copy(H), alg)
function changebonds!(H::InfiniteMPOHamiltonian, alg::SvdCut)
    channels_before = [dim(right_virtualspace(H[i])) - 2 for i in 1:length(H)]

    # the interaction channels of the gauge between the right- and left-canonical forms
    right_canonicalize!(H)
    _, Cs = left_canonicalize!(H)

    Us = map(Cs) do C
        if _is_device_storage(storagetype(C)) && C isa BlockTensorMap && length(parent(C)) == 1
            tm = only(parent(C))
            u_tm = first(svd_trunc(tm; trunc = alg.trunc, alg = _resolve_exact_svd_alg(alg.alg_svd, tm)))
            return _to_blocktensor(u_tm, codomain(C) ← SumSpace(domain(u_tm)[1]))
        end
        return first(svd_trunc(C; trunc = alg.trunc, alg = _resolve_exact_svd_alg(alg.alg_svd, C)))
    end
    for i in 1:length(H)
        H[i] = _project_channels(Us[i - 1], H[i], Us[i])
    end

    emptied = findall(
        i -> channels_before[i] > 0 && dim(right_virtualspace(H[i])) - 2 == 0,
        eachindex(channels_before)
    )
    isempty(emptied) || @warn "`SvdCut` discarded every interaction crossing bond(s) $emptied; those terms are gone from the compressed operator. Loosen `trunc` or check the scale of the input Hamiltonian."

    return H
end

# Compute `diag(1, Uₗ', 1) * W * diag(1, Uᵣ, 1)`.
function _project_channels(Uₗ, W::JordanMPOTensor, Uᵣ)
    P = physicalspace(W)
    Vₗ, Vᵣ = _channelspace(Uₗ), _channelspace(Uᵣ)
    WA, WB, WC = W.A, W.B, W.C
    Uₗᴴ = adjoint(Uₗ)

    if dim(Vₗ) == 0 || dim(Vᵣ) == 0
        A = similar(WA, Vₗ ⊗ P ← P ⊗ Vᵣ)
    else
        @plansor A[l p; p' r] := Uₗᴴ[l; l'] * WA[l' p; p' r'] * Uᵣ[r'; r]
    end
    if dim(Vₗ) == 0
        B = similar(WB, Vₗ ⊗ P ← P)
    else
        @plansor B[l p; p'] := Uₗᴴ[l; l'] * WB[l' p; p']
    end
    if dim(Vᵣ) == 0
        C = similar(WC, P ← P ⊗ Vᵣ)
    else
        @plansor C[p; p' r] := WC[p; p' r'] * Uᵣ[r'; r]
    end

    unit = rightunitspace(P)
    V = ⊞(unit, Vₗ, unit) ⊗ P ← P ⊗ ⊞(unit, Vᵣ, unit)
    return JordanMPOTensor(V, A, B, C, W.D)
end

_channelspace(U) = dim(U) == 0 ? SumSpace{spacetype(U)}() : domain(U)[1]
