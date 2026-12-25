"""
$(TYPEDEF)

An algorithm that expands the bond dimension by adding random unitary vectors that are
orthogonal to the existing state. This means that additional directions are added to
`AL` and `AR` that are contained in the nullspace of both. Note that this happens in
parallel, and therefore the expansion will never go beyond the local two-site subspace.

`trunc` bounds how much is *added* to each bond, not the total bond dimension that is kept, and
it acts on a spectrum that carries no physical information: for an `InfiniteMPS` the weights are
drawn uniformly at random, one per candidate direction, while for a `FiniteMPS` they are the
singular values of a randomized two-site update restricted to the orthogonal complement. Only
`truncrank` and `truncspace` therefore have a robust meaning — `trunctol(; atol = x)` keeps the
directions whose *random* weight happens to exceed `x`. The `trunc` of [`SvdCut`](@ref), and of
the drivers [`DMRG`](@ref) and [`TDVP`](@ref), has the other meaning: it bounds what is *kept*.

!!! note
    The environments are not used here, but [`changebonds!`](@ref) modifies both the state
    and environment so they remain consistent.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`changebonds`](@ref) and [`changebonds!`](@ref).
"""
@kwdef struct RandExpand{S} <: Algorithm
    "algorithm used for the singular value decomposition"
    alg_svd::S = Defaults.alg_svd()

    "[truncation strategy](@extref MatrixAlgebraKit.TruncationStrategy) selecting how many directions are *added* to each bond, rather than how much of the bond is kept"
    trunc::TruncationStrategy
end

function changebonds!(ψ::InfiniteMPS, alg::RandExpand)
    T = eltype(ψ.AL)
    AL′ = similar(ψ.AL)
    AR′ = similar(ψ.AR, tensormaptype(spacetype(T), 1, numind(T) - 1, storagetype(T)))

    try
        for i in 1:length(ψ)
            AL_i = ψ.AL[i]
            AR_ip1 = ψ.AR[i + 1]
            VL = nothing
            AR_tail = nothing
            VR = nothing
            XL = nothing
            XR = nothing
            al_new = nothing
            ar_new = nothing
            try
                # obtain spaces by sampling the support of both the left and right nullspace
                VL = left_null(AL_i)
                AR_tail = _transpose_tail(AR_ip1; copy = true)
                VR = right_null!(AR_tail)
                V = sample_space(infimum(right_virtualspace(VL), space(VR, 1)), alg.trunc)

                # obtain (orthogonal) directions as isometries in that direction
                XL = randisometry(scalartype(VL), right_virtualspace(VL) ← V)
                al_new = VL * XL
                XR = randisometry(scalartype(VR), space(VR, 1) ← V)
                ar_new = XR' * VR
                AL′[i] = al_new
                AR′[i + 1] = ar_new
            finally
                _free_if_owned!(XR, AL_i, AR_ip1, al_new, ar_new)
                _free_if_owned!(XL, AL_i, AR_ip1, al_new, ar_new, XR)
                _free_if_owned!(VR, AL_i, AR_ip1, al_new, ar_new, XR, XL)
                _free_if_owned!(AR_tail, AL_i, AR_ip1, al_new, ar_new, XR, XL, VR)
                _free_if_owned!(VL, AL_i, AR_ip1, al_new, ar_new, XR, XL, VR, AR_tail)
            end
        end

        return _expand!(ψ, AL′, AR′)
    finally
        _free_expand_buffers!(AL′, AR′, ψ)
    end
end

function changebonds!(ψ::MultilineMPS, alg::RandExpand)
    foreach(Base.Fix2(changebonds!, alg), parent(ψ))
    return ψ
end

changebonds(ψ::AbstractMPS, alg::RandExpand) = changebonds!(copy(ψ), alg)
changebonds(ψ::MultilineMPS, alg::RandExpand) = changebonds!(copy(ψ), alg)

function changebonds(ψ::AbstractFiniteMPS, H, alg::RandExpand, envs = nothing)
    newψ = changebonds(ψ, alg)
    return newψ, environments(newψ, H, newψ; storage = environment_storage(envs))
end
function changebonds(ψ, H, alg::RandExpand, envs = nothing; envs_policy::Symbol = :build)
    _validate_envs_policy(envs_policy)
    newψ = changebonds(ψ, alg)
    return newψ, _finish_changebonds_envs(
        newψ, H, envs, envs_policy; invalidate_on_none = false
    )
end

function changebonds!(ψ, H, alg::RandExpand, envs; envs_policy::Symbol = :reuse_inplace)
    _validate_envs_policy(envs_policy)
    ψ = changebonds!(ψ, alg)
    envs = _finish_changebonds_envs(ψ, H, envs, envs_policy; invalidate_on_none = true)
    return ψ, envs
end
# finite environments notice by themselves which tensors were replaced, and recalculate what
# depends on those when queried
changebonds!(ψ::AbstractFiniteMPS, H, alg::RandExpand, envs) = changebonds!(ψ, alg), envs


_changebonds_uses_envs(::RandExpand) = false

function changebonds!(ψ::AbstractFiniteMPS, alg::RandExpand)
    # the expansion directions are sampled from a randomized two-site update, so no Hamiltonian
    # or environments are required
    for i in 1:(length(ψ) - 1)
        changebond!(i, Val(:right), ψ, nothing, alg, nothing)
    end

    return normalize!(ψ)
end

function changebond!(
        site::Int, ::Val{:right}, ψ::AbstractFiniteMPS, H, alg::RandExpand, envs;
        normalize::Bool = true, allocator = nothing,
    )
    bond = site
    left = ψ.AC[site]
    right = ψ.AR[site + 1]
    NL = nothing
    right_tail = nothing
    NR = nothing
    ac2 = nothing
    tmp = nothing
    g2 = nothing
    U = nothing
    S = nothing
    Vᴴ = nothing
    ar_re = nothing
    nal_pad = nothing
    right_tail_view = nothing
    nar_cat = nothing
    nal = nothing
    nc = nothing
    nar = nothing
    try
        NL = left_null(left)
        right_tail = _transpose_tail(right; copy = true)
        NR = right_null!(right_tail)

        # randomized two-site update; H and envs are unused
        ac2 = randomize!(AC2(ψ, bond))

        # select the dominant directions in the complement of the current state
        tmp = adjoint(NL) * ac2
        g2 = tmp * adjoint(NR)
        nrm = norm(g2)
        # nothing to expand here; normalizing a zero g2 would NaN the SVD
        nrm ≤ eps(real(scalartype(g2)))^(3 / 4) && return ψ
        U, S, Vᴴ = svd_trunc!(scale!(g2, inv(nrm)); trunc = alg.trunc, alg = _resolve_svd_alg(alg.alg_svd, g2))

        # optimal vectors at site+1, zero weight at site
        ar_re = Vᴴ * NR
        # embed `left` into the enlarged domain (zero weight in the new directions)
        nal_space = codomain(left) ← (only(domain(left)) ⊕ space(Vᴴ, 1))
        nal_pad = absorb!(zerovector!(similar(left, nal_space)), left)
        nal, nc, _ = left_gauge(nal_pad)
        right_tail_view = _transpose_tail(right)
        nar_cat = catcodomain(right_tail_view, ar_re)
        nar = _transpose_front(nar_cat)

        normalize && normalize!(nc)
        ψ.AC[site] = (nal, nc)
        ψ.AC[site + 1] = (nc, nar)
        return ψ
    finally
        _free_if_owned!(nar_cat, nar, right, right_tail_view, ar_re)
        _free_if_owned!(right_tail_view, right, nar)
        _free_if_owned!(nal_pad, nal, nc, left)
        _free_if_owned!(ar_re, nar, right)
        _free_if_owned!(Vᴴ, ar_re, nar)
        _free_if_owned!(S, Vᴴ)
        _free_if_owned!(U, Vᴴ, S)
        _free_if_owned!(g2, U, S, Vᴴ, tmp)
        _free_if_owned!(tmp, ac2, NL)
        _free_if_owned!(ac2)
        _free_if_owned!(NR, right, right_tail)
        _free_if_owned!(right_tail, right)
        _free_if_owned!(NL, left)
    end
end
function changebond!(
        site::Int, ::Val{:left}, ψ::AbstractFiniteMPS, H, alg::RandExpand, envs;
        normalize::Bool = true, allocator = nothing,
    )
    bond = site - 1
    left = ψ.AL[site - 1]
    right = ψ.AC[site]
    NL = nothing
    right_tail_cp = nothing
    NR = nothing
    ac2 = nothing
    tmp = nothing
    g2 = nothing
    U = nothing
    S = nothing
    Vᴴ = nothing
    Q = nothing
    right_tail = nothing
    rt_exp = nothing
    nc = nothing
    Qr = nothing
    Qr_front = nothing
    AL_exp = nothing
    try
        NL = left_null(left)
        right_tail_cp = _transpose_tail(right; copy = true)
        NR = right_null!(right_tail_cp)

        # randomized two-site update; H and envs are unused
        ac2 = randomize!(AC2(ψ, bond))

        # select the dominant directions in the complement of the current state
        tmp = adjoint(NL) * ac2
        g2 = tmp * adjoint(NR)
        nrm = norm(g2)
        nrm ≤ eps(real(scalartype(g2)))^(3 / 4) && return ψ
        U, S, Vᴴ = svd_trunc!(scale!(g2, inv(nrm)); trunc = alg.trunc, alg = _resolve_svd_alg(alg.alg_svd, g2))

        # optimal vectors at site-1, zero weight at site
        Q = NL * U
        # embed `_transpose_tail(right)` into the enlarged codomain (zero weight in the new directions)
        right_tail = _transpose_tail(right)
        nc_space = (codomain(right_tail)[1] ⊕ _lastspace(Q)') ← domain(right_tail)
        rt_exp = absorb!(zerovector!(similar(right_tail, nc_space)), right_tail)
        nc, Qr = lq_compact!(rt_exp; alg = _resolve_orth_alg(Defaults.alg_orth(), rt_exp))
        Qr_front = _transpose_front(Qr)
        AL_exp = catdomain(left, Q)

        normalize && normalize!(nc)
        ψ.AC[site] = (nc, Qr_front)
        ψ.AC[site - 1] = (AL_exp, nc)
        return ψ
    finally
        _free_if_owned!(Qr, Qr_front, nc)
        _free_if_owned!(rt_exp, nc, Qr, Qr_front)
        _free_if_owned!(right_tail, right, nc, Qr, Qr_front)
        _free_if_owned!(Q, AL_exp, left)
        _free_if_owned!(Vᴴ, Q)
        _free_if_owned!(S, Vᴴ)
        _free_if_owned!(U, Q, Vᴴ, S)
        _free_if_owned!(g2, U, S, Vᴴ, tmp)
        _free_if_owned!(tmp, ac2, NL)
        _free_if_owned!(ac2)
        _free_if_owned!(NR, right, right_tail_cp)
        _free_if_owned!(right_tail_cp, right)
        _free_if_owned!(NL, left)
    end
end

"""
    sample_space(V, strategy)

Sample basis states within a given `V::VectorSpace` by creating weights for each state that
are distributed uniformly, and then truncating according to the given `strategy`.
"""
function sample_space(V, strategy)
    S = TensorKit.SectorVector{Float64}(undef, V)
    Random.rand!(parent(S))
    ind = MatrixAlgebraKit.findtruncated(S, strategy)
    return TensorKit.Factorizations.truncate_space(V, ind)
end
