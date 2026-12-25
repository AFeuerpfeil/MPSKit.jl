"""
$(TYPEDEF)

An algorithm that expands the bond dimension like [`OptimalExpand`](@ref) — selecting the
dominant directions of the projected two-site update orthogonal to the current state — but at
single-site cost using the randomized "shrewd selection" of Controlled Bond Expansion.
A random sketch of the orthogonal complement
is folded into the effective environment, collapsing the large bond before the two-site update is
ever formed, and the dominant directions are read off a small singular value decomposition.

The state-preserving behaviour matches [`OptimalExpand`](@ref).

!!! note
    `trunc` bounds how much is *added* to each bond, not the total bond dimension that is kept:
    it sizes the sketch target `Vk` within the orthogonal complement (see
    [`sketch_space`](@ref)), so `truncrank(k)` aims to grow every bond by `k`, capped by the
    dimension of the local complement. Because that target space is selected from uniformly
    random weights rather than from a spectrum, its per-sector split is drawn at random rather
    than ordered by importance — unlike [`OptimalExpand`](@ref), where the decomposition itself
    picks out the dominant sectors — so only `truncrank` and `truncspace` have a robust meaning
    here. The `trunc` of [`SvdCut`](@ref), and of the drivers [`DMRG`](@ref) and [`TDVP`](@ref),
    has the other meaning: it bounds what is *kept*.

!!! note
    Only defined for `FiniteMPS` (through [`changebond!`](@ref)), so it can be used standalone or
    as the `alg_expand` strategy of [`DMRG`](@ref). The reported `ϵ_2site` is a randomized
    estimate, and the folded application does not exploit `JordanMPO` sparsity.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`changebonds`](@ref) and [`changebonds!`](@ref).

# References

* [Gleis et al. Phys. Rev. Lett. 130, 246402 (2023)](@cite gleis2023)
"""
@kwdef struct SketchedExpand{S, B} <: Algorithm
    "algorithm used to orthonormalize the sketched complement (passed as the `alg` of `left_orth!`/`right_orth!` when `oversampling == 0`, or routed through `svd_trunc!` for SVD-based algorithms); `nothing` selects `svd_trunc!` with `Defaults.alg_svd()` and a small singular-value tolerance"
    alg_orth::S = nothing

    "[truncation strategy](@extref MatrixAlgebraKit.TruncationStrategy) selecting how many directions are *added* to each bond, rather than how much of the bond is kept"
    trunc::TruncationStrategy

    "number of extra sketch columns drawn beyond the target rank (range-finder oversampling)"
    oversampling::Int = 0

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()
end

"""
    sketch_space(V, alg::SketchedExpand) -> Vℓ, Vk

The random-sketch space `Vℓ` drawn from the complement `V`, together with its oversampling-free
target `Vk` (selected by `alg.trunc`). `Vℓ` enlarges `Vk` by `alg.oversampling` extra
directions (capped by `V`); the selection is truncated back to `Vk`.
"""
function sketch_space(V, alg::SketchedExpand)
    Vk = sample_space(V, alg.trunc)
    alg.oversampling == 0 && return Vk, Vk
    Vp = typeof(V)(c => min(dim(V, c), alg.oversampling) for c in sectors(V))
    return infimum(V, Vk ⊕ Vp), Vk
end

function _sketched_orth(B, Vℓ, Vk, alg::SketchedExpand, side::Symbol)
    tol = eps(real(scalartype(B)))^(3 / 4)
    nrm = norm(B)
    nrm <= tol && return nothing
    B_scaled = scale!(B, inv(nrm))
    oversampled = dim(Vℓ) != dim(Vk)
    trunc = oversampled ? (truncspace(Vk) & trunctol(; atol = tol)) : trunctol(; atol = tol)
    alg_orth = alg.alg_orth
    Q = if isnothing(alg_orth) || alg_orth === :svd
        U, _, Vᴴ, _ = svd_trunc!(B_scaled; trunc, alg = Defaults.alg_svd())
        side === :left ? U : Vᴴ
    elseif alg_orth isa Union{
            MatrixAlgebraKit.DefaultAlgorithm,
            MatrixAlgebraKit.SVDAlgorithms,
            MatrixAlgebraKit.LAPACK_SVDAlgorithm,
            MatrixAlgebraKit.GPU_SVDAlgorithm,
        }
        U, _, Vᴴ, _ = svd_trunc!(B_scaled; trunc, alg = alg_orth)
        side === :left ? U : Vᴴ
    elseif alg_orth isa MatrixAlgebraKit.TruncatedAlgorithm
        trunc′ = oversampled ? (alg_orth.trunc & trunc) : alg_orth.trunc
        U, _, Vᴴ, _ = svd_trunc!(B_scaled; trunc = trunc′, alg = alg_orth.alg)
        side === :left ? U : Vᴴ
    elseif (side === :left && alg_orth isa MatrixAlgebraKit.LeftOrthViaSVD) ||
           (side === :right && alg_orth isa MatrixAlgebraKit.RightOrthViaSVD)
        inner = alg_orth.alg
        if inner isa MatrixAlgebraKit.TruncatedAlgorithm
            trunc′ = oversampled ? (inner.trunc & trunc) : inner.trunc
            U, _, Vᴴ, _ = svd_trunc!(B_scaled; trunc = trunc′, alg = inner.alg)
        else
            U, _, Vᴴ, _ = svd_trunc!(B_scaled; trunc, alg = inner)
        end
        side === :left ? U : Vᴴ
    elseif !oversampled
        # Non-truncating algorithms (`Householder`, `:qr`, `:lq`, `:polar`, `NamedTuple`, ...)
        # cannot accept a `trunc` keyword in `MatrixAlgebraKit`.
        if side === :left
            Q_orth, _ = left_orth!(B_scaled; alg = alg_orth)
            Q_orth
        else
            _, Q_orth = right_orth!(B_scaled; alg = alg_orth)
            Q_orth
        end
    else
        throw(ArgumentError(
            "SketchedExpand with oversampling > 0 requires a truncating or SVD-based `alg_orth`, got $(repr(alg_orth))"
        ))
    end
    dim(side === :left ? domain(Q) : codomain(Q)) == 0 && return nothing
    return Q
end

# Finite system
# -------------
# Rather than forming the two-site update, a random sketch of the orthogonal complement is folded
# into the effective environment, and the dominant directions are read off a small SVD of the
# sketched gradient. The complement projectors act with the isometric MPS tensors directly, which
# leaves the MPS gauge (and any incrementally-maintained environments) untouched.
function changebond!(
        site::Int, ::Val{:right}, ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs;
        normalize::Bool = true, allocator = default_allocator(ψ, SerialScheduler()),
    )
    left = ψ.AC[site]
    right = ψ.AR[site + 1]
    AL = nothing
    C_al = nothing
    ARtt = nothing
    Ω = nothing
    Q = nothing
    R_q = nothing
    GL = nothing
    Y = nothing
    Y_tail = nothing
    ar_re = nothing
    nal_pad = nothing
    nar_cat = nothing
    nal = nothing
    nc = nothing
    nar = nothing
    try
        AL, C_al, _ = left_gauge(left)        # local left-isometric form
        ARtt = _transpose_tail(right)   # AR is already right-isometric

        # nothing to add when either complement is empty or they share no sectors
        compL = fuse(codomain(AL)) ⊖ only(domain(AL))
        compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
        comp = infimum(compL, compR)
        dim(comp) == 0 && return ψ

        # random sketch of the left complement, folded into the left environment
        Vℓ, Vk = sketch_space(comp, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return ψ
        Ω = randisometry(scalartype(left), codomain(AL) ← Vℓ)
        Q, R_q = qr_compact!(project_complement!(Ω, AL))
        GL = leftenv(envs, site, ψ; alg.backend, allocator) *
            TransferMatrix(left, H[site], Q; alg.backend, allocator)
        Hac = MPO_AC_Hamiltonian(
            GL, H[site + 1], rightenv(envs, site + 1, ψ; alg.backend, allocator), alg.backend, allocator
        )
        Y = Hac * right

        # orthonormalize the sketched right complement, dropping zero/near-zero singular values and
        # truncating away the oversampling padding
        Y_tail = _transpose_tail(Y)
        B = project_complement_right!(Y_tail, ARtt)
        ar_re = _sketched_orth(B, Vℓ, Vk, alg, :right)
        isnothing(ar_re) && return ψ

        # optimal vectors at site+1
        # embed `left` into the enlarged domain (zero weight in the new directions), leaving the state
        # unchanged
        nal_space = codomain(left) ← (only(domain(left)) ⊕ space(ar_re, 1))
        nal_pad = absorb!(zerovector!(similar(left, nal_space)), left)
        nal, nc, _ = left_gauge(nal_pad)
        nar_cat = catcodomain(ARtt, ar_re)
        nar = _transpose_front(nar_cat)

        normalize && normalize!(nc)
        ψ.AC[site] = (nal, nc)
        ψ.AC[site + 1] = (nc, nar)
        return ψ
    finally
        _free_if_owned!(nar_cat, nar, right, ARtt, ar_re)
        _free_if_owned!(nal_pad, nal, nc, left)
        _free_if_owned!(ar_re, nar, right)
        _free_if_owned!(Y_tail, Y, ar_re, right)
        _free_if_owned!(Y, ar_re, right)
        _free_if_owned!(GL)
        _free_if_owned!(R_q)
        _free_if_owned!(Q)
        _free_if_owned!(Ω, Q)
        _free_if_owned!(ARtt, right, nar)
        _free_if_owned!(C_al, left, nal, nc)
        _free_if_owned!(AL, left, nal, nc)
    end
end
function changebond!(
        site::Int, ::Val{:left}, ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs;
        normalize::Bool = true, allocator = default_allocator(ψ, SerialScheduler()),
    )
    left = ψ.AL[site - 1]
    right = ψ.AC[site]
    rt_cp = nothing
    L_ar = nothing
    ARtt = nothing
    Ω_raw = nothing
    Q_proj = nothing
    L_q = nothing
    Qr_o = nothing
    Qr = nothing
    GR = nothing
    Y = nothing
    Q = nothing
    right_tail = nothing
    nc_pad = nothing
    nc = nothing
    Qr2 = nothing
    Qr2_front = nothing
    AL_exp = nothing
    try
        rt_cp = _transpose_tail(right; copy = true)
        L_ar, ARtt = right_orth!(rt_cp; trunc = notrunc())  # local right-isometric form

        # nothing to add when either complement is empty or they share no sectors
        compL = fuse(codomain(left)) ⊖ only(domain(left))
        compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
        comp = infimum(compL, compR)
        dim(comp) == 0 && return ψ

        # random sketch of the right complement, folded into the right environment
        Vℓ, Vk = sketch_space(comp, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return ψ
        Ω_raw = randisometry(scalartype(right), domain(ARtt) ← Vℓ)
        Q_proj = project_complement_right!(adjoint(Ω_raw), ARtt)
        L_q, Qr_o = lq_compact!(Q_proj)
        Qr = _transpose_front(Qr_o)
        GR = TransferMatrix(right, H[site], Qr; alg.backend, allocator) *
            rightenv(envs, site, ψ; alg.backend, allocator)
        Hac = MPO_AC_Hamiltonian(
            leftenv(envs, site - 1, ψ; alg.backend, allocator), H[site - 1], GR, alg.backend, allocator
        )
        Y = Hac * left

        # orthonormalize the sketched left complement, dropping zero/near-zero singular values and
        # truncating away the oversampling padding
        B = project_complement!(Y, left)
        Q = _sketched_orth(B, Vℓ, Vk, alg, :left)
        isnothing(Q) && return ψ

        # optimal vectors at site-1
        right_tail = _transpose_tail(right)
        # embed `_transpose_tail(right)` into the enlarged codomain (zero weight in the new
        # directions), leaving the state unchanged
        nc_space = (codomain(right_tail)[1] ⊕ _lastspace(Q)') ← domain(right_tail)
        nc_pad = absorb!(zerovector!(similar(right_tail, nc_space)), right_tail)
        nc, Qr2 = lq_compact!(nc_pad)
        Qr2_front = _transpose_front(Qr2)
        AL_exp = catdomain(left, Q)

        normalize && normalize!(nc)
        ψ.AC[site] = (nc, Qr2_front)
        ψ.AC[site - 1] = (AL_exp, nc)
        return ψ
    finally
        _free_if_owned!(Qr2, Qr2_front, nc)
        _free_if_owned!(nc_pad, nc, Qr2, Qr2_front)
        _free_if_owned!(right_tail, right, nc, Qr2, Qr2_front)
        _free_if_owned!(Q, AL_exp, left)
        _free_if_owned!(Y, Q, left)
        _free_if_owned!(GR)
        _free_if_owned!(Qr, Qr_o)
        _free_if_owned!(Qr_o)
        _free_if_owned!(L_q)
        _free_if_owned!(Q_proj, Qr_o, L_q)
        _free_if_owned!(Ω_raw)
        _free_if_owned!(ARtt, rt_cp, right)
        _free_if_owned!(L_ar, right)
        _free_if_owned!(rt_cp, right)
    end
end

changebonds(ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs = environments(ψ, H, ψ; storage = MemoryStorage())) =
    changebonds!(copy(ψ), H, alg, envs)

function changebonds!(ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs = environments(ψ, H, ψ; storage = MemoryStorage()))
    for i in 1:(length(ψ) - 1)
        changebond!(i, Val(:right), ψ, H, alg, envs)
        release_outdated_halves!(envs, ψ, Val(:right), i)
    end
    compact_environments!(envs)
    return ψ, envs
end

# Infinite system
# ---------------
function _sketch_left_2site(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    AL_src = ψ.AL[i]
    right = ψ.AR[i + 1]
    AL = nothing
    C_al = nothing
    rt_cp = nothing
    L_ar = nothing
    ARtt = nothing
    Ω_raw = nothing
    Q_proj = nothing
    R_q = nothing
    Qr_o = nothing
    L_q = nothing
    Qr = nothing
    GR = nothing
    Y = nothing
    res = nothing
    try
        AL, C_al, _ = left_gauge(AL_src)
        rt_cp = _transpose_tail(right; copy = true)
        L_ar, ARtt = right_orth!(rt_cp; trunc = notrunc())
        compL = fuse(codomain(AL)) ⊖ only(domain(AL))
        compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
        V_avail = infimum(compL, compR)
        dim(V_avail) == 0 && return nothing
        Vℓ, Vk = sketch_space(V_avail, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return nothing
        Ω_raw = randisometry(scalartype(right), domain(ARtt) ← Vℓ)
        Q_proj = project_complement_right!(adjoint(Ω_raw), ARtt)
        L_q, Qr_o = lq_compact!(Q_proj)
        Qr = _transpose_front(Qr_o)
        GR = TransferMatrix(right, H[i + 1], Qr; alg.backend, allocator) * rightenv(envs, i + 1, ψ)
        Hac = MPO_AC_Hamiltonian(leftenv(envs, i, ψ), H[i], GR, alg.backend, allocator)
        Y = Hac * AL_src
        B = project_complement!(Y, AL)
        res = _sketched_orth(B, Vℓ, Vk, alg, :left)
        return res
    finally
        _free_if_owned!(Y, res, AL_src)
        _free_if_owned!(GR, res)
        _free_if_owned!(Qr, Qr_o, res)
        _free_if_owned!(Qr_o, res)
        _free_if_owned!(L_q, res)
        _free_if_owned!(Q_proj, Qr_o, L_q, res)
        _free_if_owned!(Ω_raw, res)
        _free_if_owned!(ARtt, rt_cp, right, res)
        _free_if_owned!(L_ar, right, res)
        _free_if_owned!(rt_cp, right, res)
        _free_if_owned!(C_al, AL_src, res)
        _free_if_owned!(AL, AL_src, res)
    end
end

function _sketch_right_2site(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    left = ψ.AL[i - 1]
    AR_src = ψ.AR[i]
    AL = nothing
    C_al = nothing
    rt_cp = nothing
    L_ar = nothing
    ARtt = nothing
    Ω = nothing
    Q = nothing
    R_q = nothing
    GL = nothing
    Y = nothing
    Y_tail = nothing
    res = nothing
    try
        AL, C_al, _ = left_gauge(left)
        rt_cp = _transpose_tail(AR_src; copy = true)
        L_ar, ARtt = right_orth!(rt_cp; trunc = notrunc())
        compL = fuse(codomain(AL)) ⊖ only(domain(AL))
        compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
        V_avail = infimum(compL, compR)
        dim(V_avail) == 0 && return nothing
        Vℓ, Vk = sketch_space(V_avail, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return nothing
        Ω = randisometry(scalartype(left), codomain(AL) ← Vℓ)
        Q, R_q = qr_compact!(project_complement!(Ω, AL))
        GL = leftenv(envs, i - 1, ψ) * TransferMatrix(left, H[i - 1], Q; alg.backend, allocator)
        Hac = MPO_AC_Hamiltonian(GL, H[i], rightenv(envs, i, ψ), alg.backend, allocator)
        Y = Hac * AR_src
        Y_tail = _transpose_tail(Y)
        B = project_complement_right!(Y_tail, ARtt)
        res = _sketched_orth(B, Vℓ, Vk, alg, :right)
        return res
    finally
        _free_if_owned!(Y_tail, Y, res, AR_src)
        _free_if_owned!(Y, res, AR_src)
        _free_if_owned!(GL, res)
        _free_if_owned!(R_q, res)
        _free_if_owned!(Q, res)
        _free_if_owned!(Ω, Q, res)
        _free_if_owned!(ARtt, rt_cp, AR_src, res)
        _free_if_owned!(L_ar, AR_src, res)
        _free_if_owned!(rt_cp, AR_src, res)
        _free_if_owned!(C_al, left, res)
        _free_if_owned!(AL, left, res)
    end
end

function _sketch_left_3s(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    AL_src = ψ.AL[i]
    AL = nothing
    C_al = nothing
    combiner_raw = nothing
    Ω = nothing
    Y0 = nothing
    Y = nothing
    res = nothing
    try
        AL, C_al, _ = left_gauge(AL_src)
        compL = fuse(codomain(AL)) ⊖ only(domain(AL))
        dim(compL) == 0 && return nothing
        T = promote_type(scalartype(ψ), scalartype(H[i]))
        combiner_raw = _get_combiner(T, right_virtualspace(AL_src), right_virtualspace(H[i]))
        combiner = combiner_raw'
        Vpert = only(only(domain(combiner)))
        V_avail = infimum(compL, Vpert)
        dim(V_avail) == 0 && return nothing
        Vℓ, Vk = sketch_space(V_avail, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return nothing
        Ω = randisometry(T, Vpert ← Vℓ)
        mpo_ac = MPO_AC_Hamiltonian(leftenv(envs, i, ψ), H[i], combiner, alg.backend, allocator)
        Y0 = mpo_ac * AL_src
        Y = Y0 * Ω
        _free_if_owned!(Y0, Y, AL_src)
        Y0 = nothing
        B = project_complement!(Y, AL)
        res = _sketched_orth(B, Vℓ, Vk, alg, :left)
        return res
    finally
        _free_if_owned!(Y, res, AL_src)
        _free_if_owned!(Y0, Y, res, AL_src)
        _free_if_owned!(Ω, res)
        _free_if_owned!(combiner_raw, res)
        _free_if_owned!(C_al, AL_src, res)
        _free_if_owned!(AL, AL_src, res)
    end
end

function _sketch_right_3s(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    AR_src = ψ.AR[i]
    rt_cp = nothing
    L_ar = nothing
    ARtt = nothing
    combiner = nothing
    combiner_t = nothing
    Ω_raw = nothing
    Y_raw = nothing
    Y_full = nothing
    Y = nothing
    res = nothing
    try
        rt_cp = _transpose_tail(AR_src; copy = true)
        L_ar, ARtt = right_orth!(rt_cp; trunc = notrunc())
        compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
        dim(compR) == 0 && return nothing
        T = promote_type(scalartype(ψ), scalartype(H[i]))
        combiner = _get_combiner(T, left_virtualspace(AR_src), left_virtualspace(H[i]))
        Vpert = only(only(codomain(combiner)))
        V_avail = infimum(compR, Vpert)
        dim(V_avail) == 0 && return nothing
        Vℓ, Vk = sketch_space(V_avail, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return nothing
        Ω_raw = randisometry(T, Vpert ← Vℓ)
        combiner_t = _transpose_front(combiner)
        mpo_ac = MPO_AC_Hamiltonian(combiner_t, H[i], rightenv(envs, i, ψ), alg.backend, allocator)
        Y_raw = mpo_ac * AR_src
        Y_full = _transpose_tail(Y_raw)
        Y = adjoint(Ω_raw) * Y_full
        _free_if_owned!(Y_full, Y, Y_raw, AR_src)
        _free_if_owned!(Y_raw, Y, AR_src)
        Y_full = nothing
        Y_raw = nothing
        B = project_complement_right!(Y, ARtt)
        res = _sketched_orth(B, Vℓ, Vk, alg, :right)
        return res
    finally
        _free_if_owned!(Y, res, AR_src)
        _free_if_owned!(Y_full, Y, Y_raw, res, AR_src)
        _free_if_owned!(Y_raw, Y, res, AR_src)
        _free_if_owned!(Ω_raw, res)
        _free_if_owned!(combiner_t, combiner, res)
        _free_if_owned!(combiner, res)
        _free_if_owned!(ARtt, rt_cp, AR_src, res)
        _free_if_owned!(L_ar, AR_src, res)
        _free_if_owned!(rt_cp, AR_src, res)
    end
end

function _sketched_expand!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs;
        style::Symbol = :three_s,
        noisefactor::Real = eps(real(scalartype(ψ)))^(3 / 4),
        alg_gauge = Defaults.alg_gauge(; dynamic_tols = false),
        wrap::Bool = true,
        envs_policy::Symbol = :reuse_inplace,
        invalidate_on_none::Bool = true,
        shared_caller_envs = nothing
    )
    style in (:three_s, :two_site) || throw(ArgumentError("Unknown SketchedExpand style $style (expected :three_s or :two_site)"))
    allocator = default_allocator(ψ, SerialScheduler())
    sketch_left = style === :two_site ? _sketch_left_2site : _sketch_left_3s
    sketch_right = style === :two_site ? _sketch_right_2site : _sketch_right_3s
    propose_left(i, envs, _) = sketch_left(i, ψ, H, alg, envs, allocator)
    propose_right(i, envs, _) = sketch_right(i, ψ, H, alg, envs, allocator)
    # the two-site variant does not need the extra sweeps for the wrap-around: its proposals
    # are made from the full complement of both neighbouring tensors
    return _two_pass_expand!(
        ψ, H, envs, propose_left, propose_right;
        noisefactor, alg_gauge, wrap, wrap_sweeps = wrap && style === :three_s,
        alg.backend, allocator, envs_policy, invalidate_on_none, shared_caller_envs
    )
end

function changebonds(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand;
        envs_policy::Symbol = :build, kwargs...
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    inner_policy = envs_policy === :build ? :reuse_inplace : envs_policy
    return try
        _sketched_expand!(
            copy(ψ), H, alg, tmp_envs;
            envs_policy = inner_policy, invalidate_on_none = true, kwargs...
        )
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end

function changebonds(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs;
        envs_policy::Symbol = :build, kwargs...
    )
    _validate_envs_policy(envs_policy)
    if envs_policy === :reuse_inplace
        return _sketched_expand!(
            copy(ψ), H, alg, envs;
            envs_policy = :reuse_inplace, invalidate_on_none = true, kwargs...
        )
    end
    shared = (envs isa InfiniteEnvironments && envs.storage isa MemoryStorage) ? envs : nothing
    work_envs = _clone_envs_for_sweep(envs)
    inner_policy = envs_policy === :none ? :none : :reuse_inplace
    return try
        _sketched_expand!(
            copy(ψ), H, alg, work_envs;
            envs_policy = inner_policy, invalidate_on_none = true,
            shared_caller_envs = shared, kwargs...
        )
    catch
        _release_unshared_envs!(work_envs, shared)
        rethrow()
    end
end

function changebonds!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand;
        envs_policy::Symbol = :reuse_inplace, kwargs...
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    return try
        _sketched_expand!(ψ, H, alg, tmp_envs; envs_policy, invalidate_on_none = true, kwargs...)
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end

function changebonds!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs;
        envs_policy::Symbol = :reuse_inplace, kwargs...
    )
    return _sketched_expand!(ψ, H, alg, envs; envs_policy, invalidate_on_none = true, kwargs...)
end
