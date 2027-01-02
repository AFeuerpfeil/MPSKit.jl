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
    Q, d1, d2 = if isnothing(alg_orth) || alg_orth === :svd
        U, S, Vᴴ, _ = svd_trunc!(B_scaled; trunc, alg = _resolve_svd_alg(Defaults.alg_svd(), B_scaled, trunc))
        side === :left ? (U, S, Vᴴ) : (Vᴴ, S, U)
    elseif alg_orth isa Union{
            MatrixAlgebraKit.DefaultAlgorithm,
            MatrixAlgebraKit.SVDAlgorithms,
            MatrixAlgebraKit.LAPACK_SVDAlgorithm,
            MatrixAlgebraKit.GPU_SVDAlgorithm,
        }
        U, S, Vᴴ, _ = svd_trunc!(B_scaled; trunc, alg = _resolve_svd_alg(alg_orth, B_scaled, trunc))
        side === :left ? (U, S, Vᴴ) : (Vᴴ, S, U)
    elseif alg_orth isa MatrixAlgebraKit.TruncatedAlgorithm
        trunc′ = oversampled ? (alg_orth.trunc & trunc) : alg_orth.trunc
        U, S, Vᴴ, _ = svd_trunc!(B_scaled; trunc = trunc′, alg = _resolve_svd_alg(alg_orth.alg, B_scaled, trunc′))
        side === :left ? (U, S, Vᴴ) : (Vᴴ, S, U)
    elseif (side === :left && alg_orth isa MatrixAlgebraKit.LeftOrthViaSVD) ||
           (side === :right && alg_orth isa MatrixAlgebraKit.RightOrthViaSVD)
        inner = alg_orth.alg
        if inner isa MatrixAlgebraKit.TruncatedAlgorithm
            trunc′ = oversampled ? (inner.trunc & trunc) : inner.trunc
            U, S, Vᴴ, _ = svd_trunc!(B_scaled; trunc = trunc′, alg = _resolve_svd_alg(inner.alg, B_scaled, trunc′))
        else
            U, S, Vᴴ, _ = svd_trunc!(B_scaled; trunc, alg = _resolve_svd_alg(inner, B_scaled, trunc))
        end
        side === :left ? (U, S, Vᴴ) : (Vᴴ, S, U)
    elseif !oversampled
        # Non-truncating algorithms (`Householder`, `:qr`, `:lq`, `:polar`, `NamedTuple`, ...)
        # cannot accept a `trunc` keyword in `MatrixAlgebraKit`.
        if side === :left
            Q_orth, R_orth = left_orth!(B_scaled; alg = _resolve_orth_alg(alg_orth, B_scaled))
            (Q_orth, R_orth, nothing)
        else
            L_orth, Q_orth = right_orth!(B_scaled; alg = _resolve_orth_alg(alg_orth, B_scaled))
            (Q_orth, L_orth, nothing)
        end
    else
        throw(ArgumentError(
            "SketchedExpand with oversampling > 0 requires a truncating or SVD-based `alg_orth`, got $(repr(alg_orth))"
        ))
    end
    _free_temps_gpu!((d1, d2), (Q, B_scaled))
    if dim(side === :left ? domain(Q) : codomain(Q)) == 0
        _free_gpu_if_unaliased!(Q, B_scaled)
        return nothing
    end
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
        normalize::Bool = true, allocator = nothing,
    )
    own_alloc = isnothing(allocator)
    alloc = own_alloc ? default_allocator(ψ, SerialScheduler()) : allocator
    return try
        left = ψ.AC[site]
        right = ψ.AR[site + 1]
        with_temp_scope(_is_device_storage(TensorKit.storagetype(ψ))) do ts
            _keep!(ts, left); _keep!(ts, right)
            AL, C_al, _ = left_gauge(left)        # local left-isometric form
            _track!(ts, AL); _track!(ts, C_al)
            ARtt = _track!(ts, _transpose_tail(right))   # AR is already right-isometric

            # nothing to add when either complement is empty or they share no sectors
            compL = fuse(codomain(AL)) ⊖ only(domain(AL))
            compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
            comp = infimum(compL, compR)
            dim(comp) == 0 && return ψ

            # random sketch of the left complement, folded into the left environment
            Vℓ, Vk = sketch_space(comp, alg)
            (dim(Vℓ) == 0 || dim(Vk) == 0) && return ψ
            Ω = _track!(ts, randisometry(storagetype(left), codomain(AL) ← Vℓ))
            Q, R_q = qr_compact!(project_complement!(Ω, AL))
            _track!(ts, Q); _track!(ts, R_q)
            GL = _track!(ts, leftenv(envs, site, ψ; alg.backend, allocator = alloc) *
                TransferMatrix(left, H[site], Q; alg.backend, allocator = alloc))
            Hac = MPO_AC_Hamiltonian(
                GL, H[site + 1], rightenv(envs, site + 1, ψ; alg.backend, allocator = alloc), alg.backend, alloc
            )
            Y = _track!(ts, Hac * right)

            # orthonormalize the sketched right complement, dropping zero/near-zero singular values and
            # truncating away the oversampling padding
            Y_tail = _track!(ts, _transpose_tail(Y))
            B = project_complement_right!(Y_tail, ARtt)
            ar_re = _track!(ts, _sketched_orth(B, Vℓ, Vk, alg, :right))
            isnothing(ar_re) && return ψ

            # optimal vectors at site+1
            # embed `left` into the enlarged domain (zero weight in the new directions), leaving the state
            # unchanged
            nal_space = codomain(left) ← (only(domain(left)) ⊕ space(ar_re, 1))
            nal_pad = _track!(ts, absorb!(zerovector!(similar(left, nal_space)), left))
            nal, nc, _ = left_gauge(nal_pad)
            _keep!(ts, nal); _keep!(ts, nc)
            nar_cat = _track!(ts, catcodomain(ARtt, ar_re))
            nar = _keep!(ts, _transpose_front(nar_cat))

            normalize && normalize!(nc)
            ψ.AC[site] = (nal, nc)
            ψ.AC[site + 1] = (nc, nar)
            return ψ
        end
    finally
        own_alloc && _release_allocator!(alloc)
    end
end
function changebond!(
        site::Int, ::Val{:left}, ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs;
        normalize::Bool = true, allocator = nothing,
    )
    own_alloc = isnothing(allocator)
    alloc = own_alloc ? default_allocator(ψ, SerialScheduler()) : allocator
    return try
        left = ψ.AL[site - 1]
        right = ψ.AC[site]
        with_temp_scope(_is_device_storage(TensorKit.storagetype(ψ))) do ts
            _keep!(ts, left); _keep!(ts, right)
            rt_cp = _track!(ts, _transpose_tail(right; copy = true))
            L_ar, ARtt = right_orth!(rt_cp; trunc = notrunc())  # local right-isometric form
            _track!(ts, L_ar); _track!(ts, ARtt)

            # nothing to add when either complement is empty or they share no sectors
            compL = fuse(codomain(left)) ⊖ only(domain(left))
            compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
            comp = infimum(compL, compR)
            dim(comp) == 0 && return ψ

            # random sketch of the right complement, folded into the right environment
            Vℓ, Vk = sketch_space(comp, alg)
            (dim(Vℓ) == 0 || dim(Vk) == 0) && return ψ
            Ω_raw = _track!(ts, randisometry(storagetype(right), domain(ARtt) ← Vℓ))
            Q_proj = _track!(ts, project_complement_right!(adjoint(Ω_raw), ARtt))
            L_q, Qr_o = lq_compact!(Q_proj)
            _track!(ts, L_q); _track!(ts, Qr_o)
            Qr = _track!(ts, _transpose_front(Qr_o))
            GR = _track!(ts, TransferMatrix(right, H[site], Qr; alg.backend, allocator = alloc) *
                rightenv(envs, site, ψ; alg.backend, allocator = alloc))
            Hac = MPO_AC_Hamiltonian(
                leftenv(envs, site - 1, ψ; alg.backend, allocator = alloc), H[site - 1], GR, alg.backend, alloc
            )
            Y = _track!(ts, Hac * left)

            # orthonormalize the sketched left complement, dropping zero/near-zero singular values and
            # truncating away the oversampling padding
            B = project_complement!(Y, left)
            Q = _track!(ts, _sketched_orth(B, Vℓ, Vk, alg, :left))
            isnothing(Q) && return ψ

            # optimal vectors at site-1
            right_tail = _track!(ts, _transpose_tail(right))
            # embed `_transpose_tail(right)` into the enlarged codomain (zero weight in the new
            # directions), leaving the state unchanged
            nc_space = (codomain(right_tail)[1] ⊕ _lastspace(Q)') ← domain(right_tail)
            nc_pad = _track!(ts, absorb!(zerovector!(similar(right_tail, nc_space)), right_tail))
            nc, Qr2 = lq_compact!(nc_pad)
            _keep!(ts, nc); _track!(ts, Qr2)
            Qr2_front = _keep!(ts, _transpose_front(Qr2))
            AL_exp = _keep!(ts, catdomain(left, Q))

            normalize && normalize!(nc)
            ψ.AC[site] = (nc, Qr2_front)
            ψ.AC[site - 1] = (AL_exp, nc)
            return ψ
        end
    finally
        own_alloc && _release_allocator!(alloc)
    end
end

changebonds(ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs = environments(ψ, H, ψ; storage = MemoryStorage())) =
    changebonds!(copy(ψ), H, alg, envs)

function changebonds!(ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs = environments(ψ, H, ψ; storage = MemoryStorage()))
    allocator = default_allocator(ψ, SerialScheduler())
    try
        for i in 1:(length(ψ) - 1)
            changebond!(i, Val(:right), ψ, H, alg, envs; allocator)
            release_outdated_halves!(envs, ψ, Val(:right), i)
        end
        compact_environments!(
            envs;
            release_retired = environment_storage(envs) isa Union{DiskStorage, HostEnvStorage{DiskStorage}},
        )
        return ψ, envs
    finally
        _release_allocator!(allocator)
    end
end

# Infinite system
# ---------------
function _sketch_left_2site(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    AL_src = ψ.AL[i]
    right = ψ.AR[i + 1]
    return with_temp_scope(_is_device_storage(TensorKit.storagetype(ψ))) do ts
        _keep!(ts, AL_src); _keep!(ts, right)
        AL, C_al, _ = left_gauge(AL_src)
        _track!(ts, AL); _track!(ts, C_al)
        rt_cp = _track!(ts, _transpose_tail(right; copy = true))
        L_ar, ARtt = right_orth!(rt_cp; trunc = notrunc())
        _track!(ts, L_ar); _track!(ts, ARtt)
        compL = fuse(codomain(AL)) ⊖ only(domain(AL))
        compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
        V_avail = infimum(compL, compR)
        dim(V_avail) == 0 && return nothing
        Vℓ, Vk = sketch_space(V_avail, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return nothing
        Ω_raw = _track!(ts, randisometry(storagetype(right), domain(ARtt) ← Vℓ))
        Q_proj = _track!(ts, project_complement_right!(adjoint(Ω_raw), ARtt))
        L_q, Qr_o = lq_compact!(Q_proj)
        _track!(ts, L_q); _track!(ts, Qr_o)
        Qr = _track!(ts, _transpose_front(Qr_o))
        GR = _track!(ts, TransferMatrix(right, H[i + 1], Qr; alg.backend, allocator) * rightenv(envs, i + 1, ψ))
        Hac = MPO_AC_Hamiltonian(leftenv(envs, i, ψ), H[i], GR, alg.backend, allocator)
        Y = _track!(ts, Hac * AL_src)
        B = project_complement!(Y, AL)
        return _keep!(ts, _sketched_orth(B, Vℓ, Vk, alg, :left))
    end
end

function _sketch_right_2site(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    left = ψ.AL[i - 1]
    AR_src = ψ.AR[i]
    return with_temp_scope(_is_device_storage(TensorKit.storagetype(ψ))) do ts
        _keep!(ts, left); _keep!(ts, AR_src)
        AL, C_al, _ = left_gauge(left)
        _track!(ts, AL); _track!(ts, C_al)
        rt_cp = _track!(ts, _transpose_tail(AR_src; copy = true))
        L_ar, ARtt = right_orth!(rt_cp; trunc = notrunc())
        _track!(ts, L_ar); _track!(ts, ARtt)
        compL = fuse(codomain(AL)) ⊖ only(domain(AL))
        compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
        V_avail = infimum(compL, compR)
        dim(V_avail) == 0 && return nothing
        Vℓ, Vk = sketch_space(V_avail, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return nothing
        Ω = _track!(ts, randisometry(storagetype(left), codomain(AL) ← Vℓ))
        Q, R_q = qr_compact!(project_complement!(Ω, AL))
        _track!(ts, Q); _track!(ts, R_q)
        GL = _track!(ts, leftenv(envs, i - 1, ψ) * TransferMatrix(left, H[i - 1], Q; alg.backend, allocator))
        Hac = MPO_AC_Hamiltonian(GL, H[i], rightenv(envs, i, ψ), alg.backend, allocator)
        Y = _track!(ts, Hac * AR_src)
        Y_tail = _track!(ts, _transpose_tail(Y))
        B = project_complement_right!(Y_tail, ARtt)
        return _keep!(ts, _sketched_orth(B, Vℓ, Vk, alg, :right))
    end
end

function _sketch_left_3s(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    AL_src = ψ.AL[i]
    return with_temp_scope(_is_device_storage(TensorKit.storagetype(ψ))) do ts
        _keep!(ts, AL_src)
        AL, C_al, _ = left_gauge(AL_src)
        _track!(ts, AL); _track!(ts, C_al)
        compL = fuse(codomain(AL)) ⊖ only(domain(AL))
        dim(compL) == 0 && return nothing
        T = promote_type(scalartype(ψ), scalartype(H[i]))
        S = TensorKit.similarstoragetype(storagetype(AL_src), T)
        combiner_raw = _track!(ts, _get_combiner(S, right_virtualspace(AL_src), right_virtualspace(H[i])))
        combiner = combiner_raw'
        Vpert = only(only(domain(combiner)))
        V_avail = infimum(compL, Vpert)
        dim(V_avail) == 0 && return nothing
        Vℓ, Vk = sketch_space(V_avail, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return nothing
        Ω = _track!(ts, randisometry(S, Vpert ← Vℓ))
        mpo_ac = MPO_AC_Hamiltonian(leftenv(envs, i, ψ), H[i], combiner, alg.backend, allocator)
        Y0 = _track!(ts, mpo_ac * AL_src)
        Y = _track!(ts, Y0 * Ω)
        _free_now!(ts, Y0)
        B = project_complement!(Y, AL)
        return _keep!(ts, _sketched_orth(B, Vℓ, Vk, alg, :left))
    end
end

function _sketch_right_3s(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    AR_src = ψ.AR[i]
    return with_temp_scope(_is_device_storage(TensorKit.storagetype(ψ))) do ts
        _keep!(ts, AR_src)
        rt_cp = _track!(ts, _transpose_tail(AR_src; copy = true))
        L_ar, ARtt = right_orth!(rt_cp; trunc = notrunc())
        _track!(ts, L_ar); _track!(ts, ARtt)
        compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
        dim(compR) == 0 && return nothing
        T = promote_type(scalartype(ψ), scalartype(H[i]))
        S = TensorKit.similarstoragetype(storagetype(AR_src), T)
        combiner = _track!(ts, _get_combiner(S, left_virtualspace(AR_src), left_virtualspace(H[i])))
        Vpert = only(only(codomain(combiner)))
        V_avail = infimum(compR, Vpert)
        dim(V_avail) == 0 && return nothing
        Vℓ, Vk = sketch_space(V_avail, alg)
        (dim(Vℓ) == 0 || dim(Vk) == 0) && return nothing
        Ω_raw = _track!(ts, randisometry(S, Vpert ← Vℓ))
        combiner_t = _track!(ts, _transpose_front(combiner))
        mpo_ac = MPO_AC_Hamiltonian(combiner_t, H[i], rightenv(envs, i, ψ), alg.backend, allocator)
        Y_raw = _track!(ts, mpo_ac * AR_src)
        Y_full = _track!(ts, _transpose_tail(Y_raw))
        Y = _track!(ts, adjoint(Ω_raw) * Y_full)
        _free_now!(ts, Y_full)
        _free_now!(ts, Y_raw)
        B = project_complement_right!(Y, ARtt)
        return _keep!(ts, _sketched_orth(B, Vℓ, Vk, alg, :right))
    end
end

function _sketched_expand!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs;
        style::Symbol = :three_s,
        noisefactor::Real = eps(real(scalartype(ψ)))^(3 / 4),
        alg_gauge = Defaults.alg_gauge(; dynamic_tols = false),
        wrap::Bool = true,
        envs_policy::Symbol = :reuse_inplace,
        invalidate_on_none::Bool = true
    )
    style in (:three_s, :two_site) || throw(ArgumentError("Unknown SketchedExpand style $style (expected :three_s or :two_site)"))
    allocator = default_allocator(ψ, SerialScheduler())
    sketch_left = style === :two_site ? _sketch_left_2site : _sketch_left_3s
    sketch_right = style === :two_site ? _sketch_right_2site : _sketch_right_3s
    propose_left(i, envs, _) = sketch_left(i, ψ, H, alg, envs, allocator)
    propose_right(i, envs, _) = sketch_right(i, ψ, H, alg, envs, allocator)
    # the two-site variant does not need the extra sweeps for the wrap-around: its proposals
    # are made from the full complement of both neighbouring tensors
    return try
        _two_pass_expand!(
            ψ, H, envs, propose_left, propose_right;
            noisefactor, alg_gauge, wrap, wrap_sweeps = wrap && style === :three_s,
            alg.backend, allocator, envs_policy, invalidate_on_none
        )
    finally
        _release_allocator!(allocator)
    end
end

function changebonds(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand;
        envs_policy::Symbol = :build, kwargs...
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    inner_policy = envs_policy === :build ? :reuse_inplace : envs_policy
    return _with_owned_envs(tmp_envs) do e
        _sketched_expand!(
            copy(ψ), H, alg, e;
            envs_policy = inner_policy, invalidate_on_none = true, kwargs...
        )
    end
end

function changebonds(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs;
        envs_policy::Symbol = _default_envs_policy(ψ, envs), kwargs...
    )
    _validate_envs_policy(envs_policy)
    if envs_policy === :reuse_inplace
        return _sketched_expand!(
            copy(ψ), H, alg, envs;
            envs_policy = :reuse_inplace, invalidate_on_none = true, kwargs...
        )
    end
    work_envs = _clone_envs_for_sweep(envs)
    inner_policy = envs_policy === :none ? :none : :reuse_inplace
    return _with_owned_envs(work_envs) do e
        _sketched_expand!(
            copy(ψ), H, alg, e;
            envs_policy = inner_policy, invalidate_on_none = true, kwargs...
        )
    end
end

function changebonds!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand;
        envs_policy::Symbol = :reuse_inplace, kwargs...
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    return _with_owned_envs(tmp_envs) do e
        _sketched_expand!(ψ, H, alg, e; envs_policy, invalidate_on_none = true, kwargs...)
    end
end

function changebonds!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs;
        envs_policy::Symbol = :reuse_inplace, kwargs...
    )
    _validate_envs_policy(envs_policy)
    if envs_policy === :build
        work_envs = _clone_envs_for_sweep(envs)
        return _with_owned_envs(work_envs) do e
            _sketched_expand!(ψ, H, alg, e; envs_policy = :reuse_inplace, invalidate_on_none = true, kwargs...)
        end
    end
    return _sketched_expand!(ψ, H, alg, envs; envs_policy, invalidate_on_none = true, kwargs...)
end
