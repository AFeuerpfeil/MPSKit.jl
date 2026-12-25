"""
$(TYPEDEF)

An algorithm that expands the given mps as described in
[Zauner-Stauber et al. Phys. Rev. B 97 (2018)](@cite zauner-stauber2018), by selecting the
dominant contributions of a two-site updated MPS tensor, orthogonal to the original ψ.

The expansion is state-preserving: the added directions are connected through a zero block,
so that the expanded state represents the same physical state as the original one (as required
for e.g. TDVP).

!!! note
    `trunc` bounds how much is *added* to each bond, not the total bond dimension that is kept.
    It is applied to the two-site update projected onto the orthogonal complement of the current
    state, so `truncrank(k)` grows every bond by at most `k` — capped by the dimension of the
    local two-site complement, which is why a bond can grow by less than `k`, or not at all.
    The `trunc` of [`SvdCut`](@ref), and of the drivers [`DMRG`](@ref) and [`TDVP`](@ref), has
    the other meaning: it bounds what is *kept*.

!!! note
    The projected block is normalized before the decomposition, so a value-based strategy
    (`trunctol`, `truncerror`) selects a *fraction of the complement weight* rather than an
    absolute error on the state, and the retained fraction does not shrink as the state
    converges. `truncrank` and `truncspace` are the strategies with a robust meaning here.

!!! note
    [`changebonds!`](@ref) is defined for both `FiniteMPS` and infinite/multiline MPS
    (`InfiniteMPS`, `InfiniteMultilineMPS`), and modifies both the state and its environment in
    place. On GPU, prefer `changebonds!` (or `envs_policy = :none`) to avoid holding both the
    old- and new-bond-dimension environments in memory simultaneously.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`changebonds`](@ref) and [`changebonds!`](@ref).
"""
@kwdef struct OptimalExpand{S, B} <: Algorithm
    "algorithm used for the singular value decomposition"
    alg_svd::S = Defaults.alg_svd()

    "[truncation strategy](@extref MatrixAlgebraKit.TruncationStrategy) selecting how many directions are *added* to each bond, rather than how much of the bond is kept"
    trunc::TruncationStrategy

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()
end

function _optimal_expand_bond(ψ, H, envs, bond_idx, AL_i, AR_ip1, alg::OptimalExpand, allocator)
    AC2 = nothing
    VL = nothing
    AR_tail = nothing
    VR = nothing
    tmp = nothing
    intermediate = nothing
    U = nothing
    S = nothing
    Vᴴ = nothing
    al_new = nothing
    ar_new = nothing
    try
        # determine optimal expansion spaces around bond_idx
        AC2 = AC2_projection(bond_idx, ψ, H, ψ, envs; kind = :ACAR, alg.backend, allocator)

        # Use the nullspaces and SVD decomposition to determine the optimal expansion space
        VL = left_null(AL_i)
        AR_tail = _transpose_tail(AR_ip1; copy = true)
        VR = right_null!(AR_tail)
        tmp = adjoint(VL) * AC2
        intermediate = tmp * adjoint(VR)
        nrm = norm(intermediate)
        # skip empty-content bonds; normalizing zero would NaN the SVD
        nrm > eps(real(scalartype(intermediate)))^(3 / 4) && scale!(intermediate, inv(nrm))
        U, S, Vᴴ = svd_trunc!(intermediate; trunc = alg.trunc, alg = alg.alg_svd)

        al_new = VL * U
        ar_new = Vᴴ * VR
        return al_new, ar_new
    finally
        _free_if_owned!(Vᴴ, AL_i, AR_ip1, al_new, ar_new)
        _free_if_owned!(U, AL_i, AR_ip1, al_new, ar_new, Vᴴ)
        _free_if_owned!(S, AL_i, AR_ip1, al_new, ar_new, Vᴴ, U)
        _free_if_owned!(intermediate, AL_i, AR_ip1, al_new, ar_new, Vᴴ, U, S)
        _free_if_owned!(tmp, AL_i, AR_ip1, al_new, ar_new, Vᴴ, U, S, intermediate)
        _free_if_owned!(VR, AL_i, AR_ip1, al_new, ar_new, Vᴴ, U, S, intermediate, tmp)
        _free_if_owned!(AR_tail, AL_i, AR_ip1, al_new, ar_new, Vᴴ, U, S, intermediate, tmp, VR)
        _free_if_owned!(VL, AL_i, AR_ip1, al_new, ar_new, Vᴴ, U, S, intermediate, tmp, VR, AR_tail)
        _free_if_owned!(AC2, AL_i, AR_ip1, al_new, ar_new, Vᴴ, U, S, intermediate, tmp, VR, AR_tail, VL)
    end
end

function _optimal_expand_infinite!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::OptimalExpand, envs,
        envs_policy::Symbol; invalidate_on_none::Bool
    )
    _validate_envs_policy(envs_policy)
    allocator = default_allocator(ψ, SerialScheduler())
    T = eltype(ψ.AL)
    AL′ = similar(ψ.AL)
    AR′ = similar(ψ.AR, tensormaptype(spacetype(T), 1, numind(T) - 1, storagetype(T)))
    try
        for i in 1:length(ψ)
            AL′[i], AR′[i + 1] = _optimal_expand_bond(
                ψ, H, envs, i, ψ.AL[i], ψ.AR[i + 1], alg, allocator
            )
        end
        _expand!(ψ, AL′, AR′)
    finally
        _free_expand_buffers!(AL′, AR′, ψ)
    end
    envs′ = _finish_changebonds_envs(ψ, H, envs, envs_policy; alg.backend, invalidate_on_none)
    return ψ, envs′
end

function _optimal_expand_infinite!(
        ψ::InfiniteMultilineMPS, H, alg::OptimalExpand, envs,
        envs_policy::Symbol; invalidate_on_none::Bool
    )
    _validate_envs_policy(envs_policy)
    allocator = default_allocator(ψ, SerialScheduler())
    TL = eltype(ψ.AL)
    AL′ = PeriodicMatrix{TL}(undef, size(ψ.AL))
    TR = tensormaptype(spacetype(TL), 1, numind(TL) - 1, storagetype(TL))
    AR′ = PeriodicMatrix{TR}(undef, size(ψ.AR))
    try
        for i in 1:size(ψ, 1), j in 1:width(ψ)
            AL′[i, j], AR′[i, j + 1] = _optimal_expand_bond(
                ψ, H, envs, CartesianIndex(i - 1, j), ψ.AL[i, j], ψ.AR[i, j + 1], alg, allocator
            )
        end
        _expand!(ψ, AL′, AR′)
    finally
        _free_expand_buffers!(AL′, AR′, ψ)
    end
    envs′ = _finish_changebonds_envs(ψ, H, envs, envs_policy; alg.backend, invalidate_on_none)
    return ψ, envs′
end

# Simple wrappers to convert between different types of InfiniteMPS.
function changebonds(
        ψ::InfiniteMPS, operator::InfiniteMPO, alg::OptimalExpand;
        envs_policy::Symbol = :build
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, operator, ψ; storage = MemoryStorage(), alg.backend)
    inner_policy = envs_policy === :build ? :reuse_inplace : envs_policy
    return try
        changebonds!(copy(ψ), operator, alg, tmp_envs; envs_policy = inner_policy)
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end
function changebonds(
        ψ::InfiniteMPS, operator::InfiniteMPO, alg::OptimalExpand, envs;
        envs_policy::Symbol = :build
    )
    ψ′, envs′ = changebonds(
        convert(MultilineMPS, ψ), convert(MultilineMPO, operator), alg, Multiline([envs]);
        envs_policy
    )
    return convert(InfiniteMPS, ψ′), only(parent(envs′))
end
function changebonds!(
        ψ::InfiniteMPS, operator::InfiniteMPO, alg::OptimalExpand;
        envs_policy::Symbol = :reuse_inplace
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, operator, ψ; storage = MemoryStorage(), alg.backend)
    return try
        changebonds!(ψ, operator, alg, tmp_envs; envs_policy)
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end
function changebonds!(
        ψ::InfiniteMPS, operator::InfiniteMPO, alg::OptimalExpand, envs;
        envs_policy::Symbol = :reuse_inplace
    )
    ψ′, envs′ = changebonds!(
        convert(MultilineMPS, ψ), convert(MultilineMPO, operator), alg, Multiline([envs]);
        envs_policy
    )
    return convert(InfiniteMPS, ψ′), only(parent(envs′))
end

function changebonds(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::OptimalExpand;
        envs_policy::Symbol = :build
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    inner_policy = envs_policy === :build ? :reuse_inplace : envs_policy
    return try
        _optimal_expand_infinite!(copy(ψ), H, alg, tmp_envs, inner_policy; invalidate_on_none = true)
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end
function changebonds(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::OptimalExpand, envs;
        envs_policy::Symbol = :build
    )
    return _optimal_expand_infinite!(
        copy(ψ), H, alg, envs, envs_policy; invalidate_on_none = false
    )
end
function changebonds!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::OptimalExpand;
        envs_policy::Symbol = :reuse_inplace
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    return try
        _optimal_expand_infinite!(ψ, H, alg, tmp_envs, envs_policy; invalidate_on_none = true)
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end
function changebonds!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::OptimalExpand, envs;
        envs_policy::Symbol = :reuse_inplace
    )
    return _optimal_expand_infinite!(
        ψ, H, alg, envs, envs_policy; invalidate_on_none = true
    )
end

function changebonds(
        ψ::InfiniteMultilineMPS, H, alg::OptimalExpand;
        envs_policy::Symbol = :build
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    inner_policy = envs_policy === :build ? :reuse_inplace : envs_policy
    return try
        _optimal_expand_infinite!(copy(ψ), H, alg, tmp_envs, inner_policy; invalidate_on_none = true)
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end
function changebonds(
        ψ::InfiniteMultilineMPS, H, alg::OptimalExpand, envs;
        envs_policy::Symbol = :build
    )
    return _optimal_expand_infinite!(
        copy(ψ), H, alg, envs, envs_policy; invalidate_on_none = false
    )
end
function changebonds!(
        ψ::InfiniteMultilineMPS, H, alg::OptimalExpand;
        envs_policy::Symbol = :reuse_inplace
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    return try
        _optimal_expand_infinite!(ψ, H, alg, tmp_envs, envs_policy; invalidate_on_none = true)
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end
function changebonds!(
        ψ::InfiniteMultilineMPS, H, alg::OptimalExpand, envs;
        envs_policy::Symbol = :reuse_inplace
    )
    return _optimal_expand_infinite!(
        ψ, H, alg, envs, envs_policy; invalidate_on_none = true
    )
end

# Finite system
# -------------
function changebond!(
        site::Int, ::Val{:right}, ψ::AbstractFiniteMPS, H, alg::OptimalExpand, envs;
        normalize::Bool = true,
        # a sweep that already holds one should pass it: this is called once per site
        allocator = default_allocator(ψ, SerialScheduler()),
    )
    # two-site update from the projected effective Hamiltonian
    AC2 = AC2_projection(site, ψ, H, ψ, envs; alg.backend, allocator)
    return try
        expand_from_projection!(site, Val(:right), ψ, AC2, alg; normalize)
    finally
        _free_if_owned!(AC2)
    end
end
function changebond!(
        site::Int, ::Val{:left}, ψ::AbstractFiniteMPS, H, alg::OptimalExpand, envs;
        normalize::Bool = true,
        # a sweep that already holds one should pass it: this is called once per site
        allocator = default_allocator(ψ, SerialScheduler()),
    )
    # two-site update from the projected effective Hamiltonian
    AC2 = AC2_projection(site - 1, ψ, H, ψ, envs; alg.backend, allocator)
    return try
        expand_from_projection!(site, Val(:left), ψ, AC2, alg; normalize)
    finally
        _free_if_owned!(AC2)
    end
end

"""
    expand_from_projection!(site, direction, ψ, AC2, alg::OptimalExpand; normalize = true)

Expand the bond of `site` in `direction` of `ψ` from `AC2`, the projected two-site update of that
bond, as [`changebond!`](@ref) does after forming it.
"""
function expand_from_projection!(
        site::Int, ::Val{:right}, ψ::AbstractFiniteMPS, AC2, alg::OptimalExpand; normalize::Bool = true
    )
    left = ψ.AC[site]
    right = ψ.AR[site + 1]
    NL = nothing
    right_tail = nothing
    NR = nothing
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

        # select the dominant directions in the complement of the current state
        tmp = adjoint(NL) * AC2
        g2 = tmp * adjoint(NR)
        nrm = norm(g2)
        # nothing to expand here; normalizing a zero g2 would NaN the SVD
        nrm ≤ eps(real(scalartype(g2)))^(3 / 4) && return ψ
        U, S, Vᴴ = svd_trunc!(scale!(g2, inv(nrm)); trunc = alg.trunc, alg = alg.alg_svd)

        # optimal vectors at site+1
        ar_re = Vᴴ * NR
        # embed `left` into the enlarged domain (zero weight in the new directions), leaving the state
        # unchanged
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
        _free_if_owned!(tmp, AC2, NL)
        _free_if_owned!(NR, right, right_tail)
        _free_if_owned!(right_tail, right)
        _free_if_owned!(NL, left)
    end
end
function expand_from_projection!(
        site::Int, ::Val{:left}, ψ::AbstractFiniteMPS, AC2, alg::OptimalExpand; normalize::Bool = true
    )
    left = ψ.AL[site - 1]
    right = ψ.AC[site]
    NL = nothing
    right_tail_cp = nothing
    NR = nothing
    tmp = nothing
    g2 = nothing
    U = nothing
    S = nothing
    Vᴴ = nothing
    Q = nothing
    right_tail = nothing
    nc_pad = nothing
    nc = nothing
    Qr = nothing
    Qr_front = nothing
    AL_exp = nothing
    try
        NL = left_null(left)
        right_tail_cp = _transpose_tail(right; copy = true)
        NR = right_null!(right_tail_cp)

        # select the dominant directions in the complement of the current state
        tmp = adjoint(NL) * AC2
        g2 = tmp * adjoint(NR)
        nrm = norm(g2)
        nrm ≤ eps(real(scalartype(g2)))^(3 / 4) && return ψ
        U, S, Vᴴ = svd_trunc!(scale!(g2, inv(nrm)); trunc = alg.trunc, alg = alg.alg_svd)

        # optimal vectors at site-1
        Q = NL * U
        right_tail = _transpose_tail(right)
        # embed `_transpose_tail(right)` into the enlarged codomain (zero weight in the new
        # directions), leaving the state unchanged
        nc_space = (codomain(right_tail)[1] ⊕ _lastspace(Q)') ← domain(right_tail)
        nc_pad = absorb!(zerovector!(similar(right_tail, nc_space)), right_tail)
        nc, Qr = lq_compact!(nc_pad)
        Qr_front = _transpose_front(Qr)
        AL_exp = catdomain(left, Q)

        normalize && normalize!(nc)
        ψ.AC[site] = (nc, Qr_front)
        ψ.AC[site - 1] = (AL_exp, nc)
        return ψ
    finally
        _free_if_owned!(Qr, Qr_front, nc)
        _free_if_owned!(nc_pad, nc, Qr, Qr_front)
        _free_if_owned!(right_tail, right, nc, Qr, Qr_front)
        _free_if_owned!(Q, AL_exp, left)
        _free_if_owned!(Vᴴ, Q)
        _free_if_owned!(S, Vᴴ)
        _free_if_owned!(U, Q, Vᴴ, S)
        _free_if_owned!(g2, U, S, Vᴴ, tmp)
        _free_if_owned!(tmp, AC2, NL)
        _free_if_owned!(NR, right, right_tail_cp)
        _free_if_owned!(right_tail_cp, right)
        _free_if_owned!(NL, left)
    end
end

changebonds(ψ::AbstractFiniteMPS, H, alg::OptimalExpand, envs = environments(ψ, H, ψ; storage = MemoryStorage())) =
    changebonds!(copy(ψ), H, alg, envs)

function changebonds!(ψ::AbstractFiniteMPS, H, alg::OptimalExpand, envs = environments(ψ, H, ψ; storage = MemoryStorage()))
    for i in 1:(length(ψ) - 1)
        changebond!(i, Val(:right), ψ, H, alg, envs)
        release_outdated_halves!(envs, ψ, Val(:right), i)
    end
    compact_environments!(envs)
    return ψ, envs
end
