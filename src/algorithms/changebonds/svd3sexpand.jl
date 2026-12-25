"""
$(TYPEDEF)

Bond expansion of an `InfiniteMPS` for an `InfiniteMPOHamiltonian` in the spirit of the
strictly single-site DMRG algorithm with subspace expansion (3S): the new directions are read
off the action of the Hamiltonian on the *center* tensor, `H * AC`, projected on the orthogonal
complement of the current state. In contrast to [`SketchedExpand`](@ref), which draws a random
sketch of the complement and folds it into the environment, the range of this projected action
is found with a randomized singular value decomposition with oversampling
(Halko, Martinsson, Tropp, 2011): `H * AC` is multiplied with a random sketch of width
`add_rank + oversampling` and a small SVD of the result selects the `add_rank` dominant
directions, globally across all symmetry sectors.

The sketch is drawn *per symmetry sector* of the perturbation space (the fusion of the virtual
space of `AC` and the MPO), with at most `sketch_per_sector` columns in every sector that can
contribute (`add_rank + oversampling` unless set explicitly), and no random sketch is used
at all in sectors where this width covers the whole sector. Sectors are therefore never missed
by chance (a global sketch would have to draw its sector content at random, and sectors that
carry little weight in the sketch would not be resolved), and the work for the sketch scales
with the number of sectors times the width, while the final selection by singular value is
global. The sketch is drawn from the global random number generator (`Random.default_rng()`),
like the noise padding and the other randomized expansion algorithms of this package, so that
`Random.seed!` makes the algorithm reproducible.

Using `AC` rather than `AL` or `AR` weighs the directions by the Schmidt values of the state,
so that the directions that matter for the energy are selected instead of those that couple to
Schmidt values that are (almost) zero, as can happen for padded or nearly converged bonds.

!!! warning
    The state is **not** preserved, unlike for [`OptimalExpand`](@ref) (and
    [`SketchedExpand`](@ref)): the tensors next to an enlarged bond are padded with random
    noise of size `noisefactor` instead of a zero block, as in the 3S algorithm, so that the
    new directions carry a small but finite weight. The state is thereby changed by an amount
    of order `noisefactor`. Choose `noisefactor` small compared to the accuracy you need (the
    default `1.0e-8` does not visibly change energies) but larger than rounding errors, or
    follow the expansion by an optimization step such as [`VUMPS`](@ref).

Use it to grow the bond dimension of a state in a long-range or mixed-space Hamiltonian (e.g.
a symmetric Hubbard model on a cylinder, where the MPO has a large virtual space), where the
sketched action of `H` on the center tensor is cheaper than the two-site derivative of
[`OptimalExpand`](@ref) and where [`SketchedExpand`](@ref) spends most of its time orthogonalizing
a sketch of the complement. Prefer [`OptimalExpand`](@ref) for small physical and virtual spaces,
where the exact expansion is cheap, or when the state has to be strictly unchanged, and
[`SketchedExpand`](@ref) if you need the expansion to be state preserving at single-site cost.

`trunc`-like control is given by `add_rank`: at most this many directions are added to every
bond *in each of the two passes* (the left-to-right pass enlarges the `AL`, the right-to-left
pass the `AR`), so a bond can grow by up to `2 * add_rank`; fewer are added if the projected action is smaller than the singular value tolerance or if the
orthogonal complement is not large enough.

Only defined for `InfiniteMPS` with an `InfiniteMPOHamiltonian`, through [`changebonds`](@ref)
and [`changebonds!`](@ref). The non-mutating method leaves the environments of the caller
alone; the environments that are returned keep the storage of the input environments.

# Fields

$(TYPEDFIELDS)

# See also

[`OptimalExpand`](@ref), [`SketchedExpand`](@ref)

# References

* [Hubig et al. Phys. Rev. B 91, 155115 (2015)](@cite hubig2015)
* [Halko et al. SIAM Rev. 53, 217 (2011)](@cite halko2011)
"""
@kwdef struct SVD3SExpand{S, G, B} <: Algorithm
    "maximal number of directions added to each bond in each of the two passes (up to twice this in total), selected by singular value across all symmetry sectors"
    add_rank::Int = 32

    "number of extra sketch columns drawn beyond the target rank (randomized range finder oversampling)"
    oversampling::Int = 10

    "maximal number of sketch columns in each symmetry sector; `0` selects `add_rank + oversampling`"
    sketch_per_sector::Int = 0

    "absolute singular value tolerance below which directions are not added"
    svd_atol::Float64 = 1.0e-13

    "relative (to the largest) singular value tolerance below which directions are not added"
    svd_rtol::Float64 = 1.0e-12

    "size of the random noise with which the neighbouring tensors are padded; the state changes by about this much"
    noisefactor::Float64 = 1.0e-8

    "continue the sweep around the unit cell until all tensors have full rank, and update the environment at its boundary"
    wrap::Bool = true

    "algorithm used for the singular value decompositions"
    alg_svd::S = Defaults.alg_svd()

    "algorithm used to regauge the state after each pass"
    alg_gauge::G = Defaults.alg_gauge(; dynamic_tols = false)

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()
end

# width of the sketch in each symmetry sector
sketch_width(alg::SVD3SExpand) =
    alg.sketch_per_sector > 0 ? alg.sketch_per_sector : alg.add_rank + alg.oversampling

"""
    range_sketch(T, Vpert, Vavail, alg::SVD3SExpand) -> Ω or nothing

Random sketch `Ω: Vpert ← Vℓ` used to find the range of an operator on `Vpert`, restricted to the
sectors of `Vavail ⊆ Vpert` (those that can contribute) and at most `sketch_width(alg)` columns
in each. Returns `nothing` if the sketch would not reduce anything, and the operator can be
used as is.
"""
function range_sketch(::Type{T}, Vpert, Vavail, alg::SVD3SExpand) where {T}
    width = sketch_width(alg)
    Vℓ = typeof(Vpert)(c => min(dim(Vavail, c), width) for c in sectors(Vavail))
    dim(Vℓ) == 0 && return nothing
    Vℓ == Vpert && return nothing
    Ω = randisometry(T, Vpert ← Vℓ)
    # an isometry `Vpert_c ← Vℓ_c` shrinks the singular values in sector `c` by about
    # `sqrt(dim(Vℓ, c) / dim(Vpert, c))`, which differs between sectors; undo this so that the
    # global selection by singular value compares like with like
    for (c, b) in blocks(Ω)
        scale!(b, sqrt(dim(Vpert, c) / dim(Vℓ, c)))
    end
    return Ω
end

# keep the dominant singular directions of the projected action `B`, from which the singular
# vectors on the side of `side` (`:left` or `:right`) are returned
function _select_directions(B, alg::SVD3SExpand, side::Symbol)
    nrm = norm(B)
    nrm <= eps(real(scalartype(B)))^(3 / 4) && return nothing
    trunc = truncrank(alg.add_rank) & trunctol(; atol = alg.svd_atol, rtol = alg.svd_rtol)
    U, S, Vᴴ, _ = svd_trunc!(B; trunc, alg = _resolve_svd_alg(alg.alg_svd, B))
    Q = side === :left ? U : Vᴴ
    other = side === :left ? Vᴴ : U
    _free_if_owned!(other, Q)
    _free_if_owned!(S, Q)
    if dim(side === :left ? domain(Q) : codomain(Q)) == 0
        _free_if_owned!(Q)
        return nothing
    end
    return Q
end

function _svd3s_left(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SVD3SExpand, envs, AC, allocator)
    AL = ψ.AL[i]
    compL = fuse(codomain(AL)) ⊖ only(domain(AL))
    dim(compL) == 0 && return nothing
    T = promote_type(scalartype(ψ), scalartype(H[i]))
    combiner_raw = _get_combiner(T, right_virtualspace(AL), right_virtualspace(H[i]))
    combiner = combiner_raw'
    Vpert = only(only(domain(combiner)))
    Vavail = infimum(compL, Vpert)
    dim(Vavail) == 0 && return nothing
    Y0 = nothing
    Y = nothing
    Ω = nothing
    AL_iso = nothing
    C_iso = nothing
    Q = nothing
    try
        mpo_ac = MPO_AC_Hamiltonian(leftenv(envs, i, ψ), H[i], combiner, alg.backend, allocator)
        Y0 = mpo_ac * AC
        Ω = range_sketch(T, Vpert, Vavail, alg)
        if isnothing(Ω)
            Y = Y0
        else
            Y = Y0 * Ω
            _free_if_owned!(Y0, Y, AC, AL)
            Y0 = nothing
        end
        # the neighbouring tensors are padded with noise, so `AL` is only approximately isometric
        AL_iso, C_iso, _ = left_gauge(AL)
        Q = _select_directions(project_complement!(Y, AL_iso), alg, :left)
        return Q
    finally
        _free_if_owned!(C_iso, Q, AL)
        _free_if_owned!(AL_iso, Q, AL)
        _free_if_owned!(Y, Q, AC, AL)
        _free_if_owned!(Y0, Q, Y, AC, AL)
        _free_if_owned!(Ω, Q)
        _free_if_owned!(combiner_raw, Q)
    end
end

function _svd3s_right(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SVD3SExpand, envs, AC, allocator)
    AR = ψ.AR[i]
    ARtt = _transpose_tail(AR)
    compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
    if dim(compR) == 0
        _free_if_owned!(ARtt, AR)
        return nothing
    end
    T = promote_type(scalartype(ψ), scalartype(H[i]))
    combiner = _get_combiner(T, left_virtualspace(AR), left_virtualspace(H[i]))
    Vpert = only(only(codomain(combiner)))
    Vavail = infimum(compR, Vpert)
    if dim(Vavail) == 0
        _free_if_owned!(ARtt, AR)
        return nothing
    end
    combiner_t = nothing
    Y_raw = nothing
    Y0 = nothing
    Y = nothing
    Ω = nothing
    L_iso = nothing
    AR_iso = nothing
    Q = nothing
    try
        combiner_t = _transpose_front(combiner)
        mpo_ac = MPO_AC_Hamiltonian(combiner_t, H[i], rightenv(envs, i, ψ), alg.backend, allocator)
        Y_raw = mpo_ac * AC
        Y0 = _transpose_tail(Y_raw)
        # the same sketch as on the left, applied from the other side
        Ω = range_sketch(T, Vpert, Vavail, alg)
        if isnothing(Ω)
            Y = Y0
        else
            Y = adjoint(Ω) * Y0
            _free_if_owned!(Y0, Y, Y_raw, AC, AR)
            _free_if_owned!(Y_raw, Y, AC, AR)
            Y0 = nothing
            Y_raw = nothing
        end
        L_iso, AR_iso = right_orth(ARtt; alg = _resolve_orth_alg(Defaults.alg_orth(), ARtt))
        Q = _select_directions(project_complement_right!(Y, AR_iso), alg, :right)
        return Q
    finally
        _free_if_owned!(AR_iso, Q, AR, ARtt)
        _free_if_owned!(L_iso, Q, AR)
        _free_if_owned!(Y, Q, AC, AR)
        _free_if_owned!(Y0, Q, Y, Y_raw, AC, AR)
        _free_if_owned!(Y_raw, Q, Y, AC, AR)
        _free_if_owned!(Ω, Q)
        _free_if_owned!(combiner_t, combiner, Q)
        _free_if_owned!(combiner, Q)
        _free_if_owned!(ARtt, AR, Q)
    end
end

function _svd3s_expand!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SVD3SExpand, envs;
        envs_policy::Symbol = :reuse_inplace, invalidate_on_none::Bool = true,
        shared_caller_envs = nothing
    )
    allocator = default_allocator(ψ, SerialScheduler())
    propose_left(i, envs, AC) = _svd3s_left(i, ψ, H, alg, envs, AC[i], allocator)
    propose_right(i, envs, AC) = _svd3s_right(i, ψ, H, alg, envs, AC[i], allocator)
    # the center tensors are expanded along with the state: they carry the Schmidt weights
    return _two_pass_expand!(
        ψ, H, envs, propose_left, propose_right;
        make_work = ψ -> copy.(ψ.AC), alg.noisefactor, alg.alg_gauge, alg.wrap,
        alg.backend, allocator, envs_policy, invalidate_on_none, shared_caller_envs
    )
end

function changebonds(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SVD3SExpand;
        envs_policy::Symbol = :build
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    inner_policy = envs_policy === :build ? :reuse_inplace : envs_policy
    return try
        _svd3s_expand!(
            copy(ψ), H, alg, tmp_envs;
            envs_policy = inner_policy, invalidate_on_none = true
        )
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end

function changebonds(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SVD3SExpand, envs;
        envs_policy::Symbol = :build
    )
    _validate_envs_policy(envs_policy)
    if envs_policy === :reuse_inplace
        return _svd3s_expand!(
            copy(ψ), H, alg, envs;
            envs_policy = :reuse_inplace, invalidate_on_none = true
        )
    end
    # Shallow-clone for `MemoryStorage` (avoiding GPU tensor deepcopy); `deepcopy` for
    # `DiskStorage`/`HostEnvStorage` so each environment owns its backing storage.
    shared = (envs isa InfiniteEnvironments && envs.storage isa MemoryStorage) ? envs : nothing
    work_envs = _clone_envs_for_sweep(envs)
    inner_policy = envs_policy === :none ? :none : :reuse_inplace
    return try
        _svd3s_expand!(
            copy(ψ), H, alg, work_envs;
            envs_policy = inner_policy, invalidate_on_none = true,
            shared_caller_envs = shared
        )
    catch
        _release_unshared_envs!(work_envs, shared)
        rethrow()
    end
end

function changebonds!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SVD3SExpand;
        envs_policy::Symbol = :reuse_inplace
    )
    _validate_envs_policy(envs_policy)
    tmp_envs = environments(ψ, H, ψ; storage = MemoryStorage(), alg.backend)
    return try
        _svd3s_expand!(ψ, H, alg, tmp_envs; envs_policy, invalidate_on_none = true)
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end

function changebonds!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SVD3SExpand, envs;
        envs_policy::Symbol = :reuse_inplace
    )
    return _svd3s_expand!(ψ, H, alg, envs; envs_policy, invalidate_on_none = true)
end
