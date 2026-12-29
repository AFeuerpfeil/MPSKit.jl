println("
-----------------------------
|   Changebonds tests       |
-----------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using TensorKit
using TensorKit: ℙ
using Random
using TensorKitTensors.HubbardOperators: e_hopping, ud_num
using TensorKitTensors.SpinOperators: S_exchange

spacelist = if fast_tests
    [(ℙ^4, ℙ^3)]
else
    [(ℙ^4, ℙ^3), (Rep[SU₂](1 => 1), Rep[SU₂](0 => 2, 1 => 2, 2 => 1))]
end
maxbond(ψ) = maximum(i -> dim(left_virtualspace(ψ, i)), 2:length(ψ))

@testset "MPO $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    H0 = InfiniteMPOHamiltonian(PeriodicVector(fill(pspace, 1)), (1, 2) => nn)
    Δt = 0.1
    expH = make_time_mpo(H0, Δt, WII())

    O = MPSKit.DenseMPO(expH)
    Op = periodic_boundary_conditions(O, 10)
    Op′ = changebonds(Op, SvdCut(; trunc = truncrank(5)))

    @test dim(space(Op′[5], 1)) < dim(space(Op[5], 1))
end

@testset "InfiniteMPS $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    H0 = InfiniteMPOHamiltonian(PeriodicVector(fill(pspace, 1)), (1, 2) => nn)

    # test rand_expand
    for unit_cell_size in 2:3
        H = repeat(H0, unit_cell_size)
        state = InfiniteMPS(fill(pspace, unit_cell_size), fill(Dspace, unit_cell_size))

        state_re = changebonds(
            state, RandExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
        )
        @test dot(state, state_re) ≈ 1 atol = 1.0e-8
    end
    # test optimal_expand
    for unit_cell_size in 2:3
        H = repeat(H0, unit_cell_size)
        state = InfiniteMPS(fill(pspace, unit_cell_size), fill(Dspace, unit_cell_size))

        state_oe, _ = changebonds(
            state, H, OptimalExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
        )
        @test dot(state, state_oe) ≈ 1 atol = 1.0e-8
    end
    # test VUMPSSvdCut
    for unit_cell_size in [1, 2, 3, 4]
        H = repeat(H0, unit_cell_size)
        state = InfiniteMPS(fill(pspace, unit_cell_size), fill(Dspace, unit_cell_size))

        state_vs, _ = changebonds(state, H, VUMPSSvdCut(; trunc = notrunc()))
        @test dim(left_virtualspace(state, 1)) < dim(left_virtualspace(state_vs, 1))

        state_vs_tr = changebonds(state_vs, SvdCut(; trunc = truncrank(dim(Dspace))))
        @test dim(right_virtualspace(state_vs_tr, 1)) < dim(right_virtualspace(state_vs, 1))
    end
end

@testset "FiniteMPS $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    #random nn interaction
    L = 10
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    H = FiniteMPOHamiltonian(fill(pspace, L), (i, i + 1) => nn for i in 1:(L - 1))

    state = FiniteMPS(L, pspace, Dspace)

    state_re = changebonds(
        state, RandExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
    )
    @test maxbond(state_re) > maxbond(state)
    @test dot(state, state_re) ≈ 1 atol = 1.0e-8

    state_oe, _ = changebonds(
        state, H, OptimalExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
    )
    @test maxbond(state_oe) > maxbond(state)
    @test dot(state, state_oe) ≈ 1 atol = 1.0e-8

    state_se, _ = changebonds(
        state, H,
        SketchedExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)), oversampling = 4)
    )
    @test maxbond(state_se) > maxbond(state)
    @test dot(state, state_se) ≈ 1 atol = 1.0e-8

    state_tr = changebonds(state_oe, SvdCut(; trunc = truncrank(dim(Dspace))))
    @test dim(left_virtualspace(state_tr, 5)) < dim(left_virtualspace(state_oe, 5))
end

# Regression: CBE expanders must not crash on bonds with no expansion content. A charged
# single-particle fermionic (fℤ₂-graded) state carries only one parity sector on the bonds away
# from the particle, so the projected two-site update `adjoint(NL) * AC2 * adjoint(NR)` is
# *structurally exactly zero* there. `OptimalExpand`/`RandExpand` used to `normalize!` that zero
# tensor, producing NaNs that crashed the SVD (`ArgumentError: invalid argument #4 to LAPACK
# call`); they must instead skip such bonds, leaving the state unchanged.
@testset "CBE zero-content bonds (graded)" begin
    L = 6
    H = kitaev_model(ComplexF64, Trivial; t = 1.0, mu = 0, Delta = 0, L = L)
    P = physicalspace(H)[1]
    S = typeof(P)
    Vtriv = unitspace(P)
    Vodd = S(c => dim(P, c) for c in sectors(P) if !isone(c))
    # single particle created on the last site: interior bonds carry only the even sector, so
    # the expansion content on them is exactly zero
    state = FiniteMPS(
        [isometry(ComplexF64, (k <= L ? Vtriv : Vodd) ⊗ P, (k < L ? Vtriv : Vodd)) for k in 1:L]
    )

    state_oe, _ = changebonds(state, H, OptimalExpand(; trunc = truncrank(2)))
    @test abs(dot(state, state_oe)) ≈ 1 atol = 1.0e-8

    state_re = changebonds(state, RandExpand(; trunc = truncrank(2)))
    @test abs(dot(state, state_re)) ≈ 1 atol = 1.0e-8
end

@testset "SketchedExpand U(1) rank-deficient blocks and isometricity" begin
    Random.seed!(4321)
    L = 6
    H_heis = heisenberg_XXX(ComplexF64, U1Irrep; spin = 1 // 2, L)
    P = physicalspace(H_heis, 1)
    h_ex = S_exchange(ComplexF64, U1Irrep; spin = 1 // 2)
    # Decoupled Hamiltonian leaves interior bonds with zero expansion content
    H_dec = FiniteMPOHamiltonian(fill(P, L), (1, 2) => h_ex, (5, 6) => h_ex)

    # Multi-sector U(1) state with unequal left/right complements and a product-like state
    Vs_multi = [
        U1Space(-1 // 2 => 1, 1 // 2 => 1),
        U1Space(-1 => 1, 0 => 1, 1 => 1),
        U1Space(-1 // 2 => 1, 1 // 2 => 1),
        U1Space(-1 => 1, 0 => 1, 1 => 1),
        U1Space(-1 // 2 => 1, 1 // 2 => 1),
    ]
    ψ_multi = FiniteMPS(rand, ComplexF64, fill(P, L), Vs_multi)
    Vs_neel = [U1Space((isodd(i) ? 1 // 2 : 0) => 1) for i in 1:(L - 1)]
    ψ_neel = FiniteMPS(ComplexF64, fill(P, L), Vs_neel)

    function check_isometric(ψ)
        for i in 1:length(ψ)
            AL = ψ.AL[i]
            @test AL' * AL ≈ id(only(domain(AL))) atol = 1.0e-12
            ARt = MPSKit._transpose_tail(ψ.AR[i])
            @test ARt * ARt' ≈ id(only(codomain(ARt))) atol = 1.0e-12
        end
    end

    for (ψ, H) in ((ψ_multi, H_dec), (ψ_multi, H_heis), (ψ_neel, H_heis)), oversampling in (0, 4)
        alg = SketchedExpand(; trunc = truncrank(4), oversampling)
        ψ_r, = changebonds(ψ, H, alg)
        @test norm(ψ_r) ≈ 1
        @test abs(dot(ψ, ψ_r)) ≈ 1 atol = 1.0e-8
        check_isometric(ψ_r)

        # Also exercise the :left changebond! sweep directly
        ψ_l = copy(ψ)
        envs_l = environments(ψ_l, H, ψ_l; storage = MPSKit.MemoryStorage())
        for site in length(ψ_l):-1:2
            MPSKit.changebond!(site, Val(:left), ψ_l, H, alg, envs_l)
        end
        @test norm(ψ_l) ≈ 1
        @test abs(dot(ψ, ψ_l)) ≈ 1 atol = 1.0e-8
        check_isometric(ψ_l)

        # And CBE-TDVP which alternates right/left expansion sweeps
        ψ_t, = timestep(ψ, H, 0.0, 0.05, TDVP(; alg_expand = alg, trunc = truncrank(8)))
        @test norm(ψ_t) ≈ 1
        check_isometric(ψ_t)
    end

    # Explicit `alg_orth` variants: MatrixAlgebraKit forbids passing `trunc` alongside
    # `AbstractAlgorithm`, `:qr`, `:lq`, or `:polar`, whereas SVD-based algorithms must work
    # both with and without oversampling.
    for (alg_orth, oversamplings) in (
            (MPSKit.Defaults.alg_orth(), (0,)),
            (MPSKit.Defaults.alg_svd(), (0, 2)),
            (:svd, (0, 2)),
            (:polar, (0,)),
        ), oversampling in oversamplings
        alg = SketchedExpand(; trunc = truncrank(4), oversampling, alg_orth)
        ψ_r, = changebonds(ψ_multi, H_heis, alg)
        @test norm(ψ_r) ≈ 1
        @test abs(dot(ψ_multi, ψ_r)) ≈ 1 atol = 1.0e-8
        check_isometric(ψ_r)

        ψ_l = copy(ψ_multi)
        envs_l = environments(ψ_l, H_heis, ψ_l; storage = MPSKit.MemoryStorage())
        for site in length(ψ_l):-1:2
            MPSKit.changebond!(site, Val(:left), ψ_l, H_heis, alg, envs_l)
        end
        @test norm(ψ_l) ≈ 1
        @test abs(dot(ψ_multi, ψ_l)) ≈ 1 atol = 1.0e-8
        check_isometric(ψ_l)
    end

    # Directional algorithms (`:qr` for :left, `:lq` for :right) and explicit oversampling guard
    ψ_qr = copy(ψ_multi)
    envs_qr = environments(ψ_qr, H_heis, ψ_qr; storage = MPSKit.MemoryStorage())
    MPSKit.changebond!(
        3, Val(:left), ψ_qr, H_heis,
        SketchedExpand(; trunc = truncrank(4), oversampling = 0, alg_orth = :qr), envs_qr
    )
    @test norm(ψ_qr) ≈ 1
    check_isometric(ψ_qr)

    ψ_lq = copy(ψ_multi)
    envs_lq = environments(ψ_lq, H_heis, ψ_lq; storage = MPSKit.MemoryStorage())
    MPSKit.changebond!(
        3, Val(:right), ψ_lq, H_heis,
        SketchedExpand(; trunc = truncrank(4), oversampling = 0, alg_orth = :lq), envs_lq
    )
    @test norm(ψ_lq) ≈ 1
    check_isometric(ψ_lq)

    @test_throws ArgumentError changebonds(
        ψ_multi, H_heis,
        SketchedExpand(; trunc = truncrank(1), oversampling = 2, alg_orth = MPSKit.Defaults.alg_orth())
    )
end

# density-matrix-style MPS: each site carries two physical legs (ket ⊗ bra). The operator-free
# bond-change algorithms (`RandExpand` expansion, `SvdCut` truncation) must handle the extra
# physical leg. Operator-based expanders (`OptimalExpand`/`SketchedExpand`) make use of a
# one-sided MPO application on the first physical leg.
density_matrix_spacelist = if fast_tests
    [(ℙ^2 ⊗ (ℙ^2)', ℙ^6)]
else
    [
        (ℙ^2 ⊗ (ℙ^2)', ℙ^6),
        (Rep[SU₂](1 // 2 => 1) ⊗ Rep[SU₂](1 // 2 => 1)', Rep[SU₂](0 => 4, 1 => 3)),
    ]
end

@testset "Density-matrix FiniteMPS $(spacetype(pcomp))" for (pcomp, Dspace) in density_matrix_spacelist
    Random.seed!(2468)
    L = 8

    ψ = FiniteMPS(rand, ComplexF64, fill(pcomp, L), Dspace)
    @test numind(ψ.AC[L ÷ 2]) == 4    # two physical legs + two virtual legs

    # RandExpand grows the bond while preserving the state (norm-preserving expansion)
    ψ_re = changebonds(ψ, RandExpand(; trunc = truncrank(dim(Dspace) * 2)))
    @test numind(ψ_re.AC[L ÷ 2]) == 4
    @test abs(dot(ψ, ψ_re)) ≈ 1 atol = 1.0e-8
    @test maxbond(ψ_re) > maxbond(ψ)

    # SvdCut truncates the enlarged bond back down, leaving a normalized state
    ψ_tr = changebonds(ψ_re, SvdCut(; trunc = truncrank(dim(Dspace))))
    @test maxbond(ψ_tr) < maxbond(ψ_re)
    @test abs(dot(ψ, ψ_tr)) ≈ 1 atol = 1.0e-8

    # use random time-evolution MPO to test operator-based expanders
    pspace = pcomp[1]
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    H = FiniteMPOHamiltonian(fill(pspace, L), (i, i + 1) => nn for i in 1:(L - 1))
    beta = 0.1
    O = make_time_mpo(H, beta, TaylorCluster(; N = 2); imaginary_evolution = true)

    ψ_oe, _ = changebonds(
        ψ, O, OptimalExpand(; trunc = truncrank(dim(Dspace) * 2))
    )
    @test maxbond(ψ_oe) > maxbond(ψ)
    @test dot(ψ, ψ_oe) ≈ 1 atol = 1.0e-8

    ψ_se, _ = changebonds(
        ψ, O,
        SketchedExpand(; trunc = truncrank(dim(Dspace) * 2), oversampling = 4)
    )
    @test maxbond(ψ_se) > maxbond(ψ)
    @test dot(ψ, ψ_se) ≈ 1 atol = 1.0e-8
end

@testset "MultilineMPS $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    o = rand(ComplexF64, pspace * pspace, pspace * pspace)
    mpo = MultilineMPO(o)

    t = rand(ComplexF64, Dspace * pspace, Dspace)
    state = MultilineMPS(fill(t, 1, 1))

    state_re = changebonds(
        state, RandExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
    )
    @test dot(state, state_re) ≈ 1 atol = 1.0e-8

    state_oe, _ = changebonds(
        state, mpo, OptimalExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
    )
    @test dot(state, state_oe) ≈ 1 atol = 1.0e-8

    state_tr = changebonds(state_oe, SvdCut(; trunc = truncrank(dim(Dspace))))

    @test dim(left_virtualspace(state_tr, 1, 1)) < dim(left_virtualspace(state_oe, 1, 1))
end

# Regression: the `FiniteMPO` `SvdCut` sweep used to absorb `S * Vᴴ` into the next site without
# renormalizing, so the carried gauge tensor grew by `sqrt(dim(P))` per site. Once its singular
# values passed `sqrt(floatmax)`, `TensorKit`'s block-wise norm overflowed and a relative `trunc`
# discarded *every* singular value, silently returning a zero operator.
@testset "SvdCut scale overflow (long FiniteMPO)" begin
    Random.seed!(1234)
    pspace = ℙ^16
    L = 300    # (sqrt(dim(P)))^L must exceed sqrt(floatmax) to trigger the old overflow
    h = rand(ComplexF64, pspace, pspace)
    h += h'
    nn = h ⊗ h    # keep the term low-rank so that the dense MPO stays small at this length
    H = FiniteMPOHamiltonian(fill(pspace, L), (i, i + 1) => nn for i in 1:(L - 1))

    O = MPSKit.DenseMPO(H)
    O′ = changebonds(O, SvdCut(; trunc = trunctol(; rtol = 1.0e-12)))

    @test all(i -> dim(left_virtualspace(O′, i)) > 0, 1:L)
    @test maxbond(O′) == maxbond(O)

    ψ = FiniteMPS(rand, ComplexF64, L, pspace, ℙ^4)
    @test expectation_value(ψ, O′) ≈ expectation_value(ψ, O) rtol = 1.0e-12
end

# Regression: `changebonds(::FiniteMPOHamiltonian, ::SvdCut)` threw a `BoundsError` for any
# Hamiltonian with long-range terms — a star geometry leaves entirely zero rows/columns in the
# Jordan `B`/`C` blocks, and adding such a `SparseBlockTensorMap` into a dense `BlockTensorMap`
# tripped over the structurally absent entries.
@testset "SvdCut on long-range FiniteMPOHamiltonian" begin
    Random.seed!(4321)
    pspace = ℙ^2
    L = 8
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    # every site couples to a single centre site, so all channels are proportional and compressible
    centre = L ÷ 2
    H = FiniteMPOHamiltonian(
        fill(pspace, L), (min(i, centre), max(i, centre)) => nn for i in 1:L if i != centre
    )

    H′ = changebonds(H, SvdCut(; trunc = trunctol(; rtol = 1.0e-12)))
    @test maxbond(H′) < maxbond(H)

    ψ = FiniteMPS(rand, ComplexF64, L, pspace, ℙ^4)
    @test expectation_value(ψ, H′) ≈ expectation_value(ψ, H) rtol = 1.0e-10

    # operators with a non-zero trace lost precision geometrically with distance in v0.14.0 (#550)
    pspace = ℂ^4
    L = 30
    n = TensorMap(ComplexF64[1 0 0 0; 0 0 0 0; 0 0 1 0; 0 0 0 0], pspace ← pspace)
    H = FiniteMPOHamiltonian(fill(pspace, L), (5, 25) => n ⊗ n)

    H′ = changebonds(H, SvdCut(; trunc = trunctol(; rtol = 0.0)))
    ψ = FiniteMPS(rand, ComplexF64, L, pspace, ℂ^8)
    @test expectation_value(ψ, H′) ≈ expectation_value(ψ, H) rtol = 1.0e-10
end

@testset "SvdCut on InfiniteMPOHamiltonian $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    Random.seed!(2468)
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    L = 3
    lattice = PeriodicVector(fill(pspace, L))
    H0 = InfiniteMPOHamiltonian(lattice, (i, i + 1) => nn for i in 1:L) +
        InfiniteMPOHamiltonian(lattice, (i, i + 2) => 0.5^i * nn for i in 1:L)
    # adding the terms twice duplicates every interaction channel
    H = H0 + 2 * H0
    ψ = InfiniteMPS(rand, ComplexF64, fill(pspace, L), fill(Dspace, L))

    H′ = changebonds(H, SvdCut(; trunc = trunctol(; atol = 1.0e-12)))
    @test all(i -> dim(right_virtualspace(H′[i])) ≤ dim(right_virtualspace(H0[i])), 1:L)
    @test expectation_value(ψ, H′) ≈ expectation_value(ψ, H) rtol = 1.0e-10

    # exponentially decaying interactions, written out as explicit terms
    Z = rand(ComplexF64, pspace, pspace)
    Z += Z'
    H_exp = InfiniteMPOHamiltonian(PeriodicVector([pspace]), (1, 1 + r) => 0.5^r * (Z ⊗ Z) for r in 1:20)
    H_exp′ = changebonds(H_exp, SvdCut(; trunc = trunctol(; rtol = 1.0e-5)))
    @test dim(right_virtualspace(H_exp′[1])) < dim(right_virtualspace(H_exp[1]))
    ψ1 = InfiniteMPS(rand, ComplexF64, [pspace], [Dspace])
    @test expectation_value(ψ1, H_exp′) ≈ expectation_value(ψ1, H_exp) rtol = 1.0e-4

    # purely on-site terms have no channels to compress
    H_onsite = InfiniteMPOHamiltonian(PeriodicVector([pspace]), (1,) => Z)
    @test expectation_value(ψ1, changebonds(H_onsite, SvdCut(; trunc = truncrank(0)))) ≈
        expectation_value(ψ1, H_onsite)
end

# Regression: RandExpand used to be able to introduce a NaN entanglement entropy.
@testset "RandExpand does not introduce NaN entropy" begin
    ψ = InfiniteMPS([ℂ^2], [ℂ^5])
    ψ = changebonds(ψ, RandExpand(; trunc = truncrank(2)))
    @test !isnan(sum(entropy(ψ)))
    @test !isnan(sum(entropy(ψ, 2)))
end

# Regression: changebonds on an InfiniteMPS with a >1 unit cell and per-site distinct bond
# dimensions used to error.
@testset "changebonds with non-uniform unit cells" begin
    ψ = InfiniteMPS([ℂ^2, ℂ^2, ℂ^2], [ℂ^2, ℂ^3, ℂ^4])
    H = repeat(transverse_field_ising(), 3)
    ψ1, envs = changebonds(ψ, H, OptimalExpand(; trunc = truncrank(2)))
    @test ψ1 isa InfiniteMPS
    @test norm(ψ1) ≈ 1

    ψ2 = changebonds(ψ, RandExpand(; trunc = truncrank(2)))
    @test ψ2 isa InfiniteMPS
    @test norm(ψ2) ≈ 1

    ψ3, = changebonds(ψ, H, SketchedExpand(; trunc = truncrank(2)); style = :three_s)
    @test ψ3 isa InfiniteMPS
    @test norm(ψ3) ≈ 1
    @test all(i -> MPSKit.isfullrank(ψ3.AL[i]) && MPSKit.isfullrank(ψ3.AR[i]), 1:3)
end

@testset "finite changebonds! with environments: $name, $kind" for (name, alg) in [
            "SvdCut" => SvdCut(; trunc = truncrank(3)),
            "RandExpand" => RandExpand(; trunc = truncrank(2)),
        ], kind in (:single, :lazysum, :linearcombination)
    L = 6
    H₁ = transverse_field_ising(; g = 1.5, L)
    H₂ = transverse_field_ising(; g = 0.5, L)
    H = kind === :single ? H₁ : kind === :lazysum ? LazySum([H₁, H₂]) :
        MPSKit.LinearCombination((H₁, H₂), (1.0, 0.5))
    ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^6)
    envs = environments(ψ, H, ψ)
    subenvs(e) = kind === :single ? (e,) : e.envs
    # fill the caches, such that there is something to invalidate
    foreach(e -> (leftenv(e, L, ψ); rightenv(e, 1, ψ)), subenvs(envs))

    ψ′, envs′ = changebonds!(ψ, H, alg, envs)
    @test ψ′ === ψ
    @test envs′ === envs
    for (e, fresh) in zip(subenvs(envs), subenvs(environments(ψ, H, ψ))), i in 1:L
        @test leftenv(e, i, ψ) ≈ leftenv(fresh, i, ψ)
        @test rightenv(e, i, ψ) ≈ rightenv(fresh, i, ψ)
    end

    # the out-of-place form builds new environments
    ϕ, ϕenvs = changebonds(ψ, H, alg, envs)
    @test ϕenvs !== envs
end

@testset "MultilineMPS changebonds! with RandExpand" begin
    O = convert(MultilineMPO, classical_ising())
    ψ = convert(MultilineMPS, InfiniteMPS([ℂ^2], [ℂ^4]))
    envs = environments(ψ, O, ψ)
    ψ′, envs′ = changebonds!(ψ, O, RandExpand(; trunc = truncrank(2)), envs)
    @test envs′ === envs
    @test dim(left_virtualspace(ψ′[1], 1)) > 4
    @test leading_eigenvalue(ψ′, O, envs′) ≈ leading_eigenvalue(ψ′, O)
end

# SVD3SExpand
# -----------
# Hamiltonians with next-nearest neighbour terms (so the MPO has a nontrivial virtual space with
# identity strings), for a trivial symmetry, bosonic SU(2) (spin 1) and fermionic SU(2) (Hubbard at half
# filling, in which every physical sector flips the class `isodd(n + 2s)`, so that the two classes
# alternate along the bonds of a two-site unit cell).
const FU1SU2 = FermionParity ⊠ U1Irrep ⊠ SU2Irrep

function svd3s_case(name, T, L)
    return if name == "trivial"
        nn = rand(T, ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2)
        nn += nn'
        H = InfiniteMPOHamiltonian(
            fill(ℂ^2, L), ((i, i + 1) => nn for i in 1:L)..., ((i, i + 2) => 0.3 * nn for i in 1:L)...
        )
        H, InfiniteMPS(fill(ℂ^2, L), fill(ℂ^2, L))
    elseif name == "SU(2)"
        P = Rep[SU₂](1 => 1)
        SS = S_exchange(T, SU2Irrep; spin = 1)
        H = InfiniteMPOHamiltonian(
            fill(P, L), ((i, i + 1) => SS for i in 1:L)..., ((i, i + 2) => 0.3 * SS for i in 1:L)...
        )
        V = Rep[SU₂](0 => 2, 1 => 2, 2 => 1)
        H, InfiniteMPS(fill(P, L), fill(V, L))
    else
        hop = e_hopping(T, U1Irrep, SU2Irrep)
        nud = ud_num(T, U1Irrep, SU2Irrep)
        P = space(nud, 1)
        H = InfiniteMPOHamiltonian(
            fill(P, L),
            ((i, i + 1) => -hop for i in 1:L)..., ((i, i + 2) => -0.3 * hop for i in 1:L)...,
            ((i,) => 4 * nud for i in 1:L)...
        )
        H = MPSKit.add_physical_charge(H, fill(FU1SU2(1, 1, 0), L))
        class(i) = L == 1 ? nothing : isodd(i)
        Vs = [
            Vect[FU1SU2](
                    (
                        FU1SU2(isodd(n), n, s) => 1 for n in -1:1 for s in (0, 1 // 2)
                            if isnothing(class(i)) || isodd(n + Int(2s)) == class(i)
                    )...
                ) for i in 1:L
        ]
        H, InfiniteMPS(collect(physicalspace(H)), Vs)
    end
end

@testset "SVD3SExpand $name, $T, unit cell $L, wrap $wrap" for name in ("trivial", "SU(2)", "fermionic SU(2)"),
        T in (Float64, ComplexF64), L in (1, 2), wrap in (true, false)
    Random.seed!(2468)
    H, ψ = svd3s_case(name, T, L)
    envs = environments(ψ, H, ψ)
    E = sum(expectation_value(ψ, H, envs))
    alg = SVD3SExpand(; add_rank = 3, oversampling = 2, wrap)
    ψ′, envs′ = changebonds(ψ, H, alg, envs)

    # the bond dimension grows, but stays within what the physical spaces allow
    @test all(i -> left_virtualspace(ψ, i) ≾ left_virtualspace(ψ′, i), 1:L)
    @test any(i -> dim(left_virtualspace(ψ′, i)) > dim(left_virtualspace(ψ, i)), 1:L)
    @test all(i -> MPSKit.isfullrank(ψ′.AL[i]) && MPSKit.isfullrank(ψ′.AR[i]), 1:L)
    @test all(
        i -> dim(left_virtualspace(ψ′, i)) ≤ dim(left_virtualspace(ψ, i)) + 2 * alg.add_rank, 1:L
    )
    @test scalartype(ψ′) == scalartype(ψ)
    @test norm(ψ′) ≈ 1

    # the state is only changed by the noise padding, and the returned environments are valid
    E′ = sum(expectation_value(ψ′, H, envs′))
    @test real(E′) ≈ real(E) atol = 1.0e-5
    @test E′ ≈ sum(expectation_value(ψ′, H)) atol = 1.0e-8

    # the environments of the caller are left alone
    @test sum(expectation_value(ψ, H, envs)) ≈ E
end

@testset "SVD3SExpand is reproducible from the global RNG" begin
    H, ψ = svd3s_case("SU(2)", ComplexF64, 2)
    alg = SVD3SExpand(; add_rank = 2, oversampling = 1)
    Random.seed!(1)
    ψ₁, = changebonds(ψ, H, alg)
    Random.seed!(1)
    ψ₂, = changebonds(ψ, H, alg)
    @test dot(ψ₁, ψ₂) ≈ 1
    @test all(i -> left_virtualspace(ψ₁, i) == left_virtualspace(ψ₂, i), 1:2)
end

@testset "SVD3SExpand limits the number of added directions" begin
    H, ψ = svd3s_case("trivial", Float64, 1)
    # one direction per pass at most, from a sketch that is narrower than the complement
    for alg in (
            SVD3SExpand(; add_rank = 1, oversampling = 0),
            SVD3SExpand(; add_rank = 1, sketch_per_sector = 1),
        )
        ψ′, = changebonds(ψ, H, alg)
        @test dim(left_virtualspace(ψ, 1)) < dim(left_virtualspace(ψ′, 1)) ≤ dim(left_virtualspace(ψ, 1)) + 2
    end
    # a very large rank only adds what the complement holds
    ψ′, = changebonds(ψ, H, SVD3SExpand(; add_rank = 100))
    @test MPSKit.isfullrank(ψ′.AL[1]) && MPSKit.isfullrank(ψ′.AR[1])
end

@testset "SVD3SExpand, then VUMPS: $name" for name in ("trivial", "SU(2)", "fermionic SU(2)")
    Random.seed!(1357)
    L = 2
    H, ψ = svd3s_case(name, ComplexF64, L)
    vumps = VUMPS(; tol = 1.0e-8, maxiter = 200, verbosity = 0)
    ψ₀, envs₀, = find_groundstate(ψ, H, vumps)
    E₀ = sum(expectation_value(ψ₀, H, envs₀))
    energy(ψ) = real(sum(expectation_value(ψ, H)))

    results = map(
        [
            "SVD3SExpand" => SVD3SExpand(; add_rank = 4, oversampling = 2),
            "SketchedExpand" => SketchedExpand(; trunc = truncrank(4), oversampling = 2),
            "OptimalExpand" => OptimalExpand(; trunc = truncrank(4)),
        ]
    ) do (_, alg)
        ψ′, envs′ = changebonds(ψ₀, H, alg, envs₀)
        # the expanded state is not worse than the starting point, beyond the noise
        @test energy(ψ′) ≤ real(E₀) + 1.0e-5
        ψ″, = find_groundstate(ψ′, H, vumps, envs′)
        @test energy(ψ″) ≤ real(E₀) + 1.0e-8
        return energy(ψ″)
    end
    # VUMPS after SVD3SExpand ends up at an energy that is as good as after the other expanders.
    # The algorithms do not add the same directions (so not the same dimension either), and the
    # bond dimension is small, so the energies agree only to the accuracy that this allows.
    @test results[1] ≤ results[2] + 2.0e-3
    @test results[1] ≤ results[3] + 2.0e-3
end

@testset "SVD3SExpand keeps the storage of the environments: unit cell $L" for L in (1, 2)
    if !MPSKit.REFCOUNTED_MMAP
        @info "Skipping DiskStorage SVD3SExpand test: memory-mapped storage requires Julia 1.11+ on Unix"
        @test_throws ArgumentError MPSKit.DiskStorage()
    else
        H, ψ = svd3s_case("trivial", Float64, L)
        envs = environments(ψ, H, ψ; storage = MPSKit.DiskStorage())
        E = sum(expectation_value(ψ, H, envs))
        ψ′, envs′ = changebonds(ψ, H, SVD3SExpand(; add_rank = 2), envs)
        @test envs′.storage isa MPSKit.DiskStorage
        @test envs′.storage !== envs.storage
        @test sum(expectation_value(ψ, H, envs)) ≈ E
        @test real(sum(expectation_value(ψ′, H, envs′))) ≈ real(sum(expectation_value(ψ′, H))) atol = 1.0e-8

        # in place, with the environments of the output
        ψ″, envs″ = changebonds!(copy(ψ), H, SVD3SExpand(; add_rank = 2), deepcopy(envs))
        @test envs″.storage isa MPSKit.DiskStorage
    end
end

@testset "SVD3SExpand sketch is rescaled per sector" begin
    Vpert = U1Space(0 => 40, 1 => 8)
    Ω = MPSKit.range_sketch(Float64, Vpert, Vpert, SVD3SExpand(; sketch_per_sector = 4))
    # columns have norm sqrt(dim(Vpert, c) / width) in every sector: singular values of Y * Ω
    # are then comparable between sectors
    for (c, b) in blocks(Ω)
        @test b' * b ≈ (dim(Vpert, c) / 4) * one(b' * b)
    end
end

struct _M12BoomTrunc <: MPSKit.TruncationStrategy end
struct _M12BoomBackend <: MPSKit.AbstractBackend end

@testset "M12 envs_policy and infinite changebonds!" begin
    function _check_envs_match(ψ, H, envs, ref; atol = 1.0e-12)
        for i in 1:length(ψ)
            @test leftenv(envs, i, ψ) ≈ leftenv(ref, i, ψ) atol = atol
            @test rightenv(envs, i, ψ) ≈ rightenv(ref, i, ψ) atol = atol
        end
        return nothing
    end

    @testset "OptimalExpand InfiniteMPS + InfiniteMPOHamiltonian (L=$L)" for L in (1, 2)
        Random.seed!(900 + L)
        H = repeat(transverse_field_ising(; g = 1.5), L)
        ψ₀ = InfiniteMPS(fill(ℂ^2, L), fill(ℂ^4, L))
        envs₀ = environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage())
        E₀ = sum(expectation_value(ψ₀, H, envs₀))
        alg = OptimalExpand(; trunc = truncrank(2))

        @test_throws ArgumentError changebonds(ψ₀, H, alg, envs₀; envs_policy = :bogus)
        @test_throws ArgumentError changebonds!(copy(ψ₀), H, alg, deepcopy(envs₀); envs_policy = :bogus)

        # :build (default for 4-arg changebonds) leaves caller ψ and envs untouched (slot & tensor identity)
        gl_snap = copy.(parent(envs₀.GLs))
        gr_snap = copy.(parent(envs₀.GRs))
        gl_ids = copy(parent(envs₀.GLs))
        gr_ids = copy(parent(envs₀.GRs))
        al_ids = copy(parent(ψ₀.AL))
        ψ_b, envs_b = changebonds(ψ₀, H, alg, envs₀)
        @test envs_b !== envs₀
        for i in 1:L
            @test envs₀.GLs[i] === gl_ids[i] && envs₀.GLs[i] == gl_snap[i]
            @test envs₀.GRs[i] === gr_ids[i] && envs₀.GRs[i] == gr_snap[i]
            @test ψ₀.AL[i] === al_ids[i]
        end
        @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
        ref_envs = environments(ψ_b, H, ψ_b; storage = MPSKit.MemoryStorage())
        _check_envs_match(ψ_b, H, envs_b, ref_envs)

        # explicit 4-arg changebonds with :reuse_inplace reuses envs in place, leaves ψ untouched
        envs_ri = deepcopy(envs₀)
        ψ_ri, envs_ri_out = changebonds(ψ₀, H, alg, envs_ri; envs_policy = :reuse_inplace)
        @test ψ_ri !== ψ₀ && envs_ri_out === envs_ri
        @test abs(dot(ψ_ri, ψ_b)) ≈ 1 atol = 1.0e-12
        _check_envs_match(ψ_ri, H, envs_ri_out, ref_envs)

        # explicit changebonds! with :build mutates ψ in place, leaves caller envs untouched
        ψ_ib = copy(ψ₀)
        ψ_ib_out, envs_ib = changebonds!(ψ_ib, H, alg, envs₀; envs_policy = :build)
        @test ψ_ib_out === ψ_ib && envs_ib !== envs₀
        @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
        _check_envs_match(ψ_ib, H, envs_ib, ref_envs)

        # 3-arg changebonds (no envs) matches :build
        ψ_3, envs_3 = changebonds(ψ₀, H, alg)
        @test abs(dot(ψ_3, ψ_b)) ≈ 1 atol = 1.0e-12
        @test sum(expectation_value(ψ_3, H, envs_3)) ≈ sum(expectation_value(ψ_3, H)) atol = 1.0e-12

        # 4-arg changebonds with :none leaves caller envs untouched, returns empty envs of same type
        ψ_n, envs_n = changebonds(ψ₀, H, alg, envs₀; envs_policy = :none)
        @test envs_n !== envs₀
        @test typeof(envs_n) === typeof(envs₀)
        @test isempty(envs_n.GLs) && isempty(envs_n.GRs)
        @test !MPSKit.issamespace(envs_n, ψ_n, H, ψ_n)
        @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
        @test abs(dot(ψ_n, ψ_b)) ≈ 1 atol = 1.0e-12
        MPSKit.recalculate!(envs_n, ψ_n, H, ψ_n)
        _check_envs_match(ψ_n, H, envs_n, ref_envs)

        # changebonds! default (:reuse_inplace) mutates ψ and envs in place
        ψ_i = copy(ψ₀)
        envs_i = deepcopy(envs₀)
        ψ_ir, envs_ir = changebonds!(ψ_i, H, alg, envs_i)
        @test ψ_ir === ψ_i
        @test envs_ir === envs_i
        @test abs(dot(ψ_i, ψ_b)) ≈ 1 atol = 1.0e-12
        _check_envs_match(ψ_i, H, envs_i, ref_envs)

        # changebonds! with :none releases envs in place and recalculates cleanly
        ψ_in = copy(ψ₀)
        envs_in = deepcopy(envs₀)
        ψ_inr, envs_inr = changebonds!(ψ_in, H, alg, envs_in; envs_policy = :none)
        @test ψ_inr === ψ_in
        @test envs_inr === envs_in
        @test isempty(envs_in.GLs) && isempty(envs_in.GRs)
        @test !MPSKit.issamespace(envs_in, ψ_in, H, ψ_in)
        MPSKit.recalculate!(envs_in, ψ_in, H, ψ_in)
        _check_envs_match(ψ_in, H, envs_in, ref_envs)
    end

    @testset "OptimalExpand InfiniteMPS + InfiniteMPO and MultilineMPS" begin
        Random.seed!(910)
        O = classical_ising()
        ψ₀ = InfiniteMPS([ℂ^2], [ℂ^3])
        envs₀ = environments(ψ₀, O, ψ₀; storage = MPSKit.MemoryStorage())
        alg = OptimalExpand(; trunc = truncrank(2))

        ψ_i = copy(ψ₀)
        envs_i = deepcopy(envs₀)
        ψ_ir, envs_ir = changebonds!(ψ_i, O, alg, envs_i)
        @test ψ_ir === ψ_i
        @test envs_ir === envs_i
        @test dim(left_virtualspace(ψ_i, 1)) > 3
        @test leading_eigenvalue(ψ_i, O, envs_i) ≈ leading_eigenvalue(ψ_i, O) atol = 1.0e-10

        mO = convert(MultilineMPO, O)
        mψ₀ = convert(MultilineMPS, copy(ψ₀))
        menvs₀ = environments(mψ₀, mO, mψ₀; storage = MPSKit.MemoryStorage())
        mψ_n, menvs_n = changebonds(mψ₀, mO, alg, menvs₀; envs_policy = :none)
        @test all(e -> isempty(e.GLs) && isempty(e.GRs), parent(menvs_n))
        @test leading_eigenvalue(mψ₀, mO, menvs₀) ≈ leading_eigenvalue(mψ₀, mO) atol = 1.0e-10
        MPSKit.recalculate!(menvs_n, mψ_n, mO, mψ_n)
        @test leading_eigenvalue(mψ_n, mO, menvs_n) ≈ leading_eigenvalue(mψ_n, mO) atol = 1.0e-10
    end

    @testset "SvdCut and RandExpand infinite changebonds! & envs_policy" begin
        Random.seed!(920)
        H = repeat(transverse_field_ising(; g = 1.5), 2)
        ψ₀ = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^5, 2))
        envs₀ = environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage())
        E₀ = sum(expectation_value(ψ₀, H, envs₀))

        # SvdCut
        cut = SvdCut(; trunc = truncrank(3))
        ψ_c = copy(ψ₀)
        envs_c = deepcopy(envs₀)
        ψ_cr, envs_cr = changebonds!(ψ_c, H, cut, envs_c)
        @test ψ_cr === ψ_c && envs_cr === envs_c
        @test dim(left_virtualspace(ψ_c, 1)) == 3
        @test sum(expectation_value(ψ_c, H, envs_c)) ≈ sum(expectation_value(ψ_c, H)) atol = 1.0e-12

        ψ_cn, envs_cn = changebonds(ψ₀, H, cut, envs₀; envs_policy = :none)
        @test isempty(envs_cn.GLs) && envs_cn !== envs₀
        @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
        _, envs_none_arg = changebonds(ψ₀, H, cut; envs_policy = :none)
        @test isnothing(envs_none_arg)

        # RandExpand
        re = RandExpand(; trunc = truncrank(2))
        ψ_r = copy(ψ₀)
        envs_r = deepcopy(envs₀)
        ψ_rr, envs_rr = changebonds!(ψ_r, H, re, envs_r; envs_policy = :none)
        @test ψ_rr === ψ_r && envs_rr === envs_r && isempty(envs_r.GLs)
        @test dim(left_virtualspace(ψ_r, 1)) == 7
        MPSKit.recalculate!(envs_r, ψ_r, H, ψ_r)
        @test sum(expectation_value(ψ_r, H, envs_r)) ≈ sum(expectation_value(ψ_r, H)) atol = 1.0e-12
    end

    @testset "VUMPSSvdCut changebonds! & envs_policy (L=$L)" for L in (1, 2)
        Random.seed!(930 + L)
        H = repeat(transverse_field_ising(; g = 1.5), L)
        ψ₀ = InfiniteMPS(fill(ℂ^2, L), fill(ℂ^3, L))
        envs₀ = environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage())
        E₀ = sum(expectation_value(ψ₀, H, envs₀))
        alg = VUMPSSvdCut(; trunc = truncrank(4))

        ψ_b, envs_b = changebonds(ψ₀, H, alg, envs₀)
        @test envs_b !== envs₀
        @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
        @test sum(expectation_value(ψ_b, H, envs_b)) ≈ sum(expectation_value(ψ_b, H)) atol = 1.0e-10

        ψ_i = copy(ψ₀)
        envs_i = deepcopy(envs₀)
        ψ_ir, envs_ir = changebonds!(ψ_i, H, alg, envs_i)
        @test ψ_ir === ψ_i && envs_ir === envs_i
        @test sum(expectation_value(ψ_i, H, envs_i)) ≈ sum(expectation_value(ψ_i, H)) atol = 1.0e-10

        ψ_in = copy(ψ₀)
        envs_in = deepcopy(envs₀)
        changebonds!(ψ_in, H, alg, envs_in; envs_policy = :none)
        @test isempty(envs_in.GLs) && isempty(envs_in.GRs)
        @test !MPSKit.issamespace(envs_in, ψ_in, H, ψ_in)
    end

    @testset "SVD3SExpand & SketchedExpand env isolation & changebonds!" begin
        H = repeat(transverse_field_ising(; g = 1.5), 2)
        ψ₀ = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^4, 2))
        envs₀ = environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage())
        E₀ = sum(expectation_value(ψ₀, H, envs₀))

        # _clone_envs_for_sweep must never share slot tensors with the caller
        cloned = MPSKit._clone_envs_for_sweep(envs₀)
        for i in 1:length(ψ₀)
            @test !MPSKit._tensor_aliases_data(cloned.GLs[i], envs₀.GLs[i])
            @test !MPSKit._tensor_aliases_data(cloned.GRs[i], envs₀.GRs[i])
        end
        empty_clone = MPSKit._clone_envs_for_sweep(MPSKit._empty_envs_like(envs₀))
        @test typeof(empty_clone) === typeof(envs₀) && isempty(empty_clone.GLs)

        for (alg, kw) in (
                (SVD3SExpand(; add_rank = 2, oversampling = 1), NamedTuple()),
                (SketchedExpand(; trunc = truncrank(2)), (; style = :three_s)),
                (SketchedExpand(; trunc = truncrank(2)), (; style = :two_site)),
            )
            gl_ids = copy(parent(envs₀.GLs))
            gr_ids = copy(parent(envs₀.GRs))
            Random.seed!(940)
            ψ_b, envs_b = changebonds(ψ₀, H, alg, envs₀; kw...)
            @test envs_b !== envs₀
            for i in 1:length(ψ₀)
                @test envs₀.GLs[i] === gl_ids[i] && envs₀.GRs[i] === gr_ids[i]
            end
            @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
            @test sum(expectation_value(ψ_b, H, envs_b)) ≈ sum(expectation_value(ψ_b, H)) atol = 1.0e-8

            Random.seed!(940)
            ψ_i = copy(ψ₀)
            envs_i = deepcopy(envs₀)
            ψ_ir, envs_ir = changebonds!(ψ_i, H, alg, envs_i; kw...)
            @test ψ_ir === ψ_i && envs_ir === envs_i
            @test abs(dot(ψ_i, ψ_b)) ≈ 1 atol = 1.0e-10
            @test sum(expectation_value(ψ_i, H, envs_i)) ≈ sum(expectation_value(ψ_i, H)) atol = 1.0e-8

            # changebonds! with envs_policy = :build leaves caller's envs untouched
            ψ_ib = copy(ψ₀)
            ψ_ibr, envs_ibr = changebonds!(ψ_ib, H, alg, envs₀; envs_policy = :build, kw...)
            @test ψ_ibr === ψ_ib && envs_ibr !== envs₀
            @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
            @test sum(expectation_value(ψ_ib, H, envs_ibr)) ≈ sum(expectation_value(ψ_ib, H)) atol = 1.0e-8

            ψ_n, envs_n = changebonds(ψ₀, H, alg, envs₀; envs_policy = :none, kw...)
            @test isempty(envs_n.GLs) && isempty(envs_n.GRs) && envs_n !== envs₀
            @test !MPSKit.issamespace(envs_n, ψ_n, H, ψ_n)
            @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
        end
    end

    @testset "UnionAlg changebonds & changebonds! with envs_policy" begin
        Random.seed!(950)
        H = repeat(transverse_field_ising(; g = 1.5), 2)
        ψ₀ = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^4, 2))
        envs₀ = environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage())
        E₀ = sum(expectation_value(ψ₀, H, envs₀))

        for alg in (
                OptimalExpand(; trunc = truncrank(3)) & SvdCut(; trunc = truncrank(5)),
                SvdCut(; trunc = truncrank(3)) & OptimalExpand(; trunc = truncrank(2)),
            )
            ψ_b, envs_b = changebonds(ψ₀, H, alg, envs₀)
            @test envs_b !== envs₀
            @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
            @test sum(expectation_value(ψ_b, H, envs_b)) ≈ sum(expectation_value(ψ_b, H)) atol = 1.0e-10

            ψ_i = copy(ψ₀)
            envs_i = deepcopy(envs₀)
            ψ_ir, envs_ir = changebonds!(ψ_i, H, alg, envs_i)
            @test ψ_ir === ψ_i && envs_ir === envs_i
            @test sum(expectation_value(ψ_i, H, envs_i)) ≈ sum(expectation_value(ψ_i, H)) atol = 1.0e-10
        end

        # 3-arg UnionAlg (both orderings) and :none / :reuse_inplace policies
        for alg in (
                SvdCut(; trunc = truncrank(3)) & OptimalExpand(; trunc = truncrank(2)),
                OptimalExpand(; trunc = truncrank(3)) & SvdCut(; trunc = truncrank(5)),
            )
            ψ_3, envs_3 = changebonds(ψ₀, H, alg)
            @test sum(expectation_value(ψ_3, H, envs_3)) ≈ sum(expectation_value(ψ_3, H)) atol = 1.0e-10
        end
        ψ_un, envs_un = changebonds(ψ₀, H, OptimalExpand(; trunc = truncrank(3)) & SvdCut(; trunc = truncrank(5)), envs₀; envs_policy = :none)
        @test isempty(envs_un.GLs) && envs_un !== envs₀
        @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
        envs_uri = deepcopy(envs₀)
        ψ_uri, envs_uri_out = changebonds(ψ₀, H, SVD3SExpand(; add_rank = 2) & SvdCut(; trunc = truncrank(5)), envs_uri; envs_policy = :reuse_inplace)
        @test envs_uri_out === envs_uri && ψ_uri !== ψ₀
        @test sum(expectation_value(ψ_uri, H, envs_uri_out)) ≈ sum(expectation_value(ψ_uri, H)) atol = 1.0e-8

        # 4-arg changebonds with :none when alg2 uses envs leaves caller envs untouched
        ψ_un2, envs_un2 = changebonds(ψ₀, H, OptimalExpand(; trunc = truncrank(1)) & OptimalExpand(; trunc = truncrank(1)), envs₀; envs_policy = :none)
        @test isempty(envs_un2.GLs) && envs_un2 !== envs₀
        @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12

        # changebonds! with envs_policy = :build must NOT mutate caller envs (both alg2 orderings)
        for alg in (
                OptimalExpand(; trunc = truncrank(2)) & SvdCut(; trunc = truncrank(4)),
                SvdCut(; trunc = truncrank(3)) & OptimalExpand(; trunc = truncrank(2)),
            )
            ψ_ub = copy(ψ₀)
            ψ_ubr, envs_ub = changebonds!(ψ_ub, H, alg, envs₀; envs_policy = :build)
            @test ψ_ubr === ψ_ub && envs_ub !== envs₀
            @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
            @test sum(expectation_value(ψ_ub, H, envs_ub)) ≈ sum(expectation_value(ψ_ub, H)) atol = 1.0e-10
        end

        # Nested UnionAlg (3-arg and 4-arg): _changebonds_uses_envs recurses into both branches
        nested = (SvdCut(; trunc = truncrank(3)) & OptimalExpand(; trunc = truncrank(2))) & SvdCut(; trunc = truncrank(4))
        @test MPSKit._changebonds_uses_envs(nested)
        ψ_n3, envs_n3 = changebonds(ψ₀, H, nested)
        @test sum(expectation_value(ψ_n3, H, envs_n3)) ≈ sum(expectation_value(ψ_n3, H)) atol = 1.0e-10
        ψ_n4, envs_n4 = changebonds(ψ₀, H, nested, envs₀)
        @test envs_n4 !== envs₀
        @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
        @test sum(expectation_value(ψ_n4, H, envs_n4)) ≈ sum(expectation_value(ψ_n4, H)) atol = 1.0e-10
    end

    @testset "HostEnvStorage, DiskStorage, LazyLincoCache & exception safety" begin
        H = repeat(transverse_field_ising(; g = 1.5), 2)
        ψ₀ = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^4, 2))
        alg = OptimalExpand(; trunc = truncrank(2))

        storages = if MPSKit.REFCOUNTED_MMAP
            (("DiskStorage", MPSKit.DiskStorage()), ("HostEnvStorage", MPSKit.HostEnvStorage(MPSKit.MemoryStorage())))
        else
            @info "Skipping DiskStorage branch in M12 changebonds test: memory-mapped storage requires Julia 1.11+ on Unix"
            @test_throws ArgumentError MPSKit.DiskStorage()
            (("HostEnvStorage", MPSKit.HostEnvStorage(MPSKit.MemoryStorage())),)
        end

        for (sname, storage) in storages
            envs₀ = environments(ψ₀, H, ψ₀; storage)
            E₀ = sum(expectation_value(ψ₀, H, envs₀))
            ψ_b, envs_b = changebonds(ψ₀, H, alg, envs₀)
            @test envs_b !== envs₀
            storage isa MPSKit.DiskStorage && @test envs_b.storage !== envs₀.storage
            @test sum(expectation_value(ψ₀, H, envs₀)) ≈ E₀ atol = 1.0e-12
            @test sum(expectation_value(ψ_b, H, envs_b)) ≈ sum(expectation_value(ψ_b, H)) atol = 1.0e-10

            ψ_i = copy(ψ₀)
            envs_i = environments(ψ_i, H, ψ_i; storage = MPSKit.owned_storage(storage))
            changebonds!(ψ_i, H, alg, envs_i)
            @test sum(expectation_value(ψ_i, H, envs_i)) ≈ sum(expectation_value(ψ_i, H)) atol = 1.0e-10

            ψ_n = copy(ψ₀)
            envs_n = environments(ψ_n, H, ψ_n; storage = MPSKit.owned_storage(storage))
            changebonds!(ψ_n, H, alg, envs_n; envs_policy = :none)
            @test isempty(envs_n.GLs) && !MPSKit.issamespace(envs_n, ψ_n, H, ψ_n)
            MPSKit.recalculate!(envs_n, ψ_n, H, ψ_n)
            @test sum(expectation_value(ψ_n, H, envs_n)) ≈ sum(expectation_value(ψ_n, H)) atol = 1.0e-10
        end

        # SVD3SExpand & SketchedExpand with DiskStorage and HostEnvStorage
        for (_, storage) in storages
            for alg2 in (SVD3SExpand(; add_rank = 2), SketchedExpand(; trunc = truncrank(2)))
                es = environments(ψ₀, H, ψ₀; storage = MPSKit.owned_storage(storage))
                Es = sum(expectation_value(ψ₀, H, es))
                ψs, es_b = changebonds(ψ₀, H, alg2, es)
                @test es_b !== es
                @test sum(expectation_value(ψ₀, H, es)) ≈ Es atol = 1.0e-12
                @test sum(expectation_value(ψs, H, es_b)) ≈ sum(expectation_value(ψs, H)) atol = 1.0e-8
            end
        end

        # Exception safety: mid-solve throw inside _finish_changebonds_envs leaves envs released
        envs_mid = environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage())
        @test_throws Exception MPSKit._finish_changebonds_envs(
            ψ₀, H, envs_mid, :reuse_inplace; backend = _M12BoomBackend()
        )
        @test isempty(envs_mid.GLs) && !MPSKit.issamespace(envs_mid, ψ₀, H, ψ₀)

        # LazyLincoCache rejects :reuse_inplace BEFORE releasing envs
        H_lc = MPSKit.LinearCombination((H,), (1.0,))
        envs_lc = MPSKit.LazyLincoCache(
            H_lc, (environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage()),)
        )
        @test_throws ArgumentError MPSKit._finish_changebonds_envs(ψ₀, H_lc, envs_lc, :reuse_inplace)
        @test !isempty(envs_lc.envs[1].GLs)

        # Exception safety: OptimalExpand keeps envs intact if expansion throws
        envs_ok = environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage())
        E_ok = sum(expectation_value(ψ₀, H, envs_ok))
        @test_throws Exception changebonds!(copy(ψ₀), H, OptimalExpand(; trunc = _M12BoomTrunc()), envs_ok)
        @test !isempty(envs_ok.GLs)
        @test sum(expectation_value(ψ₀, H, envs_ok)) ≈ E_ok atol = 1.0e-12

        # Exception safety: 1-site VUMPSSvdCut releases envs cleanly on throw (basic guarantee)
        H1 = transverse_field_ising(; g = 1.5)
        ψ1 = InfiniteMPS([ℂ^2], [ℂ^3])
        envs1 = environments(ψ1, H1, ψ1; storage = MPSKit.MemoryStorage())
        @test_throws Exception changebonds!(copy(ψ1), H1, VUMPSSvdCut(; trunc = _M12BoomTrunc()), envs1)
        @test isempty(envs1.GLs) && !MPSKit.issamespace(envs1, ψ1, H1, ψ1)

        # :none returned envs throws when queried via leftenv (DivideError or ArgumentError)
        envs_empty = environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage())
        changebonds!(copy(ψ₀), H, alg, envs_empty; envs_policy = :none)
        @test_throws Union{ArgumentError, DivideError} leftenv(envs_empty, 1, ψ₀)
    end

    @testset "E6 _default_envs_policy and MPSKIT_AUTO_RECLAIM" begin
        struct _E6FakeDevStorage end
        struct _E6FakeDevState end
        TensorKit.storagetype(::_E6FakeDevState) = _E6FakeDevStorage
        MPSKit._is_device_storage(::Type{_E6FakeDevStorage}) = true

        H = repeat(transverse_field_ising(; g = 1.5), 2)
        ψ₀ = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^4, 2))
        envs_mem = environments(ψ₀, H, ψ₀; storage = MPSKit.MemoryStorage())
        envs_disk = if MPSKit.REFCOUNTED_MMAP
            environments(ψ₀, H, ψ₀; storage = MPSKit.DiskStorage())
        else
            @info "Skipping DiskStorage branch in E6 _default_envs_policy test: memory-mapped storage requires Julia 1.11+ on Unix"
            @test_throws ArgumentError MPSKit.DiskStorage()
            nothing
        end
        envs_host = environments(ψ₀, H, ψ₀; storage = MPSKit.HostEnvStorage(MPSKit.MemoryStorage()))
        H_lc = MPSKit.LinearCombination((H,), (1.0,))
        envs_lc = MPSKit.LazyLincoCache(H_lc, (envs_mem,))
        E₀ = sum(expectation_value(ψ₀, H, envs_mem))

        # CPU default stays :build and keeps caller envs intact with valid returned envs
        @test MPSKit._default_envs_policy(ψ₀, envs_mem) === :build
        ψ_def, envs_def = changebonds(ψ₀, H, OptimalExpand(; trunc = truncrank(2)), envs_mem)
        @test envs_def !== envs_mem
        @test MPSKit.issamespace(envs_def, ψ_def, H, ψ_def)
        @test MPSKit.issamespace(envs_mem, ψ₀, H, ψ₀)
        @test sum(expectation_value(ψ₀, H, envs_mem)) ≈ E₀ atol = 1.0e-12

        # Device-backed default is :reuse_inplace (except nothing / LazyLincoCache -> :build)
        fake = _E6FakeDevState()
        @test MPSKit._default_envs_policy(fake, envs_mem) === :reuse_inplace
        if !isnothing(envs_disk)
            @test MPSKit._default_envs_policy(fake, envs_disk) === :reuse_inplace
        end
        @test MPSKit._default_envs_policy(fake, envs_host) === :reuse_inplace
        @test MPSKit._default_envs_policy(fake, nothing) === :build
        @test MPSKit._default_envs_policy(fake, envs_lc) === :build

        # MPSKIT_AUTO_RECLAIM parsing
        withenv_config("MPSKIT_AUTO_RECLAIM" => nothing) do
            @test MPSKit._auto_reclaim_mode() === :auto
        end
        withenv_config("MPSKIT_AUTO_RECLAIM" => "auto") do
            @test MPSKit._auto_reclaim_mode() === :auto
        end
        withenv_config("MPSKIT_AUTO_RECLAIM" => "off") do
            @test MPSKit._auto_reclaim_mode() === :off
        end
        withenv_config("MPSKIT_AUTO_RECLAIM" => "bogus") do
            @test_throws ArgumentError MPSKit._auto_reclaim_mode()
        end
    end
end
