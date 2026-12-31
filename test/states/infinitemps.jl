println("
------------------------
|   InfiniteMPS tests   |
------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: GeometryStyle, InfiniteChainStyle, TransferMatrix
using TensorKit
using TensorKit: ℙ
using Adapt

@testset "InfiniteMPS ($(sectortype(D)), $elt)" for (D, d, elt) in MPS_TEST_SPACES
    tol = Float64(eps(real(elt)) * 100)

    ψ = InfiniteMPS([rand(elt, D * d, D), rand(elt, D * d, D)]; tol)

    @test !isfinite(typeof(ψ))
    @test !isfinite(ψ)
    @test isfinite(ψ) == isfinite(typeof(ψ))
    @test GeometryStyle(typeof(ψ)) == InfiniteChainStyle()
    @test GeometryStyle(ψ) == InfiniteChainStyle()

    @test eltype(ψ) == eltype(typeof(ψ))

    @test physicalspace(ψ) == fill(d, 2)
    @test all(x -> x ≾ D, left_virtualspace(ψ))
    @test all(x -> x ≾ D, right_virtualspace(ψ))

    for i in 1:length(ψ)
        @plansor difference[-1 -2; -3] := ψ.AL[i][-1 -2; 1] * ψ.C[i][1; -3] -
            ψ.C[i - 1][-1; 1] * ψ.AR[i][1 -2; -3]
        @test norm(difference, Inf) < tol * 10

        @test l_LL(ψ, i) * TransferMatrix(ψ.AL[i], ψ.AL[i]) ≈ l_LL(ψ, i + 1)
        @test l_LR(ψ, i) * TransferMatrix(ψ.AL[i], ψ.AR[i]) ≈ l_LR(ψ, i + 1)
        @test l_RL(ψ, i) * TransferMatrix(ψ.AR[i], ψ.AL[i]) ≈ l_RL(ψ, i + 1)
        @test l_RR(ψ, i) * TransferMatrix(ψ.AR[i], ψ.AR[i]) ≈ l_RR(ψ, i + 1)

        @test TransferMatrix(ψ.AL[i], ψ.AL[i]) * r_LL(ψ, i) ≈ r_LL(ψ, i + 1)
        @test TransferMatrix(ψ.AL[i], ψ.AR[i]) * r_LR(ψ, i) ≈ r_LR(ψ, i + 1)
        @test TransferMatrix(ψ.AR[i], ψ.AL[i]) * r_RL(ψ, i) ≈ r_RL(ψ, i + 1)
        @test TransferMatrix(ψ.AR[i], ψ.AR[i]) * r_RR(ψ, i) ≈ r_RR(ψ, i + 1)
    end

    # rebuilding from the left or right isometries and a bond tensor gives back the same state
    for ψ′ in (InfiniteMPS(ψ.AL, ψ.C[end]; tol), InfiniteMPS(ψ.C[0], ψ.AR; tol))
        @test scalartype(ψ′) == elt
        @test abs(dot(ψ, ψ′)) ≈ 1
    end
end

@testset "InfiniteMPS copying" begin
    mps1 = InfiniteMPS(rand, ComplexF64, [2], [5])
    mps2 = copy(mps1)

    @test mps1 !== mps2

    # elements are equal
    @test mps1.AL[1] == mps2.AL[1]
    @test mps1.AR[1] == mps2.AR[1]
    @test mps1.AC[1] == mps2.AC[1]
    @test mps1.C[1] == mps2.C[1]

    # arrays are distinct
    @test mps1.AL !== mps2.AL
    @test mps1.AR !== mps2.AR
    @test mps1.AC !== mps2.AC
    @test mps1.C !== mps2.C

    # tensors are distinct
    @test mps1.AL[1] !== mps2.AL[1]
    @test mps1.AR[1] !== mps2.AR[1]
    @test mps1.AC[1] !== mps2.AC[1]
    @test mps1.C[1] !== mps2.C[1]
end

Ts = fast_tests ? (Float64,) : (Float64, ComplexF64)
@testset "Adapt" begin
    for (d, D) in [(ℂ^2, ℂ^4), (ℙ^2, ℙ^4)]
        mps1 = InfiniteMPS(Float32, d, D)
        for T in Ts
            mps2 = @testinferred adapt(Vector{T}, mps1)
            @test mps2 isa InfiniteMPS
            @test scalartype(mps2) == T
            @test storagetype(mps2) == Vector{T}
            @test dot(mps1, mps2) ≈ 1 atol = 1.0e-4
        end
    end
end

@testset "InfiniteMPS entropy ($(sectortype(D)), $elt)" for (D, d, elt) in MPS_TEST_SPACES
    ψ = InfiniteMPS([d, d], [D, D])

    # entropy(ψ) returns one value per site, all non-negative
    Ss = entropy(ψ)
    @test length(Ss) == length(ψ)
    @test all(isreal, Ss)
    @test all(>=(-1.0e-8), Ss)

    # entropy(ψ, site) is non-negative and consistent with entropy(ψ)
    for site in 1:length(ψ)
        @test entropy(ψ, site) ≈ Ss[site]
        @test entropy(ψ, site) ≈ entropy(entanglement_spectrum(ψ, site))
    end

    # product state has zero entropy everywhere
    ψ_product = InfiniteMPS([d, d], [unitspace(D), unitspace(D)])
    Ss_product = entropy(ψ_product)
    @test all(S -> isapprox(S, 0; atol = 1.0e-10), Ss_product)
end

@testset "InfiniteMPS copying" begin
    mps1 = InfiniteMPS(2, 5)
    mps2 = copy(mps1)

    @test mps1 !== mps2

    # elements are equal
    @test mps1.AL[1] == mps2.AL[1]
    @test mps1.AR[1] == mps2.AR[1]
    @test mps1.AC[1] == mps2.AC[1]
    @test mps1.C[1] == mps2.C[1]

    # arrays are distinct
    @test mps1.AL !== mps2.AL
    @test mps1.AR !== mps2.AR
    @test mps1.AC !== mps2.AC
    @test mps1.C !== mps2.C

    # tensors are distinct
    @test mps1.AL[1] !== mps2.AL[1]
    @test mps1.AR[1] !== mps2.AR[1]
    @test mps1.AC[1] !== mps2.AC[1]
    @test mps1.C[1] !== mps2.C[1]
end

@testset "Algorithm converting constructors (Float32 / Int tol)" begin
    orth = MPSKit.Defaults.alg_orth()
    eig = MPSKit._GAUGE_ALG_EIGSOLVE
    gauge = MPSKit.Defaults.alg_gauge()
    envs_alg = MPSKit.Defaults.alg_environments()
    svd = MPSKit.Defaults.alg_svd()
    trunc = truncrank(4)
    fin = MPSKit.Defaults._finalize
    bk = MPSKit.Defaults.backend()

    for tol in (1.0f-4, 1)
        tol_f64 = Float64(tol)

        # LeftCanonical / RightCanonical: positional & keyword, plus Integer conversion
        for Alg in (MPSKit.LeftCanonical, MPSKit.RightCanonical)
            a_pos = Alg(tol, Int32(50), Int32(0), orth, eig, Int32(5))
            @test a_pos.tol === tol_f64
            @test a_pos.maxiter === 50
            @test a_pos.verbosity === 0
            @test a_pos.eig_miniter === 5

            a_pos_mix = Alg(tol, 50, 0, orth, eig, 5)
            @test a_pos_mix.tol === tol_f64

            a_kw = Alg(; tol)
            @test a_kw.tol === tol_f64
        end

        # MixedCanonical delegates to LeftCanonical / RightCanonical
        mc = MPSKit.MixedCanonical(; tol, maxiter = 20, verbosity = 0)
        @test mc.alg_leftcanonical.tol === tol_f64
        @test mc.alg_rightcanonical.tol === tol_f64

        # VUMPS: positional & keyword (both presets)
        v_pos = VUMPS(tol, Int32(10), Int32(1), Int32(0), gauge, eig, envs_alg, fin, bk)
        @test v_pos.tol === tol_f64
        @test v_pos.maxiter === 10
        @test v_pos.miniter === 1
        @test v_pos.verbosity === 0
        @test VUMPS(; tol, preset = :upstream).tol === tol_f64
        @test VUMPS(; tol).alg.tol === tol_f64

        # IDMRG: positional & keyword
        id_pos = IDMRG(tol, Int32(10), Int32(1), Int32(0), gauge, eig, bk)
        @test id_pos.tol === tol_f64
        @test id_pos.maxiter === 10
        @test IDMRG(; tol).tol === tol_f64

        # IDMRG2: positional & keyword
        id2_pos = IDMRG2(tol, Int32(10), Int32(1), Int32(0), gauge, eig, svd, trunc, bk)
        @test id2_pos.tol === tol_f64
        @test id2_pos.maxiter === 10
        @test IDMRG2(; tol, trunc).tol === tol_f64

        # VOMPS: positional & keyword
        vo_pos = VOMPS(tol, Int32(10), Int32(1), Int32(0), gauge, envs_alg, fin, bk)
        @test vo_pos.tol === tol_f64
        @test vo_pos.maxiter === 10
        @test VOMPS(; tol).tol === tol_f64

        # GradientGrassmann: keyword-only constructor (OptimKit preserves gradtol's type)
        gg = GradientGrassmann(; tol, maxiter = 5, verbosity = 0)
        @test gg.method.gradtol === tol
    end

    # VUMPSSvdCut: positional & keyword (no numeric fields)
    @test VUMPSSvdCut(gauge, eig, svd, trunc, bk) isa VUMPSSvdCut
    @test VUMPSSvdCut(; trunc) isa VUMPSSvdCut

    # Reproduce the GPU failure path on CPU: ComplexF32 InfiniteMPS with Float32 tol
    ψ32 = InfiniteMPS(randn, ComplexF32, [ℂ^2, ℂ^2], [ℂ^4, ℂ^4]; tol = 1.0f-5, maxiter = 20)
    @test scalartype(ψ32) === ComplexF32
    MPSKit.gaugefix!(copy(ψ32), ψ32.AL, ψ32.C[end]; order = :L, tol = 1.0f-4, maxiter = 20)
    MPSKit.gaugefix!(copy(ψ32), ψ32.AL, ψ32.C[end]; order = :R, tol = 1.0f-4, maxiter = 20)

    # Also match host_env_storage_vram_infinite.jl:154 (VUMPS with Float32 DynamicTol alg_gauge)
    h2 = randn(ComplexF32, (ℂ^2) ⊗ (ℂ^2) ← (ℂ^2) ⊗ (ℂ^2))
    h2 = h2 + h2'
    H32 = InfiniteMPOHamiltonian([ℂ^2, ℂ^2], (1, 2) => h2, (2, 3) => h2)
    alg_v = VUMPS(;
        maxiter = 1, verbosity = 0, tol = 1.0f-3,
        alg_environments = MPSKit.Defaults.alg_environments(; tol = 1.0f-4, maxiter = 15),
        alg_gauge = MPSKit.Defaults.alg_gauge(; tol = 1.0f-4, maxiter = 20),
    )
    ψ_v, _, _ = find_groundstate(copy(ψ32), H32, alg_v)
    @test scalartype(ψ_v) === ComplexF32
end
