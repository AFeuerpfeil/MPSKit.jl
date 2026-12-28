using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: GeometryStyle, FiniteChainStyle, InfiniteChainStyle, OperatorStyle, MPOStyle
using TensorKit
using MatrixAlgebraKit
using TensorKit: tensormaptype, TensorMapWithStorage
using Adapt, CUDA, cuTENSOR
using LinearAlgebra: Diagonal, qr
using Random

@testset "CuFiniteMPO" for V in (ℂ^2, U1Space(0 => 1, 1 => 1))
    # start from random operators
    L = 4
    T = ComplexF64

    O₁ = rand(T, V^L, V^L)
    O₂ = rand(T, space(O₁))
    O₃ = rand(real(T), space(O₁))

    dO₁ = adapt(CuArray, O₁)
    dO₂ = adapt(CuArray, O₂)
    dO₃ = adapt(CuArray, O₃)

    mpo₁ = adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPO(O₁))
    mpo₂ = adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPO(O₂))
    mpo₃ = adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPO(O₃))

    @test isfinite(mpo₁)
    @test isfinite(typeof(mpo₁))
    @test GeometryStyle(typeof(mpo₁)) == FiniteChainStyle()
    @test GeometryStyle(mpo₁) == FiniteChainStyle()
    @test OperatorStyle(typeof(mpo₁)) == MPOStyle()
    @test TensorKit.storagetype(mpo₁) == CuVector{T, CUDA.DeviceMemory}
    @test TensorKit.storagetype(mpo₂) == CuVector{T, CUDA.DeviceMemory}
    @test TensorKit.storagetype(mpo₃) == CuVector{T, CUDA.DeviceMemory}

    @test @constinferred physicalspace(mpo₁) == fill(V, L)
    Vleft = @constinferred left_virtualspace(mpo₁)
    Vright = @constinferred right_virtualspace(mpo₂)
    for i in 1:L
        @test Vleft[i] == left_virtualspace(mpo₁, i)
        @test Vright[i] == right_virtualspace(mpo₁, i)
    end

    TM = TensorMap
    @test convert(TM, mpo₁) ≈ dO₁
    @test convert(TM, -mpo₂) ≈ -dO₂
    @test convert(TM, @constinferred complex(mpo₃)) ≈ complex(dO₃)

    # test scalar multiplication
    α = rand(T)
    @test convert(TM, α * mpo₁) ≈ α * dO₁
    @test convert(TM, mpo₁ * α) ≈ dO₁ * α
    @test α * mpo₃ ≈ α * complex(mpo₃) atol = 1.0e-6

    # test addition and multiplication
    @test convert(TM, mpo₁ + mpo₂) ≈ dO₁ + dO₂
    @test convert(TM, mpo₁ + mpo₃) ≈ dO₁ + dO₃
    @test convert(TM, mpo₁ * mpo₂) ≈ dO₁ * dO₂
    @test convert(TM, mpo₁ * mpo₃) ≈ dO₁ * dO₃

    # test application to a state
    ψ₁ = adapt(CuArray, rand(T, domain(O₁)))
    #ψ₂ = adapt(CuArray, rand(real(T), domain(O₂))) # not allowed due to cuTENSOR
    mps₁ = adapt(CuArray, FiniteMPS(ψ₁))
    #mps₂ = adapt(CuArray, FiniteMPS(ψ₂))

    @test @constinferred GeometryStyle(mps₁, mpo₁, mps₁) == GeometryStyle(mps₁)

    @test convert(TM, mpo₁ * mps₁) ≈ dO₁ * ψ₁
    @test mpo₁ * ψ₁ ≈ dO₁ * ψ₁
    @test convert(TM, mpo₃ * mps₁) ≈ dO₃ * ψ₁
    @test mpo₃ * ψ₁ ≈ dO₃ * ψ₁
    #@test convert(TM, mpo₁ * mps₂) ≈ dO₁ * ψ₂
    #@test mpo₁ * ψ₂ ≈ dO₁ * ψ₂

    @test dot(mps₁, mpo₁, mps₁) ≈ dot(ψ₁, dO₁, ψ₁)
    @test dot(mps₁, mpo₁, mps₁) ≈ dot(mps₁, mpo₁ * mps₁)
    # test conversion to and from mps
    mpomps₁ = convert(FiniteMPS, mpo₁)
    mpompsmpo₁ = convert(FiniteMPO, mpomps₁)

    @test convert(FiniteMPO, mpomps₁) ≈ mpo₁ rtol = 1.0e-6

    @test dot(mpomps₁, mpomps₁) ≈ dot(mpo₁, mpo₁)
end

@testset "Finite CuMPOHamiltonian T ($T), V ($(spacetype(V)))" for T in (Float64, ComplexF64), V in (ℂ^2, U1Space(-1 => 1, 0 => 1, 1 => 1))
    L = 3
    lattice = fill(V, L)
    O₁ = project_hermitian!(randn(T, V ← V))
    E = id(CuVector{T, CUDA.DeviceMemory}, domain(O₁))
    O₂ = project_hermitian!(randn(T, V^2 ← V^2))

    dO₁ = adapt(CuVector{T, CUDA.DeviceMemory}, O₁)
    dO₂ = adapt(CuVector{T, CUDA.DeviceMemory}, O₂)
    hH1 = FiniteMPOHamiltonian(lattice, i => O₁ for i in 1:L)
    hH2 = FiniteMPOHamiltonian(lattice, (i, i + 1) => O₂ for i in 1:(L - 1))
    hH3 = FiniteMPOHamiltonian(lattice, 1 => O₁, (2, 3) => O₂, (1, 3) => O₂)
    H1 = adapt(CuVector{T, CUDA.DeviceMemory}, hH1)
    H2 = adapt(CuVector{T, CUDA.DeviceMemory}, hH2)
    H3 = adapt(CuVector{T, CUDA.DeviceMemory}, hH3)
    @test TensorKit.storagetype(H1) == CuVector{T, CUDA.DeviceMemory}
    @test TensorKit.storagetype(H2) == CuVector{T, CUDA.DeviceMemory}
    @test TensorKit.storagetype(H3) == CuVector{T, CUDA.DeviceMemory}

    @test scalartype(H1) == scalartype(H2) == scalartype(H3) == T
    if !(T <: Complex)
        for H in (H1, H2, H3)
            Hc = @constinferred complex(H)
            @test scalartype(Hc) == complex(T)
            @test TensorKit.storagetype(Hc) == CuVector{complex(T), CUDA.DeviceMemory}
        end
    end

    # check if constructor works by converting back to tensormap
    hH1_tm = convert(TensorMap, hH1)
    H1_tm = convert(TensorMap, H1)
    @test TensorKit.storagetype(H1_tm) == CuVector{T, CUDA.DeviceMemory}
    operators = vcat(fill(E, L - 1), dO₁)
    @test H1_tm ≈ mapreduce(+, 1:L) do i
        return reduce(⊗, circshift(operators, i))
    end
    operators = vcat(fill(E, L - 2), dO₂)
    @test convert(TensorMap, H2) ≈ mapreduce(+, 1:(L - 1)) do i
        return reduce(⊗, circshift(operators, i))
    end
    @test convert(TensorMap, H3) ≈
        dO₁ ⊗ E ⊗ E + E ⊗ dO₂ + permute(dO₂ ⊗ E, ((1, 3, 2), (4, 6, 5)))

    # check if adding terms on the same site works
    single_terms = Iterators.flatten(Iterators.repeated((i => O₁ / 2 for i in 1:L), 2))
    H4 = adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPOHamiltonian(lattice, single_terms))
    @test TensorKit.storagetype(H4) == CuVector{T, CUDA.DeviceMemory}
    @test H4 ≈ H1 atol = 1.0e-6
    double_terms = Iterators.flatten(
        Iterators.repeated(((i, i + 1) => O₂ / 2 for i in 1:(L - 1)), 2)
    )
    H5 = adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPOHamiltonian(lattice, double_terms))
    @test TensorKit.storagetype(H5) == CuVector{T, CUDA.DeviceMemory}
    @test H5 ≈ H2 atol = 1.0e-6

    # test linear algebra
    @test H1 ≈
        adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPOHamiltonian(lattice, 1 => O₁)) +
        adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPOHamiltonian(lattice, 2 => O₁)) +
        adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPOHamiltonian(lattice, 3 => O₁))
    @test TensorKit.storagetype(H1) == CuVector{T, CUDA.DeviceMemory}

    H1′a = 0.8 * H1
    @test TensorKit.storagetype(H1′a) == CuVector{T, CUDA.DeviceMemory}
    H1′b = 0.2 * H1
    @test TensorKit.storagetype(H1′b) == CuVector{T, CUDA.DeviceMemory}
    H1′ = H1′a + H1′b
    @test TensorKit.storagetype(H1′) == CuVector{T, CUDA.DeviceMemory}
    @test H1′ ≈ H1 atol = 1.0e-6
    @test convert(TensorMap, H1 + H2) ≈ convert(TensorMap, H1) + convert(TensorMap, H2) atol = 1.0e-6
    H1_trunc = changebonds(H1, SvdCut(; trunc = truncrank(0)))
    @test H1_trunc ≈ H1
    @test all(left_virtualspace(H1_trunc) .== left_virtualspace(H1))
    # test dot and application
    hstate = rand(T, prod(lattice))
    state = adapt(CuVector{T, CUDA.DeviceMemory}, hstate)
    @test TensorKit.storagetype(state) == CuVector{T, CUDA.DeviceMemory}
    hmps = FiniteMPS(hstate)
    mps = adapt(CuVector{T, CUDA.DeviceMemory}, hmps)
    @test TensorKit.storagetype(mps) == CuVector{T, CUDA.DeviceMemory}
    @test norm(mps) ≈ norm(state)
    @test norm(H1) ≈ norm(H1_tm)

    @test TensorKit.storagetype(H1) == CuVector{T, CUDA.DeviceMemory}
    hH1mps = hH1 * hmps
    H1mps = H1 * mps
    @test TensorKit.storagetype(H1mps) == CuVector{T, CUDA.DeviceMemory}
    hH1tmstate = hH1_tm * hstate
    H1tmstate = H1_tm * state
    @test TensorKit.storagetype(H1tmstate) == CuVector{T, CUDA.DeviceMemory}
    @test norm(H1mps) ≈ norm(H1tmstate)

    H1mpstm = convert(TensorMap, H1mps)
    @test TensorKit.storagetype(H1mpstm) == CuVector{T, CUDA.DeviceMemory}
    @test H1mpstm ≈ H1tmstate
    @test H1 * state ≈ H1tmstate

    H2mps = H2 * mps
    hH2mps = hH2 * hmps
    @test TensorKit.storagetype(H2mps) == CuVector{T, CUDA.DeviceMemory}
    @test dot(mps, H2, mps) ≈ dot(mps, H2mps)
    @test dot(hmps, hH2mps) ≈ dot(mps, H2mps)
    @test dot(mps, H2, mps) ≈ dot(hmps, hH2mps)
    # test constructor from dictionary with mixed linear and Cartesian lattice indices as keys
    grid = square = fill(V, 3, 3)

    local_operators = Dict((I,) => O₁ for I in eachindex(grid))
    I_vertical = CartesianIndex(1, 0)
    vertical_operators = Dict(
        (I, I + I_vertical) => O₂ for I in eachindex(IndexCartesian(), square) if I[1] < size(square, 1)
    )
    I_horizontal = CartesianIndex(0, 1)
    horizontal_operators = Dict(
        (I, I + I_horizontal) => O₂ for I in eachindex(IndexCartesian(), square) if I[2] < size(square, 1)
    )
    operators = merge(local_operators, vertical_operators, horizontal_operators)
    H4 = adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPOHamiltonian(grid, operators))
    @test TensorKit.storagetype(H4) == CuVector{T, CUDA.DeviceMemory}

    @test H4 ≈
        adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPOHamiltonian(grid, local_operators)) +
        adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPOHamiltonian(grid, vertical_operators)) +
        adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPOHamiltonian(grid, horizontal_operators)) atol = 1.0e-4
    @test TensorKit.storagetype(H4) == CuVector{T, CUDA.DeviceMemory}

    H4′ = H4 / 3 + 2H4 / 3
    @test TensorKit.storagetype(H4′) == CuVector{T, CUDA.DeviceMemory}
    H5 = changebonds(H4′, SvdCut(; trunc = trunctol(; atol = 1.0e-12)))
    @test TensorKit.storagetype(H5) == CuVector{T, CUDA.DeviceMemory}
    # needed here to avoid real * complex multiplication in cuTENSOR, which isn't supported
    psi = adapt(CuVector{T, CUDA.DeviceMemory}, FiniteMPS(T, physicalspace(H5), V ⊕ rightunitspace(V)))
    @test expectation_value(psi, H4) ≈ expectation_value(psi, H5)
end

pspaces = PSPACES_TRIPLE
vspaces = VSPACES_TRIPLE

@testset "CuInfiniteMPOHamiltonian $(sectortype(pspace))" for (pspace, Dspace) in zip(pspaces, vspaces)
    # generate a 1-2-3 body interaction
    operators = ntuple(3) do i
        O = rand(ComplexF64, pspace^i, pspace^i)
        return O += O'
    end

    H1 = adapt(CuVector{ComplexF64, CUDA.DeviceMemory}, InfiniteMPOHamiltonian(operators[1]))
    H2 = adapt(CuVector{ComplexF64, CUDA.DeviceMemory}, InfiniteMPOHamiltonian(operators[2]))
    H3 = adapt(CuVector{ComplexF64, CUDA.DeviceMemory}, repeat(InfiniteMPOHamiltonian(operators[3]), 2))

    @test TensorKit.storagetype(H1) == CuVector{ComplexF64, CUDA.DeviceMemory}
    @test TensorKit.storagetype(H2) == CuVector{ComplexF64, CUDA.DeviceMemory}
    @test TensorKit.storagetype(H3) == CuVector{ComplexF64, CUDA.DeviceMemory}
    # make a teststate to measure expectation values for
    ψ1 = adapt(CuVector{ComplexF64, CUDA.DeviceMemory}, InfiniteMPS([pspace], [Dspace]))
    ψ2 = adapt(CuVector{ComplexF64, CUDA.DeviceMemory}, InfiniteMPS([pspace, pspace], [Dspace, Dspace]))
    @test TensorKit.storagetype(ψ1) == CuVector{ComplexF64, CUDA.DeviceMemory}
    @test TensorKit.storagetype(ψ2) == CuVector{ComplexF64, CUDA.DeviceMemory}

    e1 = expectation_value(ψ1, H1)
    e2 = expectation_value(ψ1, H2)

    H1 = 2 * H1
    @test TensorKit.storagetype(H1) == CuVector{ComplexF64, CUDA.DeviceMemory}
    H1 -= [1]
    @test TensorKit.storagetype(H1) == CuVector{ComplexF64, CUDA.DeviceMemory}
    @test e1 * 2 - 1 ≈ expectation_value(ψ1, H1) atol = 1.0e-10

    H1 = H1 + H2
    @test TensorKit.storagetype(H1) == CuVector{ComplexF64, CUDA.DeviceMemory}
    @test e1 * 2 + e2 - 1 ≈ expectation_value(ψ1, H1) atol = 1.0e-10

    H1 = repeat(H1, 2)
    @test TensorKit.storagetype(H1) == CuVector{ComplexF64, CUDA.DeviceMemory}

    e1 = expectation_value(ψ2, H1)
    e3 = expectation_value(ψ2, H3)

    @test e1 + e3 ≈ expectation_value(ψ2, H1 + H3) atol = 1.0e-10

    H4 = H1 + H3
    @test TensorKit.storagetype(H4) == CuVector{ComplexF64, CUDA.DeviceMemory}
    h4 = H4 * H4
    @test TensorKit.storagetype(h4) == CuVector{ComplexF64, CUDA.DeviceMemory}
    @test real(expectation_value(ψ2, H4)) >= 0
end

@testset "CuInfiniteMPOHamiltonian SvdCut parity $(sectortype(pspace)) $T" for (pspace, Dspace) in
    zip(pspaces, vspaces), T in (ComplexF64, ComplexF32)
    # skip non-Abelian ComplexF32 if unsupported, keep full coverage for ComplexF64 & Abelian ComplexF32
    T === ComplexF32 && sectortype(pspace) === SU2Irrep && continue
    CuVec = CuVector{T, CUDA.DeviceMemory}
    L = 2
    rtol_cut = T === ComplexF64 ? 1.0e-6 : 1.0e-3
    atol_e = T === ComplexF64 ? 1.0e-6 : 1.0e-2

    h2 = rand(T, pspace^2, pspace^2)
    h2 = h2 + h2'
    h1 = rand(T, pspace, pspace)
    h1 = h1 + h1'
    lattice = PeriodicVector(fill(pspace, L))
    terms = Pair{Tuple{Vararg{Int}}, Any}[]
    for i in 1:L
        push!(terms, (i,) => h1)
        for r in 1:8
            J = T(0.6 * exp(-r / 2.5))
            push!(terms, (i, i + r) => J * h2)
        end
    end
    H0 = InfiniteMPOHamiltonian(lattice, terms...)
    H_cpu = H0 + T(0.5) * H0
    H_gpu = adapt(CuVec, H_cpu)

    alg = SvdCut(; trunc = trunctol(; rtol = rtol_cut))
    Hc_cpu = changebonds(H_cpu, alg)
    Hc_gpu = changebonds(H_gpu, alg)

    @test TensorKit.storagetype(Hc_gpu) == CuVec
    D_before = [dim(right_virtualspace(H_cpu[i])) for i in 1:L]
    D_cpu = [dim(right_virtualspace(Hc_cpu[i])) for i in 1:L]
    D_gpu = [dim(right_virtualspace(Hc_gpu[i])) for i in 1:L]
    @test all(D_gpu .< D_before)
    @test D_gpu == D_cpu

    ψ_cpu = InfiniteMPS(T, [pspace, pspace], [Dspace, Dspace])
    ψ_gpu = adapt(CuVec, ψ_cpu)
    e_cpu = sum(expectation_value(ψ_cpu, Hc_cpu))
    e_gpu = sum(expectation_value(ψ_gpu, Hc_gpu))
    @test isapprox(e_gpu, e_cpu; rtol = atol_e, atol = atol_e)

    # Purely on-site & full truncation edge case
    H_onsite_cpu = InfiniteMPOHamiltonian(PeriodicVector([pspace]), (1,) => h1)
    H_onsite_gpu = adapt(CuVec, H_onsite_cpu)
    H_onsite_c = changebonds(H_onsite_gpu, SvdCut(; trunc = truncrank(0)))
    @test TensorKit.storagetype(H_onsite_c) == CuVec
    @test dim(right_virtualspace(H_onsite_c[1])) == 2
end

@testset "CuInfiniteMPS SvdCut tight-tol rank-deficient parity" begin
    CuVec = CuVector{ComplexF64, CUDA.DeviceMemory}
    P = ℂ^2
    D = 64
    r_true = 16
    rng = MersenneTwister(1234)
    # Build a rank-deficient bond tensor (rank 16 inside 64×64) embedded into an InfiniteMPS
    U0 = Matrix(qr(randn(rng, ComplexF64, D, r_true)).Q)
    V0 = Matrix(qr(randn(rng, ComplexF64, D, r_true)).Q)
    s_vals = exp.(range(0.0, -4.0; length = r_true))
    M = U0 * Diagonal(s_vals) * V0'
    M ./= norm(M)
    A = TensorMap(randn(rng, ComplexF64, D * 2, D), ℂ^D ⊗ P ← ℂ^D)
    AL_raw, _ = left_orth(A)
    C_raw = TensorMap(M, ℂ^D ← ℂ^D)
    ψ_cpu = InfiniteMPS([AL_raw], C_raw)
    ψ_cpu_rd = InfiniteMPS(
        PeriodicVector([copy(ψ_cpu.AL[1])]),
        PeriodicVector([copy(ψ_cpu.AR[1])]),
        PeriodicVector([copy(C_raw)]),
        PeriodicVector([ψ_cpu.AL[1] * C_raw]),
    )
    ψ_gpu_rd = adapt(CuVec, ψ_cpu_rd)
    alg = SvdCut(; trunc = trunctol(; atol = 1.0e-12))
    @test MPSKit._trunc_needs_exact_svd(alg.trunc, ψ_gpu_rd.C[1])
    @test !MPSKit._trunc_needs_exact_svd(truncrank(r_true), ψ_gpu_rd.C[1])
    @test !(MPSKit._resolve_svd_alg(DefaultAlgorithm(), ψ_gpu_rd.C[1], alg.trunc) === DefaultAlgorithm())
    @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), ψ_cpu_rd.C[1], alg.trunc) === DefaultAlgorithm()

    # Large rank-deficient block (n=640, rank=200) hits cuSOLVER QRIteration path (not Tier-1 CPU)
    n_lg, r_lg = 640, 200
    U_lg = Matrix(qr(randn(rng, ComplexF64, n_lg, r_lg)).Q)
    V_lg = Matrix(qr(randn(rng, ComplexF64, n_lg, r_lg)).Q)
    s_lg = exp.(range(0.0, -6.0; length = r_lg))
    M_lg = U_lg * Diagonal(s_lg) * V_lg'
    M_lg ./= norm(M_lg)
    T_cpu_lg = TensorMap(M_lg, ℂ^n_lg ← ℂ^n_lg)
    T_gpu_lg = adapt(CuVec, T_cpu_lg)
    tr_tight = trunctol(; rtol = 1.0e-13)
    alg_lg_cpu = MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_cpu_lg, tr_tight)
    alg_lg_gpu = MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_lg, tr_tight)
    @test alg_lg_cpu === DefaultAlgorithm()
    @test alg_lg_gpu isa MatrixAlgebraKit.QRIteration
    _, S_lg_cpu, _ = svd_trunc(T_cpu_lg; trunc = tr_tight, alg = alg_lg_cpu)
    _, S_lg_gpu, _ = svd_trunc(T_gpu_lg; trunc = tr_tight, alg = alg_lg_gpu)
    @test dim(space(S_lg_gpu, 1)) == dim(space(S_lg_cpu, 1)) == r_lg

    # Check MPSKIT_EXACT_SVD_TOL=0 disables automatic exact routing
    withenv_config("MPSKIT_EXACT_SVD_TOL" => "0") do
        @test !MPSKit._trunc_needs_exact_svd(tr_tight, T_gpu_lg)
        @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_lg, tr_tight) isa MPSKit.TieredGPUSVD
    end

    # Loose tolerance / pure truncrank / notrunc keep fast TieredGPUSVD;
    # tight tolerances <= exact_svd_tol_f64 (1e-6, ≈ 67*sqrt(eps)) route to QRIteration.
    @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_lg, trunctol(; rtol = 1.0e-5)) isa MPSKit.TieredGPUSVD
    @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_lg, truncrank(r_lg)) isa MPSKit.TieredGPUSVD
    @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_lg, notrunc()) isa MPSKit.TieredGPUSVD
    for tight_tol in (1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6)
        @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_lg, trunctol(; rtol = tight_tol)) isa MatrixAlgebraKit.QRIteration
    end
    @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_lg, truncrank(r_lg) & trunctol(; rtol = 1.0e-9)) isa MatrixAlgebraKit.QRIteration
    @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_lg, truncerror(; atol = 1.0e-9)) isa MatrixAlgebraKit.QRIteration

    ψc_cpu = changebonds(ψ_cpu_rd, alg)
    ψc_gpu = changebonds(ψ_gpu_rd, alg)
    @test TensorKit.storagetype(ψc_gpu) == CuVec
    @test dim(right_virtualspace(ψc_gpu, 1)) == dim(right_virtualspace(ψc_cpu, 1)) == r_true

    # Graded & gapped spectrum rank accuracy at trunctol/truncerror ~ 1e-9 (both resolved & direct TieredGPUSVD)
    function _make_graded_tm(seed, n_sz, s_vec)
        r_local = MersenneTwister(seed)
        U_m = Matrix(qr(randn(r_local, ComplexF64, n_sz, n_sz)).Q)
        V_m = Matrix(qr(randn(r_local, ComplexF64, n_sz, n_sz)).Q)
        return TensorMap(U_m * Diagonal(s_vec) * V_m', ℂ^n_sz ← ℂ^n_sz)
    end
    # Smooth 1e0..1e-12 (n=512 > cpu_max_elems, inside gram_max_dim=1024)
    tc_sm = _make_graded_tm(554, 512, 10.0 .^ range(0.0, -12.0; length = 512))
    tg_sm = adapt(CuVec, tc_sm)
    for tol in (1.0e-9, 1.0e-8, 1.0e-7)
        tr = trunctol(; rtol = tol)
        r_ex = dim(space(svd_trunc(tc_sm; trunc = tr)[2], 1))
        alg_res = MPSKit._resolve_svd_alg(DefaultAlgorithm(), tg_sm, tr)
        @test alg_res isa MatrixAlgebraKit.QRIteration
        @test dim(space(svd_trunc(tg_sm; trunc = tr, alg = alg_res)[2], 1)) == r_ex
        @test dim(space(svd_trunc(tg_sm; trunc = tr, alg = MPSKit.TieredGPUSVD())[2], 1)) == r_ex
    end
    # Single tail mode below sqrt(eps) after gap (previously missed 5/10 seeds due to negative Gram clamp)
    tc_tail = _make_graded_tm(1, 512, vcat(10.0 .^ range(0.0, -4.0; length = 511), [2.0e-9]))
    tg_tail = adapt(CuVec, tc_tail)
    for tr_tail in (trunctol(; rtol = 1.0e-9, p = Inf), trunctol(; atol = 1.0e-9))
        r_ex = dim(space(svd_trunc(tc_tail; trunc = tr_tail)[2], 1))
        @test dim(space(svd_trunc(tg_tail; trunc = tr_tail, alg = MPSKit.TieredGPUSVD())[2], 1)) == r_ex == 512
    end
    # Rank-deficient gapped spectrum (previously kept 259 vs 202 via Tier-3 gesvdp tail noise)
    s_rd = vcat(10.0 .^ range(0.0, -4.0; length = 200), [3.0e-9, 2.0e-9, 1.5e-9], zeros(1024 - 203))
    tc_rd = _make_graded_tm(1066, 1024, s_rd)
    tg_rd = adapt(CuVec, tc_rd)
    tr_err = truncerror(; rtol = 1.0e-9)
    r_ex_rd = dim(space(svd_trunc(tc_rd; trunc = tr_err)[2], 1))
    @test dim(space(svd_trunc(tg_rd; trunc = tr_err, alg = MPSKit.TieredGPUSVD())[2], 1)) == r_ex_rd

    # Also test Float32 scaling (default threshold 1e-4; 1e-3 stays on F64-promoted TieredGPUSVD)
    T_gpu_f32 = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, TensorMap(ComplexF32.(M_lg), ℂ^n_lg ← ℂ^n_lg))
    @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_f32, trunctol(; rtol = 1.0e-4)) isa MatrixAlgebraKit.QRIteration
    @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_f32, trunctol(; rtol = 1.0e-6)) isa MatrixAlgebraKit.QRIteration
    @test MPSKit._resolve_svd_alg(DefaultAlgorithm(), T_gpu_f32, trunctol(; rtol = 1.0e-3)) isa MPSKit.TieredGPUSVD
end

@testset "CuInfiniteMPS ComplexF32 χ=512 default canonicalization converges" begin
    CuVec = CuVector{ComplexF32, CUDA.DeviceMemory}
    P = U1Space(-1 // 2 => 1, 1 // 2 => 1)
    V_odd = U1Space(-3 // 2 => 64, -1 // 2 => 192, 1 // 2 => 192, 3 // 2 => 64)
    V_even = U1Space(-2 => 32, -1 => 128, 0 => 192, 1 => 128, 2 => 32)
    rng = MersenneTwister(7)
    A1 = adapt(CuVec, randn(rng, ComplexF32, V_even ⊗ P ← V_odd))
    A2 = adapt(CuVec, randn(rng, ComplexF32, V_odd ⊗ P ← V_even))
    # Default tol=Defaults.tolgauge (1e-13) must be clamped to 100*eps(Float32) ≈ 1.19e-5
    ψ = InfiniteMPS([A1, A2]; verbosity = 0)
    @test TensorKit.storagetype(ψ) == CuVec
    @test norm(ψ.C[1]) ≈ 1.0f0 atol = 1.0f-3
end
