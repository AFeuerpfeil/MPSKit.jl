println("
----------------------------------------------
|   Prepare operator peak & blockwise tests  |
----------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: AC_hamiltonian, AC2_hamiltonian, C_hamiltonian,
    prepare_operator_left, prepare_operator_right, _fuse_env,
    _should_prepare_device, _prepare_vram_fraction, _estimated_prepared_env_bytes
using TensorKit
using TensorOperations: DefaultBackend, DefaultAllocator
using BlockTensorKit
using Random

@testset "Single-block fast path & Rank-6 prepare_operator_right" begin
    rng = Random.MersenneTwister(1234)
    P = U1Space(0 => 1, 1 => 1)
    V = U1Space(-1 => 4, 0 => 6, 1 => 4)
    V_mid = U1Space(-1 => 2, 0 => 4, 1 => 2)
    V_triv = U1Space(0 => 1)
    V_sum = SumSpace(V_triv, V_mid, V_triv)

    Ws = map(1:2) do _
        W = MPSKit.JordanMPOTensor{ComplexF64}(undef, V_sum ⊗ P ← P ⊗ V_sum)
        h_loc = randn(rng, ComplexF64, P ← P)
        W[1, 1, 1, 3] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
        W[1, 1, 1, 2] = 0.02 * randn(rng, ComplexF64, V_triv ⊗ P ← P ⊗ V_mid)
        W[2, 1, 1, 3] = 0.02 * randn(rng, ComplexF64, V_mid ⊗ P ← P ⊗ V_triv)
        W[2, 1, 1, 2] = 0.01 * randn(rng, ComplexF64, V_mid ⊗ P ← P ⊗ V_mid)
        W
    end
    H = InfiniteMPOHamiltonian(Ws)
    ψ = InfiniteMPS(randn, ComplexF64, fill(P, 2), fill(V, 2))
    envs = environments(ψ, H, ψ; krylovdim = 8)

    # Rank-6: prepare_operator_right(::Val{1}, GR_single_block, ...) reuses underlying block without copying
    GR_bulk = envs.GRs[1][2:(end - 1)]
    @test GR_bulk isa AbstractBlockTensorMap
    @test length(GR_bulk) == 1
    R_prep = prepare_operator_right(Val(1), GR_bulk, H[1].A, DefaultBackend(), DefaultAllocator())
    @test R_prep isa TensorMap
    @test R_prep === only(GR_bulk)
    @test R_prep == TensorMap(GR_bulk)

    # Parity of AC_hamiltonian and AC2_hamiltonian prepared vs unprepared
    Hac_p = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
    Hac_u = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = false)
    y_p = Hac_p(ψ.AC[1])
    y_u = Hac_u(ψ.AC[1])
    @test norm(y_p - y_u) / norm(y_u) < 1e-12

    AC2 = MPSKit._transpose_front(ψ.AC[1]) * MPSKit._transpose_tail(ψ.AR[2])
    Hac2_p = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
    Hac2_u = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = false)
    y2_p = Hac2_p(AC2)
    y2_u = Hac2_u(AC2)
    @test norm(y2_p - y2_u) / norm(y2_u) < 1e-12

    # Multi-block SumSpace [1, D1, D2, 1] parity (tests multi-block free-as-you-go path)
    V_sum2 = SumSpace(V_triv, V_mid, V_mid, V_triv)
    Ws2 = map(1:2) do _
        W = MPSKit.JordanMPOTensor{ComplexF64}(undef, V_sum2 ⊗ P ← P ⊗ V_sum2)
        h_loc = randn(rng, ComplexF64, P ← P)
        W[1, 1, 1, 4] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
        for b in 2:3
            W[1, 1, 1, b] = 0.02 * randn(rng, ComplexF64, V_triv ⊗ P ← P ⊗ V_mid)
            W[b, 1, 1, 4] = 0.02 * randn(rng, ComplexF64, V_mid ⊗ P ← P ⊗ V_triv)
            for b2 in 2:3
                W[b, 1, 1, b2] = 0.01 * randn(rng, ComplexF64, V_mid ⊗ P ← P ⊗ V_mid)
            end
        end
        W
    end
    H2 = InfiniteMPOHamiltonian(Ws2)
    envs2 = environments(ψ, H2, ψ; krylovdim = 8)
    @test norm(AC_hamiltonian(1, ψ, H2, ψ, envs2; prepare = true)(ψ.AC[1]) -
               AC_hamiltonian(1, ψ, H2, ψ, envs2; prepare = false)(ψ.AC[1])) /
          norm(AC_hamiltonian(1, ψ, H2, ψ, envs2; prepare = false)(ψ.AC[1])) < 1e-12
    @test norm(AC2_hamiltonian(1, ψ, H2, ψ, envs2; prepare = true)(AC2) -
               AC2_hamiltonian(1, ψ, H2, ψ, envs2; prepare = false)(AC2)) /
          norm(AC2_hamiltonian(1, ψ, H2, ψ, envs2; prepare = false)(AC2)) < 1e-12
end

@testset "Device VRAM prepare policy env parsing & CPU invariance" begin
    withenv("MPSKIT_PREPARE_VRAM_FRACTION" => nothing) do
        @test _prepare_vram_fraction() == 0.25
    end
    withenv("MPSKIT_PREPARE_VRAM_FRACTION" => "0.0") do
        @test _prepare_vram_fraction() == 0.0
    end
    withenv("MPSKIT_PREPARE_VRAM_FRACTION" => "Inf") do
        @test isinf(_prepare_vram_fraction())
    end
    withenv("MPSKIT_PREPARE_VRAM_FRACTION" => "-0.1") do
        @test_throws ArgumentError _prepare_vram_fraction()
    end
    withenv("MPSKIT_PREPARE_VRAM_FRACTION" => "notanumber") do
        @test_throws ArgumentError _prepare_vram_fraction()
    end
end

@testset "No method ambiguities in _free_prepared! and _may_alias_conservative" begin
    ambs = Test.detect_ambiguities(MPSKit)
    relevant = filter(ambs) do (m1, m2)
        m1.name in (:_free_prepared!, :_may_alias_conservative) ||
            m2.name in (:_free_prepared!, :_may_alias_conservative)
    end
    @test isempty(relevant)
end
