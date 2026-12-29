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
using TensorOperations
using TensorOperations: DefaultBackend, DefaultAllocator
using BlockTensorKit
using LinearAlgebra: norm
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _pp_dense_prepare_left_ref(GL, O)
    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(O))
    GL_O = TensorOperations.tensoralloc_contract(
        TC, GL, ((1, 3), (2,)), false, O, ((1,), (2, 3, 4)), false,
        ((1, 3, 5), (2, 4)), Val(true), DefaultAllocator()
    )
    TensorOperations.tensorcontract!(
        GL_O, GL, ((1, 3), (2,)), false, O, ((1,), (2, 3, 4)), false,
        ((1, 3, 5), (2, 4)), 1, 0, DefaultBackend(), DefaultAllocator()
    )
    TT = TensorKit.tensormaptype(spacetype(GL_O), numout(GL_O), numin(GL_O), storagetype(GL_O))
    S = spacetype(GL_O)
    V = ProductSpace{S, numout(GL_O)}(BlockTensorKit.oplus.(codomain(GL_O).spaces)) ←
        ProductSpace{S, numin(GL_O)}(BlockTensorKit.oplus.(domain(GL_O).spaces))
    tdense = TensorOperations.tensoralloc(TT, V, Val(true), DefaultAllocator())
    BlockTensorKit.issparse(GL_O) && zerovector!(tdense)
    BlockTensorKit._copy_subblocks!(tdense, GL_O)
    return repartition(MPSKit.fuse_legs(tdense, 1, 2), 2, 2; copy = true)
end

function _pp_dense_prepare_right_val2_ref(GR, O)
    TC = TensorOperations.promote_contract(scalartype(O), scalartype(GR))
    O_GR = TensorOperations.tensoralloc_contract(
        TC, O, ((1, 2, 3), (4,)), false, GR, ((2,), (1, 3)), false,
        ((4, 3), (5, 2, 1)), Val(true), DefaultAllocator()
    )
    TensorOperations.tensorcontract!(
        O_GR, O, ((1, 2, 3), (4,)), false, GR, ((2,), (1, 3)), false,
        ((4, 3), (5, 2, 1)), 1, 0, DefaultBackend(), DefaultAllocator()
    )
    TT = TensorKit.tensormaptype(spacetype(O_GR), numout(O_GR), numin(O_GR), storagetype(O_GR))
    S = spacetype(O_GR)
    V = ProductSpace{S, numout(O_GR)}(BlockTensorKit.oplus.(codomain(O_GR).spaces)) ←
        ProductSpace{S, numin(O_GR)}(BlockTensorKit.oplus.(domain(O_GR).spaces))
    tdense = TensorOperations.tensoralloc(TT, V, Val(true), DefaultAllocator())
    BlockTensorKit.issparse(O_GR) && zerovector!(tdense)
    BlockTensorKit._copy_subblocks!(tdense, O_GR)
    return repartition(MPSKit.fuse_legs(tdense, 2, 1), 2, 2; copy = true)
end

@testset "CPU bitwise identity (==) of single-block fast path vs dense path" begin
    for T in (Float64, ComplexF64)
        rng = Random.MersenneTwister(77)
        P = U1Space(0 => 1, 1 => 1)
        V = U1Space(-1 => 4, 0 => 6, 1 => 4)
        V_mid = U1Space(-1 => 2, 0 => 4, 1 => 2)
        V_triv = U1Space(0 => 1)
        V_sum = SumSpace(V_triv, V_mid, V_triv)
        Ws = map(1:2) do _
            W = MPSKit.JordanMPOTensor{T}(undef, V_sum ⊗ P ← P ⊗ V_sum)
            h_loc = randn(rng, T, P ← P)
            W[1, 1, 1, 3] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
            W[1, 1, 1, 2] = 0.02 * randn(rng, T, V_triv ⊗ P ← P ⊗ V_mid)
            W[2, 1, 1, 3] = 0.02 * randn(rng, T, V_mid ⊗ P ← P ⊗ V_triv)
            W[2, 1, 1, 2] = 0.01 * randn(rng, T, V_mid ⊗ P ← P ⊗ V_mid)
            W
        end
        H = InfiniteMPOHamiltonian(Ws)
        ψ = InfiniteMPS(randn, T, fill(P, 2), fill(V, 2))
        envs = environments(ψ, H, ψ; krylovdim = 8)

        GL_b = envs.GLs[1][2:(end - 1)]
        GR_b1 = envs.GRs[1][2:(end - 1)]
        GR_b2 = envs.GRs[2][2:(end - 1)]
        O1 = H[1].A
        O2 = H[2].A

        L_fast = prepare_operator_left(Val(1), GL_b, O1, DefaultBackend(), DefaultAllocator())
        L_ref = _pp_dense_prepare_left_ref(GL_b, O1)
        R1_fast = prepare_operator_right(Val(1), GR_b1, O1, DefaultBackend(), DefaultAllocator())
        R1_ref = TensorMap(GR_b1)
        R2_fast = prepare_operator_right(Val(2), GR_b2, O2, DefaultBackend(), DefaultAllocator())
        R2_ref = _pp_dense_prepare_right_val2_ref(GR_b2, O2)

        @test L_fast.data == L_ref.data
        @test R1_fast.data == R1_ref.data
        @test R2_fast.data == R2_ref.data

        Hac_fast = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
        A_ref_ac = MPSKit.PrecomputedACDerivative{T, spacetype(ψ), Vector{T}, DefaultBackend, DefaultAllocator}(
            L_ref, R1_ref, DefaultBackend(), DefaultAllocator()
        )
        Hac_ref = MPSKit.JordanMPO_AC_Hamiltonian{
            typeof(Hac_fast.D), typeof(Hac_fast.C), typeof(A_ref_ac), DefaultBackend, DefaultAllocator,
        }(
            Hac_fast.D, Hac_fast.I, Hac_fast.E, Hac_fast.C, Hac_fast.B, A_ref_ac,
            Hac_fast.GL_I, Hac_fast.GR_E, Hac_fast._C_perm, DefaultBackend(), DefaultAllocator()
        )
        @test Hac_fast(ψ.AC[1]).data == Hac_ref(ψ.AC[1]).data

        AC2 = MPSKit._transpose_front(ψ.AC[1]) * MPSKit._transpose_tail(ψ.AR[2])
        Hac2_fast = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
        A_ref_ac2 = MPSKit.PrecomputedAC2Derivative{T, spacetype(ψ), Vector{T}, DefaultBackend, DefaultAllocator}(
            L_ref, R2_ref, DefaultBackend(), DefaultAllocator()
        )
        @test Hac2_fast.AA(AC2).data == A_ref_ac2(AC2).data
    end
end

@testset "E18 chunked prepare (multi-block U1 Jordan) matches dense path" begin
    for T in (Float64, ComplexF64)
        rng = Random.MersenneTwister(1818)
        P = U1Space(0 => 1, 1 => 1)
        V = U1Space(-1 => 4, 0 => 6, 1 => 4)
        Vc = U1Space(-1 => 1, 0 => 2, 1 => 1)
        V_triv = U1Space(0 => 1)
        V_sum = SumSpace(V_triv, Vc, Vc, Vc, V_triv)
        Ws = map(1:2) do _
            W = MPSKit.JordanMPOTensor{T}(undef, V_sum ⊗ P ← P ⊗ V_sum)
            h_loc = randn(rng, T, P ← P)
            W[1, 1, 1, 5] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
            for k in 2:4
                W[1, 1, 1, k] = 0.02 * randn(rng, T, V_triv ⊗ P ← P ⊗ Vc)
                W[k, 1, 1, 5] = 0.02 * randn(rng, T, Vc ⊗ P ← P ⊗ V_triv)
            end
            # A-block sparsity: A column 3 (W column 4) and A row 2 (W row 3) stay empty
            # so the chunked build exercises structurally-zero chunks.
            for (i, j) in ((2, 2), (2, 3), (4, 2), (4, 3))
                W[i, 1, 1, j] = 0.01 * randn(rng, T, Vc ⊗ P ← P ⊗ Vc)
            end
            W
        end
        H = InfiniteMPOHamiltonian(Ws)
        ψ = InfiniteMPS(randn, T, fill(P, 2), fill(V, 2))
        envs = environments(ψ, H, ψ; krylovdim = 8)
        GL_b = envs.GLs[1][2:(end - 1)]
        GR_b2 = envs.GRs[2][2:(end - 1)]
        O1, O2 = H[1].A, H[2].A
        @test size(O1, 4) == 3 && size(O2, 1) == 3

        L_ch, R_ch = MPSKit.with_prepare_chunk_min_bytes(0) do
            @test MPSKit._prepare_chunk_eligible(GL_b, O1, 4, 1)
            (
                prepare_operator_left(Val(1), GL_b, O1, DefaultBackend(), DefaultAllocator()),
                prepare_operator_right(Val(2), GR_b2, O2, DefaultBackend(), DefaultAllocator()),
            )
        end
        L_un, R_un = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
            (
                prepare_operator_left(Val(1), GL_b, O1, DefaultBackend(), DefaultAllocator()),
                prepare_operator_right(Val(2), GR_b2, O2, DefaultBackend(), DefaultAllocator()),
            )
        end
        L_ref = _pp_dense_prepare_left_ref(GL_b, O1)
        R_ref = _pp_dense_prepare_right_val2_ref(GR_b2, O2)

        @test space(L_ch) == space(L_ref) && space(R_ch) == space(R_ref)
        tolL = 8 * eps(real(T)) * max(norm(L_ref), 1)
        tolR = 8 * eps(real(T)) * max(norm(R_ref), 1)
        @test norm(L_ch - L_ref) <= tolL
        @test norm(R_ch - R_ref) <= tolR
        @test norm(L_ch - L_un) <= tolL
        @test norm(R_ch - R_un) <= tolR

        # Direct JordanMPOTensor with scalar identity entries in `W.scalars`
        # (including diagonal corners and interior identity scalars): must match unchunked
        # within 8*eps without materializing dense identity tensors.
        W1_id = MPSKit.JordanMPOTensor{T}(undef, V_sum ⊗ P ← P ⊗ V_sum)
        h_id = randn(rng, T, P ← P)
        W1_id[1, 1, 1, 5] = MPSKit.add_util_leg(0.05 * (h_id + h_id'))
        W1_id[1, 1, 1, 2] = 0.02 * randn(rng, T, V_triv ⊗ P ← P ⊗ Vc)
        W1_id[2, 1, 1, 2] = convert(T, 0.5)
        W1_id[2, 1, 1, 3] = 0.01 * randn(rng, T, Vc ⊗ P ← P ⊗ Vc)
        W1_id[3, 1, 1, 3] = convert(T, -0.25)
        W1_id[3, 1, 1, 5] = 0.02 * randn(rng, T, Vc ⊗ P ← P ⊗ V_triv)
        H_id = InfiniteMPOHamiltonian([W1_id, copy(W1_id)])
        envs_id = environments(ψ, H_id, ψ; krylovdim = 8)
        GL_full = envs_id.GLs[1]
        GR_full = envs_id.GRs[2]
        W_j1, W_j2 = H_id[1], H_id[2]
        LJ_ch, RJ_ch = MPSKit.with_prepare_chunk_min_bytes(0) do
            @test MPSKit._prepare_chunk_eligible(GL_full, W_j1, 4, 1)
            (
                prepare_operator_left(Val(1), GL_full, W_j1, DefaultBackend(), DefaultAllocator()),
                prepare_operator_right(Val(2), GR_full, W_j2, DefaultBackend(), DefaultAllocator()),
            )
        end
        LJ_un, RJ_un = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
            (
                prepare_operator_left(Val(1), GL_full, W_j1, DefaultBackend(), DefaultAllocator()),
                prepare_operator_right(Val(2), GR_full, W_j2, DefaultBackend(), DefaultAllocator()),
            )
        end
        @test norm(LJ_ch - LJ_un) <= 8 * eps(real(T)) * max(norm(LJ_un), 1)
        @test norm(RJ_ch - RJ_un) <= 8 * eps(real(T)) * max(norm(RJ_un), 1)
    end
end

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
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => nothing) do
        @test _prepare_vram_fraction() == 0.25
    end
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "0.0") do
        @test _prepare_vram_fraction() == 0.0
    end
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "Inf") do
        @test isinf(_prepare_vram_fraction())
    end
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "-0.1") do
        @test_throws ArgumentError _prepare_vram_fraction()
    end
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "notanumber") do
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

_fast_tests || @testset "Transient peak estimator, unknown-memory fail-closed, perms skip & OOM fallback" begin
    rng = Random.MersenneTwister(99)
    P = U1Space(0 => 1, 1 => 1)
    V = U1Space(-2 => 2, -1 => 4, 0 => 12, 1 => 8, 2 => 2)
    V_triv = U1Space(0 => 1)
    # Skewed D_in != D_out (D1=6, D2=12)
    V_sum1 = SumSpace(V_triv, U1Space(-1 => 1, 0 => 3, 1 => 2), V_triv)
    V_sum2 = SumSpace(V_triv, U1Space(-1 => 2, 0 => 6, 1 => 4), V_triv)
    Ws = map(1:2) do i
        Vl = i == 1 ? V_sum1 : V_sum2
        Vr = i == 1 ? V_sum2 : V_sum1
        W = MPSKit.JordanMPOTensor{ComplexF64}(undef, Vl ⊗ P ← P ⊗ Vr)
        h_loc = randn(rng, ComplexF64, P ← P)
        W[1, 1, 1, 3] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
        W[1, 1, 1, 2] = 0.02 * randn(rng, ComplexF64, V_triv ⊗ P ← P ⊗ Vr[2])
        W[2, 1, 1, 3] = 0.02 * randn(rng, ComplexF64, Vl[2] ⊗ P ← P ⊗ V_triv)
        W[2, 1, 1, 2] = 0.01 * randn(rng, ComplexF64, Vl[2] ⊗ P ← P ⊗ Vr[2])
        W
    end
    H = InfiniteMPOHamiltonian(Ws)
    ψ = InfiniteMPS(randn, ComplexF64, fill(P, 2), fill(V, 2))
    envs = environments(ψ, H, ψ; krylovdim = 8)

    # 1. Exact target byte size & transient peak estimate
    Hac_u = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :never)
    Hac_p = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :always)
    Hac2_u = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = :never)
    Hac2_p = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = :always)
    Hc_u = C_hamiltonian(1, ψ, H, ψ, envs; prepare = :never)

    L_ac_bytes = length(Hac_p.A.leftenv.data) * sizeof(ComplexF64)
    L_ac2_bytes = length(Hac2_p.AA.leftenv.data) * sizeof(ComplexF64)
    R_ac2_bytes = length(Hac2_p.AA.rightenv.data) * sizeof(ComplexF64)
    @test MPSKit._estimated_prepared_left_bytes(Hac_u.A.leftenv, only(Hac_u.A.operators)) == L_ac_bytes
    @test MPSKit._estimated_prepared_left_bytes(Hac2_u.AA.leftenv, Hac2_u.AA.operators[1]) == L_ac2_bytes
    @test MPSKit._estimated_prepared_right_bytes(Hac2_u.AA.rightenv, Hac2_u.AA.operators[2]) == R_ac2_bytes

    est_ac = _estimated_prepared_env_bytes(Hac_u.A)
    est_ac2 = _estimated_prepared_env_bytes(Hac2_u.AA)
    est_c = _estimated_prepared_env_bytes(Hc_u)
    @test est_ac >= 2 * L_ac_bytes
    @test est_ac2 >= max(2 * L_ac2_bytes, L_ac2_bytes + 2 * R_ac2_bytes)
    @test est_c > 0
    # Jordan estimator includes _C_perm / _CA_perm / _AB_perm
    @test _estimated_prepared_env_bytes(Hac_u) >= est_ac
    @test _estimated_prepared_env_bytes(Hac2_u) >= est_ac2
    # Fast overflow-free upper bounds dominate exact estimates
    @test MPSKit._fast_ac_prepare_upper_bytes(leftenv(envs, 1, ψ), H[1], rightenv(envs, 1, ψ)) >=
        _estimated_prepared_env_bytes(Hac_u)
    @test MPSKit._fast_ac2_prepare_upper_bytes(leftenv(envs, 1, ψ), H[1], H[2], rightenv(envs, 2, ψ)) >=
        _estimated_prepared_env_bytes(Hac2_u)
    @test MPSKit._fast_c_prepare_upper_bytes(leftenv(envs, 2, ψ), rightenv(envs, 1, ψ)) >= est_c
    if !ismissing(Hac_u.C)
        @test _estimated_prepared_env_bytes(Hac_u) == est_ac + MPSKit._tensor_storage_bytes(Hac_u.C)
    end
    if !ismissing(Hac2_u.CA) && !ismissing(Hac2_u.AB)
        @test _estimated_prepared_env_bytes(Hac2_u) ==
            est_ac2 + MPSKit._tensor_storage_bytes(Hac2_u.CA) + MPSKit._tensor_storage_bytes(Hac2_u.AB)
    end

    # 2. Unknown free-memory query fails closed for large estimates, allows tiny estimates
    lim = MPSKit._UNKNOWN_MEM_PREPARE_LIMIT_BYTES
    @test MPSKit._should_prepare_with_free(1024, 0.25, nothing) === true
    @test MPSKit._should_prepare_with_free(lim, 0.25, nothing) === true
    @test MPSKit._should_prepare_with_free(lim + 1, 0.25, nothing) === false
    @test MPSKit._should_prepare_with_free(lim + 1, Inf, nothing) === true
    @test MPSKit._should_prepare_with_free(0, 0.0, nothing) === false

    # 3. Budget skip also skips _C_perm / _CA_perm / _AB_perm
    withenv_config("MPSKIT_PREPARE_RAM_FRACTION" => "0") do
        Hac_s = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto)
        Hac2_s = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto)
        @test !(Hac_s.A isa MPSKit.PrecomputedDerivative)
        @test ismissing(Hac_s._C_perm)
        @test !(Hac2_s.AA isa MPSKit.PrecomputedDerivative)
        @test ismissing(Hac2_s._CA_perm) && ismissing(Hac2_s._AB_perm)
        @test norm(Hac_s(ψ.AC[1]) - Hac_p(ψ.AC[1])) / norm(Hac_p(ψ.AC[1])) < 1e-12
        ac2 = MPSKit._transpose_front(ψ.AC[1]) * MPSKit._transpose_tail(ψ.AR[2])
        @test norm(Hac2_s(ac2) - Hac2_p(ac2)) / norm(Hac2_p(ac2)) < 1e-12
    end

    # 4. Forced OOM fallback via _PREPARE_OOM_HOOK (logs once per op_tag, returns valid unprepared op)
    MPSKit._reset_decision_log!()
    calls = Ref(0)
    old_hook = MPSKit._PREPARE_OOM_HOOK[]
    try
        MPSKit._PREPARE_OOM_HOOK[] = tag -> begin
            calls[] += 1
            throw(OutOfMemoryError())
        end
        logs, (Hac_fb1, Hac_fb2, Hac2_fb, Hc_fb) = MPSKit.Defaults._with_test_hooks() do
            Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
                (
                    AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto),
                    AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto),
                    AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto),
                    C_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto),
                )
            end
        end
        @test calls[] == 4
        @test !(Hac_fb1.A isa MPSKit.PrecomputedDerivative)
        @test ismissing(Hac_fb1._C_perm)
        @test !(Hac2_fb.AA isa MPSKit.PrecomputedDerivative)
        @test ismissing(Hac2_fb._CA_perm) && ismissing(Hac2_fb._AB_perm)
        @test !(Hc_fb isa MPSKit.PrecomputedDerivative)
        @test norm(Hac_fb1(ψ.AC[1]) - Hac_p(ψ.AC[1])) / norm(Hac_p(ψ.AC[1])) < 1e-12
        # Logged once per (op_tag, is_dev): 3 distinct tags (:jordan_ac, :jordan_ac2, :jordan_c)
        oom_warns = filter(r -> occursin("Operator preparation hit OOM", r.message), logs)
        @test length(oom_warns) == 3
    finally
        MPSKit._PREPARE_OOM_HOOK[] = old_hook
        MPSKit._reset_decision_log!()
    end

    # 5. _free_prepared! on JordanMPO_AC2_Hamiltonian is a safe no-op on CPU
    @test MPSKit._free_prepared!(Hac2_p, true, envs.GLs, envs.GRs) === nothing
    @test MPSKit._free_prepared!(Hac2_p, envs.GLs, envs.GRs) === nothing

    # 6. Non-integer quantum dimensions (FibonacciAnyon) must not throw InexactError in estimator/gate
    Pfib = Vect[FibonacciAnyon](:I => 1, :τ => 1)
    Vfib = Vect[FibonacciAnyon](:I => 2, :τ => 2)
    h_fib = randn(rng, ComplexF64, Pfib ⊗ Pfib ← Pfib ⊗ Pfib)
    h_fib = h_fib + h_fib'
    H_fib_ham = FiniteMPOHamiltonian(fill(Pfib, 4), [(i, i + 1) => h_fib for i in 1:3])
    ψ_fib = FiniteMPS(randn, ComplexF64, 4, Pfib, Vfib)
    envs_fib = environments(ψ_fib, H_fib_ham, ψ_fib)
    # Dense FiniteMPO with FibonacciAnyon (exercises MPO_AC/AC2/C directly)
    Vm_fib = Vect[FibonacciAnyon](:I => 1, :τ => 2)
    Vt_fib = oneunit(Pfib)
    W_fib_mpo = [
        randn(rng, ComplexF64, Vt_fib ⊗ Pfib ← Pfib ⊗ Vm_fib),
        randn(rng, ComplexF64, Vm_fib ⊗ Pfib ← Pfib ⊗ Vm_fib),
        randn(rng, ComplexF64, Vm_fib ⊗ Pfib ← Pfib ⊗ Vm_fib),
        randn(rng, ComplexF64, Vm_fib ⊗ Pfib ← Pfib ⊗ Vt_fib),
    ]
    O_fib = FiniteMPO(W_fib_mpo)
    envs_ofib = environments(ψ_fib, O_fib, ψ_fib)
    Hac_fib_u = AC_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :never)
    Hac2_fib_u = AC2_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :never)
    Hc_fib_u = C_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :never)
    @test _estimated_prepared_env_bytes(Hac_fib_u) > 0
    @test _estimated_prepared_env_bytes(Hac2_fib_u) > 0
    @test _estimated_prepared_env_bytes(Hc_fib_u) > 0
    # Tiny positive RAM fraction forces the exact estimator path (bypasses frac==0 and fast upper bound)
    withenv_config("MPSKIT_PREPARE_RAM_FRACTION" => "1e-18") do
        @test !(AC_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :auto) isa MPSKit.PrecomputedDerivative)
        @test !(AC2_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :auto) isa MPSKit.PrecomputedDerivative)
        @test AC_hamiltonian(2, ψ_fib, H_fib_ham, ψ_fib, envs_fib; prepare = :auto) !== nothing
        @test AC2_hamiltonian(2, ψ_fib, H_fib_ham, ψ_fib, envs_fib; prepare = :auto) !== nothing
    end
end
