println("
--------------------------------------
|   Blockwise Derivative CPU Tests   |
--------------------------------------
")

using Test
using Random
using LinearAlgebra
using BlockTensorKit
using KrylovKit
using TensorKit
using TensorOperations
using VectorInterface
using MPSKit
using MPSKit: Defaults, MPO_C_Hamiltonian, MPO_AC_Hamiltonian, MPO_AC2_Hamiltonian,
    JordanMPO_C_Hamiltonian, JordanMPO_AC_Hamiltonian, JordanMPO_AC2_Hamiltonian,
    apply_into_scratch

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _withenv_config(f, pairs...)
    try
        return withenv(pairs...) do
            MPSKit.reload_config!()
            return f()
        end
    finally
        MPSKit.reload_config!()
    end
end

function _with_bw_deriv(f, mode::Symbol; chunks::Int = 8, min_bytes::Int = 0, frac::Float64 = 0.25)
    old_m = Defaults.derivative_blockwise[]
    old_k = Defaults.derivative_blockwise_chunks[]
    old_b = Defaults.derivative_blockwise_min_bytes[]
    old_f = Defaults.derivative_blockwise_vram_fraction[]
    Defaults.set_derivative_blockwise!(mode)
    Defaults.set_derivative_chunk_count!(chunks)
    Defaults.set_derivative_min_bytes!(min_bytes)
    Defaults.set_derivative_blockwise_vram_fraction!(frac)
    try
        return f()
    finally
        Defaults.set_derivative_blockwise!(old_m)
        Defaults.set_derivative_chunk_count!(old_k)
        Defaults.set_derivative_min_bytes!(old_b)
        Defaults.set_derivative_blockwise_vram_fraction!(old_f)
    end
end

function _relerr(a, b)
    nb = norm(b)
    return nb == 0 ? norm(a - b) : norm(a - b) / nb
end

function _check_dense_derivatives(label, VL, VLp, VR, VRp, WL, WM, WR, P1, P2; T = ComplexF64, chunks = 4)
    rng = MersenneTwister(54321 + hash(label) % 10000)
    rtol = real(T) === Float64 ? 1.0e-12 : 1.0f-5
    atol = real(T) === Float64 ? 1.0e-12 : 1.0f-5

    # C derivative (WL == WR')
    GL_c = randn(rng, T, VL ⊗ WL ← VLp)
    GR_c = randn(rng, T, VRp ⊗ WL' ← VR)
    x_c = randn(rng, T, VLp ← VRp)
    Hc = MPO_C_Hamiltonian(GL_c, GR_c)
    yc_off = _with_bw_deriv(:off) do
        Hc(x_c)
    end
    yc_auto = _with_bw_deriv(:auto) do
        Hc(x_c)
    end
    @test yc_auto.data == yc_off.data # CPU :auto must be bit-identical
    yc_on = _with_bw_deriv(:on; chunks) do
        Hc(x_c)
    end
    @test _relerr(yc_on, yc_off) <= rtol || norm(yc_on - yc_off) <= atol

    # In-place C
    yc_ip = copy(yc_off)
    fill!(yc_ip.data, NaN)
    _with_bw_deriv(:on; chunks) do
        @test KrylovKit._supports_inplace_apply(Hc, x_c)
        w = KrylovKit._apply_inplace!(yc_ip, Hc, x_c)
        @test w === yc_ip
    end
    @test all(isfinite, yc_ip.data)
    @test _relerr(yc_ip, yc_off) <= rtol || norm(yc_ip - yc_off) <= atol

    # AC derivative
    GL_ac = randn(rng, T, VL ⊗ WL ← VLp)
    GR_ac = randn(rng, T, VRp ⊗ WR ← VR)
    W_ac = randn(rng, T, WL' ⊗ P1 ← P1 ⊗ WR)
    x_ac = randn(rng, T, VLp ⊗ P1 ← VRp)
    Hac = MPO_AC_Hamiltonian(GL_ac, W_ac, GR_ac)
    yac_off = _with_bw_deriv(:off) do
        Hac(x_ac)
    end
    yac_auto = _with_bw_deriv(:auto) do
        Hac(x_ac)
    end
    @test yac_auto.data == yac_off.data
    for k in (1, chunks)
        yac_on = _with_bw_deriv(:on; chunks = k) do
            Hac(x_ac)
        end
        @test _relerr(yac_on, yac_off) <= rtol || norm(yac_on - yac_off) <= atol
    end
    # BufferAllocator + apply_into_scratch + in-place AC
    alloc = TensorOperations.BufferAllocator()
    Hac_a = MPO_AC_Hamiltonian(GL_ac, W_ac, GR_ac, TensorOperations.DefaultBackend(), alloc)
    yac_s = _with_bw_deriv(:on; chunks) do
        apply_into_scratch(Hac_a, x_ac, alloc)
    end
    @test _relerr(yac_s, yac_off) <= rtol || norm(yac_s - yac_off) <= atol
    yac_ip = copy(yac_off)
    fill!(yac_ip.data, NaN)
    _with_bw_deriv(:on; chunks) do
        @test KrylovKit._supports_inplace_apply(Hac_a, x_ac)
        w = KrylovKit._apply_inplace!(yac_ip, Hac_a, x_ac)
        @test w === yac_ip
    end
    @test all(isfinite, yac_ip.data)
    @test _relerr(yac_ip, yac_off) <= rtol || norm(yac_ip - yac_off) <= atol

    # Alias guard: if y === x (when spaces match), _apply_inplace! returns nothing
    if space(yac_off) == space(x_ac)
        _with_bw_deriv(:on; chunks) do
            @test isnothing(KrylovKit._apply_inplace!(x_ac, Hac, x_ac))
        end
    end

    # AC2 derivative
    W1 = randn(rng, T, WL' ⊗ P1 ← P1 ⊗ WM)
    W2 = randn(rng, T, WM ⊗ P2 ← P2 ⊗ WR)
    x_ac2 = randn(rng, T, VLp ⊗ P1 ← VRp ⊗ P2')
    Hac2 = MPO_AC2_Hamiltonian(GL_ac, W1, W2, GR_ac)
    yac2_off = _with_bw_deriv(:off) do
        Hac2(x_ac2)
    end
    yac2_auto = _with_bw_deriv(:auto) do
        Hac2(x_ac2)
    end
    @test yac2_auto.data == yac2_off.data
    yac2_on = _with_bw_deriv(:on; chunks) do
        Hac2(x_ac2)
    end
    @test _relerr(yac2_on, yac2_off) <= rtol || norm(yac2_on - yac2_off) <= atol
    yac2_ip = copy(yac2_off)
    fill!(yac2_ip.data, NaN)
    _with_bw_deriv(:on; chunks) do
        @test KrylovKit._supports_inplace_apply(Hac2, x_ac2)
        w = KrylovKit._apply_inplace!(yac2_ip, Hac2, x_ac2)
        @test w === yac2_ip
    end
    @test all(isfinite, yac2_ip.data)
    @test _relerr(yac2_ip, yac2_off) <= rtol || norm(yac2_ip - yac2_off) <= atol
end

@testset "Blockwise derivative CPU parity, defaults & fallbacks" begin
    @testset "Defaults & env var parsing" begin
        _withenv_config(
            "MPSKIT_DERIVATIVE_BLOCKWISE" => nothing,
            "MPSKIT_DERIVATIVE_CHUNKS" => nothing,
            "MPSKIT_DERIVATIVE_MIN_BYTES" => nothing,
            "MPSKIT_DERIVATIVE_VRAM_FRACTION" => nothing,
            "MPSKIT_DERIVATIVE_BLOCKWISE_VRAM_FRACTION" => nothing,
        ) do
            @test Defaults.derivative_blockwise_mode() === :auto
            @test Defaults.derivative_chunk_count() == 8
            @test Defaults.derivative_min_bytes() == 1 << 20
            @test Defaults.derivative_blockwise_vram_frac() == 0.25
        end
        _withenv_config("MPSKIT_DERIVATIVE_BLOCKWISE" => "on") do
            @test Defaults.derivative_blockwise_mode() === :on
        end
        _withenv_config("MPSKIT_DERIVATIVE_BLOCKWISE" => "always") do
            @test Defaults.derivative_blockwise_mode() === :on
        end
        _withenv_config("MPSKIT_DERIVATIVE_BLOCKWISE" => "off") do
            @test Defaults.derivative_blockwise_mode() === :off
        end
        _withenv_config("MPSKIT_DERIVATIVE_BLOCKWISE" => "bogus") do
            @test_throws ArgumentError Defaults.derivative_blockwise_mode()
        end
        _withenv_config("MPSKIT_DERIVATIVE_CHUNKS" => "4") do
            @test Defaults.derivative_chunk_count() == 4
        end
        _withenv_config("MPSKIT_DERIVATIVE_VRAM_FRACTION" => "0.4") do
            @test Defaults.derivative_blockwise_vram_frac() == 0.4
        end
    end

    @testset "Auto chunk selector" begin
        MiB = Int64(1 << 20)
        GiB = Int64(1 << 30)
        @test MPSKit._choose_auto_derivative_chunks(100 * MiB, 40 * GiB, 0.25, 2; min_bytes = MiB) == 0
        @test MPSKit._choose_auto_derivative_chunks(512 * 1024, 1 * MiB, 0.25, 2; min_bytes = MiB) == 0
        @test MPSKit._choose_auto_derivative_chunks(1 * GiB, nothing, 0.25, 2; min_bytes = MiB) == 0
        @test MPSKit._choose_auto_derivative_chunks(1 * GiB, 2 * GiB, Inf, 2; min_bytes = MiB) == 0
        # v = 1 GiB, d_factor = 2: unchunked = 5 GiB; budget = 2.5 GiB (free=10 GiB, frac=0.25) -> K=2 (2.05 GiB)
        @test MPSKit._choose_auto_derivative_chunks(1 * GiB, 10 * GiB, 0.25, 2; min_bytes = MiB) == 2
        # budget = 1.2 GiB (free=4.8 GiB) -> K=4 (1.05 GiB)
        @test MPSKit._choose_auto_derivative_chunks(1 * GiB, Int64(4915) * MiB, 0.25, 2; min_bytes = MiB) == 4
        # budget = 0.6 GiB (free=2.4 GiB) -> K=8 (0.55 GiB)
        @test MPSKit._choose_auto_derivative_chunks(1 * GiB, Int64(2458) * MiB, 0.25, 2; min_bytes = MiB) == 8
        # budget = 0.35 GiB -> K=16 (0.30 GiB)
        @test MPSKit._choose_auto_derivative_chunks(1 * GiB, Int64(1434) * MiB, 0.25, 2; min_bytes = MiB) == 16
        # very tight -> clamps to 32
        @test MPSKit._choose_auto_derivative_chunks(1 * GiB, 100 * MiB, 0.25, 2; min_bytes = MiB) == 32
    end

    _fast_tests || @testset "Dense parity across symmetries & precisions" begin
        # 1. Trivial (F64 & F32, duals & non-equal dims)
        _check_dense_derivatives("Trivial F64", ℂ^11, ℂ^9, ℂ^8, ℂ^10, ℂ^5, ℂ^4, ℂ^6, ℂ^2, ℂ^2; T = ComplexF64, chunks = 4)
        _check_dense_derivatives("Trivial F32", ℂ^11, ℂ^9, ℂ^8, ℂ^10, ℂ^5, ℂ^4, ℂ^6, ℂ^2, ℂ^2; T = ComplexF32, chunks = 4)
        _check_dense_derivatives("Trivial duals", (ℂ^9)', (ℂ^7)', (ℂ^8)', (ℂ^6)', (ℂ^4)', ℂ^3, (ℂ^5)', (ℂ^2)', ℂ^3; T = ComplexF64, chunks = 3)

        # 2. U1Irrep (with duals, non-equal bonds, d=2 and d=3)
        V1 = U1Space(-2 => 2, -1 => 4, 0 => 6, 1 => 4, 2 => 2)
        V2 = U1Space(-2 => 1, -1 => 3, 0 => 5, 1 => 3, 2 => 2)
        W1 = U1Space(-1 => 2, 0 => 3, 1 => 2)
        W2 = U1Space(-1 => 1, 0 => 4, 1 => 1)
        P_u1 = U1Space(0 => 1, 1 => 1)
        _check_dense_derivatives("U1 F64", V1, V2, V1, V2, W1, W2, W1, P_u1, P_u1; T = ComplexF64, chunks = 4)
        _check_dense_derivatives("U1 F32", V1, V2, V1, V2, W1, W2, W1, P_u1, P_u1; T = ComplexF32, chunks = 4)
        _check_dense_derivatives("U1 duals", V1', V2', V1', V2', W1', W2', W1', P_u1', P_u1'; T = ComplexF64, chunks = 5)

        # 3. Z2Irrep (fewer sectors than K=6 -> exercises degeneracy-range splitting!)
        Vz = Z2Space(0 => 9, 1 => 7)
        Wz = Z2Space(0 => 3, 1 => 2)
        Pz = Z2Space(0 => 1, 1 => 1)
        _check_dense_derivatives("Z2 split", Vz, Vz, Vz, Vz, Wz, Wz, Wz, Pz, Pz; T = ComplexF64, chunks = 6)

        # 4. U1Irrep ⊠ Z3Irrep ⊠ U1Irrep (matches production symmetry family)
        I3 = U1Irrep ⊠ ZNIrrep{3} ⊠ U1Irrep
        V3 = Vect[I3](
            (0, 0, 0) => 3, (1, 1, 0) => 2, (0, 2, 1) => 2,
            (-1, 0, 1) => 2, (1, 2, 1) => 3, (0, 1, 0) => 2,
        )
        W3 = Vect[I3]((0, 0, 0) => 2, (1, 1, 0) => 1, (-1, 2, 0) => 1, (0, 1, 1) => 1)
        P3 = Vect[I3]((0, 0, 0) => 1, (1, 1, 0) => 1)
        _check_dense_derivatives("U1xZ3xU1", V3, V3, V3, V3, W3, W3, W3, P3, P3; T = ComplexF64, chunks = 4)
    end

    _fast_tests || @testset "Multi-block & JordanMPO_AC/AC2/C parity (prepare=:never)" begin
        P = U1Space(0 => 1, 1 => 1)
        T = ComplexF64
        Sz = TensorMap(T[-0.5 0; 0 0.5], P ← P)
        h_nn = randn(MersenneTwister(77), T, P ⊗ P ← P ⊗ P)
        h_nn = (h_nn + h_nn') / 2
        L = 2
        H = InfiniteMPOHamiltonian(
            PeriodicVector(fill(P, L)),
            ((i,) => 0.3 * Sz for i in 1:L)...,
            ((i, i + 1) => h_nn for i in 1:L)...,
            ((i, i + 2) => 0.5 * h_nn for i in 1:L)...,
            ((i, i + 3) => 0.25 * h_nn for i in 1:L)...,
        )
        # Keep both uncompressed multi-block and compressed [1, D, 1] forms
        for (tag, Hcur) in (("multi-block", H), ("compressed-1D1", changebonds(H, SvdCut(; trunc = trunctol(; rtol = 1.0e-8)))))
            V = U1Space(-2 => 2, -1 => 3, 0 => 4, 1 => 3, 2 => 2)
            Random.seed!(101)
            ψ = InfiniteMPS(rand, T, fill(P, L), fill(V, L); tol = 1.0e-6, maxiter = 10)
            envs = environments(ψ, Hcur, ψ; maxiter = 5, krylovdim = 8)

            # C
            Hc = MPSKit.C_hamiltonian(1, ψ, Hcur, ψ, envs; prepare = :never)
            yc_off = _with_bw_deriv(:off) do
                Hc(ψ.C[1])
            end
            yc_on = _with_bw_deriv(:on; chunks = 4) do
                Hc(ψ.C[1])
            end
            @test _relerr(yc_on, yc_off) <= 1.0e-12

            # AC (OOP + in-place)
            Hac = MPSKit.AC_hamiltonian(1, ψ, Hcur, ψ, envs; prepare = :never)
            yac_off = _with_bw_deriv(:off) do
                Hac(ψ.AC[1])
            end
            yac_on = _with_bw_deriv(:on; chunks = 4) do
                Hac(ψ.AC[1])
            end
            @test _relerr(yac_on, yac_off) <= 1.0e-12
            yac_ip = copy(yac_off)
            fill!(yac_ip.data, NaN)
            _with_bw_deriv(:on; chunks = 4) do
                w = KrylovKit._apply_inplace!(yac_ip, Hac, ψ.AC[1])
                @test w === yac_ip
            end
            @test _relerr(yac_ip, yac_off) <= 1.0e-12

            # AC2
            Hac2 = MPSKit.AC2_hamiltonian(1, ψ, Hcur, ψ, envs; prepare = :never)
            ac2 = MPSKit.AC2(ψ, 1)
            yac2_off = _with_bw_deriv(:off) do
                Hac2(ac2)
            end
            yac2_on = _with_bw_deriv(:on; chunks = 4) do
                Hac2(ac2)
            end
            @test _relerr(yac2_on, yac2_off) <= 1.0e-12
        end
    end

    @testset "Non-Bosonic & non-UniqueFusion fall back cleanly" begin
        Vf = Vect[FermionParity](0 => 3, 1 => 3)
        Wf = Vect[FermionParity](0 => 2, 1 => 2)
        Pf = Vect[FermionParity](0 => 1, 1 => 1)
        GLf = randn(ComplexF64, Vf ⊗ Wf ← Vf)
        GRf = randn(ComplexF64, Vf ⊗ Wf ← Vf)
        Wof = randn(ComplexF64, Wf' ⊗ Pf ← Pf ⊗ Wf)
        xf = randn(ComplexF64, Vf ⊗ Pf ← Vf)
        Hf = MPO_AC_Hamiltonian(GLf, Wof, GRf)
        @test !_with_bw_deriv(:on) do
            KrylovKit._supports_inplace_apply(Hf, xf)
        end
        @test _with_bw_deriv(() -> Hf(xf), :on).data == _with_bw_deriv(() -> Hf(xf), :off).data

        Vs = Rep[SU₂](0 => 2, 1 // 2 => 2, 1 => 1)
        Ws = Rep[SU₂](0 => 2, 1 => 1)
        Ps = Rep[SU₂](1 // 2 => 1)
        GLs = randn(ComplexF64, Vs ⊗ Ws ← Vs)
        GRs = randn(ComplexF64, Vs ⊗ Ws ← Vs)
        Wos = randn(ComplexF64, Ws' ⊗ Ps ← Ps ⊗ Ws)
        xs = randn(ComplexF64, Vs ⊗ Ps ← Vs)
        Hs = MPO_AC_Hamiltonian(GLs, Wos, GRs)
        @test !_with_bw_deriv(:on) do
            KrylovKit._supports_inplace_apply(Hs, xs)
        end
        @test _with_bw_deriv(() -> Hs(xs), :on).data == _with_bw_deriv(() -> Hs(xs), :off).data
    end
end
