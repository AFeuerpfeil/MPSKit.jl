println("
------------------------------------
|   Blockwise MPO Transfer Tests   |
------------------------------------
")

using Test
using Random
using LinearAlgebra
using TensorKit
using TensorOperations
using VectorInterface
using MPSKit
using MPSKit: Defaults, transfer_left, transfer_right, transfer_left!, transfer_right!

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _with_blockwise(f, mode::Symbol; chunks::Int = 8, min_bytes::Int = 0)
    old_m = Defaults.transfer_blockwise[]
    old_k = Defaults.transfer_blockwise_chunks[]
    old_b = Defaults.transfer_blockwise_min_bytes[]
    Defaults.set_transfer_blockwise!(mode)
    Defaults.set_transfer_chunk_count!(chunks)
    Defaults.set_transfer_min_bytes!(min_bytes)
    try
        return f()
    finally
        Defaults.set_transfer_blockwise!(old_m)
        Defaults.set_transfer_chunk_count!(old_k)
        Defaults.set_transfer_min_bytes!(old_b)
    end
end

function _check_blockwise_parity(label, V1, V2, V4, Vm1, Vm2, Vm3, P_in, P_out; T = ComplexF64, chunks = 4)
    rng = MersenneTwister(12345 + hash(label) % 1000)
    xL = randn(rng, T, V1 ⊗ V2 ← V4)
    AL = randn(rng, T, V4 ⊗ P_in ← Vm3)
    OL = randn(rng, T, V2' ⊗ P_out ← P_in ⊗ Vm2)
    AbL = randn(rng, T, V1 ⊗ P_out ← Vm1)

    xR = randn(rng, T, V1 ⊗ V2 ← V4)
    AR = randn(rng, T, Vm1 ⊗ P_in ← V1)
    OR = randn(rng, T, Vm2 ⊗ P_out ← P_in ⊗ V2)
    AbR = randn(rng, T, Vm3 ⊗ P_out ← V4)

    yL_ref = _with_blockwise(:off) do
        transfer_left(xL, OL, AL, AbL)
    end
    yR_ref = _with_blockwise(:off) do
        transfer_right(xR, OR, AR, AbR)
    end

    # :auto on CPU must be bit-identical to :off
    yL_auto = copy(yL_ref)
    fill!(yL_auto.data, NaN)
    _with_blockwise(:auto) do
        transfer_left!(yL_auto, xL, OL, AL, AbL, One(), Zero())
    end
    yL_off = copy(yL_ref)
    fill!(yL_off.data, NaN)
    _with_blockwise(:off) do
        transfer_left!(yL_off, xL, OL, AL, AbL, One(), Zero())
    end
    @test yL_auto.data == yL_off.data

    yR_auto = copy(yR_ref)
    fill!(yR_auto.data, NaN)
    _with_blockwise(:auto) do
        transfer_right!(yR_auto, xR, OR, AR, AbR, One(), Zero())
    end
    yR_off = copy(yR_ref)
    fill!(yR_off.data, NaN)
    _with_blockwise(:off) do
        transfer_right!(yR_off, xR, OR, AR, AbR, One(), Zero())
    end
    @test yR_auto.data == yR_off.data

    # α/β grid with :always
    ab_grid = (
        (One(), Zero()),
        (1.0, 0.0),
        (Zero(), One()),
        (0.0, 1.0),
        (Zero(), Zero()),
        (0.0, 0.3 - 0.1im),
        (0.3 - 0.2im, 0.7 + 0.1im),
        (0.4 + 0.5im, One()),
    )

    for (α, β) in ab_grid
        y0L = randn(rng, T, space(yL_ref))
        yL_b = copy(y0L)
        yL_o = copy(y0L)
        if MPSKit._iszero_scalar(β)
            fill!(yL_b.data, NaN)
            fill!(yL_o.data, NaN)
        end
        _with_blockwise(:off) do
            transfer_left!(yL_o, xL, OL, AL, AbL, α, β)
        end
        _with_blockwise(:always; chunks) do
            transfer_left!(yL_b, xL, OL, AL, AbL, α, β)
        end
        @test all(isfinite, yL_b.data)
        @test isapprox(yL_b, yL_o; atol = 1e-11, rtol = 1e-11)

        y0R = randn(rng, T, space(yR_ref))
        yR_b = copy(y0R)
        yR_o = copy(y0R)
        if MPSKit._iszero_scalar(β)
            fill!(yR_b.data, NaN)
            fill!(yR_o.data, NaN)
        end
        _with_blockwise(:off) do
            transfer_right!(yR_o, xR, OR, AR, AbR, α, β)
        end
        _with_blockwise(:always; chunks) do
            transfer_right!(yR_b, xR, OR, AR, AbR, α, β)
        end
        @test all(isfinite, yR_b.data)
        @test isapprox(yR_b, yR_o; atol = 1e-11, rtol = 1e-11)
    end
end

@testset "Blockwise transfer CPU parity & fallbacks" begin
    # Verify default policy is :auto, memory-aware VRAM fraction 0.5, 1 MiB threshold, 8 chunks
    @test Defaults.transfer_blockwise_mode() === :auto
    @test Defaults.transfer_min_bytes() == 1 << 20
    @test Defaults.transfer_chunk_count() == 8
    @test Defaults.transfer_blockwise_vram_frac() == 0.5

    # Memory-aware auto chunk selector unit tests (mocked v_bytes / free_bytes / reserve_bytes)
    # Formula: est(k) = o_bytes + ceil(2.2 * d_in / k * v_bytes); for d_in=2:
    #   K=2 -> 2.2v, K=4 -> 1.1v, K=8 -> 0.55v, K=16 -> 0.275v, K=32 -> 0.1375v, K=64 -> 0.06875v.
    let MiB = Int64(1 << 20), GiB = Int64(1 << 30)
        @test MPSKit._choose_auto_blockwise_chunks(100 * MiB, 40 * GiB, 0.5, 2; min_bytes = MiB) == 0
        @test MPSKit._choose_auto_blockwise_chunks(512 * 1024, 1 * MiB, 0.5, 2; min_bytes = MiB) == 0
        @test MPSKit._choose_auto_blockwise_chunks(1 * GiB, nothing, 0.5, 2; min_bytes = MiB) == 0
        @test MPSKit._choose_auto_blockwise_chunks(1 * GiB, 4 * GiB, Inf, 2; min_bytes = MiB) == 0
        # v = 1 GiB, free = 8 GiB, frac = 0.5 -> budget = 4 GiB < 8 GiB; K=2 est = 2.2 GiB fits
        @test MPSKit._choose_auto_blockwise_chunks(1 * GiB, 8 * GiB, 0.5, 2; min_bytes = MiB) == 2
        # v = 1 GiB, free = 3 GiB, frac = 0.5 -> budget = 1.5 GiB; K=4 est = 1.1 GiB fits
        @test MPSKit._choose_auto_blockwise_chunks(1 * GiB, 3 * GiB, 0.5, 2; min_bytes = MiB) == 4
        # v = 1 GiB, free = 1.6 GiB, frac = 0.5 -> budget = 0.8 GiB; K=8 est = 0.55 GiB fits
        @test MPSKit._choose_auto_blockwise_chunks(1 * GiB, Int64(1638) * MiB, 0.5, 2; min_bytes = MiB) == 8
        # v = 1 GiB, free = 0.8 GiB, frac = 0.5 -> budget = 0.4 GiB; K=16 est = 0.275 GiB fits
        @test MPSKit._choose_auto_blockwise_chunks(1 * GiB, Int64(820) * MiB, 0.5, 2; min_bytes = MiB) == 16
        # v = 1 GiB, free = 0.4 GiB, frac = 0.5 -> budget = 0.2 GiB; K=32 est = 0.1375 GiB fits
        @test MPSKit._choose_auto_blockwise_chunks(1 * GiB, Int64(410) * MiB, 0.5, 2; min_bytes = MiB) == 32
        # v = 1 GiB, free = 0.2 GiB, frac = 0.5 -> budget = 0.1 GiB; K=64 est = 0.06875 GiB fits
        @test MPSKit._choose_auto_blockwise_chunks(1 * GiB, Int64(205) * MiB, 0.5, 2; min_bytes = MiB) == 64
        # Very tight VRAM -> clamps to max chunk count 64
        @test MPSKit._choose_auto_blockwise_chunks(1 * GiB, 50 * MiB, 0.5, 2; min_bytes = MiB) == 64
        # Krylov basis reserve reduces effective free VRAM:
        # v = 4 GiB, free = 25 GiB, reserve = 5*4 = 20 GiB -> eff_free = 5 GiB -> budget = 2.5 GiB -> K=8 (est 2.2 GiB)
        @test MPSKit._choose_auto_blockwise_chunks(
            4 * GiB, 25 * GiB, 0.5, 2; min_bytes = MiB, reserve_bytes = 20 * GiB
        ) == 8
        # Budget override caps scratch selection directly
        @test MPSKit._choose_auto_blockwise_chunks(
            1 * GiB, 40 * GiB, 0.5, 2; min_bytes = MiB, budget_override = 300 * MiB
        ) == 16
        # Task-local Krylov basis reservation from `_with_krylov_basis_reservation` is reused directly
        MPSKit._with_krylov_basis_reservation(6 * GiB) do
            @test MPSKit._blockwise_krylov_reserve_bytes(1 * GiB) == 6 * GiB
        end
        # Outside a solve, falls back to conservative `(Defaults.device_krylovdim + 1) * v_bytes`
        @test MPSKit._blockwise_krylov_reserve_bytes(1 * GiB) == Int64(Defaults.device_krylovdim + 1) * GiB
    end

    # 1. U1Irrep (with duals and non-equal bonds)
    V_u1_a = U1Space(-2 => 2, -1 => 3, 0 => 4, 1 => 3, 2 => 2)
    V_u1_b = U1Space(-2 => 1, -1 => 3, 0 => 5, 1 => 2, 2 => 2)
    W_u1 = U1Space(-1 => 2, 0 => 3, 1 => 2)
    P_u1 = U1Space(0 => 1, 1 => 1)
    _check_blockwise_parity("U1 standard", V_u1_a, W_u1', V_u1_b, V_u1_b, W_u1, V_u1_a, P_u1, P_u1; chunks = 3)
    _check_blockwise_parity("U1 duals", V_u1_a', W_u1, V_u1_b', V_u1_b', W_u1', V_u1_a', P_u1', P_u1'; chunks = 4)

    # 2. U1Irrep with d = 3 and degenerate physical sector (dim(P[q]) > 1)
    P_u1_d3 = U1Space(0 => 2, 1 => 1)
    _check_blockwise_parity("U1 d=3 degen", V_u1_a, W_u1', V_u1_b, V_u1_b, W_u1, V_u1_a, P_u1_d3, P_u1_d3; chunks = 3)

    # 3. U1Irrep ⊠ Z2Irrep
    V_u1z2 = Vect[U1Irrep ⊠ Z2Irrep](
        (0, 0) => 3, (0, 1) => 2, (1, 0) => 2, (1, 1) => 3, (-1, 0) => 2, (-1, 1) => 2
    )
    W_u1z2 = Vect[U1Irrep ⊠ Z2Irrep]((0, 0) => 3, (0, 1) => 2, (1, 0) => 1, (-1, 0) => 1)
    P_u1z2 = Vect[U1Irrep ⊠ Z2Irrep]((0, 0) => 1, (1, 1) => 1)
    _check_blockwise_parity("U1xZ2", V_u1z2, W_u1z2', V_u1z2, V_u1z2, W_u1z2, V_u1z2, P_u1z2, P_u1z2; chunks = 4)
    _check_blockwise_parity("U1xZ2 duals", V_u1z2', W_u1z2, V_u1z2', V_u1z2', W_u1z2', V_u1z2', P_u1z2', P_u1z2'; chunks = 5)

    # 4. Trivial (d=2, d=3, with duals and remainder chunks)
    _check_blockwise_parity("Trivial d=2", ℂ^11, ℂ^5, ℂ^9, ℂ^7, ℂ^6, ℂ^8, ℂ^2, ℂ^2; chunks = 4)
    _check_blockwise_parity("Trivial d=3 duals", (ℂ^9)', (ℂ^4)', (ℂ^7)', (ℂ^6)', ℂ^5, (ℂ^8)', (ℂ^3)', (ℂ^3)'; chunks = 3)

    # 5. Non-Bosonic (FermionParity) & non-UniqueFusion (SU2Irrep) fall back cleanly
    Vf = Vect[FermionParity](0 => 3, 1 => 3)
    Wf = Vect[FermionParity](0 => 2, 1 => 2)
    Pf = Vect[FermionParity](0 => 1, 1 => 1)
    xf = randn(ComplexF64, Vf ⊗ Wf' ← Vf)
    Af = randn(ComplexF64, Vf ⊗ Pf ← Vf)
    Of = randn(ComplexF64, Wf ⊗ Pf ← Pf ⊗ Wf)
    yf = similar(xf)
    @test !_with_blockwise(:always) do
        MPSKit._use_blockwise_transfer(yf, xf, Of, Af, Af)
    end
    _with_blockwise(:always) do
        @test isapprox(transfer_left!(copy(yf), xf, Of, Af, Af, One(), Zero()), transfer_left(xf, Of, Af, Af))
    end

    Vs = Rep[SU₂](0 => 2, 1 // 2 => 2, 1 => 1)
    Ws = Rep[SU₂](0 => 2, 1 => 1)
    Ps = Rep[SU₂](1 // 2 => 1)
    xs = randn(ComplexF64, Vs ⊗ Ws' ← Vs)
    As = randn(ComplexF64, Vs ⊗ Ps ← Vs)
    Os = randn(ComplexF64, Ws ⊗ Ps ← Ps ⊗ Ws)
    ys = similar(xs)
    @test !_with_blockwise(:always) do
        MPSKit._use_blockwise_transfer(ys, xs, Os, As, As)
    end
    _with_blockwise(:always) do
        @test isapprox(transfer_left!(copy(ys), xs, Os, As, As, One(), Zero()), transfer_left(xs, Os, As, As))
    end
end
