println("
---------------------------
|   Utility & Precision   |
---------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: mul_front, mul_front!, mul_tail, mul_tail!, _is_contiguous_2to1
using MPSKit: Defaults, DynamicTol, AdaptiveKrylov, adapt_solver
using MPSKit: DefaultBackend, DefaultAllocator, BufferAllocator, ManualAllocator
using MPSKit: _precision_integrator, _precision_tolgauge, _clamp_tolgauge,
    _trunc_min_tol, _resolve_svd_alg, _resolve_svd_alg_for_trunc, _resolve_exact_svd_alg
using MPSKit: left_gauge, right_gauge, left_gauge!, right_gauge!, gauge!
using MPSKit: PrecomputedDerivative, PrecomputedCDerivative, PrecomputedACDerivative,
    PrecomputedAC2Derivative, precomputed_type, prepared_operator_type, fuse_legs,
    apply_into_scratch, graph_captured_operator, release!, in_scratch
using MatrixAlgebraKit: TruncatedAlgorithm, truncrank, trunctol, truncerror, notrunc,
    truncmultiplets, truncfilter, DefaultAlgorithm, Jacobi
using TensorKit
using BlockTensorKit: BlockTensorMap, SumSpace, nonzero_values
using VectorInterface: One, Zero, scale!
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _ref_mul_front!(C, A, B, α, β)
    for ((f₁, f₂), c) in subblocks(C)
        u = first(f₁.uncoupled)
        a = block(A, u)
        if isempty(a) || !haskey(TensorKit.subblockstructure(space(B)), (f₁, f₂))
            scale!(c, β)
            continue
        end
        b = B[f₁, f₂]
        MPSKit.TensorOperations.tensorcontract!(
            c,
            a, ((1,), (2,)), false,
            b, ((1,), ntuple(i -> i + 1, numind(B) - 1)), false,
            (ntuple(identity, numout(C)), ntuple(i -> i + numout(C), numin(C))),
            α, β, DefaultBackend(), DefaultAllocator()
        )
    end
    return C
end

@testset "mul_front! contiguous GEMM fast path & fallback" begin
    rng = MersenneTwister(42)

    # (V_out, V_in, P, V_R, label)
    cases = [
        (ℂ^3, ℂ^4, ℂ^2, ℂ^5, "Trivial"),
        (ℂ^3, ℂ^4, ℂ^1, ℂ^5, "Trivial size-1 middle"),
        (ℂ^1, ℂ^4, ℂ^2, ℂ^1, "Trivial size-1 ends"),
        (
            U1Space(-1 => 2, 0 => 3, 1 => 2),
            U1Space(-1 => 3, 0 => 2, 1 => 4),
            U1Space(0 => 2),
            U1Space(-1 => 2, 0 => 3, 1 => 2),
            "U1Irrep contiguous",
        ),
        (
            U1Space(-1 => 2, 0 => 3, 1 => 2),
            U1Space(-1 => 3, 0 => 2, 1 => 4),
            U1Space(-1 => 1, 1 => 1),
            U1Space(-1 => 2, 0 => 3, 1 => 2),
            "U1Irrep multi-tree",
        ),
        (
            SU2Space(0 => 2, 1 // 2 => 3, 1 => 1),
            SU2Space(0 => 3, 1 // 2 => 2, 1 => 2),
            SU2Space(1 // 2 => 1),
            SU2Space(0 => 2, 1 // 2 => 2, 1 => 2),
            "SU2Irrep",
        ),
    ]

    @testset "$label ($T)" for (V_out, V_in, P, V_R, label) in cases,
            T in (Float32, ComplexF32, ComplexF64)
        A = randn(rng, T, V_out ← V_in)
        B = randn(rng, T, V_in ⊗ P ← V_R)
        C_init = randn(rng, T, V_out ⊗ P ← V_R)

        # Verify our test suite hits both the contiguous fast path and multi-tree fallback
        if label == "Trivial" || label == "U1Irrep contiguous"
            strB = TensorKit.subblockstructure(space(B))
            @test any(v -> _is_contiguous_2to1(v[1], v[2]), values(strB))
        end

        for (α, β) in ((One(), Zero()), (T(2.25), zero(T)), (T(-0.75), T(1.5)))
            C_ref = copy(C_init)
            _ref_mul_front!(C_ref, A, B, α, β)
            for allocator in (DefaultAllocator(), BufferAllocator(), ManualAllocator())
                C = copy(C_init)
                if β == Zero() || β == zero(T)
                    fill!(C.data, T(NaN))
                end
                mul_front!(C, A, B, α, β, DefaultBackend(), allocator)
                @test C ≈ C_ref rtol = 20 * eps(real(T))
            end
        end

        # Verify equivalence with canonical tensor contraction A * _transpose_tail(B)
        C_alg = MPSKit._transpose_front(A * MPSKit._transpose_tail(B))
        @test mul_front(A, B) ≈ C_alg rtol = 20 * eps(real(T))
    end

    @testset "mixed precision & rank > 2←1 fallback" begin
        A32 = randn(rng, Float32, ℂ^3 ← ℂ^4)
        Bc32 = randn(rng, ComplexF32, ℂ^4 ⊗ ℂ^2 ← ℂ^5)
        C_mixed = mul_front(A32, Bc32)
        C_ref = MPSKit._transpose_front(A32 * MPSKit._transpose_tail(Bc32))
        @test C_mixed ≈ C_ref

        V = U1Space(-1 => 2, 0 => 2, 1 => 1)
        A = randn(rng, ComplexF64, V ← V)
        B22 = randn(rng, ComplexF64, V ⊗ U1Space(0 => 1) ← U1Space(0 => 1) ⊗ V)
        @test mul_front(A, B22) ≈ MPSKit._transpose_as(A * MPSKit._transpose_tail(B22), B22)
    end

    @testset "missing A sector scales C by β" begin
        V_out = U1Space(0 => 2, 1 => 2, -1 => 2)
        V_in = U1Space(0 => 2, 1 => 2)
        P0 = U1Space(0 => 1)
        A = randn(rng, ComplexF64, V_out ← V_in)
        B = randn(rng, ComplexF64, V_in ⊗ P0 ← V_out)
        C_init = randn(rng, ComplexF64, V_out ⊗ P0 ← V_out)
        @test !TensorKit.hasblock(A, U1Irrep(-1))
        @test isempty(block(A, U1Irrep(-1)))
        @test any(p -> first(first(p.first).uncoupled) == U1Irrep(-1) && !isempty(p.second), subblocks(C_init))

        # β != Zero()
        C_ref = _ref_mul_front!(copy(C_init), A, B, 1.5, 0.5)
        C = copy(C_init)
        mul_front!(C, A, B, 1.5, 0.5)
        @test C ≈ C_ref

        # β == Zero() with NaN-filled C.data (missing sector must be zeroed without leaving NaN)
        C_ref0 = _ref_mul_front!(copy(C_init), A, B, 1.5, Zero())
        C0 = copy(C_init)
        fill!(C0.data, ComplexF64(NaN, NaN))
        mul_front!(C0, A, B, 1.5, Zero())
        @test all(isfinite, C0.data)
        @test C0 ≈ C_ref0

        # AdjointTensorMap with missing sector
        A_adj = adjoint(randn(rng, ComplexF64, V_in ← V_out))
        @test !TensorKit.hasblock(A_adj, U1Irrep(-1))
        C_adj_ref = _ref_mul_front!(copy(C_init), A_adj, B, 1.5, 0.5)
        C_adj = copy(C_init)
        mul_front!(C_adj, A_adj, B, 1.5, 0.5)
        @test C_adj ≈ C_adj_ref

        C_adj_ref0 = _ref_mul_front!(copy(C_init), A_adj, B, 1.5, Zero())
        C_adj0 = copy(C_init)
        fill!(C_adj0.data, ComplexF64(NaN, NaN))
        mul_front!(C_adj0, A_adj, B, 1.5, Zero())
        @test all(isfinite, C_adj0.data)
        @test C_adj0 ≈ C_adj_ref0

        # BlockTensorMap with missing sector
        A_blk = BlockTensorMap(randn(rng, ComplexF64, SumSpace(V_out) ← SumSpace(V_in)))
        B_blk = BlockTensorMap(randn(rng, ComplexF64, (SumSpace(V_in) ⊗ SumSpace(P0)) ← SumSpace(V_out)))
        C_blk_init = BlockTensorMap(randn(rng, ComplexF64, (SumSpace(V_out) ⊗ SumSpace(P0)) ← SumSpace(V_out)))
        @test !TensorKit.hasblock(A_blk, U1Irrep(-1))
        C_blk_ref = _ref_mul_front!(copy(C_blk_init), TensorMap(A_blk), TensorMap(B_blk), 1.5, 0.5)
        C_blk = copy(C_blk_init)
        mul_front!(C_blk, A_blk, B_blk, 1.5, 0.5)
        @test TensorMap(C_blk) ≈ C_blk_ref

        # numout(B) > 2 (non-GEMM tensorcontract! fallback path) with missing sector in A
        B3 = randn(rng, ComplexF64, V_in ⊗ P0 ⊗ P0 ← V_out)
        C3_init = randn(rng, ComplexF64, V_out ⊗ P0 ⊗ P0 ← V_out)
        @test any(p -> first(first(p.first).uncoupled) == U1Irrep(-1) && !isempty(p.second), subblocks(C3_init))
        C3_ref = _ref_mul_front!(copy(C3_init), A, B3, 1.5, 0.5)
        C3 = copy(C3_init)
        mul_front!(C3, A, B3, 1.5, 0.5)
        @test C3 ≈ C3_ref

        C3_ref0 = _ref_mul_front!(copy(C3_init), A, B3, 1.5, Zero())
        C3_0 = copy(C3_init)
        fill!(C3_0.data, ComplexF64(NaN, NaN))
        mul_front!(C3_0, A, B3, 1.5, Zero())
        @test all(isfinite, C3_0.data)
        @test C3_0 ≈ C3_ref0
    end

    @testset "popfirst!-shifted Vector storage" begin
        V_out, V_in, P, V_R = ℂ^3, ℂ^4, ℂ^2, ℂ^5
        A = randn(rng, ComplexF64, V_out ← V_in)
        B = randn(rng, ComplexF64, V_in ⊗ P ← V_R)
        C_init = randn(rng, ComplexF64, V_out ⊗ P ← V_R)
        C_ref = _ref_mul_front!(copy(C_init), A, B, 1.25, -0.5)

        c_data = vcat(ComplexF64(999, -999), C_init.data)
        popfirst!(c_data)
        b_data = vcat(ComplexF64(-888, 888), B.data)
        popfirst!(b_data)
        @static if isdefined(Core, :Memory)
            @test Base.memoryrefoffset(c_data.ref) > 1
            @test Base.memoryrefoffset(b_data.ref) > 1
        end
        C_shifted = TensorMap(c_data, space(C_init))
        B_shifted = TensorMap(b_data, space(B))
        mul_front!(C_shifted, A, B_shifted, 1.25, -0.5)
        @test C_shifted ≈ C_ref
    end
end

@testset "mul_tail! with numin(A) >= 2" begin
    rng = MersenneTwister(123)

    @testset "numout=1, numin=2 ($label)" for (V1, V2_in, V2_out, V3, label) in (
            (ℂ^3, ℂ^4, ℂ^5, ℂ^2, "Trivial"),
            (
                U1Space(-1 => 2, 0 => 2, 1 => 2),
                U1Space(-1 => 3, 0 => 2, 1 => 2),
                U1Space(-1 => 2, 0 => 3, 1 => 1),
                U1Space(-1 => 1, 1 => 1),
                "U1Irrep",
            ),
            (
                SU2Space(0 => 2, 1 // 2 => 2, 1 => 1),
                SU2Space(0 => 2, 1 // 2 => 3, 1 => 1),
                SU2Space(0 => 3, 1 // 2 => 2, 1 => 2),
                SU2Space(1 // 2 => 1),
                "SU2Irrep",
            ),
        )
        A = randn(rng, ComplexF64, V1 ← V2_in ⊗ V3)
        B = randn(rng, ComplexF64, V2_in ← V2_out)
        @tensor C_ref[-1; -2 -3] := A[-1; 1 -3] * B[1; -2]

        @test mul_tail(A, B) ≈ C_ref

        for (α, β) in ((One(), Zero()), (1.75 - 0.5im, 0.0), (-0.5 + 0.25im, 2.0 + 0.1im))
            C_init = randn(rng, ComplexF64, V1 ← V2_out ⊗ V3)
            C = copy(C_init)
            if β == Zero() || β == 0.0
                fill!(C.data, ComplexF64(NaN, NaN))
            end
            mul_tail!(C, A, B, α, β)
            @test C ≈ α * C_ref + (β == Zero() ? 0.0 : β) * C_init
        end
    end

    @testset "numout=2, numin=2 & numout=1, numin=3 & numout=0, numin=2" begin
        V1, V2, V3, V4, V2p = ℂ^2, ℂ^3, ℂ^2, ℂ^3, ℂ^4
        A22 = randn(rng, ComplexF64, V1 ⊗ V4 ← V2 ⊗ V3)
        B = randn(rng, ComplexF64, V2 ← V2p)
        @tensor C22_ref[-1 -2; -3 -4] := A22[-1 -2; 1 -4] * B[1; -3]
        @test mul_tail(A22, B) ≈ C22_ref

        A13 = randn(rng, ComplexF64, V1 ← V2 ⊗ V3 ⊗ V4)
        @tensor C13_ref[-1; -2 -3 -4] := A13[-1; 1 -3 -4] * B[1; -2]
        @test mul_tail(A13, B) ≈ C13_ref

        A02 = randn(rng, ComplexF64, one(V1) ← V2 ⊗ V3)
        @tensor C02_tmp[-1 -2] := A02[1 -2] * B[1; -1]
        C02_ref = permute(C02_tmp, ((), (1, 2)))
        @test mul_tail(A02, B) ≈ C02_ref
    end

    @testset "numin=2 missing B sector scales C by β" begin
        V1 = U1Space(0 => 2, 1 => 2, -1 => 2)
        V2_in = U1Space(0 => 2, 1 => 2)
        V2_out = U1Space(0 => 2, 1 => 2, -1 => 2)
        V3 = U1Space(0 => 1, 1 => 1)
        A = randn(rng, ComplexF64, V1 ← V2_in ⊗ V3)
        B = randn(rng, ComplexF64, V2_in ← V2_out)
        @test !TensorKit.hasblock(B, U1Irrep(-1))
        @test isempty(block(B, U1Irrep(-1)))
        @tensor C_ref[-1; -2 -3] := A[-1; 1 -3] * B[1; -2]
        C_init = randn(rng, ComplexF64, V1 ← V2_out ⊗ V3)
        @test any(p -> first(last(p.first).uncoupled) == U1Irrep(-1) && !isempty(p.second), subblocks(C_init))

        # β != Zero()
        C = copy(C_init)
        mul_tail!(C, A, B, 2.0, -0.5)
        @test C ≈ 2.0 * C_ref - 0.5 * C_init

        # β == Zero() with NaN-filled C.data (missing sector must be zeroed without leaving NaN)
        C0 = copy(C_init)
        fill!(C0.data, ComplexF64(NaN, NaN))
        mul_tail!(C0, A, B, 2.0, Zero())
        @test all(isfinite, C0.data)
        @test C0 ≈ 2.0 * C_ref

        # AdjointTensorMap with missing sector
        B_adj = adjoint(randn(rng, ComplexF64, V2_out ← V2_in))
        @test !TensorKit.hasblock(B_adj, U1Irrep(-1))
        @tensor C_adj_ref[-1; -2 -3] := A[-1; 1 -3] * B_adj[1; -2]
        C_adj = copy(C_init)
        mul_tail!(C_adj, A, B_adj, 2.0, -0.5)
        @test C_adj ≈ 2.0 * C_adj_ref - 0.5 * C_init

        C_adj0 = copy(C_init)
        fill!(C_adj0.data, ComplexF64(NaN, NaN))
        mul_tail!(C_adj0, A, B_adj, 2.0, Zero())
        @test all(isfinite, C_adj0.data)
        @test C_adj0 ≈ 2.0 * C_adj_ref

        # BlockTensorMap with missing sector
        A_blk = BlockTensorMap(randn(rng, ComplexF64, SumSpace(V1) ← (SumSpace(V2_in) ⊗ SumSpace(V3))))
        B_blk = BlockTensorMap(randn(rng, ComplexF64, SumSpace(V2_in) ← SumSpace(V2_out)))
        C_blk_init = BlockTensorMap(randn(rng, ComplexF64, SumSpace(V1) ← (SumSpace(V2_out) ⊗ SumSpace(V3))))
        @test !TensorKit.hasblock(B_blk, U1Irrep(-1))
        A_tm, B_tm = TensorMap(A_blk), TensorMap(B_blk)
        @tensor C_blk_ref[-1; -2 -3] := A_tm[-1; 1 -3] * B_tm[1; -2]
        C_blk = copy(C_blk_init)
        mul_tail!(C_blk, A_blk, B_blk, 2.0, -0.5)
        @test TensorMap(C_blk) ≈ 2.0 * C_blk_ref - 0.5 * TensorMap(C_blk_init)
    end
end

@testset "precision-aware Float32 defaults & adapt_solver floor" begin
    f32_tol = max(Float64(eps(Float32)^(3 / 4)), Float64(100 * eps(Float32)))
    f32_floor = Float64(100 * eps(Float32))

    @test Defaults.default_tol() == 1.0e-10
    @test Defaults.default_tol(Float64) == 1.0e-10
    @test Defaults.default_tol(ComplexF64) == 1.0e-10
    @test Defaults.default_tol(Float32) ≈ f32_tol
    @test Defaults.default_tol(ComplexF32) ≈ f32_tol

    @test Defaults.default_tol_min() == 1.0e-14
    @test Defaults.default_tol_min(Float64) == 1.0e-14
    @test Defaults.default_tol_min(ComplexF64) == 1.0e-14
    @test Defaults.default_tol_min(Float32) ≈ f32_floor
    @test Defaults.default_tol_min(ComplexF32) ≈ f32_floor

    @test Defaults.default_tolgauge() == 1.0e-13
    @test Defaults.default_tolgauge(Float64) == 1.0e-13
    @test Defaults.default_tolgauge(ComplexF64) == 1.0e-13
    @test Defaults.default_tolgauge(Float32) ≈ f32_floor
    @test Defaults.default_tolgauge(ComplexF32) ≈ f32_floor

    # Optional type overloads on Defaults constructors
    @test Defaults.alg_eigsolve().tol_min == 1.0e-14
    @test Defaults.alg_eigsolve(Float32).tol_min ≈ f32_floor
    @test Defaults.alg_eigsolve(ComplexF32; dynamic_tols = false).tol ≈ f32_tol
    @test Defaults.alg_eigsolve(Float32; tol_min = 1.0e-5).tol_min == 1.0e-5
    @test Defaults.alg_eigsolve(Float32; adaptive = true).tol_min ≈ f32_floor

    @test Defaults.alg_expsolve().tol == 1.0e-10
    @test Defaults.alg_expsolve().eager === true
    @test Defaults.alg_expsolve(; ishermitian = false).eager === true
    @test Defaults.alg_expsolve(; eager = false).eager === false
    @test Defaults.alg_expsolve(Float32).tol ≈ f32_tol
    @test Defaults.alg_expsolve(ComplexF32; ishermitian = false).tol ≈ f32_tol
    @test Defaults.alg_expsolve(Float32; tol = 1.0e-4).tol == 1.0e-4

    @test Defaults.alg_gauge().tol_min == 1.0e-14
    @test Defaults.alg_gauge(Float32).tol_min ≈ f32_floor
    @test Defaults.alg_gauge(ComplexF32; dynamic_tols = false).tol ≈ f32_floor
    @test Defaults.alg_gauge(Float32; tol = 1.0e-4, dynamic_tols = false).tol == 1.0e-4

    # DynamicTol & AdaptiveKrylov constructors (including positional disambiguation)
    base = Defaults.alg_expsolve()
    @test DynamicTol(base).tol_min == 1.0e-6
    @test DynamicTol(base, Float32).tol_min ≈ f32_floor
    @test DynamicTol(base, ComplexF32).tol_min ≈ f32_floor
    @test DynamicTol(base, 1.0e-8, 1.0e-2, 0.1).tol_min == 1.0e-8
    @test AdaptiveKrylov().tol_min == 1.0e-12
    @test AdaptiveKrylov(Float32).tol_min ≈ f32_floor
    @test AdaptiveKrylov(ComplexF32).tol_min ≈ f32_floor
    @test AdaptiveKrylov(Float32; tol_min = 1.0e-4).tol_min == 1.0e-4

    # adapt_solver floor clamping
    dt_f64 = Defaults.alg_eigsolve()
    @test adapt_solver(dt_f64; g_global = 0.0).tol == 1.0e-14
    @test adapt_solver(dt_f64; g_global = 0.0, tol_floor = f32_floor).tol ≈ f32_floor
    @test adapt_solver(DynamicTol(base; tol_min = 1.0e-5); g_global = 0.0, tol_floor = f32_floor).tol ≈ f32_floor
    @test adapt_solver(DynamicTol(base; tol_min = 1.0e-4); g_global = 0.0, tol_floor = f32_floor).tol == 1.0e-4

    ak_f64 = AdaptiveKrylov()
    @test adapt_solver(ak_f64; g_global = 0.0).tol == 1.0e-12
    @test adapt_solver(ak_f64; g_global = 0.0, tol_floor = f32_floor).tol ≈ f32_floor
    @test adapt_solver(ak_f64; decay_rate = 0.5, g_local = 0.0, g_global = 0.0, tol_floor = f32_floor).tol ≈ f32_floor
    @test adapt_solver(AdaptiveKrylov(; tol_min = 1.0e-5); g_global = 0.0, tol_floor = f32_floor).tol ≈ f32_floor
    @test adapt_solver(AdaptiveKrylov(; tol_min = 1.0e-4); g_global = 0.0, tol_floor = f32_floor).tol == 1.0e-4

    # TDVP/TDVP2 precision guards leave Float64 and explicit integrators untouched
    ψ64 = FiniteMPS(randn, ComplexF64, 4, ℂ^2, ℂ^4)
    ψ32 = FiniteMPS(randn, ComplexF32, 4, ℂ^2, ℂ^4)
    default_int = Defaults.alg_expsolve()
    explicit_int = Defaults.alg_expsolve(; tol = 1.0e-7)
    @test _precision_integrator(default_int, ψ64).tol == 1.0e-10
    @test _precision_integrator(default_int, ψ32).tol ≈ f32_tol
    @test _precision_integrator(default_int, ψ32).eager === true
    @test _precision_integrator(default_int, ψ32).tol >= f32_floor
    @test _precision_integrator(explicit_int, ψ32).tol == 1.0e-7
    @test _precision_integrator(Defaults.alg_expsolve(; ishermitian = false), ψ32).tol ≈ f32_tol
    @test _precision_integrator(Defaults.alg_expsolve(; ishermitian = false), ψ32).eager === true
    @test _precision_tolgauge(Defaults.tolgauge, ψ64) == 1.0e-13
    @test _precision_tolgauge(Defaults.tolgauge, ψ32) ≈ f32_floor
    @test _precision_tolgauge(1.0e-4, ψ32) == 1.0e-4

    # _clamp_tolgauge / _clamp_mpo_tolgauge: F64 bit-identical, F32 clamped to 100*eps / 300*eps
    f32_clamp = Float64(100 * eps(Float32))
    f32_mpo_clamp = Float64(300 * eps(Float32))
    @test _clamp_tolgauge(Defaults.tolgauge, Float64) === Defaults.tolgauge
    @test _clamp_tolgauge(Defaults.tolgauge, ComplexF64) === Defaults.tolgauge
    @test _clamp_tolgauge(1.0e-15, Float64) === 1.0e-15
    @test _clamp_tolgauge(Defaults.tolgauge, Float32) ≈ f32_clamp
    @test _clamp_tolgauge(Defaults.tolgauge, ComplexF32) ≈ f32_clamp
    @test _clamp_tolgauge(1.0e-3, Float32) == 1.0e-3
    @test _clamp_tolgauge(1.0e-3, ComplexF32) == 1.0e-3
    @test MPSKit._clamp_mpo_tolgauge(Defaults.tolgauge, Float64) === Defaults.tolgauge
    @test MPSKit._clamp_mpo_tolgauge(Defaults.tolgauge, ComplexF32) ≈ f32_mpo_clamp
    @test MPSKit._clamp_mpo_tolgauge(1.0e-3, ComplexF32) == 1.0e-3

    # exact_svd_tol defaults & MPSKIT_EXACT_SVD_TOL env knob
    withenv_config("MPSKIT_EXACT_SVD_TOL" => nothing) do
        @test Defaults.exact_svd_tol(Float64) == 1.0e-6
        @test Defaults.exact_svd_tol(ComplexF64) == 1.0e-6
        @test Defaults.exact_svd_tol(Float32) == 1.0e-4
        @test Defaults.exact_svd_tol(ComplexF32) == 1.0e-4
    end
    withenv_config("MPSKIT_EXACT_SVD_TOL" => "0") do
        @test Defaults.exact_svd_tol(Float64) == 0.0
        @test Defaults.exact_svd_tol(Float32) == 0.0
    end
    withenv_config("MPSKIT_EXACT_SVD_TOL" => "1e-8") do
        @test Defaults.exact_svd_tol(Float64) == 1.0e-8
        @test Defaults.exact_svd_tol(Float32) == 1.0e-8
    end

    # _trunc_min_tol detection across MAK & TensorKit truncation strategies
    @test _trunc_min_tol(notrunc()) == Inf
    @test _trunc_min_tol(truncrank(16)) == Inf
    @test _trunc_min_tol(truncfilter(>(0))) == Inf
    @test _trunc_min_tol(truncspace(ℂ^4)) == Inf
    @test _trunc_min_tol(trunctol(; atol = 1.0e-12)) == 1.0e-12
    @test _trunc_min_tol(trunctol(; rtol = 1.0e-11)) == 1.0e-11
    @test _trunc_min_tol(trunctol(; atol = 1.0e-8, rtol = 1.0e-13)) == 1.0e-13
    @test _trunc_min_tol(trunctol()) == Inf
    @test _trunc_min_tol(truncerror(; atol = 1.0e-12)) == 1.0e-12
    @test _trunc_min_tol(truncerror(; rtol = 1.0e-11)) == 1.0e-11
    @test _trunc_min_tol(truncrank(32) & trunctol(; atol = 1.0e-12)) == 1.0e-12
    @test _trunc_min_tol(truncrank(32) & truncerror(; rtol = 1.0e-11)) == 1.0e-11
    @test _trunc_min_tol(truncrank(32) & truncspace(ℂ^8)) == Inf
    @test _trunc_min_tol(truncrank(32) | trunctol(; rtol = 1.0e-12)) == 1.0e-12
    @test _trunc_min_tol(truncmultiplets(trunctol(; atol = 1.0e-12))) == 1.0e-12
    @test _trunc_min_tol(truncmultiplets(truncrank(8))) == Inf

    # Check that F32 vumps floors stay >= default_tol_min(Float32) even in :legacy mode
    old_sched = Defaults.vumps_tol_schedule[]
    try
        Defaults.set_vumps_tol_schedule!(:legacy)
        @test MPSKit._vumps_gauge_tol_floor(1.0e-1, ComplexF64) == 0.0
        @test MPSKit._vumps_eigs_tol_floor(1.0e-1, ComplexF64) == 0.0
        @test MPSKit._vumps_envs_tol_floor(1.0e-1, ComplexF64) == 0.0
        @test MPSKit._vumps_gauge_tol_floor(1.0e-1, ComplexF32) ≈ f32_floor
        @test MPSKit._vumps_eigs_tol_floor(1.0e-1, ComplexF32) ≈ f32_floor
        @test MPSKit._vumps_envs_tol_floor(1.0e-1, ComplexF32) ≈ f32_floor
    finally
        Defaults.vumps_tol_schedule[] = old_sched
    end

    # CPU resolvers stay bit-identical to input algorithm
    t_cpu = TensorMap(randn(ComplexF64, 4, 4), ℂ^4 ← ℂ^4)
    @test _resolve_svd_alg(DefaultAlgorithm(), t_cpu, trunctol(; atol = 1.0e-12)) === DefaultAlgorithm()
    @test _resolve_svd_alg_for_trunc(DefaultAlgorithm(), t_cpu, trunctol(; atol = 1.0e-12)) === DefaultAlgorithm()
    @test _resolve_svd_alg(Jacobi(), t_cpu, trunctol(; atol = 1.0e-12)) === Jacobi()
    talg = TruncatedAlgorithm(DefaultAlgorithm(), trunctol(; atol = 1.0e-12))
    @test _resolve_svd_alg(talg, t_cpu) === talg
    @test _resolve_svd_alg(talg, t_cpu, trunctol(; atol = 1.0e-12)) === talg
end

@testset "in-place left_gauge/right_gauge with destroy" begin
    rng = MersenneTwister(314)
    cases = [
        (ℂ^2, ℂ^4, "Trivial"),
        (U1Space(-1 => 1, 1 => 1), U1Space(-1 => 2, 0 => 2, 1 => 2), "U1Irrep"),
        (SU2Space(1 // 2 => 1), SU2Space(0 => 1, 1 // 2 => 2, 1 => 1), "SU2Irrep"),
    ]
    @testset "$label ($T)" for (P, D, label) in cases, T in (Float32, ComplexF64)
        rtol = 20 * eps(real(T))
        ψ_base = FiniteMPS(randn, T, 4, P, D)
        ac_orig = copy(ψ_base.AC[2])
        algs = (Defaults.alg_orth(), TruncatedAlgorithm(Defaults.alg_svd(), truncrank(2)))

        for alg in algs
            ac_safe = copy(ac_orig)
            AL_ref, C_ref, ϵ_ref = left_gauge(ac_safe, alg)
            @test ac_safe == ac_orig
            AL_in, C_in, ϵ_in = left_gauge(copy(ac_orig), alg; destroy = true)
            @test AL_in ≈ AL_ref rtol = rtol
            @test C_in ≈ C_ref rtol = rtol
            @test ϵ_in ≈ ϵ_ref rtol = rtol

            ac_safe = copy(ac_orig)
            C_r_ref, AR_ref, ϵ_r_ref = right_gauge(ac_safe, alg)
            @test ac_safe == ac_orig
            C_r_in, AR_in, ϵ_r_in = right_gauge(copy(ac_orig), alg; destroy = true)
            @test C_r_in ≈ C_r_ref rtol = rtol
            @test AR_in ≈ AR_ref rtol = rtol
            @test ϵ_r_in ≈ ϵ_r_ref rtol = rtol

            for normalize in (false, true)
                ψ1, ϵ1 = left_gauge!(copy(ψ_base), 2, copy(ac_orig), alg; normalize, destroy = false)
                ψ2, ϵ2 = left_gauge!(copy(ψ_base), 2, copy(ac_orig), alg; normalize, destroy = true)
                @test ϵ1 ≈ ϵ2 rtol = rtol
                @test ψ1.AL[2] ≈ ψ2.AL[2] rtol = rtol
                @test ψ1.C[2] ≈ ψ2.C[2] rtol = rtol

                ψ3, ϵ3 = right_gauge!(copy(ψ_base), 2, copy(ac_orig), alg; normalize, destroy = false)
                ψ4, ϵ4 = right_gauge!(copy(ψ_base), 2, copy(ac_orig), alg; normalize, destroy = true)
                @test ϵ3 ≈ ϵ4 rtol = rtol
                @test ψ3.C[1] ≈ ψ4.C[1] rtol = rtol
                @test ψ3.AR[2] ≈ ψ4.AR[2] rtol = rtol
            end

            ψg1, ϵg1 = gauge!(copy(ψ_base), 2, Val(:right), copy(ac_orig), alg; destroy = false)
            ψg2, ϵg2 = gauge!(copy(ψ_base), 2, Val(:right), copy(ac_orig), alg; destroy = true)
            @test ϵg1 ≈ ϵg2 rtol = rtol
            @test ψg1.AL[2] ≈ ψg2.AL[2] rtol = rtol
            ψg3, ϵg3 = gauge!(copy(ψ_base), 2, Val(:left), copy(ac_orig), alg; destroy = false)
            ψg4, ϵg4 = gauge!(copy(ψ_base), 2, Val(:left), copy(ac_orig), alg; destroy = true)
            @test ϵg3 ≈ ϵg4 rtol = rtol
            @test ψg3.AR[2] ≈ ψg4.AR[2] rtol = rtol
        end
    end

    _fast_tests || @testset "DMRG, DMRG3S, and TDVP smoke tests" begin
        P = ℂ^2
        D = ℂ^4
        O = randn(rng, ComplexF64, P ← P)
        O = O + O'
        H = FiniteMPOHamiltonian(fill(P, 4), i => O for i in 1:4)
        ψ0 = FiniteMPS(randn, ComplexF64, 4, P, D)
        ψ_dmrg, _, _ = find_groundstate(ψ0, H, DMRG(; maxiter = 1, verbosity = 0))
        @test norm(ψ_dmrg) ≈ 1 atol = 1.0e-10
        ψ_3s, _, _ = find_groundstate(
            ψ0, H, DMRG(; alg_gauge = DMRG3S(0.05, ExponentialDecay(0.5)), trunc = truncrank(4), maxiter = 1, verbosity = 0)
        )
        @test norm(ψ_3s) ≈ 1 atol = 1.0e-10
        ψ_tdvp, _ = timestep(ψ0, H, 0.0, 0.05, TDVP())
        @test norm(ψ_tdvp) ≈ 1 atol = 1.0e-8
        ψ_tdvp_svd, _ = timestep(ψ0, H, 0.0, 0.05, TDVP(; trunc = truncrank(4)))
        @test norm(ψ_tdvp_svd) ≈ 1 atol = 1.0e-6
    end
end

@testset "cached PrecomputedDerivative fused views & CPU graph stubs" begin
    rng = MersenneTwister(2718)
    cases = [
        (ℂ^3, ℂ^2, ℂ^4, "Trivial"),
        (
            U1Space(-1 => 2, 0 => 2, 1 => 2),
            U1Space(-1 => 1, 1 => 1),
            U1Space(-1 => 2, 0 => 2, 1 => 1),
            "U1Irrep",
        ),
        (
            SU2Space(0 => 1, 1 // 2 => 2, 1 => 1),
            SU2Space(1 // 2 => 1),
            SU2Space(0 => 2, 1 // 2 => 1, 1 => 1),
            "SU2Irrep",
        ),
    ]

    @testset "$label ($T)" for (Vl, P, Vr, label) in cases, T in (Float32, ComplexF64)
        rtol = 50 * eps(real(T))
        backend = DefaultBackend()
        alloc = BufferAllocator()
        Wl = fuse(Vl ⊗ P)
        Wr = fuse(Vr ⊗ P)

        # C derivative: (1, 2) and (2, 1)
        Lc = randn(rng, T, Vl ← Vl ⊗ P)
        Rc = randn(rng, T, Vl ⊗ P ← Vl)
        xc = randn(rng, T, Vl ← Vl)
        PC = precomputed_type(typeof(Lc), typeof(Rc), typeof(backend), typeof(alloc))
        @test isconcretetype(PC)
        Hc = PrecomputedDerivative(Lc, Rc, backend, alloc)
        @test Hc isa PrecomputedCDerivative
        @test Hc.leftenv_fused === Hc.leftenv
        @test Hc.rightenv_fused === Hc.rightenv
        Hc_legacy = PrecomputedDerivative{
            T, spacetype(Lc), typeof(Lc.data), 1, 2, 2, 1, typeof(backend), typeof(alloc),
        }(Lc, Rc, backend, alloc)
        @test Hc_legacy isa PC
        ref_c = Lc * mul_front(xc, Rc)
        @test Hc(xc) ≈ ref_c rtol = rtol
        out_c = BufferAllocator()
        apply_into_scratch(Hc, xc, out_c)
        empty!(out_c)
        yc_s = apply_into_scratch(Hc, xc, out_c)
        @test yc_s ≈ ref_c rtol = rtol
        @test in_scratch(yc_s, out_c)

        # AC derivative: (2, 2) and (2, 1)
        Lac = randn(rng, T, Vl ⊗ P ← Wl ⊗ P)
        Rac = randn(rng, T, Vr ⊗ P ← Vr)
        xac = randn(rng, T, Vl ⊗ P ← Vr)
        PAC = precomputed_type(typeof(Lac), typeof(Rac), typeof(backend), typeof(alloc))
        @test isconcretetype(PAC)
        Hac = PrecomputedDerivative(Lac, Rac, backend, alloc)
        @test Hac isa PrecomputedACDerivative
        @test Hac.leftenv_fused.data === Hac.leftenv.data
        @test Hac.rightenv_fused === Hac.rightenv
        @test Hac.leftenv_fused == fuse_legs(Lac, 2, 1)
        Hac_alias = PrecomputedACDerivative{T, spacetype(Lac), typeof(Lac.data), typeof(backend), typeof(alloc)}(
            Lac, Rac, backend, alloc
        )
        @test Hac_alias isa PAC
        ref_ac_fused = fuse_legs(Lac, 2, 1) * mul_front(fuse_legs(xac, 2, 1), Rac)
        ref_ac = TensorMap{T}(ref_ac_fused.data, codomain(Lac) ← domain(Rac))
        @test Hac(xac) ≈ ref_ac rtol = rtol
        out_ac = BufferAllocator()
        apply_into_scratch(Hac, xac, out_ac)
        empty!(out_ac)
        yac_s = apply_into_scratch(Hac, xac, out_ac)
        @test yac_s ≈ ref_ac rtol = rtol
        @test in_scratch(yac_s, out_ac)

        # AC2 derivative: (2, 2) and (2, 2)
        Lac2 = randn(rng, T, Vl ⊗ P ← Wl ⊗ P)
        Rac2 = randn(rng, T, Wr ⊗ P ← Vr ⊗ P)
        xac2 = randn(rng, T, Vl ⊗ P ← Vr ⊗ P)
        PAC2 = precomputed_type(typeof(Lac2), typeof(Rac2), typeof(backend), typeof(alloc))
        @test isconcretetype(PAC2)
        Hac2 = PrecomputedDerivative(Lac2, Rac2, backend, alloc)
        @test Hac2 isa PrecomputedAC2Derivative
        @test Hac2.leftenv_fused.data === Hac2.leftenv.data
        @test Hac2.rightenv_fused.data === Hac2.rightenv.data
        @test Hac2.leftenv_fused == fuse_legs(Lac2, 2, 1)
        @test Hac2.rightenv_fused == fuse_legs(Rac2, 1, 2)
        Hac2_alias = PrecomputedAC2Derivative{T, spacetype(Lac2), typeof(Lac2.data), typeof(backend), typeof(alloc)}(
            Lac2, Rac2, backend, alloc
        )
        @test Hac2_alias isa PAC2
        ref_ac2_fused = fuse_legs(Lac2, 2, 1) * mul_front(fuse_legs(xac2, 2, 2), fuse_legs(Rac2, 1, 2))
        ref_ac2 = TensorMap{T}(ref_ac2_fused.data, codomain(Lac2) ← domain(Rac2))
        @test Hac2(xac2) ≈ ref_ac2 rtol = rtol
        out_ac2 = BufferAllocator()
        apply_into_scratch(Hac2, xac2, out_ac2)
        empty!(out_ac2)
        yac2_s = apply_into_scratch(Hac2, xac2, out_ac2)
        @test yac2_s ≈ ref_ac2 rtol = rtol
        @test in_scratch(yac2_s, out_ac2)

        # CPU stubs return operator unchanged
        @test graph_captured_operator(Hac2, xac2) === Hac2
        @test release!(Hac2) === Hac2
        @test MPSKit.cached_cutensor_backend() isa DefaultBackend
        @test !Defaults.graph_capture_enabled()
        try
            @test Defaults.set_graph_capture!(true) === true
            @test Defaults.graph_capture_enabled()
            @test Defaults.set_graph_capture!(false) === false
            @test !Defaults.graph_capture_enabled()
            withenv_config("MPSKIT_CUDA_GRAPH" => "1") do
                @test Defaults.graph_capture_enabled()
            end
            withenv_config("MPSKIT_CUDA_GRAPH" => "0") do
                @test !Defaults.graph_capture_enabled()
            end
            # TimedOperator + integrate preserves time argument when graph capture toggle is enabled
            H_timed_sin = MPSKit.MultipliedOperator(Hac2, t -> 1 + sin(t))
            @test graph_captured_operator(H_timed_sin, xac2) === H_timed_sin
            if T === ComplexF64
                alg_int = Defaults.alg_expsolve(; ishermitian = false, krylovdim = 8, maxiter = 1)
                Defaults.set_graph_capture!(false)
                y_off = MPSKit.integrate(H_timed_sin, xac2, 0.3, 0.05, alg_int; imaginary_evolution = true)
                Defaults.set_graph_capture!(true)
                y_on = MPSKit.integrate(H_timed_sin, xac2, 0.3, 0.05, alg_int; imaginary_evolution = true)
                @test y_on ≈ y_off rtol = 1.0e-12
            end
        finally
            Defaults.set_graph_capture!(false)
        end
    end
end

_fast_tests || @testset "PR A5: cached CPU PrecomputedDerivative, ScratchOutputOperator integrate, JordanMPO & Float64 hardening" begin
    rng = MersenneTwister(9001)

    @testset "PrecomputedDerivative CPU plan parity & low allocations" begin
        cases = [
            (ℂ^4, ℂ^2, ℂ^4, true, "Trivial"),
            (
                U1Space(-1 => 2, 0 => 3, 1 => 2),
                U1Space(0 => 2),
                U1Space(-1 => 2, 0 => 3, 1 => 2),
                true,
                "U1Irrep single-tree",
            ),
            (
                U1Space(-1 => 2, 0 => 3, 1 => 2),
                U1Space(-1 => 1, 1 => 1),
                U1Space(-1 => 2, 0 => 3, 1 => 2),
                false,
                "U1Irrep multi-tree",
            ),
            (
                SU2Space(0 => 2, 1 // 2 => 2, 1 => 1),
                SU2Space(0 => 2),
                SU2Space(0 => 2, 1 // 2 => 2, 1 => 1),
                true,
                "SU2Irrep single-tree",
            ),
            (
                SU2Space(0 => 2, 1 // 2 => 2, 1 => 1),
                SU2Space(1 // 2 => 1),
                SU2Space(0 => 2, 1 // 2 => 2, 1 => 1),
                false,
                "SU2Irrep multi-tree",
            ),
        ]
        for (Vl, P, Vr, expect_contig, label) in cases, T in (Float32, ComplexF64)
            rtol = 50 * eps(real(T))
            backend = DefaultBackend()
            alloc = BufferAllocator()
            out_alloc = BufferAllocator()
            Wl = fuse(Vl ⊗ P)
            Wr = fuse(Vr ⊗ P)

            Lac = randn(rng, T, Vl ⊗ P ← Wl ⊗ P)
            Rac = randn(rng, T, Vr ⊗ P ← Vr)
            xac = randn(rng, T, Vl ⊗ P ← Vr)
            Hac = PrecomputedDerivative(Lac, Rac, backend, alloc)
            @test Hac.plan.cpu_gemm_ready == expect_contig
            @test Hac.plan.block_mul_ready
            ref_ac_fused = fuse_legs(Lac, 2, 1) * mul_front(fuse_legs(xac, 2, 1), Rac)
            ref_ac = TensorMap{T}(ref_ac_fused.data, codomain(Lac) ← domain(Rac))
            @test Hac(xac) ≈ ref_ac rtol = rtol
            # Warmup both scratch and apply_into_scratch, then assert low allocation on warm path
            apply_into_scratch(Hac, xac, out_alloc)
            empty!(out_alloc)
            apply_into_scratch(Hac, xac, out_alloc)
            empty!(out_alloc)
            alloc_ac = @allocated apply_into_scratch(Hac, xac, out_alloc)
            @test alloc_ac <= (expect_contig ? 128 : 4096)

            Lac2 = randn(rng, T, Vl ⊗ P ← Wl ⊗ P)
            Rac2 = randn(rng, T, Wr ⊗ P ← Vr ⊗ P)
            xac2 = randn(rng, T, Vl ⊗ P ← Vr ⊗ P)
            Hac2 = PrecomputedDerivative(Lac2, Rac2, backend, alloc)
            @test Hac2.plan.cpu_gemm_ready == expect_contig
            @test Hac2.plan.block_mul_ready
            ref_ac2_fused = fuse_legs(Lac2, 2, 1) * mul_front(fuse_legs(xac2, 2, 2), fuse_legs(Rac2, 1, 2))
            ref_ac2 = TensorMap{T}(ref_ac2_fused.data, codomain(Lac2) ← domain(Rac2))
            @test Hac2(xac2) ≈ ref_ac2 rtol = rtol
            apply_into_scratch(Hac2, xac2, out_alloc)
            empty!(out_alloc)
            apply_into_scratch(Hac2, xac2, out_alloc)
            empty!(out_alloc)
            alloc_ac2 = @allocated apply_into_scratch(Hac2, xac2, out_alloc)
            @test alloc_ac2 <= (expect_contig ? 128 : 4096)
        end
    end

    @testset "integrate with BufferAllocator & ScratchOutputOperator parity" begin
        Vl, P, Vr = U1Space(-1 => 2, 0 => 3, 1 => 2), U1Space(-1 => 1, 1 => 1), U1Space(-1 => 2, 0 => 3, 1 => 2)
        Wl, Wr = fuse(Vl ⊗ P), fuse(Vr ⊗ P)
        L = randn(rng, ComplexF64, Vl ⊗ P ← Wl ⊗ P)
        R = randn(rng, ComplexF64, Wr ⊗ P ← Vr ⊗ P)
        x = randn(rng, ComplexF64, Vl ⊗ P ← Vr ⊗ P)
        H_def = PrecomputedDerivative(L, R, DefaultBackend(), DefaultAllocator())
        buf = BufferAllocator()
        H_buf = PrecomputedDerivative(L, R, DefaultBackend(), buf)
        alg_int = Defaults.alg_expsolve(; ishermitian = false, krylovdim = 16, maxiter = 1, tol = 1.0e-6)

        y_def = MPSKit.integrate(H_def, x, 0.0, 0.05, alg_int; imaginary_evolution = false)
        y_buf = MPSKit.integrate(H_buf, x, 0.0, 0.05, alg_int, buf; imaginary_evolution = false)
        @test y_buf ≈ y_def rtol = 1.0e-12
        @test !in_scratch(y_buf, buf)

        alloc_def = @allocated MPSKit.integrate(H_def, x, 0.0, 0.05, alg_int, DefaultAllocator(); imaginary_evolution = false)
        alloc_buf = @allocated MPSKit.integrate(H_buf, x, 0.0, 0.05, alg_int, buf; imaginary_evolution = false)
        @test alloc_buf < alloc_def
    end

    @testset "TDVP/TDVP2 Float32 truncation_errors Float64 & expectation_value eltype" begin
        H = transverse_field_ising(Float32, Trivial; g = 1.5f0, L = 4)
        ψ0 = FiniteMPS(randn, Float32, 4, physicalspace(H, 1), ℂ^4)
        ψ1, _, info1 = timestep(ψ0, H, 0.0f0, 0.05f0, TDVP())
        @test info1.truncation_errors isa Vector{Float64}
        ψ2, _, info2 = timestep(ψ0, H, 0.0f0, 0.05f0, TDVP2(; trunc = truncrank(3)))
        @test info2.truncation_errors isa Vector{Float64}

        ψ_big = 1.0f10 * ψ0
        E_ref = expectation_value(ψ0, H)
        E_big = expectation_value(ψ_big, H)
        @test typeof(E_ref) === Float32
        @test typeof(E_big) === Float32
        @test isfinite(E_big)
        @test E_big ≈ E_ref rtol = 1.0f-4
        E_envs = expectation_value(ψ_big, H, environments(ψ_big, H, ψ_big))
        @test typeof(E_envs) === Float32
        @test isfinite(E_envs)
        @test E_envs ≈ E_ref rtol = 1.0f-4

        ψ_c32 = complex(ψ_big)
        E_c32 = expectation_value(ψ_c32, H)
        @test typeof(E_c32) === ComplexF32
        @test isfinite(E_c32)
        @test real(E_c32) ≈ E_ref rtol = 1.0f-4

        # |x| > 1.84e19: Float32 abs2(1f20) overflows, so _abs2_f64 must widen before squaring
        ψ_huge = 1.0f20 * ψ0
        @test isfinite(MPSKit._mps_norm2_f64(ψ_huge))
        @test MPSKit._mps_norm2_f64(ψ_huge) ≈ 1.0e40 * MPSKit._mps_norm2_f64(ψ0) rtol = 1.0e-5
        @test isfinite(MPSKit._mps_norm2_f64(complex(ψ_huge)))
        O_tiny = TensorMap(Float32[1 0; 0 -1], ℂ^2 ← ℂ^2) * 1.0f-20
        E_tiny_ref = expectation_value(ψ0, 1 => O_tiny)
        E_huge = expectation_value(ψ_huge, 1 => O_tiny)
        @test typeof(E_huge) === Float32
        @test isfinite(E_huge)
        @test E_huge ≈ E_tiny_ref rtol = 1.0f-4
    end

    @testset "JordanMPO pre-permuted C, CA, AB parity & FermionParity guard" begin
        L = 6
        P_f = Vect[FermionParity](0 => 1, 1 => 1)
        H_ferm = kitaev_model(ComplexF64, Trivial; L) + FiniteMPOHamiltonian(
            fill(P_f, L), (1, 3) => f_hopping(ComplexF64, Trivial), (2, 4) => f_hopping(ComplexF64, Trivial)
        )
        models = [
            ("U1Irrep", heisenberg_XXX(ComplexF64, U1Irrep; spin = 1, L), U1Space(-1 => 2, 0 => 3, 1 => 2), true),
            ("SU2Irrep", long_range_heisenberg(; L), SU2Space(0 => 2, 1 // 2 => 2, 1 => 1), true),
            ("FermionParity", H_ferm, Vect[FermionParity](0 => 2, 1 => 2), false),
        ]
        for (label, H, V, is_bosonic) in models
            P = physicalspace(H, 1)
            ψ = FiniteMPS(randn, ComplexF64, L, P, V)
            envs = environments(ψ, H, ψ)
            for site in (2,)
                Hac_p = MPSKit.AC_hamiltonian(site, ψ, H, ψ, envs; prepare = true)
                Hac_r = MPSKit.AC_hamiltonian(site, ψ, H, ψ, envs; prepare = false)
                @test Hac_p(ψ.AC[site]) ≈ Hac_r(ψ.AC[site]) rtol = 1.0e-11
                ismissing(Hac_p.C) || @test ismissing(Hac_p._C_perm) == !is_bosonic
                Hac_reb = MPSKit._rebind(Hac_p, DefaultBackend(), BufferAllocator())
                @test Hac_reb._C_perm === Hac_p._C_perm
                @test Hac_reb(ψ.AC[site]) ≈ Hac_r(ψ.AC[site]) rtol = 1.0e-11
            end
            for pos in (2,)
                ac2 = MPSKit._transpose_front(ψ.AC[pos]) * MPSKit._transpose_tail(ψ.AR[pos + 1])
                Hac2_p = MPSKit.AC2_hamiltonian(pos, ψ, H, ψ, envs; prepare = true)
                Hac2_r = MPSKit.AC2_hamiltonian(pos, ψ, H, ψ, envs; prepare = false)
                @test Hac2_p(ac2) ≈ Hac2_r(ac2) rtol = 1.0e-11
                ismissing(Hac2_p.CA) || @test ismissing(Hac2_p._CA_perm) == !is_bosonic
                ismissing(Hac2_p.AB) || @test ismissing(Hac2_p._AB_perm) == !is_bosonic
                Hac2_reb = MPSKit._rebind(Hac2_p, DefaultBackend(), BufferAllocator())
                @test Hac2_reb._CA_perm === Hac2_p._CA_perm
                @test Hac2_reb._AB_perm === Hac2_p._AB_perm
                @test Hac2_reb(ac2) ≈ Hac2_r(ac2) rtol = 1.0e-11
            end
        end
    end

    @testset "project_complement! / project_complement_right! & Float32 Defaults/BUG" begin
        buf = BufferAllocator()
        for (V_cod, V_mid, V_dom) in (
                (ℂ^6 ⊗ ℂ^2, ℂ^4, ℂ^5 ⊗ ℂ^2),
                (
                    U1Space(-1 => 2, 0 => 3, 1 => 2) ⊗ U1Space(0 => 1, 1 => 1),
                    U1Space(-1 => 1, 0 => 2, 1 => 1),
                    U1Space(-1 => 2, 0 => 2, 1 => 2) ⊗ U1Space(0 => 1, 1 => 1),
                ),
                (
                    SU2Space(0 => 2, 1 // 2 => 2, 1 => 1) ⊗ SU2Space(1 // 2 => 1),
                    SU2Space(0 => 1, 1 // 2 => 2, 1 => 1),
                    SU2Space(0 => 2, 1 // 2 => 2, 1 => 1) ⊗ SU2Space(1 // 2 => 1),
                ),
            )
            X_l, _ = left_orth(randn(rng, ComplexF64, V_cod ← V_mid))
            Y_l = randn(rng, ComplexF64, V_cod ← V_dom)
            ref_l = Y_l - X_l * (X_l' * Y_l)
            @test MPSKit.project_complement!(copy(Y_l), X_l) ≈ ref_l rtol = 1.0e-12
            @test MPSKit.project_complement!(copy(Y_l), X_l; allocator = buf) ≈ ref_l rtol = 1.0e-12
            @test norm(X_l' * MPSKit.project_complement!(copy(Y_l), X_l; allocator = buf)) < 1.0e-12

            _, X_r = right_orth(randn(rng, ComplexF64, V_mid ← V_dom))
            Y_r = randn(rng, ComplexF64, V_cod ← V_dom)
            ref_r = Y_r - (Y_r * X_r') * X_r
            @test MPSKit.project_complement_right!(copy(Y_r), X_r) ≈ ref_r rtol = 1.0e-12
            @test MPSKit.project_complement_right!(copy(Y_r), X_r; allocator = buf) ≈ ref_r rtol = 1.0e-12
            Y_adj = adjoint(randn(rng, ComplexF64, V_dom ← V_cod))
            ref_adj = Y_adj - (Y_adj * X_r') * X_r
            @test MPSKit.project_complement_right!(copy(Y_adj), X_r) ≈ ref_adj rtol = 1.0e-12
        end

        f32_tol = Defaults.default_tol(Float32)
        f32_min = Defaults.default_tol_min(Float32)
        lin32 = Defaults.alg_linsolve(Float32)
        env32 = Defaults.alg_environments(Float32)
        @test lin32.alg.tol ≈ f32_tol
        @test lin32.tol_min ≈ f32_min
        @test env32.alg.tol ≈ f32_tol
        @test env32.tol_min ≈ f32_min
        @test Defaults.alg_linsolve().alg.tol == Defaults.tol
        @test Defaults.alg_environments().alg.tol == Defaults.tol

        H_f32 = transverse_field_ising(Float32, Trivial; g = 1.5f0, L = 4)
        ψ_f32 = FiniteMPS(randn, Float32, 4, physicalspace(H_f32, 1), ℂ^4)
        ψ_bug, _, _ = timestep(ψ_f32, H_f32, 0.0f0, 0.05f0, BUG())
        @test isfinite(real(expectation_value(ψ_bug, H_f32)))

        # Float32 / ComplexF32 DMRG & DMRG2 with verbosity = 4 (loginit!/logiter!/logfinish!/logcancel!)
        # across Trivial, U1Irrep, SU2Irrep
        function _heis_f32_ham(::Type{T}, ::Type{Trivial}, L::Int) where {T}
            P = ℂ^2
            h = zeros(T, 2, 2, 2, 2)
            h[1, 1, 1, 1] = T(0.25); h[2, 2, 2, 2] = T(0.25)
            h[1, 2, 1, 2] = T(-0.25); h[2, 1, 2, 1] = T(-0.25)
            h[1, 2, 2, 1] = T(0.5); h[2, 1, 1, 2] = T(0.5)
            ht = TensorMap(h, P ⊗ P ← P ⊗ P)
            return FiniteMPOHamiltonian(fill(P, L), (i, i + 1) => ht for i in 1:(L - 1)), P
        end
        function _heis_f32_ham(::Type{T}, ::Type{U1Irrep}, L::Int) where {T}
            P = U1Space(-1 // 2 => 1, 1 // 2 => 1)
            h = zeros(T, P ⊗ P ← P ⊗ P)
            block(h, U1Irrep(1)) .= T(0.25); block(h, U1Irrep(-1)) .= T(0.25)
            b0 = block(h, U1Irrep(0))
            b0[1, 1] = T(-0.25); b0[2, 2] = T(-0.25); b0[1, 2] = T(0.5); b0[2, 1] = T(0.5)
            return FiniteMPOHamiltonian(fill(P, L), (i, i + 1) => h for i in 1:(L - 1)), P
        end
        function _heis_f32_ham(::Type{T}, ::Type{SU2Irrep}, L::Int) where {T}
            P = Rep[SU₂](1 // 2 => 1)
            h = zeros(T, P ⊗ P ← P ⊗ P)
            block(h, SU2Irrep(0)) .= T(-0.75); block(h, SU2Irrep(1)) .= T(0.25)
            return FiniteMPOHamiltonian(fill(P, L), (i, i + 1) => h for i in 1:(L - 1)), P
        end
        # Exact singlet ground-state energy of L=4 OBC spin-1/2 Heisenberg chain ∑ Sᵢ⋅Sᵢ₊₁
        E_ref_heis4 = -(0.75 + sqrt(3.0) / 2)
        for (T, sym, V_sym) in (
                (Float32, Trivial, ℂ^4),
                (ComplexF32, U1Irrep, U1Space(-1 => 1, -1 // 2 => 2, 0 => 2, 1 // 2 => 2, 1 => 1)),
                (Float32, SU2Irrep, Rep[SU₂](0 => 2, 1 // 2 => 2, 1 => 1)),
            )
            H_sym, P_sym = _heis_f32_ham(T, sym, 4)
            ψ0_s = FiniteMPS(randn, T, 4, P_sym, V_sym)
            ψ_c, _, _ = find_groundstate(
                copy(ψ0_s), H_sym,
                DMRG2(; trunc = truncrank(8), tol = 1.0f-5, maxiter = 8, verbosity = 4),
            )
            @test isapprox(Float64(real(expectation_value(ψ_c, H_sym))), E_ref_heis4; atol = 5.0e-4)
            # Non-converging 1-sweep path exercises logcancel! at verbosity = 4
            _, _, info_nc = find_groundstate(
                copy(ψ0_s), H_sym,
                DMRG2(; trunc = truncrank(8), tol = 1.0f-9, maxiter = 1, verbosity = 4),
            )
            @test info_nc.numiter == 1
        end
        # 1-site DMRG verbosity = 4 on Float32
        ψ_d1, _, _ = find_groundstate(copy(ψ_f32), H_f32, DMRG(; tol = 1.0f-4, maxiter = 2, verbosity = 4))
        @test isfinite(real(expectation_value(ψ_d1, H_f32)))

        # _tensor_norm2_f64 on AbstractBlockTensorMap (overflow-safe Float32 accumulation)
        Vsum = SumSpace(ℂ^3, ℂ^2)
        bt32 = BlockTensorMap(randn(rng, Float32, Vsum ← Vsum))
        bt32_big = bt32 * 1.0f25
        n2_big = MPSKit._tensor_norm2_f64(bt32_big)
        n2_ref = sum(b -> Float64(norm(TensorMap(Float64.(b.data), space(b))))^2, nonzero_values(bt32)) * 1.0e50
        @test isfinite(n2_big)
        @test isapprox(n2_big, n2_ref; rtol = 1.0e-5)

        # TieredGPUSVD / TieredGPUQR adaptive_f64 defaults & GPU FP64 ratio stub
        s_def = MPSKit.TieredGPUSVD()
        q_def = MPSKit.TieredGPUQR()
        @test s_def.promote_f64 === true && s_def.adaptive_f64 === true
        @test q_def.promote_f64 === true && q_def.adaptive_f64 === true
        @test MPSKit.TieredGPUSVD(; adaptive_f64 = false).adaptive_f64 === false
        @test MPSKit.TieredGPUQR(; adaptive_f64 = false).adaptive_f64 === false
        @test MPSKit.TieredGPUSVD(; promote_f64 = false).promote_f64 === false
        @test MPSKit.TieredGPUQR(; promote_f64 = false).promote_f64 === false
        r_gpu = MPSKit.gpu_fp32_to_fp64_ratio()
        @test r_gpu isa Float64 && isfinite(r_gpu) && r_gpu > 0.0
    end
end
