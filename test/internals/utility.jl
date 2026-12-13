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
using MPSKit: _precision_integrator, _precision_tolgauge
using TensorKit
using VectorInterface: One, Zero, scale!
using Random

function _ref_mul_front!(C, A, B, α, β)
    Ablocks = blocks(A)
    for ((f₁, f₂), c) in subblocks(C)
        u = first(f₁.uncoupled)
        a = Ablocks[u]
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
        A = randn(rng, ComplexF64, V_out ← V_in)
        B = randn(rng, ComplexF64, V_in ⊗ U1Space(0 => 1) ← U1Space(0 => 2, 1 => 2, -1 => 2))
        C_init = randn(rng, ComplexF64, V_out ⊗ U1Space(0 => 1) ← U1Space(0 => 2, 1 => 2, -1 => 2))
        @test isempty(blocks(A)[U1Irrep(-1)])
        @test any(p -> first(first(p.first).uncoupled) == U1Irrep(-1) && !isempty(p.second), subblocks(C_init))
        C_ref = _ref_mul_front!(copy(C_init), A, B, 1.5, 0.5)
        C = copy(C_init)
        mul_front!(C, A, B, 1.5, 0.5)
        @test C ≈ C_ref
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
        @test isempty(blocks(B)[U1Irrep(-1)])
        @tensor C_ref[-1; -2 -3] := A[-1; 1 -3] * B[1; -2]
        C_init = randn(rng, ComplexF64, V1 ← V2_out ⊗ V3)
        @test any(p -> first(last(p.first).uncoupled) == U1Irrep(-1) && !isempty(p.second), subblocks(C_init))
        C = copy(C_init)
        mul_tail!(C, A, B, 2.0, -0.5)
        @test C ≈ 2.0 * C_ref - 0.5 * C_init
    end
end

@testset "precision-aware Float32 defaults & adapt_solver floor" begin
    f32_tol = Float64(eps(Float32)^(3 / 4))
    f32_floor = Float64(10 * eps(Float32))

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
    @test adapt_solver(DynamicTol(base; tol_min = 1.0e-5); g_global = 0.0, tol_floor = f32_floor).tol == 1.0e-5

    ak_f64 = AdaptiveKrylov()
    @test adapt_solver(ak_f64; g_global = 0.0).tol == 1.0e-12
    @test adapt_solver(ak_f64; g_global = 0.0, tol_floor = f32_floor).tol ≈ f32_floor
    @test adapt_solver(ak_f64; decay_rate = 0.5, g_local = 0.0, g_global = 0.0, tol_floor = f32_floor).tol ≈ f32_floor
    @test adapt_solver(AdaptiveKrylov(; tol_min = 1.0e-5); g_global = 0.0, tol_floor = f32_floor).tol == 1.0e-5

    # TDVP/TDVP2 precision guards leave Float64 and explicit integrators untouched
    ψ64 = FiniteMPS(randn, ComplexF64, 4, ℂ^2, ℂ^4)
    ψ32 = FiniteMPS(randn, ComplexF32, 4, ℂ^2, ℂ^4)
    default_int = Defaults.alg_expsolve()
    explicit_int = Defaults.alg_expsolve(; tol = 1.0e-7)
    @test _precision_integrator(default_int, ψ64).tol == 1.0e-10
    @test _precision_integrator(default_int, ψ32).tol ≈ f32_tol
    @test _precision_integrator(default_int, ψ32).tol >= f32_floor
    @test _precision_integrator(explicit_int, ψ32).tol == 1.0e-7
    @test _precision_integrator(Defaults.alg_expsolve(; ishermitian = false), ψ32).tol ≈ f32_tol
    @test _precision_tolgauge(Defaults.tolgauge, ψ64) == 1.0e-13
    @test _precision_tolgauge(Defaults.tolgauge, ψ32) ≈ f32_floor
    @test _precision_tolgauge(1.0e-4, ψ32) == 1.0e-4
end
