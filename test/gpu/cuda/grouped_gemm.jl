using Test
using LinearAlgebra
using Random
using Adapt
using Aqua
using CUDA
using cuTENSOR
using KrylovKit
using TensorKit
using TensorOperations
using MPSKit

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const _GG_HAS_CUTENSOR = !isnothing(Base.get_extension(TensorOperations, :TensorOperationscuTENSORExt))
const _CuVecF32 = CuVector{Float32, CUDA.DeviceMemory}
const _CuVecC32 = CuVector{ComplexF32, CUDA.DeviceMemory}

_gg_rand_tm(rng, T, W) = (t = TensorMap{T}(undef, W); randn!(rng, t.data); t)
_gg_to_gpu(t::TensorMap{T}) where {T} = TensorMap(CuVector{T}(t.data), space(t))
_gg_to_host(t::TensorMap) = TensorMap(Array(t.data), space(t))
_gg_to_host(t::TensorKit.AdjointTensorMap) = adjoint(_gg_to_host(parent(t)))
_gg_f64_tm(t::TensorMap{T}) where {T} = TensorMap((T <: Complex ? ComplexF64 : Float64).(t.data), space(t))

function _gg_mul_spaces()
    return (
        ("Trivial", ComplexSpace(12), ComplexSpace(9), ComplexSpace(14)),
        (
            "U1Irrep",
            U1Space(-2 => 5, -1 => 17, 0 => 33, 1 => 17, 2 => 5),
            U1Space(-1 => 13, 0 => 25, 1 => 13, 3 => 4),
            U1Space(-2 => 7, -1 => 19, 0 => 29, 1 => 11, 2 => 6),
        ),
        (
            "SU2Irrep",
            SU2Space(0 => 6, 1 // 2 => 14, 1 => 9, 3 // 2 => 3),
            SU2Space(0 => 8, 1 // 2 => 18, 1 => 7),
            SU2Space(0 => 5, 1 // 2 => 12, 1 => 11, 3 // 2 => 4),
        ),
    )
end

@testset "PR A8 Part 2: Grouped GEMM, Symmetric tensorcontract! & Hardened cuTENSOR Cache" begin
    CUDA.allowscalar(false)
    ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext)
    tk_ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    @test !isnothing(tk_ext)
    rng = MersenneTwister(2026)

    @testset "Zero Ambiguities & Zero Piracies" begin
        ambs = Test.detect_ambiguities(TensorOperations, TensorKit, MPSKit.BlockTensorKit, MPSKit, ext)
        mpskit_ambs = [p for p in ambs if any(m -> m.module === ext || occursin("CachedCuTENSORBackend", string(m)), p)]
        @test isempty(mpskit_ambs)
        Aqua.test_piracies(MPSKit)
        @test !isdefined(ext, :_TK_CUDA)
        @test ext._GemmPlan === TensorKit.AbstractGemmPlan
        @test ext.GemmBlockDesc === TensorKit.GemmBlockDesc
    end

    @testset "_gpu_mul! & _block_mul! parity (Trivial / U1 / SU2, F32/C32/F64/C64, Adj, k==0, NaN β=0)" begin
        bk = MPSKit.cached_cutensor_backend()
        for (name, V1, V2, V3) in _gg_mul_spaces()
            dtypes = name == "U1Irrep" ? (Float32, ComplexF32, Float64, ComplexF64) : (Float32, ComplexF64)
            for T in dtypes
                α = T <: Complex ? T(1.25 - 0.5im) : T(1.25)
                β_nz = T <: Complex ? T(-0.75 + 0.25im) : T(-0.75)
                tol = real(T) === Float32 ? 5.0e-5 : 1.0e-12

                hA, hB, hC0 = _gg_rand_tm(rng, T, V1 ← V2), _gg_rand_tm(rng, T, V2 ← V3), _gg_rand_tm(rng, T, V1 ← V3)
                dA, dB = _gg_to_gpu(hA), _gg_to_gpu(hB)
                dC_nan = _gg_to_gpu(TensorMap(fill(T(NaN), dim(V1 ← V3)), V1 ← V3))
                ext._gpu_mul!(dC_nan, dA, dB, α, zero(T))
                ref0 = mul!(copy(_gg_f64_tm(hC0)), _gg_f64_tm(hA), _gg_f64_tm(hB), α, zero(T))
                @test all(isfinite, Array(dC_nan.data)) && norm(_gg_to_host(dC_nan) - ref0) <= tol * max(norm(ref0), 1.0)

                dC = _gg_to_gpu(hC0)
                MPSKit._block_mul!(dC, dA, dB, α, β_nz, bk)
                ref = mul!(copy(_gg_f64_tm(hC0)), _gg_f64_tm(hA), _gg_f64_tm(hB), α, β_nz)
                @test norm(_gg_to_host(dC) - ref) <= tol * max(norm(ref), 1.0)

                dC4 = _gg_to_gpu(TensorMap(fill(T(NaN), dim(V1 ← V3)), V1 ← V3))
                MPSKit._block_mul!(dC4, dA, dB, bk)
                ref4 = mul!(copy(_gg_f64_tm(hC0)), _gg_f64_tm(hA), _gg_f64_tm(hB), true, false)
                @test all(isfinite, Array(dC4.data)) && norm(_gg_to_host(dC4) - ref4) <= tol * max(norm(ref4), 1.0)

                # Plain LinearAlgebra.mul! (no CachedCuTENSORBackend) routes directly into TensorKitCUDAExt's unified cache
                dC_mul = _gg_to_gpu(hC0)
                mul!(dC_mul, dA, dB, α, β_nz)
                @test norm(_gg_to_host(dC_mul) - ref) <= tol * max(norm(ref), 1.0)
                @test !isempty(tk_ext._TK_GEMM_CACHE)

                hA_t, hB_t = _gg_rand_tm(rng, T, V2 ← V1), _gg_rand_tm(rng, T, V3 ← V2)
                dA_t, dB_t = _gg_to_gpu(hA_t), _gg_to_gpu(hB_t)
                for (gA, cA, gB, cB) in (
                        (adjoint(dA_t), adjoint(_gg_f64_tm(hA_t)), dB, _gg_f64_tm(hB)),
                        (dA, _gg_f64_tm(hA), adjoint(dB_t), adjoint(_gg_f64_tm(hB_t))),
                        (adjoint(dA_t), adjoint(_gg_f64_tm(hA_t)), adjoint(dB_t), adjoint(_gg_f64_tm(hB_t))),
                    )
                    dCa = _gg_to_gpu(hC0)
                    ext._gpu_mul!(dCa, gA, gB, α, β_nz)
                    refa = mul!(copy(_gg_f64_tm(hC0)), cA, cB, α, β_nz)
                    @test norm(_gg_to_host(dCa) - refa) <= tol * max(norm(refa), 1.0)
                end

                hCp = _gg_rand_tm(rng, T, V3 ← V1)
                dCp = _gg_to_gpu(hCp)
                ext._gpu_mul!(adjoint(dCp), dA, dB, α, β_nz)
                refp = mul!(adjoint(copy(_gg_f64_tm(hCp))), _gg_f64_tm(hA), _gg_f64_tm(hB), α, β_nz)
                @test norm(_gg_to_host(adjoint(dCp)) - refp) <= tol * max(norm(refp), 1.0)
            end
        end

        # Unmatched sectors (k == 0) + β == 0 NaN overwrite, β == 1, β == 0.5
        Vu1_big = U1Space(-2 => 72, 0 => 12, 2 => 72)
        Vu2 = U1Space(0 => 10)
        Vu3 = U1Space(-2 => 72, 0 => 10, 2 => 72)
        hAu, hBu, hCu = _gg_rand_tm(rng, Float32, Vu1_big ← Vu2), _gg_rand_tm(rng, Float32, Vu2 ← Vu3), _gg_rand_tm(rng, Float32, Vu1_big ← Vu3)
        dAu, dBu = _gg_to_gpu(hAu), _gg_to_gpu(hBu)
        for (βu, use_nan) in ((0.0f0, true), (1.0f0, false), (0.5f0, false))
            dCu = _gg_to_gpu(use_nan ? TensorMap(fill(NaN32, dim(Vu1_big ← Vu3)), Vu1_big ← Vu3) : hCu)
            ext._gpu_mul!(dCu, dAu, dBu, 1.3f0, βu)
            refu = mul!(copy(_gg_f64_tm(hCu)), _gg_f64_tm(hAu), _gg_f64_tm(hBu), 1.3f0, βu)
            @test all(isfinite, Array(dCu.data))
            @test norm(_gg_to_host(dCu) - refu) <= 5.0e-5 * max(norm(refu), 1.0)
        end

        # Mixed small+large batched buckets (> 64)
        V1 = U1Space(-3 => 16, -2 => 80, -1 => 80, 0 => 128, 1 => 80, 2 => 80, 3 => 16)
        V2 = U1Space(-3 => 16, -2 => 72, -1 => 72, 0 => 96, 1 => 72, 2 => 72, 3 => 16)
        V3 = U1Space(-3 => 16, -2 => 96, -1 => 96, 0 => 112, 1 => 96, 2 => 96, 3 => 16)
        for T in (Float32, ComplexF32, Float64, ComplexF64)
            tol = real(T) === Float32 ? 2.0e-4 : 1.0e-11
            hA, hB, hC = _gg_rand_tm(rng, T, V1 ← V2), _gg_rand_tm(rng, T, V2 ← V3), _gg_rand_tm(rng, T, V1 ← V3)
            dA, dB, dC = _gg_to_gpu(hA), _gg_to_gpu(hB), _gg_to_gpu(hC)
            α = T <: Complex ? T(0.8 + 0.3im) : T(0.8)
            β = T <: Complex ? T(0.4 - 0.1im) : T(0.4)
            ext._gpu_mul!(dC, dA, dB, α, β)
            ref = mul!(copy(_gg_f64_tm(hC)), _gg_f64_tm(hA), _gg_f64_tm(hB), α, β)
            @test norm(_gg_to_host(dC) - ref) <= tol * max(norm(ref), 1.0)
        end

        # Aliasing guard
        Wa = ComplexSpace(16) ← ComplexSpace(16)
        da = _gg_to_gpu(_gg_rand_tm(rng, Float32, Wa))
        db = _gg_to_gpu(_gg_rand_tm(rng, Float32, Wa))
        @test_throws ArgumentError ext._gpu_mul!(da, da, db)
        @test_throws ArgumentError ext._gpu_mul!(da, db, da)
    end

    @testset "_gpu_mul_front! & MPSKit.mul_front! parity (Trivial / U1 / SU2, F32/C32/F64/C64)" begin
        bk = MPSKit.cached_cutensor_backend()
        cases = (
            ("Trivial-d2=2", ComplexSpace(10), ComplexSpace(2), ComplexSpace(12)),
            ("U1-d2=1", U1Space(-2 => 8, -1 => 20, 0 => 32, 1 => 20, 2 => 8), U1Space(-1 => 1, 1 => 1), U1Space(-2 => 8, -1 => 18, 0 => 28, 1 => 18, 2 => 8)),
            ("U1-d2=2", U1Space(-1 => 12, 0 => 16, 1 => 12), U1Space(-1 => 2, 1 => 2), U1Space(-1 => 10, 0 => 14, 1 => 10)),
            ("U1-large", U1Space(-2 => 20, -1 => 72, 0 => 96, 1 => 72, 2 => 20), U1Space(-1 => 1, 1 => 1), U1Space(-2 => 16, -1 => 72, 0 => 84, 1 => 72, 2 => 16)),
            ("SU2-d2=1", SU2Space(0 => 6, 1 // 2 => 12, 1 => 8), SU2Space(1 // 2 => 1), SU2Space(0 => 5, 1 // 2 => 10, 1 => 7)),
        )
        for (lbl, V, P, Vr) in cases
            dtypes = lbl == "U1-d2=1" ? (Float32, ComplexF32, Float64, ComplexF64) : (Float32, ComplexF64)
            for T in dtypes
                tol = real(T) === Float32 ? 2.0e-4 : 1.0e-11
                hA = _gg_rand_tm(rng, T, V ← V)
                hB = _gg_rand_tm(rng, T, (V ⊗ P) ← Vr)
                hC = _gg_rand_tm(rng, T, (V ⊗ P) ← Vr)
                dA, dB = _gg_to_gpu(hA), _gg_to_gpu(hB)
                α = T <: Complex ? T(1.1 - 0.3im) : T(1.1)
                β = T <: Complex ? T(-0.4 + 0.2im) : T(-0.4)

                dCn = _gg_to_gpu(TensorMap(fill(T(NaN), dim((V ⊗ P) ← Vr)), (V ⊗ P) ← Vr))
                MPSKit.mul_front!(dCn, dA, dB, α, zero(T), bk)
                ref0 = MPSKit.mul_front!(copy(_gg_f64_tm(hC)), _gg_f64_tm(hA), _gg_f64_tm(hB), α, zero(T))
                @test all(isfinite, Array(dCn.data))
                @test norm(_gg_to_host(dCn) - ref0) <= tol * max(norm(ref0), 1.0)

                dC = _gg_to_gpu(hC)
                MPSKit.mul_front!(dC, dA, dB, α, β, bk)
                ref = MPSKit.mul_front!(copy(_gg_f64_tm(hC)), _gg_f64_tm(hA), _gg_f64_tm(hB), α, β)
                @test norm(_gg_to_host(dC) - ref) <= tol * max(norm(ref), 1.0)

                dCa = _gg_to_gpu(hC)
                ext._gpu_mul_front!(dCa, adjoint(dA), dB, α, β)
                refa = MPSKit.mul_front!(copy(_gg_f64_tm(hC)), adjoint(_gg_f64_tm(hA)), _gg_f64_tm(hB), α, β)
                @test norm(_gg_to_host(dCa) - refa) <= tol * max(norm(refa), 1.0)
            end
        end

        # Unmatched subblocks + mixed-eltype mul_front! fallback (ComplexF32 * Float32 -> ComplexF32)
        V_full, V_part, P_u = U1Space(-2 => 8, 0 => 12, 2 => 8), U1Space(0 => 12), U1Space(-1 => 1, 1 => 1)
        hAp, hBp, hCp = _gg_rand_tm(rng, Float32, V_full ← V_part), _gg_rand_tm(rng, Float32, (V_part ⊗ P_u) ← V_full), _gg_rand_tm(rng, Float32, (V_full ⊗ P_u) ← V_full)
        @test !TensorKit.hasblock(hAp, U1Irrep(-2))
        dCp = _gg_to_gpu(hCp)
        MPSKit.mul_front!(dCp, _gg_to_gpu(hAp), _gg_to_gpu(hBp), 1.0f0, 0.5f0, bk)
        refp = MPSKit.mul_front!(copy(_gg_f64_tm(hCp)), _gg_f64_tm(hAp), _gg_f64_tm(hBp), 1.0f0, 0.5f0)
        @test norm(_gg_to_host(dCp) - refp) <= 1.0e-4 * max(norm(refp), 1.0)

        # Missing sector in A with numout(B)=2, numin(B)=2 -> falls back to MPSKit.mul_front! on GPU
        V_f2, V_p2, P_u2 = U1Space(-1 => 4, 0 => 6, 1 => 4), U1Space(0 => 6, 1 => 4), U1Space(0 => 2)
        hAf = _gg_rand_tm(rng, ComplexF32, V_f2 ← V_p2)
        hBf = _gg_rand_tm(rng, ComplexF32, (V_p2 ⊗ P_u2) ← (P_u2 ⊗ V_f2))
        hCf = _gg_rand_tm(rng, ComplexF32, (V_f2 ⊗ P_u2) ← (P_u2 ⊗ V_f2))
        @test !TensorKit.hasblock(hAf, U1Irrep(-1))
        dAf, dBf = _gg_to_gpu(hAf), _gg_to_gpu(hBf)
        dCf = _gg_to_gpu(hCf)
        MPSKit.mul_front!(dCf, dAf, dBf, ComplexF32(1.2 - 0.3im), ComplexF32(0.5 + 0.1im), bk)
        reff = MPSKit.mul_front!(copy(_gg_f64_tm(hCf)), _gg_f64_tm(hAf), _gg_f64_tm(hBf), ComplexF32(1.2 - 0.3im), ComplexF32(0.5 + 0.1im))
        @test norm(_gg_to_host(dCf) - reff) <= 2.0e-4 * max(norm(reff), 1.0)

        dCf0 = _gg_to_gpu(TensorMap(fill(ComplexF32(NaN, NaN), dim(space(hCf))), space(hCf)))
        MPSKit.mul_front!(dCf0, dAf, dBf, ComplexF32(1.2 - 0.3im), TensorKit.Zero(), bk)
        reff0 = MPSKit.mul_front!(copy(_gg_f64_tm(hCf)), _gg_f64_tm(hAf), _gg_f64_tm(hBf), ComplexF32(1.2 - 0.3im), TensorKit.Zero())
        @test all(isfinite, Array(dCf0.data))
        @test norm(_gg_to_host(dCf0) - reff0) <= 2.0e-4 * max(norm(reff0), 1.0)

        # Missing sector in B for mul_tail! on GPU (numout=1, numin=2)
        hAt_m = _gg_rand_tm(rng, ComplexF32, V_f2 ← (V_p2 ⊗ P_u2))
        hBt_m = _gg_rand_tm(rng, ComplexF32, V_p2 ← V_f2)
        hCt_m = _gg_rand_tm(rng, ComplexF32, V_f2 ← (V_f2 ⊗ P_u2))
        @test !TensorKit.hasblock(hBt_m, U1Irrep(-1))
        dAt_m, dBt_m = _gg_to_gpu(hAt_m), _gg_to_gpu(hBt_m)
        dCt_m = _gg_to_gpu(hCt_m)
        MPSKit.mul_tail!(dCt_m, dAt_m, dBt_m, ComplexF32(1.5 + 0.2im), ComplexF32(-0.5 + 0.1im), bk)
        reft_m = MPSKit.mul_tail!(copy(_gg_f64_tm(hCt_m)), _gg_f64_tm(hAt_m), _gg_f64_tm(hBt_m), ComplexF32(1.5 + 0.2im), ComplexF32(-0.5 + 0.1im))
        @test norm(_gg_to_host(dCt_m) - reft_m) <= 2.0e-4 * max(norm(reft_m), 1.0)

        dCt_m0 = _gg_to_gpu(TensorMap(fill(ComplexF32(NaN, NaN), dim(space(hCt_m))), space(hCt_m)))
        MPSKit.mul_tail!(dCt_m0, dAt_m, dBt_m, ComplexF32(1.5 + 0.2im), TensorKit.Zero(), bk)
        reft_m0 = MPSKit.mul_tail!(copy(_gg_f64_tm(hCt_m)), _gg_f64_tm(hAt_m), _gg_f64_tm(hBt_m), ComplexF32(1.5 + 0.2im), TensorKit.Zero())
        @test all(isfinite, Array(dCt_m0.data))
        @test norm(_gg_to_host(dCt_m0) - reft_m0) <= 2.0e-4 * max(norm(reft_m0), 1.0)

        hAm = _gg_rand_tm(rng, ComplexF32, V_full ← V_full)
        hBm = _gg_rand_tm(rng, Float32, (V_full ⊗ P_u) ← V_full)
        hCm = _gg_rand_tm(rng, ComplexF32, (V_full ⊗ P_u) ← V_full)
        dCm = _gg_to_gpu(hCm)
        MPSKit.mul_front!(dCm, _gg_to_gpu(hAm), _gg_to_gpu(hBm), 1.0f0, 0.0f0, bk)
        refm = MPSKit.mul_front!(copy(hCm), hAm, hBm, 1.0f0, 0.0f0)
        @test norm(_gg_to_host(dCm) - refm) <= 2.0e-4 * max(norm(refm), 1.0)
    end

    @testset "Symmetric tensorcontract! & svC.op === conj normalization" begin
        bk = MPSKit.cached_cutensor_backend()
        for (lbl, P) in (
                ("Trivial", ℂ^2),
                ("U1Irrep", U1Space(-1 => 1, 1 => 1)),
                ("SU2Irrep", SU2Space(1 // 2 => 1)),
                ("FermionParity", Vect[FermionParity](0 => 1, 1 => 1)),
            )
            for T in (Float32, ComplexF64)
                tol = real(T) === Float32 ? 1.0e-4 : 1.0e-11
                tA = _gg_to_gpu(_gg_rand_tm(rng, T, P ⊗ P ← P ⊗ P))
                tB = _gg_to_gpu(_gg_rand_tm(rng, T, P ⊗ P ← P ⊗ P))
                @plansor backend = bk tC[-1 -2; -3 -4] := tA[-1 -2; 1 2] * tB[1 2; -3 -4]
                @plansor tC_ref[-1 -2; -3 -4] := tA[-1 -2; 1 2] * tB[1 2; -3 -4]
                @test norm(_gg_to_host(tC) - _gg_to_host(tC_ref)) <= tol * max(norm(_gg_to_host(tC_ref)), 1.0)
            end
        end

        # Symmetric Float32 tensorcontract! with Float64 literal scalars & One()/Zero() hits _TK_GEMM_CACHE
        Pu_sc = U1Space(-1 => 1, 1 => 1)
        hAu_sc = _gg_rand_tm(rng, Float32, Pu_sc ⊗ Pu_sc ← Pu_sc ⊗ Pu_sc)
        hBu_sc = _gg_rand_tm(rng, Float32, Pu_sc ⊗ Pu_sc ← Pu_sc ⊗ Pu_sc)
        hCu_sc = _gg_rand_tm(rng, Float32, Pu_sc ⊗ Pu_sc ← Pu_sc ⊗ Pu_sc)
        dAu_sc, dBu_sc = _gg_to_gpu(hAu_sc), _gg_to_gpu(hBu_sc)
        for (α_sc, β_sc) in ((1.25, 0.5), (TensorOperations.One(), TensorOperations.Zero()))
            ext.reclaim_gpu_caches!(; include_pinned = true)
            dCu_sc = _gg_to_gpu(copy(hCu_sc))
            hCu_ref = copy(hCu_sc)
            TensorOperations.tensorcontract!(dCu_sc, dAu_sc, ((1, 2), (3, 4)), false, dBu_sc, ((1, 2), (3, 4)), false, ((1, 2), (3, 4)), α_sc, β_sc, bk)
            TensorOperations.tensorcontract!(hCu_ref, hAu_sc, ((1, 2), (3, 4)), false, hBu_sc, ((1, 2), (3, 4)), false, ((1, 2), (3, 4)), α_sc, β_sc)
            @test !isempty(tk_ext._TK_GEMM_CACHE)
            @test norm(_gg_to_host(dCu_sc) - hCu_ref) <= 1.0e-4 * max(norm(hCu_ref), 1.0)
        end

        if _GG_HAS_CUTENSOR
            V2a, V2b, V2c = ComplexSpace(6), ComplexSpace(5), ComplexSpace(7)
            for T in (ComplexF32, ComplexF64)
                tol = real(T) === Float32 ? 1.0e-5 : 1.0e-12
                hC_base = _gg_rand_tm(rng, T, V2b ← V2a ⊗ V2b)
                αc, βc = T(1.3 - 0.7im), T(-0.4 + 0.6im)
                for (βv, cA, cB) in ((zero(T), false, false), (βc, false, false), (βc, true, false), (βc, false, true), (βc, true, true))
                    VA = cA ? (V2a' ⊗ V2b' ← V2c') : (V2a ⊗ V2b ← V2c)
                    VB = cB ? (V2c' ← V2b') : (V2c ← V2b)
                    hA_c, hB_c = _gg_rand_tm(rng, T, VA), _gg_rand_tm(rng, T, VB)
                    hC_adj = adjoint(copy(hC_base))
                    dC_adj = adjoint(_gg_to_gpu(copy(hC_base)))
                    dA_c, dB_c = _gg_to_gpu(hA_c), _gg_to_gpu(hB_c)
                    TensorOperations.tensorcontract!(dC_adj, dA_c, ((1, 2), (3,)), cA, dB_c, ((1,), (2,)), cB, ((1, 2), (3,)), αc, βv, bk)
                    TensorOperations.tensorcontract!(hC_adj, hA_c, ((1, 2), (3,)), cA, hB_c, ((1,), (2,)), cB, ((1, 2), (3,)), αc, βv)
                    @test norm(_gg_to_host(dC_adj) - hC_adj) / max(norm(hC_adj), 1.0) < tol
                end
            end

            αc, βc = ComplexF32(1.3 - 0.7im), ComplexF32(-0.4 + 0.6im)
            hM_src = randn(rng, ComplexF32, 6, 8)
            hM_dst = randn(rng, ComplexF32, 8, 6)
            dM_src = CuArray(hM_src)
            for (βv, cA) in ((ComplexF32(0), false), (ComplexF32(0), true), (βc, false), (βc, true))
                dM_dst = CuArray(copy(hM_dst))
                hM_ref = copy(hM_dst)
                TensorOperations.tensoradd!(adjoint(dM_dst), dM_src, ((1, 2), ()), cA, αc, βv, bk)
                TensorOperations.tensoradd!(adjoint(hM_ref), hM_src, ((1, 2), ()), cA, αc, βv)
                @test norm(Array(dM_dst) - hM_ref) / max(norm(hM_ref), 1.0f0) < 1.0e-5
            end
            hT_src = randn(rng, ComplexF32, 5, 6, 5, 7)
            hT_dst = randn(rng, ComplexF32, 7, 6)
            dT_src = CuArray(hT_src)
            for (βv, cA) in ((ComplexF32(0), false), (βc, false), (βc, true))
                dT_dst = CuArray(copy(hT_dst))
                hT_ref = copy(hT_dst)
                TensorOperations.tensortrace!(adjoint(dT_dst), dT_src, ((2, 4), ()), ((1,), (3,)), cA, αc, βv, bk)
                TensorOperations.tensortrace!(adjoint(hT_ref), hT_src, ((2, 4), ()), ((1,), (3,)), cA, αc, βv)
                @test norm(Array(dT_dst) - hT_ref) / max(norm(hT_ref), 1.0f0) < 1.0e-5
            end
            hCA, hCB, hCC = randn(rng, ComplexF32, 5, 4), randn(rng, ComplexF32, 4, 7), randn(rng, ComplexF32, 7, 5)
            dCA, dCB, dCC = CuArray(hCA), CuArray(hCB), CuArray(copy(hCC))
            TensorOperations.tensorcontract!(adjoint(dCC), dCA, ((1,), (2,)), false, dCB, ((1,), (2,)), true, ((1,), (2,)), αc, βc, bk)
            TensorOperations.tensorcontract!(adjoint(hCC), hCA, ((1,), (2,)), false, hCB, ((1,), (2,)), true, ((1,), (2,)), αc, βc)
            @test norm(Array(dCC) - hCC) / max(norm(hCC), 1.0f0) < 1.0e-5
        end
    end

    @testset "U1Irrep & SU2Irrep JordanMPO_C/AC/AC2 GraphCaptured & LazyGraphCaptured (<60 µs replay, 0 warnings)" begin
        for (lbl, P, D_mps, L, pos) in (
                ("U1Irrep", U1Space(-1 => 1, 1 => 1), U1Space(-2 => 8, -1 => 24, 0 => 72, 1 => 24, 2 => 8), 6, 3),
                ("SU2Irrep", SU2Space(1 // 2 => 1), SU2Space(0 => 6, 1 // 2 => 10, 1 => 6, 3 // 2 => 2), 6, 3),
            )
            ψ = adapt(_CuVecF32, FiniteMPS(randn, Float32, L, P, D_mps))
            h2 = _gg_rand_tm(rng, Float32, P ⊗ P ← P ⊗ P)
            h2 = (h2 + h2') * 0.25f0
            H_j = adapt(
                _CuVecF32,
                FiniteMPOHamiltonian(
                    fill(P, L),
                    [(i, i + 1) => h2 for i in 1:(L - 1)]...,
                    (1, 3) => h2, (2, 4) => h2, (1, 4) => h2,
                ),
            )
            envs = environments(ψ, H_j, ψ)
            alloc = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
            try
                # Test JordanMPO_C, JordanMPO_AC, and JordanMPO_AC2 with zero explicit backend kwarg!
                ops_and_vecs = (
                    ("C", MPSKit.C_hamiltonian(pos, ψ, H_j, ψ, envs; allocator = alloc), copy(ψ.C[pos])),
                    ("AC", MPSKit.AC_hamiltonian(pos, ψ, H_j, ψ, envs; allocator = alloc), copy(ψ.AC[pos])),
                    ("AC2", MPSKit.AC2_hamiltonian(pos, ψ, H_j, ψ, envs; allocator = alloc), MPSKit.AC2(ψ, pos; kind = :ACAR)),
                )
                for (kind, Heff_def, x0) in ops_and_vecs
                    x_alt = adapt(_CuVecF32, _gg_rand_tm(rng, Float32, space(x0)))
                    y_ref = Array(Heff_def(x0).data)
                    y_alt_ref = Array(Heff_def(x_alt).data)

                    # Eager GraphCapturedOperator (zero warnings, active[] == true on BOTH CUDA 6.4.2 and 6.5.1!)
                    g = @test_logs min_level = Base.CoreLogging.Warn MPSKit.graph_captured_operator(Heff_def, x0)
                    try
                        @test g.active[]
                        @test maximum(abs, Array(g(x0).data) .- y_ref) < 1.0f-4
                        @test maximum(abs, Array(g(x_alt).data) .- y_alt_ref) < 1.0f-4
                    finally
                        MPSKit.release!(g)
                    end

                    # LazyGraphCapturedOperator (zero warnings, active on BOTH CUDA 6.4.2 and 6.5.1, < 60 µs replay!)
                    lg = @test_logs min_level = Base.CoreLogging.Warn ext.LazyGraphCapturedOperator(
                        MPSKit._with_cached_cutensor(Heff_def, x0), x0; capture_after = 1
                    )
                    try
                        y_lg = @test_logs min_level = Base.CoreLogging.Warn begin
                            empty!(alloc)
                            MPSKit.apply_into_scratch(lg, x0, alloc)
                        end
                        @test lg.state == ext._GRAPH_ACTIVE
                        @test lg.captures == 1
                        @test maximum(abs, Array(y_lg.data) .- y_ref) < 1.0f-4

                        empty!(alloc)
                        y_lg_alt = MPSKit.apply_into_scratch(lg, x_alt, alloc)
                        @test lg.replays == 1
                        @test maximum(abs, Array(y_lg_alt.data) .- y_alt_ref) < 1.0f-4

                        # Warmup + measure pure graph replay launch+exec latency (min across 5 batches to filter GC/slot jitter)
                        for _ in 1:10
                            empty!(alloc)
                            MPSKit.apply_into_scratch(lg, x0, alloc)
                        end
                        CUDA.synchronize()
                        n_rep = 50
                        batch_us = Float64[]
                        for _ in 1:5
                            t_rep = @elapsed begin
                                for _ in 1:n_rep
                                    empty!(alloc)
                                    MPSKit.apply_into_scratch(lg, x0, alloc)
                                end
                                CUDA.synchronize()
                            end
                            push!(batch_us, 1.0e6 * t_rep / n_rep)
                        end
                        replay_us = minimum(batch_us)
                        @info "LazyGraphCapturedOperator JordanMPO replay" sector = lbl kind replay_us batches_us = round.(batch_us; digits = 2) captures = lg.captures replays = lg.replays
                        @test replay_us < 60.0
                    finally
                        MPSKit.release!(lg)
                    end
                end
            finally
                MPSKit._release_allocator!(alloc)
            end
        end
    end

    _fast_tests || @testset "Zero-kwarg DMRG2 & TDVP parity on GPU (U1Irrep & SU2Irrep, graph_capture off vs on)" begin
        # Shared ComplexF32 per symmetry tests zero-kwarg DMRG2 + TDVP (with NNN terms on U1Irrep)
        # while avoiding compiling duplicate real+complex MPS/MPO/environment stacks.
        P_u, D_u, L_u = U1Space(-1 => 1, 1 => 1), U1Space(-1 => 4, 0 => 6, 1 => 4), 6
        h2_u = _gg_rand_tm(rng, Float32, P_u ⊗ P_u ← P_u ⊗ P_u)
        h2_u = (h2_u + h2_u') * 0.25f0
        H_uc = adapt(
            _CuVecC32,
            complex(
                FiniteMPOHamiltonian(
                    fill(P_u, L_u),
                    [(i, i + 1) => h2_u for i in 1:(L_u - 1)]...,
                    [(i, i + 2) => 0.1f0 * h2_u for i in 1:(L_u - 2)]...,
                ),
            ),
        )
        ψ0_uc = adapt(_CuVecC32, complex(FiniteMPS(randn, Float32, L_u, P_u, D_u)))
        alg_u = DMRG2(; tol = 1.0e-4, maxiter = 1, verbosity = 0, trunc = truncrank(10))

        P_s, D_s, L_s = SU2Space(1 // 2 => 1), SU2Space(0 => 3, 1 // 2 => 4, 1 => 2), 4
        h2_s = _gg_rand_tm(rng, Float32, P_s ⊗ P_s ← P_s ⊗ P_s)
        h2_s = (h2_s + h2_s') * 0.25f0
        ψ0_sc = adapt(_CuVecC32, complex(FiniteMPS(randn, Float32, L_s, P_s, D_s)))
        H_sc = adapt(_CuVecC32, complex(FiniteMPOHamiltonian(fill(P_s, L_s), [(i, i + 1) => h2_s for i in 1:(L_s - 1)]...)))
        alg_s = DMRG2(; tol = 1.0e-4, maxiter = 1, verbosity = 0, trunc = truncrank(8))

        for (lbl, ψ_d0, H_d, alg_d) in (
                ("U1Irrep", ψ0_uc, H_uc, alg_u),
                ("SU2Irrep", ψ0_sc, H_sc, alg_s),
            )
            try
                MPSKit.Defaults.set_graph_capture!(false)
                ψ_d_off, envs_d_off, _ = find_groundstate(deepcopy(ψ_d0), H_d, alg_d)
                E_off = real(expectation_value(ψ_d_off, H_d, envs_d_off))
                ψ_t_off, _ = timestep(deepcopy(ψ_d0), H_d, 0.0f0, 0.05f0, TDVP())

                MPSKit.Defaults.set_graph_capture!(true)
                ψ_d_on, envs_d_on, _ = find_groundstate(deepcopy(ψ_d0), H_d, alg_d)
                E_on = real(expectation_value(ψ_d_on, H_d, envs_d_on))
                ψ_t_on, _ = timestep(deepcopy(ψ_d0), H_d, 0.0f0, 0.05f0, TDVP())

                @info "Zero-kwarg GPU DMRG2 & TDVP parity" sector = lbl E_off E_on dE = abs(E_on - E_off)
                @test isfinite(E_on) && abs(E_on - E_off) < 1.0e-3
                @test abs(dot(ψ_t_off, ψ_t_on)) ≈ norm(ψ_t_off) * norm(ψ_t_on) rtol = 1.0e-3
            finally
                MPSKit.Defaults.set_graph_capture!(false)
            end
        end
    end

    @testset "Stream-independent _GemmPlan, signed-zero/-1 capture, capture miss & graph pin regressions" begin
        ctx = ext._cuda_ctx()
        cid = ext._gemm_ctx_id(ctx)
        bk = MPSKit.cached_cutensor_backend()
        _gg_capture(f, s) = ext._cuda_capture(f, s, CUDA.STREAM_CAPTURE_MODE_RELAXED)

        # Stream-independent plan & per-stream ptr scratch & scalar normalization
        ext.reclaim_gpu_caches!(; include_pinned = true)
        V_lg = U1Space(-1 => 72, 0 => 96, 1 => 72)
        dA1, dB1, dC1 = _gg_to_gpu(_gg_rand_tm(rng, ComplexF32, V_lg ← V_lg)), _gg_to_gpu(_gg_rand_tm(rng, ComplexF32, V_lg ← V_lg)), _gg_to_gpu(_gg_rand_tm(rng, ComplexF32, V_lg ← V_lg))
        dA2, dB2, dC2 = _gg_to_gpu(_gg_rand_tm(rng, ComplexF32, V_lg ← V_lg)), _gg_to_gpu(_gg_rand_tm(rng, ComplexF32, V_lg ← V_lg)), _gg_to_gpu(_gg_rand_tm(rng, ComplexF32, V_lg ← V_lg))
        CUDA.synchronize()
        s1, s2 = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING), CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        CUDA.stream!(s1) do
            ext._gpu_mul!(dC1, dA1, dB1, ComplexF32(0.9 - 0.2im), ComplexF32(0.35 + 0.1im))
        end
        CUDA.stream!(s2) do
            ext._gpu_mul!(dC2, dA2, dB2, ComplexF32(0.9 - 0.2im), ComplexF32(0.35 + 0.1im))
        end
        CUDA.synchronize(s1)
        CUDA.synchronize(s2)
        p1 = CUDA.stream!(() -> ext._get_mul_plan(space(dA1), space(dB1), space(dC1), false, false, ComplexF32, ctx), s1)
        p2 = CUDA.stream!(() -> ext._get_mul_plan(space(dA2), space(dB2), space(dC2), false, false, ComplexF32, ctx), s2)
        @test p1 === p2 && p1.max_dim > 64
        ps1 = CUDA.stream!(() -> ext._get_ptr_scratch(ctx, 1), s1)
        ps2 = CUDA.stream!(() -> ext._get_ptr_scratch(ctx, 1), s2)
        @test ps1 !== ps2 && ps1.ptrA !== ps2.ptrA && length(tk_ext._TK_GEMM_PTR_SCRATCH) == 2
        for v0 in (zero(ComplexF32), one(ComplexF32), convert(ComplexF32, -1))
            @test haskey(tk_ext._TK_GEMM_SCALAR_REFS, (cid, ComplexF32, v0))
        end
        @test ext._gemm_scalar_ref(ctx, ComplexF32, -one(ComplexF32)) === ext._gemm_scalar_ref(ctx, ComplexF32, ComplexF32(-1))
        @test ext._gemm_scalar_ref(ctx, ComplexF32, ComplexF32(-0.0f0, -0.0f0)) === ext._gemm_scalar_ref(ctx, ComplexF32, zero(ComplexF32))
        @test ext._gemm_scalar_ref(ctx, Float32, -0.0f0) === ext._gemm_scalar_ref(ctx, Float32, 0.0f0)
        @test ext._gemm_scalar_ref(ctx, Float64, -0.0) === ext._gemm_scalar_ref(ctx, Float64, 0.0)

        # Capture miss with fresh scalar throws cleanly without poisoning cache; pre-seeded -1 & signed-zero hit inside capture!
        ext.reclaim_gpu_caches!(; include_pinned = true)
        W80 = ComplexSpace(80) ← ComplexSpace(80)
        hA80, hB80, hC80 = _gg_rand_tm(rng, Float32, W80), _gg_rand_tm(rng, Float32, W80), _gg_rand_tm(rng, Float32, W80)
        dA80, dB80, dC80 = _gg_to_gpu(hA80), _gg_to_gpu(hB80), _gg_to_gpu(hC80)
        cap_s = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        CUDA.stream!(cap_s) do
            ext._gpu_mul!(dC80, dA80, dB80, 1.0f0, 0.0f0)
        end
        CUDA.synchronize(cap_s)
        α_fresh = 0.314159f0
        @test !haskey(tk_ext._TK_GEMM_SCALAR_REFS, (cid, Float32, α_fresh))
        @test_throws ErrorException _gg_capture(cap_s) do
            ext._gpu_mul!(dC80, dA80, dB80, α_fresh, 0.0f0)
        end
        @test !haskey(tk_ext._TK_GEMM_SCALAR_REFS, (cid, Float32, α_fresh))
        # Also verify _mat_mul! throws on capture miss with fresh scalar
        M80a, M80b, M80c = CUDA.randn(Float32, 8, 8), CUDA.randn(Float32, 8, 8), CUDA.zeros(Float32, 8, 8)
        @test_throws ErrorException _gg_capture(cap_s) do
            MPSKit._mat_mul!(M80c, M80a, M80b, α_fresh, 0.0f0, bk)
        end
        @test !haskey(tk_ext._TK_GEMM_SCALAR_REFS, (cid, Float32, α_fresh))
        # Post-miss non-captured call succeeds cleanly
        dC80_post = _gg_to_gpu(hC80)
        ext._gpu_mul!(dC80_post, dA80, dB80, α_fresh, 0.0f0)
        CUDA.synchronize()
        ref80 = mul!(copy(_gg_f64_tm(hC80)), _gg_f64_tm(hA80), _gg_f64_tm(hB80), α_fresh, 0.0f0)
        @test norm(_gg_to_host(dC80_post) - ref80) <= 5.0e-5 * max(norm(ref80), 1.0)

        # Pre-seeded ComplexF32(-1), -one(ComplexF32), signed zero hit inside capture WITHOUT prior warmup of -1!
        ext.reclaim_gpu_caches!(; include_pinned = true)
        hA80c, hB80c, hC80c = _gg_rand_tm(rng, ComplexF32, W80), _gg_rand_tm(rng, ComplexF32, W80), _gg_rand_tm(rng, ComplexF32, W80)
        dA80c, dB80c, dC80c = _gg_to_gpu(hA80c), _gg_to_gpu(hB80c), _gg_to_gpu(hC80c)
        CUDA.stream!(cap_s) do
            ext._gpu_mul!(dC80c, dA80c, dB80c, one(ComplexF32), zero(ComplexF32))
        end
        CUDA.synchronize(cap_s)
        g_neg1 = _gg_capture(cap_s) do
            ext._gpu_mul!(dC80c, dA80c, dB80c, -one(ComplexF32), ComplexF32(-0.0f0, -0.0f0))
        end
        @test !isnothing(g_neg1)
        exec_neg1 = CUDA.instantiate(g_neg1)
        CUDA.launch(exec_neg1, CUDA.stream())
        CUDA.synchronize()
        ref_neg1 = mul!(copy(_gg_f64_tm(hC80c)), _gg_f64_tm(hA80c), _gg_f64_tm(hB80c), ComplexF32(-1), zero(ComplexF32))
        @test norm(_gg_to_host(dC80c) - ref_neg1) <= 5.0e-5 * max(norm(ref_neg1), 1.0)
        finalize(exec_neg1)
        finalize(g_neg1)
        ext._unpin_mpskit_graph_stream!(cap_s)

        # Cold cuTENSOR plan miss during capture throws without poisoning cache
        if _GG_HAS_CUTENSOR
            cb_miss = MPSKit.cached_cutensor_backend(; max_entries = 16, shared = false)
            A_cold, B_cold, C_cold = CUDA.randn(Float32, 7, 5, 3), CUDA.randn(Float32, 3, 5, 9), CUDA.zeros(Float32, 7, 9)
            @test_throws ErrorException _gg_capture(cap_s) do
                TensorOperations.tensorcontract!(C_cold, A_cold, ((1,), (2, 3)), false, B_cold, ((2, 1), (3,)), false, ((1,), (2,)), 1.0f0, 0.0f0, cb_miss)
            end
            @test ext.cache_stats(cb_miss).size == 0
            MPSKit.release!(cb_miss)
        end

        # Live GraphCapturedOperator & LazyGraphCapturedOperator survive reclaim_gpu_caches!() + LRU shrink,
        # and release!(g) deterministically unpins g.stream so reclaim_gpu_caches!() empties caches to 0!
        for (lbl_p, Pp, Dp, check_cut) in (
                ("U1Irrep", U1Space(-1 => 1, 1 => 1), U1Space(-2 => 8, -1 => 24, 0 => 72, 1 => 24, 2 => 8), false),
                ("Trivial", ℂ^2, ℂ^12, true),
            )
            ext.reclaim_gpu_caches!(; include_pinned = true)
            ψp = adapt(_CuVecF32, FiniteMPS(randn, Float32, 6, Pp, Dp))
            h2p = _gg_rand_tm(rng, Float32, Pp ⊗ Pp ← Pp ⊗ Pp)
            h2p = (h2p + h2p') * 0.25f0
            Hp = adapt(_CuVecF32, FiniteMPOHamiltonian(fill(Pp, 6), [(i, i + 1) => h2p for i in 1:5]...))
            envp = environments(ψp, Hp, ψp)
            allocp = MPSKit.default_allocator(ψp, MPSKit.SerialScheduler())
            Heff_p = MPSKit.AC2_hamiltonian(3, ψp, Hp, ψp, envp; allocator = allocp)
            ac2p = MPSKit.AC2(ψp, 3; kind = :ACAR)
            ac2p_alt = adapt(_CuVecF32, _gg_rand_tm(rng, Float32, space(ac2p)))
            y_ref_p, y_alt_p = Array(Heff_p(ac2p).data), Array(Heff_p(ac2p_alt).data)

            gp = MPSKit.graph_captured_operator(Heff_p, ac2p)
            try
                @test gp.active[]
                ext.reclaim_gpu_caches!()
                check_cut && _GG_HAS_CUTENSOR && !isnothing(gp.plan_backend) &&
                    ext._set_cutensor_cache_cap!(gp.plan_backend.cache, 1)
                if check_cut && _GG_HAS_CUTENSOR
                    @test !isempty(gp.plan_backend.cache.plans)
                else
                    @test !isempty(tk_ext._TK_GEMM_CACHE)
                end
                @test maximum(abs, Array(gp(ac2p).data) .- y_ref_p) < 1.0f-4
                @test maximum(abs, Array(gp(ac2p_alt).data) .- y_alt_p) < 1.0f-4
                CUDA.synchronize()
            finally
                MPSKit.release!(gp)
            end
            # Deterministic unpin in release!(gp): immediate reclaim empties GEMM caches WITHOUT GC!
            ext.reclaim_gpu_caches!()
            @test isempty(tk_ext._TK_GEMM_CACHE)
            @test isempty(tk_ext._TK_GEMM_PTR_SCRATCH)
            @test isempty(tk_ext._TK_GEMM_SCALAR_REFS)
        end
    end

    @testset "Cross-stream UAF, unique_id reuse, cuBLAS TLS guard & sid==0 sentinel regressions" begin
        ctx = ext._cuda_ctx()
        cid = ext._gemm_ctx_id(ctx)
        _gg_capture(f, s) = ext._cuda_capture(f, s, CUDA.STREAM_CAPTURE_MODE_RELAXED)
        _poison_hs!(nbytes::Int = 16384) = ext._alloc_on_helper_stream(ctx) do
            buf = CuVector{UInt8}(undef, nbytes)
            copyto!(buf, fill(0xff, nbytes))
            buf
        end

        # (a) Async single-stream _gpu_mul! burst + immediate reclaim/clear/resize + hs overwrite
        # (4 equal 96³ sectors -> batched bucket + 192³ sector -> direct singles: covers both cuBLAS paths)
        V_uaf = U1Space(-2 => 96, -1 => 96, 0 => 192, 1 => 96, 2 => 96)
        hA_u, hB_u, hC_u = _gg_rand_tm(rng, Float32, V_uaf ← V_uaf), _gg_rand_tm(rng, Float32, V_uaf ← V_uaf), _gg_rand_tm(rng, Float32, V_uaf ← V_uaf)
        ref_u = mul!(copy(_gg_f64_tm(hC_u)), _gg_f64_tm(hA_u), _gg_f64_tm(hB_u), 1.15f0, 0.35f0)
        dA_u, dB_u = _gg_to_gpu(hA_u), _gg_to_gpu(hB_u)
        s_uaf = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        for mode in (:clear, :reclaim, :resize)
            ext.reclaim_gpu_caches!(; include_pinned = true)
            outs = [_gg_to_gpu(copy(hC_u)) for _ in 1:6]
            CUDA.synchronize()
            CUDA.stream!(s_uaf) do
                for out_i in outs
                    ext._gpu_mul!(out_i, dA_u, dB_u, 1.15f0, 0.35f0)
                end
                mode === :resize && ext._get_ptr_scratch(ctx, 128)
            end
            mode === :clear && ext.reclaim_gpu_caches!(; include_pinned = true)
            mode === :reclaim && ext.reclaim_gpu_caches!()
            poison = _poison_hs!(32768)
            CUDA.synchronize(s_uaf)
            CUDA.unsafe_free!(poison)
            for out_i in outs
                @test norm(_gg_to_host(out_i) - ref_u) <= 2.0e-4 * max(norm(ref_u), 1.0)
            end
        end

        # (b) Async nonzero-workspace cuTENSOR under cap=1 same-stream & foreign-stream churn + hs poison
        if _GG_HAS_CUTENSOR
            cb_uaf = MPSKit.cached_cutensor_backend(; max_entries = 16, shared = false)
            hA1, hB1 = randn(rng, Float32, 32, 24, 16, 12), randn(rng, Float32, 24, 28, 12, 16)
            hA2, hB2 = randn(rng, Float32, 28, 20, 18, 14), randn(rng, Float32, 20, 24, 14, 18)
            dA1, dB1, dA2, dB2 = CuArray(hA1), CuArray(hB1), CuArray(hA2), CuArray(hB2)
            pA_c, pB_c, pAB_c = ((1, 3), (2, 4)), ((1, 3), (2, 4)), ((1, 3), (2, 4))
            ref_c1 = TensorOperations.tensorcontract!(zeros(Float32, 32, 28, 16, 16), hA1, pA_c, false, hB1, pB_c, false, pAB_c, 1.0f0, 0.0f0)
            ref_c2 = TensorOperations.tensorcontract!(zeros(Float32, 28, 24, 18, 18), hA2, pA_c, false, hB2, pB_c, false, pAB_c, 1.0f0, 0.0f0)
            s_c1 = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
            s_c2 = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
            try
                ext._set_cutensor_cache_cap!(cb_uaf.cache, 1)
                C1_fx = CUDA.zeros(Float32, 32, 28, 16, 16)
                C2_fx = CUDA.zeros(Float32, 28, 24, 18, 18)
                CUDA.stream!(s_c1) do
                    TensorOperations.tensorcontract!(C1_fx, dA1, pA_c, false, dB1, pB_c, false, pAB_c, 1.0f0, 0.0f0, cb_uaf)
                end
                CUDA.stream!(s_c2) do
                    TensorOperations.tensorcontract!(C2_fx, dA2, pA_c, false, dB2, pB_c, false, pAB_c, 1.0f0, 0.0f0, cb_uaf)
                end
                pbuf = _poison_hs!(65536)
                CUDA.synchronize(s_c1)
                CUDA.synchronize(s_c2)
                CUDA.unsafe_free!(pbuf)
                @test isapprox(Array(C1_fx), ref_c1; rtol = 1.0e-4, atol = 1.0e-4)
                @test isapprox(Array(C2_fx), ref_c2; rtol = 1.0e-4, atol = 1.0e-4)
            finally
                MPSKit.release!(cb_uaf)
            end
        end

        # (c) unique_id non-reuse & cuBLAS TLS OOM guard
        if isdefined(CUDA.CUDACore, :unique_id)
            seen_ids = Set{UInt64}()
            for _ in 1:32
                st_tmp = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
                uid = ext._gemm_stream_id(st_tmp)
                @test uid != UInt64(0) && !(uid in seen_ids)
                push!(seen_ids, uid)
                finalize(st_tmp)
            end
        end
        dC_cb = _gg_to_gpu(copy(hC_u))
        ext._gpu_mul!(dC_cb, dA_u, dB_u, 1.0f0, 0.0f0)
        CUDA.synchronize()
        @test !isempty(tk_ext._TK_GEMM_CACHE)
        had_before, had_after = fetch(@async begin
            b0 = haskey(task_local_storage(), :CUBLAS)
            ext.reclaim_gpu_caches!()
            b1 = haskey(task_local_storage(), :CUBLAS)
            (b0, b1)
        end)
        @test !had_before && !had_after
        @test isempty(tk_ext._TK_GEMM_CACHE)

        # (d) Two unwarmed small-block capture streams, resized _GRAPH_PINNED_REFS, and dead-stream sid==0 safety
        ext.reclaim_gpu_caches!(; include_pinned = true)
        W_sm = U1Space(-1 => 8, 0 => 12, 1 => 8) ← U1Space(-1 => 8, 0 => 12, 1 => 8)
        dA_sm, dB_sm, dC_sm = _gg_to_gpu(_gg_rand_tm(rng, Float32, W_sm)), _gg_to_gpu(_gg_rand_tm(rng, Float32, W_sm)), _gg_to_gpu(_gg_rand_tm(rng, Float32, W_sm))
        ext._gpu_mul!(dC_sm, dA_sm, dB_sm, 1.0f0, 0.0f0)
        CUDA.synchronize()
        plan_sm = first(values(tk_ext._TK_GEMM_CACHE))
        @test plan_sm.max_dim <= 64

        sa = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        sb = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        ga = _gg_capture(sa) do
            ext._gpu_mul!(dC_sm, dA_sm, dB_sm, 1.0f0, 0.0f0)
        end
        gb = _gg_capture(sb) do
            ext._gpu_mul!(dC_sm, dA_sm, dB_sm, 1.0f0, 0.0f0)
        end
        @test plan_sm.pinned_for_graph && plan_sm.pinned_streams !== nothing && length(plan_sm.pinned_streams) == 2
        finalize(ga)
        finalize(sa)
        sa = nothing
        GC.gc()
        ext.reclaim_gpu_caches!()
        GC.@preserve sb begin
            @test length(tk_ext._TK_GEMM_CACHE) == 1 && plan_sm.pinned_for_graph
            finalize(gb)
            ext._unpin_mpskit_graph_stream!(sb)
            @test !plan_sm.pinned_for_graph && plan_sm.pinned_streams === nothing
            ext.reclaim_gpu_caches!()
            @test isempty(tk_ext._TK_GEMM_CACHE)
        end

        # Resized pinned scratch in _GRAPH_PINNED_REFS freed cleanly once stream dies
        ext.reclaim_gpu_caches!(; include_pinned = true)
        sp = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        ps_small = CUDA.stream!(() -> ext._get_ptr_scratch(ctx, 4), sp)
        g_sp = _gg_capture(sp) do
            ext._get_ptr_scratch(ctx, 4)
        end
        finalize(g_sp)
        old_ptrs = (ps_small.ptrA, ps_small.ptrB, ps_small.ptrC)
        CUDA.stream!(() -> ext._get_ptr_scratch(ctx, 128), sp)
        @test !isempty(tk_ext._GRAPH_PINNED_REFS) && !old_ptrs[1].data.freed
        finalize(sp)
        sp = nothing
        GC.gc()
        ext.reclaim_gpu_caches!()
        @test isempty(tk_ext._GRAPH_PINNED_REFS)
        @test old_ptrs[1].data.freed && old_ptrs[2].data.freed && old_ptrs[3].data.freed

        # Dead stream unpin does NOT throw CUDA_ERROR_INVALID_HANDLE and does NOT unpin live streams (sid==0 safe!)
        ext.reclaim_gpu_caches!(; include_pinned = true)
        ext._gpu_mul!(dC_sm, dA_sm, dB_sm, 1.0f0, 0.0f0)
        CUDA.synchronize()
        s_live_pin = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        g_live_pin = _gg_capture(s_live_pin) do
            ext._gpu_mul!(dC_sm, dA_sm, dB_sm, 1.0f0, 0.0f0)
        end
        s_dead_u = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        ext._gemm_stream_id(s_dead_u)
        finalize(s_dead_u)
        isdefined(CUDA.CUDACore, :drain_retired) && CUDA.CUDACore.drain_retired()
        @test !CUDA.CUDACore.isvalid(s_dead_u)
        ext.reclaim_gpu_caches!()
        ext._unpin_mpskit_graph_stream!(s_dead_u)
        @test !isempty(tk_ext._TK_GEMM_CACHE) && first(values(tk_ext._TK_GEMM_CACHE)).pinned_for_graph
        finalize(g_live_pin)
        ext._unpin_mpskit_graph_stream!(s_live_pin)
        @test !first(values(tk_ext._TK_GEMM_CACHE)).pinned_for_graph
        ext.reclaim_gpu_caches!(; include_pinned = true)

        # Raised GEMM plan cache cap & strict LRU eviction (never evict recently warmed entries)
        @test tk_ext._TK_GEMM_CACHE_CAP == 4096
        p_old = ext._build_gemm_plan(ext.GemmBlockDesc[], ctx)
        p_mid = ext._build_gemm_plan(ext.GemmBlockDesc[], ctx)
        p_new = ext._build_gemm_plan(ext.GemmBlockDesc[], ctx)
        ext._cache_gemm_plan!(:lru_test_old, p_old)
        ext._cache_gemm_plan!(:lru_test_mid, p_mid)
        ext._cache_gemm_plan!(:lru_test_new, p_new)
        lock(tk_ext._TK_GEMM_LOCK) do
            p_old.last_used = tk_ext._next_gemm_tick_locked!()
            @test tk_ext._find_unpinned_key(tk_ext._TK_GEMM_CACHE) === :lru_test_mid
        end
        ext.reclaim_gpu_caches!(; include_pinned = true)
    end

    @testset "Direct cublasGemmEx singles dispatch & coalesced TA/TB tile kernel" begin
        ctx = ext._cuda_ctx()
        cid = ext._gemm_ctx_id(ctx)
        _gg_capture(f, s) = ext._cuda_capture(f, s, CUDA.STREAM_CAPTURE_MODE_RELAXED)
        _wide(::Type{T}) where {T} = T <: Complex ? ComplexF64 : Float64
        # Contiguous packed layout with optional leading-dimension padding (lda > m/k, ldb > k/n, ldc > m).
        function _layout(shapes, tA::Bool, tB::Bool; pad::Int = 0)
            descs, oA, oB, oC = ext.GemmBlockDesc[], 0, 0, 0
            for (m, n, k) in shapes
                lda, ldb, ldc = max(1, (tA ? k : m) + pad), max(1, (tB ? n : k) + pad), max(1, m + pad)
                push!(descs, ext.GemmBlockDesc(Int64(oA), Int64(oB), Int64(oC), Int32(m), Int32(n), Int32(k), Int32(lda), Int32(ldb), Int32(ldc)))
                oA += lda * (tA ? m : k); oB += ldb * (tB ? k : n); oC += ldc * n
            end
            return descs, max(oA, 1), max(oB, 1), max(oC, 1)
        end
        # Widened host reference; `mask` marks every C entry owned by a block (padding must stay untouched).
        function _ref_exec(hC, hA, hB, descs, α, β, tA::Bool, tB::Bool)
            W = _wide(eltype(hC))
            C, A, B, mask = W.(hC), W.(hA), W.(hB), falses(length(hC))
            for d in descs
                m, n, k = Int(d.m), Int(d.n), Int(d.k)
                (m == 0 || n == 0) && continue
                lda, ldb, ldc = Int(d.lda), Int(d.ldb), Int(d.ldc)
                opA = W[tA ? conj(A[d.offA + p + (i - 1) * lda]) : A[d.offA + i + (p - 1) * lda] for i in 1:m, p in 1:k]
                opB = W[tB ? conj(B[d.offB + j + (p - 1) * ldb]) : B[d.offB + p + (j - 1) * ldb] for p in 1:k, j in 1:n]
                P = opA * opB
                for j in 1:n, i in 1:m
                    idx = d.offC + i + (j - 1) * ldc
                    C[idx] = iszero(β) ? W(α) * P[i, j] : W(α) * P[i, j] + W(β) * C[idx]
                    mask[idx] = true
                end
            end
            return C, mask
        end
        function _check_plan(rng, ::Type{T}, shapes, tA::Bool, tB::Bool, α::T, β::T; pad::Int = 0) where {T}
            descs, nA, nB, nC = _layout(shapes, tA, tB; pad)
            hA, hB = randn(rng, T, nA), randn(rng, T, nB)
            hC = iszero(β) ? fill(T(NaN), nC) : randn(rng, T, nC)
            plan = ext._build_gemm_plan(descs, ctx)
            dA, dB, dC = CuVector(hA), CuVector(hB), CuVector(hC)
            ext._execute_gemm_plan!(plan, dC, dA, dB, α, β, tA, tB)
            out = Array(dC)
            ref, mask = _ref_exec(hC, hA, hB, descs, α, β, tA, tB)
            tol = real(T) === Float32 ? 1.0e-4 : 1.0e-11
            ok = all(isfinite, out[mask]) && norm(out[mask] - ref[mask]) <= tol * max(norm(ref[mask]), 1.0) &&
                isequal(out[.!mask], hC[.!mask])
            ext._free_gemm_plan!(plan)
            return ok
        end
        _alpha(::Type{T}) where {T} = T <: Complex ? T(1.25 - 0.5im) : T(1.25)
        _beta(::Type{T}) where {T} = T <: Complex ? T(-0.75 + 0.25im) : T(-0.75)
        TF = ((false, false), (true, false), (false, true), (true, true))

        # 1. Routing: 1- and 2-member large groups -> singles; >= 3-member large groups -> batched buckets.
        ext.reclaim_gpu_caches!(; include_pinned = true)
        route_shapes = [(100, 100, 100), (80, 90, 70), (80, 90, 70), (72, 72, 72), (72, 72, 72), (72, 72, 72), (16, 16, 16)]
        p_route = ext._build_gemm_plan(first(_layout(route_shapes, false, false)), ctx)
        @test length(p_route.singles) == 3
        @test Set((Int(d.m), Int(d.n), Int(d.k)) for d in p_route.singles) == Set([(100, 100, 100), (80, 90, 70)])
        @test length(p_route.buckets) == 1 && p_route.buckets[1].count == 3 && p_route.buckets[1].start_idx == 1
        @test (p_route.buckets[1].m, p_route.buckets[1].n, p_route.buckets[1].k) == (Int32(72), Int32(72), Int32(72))
        @test p_route.large_descs !== nothing && length(p_route.large_descs) == 3
        @test p_route.small_descs !== nothing && p_route.zero_descs === nothing
        @test p_route.max_dim == 100
        ext._free_gemm_plan!(p_route)
        p_unsup = ext._FrontGemmPlan(ext._build_gemm_plan(ext.GemmBlockDesc[], ctx), false)
        @test !p_unsup.supported && isempty(p_unsup.singles) && isempty(p_unsup.buckets)
        ext._free_gemm_plan!(p_unsup.plan)

        # 2. Singles-only plan: parity for all dtypes / transposes / β (NaN-overwrite at β == 0), no ptr scratch.
        singles_shapes = [(96, 80, 72), (70, 90, 100), (70, 90, 100)]
        p_s = ext._build_gemm_plan(first(_layout(singles_shapes, false, false)), ctx)
        @test p_s.large_descs === nothing && isempty(p_s.buckets) && length(p_s.singles) == 3
        @test p_s.small_descs === nothing && p_s.zero_descs === nothing
        for T in (Float32, ComplexF32, Float64, ComplexF64), (tA, tB) in TF, β in (zero(T), _beta(T))
            @test _check_plan(rng, T, singles_shapes, tA, tB, _alpha(T), β; pad = 5)
        end
        @test isempty(tk_ext._TK_GEMM_PTR_SCRATCH)

        # Singles-only CUDA graph capture on a fresh stream: needs scalars only, never pointer scratch.
        for (tA, tB) in ((false, false), (true, true))
            descs_c, nA, nB, nC = _layout(singles_shapes, tA, tB; pad = 2)
            hA, hB, hC = randn(rng, ComplexF32, nA), randn(rng, ComplexF32, nB), randn(rng, ComplexF32, nC)
            dA, dB, dC = CuVector(hA), CuVector(hB), CuVector(hC)
            plan_c = ext._build_gemm_plan(descs_c, ctx)
            αc, βc = ComplexF32(0.6 + 0.2im), ComplexF32(0.3 - 0.4im)
            s_c = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
            CUDA.stream!(() -> ext._execute_gemm_plan!(plan_c, dC, dA, dB, αc, βc, tA, tB), s_c)
            CUDA.synchronize(s_c)
            @test !haskey(tk_ext._TK_GEMM_PTR_SCRATCH, (cid, ext._gemm_stream_id(s_c)))
            g_c = _gg_capture(s_c) do
                ext._execute_gemm_plan!(plan_c, dC, dA, dB, αc, βc, tA, tB)
            end
            @test !isnothing(g_c)
            @test !haskey(tk_ext._TK_GEMM_PTR_SCRATCH, (cid, ext._gemm_stream_id(s_c)))
            copyto!(dC, hC)
            exec_c = CUDA.instantiate(g_c)
            CUDA.launch(exec_c, CUDA.stream())
            CUDA.synchronize()
            ref_c, mask_c = _ref_exec(hC, hA, hB, descs_c, αc, βc, tA, tB)
            out_c = Array(dC)
            @test norm(out_c[mask_c] - ref_c[mask_c]) <= 1.0e-4 * max(norm(ref_c[mask_c]), 1.0)
            @test isequal(out_c[.!mask_c], hC[.!mask_c])
            finalize(exec_c)
            finalize(g_c)
            ext._unpin_mpskit_graph_stream!(s_c)
            # Singles-only scalar capture miss still throws cleanly (scalars fetched before any launch).
            α_miss = ComplexF32(0.271828f0, 0.1f0)
            @test !haskey(tk_ext._TK_GEMM_SCALAR_REFS, (cid, ComplexF32, α_miss))
            @test_throws ErrorException _gg_capture(s_c) do
                ext._execute_gemm_plan!(plan_c, dC, dA, dB, α_miss, βc, tA, tB)
            end
            @test !haskey(tk_ext._TK_GEMM_SCALAR_REFS, (cid, ComplexF32, α_miss))
            ext._unpin_mpskit_graph_stream!(s_c)
            ext._free_gemm_plan!(plan_c)
        end

        # 3. Mixed plan (zero + small + singles + buckets): parity, batched ptr-scratch capture miss & replay.
        mixed_shapes = [(20, 18, 0), (17, 19, 23), (40, 64, 33), (96, 80, 72), (70, 90, 100), (70, 90, 100), (72, 72, 72), (72, 72, 72), (72, 72, 72)]
        p_m = ext._build_gemm_plan(first(_layout(mixed_shapes, false, false)), ctx)
        @test p_m.zero_descs !== nothing && p_m.small_descs !== nothing
        @test length(p_m.singles) == 3 && length(p_m.buckets) == 1 && length(p_m.large_descs) == 3
        ext._free_gemm_plan!(p_m)
        for T in (Float32, ComplexF32), (tA, tB) in TF, β in (zero(T), _beta(T))
            @test _check_plan(rng, T, mixed_shapes, tA, tB, _alpha(T), β; pad = 3)
        end
        descs_m, nA, nB, nC = _layout(mixed_shapes, true, false; pad = 1)
        hA, hB, hC = randn(rng, Float32, nA), randn(rng, Float32, nB), randn(rng, Float32, nC)
        dA, dB, dC = CuVector(hA), CuVector(hB), CuVector(hC)
        plan_m = ext._build_gemm_plan(descs_m, ctx)
        αm, βm = 0.7f0, 0.45f0
        ext._execute_gemm_plan!(plan_m, dC, dA, dB, αm, βm, true, false)  # warm scalars on default stream
        CUDA.synchronize()
        s_m = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        @test !haskey(tk_ext._TK_GEMM_PTR_SCRATCH, (cid, ext._gemm_stream_id(s_m)))
        @test_throws ErrorException _gg_capture(s_m) do
            ext._execute_gemm_plan!(plan_m, dC, dA, dB, αm, βm, true, false)
        end
        @test !haskey(tk_ext._TK_GEMM_PTR_SCRATCH, (cid, ext._gemm_stream_id(s_m)))
        ext._unpin_mpskit_graph_stream!(s_m)
        CUDA.stream!(() -> ext._execute_gemm_plan!(plan_m, dC, dA, dB, αm, βm, true, false), s_m)
        CUDA.synchronize(s_m)
        @test haskey(tk_ext._TK_GEMM_PTR_SCRATCH, (cid, ext._gemm_stream_id(s_m)))
        g_m = _gg_capture(s_m) do
            ext._execute_gemm_plan!(plan_m, dC, dA, dB, αm, βm, true, false)
        end
        @test !isnothing(g_m)
        copyto!(dC, hC)
        exec_m = CUDA.instantiate(g_m)
        CUDA.launch(exec_m, CUDA.stream())
        CUDA.synchronize()
        ref_m, mask_m = _ref_exec(hC, hA, hB, descs_m, αm, βm, true, false)
        out_m = Array(dC)
        @test norm(out_m[mask_m] - ref_m[mask_m]) <= 1.0e-4 * max(norm(ref_m[mask_m]), 1.0)
        @test isequal(out_m[.!mask_m], hC[.!mask_m])
        finalize(exec_m)
        finalize(g_m)
        ext._unpin_mpskit_graph_stream!(s_m)
        ext._free_gemm_plan!(plan_m)

        # 4. Coalesced TA/TB small-tile kernel: odd/prime dims, padded strides, conj on transposed loads.
        edge_shapes = [(17, 19, 23), (33, 1, 17), (1, 35, 19), (64, 63, 61)]
        p_e = ext._build_gemm_plan(first(_layout(edge_shapes, true, true; pad = 3)), ctx)
        @test p_e.small_descs !== nothing && isempty(p_e.singles) && p_e.large_descs === nothing
        ext._free_gemm_plan!(p_e)
        for T in (Float32, ComplexF32, ComplexF64), (tA, tB) in TF, β in (zero(T), _beta(T)), pad in (0, 3)
            @test _check_plan(rng, T, edge_shapes, tA, tB, _alpha(T), β; pad)
        end

        # 5. Int64 offsets survive plan construction for singles (no 31-bit truncation for > 8 GiB buffers).
        big = ext.GemmBlockDesc(Int64(3_000_000_000), Int64(3_000_000_001), Int64(5_000_000_002), Int32(128), Int32(128), Int32(128), Int32(128), Int32(128), Int32(128))
        p_big = ext._build_gemm_plan([big], ctx)
        @test p_big.large_descs === nothing && isempty(p_big.buckets) && length(p_big.singles) == 1
        @test p_big.singles[1].offA === Int64(3_000_000_000)
        @test p_big.singles[1].offB === Int64(3_000_000_001)
        @test p_big.singles[1].offC === Int64(5_000_000_002)
        ext.reclaim_gpu_caches!(; include_pinned = true)
    end

    @testset "mul_front! U1Space d3==1/d1==1 plan support & parity" begin
        bk = MPSKit.cached_cutensor_backend()
        ctx = ext._cuda_ctx()
        Va = U1Space(-2 => 1, -1 => 80, 0 => 12, 1 => 1)
        Vb = U1Space(-2 => 1, -1 => 13, 0 => 10, 1 => 1)
        P_f = U1Space(-1 => 2, 0 => 4, 1 => 2)
        Vr = U1Space(-3 => 1, -2 => 1, -1 => 4, 0 => 1, 1 => 4, 2 => 1)
        # Verify at least one subblock actually exercises d3 == 1 && d2 > 1 (where s3 < d1 * d2)
        sbsC_chk = TensorKit.subblockstructure((Va ⊗ P_f) ← Vr)
        @test any(v -> v[1][3] == 1 && v[1][2] > 1 && v[2][3] < v[1][1] * v[1][2], values(sbsC_chk))
        @test any(v -> v[1][1] == 1 && v[1][3] == 1, values(sbsC_chk))

        for T in (Float32, ComplexF32)
            tol = 2.0e-4
            α = T <: Complex ? T(1.15 - 0.35im) : T(1.15)
            β = T <: Complex ? T(-0.45 + 0.25im) : T(-0.45)

            hA = _gg_rand_tm(rng, T, Va ← Vb)
            hB = _gg_rand_tm(rng, T, (Vb ⊗ P_f) ← Vr)
            hC = _gg_rand_tm(rng, T, (Va ⊗ P_f) ← Vr)
            dA, dB = _gg_to_gpu(hA), _gg_to_gpu(hB)

            plan = ext._get_mul_front_plan(space(dA), space(dB), space(hC), false, T, ctx)
            @test plan.supported

            dCn = _gg_to_gpu(TensorMap(fill(T(NaN), dim((Va ⊗ P_f) ← Vr)), (Va ⊗ P_f) ← Vr))
            MPSKit.mul_front!(dCn, dA, dB, α, zero(T), bk)
            ref0 = MPSKit.mul_front!(copy(_gg_f64_tm(hC)), _gg_f64_tm(hA), _gg_f64_tm(hB), α, zero(T))
            @test all(isfinite, Array(dCn.data))
            @test norm(_gg_to_host(dCn) - ref0) <= tol * max(norm(ref0), 1.0)

            dC = _gg_to_gpu(hC)
            MPSKit.mul_front!(dC, dA, dB, α, β, bk)
            ref = MPSKit.mul_front!(copy(_gg_f64_tm(hC)), _gg_f64_tm(hA), _gg_f64_tm(hB), α, β)
            @test norm(_gg_to_host(dC) - ref) <= tol * max(norm(ref), 1.0)

            hAt = _gg_rand_tm(rng, T, Vb ← Va)
            dAt = _gg_to_gpu(hAt)
            plan_t = ext._get_mul_front_plan(space(dAt), space(dB), space(hC), true, T, ctx)
            @test plan_t.supported
            @test !ext._get_mul_front_plan(space(dAt'), space(dB), space(hC), true, T, ctx).supported
            dCt = _gg_to_gpu(hC)
            ext._gpu_mul_front!(dCt, adjoint(dAt), dB, α, β)
            @test ext._in_flight_count(plan_t) == 0
            reft = MPSKit.mul_front!(copy(_gg_f64_tm(hC)), adjoint(_gg_f64_tm(hAt)), _gg_f64_tm(hB), α, β)
            @test norm(_gg_to_host(dCt) - reft) <= tol * max(norm(reft), 1.0)
            # Verify unsupported-plan lease acquires and releases cleanly (in_flight returns to 0)
            p_unsup_leased = ext._get_mul_front_plan(space(dAt'), space(dB), space(hC), true, T, ctx; lease = true)
            @test !p_unsup_leased.supported && ext._in_flight_count(p_unsup_leased) == 1
            ext._release_gemm_plan!(p_unsup_leased)
            @test ext._in_flight_count(p_unsup_leased) == 0
        end

        # Unmatched sector triggering _push_zero_front! with d3 == 1 && d2 > 1
        Va_miss = U1Space(-2 => 1, -1 => 80, 0 => 12, 1 => 1)
        Vb_miss = U1Space(0 => 10)
        hAm = _gg_rand_tm(rng, ComplexF32, Va_miss ← Vb_miss)
        hBm = _gg_rand_tm(rng, ComplexF32, (Vb_miss ⊗ P_f) ← Vr)
        hCm = _gg_rand_tm(rng, ComplexF32, (Va_miss ⊗ P_f) ← Vr)
        dCm = _gg_to_gpu(hCm)
        plan_m = ext._get_mul_front_plan(space(hAm), space(hBm), space(hCm), false, ComplexF32, ctx)
        @test plan_m.supported
        MPSKit.mul_front!(dCm, _gg_to_gpu(hAm), _gg_to_gpu(hBm), ComplexF32(0.8 + 0.2im), ComplexF32(0.5 - 0.1im), bk)
        refm = MPSKit.mul_front!(copy(_gg_f64_tm(hCm)), _gg_f64_tm(hAm), _gg_f64_tm(hBm), ComplexF32(0.8 + 0.2im), ComplexF32(0.5 - 0.1im))
        @test norm(_gg_to_host(dCm) - refm) <= 2.0e-4 * max(norm(refm), 1.0)
    end

    @testset "cuTENSOR alignment < 16 staging guard (contract / add / trace)" begin
        if _GG_HAS_CUTENSOR
            bk = MPSKit.cached_cutensor_backend()
            buf_alloc = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
            SV = TensorKit.StridedView

            # 1. Exact 6x6 2D XY U1Irrep DMRG2 ComplexF32 reproducer (offA=1 -> pA%16=8 -> alA=8)
            hbufA = randn(rng, ComplexF32, 30 * 13 + 8)
            hbufB = randn(rng, ComplexF32, 20 + 13 * 4 + 4 * 56)
            hbufC = randn(rng, ComplexF32, 40 + 30 * 4 + 4 * 124)
            dbufA = CuArray(hbufA)
            dbufB = CuArray(hbufB)
            αc = ComplexF32(1.2 - 0.4im)
            βc = ComplexF32(-0.5 + 0.3im)

            for (βv, use_alloc) in ((ComplexF32(0), TensorOperations.DefaultAllocator()), (βc, buf_alloc))
                dbufC = CuArray(copy(hbufC))
                hbufC_ref = copy(hbufC)
                svA_d = SV(dbufA, (30, 13), (1, 30), 1)
                svB_d = SV(dbufB, (13, 4, 4), (1, 13, 56), 20)
                svC_d = SV(dbufC, (30, 4, 4), (1, 30, 124), 40)
                @test ext._cutensor_alignment(svA_d) == UInt32(8)

                svA_h = SV(hbufA, (30, 13), (1, 30), 1)
                svB_h = SV(hbufB, (13, 4, 4), (1, 13, 56), 20)
                svC_h = SV(hbufC_ref, (30, 4, 4), (1, 30, 124), 40)

                TensorOperations.tensorcontract!(svC_d, svA_d, ((1,), (2,)), false, svB_d, ((1,), (2, 3)), false, ((1,), (2, 3)), αc, βv, bk, use_alloc)
                TensorOperations.tensorcontract!(svC_h, svA_h, ((1,), (2,)), false, svB_h, ((1,), (2, 3)), false, ((1,), (2, 3)), αc, βv)
                @test norm(Array(svC_d) - Array(svC_h)) <= 1.0e-4 * max(norm(Array(svC_h)), 1.0)
            end
            empty!(buf_alloc)

            # 2. Misaligned destination svC (pC%16=8, β=0 with NaN & β=1, conj(svC))
            hbufC_mis = randn(rng, ComplexF32, 16 + 30 * 4 + 4 * 124)
            touched_mis = Set(2 + i1 + 30 * i2 + 124 * i3 for i1 in 0:29, i2 in 0:3, i3 in 0:3)
            pad_idx_mis = [i for i in eachindex(hbufC_mis) if !(i in touched_mis)]
            for (βv, use_conj_dest, fill_nan) in (
                    (ComplexF32(0), false, true),
                    (ComplexF32(1), false, false),
                    (βc, true, false),
                )
                dbufC_m = CuArray(fill_nan ? fill(ComplexF32(NaN32, NaN32), length(hbufC_mis)) : copy(hbufC_mis))
                hbufC_m_ref = copy(hbufC_mis)
                svA_d = SV(dbufA, (30, 13), (1, 30), 1)
                svB_d = SV(dbufB, (13, 4, 4), (1, 13, 56), 20)
                svC_d = SV(dbufC_m, (30, 4, 4), (1, 30, 124), 1)
                svC_d_op = use_conj_dest ? conj(svC_d) : svC_d
                @test ext._cutensor_alignment(svC_d) == UInt32(8)

                svA_h = SV(hbufA, (30, 13), (1, 30), 1)
                svB_h = SV(hbufB, (13, 4, 4), (1, 13, 56), 20)
                svC_h = SV(hbufC_m_ref, (30, 4, 4), (1, 30, 124), 1)
                svC_h_op = use_conj_dest ? conj(svC_h) : svC_h

                TensorOperations.tensorcontract!(svC_d_op, svA_d, ((1,), (2,)), true, svB_d, ((1,), (2, 3)), false, ((1,), (2, 3)), αc, βv, bk, buf_alloc)
                TensorOperations.tensorcontract!(svC_h_op, svA_h, ((1,), (2,)), true, svB_h, ((1,), (2, 3)), false, ((1,), (2, 3)), αc, βv)
                @test all(isfinite, Array(svC_d))
                @test norm(Array(svC_d) - Array(svC_h)) <= 1.0e-4 * max(norm(Array(svC_h)), 1.0)
                !fill_nan && @test Array(dbufC_m)[pad_idx_mis] == hbufC_mis[pad_idx_mis]
            end
            empty!(buf_alloc)

            # 3. Misaligned tensoradd! (ComplexF32 p%16=8, β=0 & β!=0, conj, and 0-D scalar)
            h_add_src = randn(rng, ComplexF32, 16 + 5 * 7 * 3)
            h_add_dst = randn(rng, ComplexF32, 16 + 7 * 5 * 3)
            d_add_src = CuArray(h_add_src)
            for (βv, cA) in ((ComplexF32(0), false), (βc, true))
                d_add_dst = CuArray(copy(h_add_dst))
                h_ref_dst = copy(h_add_dst)
                sv_s_d = conj(SV(d_add_src, (5, 7, 3), (1, 5, 35), 1))
                sv_d_d = SV(d_add_dst, (7, 3, 5), (1, 7, 21), 1)
                sv_s_h = conj(SV(h_add_src, (5, 7, 3), (1, 5, 35), 1))
                sv_d_h = SV(h_ref_dst, (7, 3, 5), (1, 7, 21), 1)
                TensorOperations.tensoradd!(sv_d_d, sv_s_d, ((2, 3, 1), ()), cA, αc, βv, bk, buf_alloc)
                TensorOperations.tensoradd!(sv_d_h, sv_s_h, ((2, 3, 1), ()), cA, αc, βv)
                @test norm(Array(sv_d_d) - Array(sv_d_h)) <= 1.0e-4 * max(norm(Array(sv_d_h)), 1.0)
            end
            # 0-D scalar StridedView with off=1
            d0_s, d0_d = CuArray(randn(rng, ComplexF32, 4)), CuArray(randn(rng, ComplexF32, 4))
            h0_s, h0_d = Array(d0_s), Array(d0_d)
            TensorOperations.tensoradd!(SV(d0_d, (), (), 1), SV(d0_s, (), (), 1), ((), ()), false, αc, βc, bk, buf_alloc)
            TensorOperations.tensoradd!(SV(h0_d, (), (), 1), SV(h0_s, (), (), 1), ((), ()), false, αc, βc)
            @test isapprox(Array(d0_d)[2], h0_d[2]; rtol = 1.0e-5, atol = 1.0e-5)
            empty!(buf_alloc)

            # 4. Misaligned tensortrace! (ComplexF32 pA%16=8, pC%16=8, β=0 & β=1)
            h_tr_src = randn(rng, ComplexF32, 16 + 4 * 5 * 4 * 6)
            h_tr_dst = randn(rng, ComplexF32, 16 + 6 * 5)
            d_tr_src = CuArray(h_tr_src)
            for βv in (ComplexF32(0), ComplexF32(1))
                d_tr_dst = CuArray(copy(h_tr_dst))
                h_ref_tr = copy(h_tr_dst)
                sv_ts_d = SV(d_tr_src, (4, 5, 4, 6), (1, 4, 20, 80), 1)
                sv_td_d = SV(d_tr_dst, (6, 5), (1, 6), 1)
                sv_ts_h = SV(h_tr_src, (4, 5, 4, 6), (1, 4, 20, 80), 1)
                sv_td_h = SV(h_ref_tr, (6, 5), (1, 6), 1)
                TensorOperations.tensortrace!(sv_td_d, sv_ts_d, ((4, 2), ()), ((1,), (3,)), false, αc, βv, bk, buf_alloc)
                TensorOperations.tensortrace!(sv_td_h, sv_ts_h, ((4, 2), ()), ((1,), (3,)), false, αc, βv)
                @test norm(Array(sv_td_d) - Array(sv_td_h)) <= 1.0e-4 * max(norm(Array(sv_td_h)), 1.0)
            end
            empty!(buf_alloc)

            # 5. Float32 off=1 (p%16 == 4 -> al == 4) for contract / add / trace
            hfA = randn(rng, Float32, 16 + 12 * 9)
            hfB = randn(rng, Float32, 16 + 9 * 7)
            hfC = randn(rng, Float32, 16 + 12 * 7)
            dfA, dfB, dfC = CuArray(hfA), CuArray(hfB), CuArray(copy(hfC))
            svfA_d, svfB_d, svfC_d = SV(dfA, (12, 9), (1, 12), 1), SV(dfB, (9, 7), (1, 9), 1), SV(dfC, (12, 7), (1, 12), 1)
            svfA_h, svfB_h, svfC_h = SV(hfA, (12, 9), (1, 12), 1), SV(hfB, (9, 7), (1, 9), 1), SV(hfC, (12, 7), (1, 12), 1)
            @test ext._cutensor_alignment(svfA_d) == UInt32(4)
            TensorOperations.tensorcontract!(svfC_d, svfA_d, ((1,), (2,)), false, svfB_d, ((1,), (2,)), false, ((1,), (2,)), 1.25f0, -0.5f0, bk, buf_alloc)
            TensorOperations.tensorcontract!(svfC_h, svfA_h, ((1,), (2,)), false, svfB_h, ((1,), (2,)), false, ((1,), (2,)), 1.25f0, -0.5f0)
            @test norm(Array(svfC_d) - Array(svfC_h)) <= 1.0e-4 * max(norm(Array(svfC_h)), 1.0)

            df_add = CuArray(copy(hfC))
            hf_add = copy(hfC)
            TensorOperations.tensoradd!(SV(df_add, (7, 12), (1, 7), 1), SV(dfC, (12, 7), (1, 12), 1), ((2, 1), ()), false, 1.5f0, 0.25f0, bk, buf_alloc)
            TensorOperations.tensoradd!(SV(hf_add, (7, 12), (1, 7), 1), SV(hfC, (12, 7), (1, 12), 1), ((2, 1), ()), false, 1.5f0, 0.25f0)
            @test norm(Array(SV(df_add, (7, 12), (1, 7), 1)) - Array(SV(hf_add, (7, 12), (1, 7), 1))) <= 1.0e-4 * max(norm(hf_add), 1.0)

            df_tr = CuArray(randn(rng, Float32, 32))
            hf_tr = Array(df_tr)
            TensorOperations.tensortrace!(SV(df_tr, (), (), 1), SV(dfA, (9, 9), (1, 9), 1), ((), ()), ((1,), (2,)), false, 1.0f0, 0.5f0, bk, buf_alloc)
            TensorOperations.tensortrace!(SV(hf_tr, (), (), 1), SV(hfA, (9, 9), (1, 9), 1), ((), ()), ((1,), (2,)), false, 1.0f0, 0.5f0)
            @test isapprox(Array(df_tr)[2], hf_tr[2]; rtol = 1.0e-4, atol = 1.0e-4)
            empty!(buf_alloc)

            # 6. CUDA stream capture safety with misaligned StridedViews + CUDABufferAllocator
            cap_s = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
            dbufC_cap = CuArray(copy(hbufC))
            hbufC_cap_ref = copy(hbufC)
            svA_cap = SV(dbufA, (30, 13), (1, 30), 1)
            svB_cap = SV(dbufB, (13, 4, 4), (1, 13, 56), 20)
            svC_cap = SV(dbufC_cap, (30, 4, 4), (1, 30, 124), 40)
            CUDA.stream!(cap_s) do
                empty!(buf_alloc)
                TensorOperations.tensorcontract!(svC_cap, svA_cap, ((1,), (2,)), false, svB_cap, ((1,), (2, 3)), false, ((1,), (2, 3)), αc, βc, bk, buf_alloc)
            end
            CUDA.synchronize(cap_s)
            g_mis = ext._cuda_capture(cap_s, CUDA.STREAM_CAPTURE_MODE_RELAXED) do
                empty!(buf_alloc)
                TensorOperations.tensorcontract!(svC_cap, svA_cap, ((1,), (2,)), false, svB_cap, ((1,), (2, 3)), false, ((1,), (2, 3)), αc, βc, bk, buf_alloc)
            end
            @test !isnothing(g_mis)
            @test !ext._graph_has_alloc_nodes(g_mis)
            exec_mis = CUDA.instantiate(g_mis)
            copyto!(dbufC_cap, hbufC)
            CUDA.synchronize()
            CUDA.launch(exec_mis, cap_s)
            CUDA.synchronize(cap_s)
            TensorOperations.tensorcontract!(SV(hbufC_cap_ref, (30, 4, 4), (1, 30, 124), 40), SV(hbufA, (30, 13), (1, 30), 1), ((1,), (2,)), false, SV(hbufB, (13, 4, 4), (1, 13, 56), 20), ((1,), (2, 3)), false, ((1,), (2, 3)), αc, βc)
            @test norm(Array(svC_cap) - Array(SV(hbufC_cap_ref, (30, 4, 4), (1, 30, 124), 40))) <= 1.0e-4 * max(norm(hbufC_cap_ref), 1.0)
            finalize(exec_mis)
            finalize(g_mis)
            ext._unpin_mpskit_graph_stream!(cap_s)
            empty!(buf_alloc)
            CUDA.unsafe_free!(buf_alloc.buffer)

            # 7. Repeated misaligned ops reclaim CUDABufferAllocator.offset to checkpoint
            alloc_64k = TensorOperations.CUDABufferAllocator(; sizehint = 64 * 1024, memory = CUDA.DeviceMemory)
            cp_base = TensorOperations.allocator_checkpoint!(alloc_64k)
            sv_add_s_64 = SV(d_add_src, (5, 7, 3), (1, 5, 35), 1)
            sv_add_d_64 = SV(CuArray(copy(h_add_dst)), (7, 3, 5), (1, 7, 21), 1)
            sv_tr_s_64 = SV(d_tr_src, (4, 5, 4, 6), (1, 4, 20, 80), 1)
            sv_tr_d_64 = SV(CuArray(copy(h_tr_dst)), (6, 5), (1, 6), 1)
            dbufC_64 = CuArray(copy(hbufC_mis))
            svA_64 = SV(dbufA, (30, 13), (1, 30), 1)
            svB_64 = SV(dbufB, (13, 4, 4), (1, 13, 56), 20)
            svC_64 = SV(dbufC_64, (30, 4, 4), (1, 30, 124), 1)
            for _ in 1:20
                TensorOperations.tensorcontract!(svC_64, svA_64, ((1,), (2,)), false, svB_64, ((1,), (2, 3)), false, ((1,), (2, 3)), αc, βc, bk, alloc_64k)
                @test alloc_64k.offset == cp_base
                TensorOperations.tensoradd!(sv_add_d_64, sv_add_s_64, ((2, 3, 1), ()), false, αc, βc, bk, alloc_64k)
                @test alloc_64k.offset == cp_base
                TensorOperations.tensortrace!(sv_tr_d_64, sv_tr_s_64, ((4, 2), ()), ((1,), (3,)), false, αc, βc, bk, alloc_64k)
                @test alloc_64k.offset == cp_base
            end
            @test alloc_64k.max_offset > 0 && length(alloc_64k.buffer) == 64 * 1024
            empty!(alloc_64k)
            CUDA.unsafe_free!(alloc_64k.buffer)
        end
    end
end
