println("
-------------------------------------------------
|   CUDA blockview refcount hygiene tests       |
-------------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using TensorKit
using MatrixAlgebraKit
using BlockTensorKit: SumSpace
using CUDA, cuTENSOR
using Adapt
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const _BV_CuVecCF32 = CuVector{ComplexF32, CUDA.DeviceMemory}

@inline _bv_rc(t::Union{TensorMap, DiagonalTensorMap}) = t.data.data.rc.count[]

function _bv_used_bytes()::Int64
    u = CUDA.used_memory()
    return ismissing(u) ? Int64(-1) : Int64(u)
end

function _bv_check_eager_free!(t::Union{TensorMap, DiagonalTensorMap}, label::AbstractString)
    @test _bv_rc(t) == 1
    nbytes = Int64(length(t.data) * sizeof(eltype(t.data)))
    rc = t.data.data.rc
    used_before = _bv_used_bytes()
    CUDA.unsafe_free!(t.data)
    used_after = _bv_used_bytes()
    @test t.data.data.freed
    @test rc.count[] == 0
    if used_before >= 0 && used_after >= 0 && nbytes > 0
        @test used_before - used_after >= nbytes
    else
        @warn "Skipping CUDA used_memory delta check for $label" used_before used_after nbytes
    end
    return nothing
end

@testset "CUDA blockview refcount hygiene" begin
    CUDA.allowscalar(false)
    rng = MersenneTwister(1234)

    @testset "_tensor_norm2_f64 leaves DataRef rc == 1 and frees without GC" begin
        # Non-UniqueFusion (SU2) hits the `_foreachblock` loop in `_tensor_norm2_f64`.
        V_l = SU2Space(0 => 4, 1 // 2 => 4, 1 => 2)
        V_p = SU2Space(1 // 2 => 1)
        V_r = SU2Space(0 => 4, 1 // 2 => 4, 1 => 2)
        t_cpu = randn(rng, ComplexF32, V_l ⊗ V_p ← V_r)
        t_gpu = Adapt.adapt(_BV_CuVecCF32, t_cpu)
        @test length(TensorKit.blockstructure(space(t_gpu))) >= 2
        @test _bv_rc(t_gpu) == 1

        n2_gpu = MPSKit._tensor_norm2_f64(t_gpu)
        n2_cpu = MPSKit._tensor_norm2_f64(t_cpu)
        @test isapprox(n2_gpu, n2_cpu; rtol = 1.0f-4)
        _bv_check_eager_free!(t_gpu, "_tensor_norm2_f64 SU2")
    end

    @testset "TieredGPUSVD truncating step leaves DataRef rc == 1 and frees without GC" begin
        # Multi-block U1 tensor with blocks large enough to exercise TieredGPUSVD GPU paths
        # (tier2 Gram + recovery + truncation).
        V_l = U1Space(-1 => 40, 0 => 64, 1 => 40)
        V_r = U1Space(-1 => 40, 0 => 64, 1 => 40)
        t_cpu = randn(rng, ComplexF32, V_l ← V_r)
        t_gpu = Adapt.adapt(_BV_CuVecCF32, t_cpu)
        @test _bv_rc(t_gpu) == 1

        alg = MPSKit.TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0, gram_max_dim = 128)
        U, S, Vh, _ = MatrixAlgebraKit.svd_trunc!(t_gpu; trunc = truncrank(48), alg)
        @test _bv_rc(t_gpu) == 1
        @test _bv_rc(U) == 1
        @test _bv_rc(S) == 1
        @test _bv_rc(Vh) == 1
        _bv_check_eager_free!(t_gpu, "TieredGPUSVD input")
        _bv_check_eager_free!(U, "TieredGPUSVD U")
        _bv_check_eager_free!(S, "TieredGPUSVD S")
        _bv_check_eager_free!(Vh, "TieredGPUSVD Vh")
    end

    _fast_tests || @testset "ortho (_split_unit) and TieredGPUQR leave DataRef rc == 1 and free without GC" begin
        # Direct `_split_unit` check on a multi-block CuVector-backed TensorMap storage.
        X = U1Space(0 => 8, 1 => 6, -1 => 6)
        unit = U1Space(0 => 1)
        V = SumSpace(X)
        Π = MPSKit._split_unit(V, unit, _BV_CuVecCF32)
        Π₁ = Π[1, 1]
        Π₂ = Π[2, 1]
        @test _bv_rc(Π₁) == 1
        @test _bv_rc(Π₂) == 1
        _bv_check_eager_free!(Π₁, "_split_unit Π₁")
        _bv_check_eager_free!(Π₂, "_split_unit Π₂")

        # TieredGPUQR check (exercises both `F1`, `F2`, and input `t` blockviews).
        V_l = U1Space(-1 => 48, 0 => 64, 1 => 48)
        V_r = U1Space(-1 => 32, 0 => 48, 1 => 32)
        t_cpu = randn(rng, ComplexF32, V_l ← V_r)
        t_gpu = Adapt.adapt(_BV_CuVecCF32, t_cpu)
        @test _bv_rc(t_gpu) == 1
        qalg = MPSKit.TieredGPUQR(; cpu_max_dim = 0, cpu_total_max = 0)
        Q, R = MatrixAlgebraKit.qr_compact!(t_gpu; alg = qalg)
        @test _bv_rc(t_gpu) == 1
        @test _bv_rc(Q) == 1
        @test _bv_rc(R) == 1
        _bv_check_eager_free!(t_gpu, "TieredGPUQR input")
        _bv_check_eager_free!(Q, "TieredGPUQR Q")
        _bv_check_eager_free!(R, "TieredGPUQR R")
    end
end
