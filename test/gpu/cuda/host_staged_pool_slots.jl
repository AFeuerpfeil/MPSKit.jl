println("
-------------------------------------------------
|   CUDA HostStagedBasis pool_slots=2 solvers   |
-------------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: HostStagedBasisSpec, MemoryStorage, InfiniteEnvironments, recalculate!,
    _is_freed, _tensor_aliases_data, _free_non_aliasing_gpu_tensor!
using TensorKit
using KrylovKit
using CUDA
using Adapt
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

@testset "HostStagedBasis default pool_slots=2 & canonical alias helpers (GPU)" begin
    spec = HostStagedBasisSpec(; threshold = 0)
    @test spec.pool_slots == 2

    @testset "Canonical _is_freed / _tensor_aliases_data / _free_non_aliasing_gpu_tensor!" begin
        v1 = CUDA.ones(ComplexF32, 16)
        v2 = CUDA.ones(ComplexF32, 16)
        v1_view = view(v1, 1:8)
        v1_off = CuArray{ComplexF32, 1}(copy(v1.data), (8,); v1.maxsize, offset = 4 * sizeof(ComplexF32))
        @test !_is_freed(v1)
        @test !_is_freed(v1_view)
        t1 = TensorMap(v1, ℂ^4 ← ℂ^4)
        t1_off = TensorMap(v1_off, ℂ^2 ⊗ ℂ^2 ← ℂ^2)
        t2 = TensorMap(v2, ℂ^4 ← ℂ^4)
        @test _tensor_aliases_data(t1, t1)
        @test _tensor_aliases_data(t1, t1_off)
        @test _tensor_aliases_data(t1', t1_off)
        @test _tensor_aliases_data([t2, t1], t1_off)
        @test !_tensor_aliases_data(t1, t2)

        # Freeing with `t1` protected must skip `t1_off` (shares `v1.data.rc`) and free `t2`.
        _free_non_aliasing_gpu_tensor!([t1_off, t2], t1)
        @test !_is_freed(v1)
        @test !_is_freed(v1_off)
        @test _is_freed(v2)
        @test !_tensor_aliases_data(t1, t2)
        @test !_tensor_aliases_data(t2, t1)

        CUDA.unsafe_free!(v1)
        @test _is_freed(v1)
        # On CUDA, `view(v1, 1:8)` returns a derived `CuArray` with its own refcounted `DataRef`
        # (`copy(v1.data)`), so freeing `v1` leaves `v1_view` live until `v1_view` is freed.
        @test !_is_freed(v1_view)
        @test !_tensor_aliases_data(t1, t1_off)
        CUDA.unsafe_free!(v1_view)
        @test _is_freed(v1_view)
        CUDA.unsafe_free!(v1_off)
    end

    @testset "InfiniteMPO GPU env build + recalculate! with vector residuals" begin
        ψ = Adapt.adapt(CuArray, InfiniteMPS(randn, ComplexF32, [ℂ^2], [ℂ^4]))
        O = Adapt.adapt(CuArray, InfiniteMPO([randn(ComplexF32, ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2)]))
        envs = environments(ψ, O, ψ; storage = MemoryStorage())
        @test envs isa InfiniteEnvironments
        MPSKit.recalculate!(envs, ψ, O, ψ)
        @test MPSKit.issamespace(envs, ψ, O, ψ)
    end

    @testset "Solver-level HostStagedBasis (pool_slots=2): Lanczos, GMRES, GolubYe" begin
        V = ℂ^8 ← ℂ^8
        rng = MersenneTwister(2027)
        A = randn(rng, ComplexF64, 64, 64)
        A = (A + A') / 2
        B = randn(rng, ComplexF64, 64, 64)
        B = B * B' + 2.0 * I
        A_cu = CuArray(A)
        B_cu = CuArray(B)
        x0 = TensorMap(CuArray(randn(rng, ComplexF64, 64)), V)
        b_rhs = TensorMap(CuArray(randn(rng, ComplexF64, 64)), V)
        opA(x) = TensorMap(A_cu * x.data, V)
        opB(x) = TensorMap(B_cu * x.data, V)

        # Lanczos
        v_ref, _, _ = eigsolve(opA, x0, 2, :SR, Lanczos(; tol = 1e-10, krylovdim = 12, maxiter = 40))
        v_hs, _, _ = eigsolve(opA, x0, 2, :SR, Lanczos(; tol = 1e-10, krylovdim = 12, maxiter = 40, basis = spec))
        @test v_hs[1] ≈ v_ref[1] rtol = 1e-8
        @test v_hs[2] ≈ v_ref[2] rtol = 1e-8

        # GMRES
        x_ref, _ = linsolve(opB, b_rhs, x0, GMRES(; tol = 1e-10, krylovdim = 12, maxiter = 40))
        x_hs, _ = linsolve(opB, b_rhs, x0, GMRES(; tol = 1e-10, krylovdim = 12, maxiter = 40, basis = spec))
        @test Array(x_hs.data) ≈ Array(x_ref.data) rtol = 1e-8

        # GolubYe (supports `basis` on KrylovKit fork with BasisSpec; skip cleanly if absent)
        if hasfield(GolubYe, :basis)
            g_ref, _, _ = geneigsolve((opA, opB), x0, 1, :SR, GolubYe(; tol = 1e-8, krylovdim = 10, maxiter = 40))
            g_hs, _, _ = geneigsolve((opA, opB), x0, 1, :SR, GolubYe(; tol = 1e-8, krylovdim = 10, maxiter = 40, basis = spec))
            @test g_hs[1] ≈ g_ref[1] rtol = 1e-7
        else
            # Still verify HostStagedBasis ring with pool_slots=2 holds two distinct live refs (GolubYe max live = 2)
            ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
            b = KrylovKit.allocate_basis(spec, x0, 6)
            @test b isa ext.HostStagedBasis
            push!(b, x0)
            push!(b, b_rhs)
            r1 = b[1]
            r2 = b[2]
            @test r1 !== r2
            @test Array(r1.data) ≈ Array(x0.data)
            @test Array(r2.data) ≈ Array(b_rhs.data)
        end
    end
end
