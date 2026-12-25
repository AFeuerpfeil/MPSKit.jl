println("
-------------------------------------
|   CPU Eager-Free (M9) tests       |
-------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: _may_alias_conservative, _free_prepared!, _free_prepared_precomputed!,
    _free_gpu_if_unaliased!, _is_device_tensor, _clear_env_dev_caches!,
    with_scratch_copy, _apply_chain, TransferMatrix, DefaultAllocator,
    AC2_projection, regauge!, MemoryStorage
using TensorKit
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, SumSpace
using KrylovKit
using LinearAlgebra

struct _CpuOpaqueWrapper{T}
    inner::T
end

@testset "CPU Eager Free (M9) — alias, ambiguity & multi-env VUMPS" begin
    @testset "Zero method ambiguities on eager-free helpers" begin
        ambs = Test.detect_ambiguities(MPSKit)
        ef_syms = Set([
            :_may_alias_conservative, :_free_prepared!, :_free_prepared_precomputed!,
            :_free_gpu_if_unaliased!, :_is_device_tensor, :_clear_env_dev_caches!,
        ])
        ef_ambs = filter(ambs) do (m1, m2)
            m1.name in ef_syms || m2.name in ef_syms
        end
        @test isempty(ef_ambs)
    end

    @testset "_may_alias_conservative semantics on CPU" begin
        a = randn(ComplexF64, ℂ^4 ← ℂ^4)
        b = randn(ComplexF64, ℂ^4 ← ℂ^4)
        @test _may_alias_conservative(a, a)
        @test !_may_alias_conservative(b, a)
        @test !_may_alias_conservative(nothing, a)
        @test !_may_alias_conservative(missing, a)
        @test !_may_alias_conservative(1.0, a)
        @test !_may_alias_conservative(:foo, a)
        @test _may_alias_conservative(adjoint(a), a)
        @test !_may_alias_conservative(adjoint(b), a)
        @test _may_alias_conservative(a, adjoint(a))
        @test _may_alias_conservative((b, a), a)
        @test !_may_alias_conservative((b, nothing), a)
        @test _may_alias_conservative([b, a], a)
        @test !_may_alias_conservative([b], a)
        @test _may_alias_conservative(a.data, a)
        @test _may_alias_conservative(view(a.data, 2:5), a)
        @test !_may_alias_conservative(b.data, a)
        @test _may_alias_conservative(_CpuOpaqueWrapper(b), a)
        @test _may_alias_conservative(a, _CpuOpaqueWrapper(b))
        @test _may_alias_conservative(KrylovKit.ConvergenceInfo(1, a, 0.0, 1, 1), a)
        @test !_may_alias_conservative(KrylovKit.ConvergenceInfo(1, b, 0.0, 1, 1), a)
        @test !_may_alias_conservative(KrylovKit.ConvergenceInfo(1, missing, 0.0, 1, 1), a)
        @test _may_alias_conservative(KrylovKit.ConvergenceInfo(1, [b, a], 0.0, 1, 1), a)
        @test !_may_alias_conservative(KrylovKit.ConvergenceInfo(1, [b], 0.0, 1, 1), a)

        # SparseBlockTensorMap with undef/empty blocks must never throw
        V = SumSpace(ℂ^2, ℂ^2)
        sb = SparseBlockTensorMap{TensorMap{ComplexF64, ComplexSpace, 1, 1, Vector{ComplexF64}}}(undef, V ← V)
        @test !_may_alias_conservative(sb, a)
        @test !_may_alias_conservative(a, sb)
    end

    @testset "VUMPS on MultilineEnvironments (leading_boundary)" begin
        O = classical_ising()
        ψ = MultilineMPS(randn, ComplexF64, fill(ℂ^2, 1, 1), fill(ℂ^4, 1, 1))
        ψ_out, envs, _ = leading_boundary(ψ, MultilineMPO([O]), VUMPS(; maxiter = 3, tol = 1e-4, verbosity = 0))
        @test envs isa MPSKit.MultilineEnvironments
        @test isfinite(abs(leading_eigenvalue(ψ_out, MultilineMPO([O]), envs)))
    end

    @testset "VUMPS on MultipleEnvironments (LazySum) and LinearCombination" begin
        H1 = transverse_field_ising(; g = 1.0)
        H2 = transverse_field_ising(; g = 0.5)
        ψ = InfiniteMPS(ℂ^2, ℂ^6)

        H_lazy = LazySum([H1, H2])
        ψ_ls, envs_ls, _ = find_groundstate(ψ, H_lazy, VUMPS(; maxiter = 3, tol = 1e-4, verbosity = 0))
        @test envs_ls isa MPSKit.MultipleEnvironments
        @test isfinite(real(expectation_value(ψ_ls, H_lazy, envs_ls)))

        H_lc = 0.6 * H1 + 0.4 * H2
        ψ_lc, envs_lc, _ = find_groundstate(ψ, H_lc, VUMPS(; maxiter = 3, tol = 1e-4, verbosity = 0))
        @test envs_lc isa MPSKit.LazyLincoCache
        @test isfinite(real(expectation_value(ψ_lc, H_lc, envs_lc)))
    end
end
