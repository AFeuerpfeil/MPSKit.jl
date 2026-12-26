println("
-------------------------------------------
|   fixedpoint & reclaim_device_memory!   |
-------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: BufferAllocator, DynamicTol, AdaptiveKrylov, Defaults, adapt_solver,
    AC_hamiltonian, fixedpoint, reclaim_device_memory!
using TensorKit
using KrylovKit
using LinearAlgebra
using Random

@testset "reclaim_device_memory! (CPU)" begin
    @test isdefined(MPSKit, :reclaim_device_memory!)
    @test reclaim_device_memory!() === nothing
    @test reclaim_device_memory!(; include_pinned = true, gc = false, clear_host_caches = true) === nothing
    @test reclaim_device_memory!(; include_pinned = false, gc = true, clear_host_caches = false) === nothing
end

@testset "fixedpoint DynamicTol / AdaptiveKrylov lowering & catch-all" begin
    Random.seed!(42)
    H = repeat(transverse_field_ising(; g = 1.5), 2)
    ψ = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^6, 2))
    envs = environments(ψ, H, ψ; storage = MPSKit.MemoryStorage())
    Hac = AC_hamiltonian(1, ψ, H, ψ, envs)
    ac0 = ψ.AC[1]

    # Reference solve with concrete Lanczos
    alg_ref = Lanczos(; tol = 1.0e-10, krylovdim = 20, maxiter = 100)
    λ_ref, v_ref, _ = fixedpoint(Hac, copy(ac0), :SR, alg_ref)

    # Defaults.alg_eigsolve() returns DynamicTol by default
    alg_def = Defaults.alg_eigsolve()
    @test alg_def isa DynamicTol
    λ_def, v_def, _ = fixedpoint(Hac, copy(ac0), :SR, alg_def)
    @test λ_def ≈ λ_ref rtol = 1.0e-5
    @test abs(dot(v_def, v_ref)) ≈ 1.0 atol = 1.0e-4

    # Explicit DynamicTol matches lowered adapt_solver(alg)
    alg_dyn = DynamicTol(Lanczos(; krylovdim = 20, maxiter = 100); tol_min = 1.0e-10, tol_max = 1.0e-2)
    λ_dyn, v_dyn, _ = fixedpoint(Hac, copy(ac0), :SR, alg_dyn)
    @test λ_dyn ≈ λ_ref rtol = 1.0e-8
    @test abs(dot(v_dyn, v_ref)) ≈ 1.0 atol = 1.0e-6

    # Explicit AdaptiveKrylov (cold start -> krylovdim_min/iter_min, tol_min)
    alg_ak = AdaptiveKrylov(
        Float64; ishermitian = true,
        krylovdim_min = 16, krylovdim_max = 32,
        iter_min = 50, iter_max = 100,
        tol_min = 1.0e-10, tol_max = 1.0e-2,
    )
    λ_ak, v_ak, _ = fixedpoint(Hac, copy(ac0), :SR, alg_ak)
    @test λ_ak ≈ λ_ref rtol = 1.0e-8
    @test abs(dot(v_ak, v_ref)) ≈ 1.0 atol = 1.0e-6

    # 5-arg scratch::BufferAllocator variant for DynamicTol and AdaptiveKrylov
    buf = BufferAllocator()
    λ_dyn_s, v_dyn_s, _ = fixedpoint(Hac, copy(ac0), :SR, alg_dyn, buf)
    @test λ_dyn_s ≈ λ_ref rtol = 1.0e-8
    @test !MPSKit.in_scratch(v_dyn_s, buf)

    λ_ak_s, v_ak_s, _ = fixedpoint(Hac, copy(ac0), :SR, alg_ak, buf)
    @test λ_ak_s ≈ λ_ref rtol = 1.0e-8
    @test !MPSKit.in_scratch(v_ak_s, buf)

    # Non-BufferAllocator scratch forwards cleanly
    λ_dyn_n, _, _ = fixedpoint(Hac, copy(ac0), :SR, alg_dyn, MPSKit.DefaultAllocator())
    @test λ_dyn_n ≈ λ_ref rtol = 1.0e-8

    # Catch-all throws informative ArgumentError with adapt_solver hint
    err = try
        fixedpoint(Hac, copy(ac0), :SR, GMRES())
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("adapt_solver", sprint(showerror, err))

    # DynamicTol wrapping an unsupported inner solver also throws ArgumentError (no recursion)
    err_wrap = try
        fixedpoint(Hac, copy(ac0), :SR, DynamicTol(MPSKit.DefaultAlgorithm()))
        nothing
    catch e
        e
    end
    @test err_wrap isa ArgumentError
    @test occursin("adapt_solver", sprint(showerror, err_wrap))
end
