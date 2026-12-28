println("
------------------------------------
|   Operator prepare opt-out tests |
------------------------------------
")

using .TestSetup
using Test
using MPSKit
using KrylovKit: Lanczos
using TensorKit
using TensorKit: ℙ
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

@testset "Defaults.prepare & env var validation" begin
    old = MPSKit.Defaults.prepare[]
    try
        withenv_config("MPSKIT_PREPARE" => nothing, "MPSKIT_PREPARE_RAM_FRACTION" => nothing) do
            @test MPSKit.Defaults.prepare[] === :auto
            @test MPSKit.Defaults.prepare_mode() === :auto
            @test MPSKit.Defaults.set_prepare!(:never) === :never
            @test MPSKit.Defaults.prepare_mode() === :never
            @test MPSKit.Defaults.set_prepare!("ALWAYS") === :always
            @test MPSKit.Defaults.prepare_mode() === :always
            @test_throws ArgumentError MPSKit.Defaults.set_prepare!(:bogus)
            @test MPSKit.Defaults.set_prepare!(:auto) === :auto
            @test MPSKit._prepare_ram_fraction() === 0.25
        end

        withenv_config("MPSKIT_PREPARE" => "never") do
            @test MPSKit.Defaults.prepare_mode() === :never
        end
        withenv_config("MPSKIT_PREPARE" => "always") do
            @test MPSKit.Defaults.prepare_mode() === :always
        end
        withenv_config("MPSKIT_PREPARE" => " Auto ") do
            @test MPSKit.Defaults.prepare_mode() === :auto
        end
        withenv_config("MPSKIT_PREPARE" => "invalid") do
            @test_throws ArgumentError MPSKit.Defaults.prepare_mode()
        end
        withenv_config("MPSKIT_PREPARE_RAM_FRACTION" => "0") do
            @test MPSKit._prepare_ram_fraction() == 0.0
        end
        withenv_config("MPSKIT_PREPARE_RAM_FRACTION" => "-0.5") do
            @test_throws ArgumentError MPSKit._prepare_ram_fraction()
        end
        withenv_config("MPSKIT_PREPARE_RAM_FRACTION" => "abc") do
            @test_throws ArgumentError MPSKit._prepare_ram_fraction()
        end
        withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "NaN") do
            @test_throws ArgumentError MPSKit._prepare_vram_fraction()
        end

        @test_throws ArgumentError VUMPS(; prepare = :bogus)
        @test_throws ArgumentError DMRG(; prepare = :bogus)
        @test_throws ArgumentError DMRG2(; trunc = truncrank(4), prepare = :bogus)
        @test_throws ArgumentError IDMRG(; prepare = :bogus)
        @test_throws ArgumentError IDMRG2(; trunc = truncrank(4), prepare = :bogus)
        @test_throws ArgumentError TDVP(; prepare = :bogus)
        @test_throws ArgumentError TDVP2(; trunc = truncrank(4), prepare = :bogus)
        @test_throws ArgumentError VUMPSSvdCut(; trunc = truncrank(4), prepare = :bogus)

        @test MPSKit._resolve_prepare_flag(true) === (true, false)
        @test MPSKit._resolve_prepare_flag(false) === (false, false)
        @test MPSKit._resolve_prepare_flag(:auto) === (true, false)
        @test MPSKit._resolve_prepare_flag(:never) === (false, false)
        @test MPSKit._resolve_prepare_flag(:always) === (true, true)
        @test_throws ArgumentError MPSKit._resolve_prepare_flag(:bogus)
    finally
        MPSKit.Defaults.prepare[] = old
    end
end

@testset "Derivative operator prepare=:auto/:never/:always" begin
    H_inf = transverse_field_ising(; g = 1.5)
    ψ_inf = InfiniteMPS(ℂ^2, ℂ^8)
    envs_inf = environments(ψ_inf, H_inf, ψ_inf; storage = MPSKit.MemoryStorage())

    Hac_auto = MPSKit.AC_hamiltonian(1, ψ_inf, H_inf, ψ_inf, envs_inf; prepare = :auto)
    Hac_true = MPSKit.AC_hamiltonian(1, ψ_inf, H_inf, ψ_inf, envs_inf; prepare = true)
    Hac_never = MPSKit.AC_hamiltonian(1, ψ_inf, H_inf, ψ_inf, envs_inf; prepare = :never)
    Hac_false = MPSKit.AC_hamiltonian(1, ψ_inf, H_inf, ψ_inf, envs_inf; prepare = false)
    @test Hac_auto(ψ_inf.AC[1]) == Hac_true(ψ_inf.AC[1])
    @test Hac_never(ψ_inf.AC[1]) == Hac_false(ψ_inf.AC[1])
    @test Hac_auto(ψ_inf.AC[1]) ≈ Hac_never(ψ_inf.AC[1]) atol = 1e-12
    @test ismissing(Hac_never._C_perm)

    # RAM budget = 0 skips bulk preparation on :auto, bypassed by :always
    # Site 2 carries the continuing (1, 3) => -ZZ channel, so H.A is non-missing.
    H_lr = long_range_ising_infinite(Float64; g = 1.5, L = 3)
    ψ_lr = InfiniteMPS(Float64, fill(ℂ^2, 3), fill(ℂ^6, 3))
    envs_lr = environments(ψ_lr, H_lr, ψ_lr; storage = MPSKit.MemoryStorage())
    withenv_config("MPSKIT_PREPARE_RAM_FRACTION" => "0") do
        H_skip = MPSKit.AC_hamiltonian(2, ψ_lr, H_lr, ψ_lr, envs_lr; prepare = :auto)
        H_force = MPSKit.AC_hamiltonian(2, ψ_lr, H_lr, ψ_lr, envs_lr; prepare = :always)
        @test !ismissing(H_force.A)
        @test !(H_skip.A isa MPSKit.PrecomputedDerivative)
        @test H_force.A isa MPSKit.PrecomputedDerivative
        @test H_skip(ψ_lr.AC[2]) ≈ H_force(ψ_lr.AC[2]) atol = 1e-12
    end

    # Finite PreparedHalves must NOT be used/populated when prepare=:never
    L = 6
    H_fin = transverse_field_ising(; g = 1.5, L)
    ψ_fin = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^6)
    envs_fin = environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())
    @test MPSKit.has_halves(envs_fin)
    Hac2_never = MPSKit.AC2_hamiltonian(2, ψ_fin, H_fin, ψ_fin, envs_fin; prepare = :never)
    @test !ismissing(Hac2_never.II) || !ismissing(Hac2_never.IC) || !ismissing(Hac2_never.ID) ||
          !ismissing(Hac2_never.CB) || !ismissing(Hac2_never.CA) || !ismissing(Hac2_never.AB) ||
          !ismissing(Hac2_never.BE) || !ismissing(Hac2_never.DE) || !ismissing(Hac2_never.EE)
    @test ismissing(Hac2_never._CA_perm) && ismissing(Hac2_never._AB_perm)
    @test all(isnothing, envs_fin.halves.AC2.left)
    @test all(isnothing, envs_fin.halves.AC2.right)
    Hac2_auto = MPSKit.AC2_hamiltonian(2, ψ_fin, H_fin, ψ_fin, envs_fin; prepare = :auto)
    ac2 = MPSKit.AC2(ψ_fin, 2)
    @test Hac2_never(ac2) ≈ Hac2_auto(ac2) atol = 1e-12

    # Finite CPU PreparedHalves must also obey MPSKIT_PREPARE_RAM_FRACTION=0 budget gating
    envs_fin2 = environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())
    @test MPSKit.has_halves(envs_fin2)
    withenv_config("MPSKIT_PREPARE_RAM_FRACTION" => "0") do
        Hac_fin_skip = MPSKit.AC_hamiltonian(2, ψ_fin, H_fin, ψ_fin, envs_fin2; prepare = :auto)
        Hac2_fin_skip = MPSKit.AC2_hamiltonian(2, ψ_fin, H_fin, ψ_fin, envs_fin2; prepare = :auto)
        @test ismissing(Hac_fin_skip._C_perm)
        @test ismissing(Hac2_fin_skip._CA_perm) && ismissing(Hac2_fin_skip._AB_perm)
        @test all(isnothing, envs_fin2.halves.AC.left)
        @test all(isnothing, envs_fin2.halves.AC.right)
        @test all(isnothing, envs_fin2.halves.AC2.left)
        @test all(isnothing, envs_fin2.halves.AC2.right)
        @test Hac2_fin_skip(ac2) ≈ Hac2_auto(ac2) atol = 1e-12
    end

    # Finite CPU PreparedHalves OOM fallback leaves envs.halves unpopulated and returns valid op
    envs_fin3 = environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())
    MPSKit._reset_decision_log!()
    old_hook = MPSKit._PREPARE_OOM_HOOK[]
    try
        MPSKit._PREPARE_OOM_HOOK[] = _ -> throw(OutOfMemoryError())
        Hac2_fin_oom = MPSKit.Defaults._with_test_hooks() do
            MPSKit.AC2_hamiltonian(2, ψ_fin, H_fin, ψ_fin, envs_fin3; prepare = :auto)
        end
        @test ismissing(Hac2_fin_oom._CA_perm) && ismissing(Hac2_fin_oom._AB_perm)
        @test all(isnothing, envs_fin3.halves.AC2.left)
        @test all(isnothing, envs_fin3.halves.AC2.right)
        @test Hac2_fin_oom(ac2) ≈ Hac2_auto(ac2) atol = 1e-12
    finally
        MPSKit._PREPARE_OOM_HOOK[] = old_hook
        MPSKit._reset_decision_log!()
    end
end

_fast_tests || @testset "VUMPS / DMRG2 / TDVP prepare=:never parity" begin
    # VUMPS
    H_inf = force_planar(transverse_field_ising(; g = 1.5))
    rng = MersenneTwister(7)
    ψ0_inf = InfiniteMPS(randn, ComplexF64, [ℙ^2], [ℙ^8])
    ψ_a, envs_a, _ = find_groundstate(ψ0_inf, H_inf, VUMPS(; tol = 1e-8, maxiter = 30, verbosity = 0, prepare = :auto))
    ψ_n, envs_n, _ = find_groundstate(ψ0_inf, H_inf, VUMPS(; tol = 1e-8, maxiter = 30, verbosity = 0, prepare = :never))
    @test real(expectation_value(ψ_a, H_inf, envs_a)) ≈ real(expectation_value(ψ_n, H_inf, envs_n)) atol = 1e-7

    # DMRG2
    L = 8
    H_fin = force_planar(transverse_field_ising(; g = 1.5, L))
    ψ0_fin = FiniteMPS(randn, ComplexF64, L, ℙ^2, ℙ^6)
    trunc = truncrank(10)
    ψd_a, ed_a, _ = find_groundstate(ψ0_fin, H_fin, DMRG2(; tol = 1e-8, maxiter = 8, verbosity = 0, trunc, prepare = :auto))
    ψd_n, ed_n, _ = find_groundstate(ψ0_fin, H_fin, DMRG2(; tol = 1e-8, maxiter = 8, verbosity = 0, trunc, prepare = :never))
    @test real(expectation_value(ψd_a, H_fin, ed_a)) ≈ real(expectation_value(ψd_n, H_fin, ed_n)) atol = 1e-7

    # TDVP (finite)
    dt = 0.05
    ψt_a, et_a = timestep(ψd_a, H_fin, 0.0, dt, TDVP(; prepare = :auto))
    ψt_n, et_n = timestep(ψd_a, H_fin, 0.0, dt, TDVP(; prepare = :never))
    @test abs(dot(ψt_a, ψt_n)) ≈ norm(ψt_a) * norm(ψt_n) atol = 1e-8
    @test real(expectation_value(ψt_a, H_fin, et_a)) ≈ real(expectation_value(ψt_n, H_fin, et_n)) atol = 1e-8
end

@testset "Defaults.krylov_scratch & MPSKIT_KRYLOV_SCRATCH=off parity" begin
    old = MPSKit.Defaults.krylov_scratch[]
    try
        withenv_config("MPSKIT_KRYLOV_SCRATCH" => nothing) do
            @test MPSKit.Defaults.krylov_scratch[] === :auto
            @test MPSKit.Defaults.krylov_scratch_mode() === :auto
            @test MPSKit.Defaults.set_krylov_scratch!(:off) === :off
            @test MPSKit.Defaults.krylov_scratch_mode() === :off
            @test MPSKit.Defaults.set_krylov_scratch!("AUTO") === :auto
            @test MPSKit.Defaults.krylov_scratch_mode() === :auto
            @test_throws ArgumentError MPSKit.Defaults.set_krylov_scratch!(:bogus)
        end
        withenv_config("MPSKIT_KRYLOV_SCRATCH" => "off") do
            @test MPSKit.Defaults.krylov_scratch_mode() === :off
        end
        withenv_config("MPSKIT_KRYLOV_SCRATCH" => "invalid") do
            @test_throws ArgumentError MPSKit.Defaults.krylov_scratch_mode()
        end

        L = 6
        H = force_planar(transverse_field_ising(; g = 1.5, L))
        ψ0 = FiniteMPS(randn, ComplexF64, L, ℙ^2, ℙ^6)
        envs = environments(ψ0, H, ψ0; storage = MPSKit.MemoryStorage())
        alloc = MPSKit.BufferAllocator()
        Hac = MPSKit.AC_hamiltonian(3, ψ0, H, ψ0, envs; allocator = alloc)
        alg_l = Lanczos(; tol = 1e-10, maxiter = 10, krylovdim = 12, eager = true)

        val_auto, vec_auto, _ = withenv_config("MPSKIT_KRYLOV_SCRATCH" => "auto") do
            @test MPSKit._default_scratch(Hac) === alloc
            MPSKit.fixedpoint(Hac, ψ0.AC[3], :SR, alg_l, alloc)
        end
        val_off, vec_off, _ = withenv_config("MPSKIT_KRYLOV_SCRATCH" => "off") do
            @test MPSKit._default_scratch(Hac) isa MPSKit.DefaultAllocator
            MPSKit.fixedpoint(Hac, ψ0.AC[3], :SR, alg_l, alloc)
        end
        @test val_auto ≈ val_off atol = 1e-11
        @test abs(dot(vec_auto, vec_off)) ≈ norm(vec_auto) * norm(vec_off) atol = 1e-10
    finally
        MPSKit.Defaults.krylov_scratch[] = old
    end
end

