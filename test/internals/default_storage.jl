println("
----------------------------------------
|  Default storage of environments      |
----------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: DiskStorage, MemoryStorage, environment_storage, compact_environments!
using TensorKit

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const SUPPORTED = MPSKit.REFCOUNTED_MMAP
const DEFAULT = SUPPORTED ? DiskStorage : MemoryStorage

@testset "the default storage" begin
    withenv_config("MPSKIT_ENV_STORAGE" => nothing) do
        @test MPSKit.Defaults.environment_storage() isa DEFAULT
        # a new object every time (MemoryStorage is a singleton)
        SUPPORTED && @test MPSKit.Defaults.environment_storage() !== MPSKit.Defaults.environment_storage()
    end
    # the off switch
    withenv_config("MPSKIT_ENV_STORAGE" => "memory") do
        @test MPSKit.Defaults.environment_storage_kind() === :memory
        @test MPSKit.Defaults.environment_storage() isa MemoryStorage
        ψ = FiniteMPS(6, ℂ^2, ℂ^4)
        @test environment_storage(environments(ψ, transverse_field_ising(; L = 6), ψ)) isa MemoryStorage
    end
    withenv_config("MPSKIT_ENV_STORAGE" => "disk") do
        @test MPSKit.Defaults.environment_storage_kind() === :disk
    end
    withenv_config("MPSKIT_ENV_STORAGE" => "bogus") do
        @test_throws ArgumentError MPSKit.Defaults.environment_storage()
    end
    @test_throws ArgumentError MPSKit.Defaults.set_environment_storage!(:bogus)
    # an explicit DiskStorage still errors where unsupported, and is honoured elsewhere
    SUPPORTED || @test_throws ArgumentError DiskStorage()
end

@testset "environments are in the default storage, each with its own" begin
    withenv_config("MPSKIT_ENV_STORAGE" => nothing) do
        L = 6
        H = transverse_field_ising(; L)
        ψ = FiniteMPS(L, ℂ^2, ℂ^4)
        e1 = environments(ψ, H, ψ)
        e2 = environments(ψ, H, ψ)
        @test environment_storage(e1) isa DEFAULT
        SUPPORTED && @test environment_storage(e1) !== environment_storage(e2)
        @test environment_storage(environments(ψ, ψ)) isa DEFAULT

        Hi = transverse_field_ising(; g = 4.0)
        ψi = InfiniteMPS(ℂ^2, ℂ^4)
        ei = environments(ψi, Hi, ψi)
        @test environment_storage(ei) isa DEFAULT
        SUPPORTED && @test environment_storage(environments(ψi, Hi, ψi)) !== environment_storage(ei)
        @test environment_storage(environments(ψi, Hi, ψi; storage = MemoryStorage())) isa MemoryStorage

        sum_envs = environments(ψ, MPSKit.LazySum([H, H]), ψ)
        @test all(e -> environment_storage(e) isa DEFAULT, sum_envs.envs)
        SUPPORTED && @test environment_storage(sum_envs.envs[1]) !== environment_storage(sum_envs.envs[2])

        ϕ = LeftGaugedQP(rand, ψi; momentum = 0.3)
        @test environment_storage(environments(ϕ, Hi)) isa DEFAULT
    end
end

@testset "internal environments stay in memory" begin
    withenv_config("MPSKIT_ENV_STORAGE" => nothing) do
        Hi = transverse_field_ising(; g = 4.0)
        ψ0 = InfiniteMPS(ℂ^2, ℂ^6)
        # all sites at once: VUMPS (default, parallel) and Grassmann with a concurrent scheduler
        ψ, envs, = find_groundstate(ψ0, Hi, VUMPS(; verbosity = 0, maxiter = 5))
        @test environment_storage(envs) isa MemoryStorage
        ψ, envs, = find_groundstate(ψ0, Hi, VUMPS(; verbosity = 0, maxiter = 5, sequential = true))
        @test environment_storage(envs) isa DEFAULT
        @test MPSKit.algorithm_storage(ψ0) isa MemoryStorage
        @test MPSKit.algorithm_storage(FiniteMPS(4, ℂ^2, ℂ^2)) isa DEFAULT
        with_scheduler(MPSKit.DynamicScheduler()) do
            @test MPSKit.grassmann_storage(ψ0) isa MemoryStorage
        end
        with_scheduler(MPSKit.SerialScheduler()) do
            @test MPSKit.grassmann_storage(ψ0) isa DEFAULT
        end

        # finite sweeps that build their own environments go to disk
        L = 6
        H = transverse_field_ising(; L)
        ψf, envsf, = find_groundstate(FiniteMPS(L, ℂ^2, ℂ^4), H, DMRG(; verbosity = 0, maxiter = 3))
        @test environment_storage(envsf) isa DEFAULT

        # expectation values, variances and excitations: no storage that could be inspected, but
        # the quasiparticle boundary environments are explicit memory environments
        ψ, envs, = find_groundstate(ψ0, Hi, VUMPS(; verbosity = 0, tol = 1.0e-10))
        E = expectation_value(ψ, Hi)
        @test E ≈ expectation_value(ψ, Hi, envs)
        @test variance(ψ, Hi) < 1.0e-6
        ϕ = LeftGaugedQP(rand, ψ; momentum = 0.5)
        @test environment_storage(envs) isa MemoryStorage
    end
end

_fast_tests || @testset "default and memory give identical results" begin
    withenv_config("MPSKIT_ENV_STORAGE" => nothing) do
        L = 8
        H = transverse_field_ising(; L)
        ψ0 = FiniteMPS(L, ℂ^2, ℂ^4)
        ψ_d, envs_d, = find_groundstate(copy(ψ0), H, DMRG(; verbosity = 0, maxiter = 10, tol = 1.0e-12))
        ψ_m, envs_m, = find_groundstate(
            copy(ψ0), H, DMRG(; verbosity = 0, maxiter = 10, tol = 1.0e-12),
            environments(ψ0, H, ψ0; storage = MemoryStorage())
        )
        @test environment_storage(envs_d) isa DEFAULT
        @test environment_storage(envs_m) isa MemoryStorage
        @test expectation_value(ψ_d, H) ≈ expectation_value(ψ_m, H) atol = 1.0e-10

        Hi = transverse_field_ising(; g = 4.0)
        ψi = InfiniteMPS(ℂ^2, ℂ^6)
        alg = VUMPS(; verbosity = 0, tol = 1.0e-10, sequential = true, maxiter = 50)
        ψ_d, envs_d, = find_groundstate(ψi, Hi, alg)
        ψ_m, envs_m, = find_groundstate(ψi, Hi, alg, environments(ψi, Hi, ψi; storage = MemoryStorage()))
        @test expectation_value(ψ_d, Hi, envs_d) ≈ expectation_value(ψ_m, Hi, envs_m) atol = 1.0e-9

        # excitations, with the default environments and with memory ones
        E_d, = excitations(Hi, QuasiparticleAnsatz(; tol = 1.0e-8), 0.5, ψ_d, envs_d)
        E_m, = excitations(Hi, QuasiparticleAnsatz(; tol = 1.0e-8), 0.5, ψ_m, envs_m)
        @test E_d ≈ E_m atol = 1.0e-6
    end
end

@testset "small environments do not create scratch files, large ones do" begin
    withenv_config("MPSKIT_ENV_STORAGE" => nothing) do
        SUPPORTED || return
        H = transverse_field_ising(; L = 6)
        ψ = FiniteMPS(6, ℂ^2, ℂ^4)
        m0 = MPSKit.live_mappings()
        envs = environments(ψ, H, ψ)
        compact_environments!(envs)
        @test MPSKit.live_mappings() <= m0
        @test length(environment_storage(envs).buffer) == 0
        # the same with the threshold removed does map
        envs = environments(ψ, H, ψ; storage = DiskStorage())
        compact_environments!(envs; force = true)
        @test length(environment_storage(envs).buffer) > 0
        @test MPSKit.live_mappings() > m0
        # above the threshold, the default maps as well
        envs = environments(ψ, H, ψ; storage = DiskStorage(; threshold = 16))
        compact_environments!(envs)
        @test length(environment_storage(envs).buffer) > 0
    end
end

@testset "mappings are released with the environments" begin
    SUPPORTED || return
    H = transverse_field_ising(; L = 6)
    ψ = FiniteMPS(6, ℂ^2, ℂ^4)
    GC.gc()
    m0 = MPSKit.live_mappings()
    function churn(n)
        for _ in 1:n
            envs = environments(ψ, H, ψ; storage = DiskStorage())
            compact_environments!(envs; force = true)
            envs = environments(ψ, H, ψ) # default: stays on the heap
        end
        return nothing
    end
    churn(5000)
    GC.gc(); GC.gc()
    @test MPSKit.live_mappings() - m0 < 100
end

@testset "an unwritable directory falls back to memory with a warning" begin
    SUPPORTED || return
    file = tempname()
    write(file, "")
    dir = joinpath(file, "scratch") # below a file: cannot be created
    H = transverse_field_ising(; L = 6)
    ψ = FiniteMPS(6, ℂ^2, ℂ^4)
    storage = DiskStorage(; dir, fallback = true, threshold = 0)
    envs = @test_logs (:warn, r"scratch file") match_mode = :any begin
        envs = environments(ψ, H, ψ; storage)
        compact_environments!(envs; force = true)
        envs
    end
    @test length(environment_storage(envs).buffer) == 0
    @test expectation_value(ψ, H, envs) ≈ expectation_value(ψ, H)
    # without the fallback it is an error
    @test_throws Exception begin
        e = environments(ψ, H, ψ; storage = DiskStorage(; dir))
        compact_environments!(e; force = true)
    end

    # constructor failure with sizehint > 0 sets `failed = true`, avoiding retries,
    # and a different failing directory is not masked by maxlog
    dir2 = joinpath(file, "scratch2")
    s_ctor = @test_logs (:warn, r"scratch file") begin
        DiskStorage(; dir = dir2, sizehint = 1024, fallback = true)
    end
    @test s_ctor.failed
    @test length(s_ctor.buffer) == 0
    # no repeated retry or warning on subsequent allocation / compaction / owned_storage
    @test_logs begin
        t = MPSKit.allocate_tensor(s_ctor, tensormaptype(ComplexSpace, 1, 1, Float64), ℂ^2 ← ℂ^2)
        @test t isa TensorMap
        @test !MPSKit.compact!(s_ctor, MPSKit.tensor_slots([t]); force = true)
        envs_owned = environments(ψ, H, ψ; storage = s_ctor)
        @test environment_storage(envs_owned).failed
    end
end

@testset "default_storage checks all operands (BigFloat / mixed types)" begin
    withenv_config("MPSKIT_ENV_STORAGE" => nothing) do
        L = 4
        ψ_f64 = FiniteMPS(L, ℂ^2, ℂ^4)
        ψ_bf = FiniteMPS(randn, BigFloat, L, ℂ^2, ℂ^4)
        H_f64 = transverse_field_ising(Float64; L)
        H_bf = FiniteMPOHamiltonian(fill(ℂ^2, L), (i,) => randn(BigFloat, ℂ^2 ← ℂ^2) for i in 1:L)

        @test MPSKit.default_storage(ψ_f64, H_f64, ψ_f64) isa DEFAULT
        @test MPSKit.default_storage(ψ_f64, H_f64, ψ_bf) isa MemoryStorage
        @test MPSKit.default_storage(ψ_f64, H_bf, ψ_f64) isa MemoryStorage
        @test MPSKit.default_storage(ψ_bf, H_f64, ψ_f64) isa MemoryStorage

        @test environment_storage(environments(ψ_f64, H_f64, ψ_bf)) isa MemoryStorage
        @test environment_storage(environments(ψ_f64, H_bf, ψ_f64)) isa MemoryStorage
        @test environment_storage(environments(ψ_bf, H_f64, ψ_f64)) isa MemoryStorage
        @test environment_storage(environments(ψ_bf, ψ_bf)) isa MemoryStorage
        @test environment_storage(environments(ψ_f64, MPSKit.ProjectionOperator(ψ_bf))) isa MemoryStorage

        # infinite and quasiparticle operands with mixed types
        ψi_f64 = InfiniteMPS(ℂ^2, ℂ^4)
        A_bf = MPSKit.PeriodicArray([randn(BigFloat, ℂ^4 ⊗ ℂ^2 ← ℂ^4)])
        C_bf = MPSKit.PeriodicArray([isomorphism(Vector{BigFloat}, ℂ^4, ℂ^4)])
        ψi_bf = InfiniteMPS{eltype(A_bf), eltype(C_bf)}(A_bf, copy(A_bf), C_bf, copy(A_bf))
        Hi_f64 = transverse_field_ising(Float64; g = 3.0)
        Hi_bf = InfiniteMPOHamiltonian([ℂ^2], (1,) => randn(BigFloat, ℂ^2 ← ℂ^2))
        @test MPSKit.default_storage(ψi_f64, Hi_bf, ψi_f64) isa MemoryStorage
        @test MPSKit.default_storage(ψi_f64, Hi_f64, ψi_bf) isa MemoryStorage

        ϕ_f64 = LeftGaugedQP(rand, ψi_f64; momentum = 0.2)
        @test MPSKit.default_storage(ϕ_f64, Hi_bf, ϕ_f64) isa MemoryStorage
    end
end

_fast_tests || @testset "leading_boundary GradientGrassmann respects scheduler and disk_environments" begin
    SUPPORTED || return
    O = convert(MultilineMPO, classical_ising())
    ψ₀ = convert(MultilineMPS, InfiniteMPS([ℂ^2], [ℂ^4]))
    envs₀ = environments(ψ₀, O, ψ₀; storage = DiskStorage())
    with_scheduler(MPSKit.DynamicScheduler()) do
        _, envs, = leading_boundary(ψ₀, O, GradientGrassmann(; verbosity = 0, maxiter = 3), envs₀)
        @test all(e -> e.storage isa MemoryStorage, parent(envs))
        @test all(e -> e.storage isa DiskStorage, parent(envs₀))
        _, envs_keep, = leading_boundary(
            ψ₀, O, GradientGrassmann(; verbosity = 0, maxiter = 3, disk_environments = true), envs₀
        )
        @test all(e -> e.storage isa DiskStorage, parent(envs_keep))
    end
    with_scheduler(MPSKit.SerialScheduler()) do
        _, envs_serial, = leading_boundary(ψ₀, O, GradientGrassmann(; verbosity = 0, maxiter = 3), envs₀)
        @test all(e -> e.storage isa DiskStorage, parent(envs_serial))
    end
end
