println("
----------------------------------------
|  Environment slot ownership & reuse   |
----------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: MemoryStorage, DiskStorage, HostEnvStorage,
    setslot!, update_slot!, compact!, release_retired!, compact_environments!,
    release_environments!, release_outdated_halves!, has_halves,
    recalculate!, environment_storage, allocate_tensor, tensor_slots, inbuffer,
    TransferMatrix, leftenv, rightenv, issamespace, Multiline
using TensorKit
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

@testset "MemoryStorage CPU setslot!/update_slot! preserve old tensor" begin
    Random.seed!(101)
    V = ℂ^4
    P = ℂ^2
    A = randn(ComplexF64, V ⊗ P ← V)
    g1 = randn(ComplexF64, V ← V)
    g2 = randn(ComplexF64, V ← V)
    g2_copy = copy(g2)
    slots = [g1, g2]

    setslot!(MemoryStorage(), slots, 2, randn(ComplexF64, V ← V))
    @test g2 == g2_copy
    @test slots[2] !== g2

    old2 = slots[2]
    old2_copy = copy(old2)
    T = TransferMatrix(A, A)
    res = update_slot!(MemoryStorage(), slots, 2, flip(T), g1)
    @test old2 == old2_copy
    @test slots[2] === res
    @test res !== old2

    # MPSKIT_ENV_EAGER_FREE opt-out parsing (irrelevant on CPU, controls device MemoryStorage)
    withenv_config("MPSKIT_ENV_EAGER_FREE" => nothing) do
        @test MPSKit._env_eager_free() === true
    end
    withenv_config("MPSKIT_ENV_EAGER_FREE" => "false") do
        @test MPSKit._env_eager_free() === false
    end
    withenv_config("MPSKIT_ENV_EAGER_FREE" => "0") do
        @test MPSKit._env_eager_free() === false
    end
    withenv_config("MPSKIT_ENV_EAGER_FREE" => "true") do
        @test MPSKit._env_eager_free() === true
    end
    withenv_config("MPSKIT_ENV_EAGER_FREE" => "bogus") do
        @test_throws ArgumentError MPSKit._env_eager_free()
    end
end

@testset "DiskStorage release_retired! and mmap safety" begin
    @test release_retired!(MemoryStorage()) === false
    @test release_retired!(HostEnvStorage(MemoryStorage())) === false

    if MPSKit.REFCOUNTED_MMAP
        dir = mktempdir()
        V = ℂ^8
        TT = tensormaptype(ComplexSpace, 1, 1, Float64)
        sp = V ← V
        nbytes = dim(sp) * sizeof(Float64)
        s = DiskStorage(; dir, sizehint = 4 * nbytes + 64)
        ts = [randn!(allocate_tensor(s, TT, sp)) for _ in 1:4]
        kept = ts[1]
        kept_ref = copy(kept)

        # Default compact! retains `retired` for one cycle
        @test compact!(s, tensor_slots(ts[2:4]); force = true)
        @test !isnothing(s.retired)
        h_ret = s.retired.buffer.handle
        @test (@atomic h_ret.refs) > 0

        # Explicit release_retired! clears `storage.retired` while keeping live views valid
        @test release_retired!(s; gc = true) === true
        @test isnothing(s.retired)
        @test release_retired!(s) === false
        @test kept == kept_ref # mmap stays mapped while `kept` is alive

        # compact!(...; release_retired = true) drops retired immediately
        @test compact!(s, tensor_slots(ts[2:4]); force = true, release_retired = true)
        @test isnothing(s.retired)
        @test kept == kept_ref

        # HostEnvStorage forwards release_retired!
        hs = HostEnvStorage(DiskStorage(; dir, sizehint = 4 * nbytes + 64))
        hts = [randn!(allocate_tensor(hs.backing, TT, sp)) for _ in 1:2]
        @test compact!(hs, tensor_slots(hts); force = true)
        @test !isnothing(hs.backing.retired)
        @test release_retired!(hs) === true
        @test isnothing(hs.backing.retired)
    end
end

@testset "FiniteEnvironments release_environments! is idempotent" begin
    L = 6
    H = transverse_field_ising(; L)
    ψ = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^4)
    envs = environments(ψ, H, ψ; storage = MemoryStorage())
    expectation_value(ψ, H, envs)
    @test has_halves(envs)
    @test length(envs.GLs) == L + 1
    @test length(envs.GRs) == L + 1

    release_environments!(envs)
    @test isempty(envs.GLs)
    @test isempty(envs.GRs)
    @test all(isnothing, envs.halves.AC.left)
    @test all(isnothing, envs.halves.AC.right)
    # Safe to call a second time
    release_environments!(envs)
    @test isempty(envs.GLs)
end

@testset "release_outdated_halves! in finite approximate!, linear_solve!, GrassmannMPS.fg" begin
    Random.seed!(102)
    L = 6
    H = transverse_field_ising(Float64; L)
    ψ0 = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^4)
    envs = environments(ψ0, H, ψ0; storage = MemoryStorage())
    ψ, envs, _ = find_groundstate(copy(ψ0), H, DMRG(; maxiter = 2, verbosity = 0), envs)
    @test isfinite(real(expectation_value(ψ, H, envs)))

    # Finite approximate! (DMRG and DMRG2)
    ϕ = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^4)
    envs_a = environments(ϕ, H, ψ; storage = MemoryStorage())
    ϕ1, envs_a, _ = approximate(copy(ϕ), (H, ψ), DMRG(; maxiter = 2, verbosity = 0), envs_a)
    @test isfinite(abs(dot(ϕ1, ϕ1)))
    envs_a2 = environments(ϕ, H, ψ; storage = MemoryStorage())
    ϕ2, envs_a2, _ = approximate(
        copy(ϕ), (H, ψ), DMRG2(; maxiter = 1, verbosity = 0, trunc = truncrank(4)), envs_a2
    )
    @test isfinite(abs(dot(ϕ2, ϕ2)))

    # Finite linear_solve!
    b = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^4)
    x0 = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^4)
    x, _, _ = linear_solve(x0, H, b, DMRGSolve(; maxiter = 1, verbosity = 0); a₀ = 10.0)
    @test isfinite(norm(x))

    # GrassmannMPS.fg on FiniteMPS
    envs_g = environments(ψ0, H, ψ0; storage = MemoryStorage())
    f, g = MPSKit.GrassmannMPS.fg(ψ0, H, envs_g)
    @test isfinite(f) && length(g) == L
end

_fast_tests || @testset "MultilineEnvironments and MultipleEnvironments recalculate!" begin
    Random.seed!(103)
    O = repeat(convert(MultilineMPO, classical_ising()), 2, 1)
    ψ1 = convert(MultilineMPS, InfiniteMPS([ℂ^2], [ℂ^4]))
    ψ1 = Multiline([ψ1[1], ψ1[1]])
    ψ2 = convert(MultilineMPS, InfiniteMPS([ℂ^2], [ℂ^6]))
    ψ2 = Multiline([ψ2[1], ψ2[1]])

    for st in (MemoryStorage(),)
        envs = environments(ψ1, O, ψ1; storage = st)
        recalculate!(envs, ψ2, O, ψ2)
        @test issamespace(envs[1], ψ2[2], O[1], ψ2[1])
        @test issamespace(envs[2], ψ2[3], O[2], ψ2[2])
        recalculate!(envs, ψ1, O, ψ1, MPSKit.Defaults.alg_environments())
        @test issamespace(envs[1], ψ1[2], O[1], ψ1[1])
    end

    Hi = transverse_field_ising(; g = 3.0)
    Hlazy = LazySum([0.5 * Hi, 0.5 * Hi])
    ψi1 = InfiniteMPS([ℂ^2], [ℂ^4])
    ψi2 = InfiniteMPS([ℂ^2], [ℂ^6])
    menvs = environments(ψi1, Hlazy, ψi1; storage = MemoryStorage())
    recalculate!(menvs, ψi2, Hlazy, ψi2)
    @test all(e -> issamespace(e, ψi2, Hi, ψi2), menvs.envs)
    @test expectation_value(ψi2, Hlazy, menvs) ≈ expectation_value(ψi2, Hi) atol = 1.0e-8

    # LazyLincoCache recalculate! (4-arg and 5-arg, including space change)
    Hlc = MPSKit.LinearCombination((Hi, Hi), (0.3, 0.7))
    lcenvs = environments(ψi1, Hlc, ψi1; storage = MemoryStorage())
    @test recalculate!(lcenvs, ψi2, Hlc, ψi2) === lcenvs
    @test all(e -> issamespace(e, ψi2, Hi, ψi2), lcenvs.envs)
    @test expectation_value(ψi2, Hlc, lcenvs) ≈ expectation_value(ψi2, Hi) atol = 1.0e-8
    @test recalculate!(lcenvs, ψi1, Hlc, ψi1, MPSKit.Defaults.alg_environments()) === lcenvs
    @test all(e -> issamespace(e, ψi1, Hi, ψi1), lcenvs.envs)
    @test_throws DimensionMismatch recalculate!(
        lcenvs, ψi1, MPSKit.LinearCombination((Hi,), (1.0,)), ψi1
    )
end

_fast_tests || @testset "VOMPS fresh envs vs supplied envs" begin
    Random.seed!(104)
    O = convert(MultilineMPO, classical_ising())
    ψ0 = convert(MultilineMPS, InfiniteMPS([ℂ^2], [ℂ^4]))
    alg = VOMPS(; maxiter = 3, verbosity = 0)
    ψ_fresh, envs_fresh, _ = leading_boundary(copy(ψ0), O, alg)
    ψ_given, envs_given, _ = leading_boundary(
        copy(ψ0), O, alg, environments(ψ0, O, ψ0, alg.alg_environments; storage = MemoryStorage())
    )
    @test abs(leading_eigenvalue(ψ_fresh, O, envs_fresh)) ≈
        abs(leading_eigenvalue(ψ_given, O, envs_given)) atol = 1.0e-8

    ϕ_fresh, _, _ = approximate(copy(ψ0), (O, ψ0), alg)
    ϕ_given, _, _ = approximate(
        copy(ψ0), (O, ψ0), alg,
        environments(ψ0, O, ψ0, alg.alg_environments; storage = MemoryStorage())
    )
    @test abs(dot(ϕ_fresh, ϕ_given)) ≈ 1.0 atol = 1.0e-6
end

_fast_tests || @testset "time_evolve real->complex promotion releases owned envs only" begin
    Random.seed!(105)
    H = transverse_field_ising(Float64; g = 2.0)
    ψr = InfiniteMPS(randn, Float64, [ℂ^2], [ℂ^4])
    # Caller-supplied envs must NOT be released by timestep/time_evolve
    caller_envs = environments(ψr, H, ψr; storage = MemoryStorage())
    ψc, new_envs, _ = @test_logs (:warn, r"cannot reuse real") match_mode = :any begin
        time_evolve(ψr, H, [0.0, 0.05], TDVP(), caller_envs)
    end
    @test scalartype(ψc) <: Complex
    @test !isempty(caller_envs.GLs)
    @test new_envs !== caller_envs

    # Owned envs (default) still produce valid complex state & envs
    ψc2, new_envs2, _ = @test_logs (:warn, r"cannot reuse real") match_mode = :any begin
        time_evolve(ψr, H, [0.0, 0.05], TDVP())
    end
    @test scalartype(ψc2) <: Complex
    @test abs(dot(ψc, ψc2)) ≈ 1.0 atol = 1.0e-8
end
