println("
------------------------------------
|   VUMPS schedule & env delta     |
------------------------------------
")

using .TestSetup
using Test
using MPSKit
using TensorKit
using TensorKit: ℙ
using KrylovKit
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

@testset "Defaults.vumps_tol_schedule & env var validation" begin
    old = MPSKit.Defaults.vumps_tol_schedule[]
    try
        withenv_config("MPSKIT_VUMPS_TOL_SCHEDULE" => nothing) do
            @test MPSKit.Defaults.vumps_tol_schedule[] === :auto
            @test MPSKit.Defaults.vumps_tol_schedule_mode() === :auto
            @test MPSKit.Defaults.set_vumps_tol_schedule!(:legacy) === :legacy
            @test MPSKit.Defaults.vumps_tol_schedule_mode() === :legacy
            @test MPSKit.Defaults.set_vumps_tol_schedule!("AUTO") === :auto
            @test MPSKit.Defaults.vumps_tol_schedule_mode() === :auto
            @test_throws ArgumentError MPSKit.Defaults.set_vumps_tol_schedule!(:bogus)
        end
        withenv_config("MPSKIT_VUMPS_TOL_SCHEDULE" => "legacy") do
            @test MPSKit.Defaults.vumps_tol_schedule_mode() === :legacy
        end
        withenv_config("MPSKIT_VUMPS_TOL_SCHEDULE" => " Auto ") do
            @test MPSKit.Defaults.vumps_tol_schedule_mode() === :auto
        end
        withenv_config("MPSKIT_VUMPS_TOL_SCHEDULE" => "invalid") do
            @test_throws ArgumentError MPSKit.Defaults.vumps_tol_schedule_mode()
        end
    finally
        MPSKit.Defaults.vumps_tol_schedule[] = old
    end
end

@testset "VUMPS tol floor schedule (:auto vs :legacy)" begin
    old = MPSKit.Defaults.vumps_tol_schedule[]
    try
        MPSKit.Defaults.set_vumps_tol_schedule!(:legacy)
        @test MPSKit._vumps_gauge_tol_floor(1.0e-1, ComplexF64) == 0.0
        @test MPSKit._vumps_eigs_tol_floor(1.0e-1, ComplexF64) == 0.0
        @test MPSKit._vumps_envs_tol_floor(1.0e-1, ComplexF64) == 0.0

        MPSKit.Defaults.set_vumps_tol_schedule!(:auto)
        # Coarse transient (g >= 1e-2) avoids extreme over-solving
        @test MPSKit._vumps_gauge_tol_floor(1.0e-1, ComplexF64) == 1.0e-6
        @test MPSKit._vumps_gauge_tol_floor(1.0e-2, ComplexF64) == 1.0e-6
        @test MPSKit._vumps_eigs_tol_floor(1.0e-1, ComplexF64) == 1.0e-4
        @test MPSKit._vumps_eigs_tol_floor(1.0e-2, ComplexF64) == 1.0e-4
        @test MPSKit._vumps_envs_tol_floor(1.0e-1, ComplexF64) == 1.0e-4
        # Tail (g < 1e-2) returns exact legacy behavior (floor == 0.0) for gauge/eigs/envs
        @test MPSKit._vumps_gauge_tol_floor(9.9e-3, ComplexF64) == 0.0
        @test MPSKit._vumps_gauge_tol_floor(1.0e-4, ComplexF64) == 0.0
        @test MPSKit._vumps_gauge_tol_floor(1.0e-12, ComplexF64) == 0.0
        @test MPSKit._vumps_eigs_tol_floor(9.9e-3, ComplexF64) == 0.0
        @test MPSKit._vumps_envs_tol_floor(9.9e-3, ComplexF64) == 0.0
        @test MPSKit._vumps_eigs_tol_floor(1.0e-6, ComplexF64) == 0.0
        @test MPSKit._vumps_envs_tol_floor(1.0e-6, ComplexF64) == 0.0
        # Non-finite / zero safety
        @test MPSKit._vumps_gauge_tol_floor(0.0, ComplexF64) == 0.0
        @test MPSKit._vumps_gauge_tol_floor(NaN, ComplexF64) == 0.0
        @test MPSKit._vumps_eigs_tol_floor(Inf, ComplexF64) == 0.0
        # Float32 respects default_tol_min(Float32)
        f32_min = MPSKit.Defaults.default_tol_min(ComplexF32)
        @test MPSKit._vumps_gauge_tol_floor(1.0f-4, ComplexF32) ≈ f32_min
        @test MPSKit._vumps_gauge_tol_floor(1.0f-1, ComplexF32) ≈ max(f32_min, 1.0e-6)

        # ToleranceSchedule resolved at construction time (no global Defaults reads in step functions)
        MPSKit.Defaults.set_vumps_tol_schedule!(:auto)
        alg_auto = VUMPS(; verbosity = 0)
        alg_leg_kw = VUMPS(; verbosity = 0, tol_schedule = :legacy)
        alg_leg_alias = VUMPS(; verbosity = 0, vumps_tol_schedule = :legacy)
        @test alg_auto isa AcceleratedVUMPS
        @test alg_auto.tol_schedule.enabled === true
        @test alg_auto.tol_schedule.skip_initial_recalculate === true
        @test alg_leg_kw.tol_schedule.enabled === false
        @test alg_leg_kw.tol_schedule.skip_initial_recalculate === false
        @test alg_leg_alias.tol_schedule.enabled === false
        @test_throws ArgumentError VUMPS(; tol_schedule = :auto, vumps_tol_schedule = :bogus)
        @test_throws ArgumentError VUMPS(; tol_schedule = :legacy, vumps_tol_schedule = :auto)

        # Mutating Defaults after construction does not affect an already-constructed algorithm
        MPSKit.Defaults.set_vumps_tol_schedule!(:legacy)
        @test alg_auto.tol_schedule.enabled === true
        @test MPSKit._vumps_eigs_tol_floor(alg_auto, 1.0e-1, ComplexF64) == 1.0e-4
        @test MPSKit._vumps_eigs_tol_floor(alg_leg_kw, 1.0e-1, ComplexF64) == 0.0
        @test MPSKit._vumps_eigs_tol_floor(VUMPS(; preset = :upstream), 1.0e-1, ComplexF64) == 0.0
    finally
        MPSKit.Defaults.vumps_tol_schedule[] = old
    end
end

@testset "InfiniteMPOHamiltonian diagonal delta cyclethrough exactness" begin
    # 4-site unit cell with sparse diagonal Jordan levels (mixed empty, non-empty, identity)
    pspace = U1Space(-1 // 2 => 1, 1 // 2 => 1)
    P = pspace ⊗ pspace
    h2 = zeros(ComplexF64, P ← P)
    for (_, b) in blocks(h2)
        if size(b) == (1, 1)
            b[1, 1] = 0.25
        else
            b[1, 1] = -0.25; b[2, 2] = -0.25; b[1, 2] = 0.5; b[2, 1] = 0.5
        end
    end
    L = 4
    terms = Pair[]
    for y in 1:L
        jv = mod1(y + 1, L)
        push!(terms, (jv > y ? (y, jv) : (jv, y)) => h2)
        push!(terms, (y, y + L) => h2)
        push!(terms, (y, mod1(y + 1, L) + L) => 0.3 * h2)
    end
    H = InfiniteMPOHamiltonian(fill(pspace, L), terms...)
    Random.seed!(2026)
    vs = [U1Space(-1 => 2, 0 => 4, 1 => 2), U1Space(-1 // 2 => 4, 1 // 2 => 4),
          U1Space(-1 => 2, 0 => 4, 1 => 2), U1Space(-1 // 2 => 4, 1 // 2 => 4)]
    ψ = InfiniteMPS(randn, ComplexF64, fill(pspace, L), vs)

    # Compare `_left_cyclethrough_delta!`/`_right_cyclethrough_delta!` against a brute-force second
    # full `left_cyclethrough!`/`right_cyclethrough!` starting from the exact same post-solve
    # boundary tensor `x` (so GMRES tolerance jitter cannot mask a pass-2 discrepancy).
    envs_d = environments(ψ, H, ψ; storage = MPSKit.MemoryStorage())
    vsize = length(first(envs_d.GLs))
    for i in 2:vsize
        g_delta = deepcopy(envs_d.GLs)
        g_full = deepcopy(envs_d.GLs)
        for s in 2:L
            zerovector!(g_delta[s][i])
            zerovector!(g_full[s][i])
        end
        x = copy(g_delta[1][i])
        zerovector!(g_delta[1][i])
        zerovector!(g_full[1][i])
        MPSKit.left_cyclethrough!(i, g_delta, ψ, H, ψ)
        MPSKit.left_cyclethrough!(i, g_full, ψ, H, ψ)
        copy!(g_delta[1][i], x)
        copy!(g_full[1][i], x)
        MPSKit._left_cyclethrough_delta!(i, g_delta, ψ, H, ψ)
        MPSKit.left_cyclethrough!(i, g_full, ψ, H, ψ)
        for s in 2:L
            @test norm(g_delta[s][i] - g_full[s][i]) ≤ 1.0e-12 * max(norm(g_full[s][i]), 1.0)
        end
        # Seed site (s = 1) must never be overwritten by `_left_cyclethrough_delta!`.
        @test norm(g_delta[1][i] - x) == 0.0
    end
    for i in (vsize - 1):-1:1
        g_delta = deepcopy(envs_d.GRs)
        g_full = deepcopy(envs_d.GRs)
        for s in 1:(L - 1)
            zerovector!(g_delta[s][i])
            zerovector!(g_full[s][i])
        end
        x = copy(g_delta[L][i])
        zerovector!(g_delta[L][i])
        zerovector!(g_full[L][i])
        MPSKit.right_cyclethrough!(i, g_delta, ψ, H, ψ)
        MPSKit.right_cyclethrough!(i, g_full, ψ, H, ψ)
        copy!(g_delta[L][i], x)
        copy!(g_full[L][i], x)
        MPSKit._right_cyclethrough_delta!(i, g_delta, ψ, H, ψ)
        MPSKit.right_cyclethrough!(i, g_full, ψ, H, ψ)
        for s in 1:(L - 1)
            @test norm(g_delta[s][i] - g_full[s][i]) ≤ 1.0e-12 * max(norm(g_full[s][i]), 1.0)
        end
        # Seed site (s = L) must never be overwritten by `_right_cyclethrough_delta!`.
        @test norm(g_delta[L][i] - x) == 0.0
    end
end

_fast_tests || @testset "VUMPS :auto vs :legacy agreement & init recalculate skip" begin
    H = force_planar(transverse_field_ising(; g = 4.0))
    ψ0 = repeat(InfiniteMPS(ℙ^2, ℙ^4), 2)
    H2 = repeat(H, 2)
    old = MPSKit.Defaults.vumps_tol_schedule[]
    try
        MPSKit.Defaults.set_vumps_tol_schedule!(:legacy)
        ψ_l, envs_l, info_l = find_groundstate(copy(ψ0), H2, VUMPS(; tol = 1.0e-9, maxiter = 30, verbosity = 0))
        E_l = real(sum(expectation_value(ψ_l, H2, envs_l))) / length(ψ_l)

        MPSKit.Defaults.set_vumps_tol_schedule!(:auto)
        ψ_a, envs_a, info_a = find_groundstate(copy(ψ0), H2, VUMPS(; tol = 1.0e-9, maxiter = 30, verbosity = 0))
        E_a = real(sum(expectation_value(ψ_a, H2, envs_a))) / length(ψ_a)

        @test info_a.converged
        @test info_l.converged
        @test isapprox(E_a, E_l; rtol = 1.0e-10)
    finally
        MPSKit.Defaults.vumps_tol_schedule[] = old
    end
end

_fast_tests || @testset "VUMPS :auto vs :legacy bitwise identity on converged state" begin
    # Use SerialScheduler and reuse the same planar L=2 Ising space already compiled above
    # so CPU thread scheduling cannot introduce non-deterministic rounding.
    with_scheduler(MPSKit.SerialScheduler()) do
        H = force_planar(transverse_field_ising(; g = 4.0))
        H2 = repeat(H, 2)
        Random.seed!(2027)
        ψ0 = repeat(InfiniteMPS(ℙ^2, ℙ^4), 2)
        ψ_mid, _, info_mid = find_groundstate(
            copy(ψ0), H2, VUMPS(; tol = 1.0e-3, maxiter = 50, verbosity = 0)
        )
        ψ_conv, _, info_conv = find_groundstate(
            copy(ψ0), H2, VUMPS(; tol = 1.0e-11, maxiter = 50, verbosity = 0)
        )
        @test info_mid.galerkin < 1.0e-2
        @test info_conv.galerkin < 1.0e-10

        function run_pair(ψ_init; tol = 1.0e-10, miniter = 1, pass_envs = true, static_gauge = false)
            res = Dict{String, Any}()
            for mode in ("legacy", "auto")
                withenv_config("MPSKIT_VUMPS_TOL_SCHEDULE" => mode) do
                    alg_g = static_gauge ? MPSKit.Defaults.alg_gauge(; dynamic_tols = false) :
                        MPSKit.Defaults.alg_gauge()
                    alg = VUMPS(; tol, maxiter = 20, miniter, verbosity = 0, alg_gauge = alg_g)
                    ψ = copy(ψ_init)
                    if pass_envs
                        envs0 = environments(ψ, H2, ψ; storage = MPSKit.MemoryStorage())
                        ψ_out, envs_out, info = find_groundstate(ψ, H2, alg, envs0)
                    else
                        ψ_out, envs_out, info = find_groundstate(ψ, H2, alg)
                    end
                    res[mode] = (ψ_out, expectation_value(ψ_out, H2, envs_out), info)
                end
            end
            return res["legacy"], res["auto"]
        end

        # 1. Converged state (g <= 1e-10) with passed envs: gauge floor clamps to tol_min (1e-14),
        #    eigs/envs floors are 0, delta cyclethrough runs in both modes, and neither skips the
        #    initial recalculate! -> strictly bit-identical (`==`) on E, AC, and C.
        for miniter in (1, 2)
            (ψl, El, il), (ψa, Ea, ia) = run_pair(ψ_conv; miniter, pass_envs = true)
            @test il.numiter == ia.numiter == miniter
            @test Ea == El
            @test all(i -> ψa.AC[i] == ψl.AC[i], eachindex(ψl))
            @test all(i -> ψa.C[i] == ψl.C[i], eachindex(ψl))
        end

        # 2. Tail state (g < 1e-2) with passed envs (both static and default dynamic gauge):
        #    all :auto floors (gauge/eigs/envs) are 0 once g < 1e-2 -> strictly bit-identical.
        for static_gauge in (true, false)
            (ψl, El, il), (ψa, Ea, ia) = run_pair(ψ_mid; pass_envs = true, static_gauge)
            @test il.numiter == ia.numiter
            @test Ea == El
            @test all(i -> ψa.AC[i] == ψl.AC[i], eachindex(ψl))
            @test all(i -> ψa.C[i] == ψl.C[i], eachindex(ψl))
        end

        # 3. Fresh envs (`envs_fresh = true` skips redundant initial `recalculate!` in `:auto`):
        #    agrees to near machine precision (~1e-12..1e-15).
        (ψl, El, _), (ψa, Ea, _) = run_pair(ψ_conv; miniter = 1, pass_envs = false)
        @test isapprox(sum(Ea), sum(El); atol = 1.0e-12)
        @test maximum(i -> norm(ψa.AC[i] - ψl.AC[i]), eachindex(ψl)) ≤ 1.0e-11
        @test maximum(i -> norm(ψa.C[i] - ψl.C[i]), eachindex(ψl)) ≤ 1.0e-11
    end
end

_fast_tests || @testset "VUMPS U(1) XXZ :auto vs :legacy identity from converged state" begin
    with_scheduler(MPSKit.SerialScheduler()) do
        H = heisenberg_XXX(ComplexF64, U1Irrep; spin = 1 // 2)
        H2 = repeat(H, 2)
        pspace = U1Space(-1 // 2 => 1, 1 // 2 => 1)
        vs = [U1Space(-1 => 2, 0 => 4, 1 => 2), U1Space(-1 // 2 => 4, 1 // 2 => 4)]
        Random.seed!(2028)
        ψ0 = InfiniteMPS(randn, ComplexF64, fill(pspace, 2), vs)
        ψ_conv, _, info_conv = find_groundstate(
            copy(ψ0), H2, VUMPS(; tol = 1.0e-10, maxiter = 60, verbosity = 0, tol_schedule = :legacy)
        )
        @test info_conv.galerkin < 1.0e-9

        alg_leg = VUMPS(; tol = 1.0e-10, maxiter = 20, miniter = 2, verbosity = 0, tol_schedule = :legacy)
        alg_auto = VUMPS(; tol = 1.0e-10, maxiter = 20, miniter = 2, verbosity = 0, tol_schedule = :auto)
        envs_l0 = environments(ψ_conv, H2, ψ_conv; storage = MPSKit.MemoryStorage())
        envs_a0 = deepcopy(envs_l0)
        ψ_l, envs_l, info_l = find_groundstate(copy(ψ_conv), H2, alg_leg, envs_l0)
        ψ_a, envs_a, info_a = find_groundstate(copy(ψ_conv), H2, alg_auto, envs_a0)
        E_l = real(sum(expectation_value(ψ_l, H2, envs_l))) / length(ψ_l)
        E_a = real(sum(expectation_value(ψ_a, H2, envs_a))) / length(ψ_a)

        @test info_a.numiter == info_l.numiter
        @test isapprox(E_a, E_l; rtol = 10 * eps(Float64), atol = 10 * eps(Float64))
    end
end
