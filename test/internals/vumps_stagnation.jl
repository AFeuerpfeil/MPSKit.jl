println("
------------------------------------
|  VUMPS stagnation & acceleration |
------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: VUMPSStagnation, resolve_vumps_stagnation,
    ToleranceSchedule, resolve_tolerance_schedule,
    _VUMPSStagnationTracker, _vumps_observe_error!, _vumps_reset_tracker!,
    vumps_lbfgs_memory_bytes
using TensorKit
using TensorKit: ℙ
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

@testset "VUMPSStagnation config & env parsing" begin
    # Default config is enabled (LBFGS-only with m=4, window=5; sequential opt-in)
    cfg = withenv("MPSKIT_VUMPS_STAGNATION" => nothing) do
        resolve_vumps_stagnation(:auto)
    end
    @test cfg.enabled === true
    @test cfg.window == 5
    @test cfg.factor == 0.7
    @test cfg.min_iter == 8
    @test cfg.enable_sequential === false
    @test cfg.enable_lbfgs === true
    @test cfg.lbfgs_m == 4

    withenv("MPSKIT_VUMPS_STAGNATION" => "off") do
        @test resolve_vumps_stagnation(:auto).enabled === false
        @test resolve_vumps_stagnation(nothing).enabled === false
    end
    withenv("MPSKIT_VUMPS_STAGNATION" => "auto") do
        @test resolve_vumps_stagnation(:auto).enabled === true
    end
    withenv("MPSKIT_VUMPS_STAGNATION" => "bogus") do
        @test_throws ArgumentError resolve_vumps_stagnation(:auto)
    end

    @test resolve_vumps_stagnation(:off).enabled === false
    @test resolve_vumps_stagnation(false).enabled === false
    @test resolve_vumps_stagnation(true).enabled === true
    @test_throws ArgumentError resolve_vumps_stagnation(:bogus)
    @test_throws ArgumentError VUMPSStagnation(; window = 0)
    @test_throws ArgumentError VUMPSStagnation(; factor = 0.0)
    @test_throws ArgumentError VUMPSStagnation(; factor = 1.5)
    @test_throws ArgumentError VUMPSStagnation(; lbfgs_m = 0)
    @test_throws ArgumentError VUMPS(; stagnation = :invalid)

    alg_off = VUMPS(; stagnation = :off)
    @test alg_off isa AcceleratedVUMPS
    @test alg_off.stagnation.enabled === false
    alg_custom = VUMPS(; stagnation = VUMPSStagnation(; window = 4, lbfgs_m = 5))
    @test alg_custom isa AcceleratedVUMPS
    @test alg_custom.stagnation.window == 4
    @test alg_custom.stagnation.lbfgs_m == 5

    @test fieldnames(VUMPS) == (
        :tol, :maxiter, :miniter, :verbosity, :alg_gauge,
        :alg_eigsolve, :alg_environments, :finalize, :backend,
    )
    @test VUMPS() isa AcceleratedVUMPS
    @test VUMPS(; tol = 1.0f-6).tol === Float64(1.0f-6)
    @test AcceleratedVUMPS(; tol = 1.0f-6).tol === Float64(1.0f-6)
    @test VUMPS(; preset = :upstream, tol = 1.0f-6).tol === Float64(1.0f-6)
    alg_up = VUMPS(; preset = :upstream, tol = 1.0e-6, maxiter = 15, verbosity = 0)
    @test alg_up isa VUMPS
    alg_pos = VUMPS(
        1.0e-6, 15, 1, 0, MPSKit.Defaults.alg_gauge(), MPSKit.Defaults.alg_eigsolve(),
        MPSKit.Defaults.alg_environments(), MPSKit.Defaults._finalize, MPSKit.Defaults.backend(),
    )
    @test alg_pos isa VUMPS
    @test_throws ArgumentError VUMPS(; preset = :upstream, stagnation = :off)
    @test_throws ArgumentError VUMPS(; preset = :upstream, sequential = true)
    @test_throws ArgumentError VUMPS(; preset = :upstream, tol_schedule = :legacy)
    @test_throws ArgumentError VUMPS(; preset = :upstream, vumps_tol_schedule = :legacy)
    @test_throws ArgumentError VUMPS(; preset = :bogus)

    alg_patched = MPSKit.setproperties(VUMPS(; tol = 1.0e-6, miniter = 2); tol = 1.0e-4, miniter = 3)
    @test alg_patched isa AcceleratedVUMPS
    @test alg_patched.tol == 1.0e-4
    @test alg_patched.miniter == 3
    @test_throws ArgumentError MPSKit.setproperties(VUMPS(; tol = 1.0e-6); maxiter = 2, miniter = 3)

    # Plain upstream VUMPS executes without stagnation escalation
    H_up = force_planar(transverse_field_ising(; g = 4.0))
    ψ_up0 = InfiniteMPS(ℙ^2, ℙ^6)
    ψ_up, envs_up, info_up = find_groundstate(copy(ψ_up0), H_up, alg_up)
    @test info_up.converged
    @test !haskey(info_up, :stagnated)
    @test isfinite(real(expectation_value(ψ_up, H_up, envs_up)))
end

@testset "Tracker detection logic" begin
    cfg = VUMPSStagnation(; window = 3, factor = 0.5, min_iter = 2)

    # Normal geometric convergence never triggers
    tr = _VUMPSStagnationTracker(1.0, :parallel)
    triggered = false
    e = 1.0
    for iter in 1:20
        e *= 0.4
        triggered |= _vumps_observe_error!(tr, cfg, iter, e)
    end
    @test !triggered

    # Stalled plateau triggers after `window` consecutive non-improving iterations past `min_iter`
    tr_stall = _VUMPSStagnationTracker(1.0, :parallel)
    @test !_vumps_observe_error!(tr_stall, cfg, 1, 0.9) # before min_iter
    @test !_vumps_observe_error!(tr_stall, cfg, 2, 0.9) # stall 1
    @test !_vumps_observe_error!(tr_stall, cfg, 3, 0.85) # stall 2
    @test _vumps_observe_error!(tr_stall, cfg, 4, 0.80)  # stall 3 -> trigger

    # Reset clears stall counter and updates stage
    _vumps_reset_tracker!(tr_stall, 0.80, :sequential, 4)
    @test tr_stall.stage === :sequential
    @test tr_stall.stall_count == 0
    @test tr_stall.last_trigger_iter == 4

    # Disabled config never triggers
    cfg_off = VUMPSStagnation(; window = 1, min_iter = 0, enabled = false)
    tr_off = _VUMPSStagnationTracker(1.0, :parallel)
    @test !_vumps_observe_error!(tr_off, cfg_off, 1, 1.0)
    @test !_vumps_observe_error!(tr_off, cfg_off, 2, 1.0)

    # Non-finite errors count as stalls
    tr_nan = _VUMPSStagnationTracker(1.0, :parallel)
    @test !_vumps_observe_error!(tr_nan, cfg, 2, NaN)
    @test !_vumps_observe_error!(tr_nan, cfg, 3, Inf)
    @test _vumps_observe_error!(tr_nan, cfg, 4, NaN)
end

@testset "Converging run is bit-identical with stagnation=:auto vs :off" begin
    Random.seed!(2026)
    H = force_planar(transverse_field_ising(; g = 4.0))
    ψ0 = InfiniteMPS(ℙ^2, ℙ^6)
    envs_off = environments(ψ0, H, ψ0; storage = MPSKit.MemoryStorage())
    envs_auto = deepcopy(envs_off)

    ψ_off, e_off, info_off = find_groundstate(
        copy(ψ0), H, VUMPS(; tol = 1.0e-8, maxiter = 30, verbosity = 0, stagnation = :off), envs_off
    )
    ψ_auto, e_auto, info_auto = find_groundstate(
        copy(ψ0), H, VUMPS(; tol = 1.0e-8, maxiter = 30, verbosity = 0, stagnation = :auto), envs_auto
    )

    @test info_off.converged && info_auto.converged
    @test info_auto.numiter == info_off.numiter
    @test info_auto.galerkin == info_off.galerkin
    @test !haskey(info_auto, :stagnated)
    @test propertynames(info_auto) == propertynames(info_off)
    @test ψ_auto.AL[1] == ψ_off.AL[1]
    @test ψ_auto.C[1] == ψ_off.C[1]
    @test vumps_lbfgs_memory_bytes(ψ_auto) == vumps_lbfgs_memory_bytes(ψ_auto; m = 4)
    @test vumps_lbfgs_memory_bytes(ψ_auto; m = 4) > 0
end

_fast_tests || @testset "Stagnation triggers sequential & LBFGS fallbacks" begin
    # Build a small frustrated 4-site J1-J2 U(1) Heisenberg cylinder (fast on CPU)
    P = U1Space(1 // 2 => 1, -1 // 2 => 1)
    h_ex = zeros(ComplexF64, 2, 2, 2, 2)
    h_ex[1, 1, 1, 1] = 0.25; h_ex[2, 2, 2, 2] = 0.25
    h_ex[1, 2, 1, 2] = -0.25; h_ex[2, 1, 2, 1] = -0.25
    h_ex[1, 2, 2, 1] = 0.5; h_ex[2, 1, 1, 2] = 0.5
    H2 = TensorMap(h_ex, P ⊗ P ← P ⊗ P)
    W = 4
    idx(x, y) = (x - 1) * W + mod1(y, W)
    terms = Pair{Tuple{Int, Int}, typeof(H2)}[]
    for y in 1:W
        i = idx(1, y)
        push!(terms, (i, idx(2, y)) => H2)
        push!(terms, (i, idx(1, y + 1)) => H2)
        push!(terms, (i, idx(2, y + 1)) => 0.5 * H2)
        push!(terms, (i, idx(2, y - 1)) => 0.5 * H2)
    end
    canon = map(terms) do (p, op)
        p[1] > p[2] ? ((p[2], p[1]) => permute(op, ((2, 1), (4, 3)))) : (p => op)
    end
    H = InfiniteMPOHamiltonian(PeriodicArray(fill(P, W)), canon...)
    Random.seed!(42)
    V = [
        isodd(i) ? U1Space(-1 => 4, 0 => 8, 1 => 4) : U1Space(-1 // 2 => 8, 1 // 2 => 8)
        for i in 1:W
    ]
    ψ0 = InfiniteMPS(randn, ComplexF64, fill(P, W), V)
    envs0 = environments(ψ0, H, ψ0; storage = MPSKit.MemoryStorage())

    # 1. Aggressive window forces Stage 1 (sequential) only — verify it actually switched execution
    ψ_par, _, info_par = find_groundstate(
        copy(ψ0), H, VUMPS(; tol = 1.0e-10, maxiter = 8, verbosity = 0, stagnation = :off), deepcopy(envs0)
    )
    stag_seq = VUMPSStagnation(; window = 2, factor = 0.5, min_iter = 2, enable_sequential = true, enable_lbfgs = false)
    ψ_seq, _, info_seq = find_groundstate(
        copy(ψ0), H, VUMPS(; tol = 1.0e-10, maxiter = 8, verbosity = 0, stagnation = stag_seq), deepcopy(envs0)
    )
    @test haskey(info_seq, :stagnated) && info_seq.stagnated === true
    @test info_seq.stagnation_stage === :sequential
    @test info_seq.galerkin != info_par.galerkin
    @test isfinite(real(expectation_value(ψ_seq, H)))

    # 2. Aggressive window forces Stage 2 (GradientGrassmann LBFGS) hand-off
    stag_lbfgs = VUMPSStagnation(; window = 2, factor = 0.5, min_iter = 2, enable_sequential = false, enable_lbfgs = true, lbfgs_m = 4)
    ψ_lb, e_lb, info_lb = find_groundstate(
        copy(ψ0), H, VUMPS(; tol = 1.0e-10, maxiter = 10, verbosity = 0, stagnation = stag_lbfgs), deepcopy(envs0)
    )
    @test haskey(info_lb, :stagnated) && info_lb.stagnated === true
    @test info_lb.stagnation_stage === :lbfgs
    @test haskey(info_lb, :gradientnorm)
    @test haskey(info_lb, :galerkin)
    @test info_lb.vumps_iter + info_lb.lbfgs_iter == info_lb.numiter
    @test isfinite(real(expectation_value(ψ_lb, H, e_lb)))

    # 3. Single-site unit cell skips sequential and escalates directly to LBFGS
    H1 = force_planar(transverse_field_ising(; g = 1.0)) # critical -> slower convergence
    ψ1 = InfiniteMPS(ℙ^2, ℙ^8)
    stag_1 = VUMPSStagnation(; window = 1, factor = 0.1, min_iter = 1, enable_sequential = true, enable_lbfgs = true, lbfgs_m = 4)
    _, _, info_1 = find_groundstate(
        copy(ψ1), H1, VUMPS(; tol = 1.0e-12, maxiter = 8, verbosity = 0, stagnation = stag_1)
    )
    @test haskey(info_1, :stagnated) && info_1.stagnated === true
    @test info_1.stagnation_stage === :lbfgs
end
