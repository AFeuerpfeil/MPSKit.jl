println("
---------------------------------------
|   MEMLOG (E11) & Tier Logs (E3)     |
---------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: Defaults, MemoryStorage, AC_hamiltonian, C_hamiltonian, fixedpoint
using TensorKit
using KrylovKit
using LinearAlgebra
using Random
using Base.CoreLogging

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _parse_mini_jsonl(path::AbstractString)
    lines = filter(!isempty, readlines(path))
    return lines
end

@testset "Defaults.memlog env parsing & zero-alloc fast path" begin
    old_val = Defaults.memlog[]
    try
        Defaults.set_memlog!(false)
        withenv_config("MPSKIT_MEMLOG" => nothing) do
            @test !Defaults.memlog_enabled()
            @test isnothing(Defaults.memlog_path())
            # Warmup then verify 0-alloc fast path
            Defaults.memlog_enabled()
            MPSKit._with_memlog(() -> 42, :test_phase)
            @test (@allocated Defaults.memlog_enabled()) == 0
            @test (@allocated MPSKit._with_memlog(() -> 42, :test_phase)) == 0
            @test MPSKit._with_memlog(() -> 42, :test_phase) == 42
        end

        for off in ("", "0", "false", "OFF", "no")
            withenv_config("MPSKIT_MEMLOG" => off) do
                @test !Defaults.memlog_enabled()
                @test isnothing(Defaults.memlog_path())
            end
        end

        for on in ("1", "true", "ON", "yes")
            withenv_config("MPSKIT_MEMLOG" => on) do
                @test Defaults.memlog_enabled()
                @test isnothing(Defaults.memlog_path())
            end
        end

        tmp = tempname() * ".jsonl"
        withenv_config("MPSKIT_MEMLOG" => tmp) do
            @test Defaults.memlog_enabled()
            @test Defaults.memlog_path() == tmp
        end
    finally
        Defaults.set_memlog!(old_val)
    end
end

@testset "E11 _with_memlog CPU logging & JSONL output" begin
    tmp = tempname() * ".jsonl"
    try
        withenv_config("MPSKIT_MEMLOG" => tmp) do
            res = @test_logs (:info, "MEMLOG") match_mode = :any begin
                MPSKit._with_memlog(:unit_test; iter = 3, site = 2, is_dev = false) do
                    return sum(randn(64))
                end
            end
            @test isfinite(res)
            lines = _parse_mini_jsonl(tmp)
            @test length(lines) == 1
            l = lines[1]
            @test occursin("\"event\":\"phase_end\"", l)
            @test occursin("\"phase\":\"unit_test\"", l)
            @test occursin("\"iter\":3", l)
            @test occursin("\"site\":2", l)
            @test occursin("\"device\":\"cpu\"", l)
            @test occursin("\"host_rss_bytes\":", l)
            @test occursin("\"host_hwm_bytes\":", l)
            @test occursin("\"live_heap_bytes\":", l)
        end
    finally
        isfile(tmp) && rm(tmp; force = true)
    end
end

_fast_tests || @testset "E11 VUMPS / OptimalExpand / IDMRG / DMRG MEMLOG phases" begin
    Random.seed!(7)
    H_inf = repeat(transverse_field_ising(; g = 1.5), 2)
    ψ_inf = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^4, 2))

    tmp = tempname() * ".jsonl"
    try
        withenv_config("MPSKIT_MEMLOG" => tmp) do
            ψ1, envs1, _ = find_groundstate(ψ_inf, H_inf, VUMPS(; verbosity = 0, maxiter = 2))
            changebonds(ψ1, H_inf, OptimalExpand(; trunc = truncrank(2)), envs1)
            find_groundstate(ψ_inf, H_inf, IDMRG(; verbosity = 0, maxiter = 1))

            H_fin = transverse_field_ising(; g = 1.5, L = 4)
            ψ_fin = FiniteMPS(4, ℂ^2, ℂ^4)
            find_groundstate(ψ_fin, H_fin, DMRG(; verbosity = 0, maxiter = 1))
        end

        blob = read(tmp, String)
        for phase in (
                "\"phase\":\"vumps_env_init\"",
                "\"phase\":\"vumps_ac\"",
                "\"phase\":\"vumps_c\"",
                "\"phase\":\"vumps_gauge\"",
                "\"phase\":\"vumps_env\"",
                "\"phase\":\"recalculate\"",
                "\"phase\":\"expand_optimal\"",
                "\"phase\":\"changebonds_envs\"",
                "\"phase\":\"idmrg_ac\"",
                "\"phase\":\"dmrg_ac\"",
            )
            @test occursin(phase, blob)
        end
    finally
        isfile(tmp) && rm(tmp; force = true)
    end
end

_fast_tests || @testset "E11 vumps_env_init emitted exactly once across init paths" begin
    Random.seed!(13)
    H_inf = repeat(transverse_field_ising(; g = 1.5), 2)
    ψ_inf = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^4, 2))
    alg = VUMPS(; verbosity = 0, maxiter = 1)

    function _count_vumps_env_init(run_fn; schedule::String = "auto")
        tmp = tempname() * ".jsonl"
        try
            withenv_config("MPSKIT_MEMLOG" => tmp, "MPSKIT_VUMPS_TOL_SCHEDULE" => schedule) do
                run_fn()
            end
            return count(
                l -> occursin("\"event\":\"phase_end\"", l) && occursin("\"phase\":\"vumps_env_init\"", l),
                _parse_mini_jsonl(tmp),
            )
        finally
            isfile(tmp) && rm(tmp; force = true)
        end
    end

    # Fresh build under :auto (initial recalculate! skipped) and :legacy (recalculate! also runs)
    @test _count_vumps_env_init(() -> find_groundstate(ψ_inf, H_inf, alg); schedule = "auto") == 1
    @test _count_vumps_env_init(() -> find_groundstate(ψ_inf, H_inf, alg); schedule = "legacy") == 1

    # User-supplied same-space environments
    envs_same = environments(ψ_inf, H_inf, ψ_inf; storage = MemoryStorage())
    @test _count_vumps_env_init(() -> find_groundstate(ψ_inf, H_inf, alg, envs_same); schedule = "auto") == 1

    # User-supplied mismatched-space environments
    ψ_small = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^2, 2))
    envs_mis = environments(ψ_small, H_inf, ψ_small; storage = MemoryStorage())
    @test _count_vumps_env_init(() -> find_groundstate(ψ_inf, H_inf, alg, envs_mis); schedule = "auto") == 1
end

@testset "E2 MEMLOG host_breakdown major-phase & env gating" begin
    # Default (auto): emits host_breakdown only at major phase boundaries (e.g. :recalculate),
    # not on minor phases (:unit_test).
    tmp_auto = tempname() * ".jsonl"
    try
        withenv_config("MPSKIT_MEMLOG" => tmp_auto, "MPSKIT_MEMLOG_HOST_BREAKDOWN" => nothing) do
            MPSKit._with_memlog(() -> 1, :unit_test)
            MPSKit._with_memlog(() -> 2, :recalculate)
        end
        lines = _parse_mini_jsonl(tmp_auto)
        @test length(lines) == 3
        @test count(l -> occursin("\"event\":\"phase_end\"", l), lines) == 2
        @test count(l -> occursin("\"event\":\"host_breakdown\"", l), lines) == 1
        hb_line = only(filter(l -> occursin("\"event\":\"host_breakdown\"", l), lines))
        @test occursin("\"phase\":\"recalculate\"", hb_line)
        @test occursin("\"host_rss_bytes\":", hb_line)
        @test occursin("\"malloc_allocated_bytes\":", hb_line)
    finally
        isfile(tmp_auto) && rm(tmp_auto; force = true)
    end

    # Explicit "0" suppresses host_breakdown everywhere; explicit "1" emits on every phase.
    tmp_off = tempname() * ".jsonl"
    tmp_all = tempname() * ".jsonl"
    try
        withenv_config("MPSKIT_MEMLOG" => tmp_off, "MPSKIT_MEMLOG_HOST_BREAKDOWN" => "0") do
            MPSKit._with_memlog(() -> 1, :recalculate)
        end
        @test length(_parse_mini_jsonl(tmp_off)) == 1

        withenv_config("MPSKIT_MEMLOG" => tmp_all, "MPSKIT_MEMLOG_HOST_BREAKDOWN" => "1") do
            MPSKit._with_memlog(() -> 1, :unit_test)
        end
        lines_all = _parse_mini_jsonl(tmp_all)
        @test length(lines_all) == 2
        @test any(l -> occursin("\"event\":\"host_breakdown\"", l) && occursin("\"phase\":\"unit_test\"", l), lines_all)
    finally
        isfile(tmp_off) && rm(tmp_off; force = true)
        isfile(tmp_all) && rm(tmp_all; force = true)
    end
end

@testset "E3 tier logs respect verbosity and fire once per solve" begin
    Random.seed!(11)
    H_inf = repeat(transverse_field_ising(; g = 1.5), 2)
    ψ_inf = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^4, 2))

    # Verbosity 0 + MEMLOG off -> ZERO tier/memlog messages
    withenv_config("MPSKIT_MEMLOG" => nothing) do
        MPSKit._reset_decision_log!()
        @test_logs min_level = Base.CoreLogging.Info begin
            find_groundstate(ψ_inf, H_inf, VUMPS(; verbosity = 0, maxiter = 2))
        end
    end

    # Verbosity 2 + MEMLOG off -> Krylov basis tier logged ONCE across multiple VUMPS iterations
    withenv_config("MPSKIT_MEMLOG" => nothing) do
        MPSKit._reset_decision_log!()
        logs, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Info) do
            find_groundstate(ψ_inf, H_inf, VUMPS(; verbosity = 2, maxiter = 3))
        end
        tier_logs = filter(r -> r.message == "Krylov basis tier", logs)
        @test length(tier_logs) == 1
        @test tier_logs[1].kwargs[:tier] === :device
        @test tier_logs[1].kwargs[:is_device] === false
    end

    # MEMLOG=1 forces tier logs even at verbosity = 0, and prepare-skip decision fires
    # (Use a long-range NNN Hamiltonian so H.A is non-missing and hits _should_prepare.)
    P_lr = ℂ^2
    X_lr = TensorMap(ComplexF64[0 1; 1 0], P_lr ← P_lr)
    Z_lr = TensorMap(ComplexF64[1 0; 0 -1], P_lr ← P_lr)
    H_lr = repeat(
        InfiniteMPOHamiltonian(
            PeriodicVector([P_lr]), (1,) => 1.5 * X_lr, (1, 2) => -(Z_lr ⊗ Z_lr), (1, 3) => 0.3 * (Z_lr ⊗ Z_lr)
        ), 2
    )
    withenv_config("MPSKIT_MEMLOG" => "1", "MPSKIT_PREPARE_RAM_FRACTION" => "0.0") do
        MPSKit._reset_decision_log!()
        logs, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Info) do
            find_groundstate(ψ_inf, H_lr, VUMPS(; verbosity = 0, maxiter = 2))
        end
        tier_logs = filter(r -> r.message == "Krylov basis tier", logs)
        @test length(tier_logs) == 1
        prep_logs = filter(r -> r.message == "Operator prepare decision", logs)
        @test length(prep_logs) >= 1
        @test any(r -> r.kwargs[:prepared] === false && r.kwargs[:reason] === :budget, prep_logs)
    end
end

@testset "MPSKIT_KRYLOV_BASIS_STORAGE=0 explicit override warning" begin
    # Unset -> silent even when basis exceeds VRAM budget
    withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => nothing) do
        @test Defaults.krylov_basis_storage_mode() === :auto
        @test !MPSKit._maybe_warn_krylov_basis_off_override(10, 400_000_000, 1_000_000_000, 0.35)
    end
    for val in ("0", "off", "false")
        withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => val) do
            # Semantics of 0/off/false unchanged
            @test Defaults.krylov_basis_storage_mode() === :off
            # Fits in VRAM -> no warning
            @test !MPSKit._maybe_warn_krylov_basis_off_override(10, 1_000, 10_000_000_000, 0.35)
            # Exceeds VRAM -> warns once explaining override, OOM risk, and unset/auto
            warned = @test_logs (:warn, r"overrides `:auto`.*may OOM.*unset.*`auto`"s) begin
                MPSKit._maybe_warn_krylov_basis_off_override(
                    10, 400_000_000, 1_000_000_000, 0.35;
                    free_ram_bytes = 20_000_000_000, ram_fraction = 0.5, env_dir_set = true,
                )
            end
            @test warned
        end
    end
end

@testset "fixedpoint on InfiniteMPS + InfiniteMPOHamiltonian (JordanMPO)" begin
    Random.seed!(19)
    P = ℂ^2
    X = TensorMap(ComplexF64[0 1; 1 0], P ← P)
    Z = TensorMap(ComplexF64[1 0; 0 -1], P ← P)
    H = repeat(InfiniteMPOHamiltonian(PeriodicVector([P]), (1,) => 1.5 * X, (1, 2) => -(Z ⊗ Z)), 2)
    ψ = InfiniteMPS(randn, ComplexF64, fill(P, 2), fill(ℂ^6, 2))
    envs = environments(ψ, H, ψ; storage = MemoryStorage())
    Hac = AC_hamiltonian(1, ψ, H, ψ, envs)
    Hc = C_hamiltonian(1, ψ, H, ψ, envs)

    λ_ref, v_ref, _ = fixedpoint(Hac, copy(ψ.AC[1]), :SR, Lanczos())
    for alg in (
            Arnoldi(),
            Defaults.alg_eigsolve(),
            Defaults.alg_eigsolve(; ishermitian = false),
        )
        λ, v, _ = fixedpoint(Hac, copy(ψ.AC[1]), :SR, alg)
        @test real(λ) ≈ real(λ_ref) rtol = 1.0e-5
        @test abs(dot(v, v_ref)) ≈ 1.0 atol = 1.0e-4
    end
    # AdaptiveKrylov cold-starts with small krylovdim_min / iter_min (may not converge to 1e-5)
    for alg in (
            Defaults.alg_eigsolve(; adaptive = true),
            Defaults.alg_eigsolve(; adaptive = true, ishermitian = false),
        )
        λ, v, _ = fixedpoint(Hac, copy(ψ.AC[1]), :SR, alg)
        @test isfinite(real(λ))
        @test norm(v) ≈ 1.0 atol = 1.0e-5
    end

    λc_ref, _, _ = fixedpoint(Hc, copy(ψ.C[1]), :SR, Lanczos())
    for alg in (Arnoldi(), Defaults.alg_eigsolve())
        λc, _, _ = fixedpoint(Hc, copy(ψ.C[1]), :SR, alg)
        @test real(λc) ≈ real(λc_ref) rtol = 1.0e-5
    end
end

@testset "E14 MEMLOG OOM helper fallbacks (CPU)" begin
    @test MPSKit._oom_requested_bytes(ErrorException("boom")) == Int64(-1)
    @test MPSKit._memlog_innermost_callsite(nothing) == ""
    bt = try
        MPSKit._with_verbosity_hint(0) do
            error("boom")
        end
    catch
        catch_backtrace()
    end
    cs = MPSKit._memlog_innermost_callsite(bt)
    @test cs isa String
end

@testset "C6 with_phase / @phase zero-cost fast path & logging" begin
    old_val = Defaults.memlog[]
    try
        Defaults.set_memlog!(false)
        withenv_config("MPSKIT_MEMLOG" => nothing) do
            # Zero-alloc when disabled and metadata expressions are not evaluated
            side_effect = Ref(0)
            f_macro(x) = MPSKit.@phase :c6_test iter=1 site=2 v_bytes=(side_effect[] += 1; 0) (x + 1)
            f_func(x) = MPSKit.with_phase(() -> x + 1, :c6_test; iter = 1, site = 2)
            @test f_macro(41) == 42
            @test side_effect[] == 0
            @test (@allocated f_macro(41)) == 0
            @test f_func(41) == 42
            @test (@allocated f_func(41)) == 0
        end

        tmp = tempname() * ".jsonl"
        try
            withenv_config("MPSKIT_MEMLOG" => tmp) do
                r1 = MPSKit.@phase :c6_macro_phase iter=4 site=3 (10 + 5)
                @test r1 == 15
                r2 = MPSKit.with_phase(() -> 20 + 7, :c6_func_phase; iter = 5, site = 1)
                @test r2 == 27
            end
            lines = _parse_mini_jsonl(tmp)
            @test length(lines) == 2
            @test occursin("\"phase\":\"c6_macro_phase\"", lines[1])
            @test occursin("\"iter\":4", lines[1])
            @test occursin("\"site\":3", lines[1])
            @test occursin("\"phase\":\"c6_func_phase\"", lines[2])
            @test occursin("\"iter\":5", lines[2])
            @test occursin("\"site\":1", lines[2])
        finally
            isfile(tmp) && rm(tmp; force = true)
        end
    finally
        Defaults.set_memlog!(old_val)
    end
end
