println("
----------------------------
|   Config cache & A15     |
----------------------------
")

using Test
using .TestSetup
using MPSKit
using MPSKit: Defaults
using TensorKit
using TensorKit: ℙ
using LinearAlgebra: dot

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

@testset "Public reload_config! and lazy caching" begin
    @static if VERSION >= v"1.11"
        @test Base.ispublic(MPSKit, :reload_config!)
    end
    @test MPSKit.reload_config! === Defaults.reload_config!

    withenv_config(
        "MPSKIT_MEMLOG" => nothing,
        "MPSKIT_DERIVATIVE_BLOCKWISE" => nothing,
        "MPSKIT_TRANSFER_BLOCKWISE" => nothing,
        "MPSKIT_HOST_ENV_DROP_PAGES" => nothing,
        "MPSKIT_KRYLOV_SCRATCH" => nothing,
        "MPSKIT_CPU_BUFFER_TRIM" => nothing,
    ) do
        old_memlog = Defaults.memlog[]
        old_db = Defaults.derivative_blockwise[]
        old_tb = Defaults.transfer_blockwise[]
        old_ks = Defaults.krylov_scratch[]
        old_ct = Defaults.cpu_buffer_trim[]
        try
            Defaults.set_memlog!(false)
            Defaults.set_derivative_blockwise!(:auto)
            Defaults.set_transfer_blockwise!(:auto)
            Defaults.set_krylov_scratch!(:auto)
            Defaults.set_cpu_buffer_trim!(:auto)

            # Populate caches
            @test Defaults.memlog_enabled() === false
            @test Defaults.derivative_blockwise_mode() === :auto
            @test Defaults.transfer_blockwise_mode() === :auto
            @test MPSKit._host_env_drop_pages_mode() === :auto
            @test Defaults.krylov_scratch_mode() === :auto
            @test Defaults.cpu_buffer_trim_mode() === :auto

            # Mutating ENV without reload_config!() keeps cached values
            withenv(
                "MPSKIT_MEMLOG" => "1",
                "MPSKIT_DERIVATIVE_BLOCKWISE" => "off",
                "MPSKIT_TRANSFER_BLOCKWISE" => "always",
                "MPSKIT_HOST_ENV_DROP_PAGES" => "off",
                "MPSKIT_KRYLOV_SCRATCH" => "off",
                "MPSKIT_CPU_BUFFER_TRIM" => "off",
            ) do
                @test Defaults.memlog_enabled() === false
                @test Defaults.derivative_blockwise_mode() === :auto
                @test Defaults.transfer_blockwise_mode() === :auto
                @test MPSKit._host_env_drop_pages_mode() === :auto
                @test Defaults.krylov_scratch_mode() === :auto
                @test Defaults.cpu_buffer_trim_mode() === :auto

                MPSKit.reload_config!()
                @test Defaults.memlog_enabled() === true
                @test Defaults.derivative_blockwise_mode() === :off
                @test Defaults.transfer_blockwise_mode() === :always
                @test MPSKit._host_env_drop_pages_mode() === :off
                @test Defaults.krylov_scratch_mode() === :off
                @test Defaults.cpu_buffer_trim_mode() === :off
            end
            # Still cached after withenv exits until reload_config!() is called
            @test Defaults.memlog_enabled() === true
            MPSKit.reload_config!()
            @test Defaults.memlog_enabled() === false

            # set_*! setters invalidate immediately without reload_config!()
            Defaults.set_memlog!(true)
            @test Defaults.memlog_enabled() === true
            Defaults.set_cpu_buffer_trim!(:off)
            @test Defaults.cpu_buffer_trim_mode() === :off
            Defaults.set_krylov_scratch!(:off)
            @test Defaults.krylov_scratch_mode() === :off
            Defaults.set_transfer_blockwise!(:off)
            @test Defaults.transfer_blockwise_mode() === :off
            Defaults.set_derivative_blockwise!(:off)
            @test Defaults.derivative_blockwise_mode() === :off
        finally
            Defaults.memlog[] = old_memlog
            Defaults.derivative_blockwise[] = old_db
            Defaults.transfer_blockwise[] = old_tb
            Defaults.krylov_scratch[] = old_ks
            Defaults.cpu_buffer_trim[] = old_ct
            MPSKit.reload_config!()
        end
    end
end

@testset "Lazy validation does not throw on reload_config! or poison cache" begin
    withenv("MPSKIT_PREPARE" => "bogus_mode") do
        @test MPSKit.reload_config!() === nothing
        @test_throws ArgumentError Defaults.prepare_mode()
        @test_throws ArgumentError Defaults.prepare_mode()
    end
    MPSKit.reload_config!()
    @test Defaults.prepare_mode() === :auto
end

@testset "Zero allocations on warm cached accessors" begin
    withenv_config("MPSKIT_MEMLOG" => nothing, "MPSKIT_CPU_BUFFER_TRIM" => nothing) do
        old_memlog = Defaults.memlog[]
        Defaults.set_memlog!(false)
        try
            _alloc_check(fn::F) where {F} = (fn(); fn(); @allocated fn())
            for f in (
                    Defaults.memlog_enabled,
                    Defaults.derivative_blockwise_mode,
                    Defaults.derivative_chunk_count,
                    Defaults.derivative_min_bytes,
                    Defaults.derivative_blockwise_vram_frac,
                    Defaults.transfer_blockwise_mode,
                    Defaults.transfer_chunk_count,
                    Defaults.transfer_min_bytes,
                    Defaults.transfer_blockwise_vram_frac,
                    MPSKit._host_env_drop_pages_mode,
                    Defaults.krylov_scratch_mode,
                    Defaults.cpu_buffer_trim_mode,
                    Defaults.prepare_mode,
                    Defaults.tk_cache_trim_mode,
                    Defaults.vumps_tol_schedule_mode,
                    MPSKit._env_eager_free,
                    MPSKit._host_malloc_trim_enabled,
                )
                @test _alloc_check(f) == 0
            end
        finally
            Defaults.set_memlog!(old_memlog)
        end
    end

    # Also verify 0 B when the per-matvec blockwise ENV vars are explicitly set
    withenv_config(
        "MPSKIT_TRANSFER_CHUNKS" => "4",
        "MPSKIT_TRANSFER_MIN_BYTES" => "2048",
        "MPSKIT_TRANSFER_BLOCKWISE_VRAM_FRACTION" => "0.3",
        "MPSKIT_DERIVATIVE_CHUNKS" => "6",
        "MPSKIT_DERIVATIVE_MIN_BYTES" => "4096",
        "MPSKIT_DERIVATIVE_BLOCKWISE_VRAM_FRACTION" => "0.4",
    ) do
        _alloc_check_set(fn::F) where {F} = (fn(); fn(); @allocated fn())
        for (f, expected) in (
                (Defaults.transfer_chunk_count, 4),
                (Defaults.transfer_min_bytes, 2048),
                (Defaults.transfer_blockwise_vram_frac, 0.3),
                (Defaults.derivative_chunk_count, 6),
                (Defaults.derivative_min_bytes, 4096),
                (Defaults.derivative_blockwise_vram_frac, 0.4),
            )
            @test f() == expected
            @test _alloc_check_set(f) == 0
        end
    end

    # `_refresh_config_if_env_changed!()` must also allocate 0 B when hot/SLURM ENV vars are set
    withenv_config(
        "SLURM_MEM_PER_NODE" => "1024",
        "MPSKIT_PREPARE" => "auto",
        "MPSKIT_KRYLOV_SCRATCH" => "auto",
    ) do
        Defaults._refresh_config_if_env_changed!()
        Defaults._refresh_config_if_env_changed!()
        @test (@allocated Defaults._refresh_config_if_env_changed!()) == 0
        @test (@allocated Defaults._hot_env_fingerprint()) == 0
    end
end

_fast_tests || @testset "Thread-safe concurrent reads and reload_config!" begin
    stop = Threads.Atomic{Bool}(false)
    ok = Threads.Atomic{Bool}(true)
    reloader = Threads.@spawn begin
        for _ in 1:200
            MPSKit.reload_config!()
            yield()
        end
        stop[] = true
    end
    readers = [
        Threads.@spawn begin
                try
                    iters = 0
                    while !stop[]
                        _a = Defaults.memlog_enabled()
                        _b = Defaults.derivative_blockwise_mode()
                        _c = Defaults.transfer_blockwise_mode()
                        _d = MPSKit._host_env_drop_pages_mode()
                        _e = Defaults.krylov_scratch_mode()
                        _f = Defaults.cpu_buffer_trim_mode()
                        (_a isa Bool && _b isa Symbol && _c isa Symbol &&
                            _d isa Symbol && _e isa Symbol && _f isa Symbol) || (ok[] = false)
                        iters += 1
                        (iters & 0xff == 0) && yield()
                    end
                catch
                    ok[] = false
                end
            end for _ in 1:4
    ]
    wait(reloader)
    foreach(wait, readers)
    @test ok[]
end

@testset "A15: transfer_min_bytes doc, tryparse warnings, with_verbosity override" begin
    @test Defaults.transfer_min_bytes() == 1 << 20
    doc = string(@doc Defaults.transfer_min_bytes)
    @test occursin("1 MiB", doc)
    @test !occursin("16 MiB", doc)

    # Malformed integer ENV vars warn and fall back to defaults (no bare parse throw)
    withenv_config("MPSKIT_TRANSFER_CHUNKS" => "not_an_int") do
        @test (@test_logs (:warn, r"MPSKIT_TRANSFER_CHUNKS") Defaults.transfer_chunk_count()) ==
            Defaults.transfer_blockwise_chunks[]
    end
    withenv_config("MPSKIT_TRANSFER_CHUNKS" => "0") do
        @test (@test_logs (:warn, r"MPSKIT_TRANSFER_CHUNKS") Defaults.transfer_chunk_count()) ==
            Defaults.transfer_blockwise_chunks[]
    end
    withenv_config("MPSKIT_TRANSFER_MIN_BYTES" => "abc") do
        @test (@test_logs (:warn, r"MPSKIT_TRANSFER_MIN_BYTES") Defaults.transfer_min_bytes()) ==
            Defaults.transfer_blockwise_min_bytes[]
    end
    withenv_config("MPSKIT_TRANSFER_MIN_BYTES" => "-5") do
        @test (@test_logs (:warn, r"MPSKIT_TRANSFER_MIN_BYTES") Defaults.transfer_min_bytes()) ==
            Defaults.transfer_blockwise_min_bytes[]
    end
    withenv_config("MPSKIT_DERIVATIVE_CHUNKS" => "xyz") do
        @test (@test_logs (:warn, r"MPSKIT_DERIVATIVE_CHUNKS") Defaults.derivative_chunk_count()) ==
            Defaults.derivative_blockwise_chunks[]
    end
    withenv_config("MPSKIT_DERIVATIVE_MIN_BYTES" => "-1") do
        @test (@test_logs (:warn, r"MPSKIT_DERIVATIVE_MIN_BYTES") Defaults.derivative_min_bytes()) ==
            Defaults.derivative_blockwise_min_bytes[]
    end

    # with_verbosity task-local override wins over MPSKIT_VERBOSITY (both up and down)
    withenv_config("MPSKIT_VERBOSITY" => "0") do
        @test Defaults._memory_log_verbosity() == 0
        @test MPSKit.with_verbosity(; verbosity = 3) do
            Defaults._memory_log_verbosity()
        end == 3
        @test Defaults._memory_log_verbosity() == 0
    end
    withenv_config("MPSKIT_VERBOSITY" => "3") do
        @test Defaults._memory_log_verbosity() == 3
        @test MPSKit.with_verbosity(; verbosity = 0) do
            Defaults._memory_log_verbosity()
        end == 0
        @test Defaults._memory_log_verbosity() == 3
    end

    # with_verbosity return value, group filtering, Verbosity compat, nesting & exception restore
    @test MPSKit.with_verbosity(; verbosity = 0) do
        42
    end == 42

    old_logger = Base.CoreLogging.current_logger()
    old_has = haskey(task_local_storage(), :mpskit_verbosity)
    old_val = get(task_local_storage(), :mpskit_verbosity, nothing)
    @test_throws ErrorException MPSKit.with_verbosity(; verbosity = 3) do
        error("boom")
    end
    @test Base.CoreLogging.current_logger() === old_logger
    @test haskey(task_local_storage(), :mpskit_verbosity) == old_has
    old_has && @test task_local_storage(:mpskit_verbosity) == old_val

    logs_v1, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Info) do
        MPSKit.with_verbosity(; verbosity = 1) do
            @info "init" _group = :mpskit_initialization
            @info "iter" _group = :mpskit_iteration
            @warn "nonconv" _group = :mpskit_nonconvergence
            @info "other" _group = :other_group
        end
    end
    msgs_v1 = [l.message for l in logs_v1]
    @test !("init" in msgs_v1)
    @test !("iter" in msgs_v1)
    @test "nonconv" in msgs_v1
    @test "other" in msgs_v1

    logs_v3, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Info) do
        MPSKit.with_verbosity(; verbosity = 3) do
            @info "init" _group = :mpskit_initialization
            @info "iter" _group = :mpskit_iteration
            @info "timing" _group = :mpskit_timing
        end
    end
    msgs_v3 = [l.message for l in logs_v3]
    @test "init" in msgs_v3
    @test "iter" in msgs_v3
    @test !("timing" in msgs_v3)

    # Nested with_verbosity intersects outer and inner thresholds
    logs_nest, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Info) do
        MPSKit.with_verbosity(; verbosity = 1) do
            MPSKit.with_verbosity(; verbosity = 3) do
                @info "iter_nested" _group = :mpskit_iteration
                @warn "nonconv_nested" _group = :mpskit_nonconvergence
            end
        end
    end
    msgs_nest = [l.message for l in logs_nest]
    @test !("iter_nested" in msgs_nest)
    @test "nonconv_nested" in msgs_nest
end

@testset "C9: with_config overrides, mode aliases, test hooks & MemLog submodule" begin
    @static if VERSION >= v"1.11"
        @test Base.ispublic(MPSKit, :with_config)
        @test Base.ispublic(MPSKit, :MemLog)
    end
    @test MPSKit.with_config === Defaults.with_config
    @test MPSKit._with_memlog === MPSKit.MemLog._with_memlog
    @test MPSKit._effective_verbosity === MPSKit.MemLog._effective_verbosity
    @test MPSKit._read_proc_status_bytes === MPSKit.MemLog._read_proc_status_bytes

    # with_config task-local overrides, nesting, exception restore & task isolation
    withenv_config(
        "MPSKIT_PREPARE" => nothing,
        "MPSKIT_MEMLOG" => nothing,
        "MPSKIT_VERBOSITY" => nothing,
    ) do
        old_p = Defaults.prepare[]
        old_m = Defaults.memlog[]
        Defaults.set_prepare!(:auto)
        Defaults.set_memlog!(false)
        try
            @test Defaults.prepare_mode() === :auto
            @test Defaults.memlog_enabled() === false
            Defaults.with_config(; prepare = :never, memlog = true, verbosity = 2) do
                @test Defaults.prepare_mode() === :never
                @test Defaults.memlog_enabled() === true
                @test Defaults._memory_log_verbosity() == 2
                @test MPSKit._effective_verbosity() == 2
                # Nested override restores outer scope
                Defaults.with_config(; prepare = :always) do
                    @test Defaults.prepare_mode() === :always
                    @test Defaults.memlog_enabled() === true
                end
                @test Defaults.prepare_mode() === :never
                # Spawned tasks inherit parent override:
                # - On Julia 1.11+, `Base.ScopedValues` propagates automatically across `Threads.@spawn`.
                # - Across Julia 1.10–1.13, `Defaults._spawn_with_config` and `MPSKit.tforeach`/`tmap`/`tmap!`
                #   always propagate overrides to worker tasks.
                @static if isdefined(Base, :ScopedValues)
                    other = fetch(Threads.@spawn Defaults.prepare_mode())
                    @test other === :never
                end
                other_helper = fetch(Defaults._spawn_with_config(() -> Defaults.prepare_mode()))
                @test other_helper === :never
                cfg = Defaults._capture_config()
                @test cfg !== nothing
                @test Defaults._with_inherited_config(() -> Defaults.prepare_mode(), cfg) === :never
                @test Defaults._with_inherited_config(() -> Defaults.prepare_mode())() === :never
            end
            @test Defaults.prepare_mode() === :auto
            @test Defaults.memlog_enabled() === false
            @test Defaults._ACTIVE_CONFIG_OVERRIDES[] == 0

            # Exception restores counter and scope
            @test_throws ErrorException Defaults.with_config(; prepare = :never) do
                @test Defaults.prepare_mode() === :never
                error("boom")
            end
            @test Defaults.prepare_mode() === :auto
            @test Defaults._ACTIVE_CONFIG_OVERRIDES[] == 0

            # Unknown knob rejected
            @test_throws ArgumentError Defaults.with_config(() -> nothing; nonexistent_knob = 1)
            # Compile-time preference knobs rejected
            @test_throws ArgumentError Defaults.with_config(() -> nothing; buffering = false)
            @test_throws ArgumentError Defaults.with_config(() -> nothing; precompile_workload = :off)
        finally
            Defaults.prepare[] = old_p
            Defaults.memlog[] = old_m
            MPSKit.reload_config!()
        end
    end

    # Mode-alias canonicalization emits deprecation warning at most once per (knob, alias)
    @lock Defaults._DEPRECATED_MODE_LOCK empty!(Defaults._DEPRECATED_MODE_WARNED)
    withenv_config("MPSKIT_PREPARE" => "off") do
        @test (@test_logs (:warn, r"Deprecated value :off") Defaults.prepare_mode()) === :never
        MPSKit.reload_config!()
        @test (@test_logs Defaults.prepare_mode()) === :never
    end
    withenv_config("MPSKIT_PREPARE" => "on") do
        @test (@test_logs (:warn, r"Deprecated value :on") Defaults.prepare_mode()) === :always
    end
    withenv_config("MPSKIT_TRANSFER_BLOCKWISE" => "on") do
        @test (@test_logs (:warn, r"Deprecated value :on") Defaults.transfer_blockwise_mode()) === :always
    end
    withenv_config("MPSKIT_DERIVATIVE_BLOCKWISE" => "always") do
        @test (@test_logs (:warn, r"Deprecated value :always") Defaults.derivative_blockwise_mode()) === :on
    end

    # Test-only knob is ignored unless inside _with_test_hooks
    withenv_config("MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES" => "1024") do
        @test MPSKit._transfer_vram_budget_override_bytes() === nothing
        @test Defaults._with_test_hooks() do
            MPSKit._transfer_vram_budget_override_bytes()
        end == Int64(1024)
        @test MPSKit._transfer_vram_budget_override_bytes() === nothing
    end

    # _PREPARE_OOM_HOOK is ignored outside _with_test_hooks and honored inside it
    old_oom_hook = MPSKit._PREPARE_OOM_HOOK[]
    try
        called = Ref(false)
        MPSKit._PREPARE_OOM_HOOK[] = _ -> (called[] = true; throw(OutOfMemoryError()))
        @test MPSKit._prepare_oom_hook() === nothing
        L = 4
        H_fin = transverse_field_ising(; g = 1.5, L)
        ψ_fin = FiniteMPS(L, ℂ^2, ℂ^4)
        envs_fin = environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())
        _ = MPSKit.AC_hamiltonian(2, ψ_fin, H_fin, ψ_fin, envs_fin; prepare = :auto)
        @test !called[]
        Defaults._with_test_hooks() do
            @test MPSKit._prepare_oom_hook() !== nothing
            _ = MPSKit.AC_hamiltonian(2, ψ_fin, H_fin, ψ_fin, envs_fin; prepare = :auto)
        end
        @test called[]
    finally
        MPSKit._PREPARE_OOM_HOOK[] = old_oom_hook
        MPSKit._reset_decision_log!()
    end
end

@testset "Runtime ENV semantics: cold knobs immediate, hot knobs auto-refresh at algorithm entry" begin
    # 1. Cold knobs (hot = false) reflect runtime ENV changes immediately WITHOUT reload_config!()
    old_graph = Defaults.graph_capture[]
    try
        Defaults.set_graph_capture!(false)
        withenv("MPSKIT_ENV_DIR" => nothing, "MPSKIT_CUDA_GRAPH" => nothing, "MPSKIT_ENV_STORAGE" => nothing, "MPSKIT_VERBOSITY" => nothing, "MPSKIT_VUMPS_STAGNATION" => nothing, "MPSKIT_TK_CACHE_TRIM_BYTES" => nothing, "MPSKIT_GPU_FP64_MODE" => nothing, "MPSKIT_CUTENSOR_CACHE_BYTES" => nothing, "MPSKIT_HOST_ENV_REGISTER" => nothing) do
            base_dir = Defaults.envdir()
            @test Defaults.graph_capture_enabled() === false
            @test Defaults._memory_log_verbosity() == 1
            @test MPSKit.resolve_vumps_stagnation(:auto).enabled === true

            custom_dir = joinpath(tempdir(), "mpskit_cold_env_dir_test")
            withenv(
                "MPSKIT_ENV_DIR" => custom_dir,
                "MPSKIT_ENV_STORAGE" => "memory",
                "MPSKIT_CUDA_GRAPH" => "1",
                "MPSKIT_VERBOSITY" => "3",
                "MPSKIT_VUMPS_STAGNATION" => "off",
                "MPSKIT_TK_CACHE_TRIM_BYTES" => "1024",
                "MPSKIT_GPU_FP64_MODE" => "low_fp64",
                "MPSKIT_CUTENSOR_CACHE_BYTES" => "2048",
                "MPSKIT_HOST_ENV_REGISTER" => "off",
            ) do
                @test Defaults.envdir() == custom_dir
                @test MPSKit.default_tmpdir_path() == custom_dir
                @test Defaults.envdir_configured() === true
                @test Defaults.environment_storage_kind() === :memory
                @test Defaults.graph_capture_enabled() === true
                @test Defaults._memory_log_verbosity() == 3
                @test MPSKit.resolve_vumps_stagnation(:auto).enabled === false
                @test Defaults.tk_cache_trim_threshold_bytes() == 1024
                @test Defaults._gpu_fp64_mode() === :low_fp64
                @test Defaults._cutensor_cache_bytes() == 2048
                @test Defaults._host_env_register_mode() === :off

                # Downstream pattern (QSMPS bench_mpskit_gpu_vs_cpu.jl:530-536):
                # delete ENV["MPSKIT_CUDA_GRAPH"], read graph_capture_enabled(), toggle via setter, restore ENV.
                prev_env = get(ENV, "MPSKIT_CUDA_GRAPH", nothing)
                delete!(ENV, "MPSKIT_CUDA_GRAPH")
                @test Defaults.graph_capture_enabled() === false
                Defaults.set_graph_capture!(true)
                @test Defaults.graph_capture_enabled() === true
                Defaults.set_graph_capture!(false)
                ENV["MPSKIT_CUDA_GRAPH"] = prev_env
                @test Defaults.graph_capture_enabled() === true
            end

            # Immediately reverted after withenv without reload_config!()
            @test Defaults.envdir() == base_dir
            @test Defaults.graph_capture_enabled() === false
            @test Defaults._memory_log_verbosity() == 1
            @test MPSKit.resolve_vumps_stagnation(:auto).enabled === true
        end
    finally
        Defaults.set_graph_capture!(old_graph)
        MPSKit.reload_config!()
    end

    # 2. Hot knobs auto-refresh on runtime ENV change at coarse algorithm / environment entries
    withenv_config(
        "MPSKIT_PREPARE" => nothing,
        "MPSKIT_DERIVATIVE_BLOCKWISE" => nothing,
        "MPSKIT_TRANSFER_CHUNKS" => nothing,
        "MPSKIT_DERIVATIVE_MIN_BYTES" => nothing,
    ) do
        old_p = Defaults.prepare[]
        old_db = Defaults.derivative_blockwise[]
        Defaults.set_prepare!(:auto)
        Defaults.set_derivative_blockwise!(:auto)
        try
            L = 4
            H_fin = transverse_field_ising(; g = 1.5, L)
            ψ_fin = FiniteMPS(L, ℂ^2, ℂ^4)
            envs_fin = environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())

            @test Defaults.prepare_mode() === :auto
            withenv("MPSKIT_PREPARE" => "never") do
                # Direct hot read still sees cache before algorithm entry
                @test Defaults.prepare_mode() === :auto
                # Entering find_groundstate automatically refreshes hot ENV cache
                find_groundstate(copy(ψ_fin), H_fin, DMRG(; maxiter = 1, verbosity = 0), envs_fin)
                @test Defaults.prepare_mode() === :never
            end
            # Entering timestep refreshes back to :auto automatically
            timestep(ψ_fin, H_fin, 0.0, 0.05, TDVP(), envs_fin)
            @test Defaults.prepare_mode() === :auto

            # Entering environments refreshes hot ENV cache
            withenv("MPSKIT_DERIVATIVE_BLOCKWISE" => "off") do
                @test Defaults.derivative_blockwise_mode() === :auto
                environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())
                @test Defaults.derivative_blockwise_mode() === :off
            end
            environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())
            @test Defaults.derivative_blockwise_mode() === :auto

            # Hot blockwise numeric knobs stay cached until solve entry / reload_config!()
            @test Defaults.transfer_chunk_count() == 8
            @test Defaults.derivative_min_bytes() == 1 << 20
            withenv("MPSKIT_TRANSFER_CHUNKS" => "3", "MPSKIT_DERIVATIVE_MIN_BYTES" => "4096") do
                @test Defaults.transfer_chunk_count() == 8
                @test Defaults.derivative_min_bytes() == 1 << 20
                environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())
                @test Defaults.transfer_chunk_count() == 3
                @test Defaults.derivative_min_bytes() == 4096
            end
            environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())
            @test Defaults.transfer_chunk_count() == 8
            @test Defaults.derivative_min_bytes() == 1 << 20

            # Entering excitations refreshes hot ENV cache
            @test Defaults.prepare_mode() === :auto
            withenv("MPSKIT_PREPARE" => "always") do
                @test Defaults.prepare_mode() === :auto
                excitations(
                    H_fin, FiniteExcited(; gsalg = DMRG(; maxiter = 1, verbosity = 0)),
                    (ψ_fin,); num = 0,
                )
                @test Defaults.prepare_mode() === :always
            end
            # Entering leading_boundary refreshes hot ENV cache
            O_cl = classical_ising()
            ψ_inf = InfiniteMPS([ℂ^2], [ℂ^2])
            leading_boundary(ψ_inf, O_cl, VUMPS(; maxiter = 1, verbosity = 0))
            @test Defaults.prepare_mode() === :auto
        finally
            Defaults.prepare[] = old_p
            Defaults.derivative_blockwise[] = old_db
            MPSKit.reload_config!()
        end
    end
end

@testset "Every knob in Defaults.KNOBS honors with_config or rejects compile-time knobs" begin
    # Explicit override value + (accessor, expected) check for every runtime knob in Defaults.KNOBS.
    custom_dir = joinpath(tempdir(), "mpskit_with_config_all_knobs")
    knob_checks = Dict{Symbol, Tuple{Any, Function}}(
        :env_dir => (custom_dir, () -> Defaults.envdir() == custom_dir),
        :env_storage => (:memory, () -> Defaults.environment_storage_kind() === :memory),
        :env_eager_free => (false, () -> MPSKit._env_eager_free() === false),
        :host_env_disk => (:on, () -> MPSKit._host_env_disk_default() === true),
        :host_env_drop_pages => (:async, () -> MPSKit._host_env_drop_pages_mode() === :async),
        :host_env_resident_fraction => (0.25, () -> MPSKit._host_env_resident_fraction() == 0.25),
        :host_env_max_pinned_bytes => (65536, () -> Defaults._host_env_max_pinned_bytes_setting() == 65536),
        :host_env_register => (:off, () -> Defaults._host_env_register_mode() === :off),
        :host_env_max_registered_bytes => (Int64(131072), () -> Defaults._host_env_max_registered_bytes_setting() == Int64(131072)),
        :host_env_staging_threads => (3, () -> Defaults._host_env_staging_threads_setting() == 3),
        :krylov_basis_storage => (:disk, () -> Defaults.krylov_basis_storage_mode() === :disk),
        :krylov_basis_ram_fraction => (0.2, () -> Defaults.krylov_basis_ram_fraction() == 0.2),
        :krylov_basis_host_fraction => (0.15, () -> Defaults.krylov_basis_host_fraction() == 0.15),
        :krylov_basis_pool_slots => (4, () -> Defaults.krylov_basis_pool_slots() == 4),
        :device_krylov_basis => (:strided, () -> Defaults.device_krylov_basis_kind() === :strided),
        :strided_basis_chunk_cols => (3, () -> Defaults.strided_basis_chunk_cols() == 3),
        :krylov_scratch => (:off, () -> Defaults.krylov_scratch_mode() === :off),
        :prepare => (:never, () -> Defaults.prepare_mode() === :never),
        :prepare_vram_fraction => (0.125, () -> MPSKit._prepare_vram_fraction() == 0.125),
        :prepare_ram_fraction => (0.125, () -> MPSKit._prepare_ram_fraction() == 0.125),
        :transfer_blockwise => (:always, () -> Defaults.transfer_blockwise_mode() === :always),
        :transfer_chunks => (5, () -> Defaults.transfer_chunk_count() == 5),
        :transfer_min_bytes => (2048, () -> Defaults.transfer_min_bytes() == 2048),
        :transfer_blockwise_vram_fraction => (0.3, () -> Defaults.transfer_blockwise_vram_frac() == 0.3),
        :derivative_blockwise => (:on, () -> Defaults.derivative_blockwise_mode() === :on),
        :derivative_chunks => (6, () -> Defaults.derivative_chunk_count() == 6),
        :derivative_min_bytes => (4096, () -> Defaults.derivative_min_bytes() == 4096),
        :derivative_blockwise_vram_fraction => (0.4, () -> Defaults.derivative_blockwise_vram_frac() == 0.4),
        :cpu_buffer_trim => (:off, () -> Defaults.cpu_buffer_trim_mode() === :off),
        :cpu_buffer_trim_bytes => (4096, () -> MPSKit._cpu_buffer_trim_threshold_bytes() == 4096),
        :cpu_buffer_trim_global_bytes => (Int64(8192), () -> MPSKit._cpu_buffer_global_trim_budget_bytes() == Int64(8192)),
        :cpu_temp_allocator => (:manual, () -> Defaults.cpu_temp_allocator_mode() === :manual),
        :host_malloc_trim => (:off, () -> MPSKit._host_malloc_trim_enabled() === false),
        :host_malloc_trim_growth_bytes => (Int64(8192), () -> MPSKit._host_malloc_trim_growth_bytes() == Int64(8192)),
        :tk_cache_trim => (:off, () -> Defaults.tk_cache_trim_mode() === :off),
        :tk_cache_trim_bytes => (16384, () -> Defaults.tk_cache_trim_threshold_bytes() == 16384),
        :tk_device_cache_trim_bytes => (32768, () -> Defaults.tk_device_cache_trim_threshold_bytes() == 32768),
        :auto_reclaim => (:off, () -> MPSKit._auto_reclaim_mode() === :off),
        :vumps_tol_schedule => (:legacy, () -> Defaults.vumps_tol_schedule_mode() === :legacy),
        :vumps_stagnation => (:off, () -> MPSKit.resolve_vumps_stagnation(:auto).enabled === false),
        :cuda_graph => (true, () -> Defaults.graph_capture_enabled() === true),
        :exact_svd_tol => (1.0e-5, () -> Defaults.exact_svd_tol() == 1.0e-5),
        :gpu_fp64_mode => (:low_fp64, () -> Defaults._gpu_fp64_mode() === :low_fp64),
        :cutensor_cache_bytes => (65536, () -> Defaults._cutensor_cache_bytes() == 65536),
        :verbosity => (4, () -> Defaults._memory_log_verbosity() == 4),
        :memlog => (true, () -> Defaults.memlog_enabled() === true),
        :memlog_host_breakdown => (:all, () -> MPSKit._host_breakdown_mode() === :all),
        :transfer_blockwise_vram_budget_bytes => (
            Int64(99999),
            () -> Defaults._with_test_hooks(() -> MPSKit._transfer_vram_budget_override_bytes() == Int64(99999)),
        ),
    )

    for spec in Defaults.KNOBS
        if !spec.overridable
            @test_throws ArgumentError Defaults.with_config(() -> nothing; (spec.name => false,)...)
        else
            @test haskey(knob_checks, spec.name)
            val, check_fn = knob_checks[spec.name]
            observed = Defaults.with_config(; (spec.name => val,)...) do
                check_fn()
            end
            @test observed
        end
    end
    @test Defaults._ACTIVE_CONFIG_OVERRIDES[] == 0
end

@testset "_RELOAD_HOOKS and host memory limit cache reset" begin
    hook_calls = Ref(0)
    my_hook = () -> (hook_calls[] += 1; nothing)
    try
        Defaults._register_reload_hook!(my_hook)
        # Deduplication by identity
        Defaults._register_reload_hook!(my_hook)
        MPSKit.reload_config!()
        @test hook_calls[] == 1
        MPSKit.reload_config!()
        @test hook_calls[] == 2
    finally
        @lock Defaults._CONFIG_LOCK filter!(h -> h !== my_hook, Defaults._RELOAD_HOOKS)
    end

    # reload_config!() resets allocator's cached host memory limit
    MPSKit._HOST_TRIM_MEM_LIMIT_CACHE[] = Int64(123456789)
    @test MPSKit._HOST_TRIM_MEM_LIMIT_CACHE[] == Int64(123456789)
    MPSKit.reload_config!()
    @test MPSKit._HOST_TRIM_MEM_LIMIT_CACHE[] == Int64(0)

    # _prepare_host_limit_bytes() reflects updated SLURM limit after reload_config!()
    withenv_config("SLURM_MEM_PER_NODE" => "512") do
        @test MPSKit._prepare_host_limit_bytes() <= Int64(512) * Int64(1024)^2
    end
end

@testset "Host prepare-available probe TTL cache & fast skip" begin
    probe_calls = Threads.Atomic{Int}(0)
    old_hook = MPSKit._PREPARE_HOST_PROBE_HOOK[]
    MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> Threads.atomic_add!(probe_calls, 1)
    try
        MPSKit.reload_config!()
        # First call populates cache; subsequent cheap checks within TTL skip OS probe.
        avail0 = MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
        @test probe_calls[] == 1
        if !isnothing(avail0) && avail0 > 1.0e6
            for _ in 1:40
                MPSKit._should_prepare_fast_with_budget(1024.0, 0.5, Vector{ComplexF64}, false)
            end
            @test probe_calls[] == 1

            # Hot-path fast skip must remain 0 B allocated when used as in callers.
            function _hot_budget_step()
                ok, free_f = MPSKit._should_prepare_fast_with_budget(
                    1024.0, 0.5, Vector{ComplexF64}, false
                )
                return ok && !isnothing(free_f)
            end
            _hot_budget_step()
            @test (@allocated _hot_budget_step()) == 0

            # 0.25 boundary (when frac > 0.25): just below 0.25 skips probe; above 0.25 probes.
            MPSKit.reload_config!()
            probe_calls[] = 0
            a_b = MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            @test probe_calls[] == 1
            MPSKit._prepare_host_available_for_budget(0.24 * a_b, 0.5)
            @test probe_calls[] == 1
            MPSKit._prepare_host_available_for_budget(0.26 * a_b, 0.5)
            @test probe_calls[] == 2

            # frac boundary (when frac < 0.25): below frac skips probe; between frac and 0.25 probes.
            MPSKit.reload_config!()
            probe_calls[] = 0
            a_f = MPSKit._prepare_host_available_for_budget(1024.0, 0.1)
            @test probe_calls[] == 1
            MPSKit._prepare_host_available_for_budget(0.09 * a_f, 0.1)
            @test probe_calls[] == 1
            MPSKit._prepare_host_available_for_budget(0.11 * a_f, 0.1)
            @test probe_calls[] == 2

            # Natural reservation exhaustion: repeated moderate reservations deplete cached
            # headroom until the next call forces a refresh.
            MPSKit.reload_config!()
            probe_calls[] = 0
            a_r = MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            @test probe_calls[] == 1
            chunk = 0.2 * a_r
            refreshed = false
            for _ in 1:10
                MPSKit._should_prepare_fast_with_budget(chunk, 0.5, Vector{ComplexF64}, false)
                if probe_calls[] > 1
                    refreshed = true
                    break
                end
            end
            @test refreshed

            # TTL expiry forces a fresh OS probe.
            MPSKit.reload_config!()
            probe_calls[] = 0
            MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            @test probe_calls[] == 1
            sleep(Float64(MPSKit._PREPARE_HOST_AVAIL_TTL_NS) * 1.0e-9 + 0.03)
            MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            @test probe_calls[] == 2

            # reload_config! invalidates the cached probe.
            MPSKit.reload_config!()
            MPSKit._should_prepare_fast_with_budget(1024.0, 0.5, Vector{ComplexF64}, false)
            @test probe_calls[] == 3

            # is_dev = true path must leave host reserved bytes untouched.
            MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] = Int64(12345)
            MPSKit._note_host_prepare_bytes!(4096.0, true)
            @test MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] == Int64(12345)
            MPSKit._should_prepare_fast_with_budget(4096.0, 0.5, Vector{ComplexF64}, true)
            @test MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] == Int64(12345)

            # Int64 overflow saturation: reserved bytes saturate at typemax(Int64) instead of
            # wrapping negative; a negative reserved value forces a refresh and heals to >= 0.
            MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] = typemax(Int64) - Int64(10)
            MPSKit._note_host_prepare_bytes!(100.0, false)
            @test MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] == typemax(Int64)
            MPSKit._note_host_prepare_bytes!(1.0e30, false)
            @test MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] == typemax(Int64)

            MPSKit.reload_config!()
            probe_calls[] = 0
            MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            @test probe_calls[] == 1
            MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] = Int64(-42)
            MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            @test probe_calls[] == 2
            @test MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] >= Int64(0)

            # Probe failure path (`nothing`): starting from a valid snap, hook throwing
            # invalidates the cache and triggers the unknown-memory fallback limit.
            MPSKit.reload_config!()
            a_valid = MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            @test !isnothing(a_valid) && (@atomic :acquire MPSKit._PREPARE_HOST_AVAIL_CACHE.snap).bytes >= Int64(0)
            MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> error("simulated probe failure")
            fail_avail = MPSKit._prepare_host_available_for_budget(0.5 * a_valid, 0.5)
            @test isnothing(fail_avail)
            @test (@atomic :acquire MPSKit._PREPARE_HOST_AVAIL_CACHE.snap).bytes == Int64(-1)
            @test MPSKit._should_prepare_with_free(1024.0, 0.5, fail_avail)
            @test !MPSKit._should_prepare_with_free(
                Float64(MPSKit._UNKNOWN_MEM_PREPARE_LIMIT_BYTES) * 2.0, 0.5, fail_avail
            )
            MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> Threads.atomic_add!(probe_calls, 1)

            # Deterministic concurrency tests via `_PREPARE_HOST_PROBE_HOOK`:
            # (a) A reservation added inside the probe hook survives publication and reduces `eff`.
            MPSKit.reload_config!()
            delta_res = Float64(ceil(Int64, 0.3 * avail0))
            MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> MPSKit._note_host_prepare_bytes!(delta_res, false)
            eff_ret = MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            snap_after = @atomic :acquire MPSKit._PREPARE_HOST_AVAIL_CACHE.snap
            @test MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] == ceil(Int64, delta_res)
            @test eff_ret == Float64(max(Int64(0), snap_after.bytes - ceil(Int64, delta_res)))
            MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> Threads.atomic_add!(probe_calls, 1)
            eff_cached = MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            @test eff_cached == Float64(max(Int64(0), snap_after.bytes - ceil(Int64, delta_res)))

            # (b) While a probe is paused after 0.8*A has been reserved, a concurrent reader
            # asking for 0.24*A must NOT observe a torn (old_snap.bytes, reserved=0) > 0.2*A.
            MPSKit.reload_config!()
            a_conc = MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
            MPSKit._note_host_prepare_bytes!(0.8 * a_conc, false)
            probe_entered = Base.Event()
            probe_release = Base.Event()
            MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> begin
                notify(probe_entered)
                wait(probe_release)
            end
            t_probe = Threads.@spawn MPSKit._prepare_host_available_for_budget(0.24 * a_conc, 0.5)
            wait(probe_entered)
            t_reader = Threads.@spawn MPSKit._prepare_host_available_for_budget(0.24 * a_conc, 0.5)
            sleep(0.05)
            # Reader must be blocked waiting on the in-flight refresh (not returning a torn > 0.2*A).
            @test !istaskdone(t_reader)
            notify(probe_release)
            @test !isnothing(fetch(t_probe))
            @test !isnothing(fetch(t_reader))

            # (c) N concurrent cold callers cause exactly 1 OS probe (single-flight).
            MPSKit.reload_config!()
            probe_calls[] = 0
            sf_entered = Base.Event()
            sf_release = Base.Event()
            MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> begin
                Threads.atomic_add!(probe_calls, 1)
                notify(sf_entered)
                wait(sf_release)
            end
            n_callers = 8
            tasks = [Threads.@spawn MPSKit._prepare_host_available_for_budget(1024.0, 0.5) for _ in 1:n_callers]
            wait(sf_entered)
            sleep(0.05)
            notify(sf_release)
            results = fetch.(tasks)
            @test all(!isnothing, results)
            @test probe_calls[] == 1

            # (d) Concurrent `reload_config!()` with a lowered memory limit while a probe is
            # paused must NOT return the stale pre-reload budget.
            MPSKit.reload_config!()
            probe_calls[] = 0
            gen_entered = Base.Event()
            gen_release = Base.Event()
            old_slurm = get(ENV, "SLURM_MEM_PER_NODE", nothing)
            old_gen_d = Defaults._CONFIG_GENERATION[]
            try
                MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> begin
                    c = Threads.atomic_add!(probe_calls, 1) + 1
                    if c == 1
                        notify(gen_entered)
                        wait(gen_release)
                    end
                end
                t_stale = Threads.@spawn MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
                wait(gen_entered)
                ENV["SLURM_MEM_PER_NODE"] = "64"
                # Bump config generation directly (as reload_config! does before running hooks,
                # since reload_config!'s hook waits on _PREPARE_HOST_AVAIL_LOCK).
                @lock Defaults._CONFIG_LOCK begin
                    Defaults._CONFIG_GENERATION[] += UInt64(1)
                end
                notify(gen_release)
                res_after = fetch(t_stale)
                @test probe_calls[] == 2
                @test !isnothing(res_after)
                @test res_after <= Float64(Int64(64) * Int64(1024)^2)
            finally
                if isnothing(old_slurm)
                    delete!(ENV, "SLURM_MEM_PER_NODE")
                else
                    ENV["SLURM_MEM_PER_NODE"] = old_slurm
                end
                @lock Defaults._CONFIG_LOCK begin
                    Defaults._CONFIG_GENERATION[] = old_gen_d
                end
                MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> Threads.atomic_add!(probe_calls, 1)
                MPSKit.reload_config!()
            end

            # (e) Double generation bump across both retry attempts returns `nothing` after 2 probes.
            MPSKit.reload_config!()
            probe_calls[] = 0
            old_gen_e = Defaults._CONFIG_GENERATION[]
            try
                MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> begin
                    Threads.atomic_add!(probe_calls, 1)
                    @lock Defaults._CONFIG_LOCK begin
                        Defaults._CONFIG_GENERATION[] += UInt64(1)
                    end
                end
                res_double = MPSKit._prepare_host_available_for_budget(1024.0, 0.5)
                @test isnothing(res_double)
                @test probe_calls[] == 2
            finally
                @lock Defaults._CONFIG_LOCK begin
                    Defaults._CONFIG_GENERATION[] = old_gen_e
                end
                MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> Threads.atomic_add!(probe_calls, 1)
                MPSKit.reload_config!()
            end

            # `_should_prepare_with_fast_upper` reuses `free_f` when upper bound misses budget
            # (single probe, not two) and records `ceil(est)` in reserved bytes.
            P = ℂ^2
            h2 = randn(ComplexF64, P ⊗ P ← P ⊗ P)
            h2 = h2 + h2'
            H_fin = FiniteMPOHamiltonian(fill(P, 12), (i, i + 1) => h2 for i in 1:11)
            ψ_fin = FiniteMPS(12, P, ℂ^4)
            envs_fin = environments(ψ_fin, H_fin, ψ_fin)
            H_c = MPSKit.MPO_C_Hamiltonian(leftenv(envs_fin, 2, ψ_fin), rightenv(envs_fin, 1, ψ_fin), MPSKit.DefaultBackend(), MPSKit.DefaultAllocator())
            Defaults.with_config(; prepare_ram_fraction = 0.5) do
                MPSKit.reload_config!()
                probe_calls[] = 0
                # Huge fast_upper forces fast check to fail and fall back to exact estimate of H_c.
                ok_fallback = MPSKit._should_prepare_with_fast_upper(1.0e18, H_c, Vector{ComplexF64}, false)
                @test ok_fallback
                @test probe_calls[] == 1
                est_c = MPSKit._estimated_prepared_env_bytes(H_c)
                @test MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] == ceil(Int64, Float64(est_c))
            end

            # Multi-threaded stress test with concurrent `reload_config!()`.
            MPSKit._PREPARE_HOST_PROBE_HOOK[] = nothing
            stress_errs = Threads.Atomic{Int}(0)
            Threads.@threads for tid in 1:8
                try
                    for iter in 1:25
                        if tid == 1 && iter % 5 == 0
                            MPSKit.reload_config!()
                        else
                            _, free_f = MPSKit._should_prepare_fast_with_budget(
                                4096.0, 0.5, Vector{ComplexF64}, false
                            )
                            if !isnothing(free_f) && free_f < 0.0
                                Threads.atomic_add!(stress_errs, 1)
                            end
                            MPSKit._note_host_prepare_bytes!(1024.0, false)
                        end
                    end
                catch
                    Threads.atomic_add!(stress_errs, 1)
                end
            end
            @test stress_errs[] == 0
            @test MPSKit._PREPARE_HOST_AVAIL_RESERVED_BYTES[] >= Int64(0)

            # End-to-end DMRG2 sweep over L=12 sites: warm up first, then verify probe count
            # is strictly less than the 22 two-site updates in one sweep.
            MPSKit._PREPARE_HOST_PROBE_HOOK[] = () -> Threads.atomic_add!(probe_calls, 1)
            alg = DMRG2(; tol = 1.0e-12, maxiter = 1, miniter = 1, verbosity = 0, trunc = truncrank(8))
            find_groundstate(ψ_fin, H_fin, alg, envs_fin) # warmup
            MPSKit.reload_config!()
            probe_calls[] = 0
            find_groundstate(ψ_fin, H_fin, alg, envs_fin)
            @test 1 <= probe_calls[] < 22
        end
        # Static total memory cache stays populated across calls.
        @test MPSKit._prepare_host_total_bytes() == Int64(Sys.total_memory())
    finally
        MPSKit._PREPARE_HOST_PROBE_HOOK[] = old_hook
        MPSKit._reset_prepare_host_avail_cache!()
    end
end

@testset "Multi-threaded with_config inheritance across schedulers and algorithms" begin
    withenv_config("MPSKIT_PREPARE" => nothing, "MPSKIT_VUMPS_TOL_SCHEDULE" => nothing) do
        old_p = Defaults.prepare[]
        old_v = Defaults.vumps_tol_schedule[]
        Defaults.set_prepare!(:auto)
        Defaults.set_vumps_tol_schedule!(:auto)
        try
            for sched in (
                    MPSKit.SerialScheduler(),
                    MPSKit.DynamicScheduler(),
                    MPSKit.StaticScheduler(),
                    MPSKit.GreedyScheduler(),
                )
                seen_foreach = Vector{Symbol}(undef, 8)
                Defaults.with_config(; prepare = :never, vumps_tol_schedule = :legacy) do
                    MPSKit.tforeach(1:8; scheduler = sched) do i
                        seen_foreach[i] = Defaults.prepare_mode()
                    end
                end
                @test all(==( :never ), seen_foreach)
            end

            seen_map = Defaults.with_config(; prepare = :never) do
                MPSKit.tmap(1:8; scheduler = MPSKit.DynamicScheduler()) do _
                    Defaults.prepare_mode()
                end
            end
            @test all(==( :never ), seen_map)

            seen_map! = Vector{Symbol}(undef, 8)
            Defaults.with_config(; prepare = :always) do
                MPSKit.tmap!(seen_map!, 1:8; scheduler = MPSKit.DynamicScheduler()) do _
                    Defaults.prepare_mode()
                end
            end
            @test all(==( :always ), seen_map!)

            # Concurrent tasks with distinct overrides remain isolated from each other
            t1 = Defaults.with_config(; prepare = :never) do
                Defaults._spawn_with_config(() -> (sleep(0.01); Defaults.prepare_mode()))
            end
            t2 = Defaults.with_config(; prepare = :always) do
                Defaults._spawn_with_config(() -> (sleep(0.01); Defaults.prepare_mode()))
            end
            @test fetch(t1) === :never
            @test fetch(t2) === :always
            @test Defaults.prepare_mode() === :auto

            # End-to-end multi-threaded VUMPS, GradientGrassmann & Infinite TDVP under DynamicScheduler + with_config
            H_inf = repeat(transverse_field_ising(; g = 1.5), 2)
            ψ0 = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^2, 2))
            ψ_tdvp_serial, _ = with_scheduler(MPSKit.SerialScheduler()) do
                Defaults.with_config(; prepare = :never) do
                    timestep(ψ0, H_inf, 0.0, 0.05, TDVP())
                end
            end
            with_scheduler(MPSKit.DynamicScheduler()) do
                Defaults.with_config(; prepare = :never, vumps_tol_schedule = :legacy) do
                    ψ1, envs1, _ = find_groundstate(ψ0, H_inf, VUMPS(; maxiter = 1, verbosity = 0))
                    @test isfinite(real(expectation_value(ψ1, H_inf, envs1)))
                    ψ2, envs2, _ = find_groundstate(ψ1, H_inf, GradientGrassmann(; maxiter = 1, verbosity = 0), envs1)
                    @test isfinite(real(expectation_value(ψ2, H_inf, envs2)))
                    ψ3, envs3 = timestep(ψ0, H_inf, 0.0, 0.05, TDVP())
                    @test isfinite(real(expectation_value(ψ3, H_inf, envs3)))
                    @test abs(dot(ψ3, ψ_tdvp_serial)) ≈ 1 atol = 1.0e-8
                end
            end
            @test Defaults._ACTIVE_CONFIG_OVERRIDES[] == 0
        finally
            Defaults.prepare[] = old_p
            Defaults.vumps_tol_schedule[] = old_v
            MPSKit.reload_config!()
        end
    end
end

@testset "E2: Every MPSKIT_* literal in src/ and ext/ is documented in KnobSpec" begin
    repo_root = something(pkgdir(MPSKit), normpath(joinpath(@__DIR__, "..", "..")))
    documented = Defaults.all_knob_env_vars()
    missing_knobs = String[]
    re = r"\"(MPSKIT_[A-Z0-9_]+)\""
    for sub in ("src", "ext")
        dir = joinpath(repo_root, sub)
        isdir(dir) || continue
        for (root, _, files) in walkdir(dir)
            for f in files
                endswith(f, ".jl") || continue
                path = joinpath(root, f)
                rel = relpath(path, repo_root)
                text = read(path, String)
                for m in eachmatch(re, text)
                    name = m.captures[1]
                    if !(name in documented)
                        push!(missing_knobs, "$rel: $name")
                    end
                end
            end
        end
    end
    @test isempty(missing_knobs)
    isempty(missing_knobs) || @error "Undocumented MPSKIT_* env vars found" missing_knobs

    doc_path = joinpath(repo_root, "docs", "src", "man", "configuration.md")
    @test isfile(doc_path)
    doc_text = read(doc_path, String)
    for k in Defaults.KNOBS
        if k.env !== nothing
            @test occursin(k.env, doc_text)
        elseif k.pref !== nothing
            @test occursin(k.pref, doc_text)
        end
    end
end

@testset "PrecompileTools precompile_workload preference parsing" begin
    @test MPSKit._parse_precompile_workload_mode("full"; warn_once = false) === :full
    @test MPSKit._parse_precompile_workload_mode("FULL"; warn_once = false) === :full
    @test MPSKit._parse_precompile_workload_mode(true; warn_once = false) === :full
    @test MPSKit._parse_precompile_workload_mode("1"; warn_once = false) === :full
    @test MPSKit._parse_precompile_workload_mode("full_trivial"; warn_once = false) === :full_trivial
    @test MPSKit._parse_precompile_workload_mode("FULL_TRIVIAL"; warn_once = false) === :full_trivial
    @test MPSKit._parse_precompile_workload_mode("full-trivial"; warn_once = false) === :full_trivial
    @test MPSKit._parse_precompile_workload_mode(:full_trivial; warn_once = false) === :full_trivial
    @test MPSKit._parse_precompile_workload_mode("lean"; warn_once = false) === :lean
    @test MPSKit._parse_precompile_workload_mode(:lean; warn_once = false) === :lean
    @test MPSKit._parse_precompile_workload_mode("off"; warn_once = false) === :off
    @test MPSKit._parse_precompile_workload_mode(false; warn_once = false) === :off
    @test MPSKit._parse_precompile_workload_mode("false"; warn_once = false) === :off
    @test MPSKit._parse_precompile_workload_mode("0"; warn_once = false) === :off

    old_warned = MPSKit._PRECOMPILE_WORKLOAD_WARNED[]
    MPSKit._PRECOMPILE_WORKLOAD_WARNED[] = false
    try
        @test (@test_logs (:warn, r"precompile_workload") MPSKit._parse_precompile_workload_mode("bogus")) === :lean
        @test (@test_logs MPSKit._parse_precompile_workload_mode("still_bogus")) === :lean
        @test (@test_logs MPSKit._parse_precompile_workload_mode(123)) === :lean
    finally
        MPSKit._PRECOMPILE_WORKLOAD_WARNED[] = old_warned
    end
end

@testset "Concurrent config reads value consistency and generation visibility" begin
    withenv_config(
        "MPSKIT_MEMLOG" => "0",
        "MPSKIT_TRANSFER_BLOCKWISE" => "auto",
        "MPSKIT_PREPARE" => "auto",
    ) do
        old_memlog = Defaults.memlog[]
        old_tb = Defaults.transfer_blockwise[]
        old_p = Defaults.prepare[]
        Defaults.set_memlog!(false)
        Defaults.set_transfer_blockwise!(:auto)
        Defaults.set_prepare!(:auto)
        try
            nworkers = max(4, Threads.nthreads())
            @test all(
                fetch,
                [
                    Threads.@spawn (
                        Defaults.memlog_enabled() === false &&
                        Defaults.transfer_blockwise_mode() === :auto &&
                        Defaults.prepare_mode() === :auto
                    ) for _ in 1:nworkers
                ],
            )

            # Warmed worker tasks observe old values before reload_config!() and
            # immediately observe the bumped generation's new values afterward.
            phase = Threads.Atomic{Int}(0)
            ready_count = Threads.Atomic{Int}(0)
            workers = [
                Threads.@spawn begin
                        seen0 = (
                            Defaults.memlog_enabled() === false &&
                            Defaults.transfer_blockwise_mode() === :auto &&
                            Defaults.prepare_mode() === :auto
                        )
                        Threads.atomic_add!(ready_count, 1)
                        while phase[] == 0
                            yield()
                        end
                        seen1 = (
                            Defaults.memlog_enabled() === true &&
                            Defaults.transfer_blockwise_mode() === :always &&
                            Defaults.prepare_mode() === :never
                        )
                        return seen0 && seen1
                    end for _ in 1:nworkers
            ]
            while ready_count[] < nworkers
                yield()
            end

            withenv(
                "MPSKIT_MEMLOG" => "1",
                "MPSKIT_TRANSFER_BLOCKWISE" => "always",
                "MPSKIT_PREPARE" => "never",
            ) do
                MPSKit.reload_config!()
                phase[] = 1
                @test all(fetch, workers)
            end

            # Concurrent reads across repeated reload_config!() calls preserve exact value consistency.
            MPSKit.reload_config!()
            n_reloads = _fast_tests ? 20 : 200
            stop = Threads.Atomic{Bool}(false)
            consistent = Threads.Atomic{Bool}(true)
            reloader = Threads.@spawn begin
                for _ in 1:n_reloads
                    MPSKit.reload_config!()
                    yield()
                end
                stop[] = true
            end
            readers = [
                Threads.@spawn begin
                        try
                            iters = 0
                            while !stop[]
                                ok = (
                                    Defaults.memlog_enabled() === false &&
                                    Defaults.transfer_blockwise_mode() === :auto &&
                                    Defaults.prepare_mode() === :auto
                                )
                                ok || (consistent[] = false)
                                iters += 1
                                (iters & 0xff == 0) && yield()
                            end
                        catch
                            consistent[] = false
                        end
                    end for _ in 1:nworkers
            ]
            wait(reloader)
            foreach(wait, readers)
            @test consistent[]
        finally
            Defaults.memlog[] = old_memlog
            Defaults.transfer_blockwise[] = old_tb
            Defaults.prepare[] = old_p
            MPSKit.reload_config!()
        end
    end
end
