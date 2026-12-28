println("
----------------------------
|   Config cache & A15     |
----------------------------
")

using Test
using .TestSetup
using MPSKit
using MPSKit: Defaults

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
                    Defaults.transfer_blockwise_mode,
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
                # Spawned task does not inherit parent override
                other = fetch(Threads.@spawn Defaults.prepare_mode())
                @test other === :auto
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
