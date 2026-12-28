println("
----------------------------
|   Config cache & A15     |
----------------------------
")

using Test
using .TestSetup
using MPSKit
using MPSKit: Defaults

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

@testset "Thread-safe concurrent reads and reload_config!" begin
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
