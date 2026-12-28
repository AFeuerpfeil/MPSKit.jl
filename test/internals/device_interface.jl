using Test
using MPSKit
using TensorKit
using TensorOperations: DefaultBackend

@testset "Device interface & HostBackend trait" begin
    @testset "No hardcoded MPSKitCUDAExt get_extension in src/" begin
        src_dir = joinpath(pkgdir(MPSKit), "src")
        offenders = String[]
        for (root, _, files) in walkdir(src_dir)
            for f in files
                endswith(f, ".jl") || continue
                path = joinpath(root, f)
                content = read(path, String)
                for (lineno, line) in enumerate(eachline(IOBuffer(content)))
                    if occursin("get_extension(", line) && occursin("MPSKitCUDAExt", line)
                        push!(offenders, "$(relpath(path, src_dir)):$lineno: $(strip(line))")
                    end
                end
            end
        end
        @test isempty(offenders)
    end

    @testset "HostBackend trait queries" begin
        hb = MPSKit.HostBackend()
        @test hb isa MPSKit.AbstractDeviceBackend
        @test MPSKit.device_backend(Vector{Float64}) === hb
        @test MPSKit.device_backend(Matrix{ComplexF64}) === hb
        @test MPSKit.device_backend(zeros(3)) === hb
        @test MPSKit.device_backend(nothing) === hb
        @test !MPSKit.is_device(hb)
        @test !MPSKit.is_device(Vector{Float64})
        @test !MPSKit.is_device(zeros(3))
        @test !MPSKit._is_device_storage(Vector{Float64})

        t = randn(ComplexF64, ℂ^2 ← ℂ^2)
        @test MPSKit.device_backend(t) === hb
        @test MPSKit.device_backend(adjoint(t)) === hb
        @test !MPSKit.is_device(t)
        @test !MPSKit.is_device(adjoint(t))
    end

    @testset "HostBackend no-op hooks" begin
        hb = MPSKit.HostBackend()
        t = randn(ComplexF64, ℂ^2 ← ℂ^2)
        @test MPSKit.device_free!(hb, t) === nothing
        @test MPSKit.device_free!(t) === nothing
        @test MPSKit.device_reclaim_caches!(hb) === nothing
        @test MPSKit.device_reclaim_caches!(hb; include_pinned = true) === nothing
        @test MPSKit.device_reclaim_pool!(hb) === nothing
        @test MPSKit.device_reclaim!(hb) === nothing
        @test MPSKit.device_reclaim!(hb; include_pinned = true) === nothing
        @test MPSKit.device_free_bytes(hb) === nothing
        @test MPSKit.device_free_bytes(Vector{Float64}) === nothing
        @test MPSKit.device_sync!(hb) === nothing
        @test MPSKit.is_capturing(hb) === false
        @test MPSKit.device_cutensor_backend(hb) === DefaultBackend()
        @test MPSKit.device_fp32_to_fp64_ratio(hb) == 1.0

        # HostEnvStorage hooks on HostBackend
        @test MPSKit.device_clear_host_env_caches!(hb, ()) === nothing
        @test MPSKit.device_invalidate_host_env_slot!(hb, (), 1) === nothing
        @test MPSKit.device_trim_host_env_cache!(hb, ()) === nothing
        @test_throws ArgumentError MPSKit.device_set_slot_block!(hb, nothing, (), 1, 1, t)
        @test_throws ArgumentError MPSKit.device_zero_slot_block!(hb, nothing, (), 1, 1, t)

        # MemLog hooks on HostBackend
        @test MPSKit.device_memlog_available(hb) === false
        @test MPSKit.device_memlog_reset_hwm!(hb) === nothing
        @test MPSKit.device_memlog_snapshot(hb) === nothing
        @test MPSKit.device_memlog_clear_oom_snapshot!(hb) === nothing
        @test MPSKit.device_memlog_take_oom_snapshot!(hb, OutOfMemoryError()) === nothing
        @test MPSKit.device_memlog_stage_stats(hb) === nothing
        @test MPSKit.device_memlog_host_breakdown(hb) === nothing
    end

    @testset "Custom AbstractDeviceBackend subtype default hooks" begin
        struct _DummyTestBackend <: MPSKit.AbstractDeviceBackend end
        struct _DummyTestBackend2 <: MPSKit.AbstractDeviceBackend end
        db = _DummyTestBackend()
        @test MPSKit.is_device(db) === true
        # Resource-free, reclaim, sync, and staging-cache mutation hooks must NOT silently no-op
        @test_throws ArgumentError MPSKit.device_free!(db, zeros(2))
        @test_throws ArgumentError MPSKit.device_reclaim_caches!(db)
        @test_throws ArgumentError MPSKit.device_reclaim_pool!(db)
        @test_throws ArgumentError MPSKit.device_reclaim!(db)
        @test_throws ArgumentError MPSKit.device_sync!(db)
        @test_throws ArgumentError MPSKit.device_clear_host_env_caches!(db, ())
        @test_throws ArgumentError MPSKit.device_invalidate_host_env_slot!(db, (), 1)
        @test_throws ArgumentError MPSKit.device_trim_host_env_cache!(db, ())
        # Queries and optional diagnostics keep safe defaults
        @test MPSKit.device_free_bytes(db) === nothing
        @test MPSKit.is_capturing(db) === false
        @test MPSKit.device_is_device_error(db, ErrorException("x")) === false
        @test MPSKit.device_cutensor_backend(db) === DefaultBackend()
        @test MPSKit.device_fp32_to_fp64_ratio(db) == 1.0
        @test MPSKit.device_memlog_available(db) === false
        @test MPSKit.device_memlog_snapshot(db) === nothing

        # Conflicting _register_device_backend! emits warning
        prev = MPSKit.active_device_backend()
        try
            MPSKit._register_device_backend!(MPSKit.HostBackend(); force = true)
            @test (@test_logs MPSKit._register_device_backend!(db)) === db
            @test MPSKit.active_device_backend() === db
            # Re-registering identical backend is silent
            @test (@test_logs MPSKit._register_device_backend!(db)) === db
            # Overwriting with a different device backend warns
            db2 = _DummyTestBackend2()
            @test (@test_logs (:warn, r"Overwriting active device backend") MPSKit._register_device_backend!(db2)) === db2
            @test MPSKit.active_device_backend() === db2
        finally
            MPSKit._register_device_backend!(prev; force = true)
        end
    end
end
