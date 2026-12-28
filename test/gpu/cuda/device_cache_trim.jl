println("
-------------------------------------------------
|   CUDA TensorKit device tree-cache trimming   |
-------------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: Defaults, reclaim_device_memory!
using TensorKit
using CUDA, cuTENSOR
using Adapt
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

@testset "TensorKit device tree-cache trim threshold" begin
    old_mode = Defaults.tk_cache_trim[]
    old_dev_bytes = Defaults.tk_device_cache_trim_bytes[]
    try
        @test Defaults.tk_cache_trim_mode() === :auto
        @test Defaults.tk_device_cache_trim_threshold_bytes() == 256 * 1024 * 1024

        TensorKit.empty_globalcaches!()
        V = SU2Space(0 => 2, 1 // 2 => 2, 1 => 1)
        W = V ⊗ V ← V ⊗ V
        p = ((2, 1), (4, 3))
        t_gpu = adapt(CuArray{Float64}, randn(MersenneTwister(314), Float64, W))
        ref_data = Array(braid(t_gpu, p, (1, 2, 3, 4)).data)
        db = TensorKit.cache_bytes(; device_only = true)
        @test db > 0
        ss_cache = only(TensorKit.MemoizationKit.cache_info(TensorKit.sectorstructure)).second
        @test !isempty(ss_cache)

        # At or below threshold: reclaim keeps device tree caches
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => string(db)) do
            reclaim_device_memory!(; gc = false)
            @test TensorKit.cache_bytes(; device_only = true) == db
        end

        # Above threshold with opt-out: reclaim keeps device tree caches
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "off", "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => string(db - 1)) do
            reclaim_device_memory!(; gc = false)
            @test TensorKit.cache_bytes(; device_only = true) == db
        end

        # Above threshold with :auto: reclaim clears device tree caches, preserves host caches
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => string(db - 1)) do
            reclaim_device_memory!(; gc = false)
            @test TensorKit.cache_bytes(; device_only = true) == 0
            @test !isempty(ss_cache)
        end

        # Recompute yields identical result
        @test Array(braid(t_gpu, p, (1, 2, 3, 4)).data) == ref_data
        @test TensorKit.cache_bytes(; device_only = true) == db

        # _maybe_auto_reclaim! respects threshold and MPSKIT_TK_CACHE_TRIM=off
        withenv_config("MPSKIT_AUTO_RECLAIM" => "auto", "MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => string(db)) do
            MPSKit._maybe_auto_reclaim!(t_gpu)
            @test TensorKit.cache_bytes(; device_only = true) == db
        end
        withenv_config("MPSKIT_AUTO_RECLAIM" => "auto", "MPSKIT_TK_CACHE_TRIM" => "off", "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => "0") do
            MPSKit._maybe_auto_reclaim!(t_gpu)
            @test TensorKit.cache_bytes(; device_only = true) == db
        end
        withenv_config("MPSKIT_AUTO_RECLAIM" => "auto", "MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => string(db - 1)) do
            MPSKit._maybe_auto_reclaim!(t_gpu)
            @test TensorKit.cache_bytes(; device_only = true) == 0
        end

        # Explicit clear_host_caches = true clears even when opted out
        @test Array(braid(t_gpu, p, (1, 2, 3, 4)).data) == ref_data
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "off", "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => string(db + 1024)) do
            reclaim_device_memory!(; gc = false, clear_host_caches = true)
            @test TensorKit.cache_bytes(; device_only = true) == 0
        end

        # No-op during active stream capture
        ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        @test !isnothing(ext)
        @test Array(braid(t_gpu, p, (1, 2, 3, 4)).data) == ref_data
        st = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        a = CUDA.zeros(Float32, 64)
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => "0") do
            CUDA.stream!(st) do
                ext._cuda_capture(st, CUDA.STREAM_CAPTURE_MODE_RELAXED) do
                    @test ext._is_cuda_stream_capturing()
                    @test reclaim_device_memory!() === nothing
                    @test MPSKit._maybe_auto_reclaim!(t_gpu) === nothing
                    a .+= 1.0f0
                end
            end
        end
        CUDA.synchronize(st)
        @test TensorKit.cache_bytes(; device_only = true) == db
    finally
        Defaults.tk_cache_trim[] = old_mode
        Defaults.tk_device_cache_trim_bytes[] = old_dev_bytes
        TensorKit.empty_caches!(; device_only = true)
    end
end
