println("
-----------------------------------------
|   CUDA reclaim_device_memory! tests   |
-----------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: MemoryStorage, reclaim_device_memory!
using TensorKit
using CUDA, cuTENSOR
using Adapt
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _pool_reserved_bytes()::Int64
    for name in (:MEMPOOL_ATTR_RESERVED_MEM_CURRENT, :CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)
        if isdefined(CUDA, name)
            attr = getfield(CUDA, name)
            pool = CUDA.memory_pool(CUDA.device())
            return Int64(CUDA.attribute(UInt64, pool, attr))
        elseif isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, name)
            attr = getfield(CUDA.CUDACore, name)
            pool = CUDA.memory_pool(CUDA.device())
            return Int64(CUDA.attribute(UInt64, pool, attr))
        end
    end
    return Int64(coalesce(CUDA.used_memory(), 0))
end

@testset "reclaim_device_memory! (CUDA)" begin
    T = ComplexF32
    L = 2
    χ = 96
    Random.seed!(2028)

    P = ℂ^2
    X = TensorMap(T[0 1; 1 0], P ← P)
    Z = TensorMap(T[1 0; 0 -1], P ← P)
    terms = Pair[]
    for i in 1:L
        push!(terms, (i,) => T(0.7) * X)
        for r in 1:10
            push!(terms, (i, i + r) => T(0.65^r) * (Z ⊗ Z))
        end
    end
    H_cpu = changebonds(
        InfiniteMPOHamiltonian(PeriodicVector(fill(P, L)), terms...),
        SvdCut(; trunc = trunctol(; rtol = 1.0e-6)),
    )
    H = adapt(CuArray{T}, H_cpu)
    ψ_cpu = InfiniteMPS(rand, T, fill(P, L), fill(ℂ^χ, L))
    ψ = adapt(CuArray{T}, ψ_cpu)

    # Warmup
    @test reclaim_device_memory!() === nothing

    ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext)
    @test !ext._is_cuda_stream_capturing()

    # Build and hold environments, measure CUDA memory, drop them, then reclaim
    used_before_drop = Ref{Int64}(0)
    reserved_before_drop = Ref{Int64}(0)
    let envs = environments(ψ, H, ψ; storage = MemoryStorage())
        CUDA.synchronize()
        used_before_drop[] = Int64(coalesce(CUDA.used_memory(), 0))
        reserved_before_drop[] = _pool_reserved_bytes()
        @test used_before_drop[] > 0
        # Keep envs alive through measurement
        @test !isempty(envs.GLs)
    end

    @test reclaim_device_memory!(; include_pinned = true, gc = true, clear_host_caches = true) === nothing
    CUDA.synchronize()
    used_after_reclaim = Int64(coalesce(CUDA.used_memory(), 0))
    reserved_after_reclaim = _pool_reserved_bytes()

    @info "reclaim_device_memory! CUDA test" used_before_drop_MiB = used_before_drop[] / 2^20 used_after_reclaim_MiB = used_after_reclaim / 2^20 reserved_before_drop_MiB = reserved_before_drop[] / 2^20 reserved_after_reclaim_MiB = reserved_after_reclaim / 2^20

    @test used_after_reclaim < used_before_drop[] || reserved_after_reclaim < reserved_before_drop[]

    # No-op during active stream capture
    st = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
    a = CUDA.zeros(Float32, 64)
    CUDA.stream!(st) do
        ext._cuda_capture(st, CUDA.STREAM_CAPTURE_MODE_RELAXED) do
            @test ext._is_cuda_stream_capturing()
            @test reclaim_device_memory!() === nothing
            a .+= 1.0f0
        end
    end
    CUDA.synchronize(st)
end
