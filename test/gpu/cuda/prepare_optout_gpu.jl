println("
---------------------------------------
|   GPU prepare=:never peak test      |
---------------------------------------
")

using .TestSetup
using Test
using MPSKit
using TensorKit
using BlockTensorKit
using CUDA
using cuTENSOR
using Adapt
using LinearAlgebra
using Random

function _po_reset_pool_high!()
    cc = CUDA.CUDACore
    pool = cc.default_memory_pool(CUDA.device())
    val = Ref{UInt64}(0)
    cc.cuMemPoolSetAttribute(pool, cc.CU_MEMPOOL_ATTR_USED_MEM_HIGH, val)
end
function _po_get_pool_high()::Int64
    cc = CUDA.CUDACore
    pool = cc.default_memory_pool(CUDA.device())
    val = Ref{UInt64}(0)
    cc.cuMemPoolGetAttribute(pool, cc.CU_MEMPOOL_ATTR_USED_MEM_HIGH, val)
    return Int64(val[])
end
function _po_get_pool_curr()::Int64
    cc = CUDA.CUDACore
    pool = cc.default_memory_pool(CUDA.device())
    val = Ref{UInt64}(0)
    cc.cuMemPoolGetAttribute(pool, cc.CU_MEMPOOL_ATTR_USED_MEM_CURRENT, val)
    return Int64(val[])
end

@testset "GPU AC2 prepare=:never lowers peak vs :always" begin
    P = ℂ^2
    T = ComplexF32
    X = TensorMap(T[0 1; 1 0], P ← P)
    Z = TensorMap(T[1 0; 0 -1], P ← P)
    Sp = TensorMap(T[0 1; 0 0], P ← P)
    Sm = TensorMap(T[0 0; 1 0], P ← P)
    H_cpu = InfiniteMPOHamiltonian(
        PeriodicArray(fill(P, 2)),
        ((i,) => -T(0.5) * X for i in 1:2)...,
        ((i, i + 1) => Sp ⊗ Sm + Sm ⊗ Sp + Z ⊗ Z for i in 1:2)...,
        ((i, i + 2) => T(0.5) * (Sp ⊗ Sm + Sm ⊗ Sp + Z ⊗ Z) for i in 1:2)...,
        ((i, i + 3) => T(0.25) * (Sp ⊗ Sm + Sm ⊗ Sp + Z ⊗ Z) for i in 1:2)...,
    )
    ψ_cpu = InfiniteMPS(randn, T, fill(P, 2), fill(ℂ^128, 2))

    ψ_gpu = Adapt.adapt(CuArray, ψ_cpu)
    H_gpu = Adapt.adapt(CuArray, H_cpu)
    envs_gpu = environments(ψ_gpu, H_gpu, ψ_gpu; krylovdim = 8, maxiter = 10, storage = MPSKit.MemoryStorage())
    ac2_gpu = MPSKit.AC2(ψ_gpu, 1)
    alloc = MPSKit.default_allocator(ψ_gpu, MPSKit.SerialScheduler())

    # Warmup
    H_w1 = MPSKit.AC2_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = :always, allocator = alloc)
    y1 = H_w1(ac2_gpu)
    H_w2 = MPSKit.AC2_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = :never, allocator = alloc)
    y2 = H_w2(ac2_gpu)
    CUDA.synchronize()
    @test norm(Adapt.adapt(Array, y1) - Adapt.adapt(Array, y2)) / max(1f-6, norm(Adapt.adapt(Array, y1))) < 1e-4
    H_w1 = nothing; H_w2 = nothing; y1 = nothing; y2 = nothing

    # Measure :always vs :never
    GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
    base_a = _po_get_pool_curr()
    _po_reset_pool_high!()
    H_always = MPSKit.AC2_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = :always, allocator = alloc)
    CUDA.synchronize()
    peak_always = _po_get_pool_high() - base_a
    live_always = _po_get_pool_curr() - base_a
    @test H_always.AA isa MPSKit.PrecomputedDerivative
    H_always = nothing

    GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
    base_n = _po_get_pool_curr()
    _po_reset_pool_high!()
    H_never = MPSKit.AC2_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = :never, allocator = alloc)
    CUDA.synchronize()
    peak_never = _po_get_pool_high() - base_n
    live_never = _po_get_pool_curr() - base_n
    @test !(H_never.AA isa MPSKit.PrecomputedDerivative)
    @test ismissing(H_never._CA_perm) && ismissing(H_never._AB_perm)
    H_never = nothing

    @info "GPU AC2 prepare peak" peak_always live_always peak_never live_never
    @test peak_never < peak_always
    @test live_never < live_always
end
