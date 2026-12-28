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

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _po_pool_attr(names::Tuple)
    for mod in (CUDA, isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA)
        for nm in names
            isdefined(mod, nm) && return getfield(mod, nm)
        end
    end
    error("CUDA mempool attribute not found: $names")
end
const _PO_ATTR_HIGH = _po_pool_attr((:MEMPOOL_ATTR_USED_MEM_HIGH, :CU_MEMPOOL_ATTR_USED_MEM_HIGH))
const _PO_ATTR_CURR = _po_pool_attr((:MEMPOOL_ATTR_USED_MEM_CURRENT, :CU_MEMPOOL_ATTR_USED_MEM_CURRENT))

function _po_reset_pool_high!()
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    CUDA.attribute!(pool, _PO_ATTR_HIGH, UInt64(0))
end
function _po_get_pool_high()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    return Int64(CUDA.attribute(UInt64, pool, _PO_ATTR_HIGH))
end
function _po_get_pool_curr()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    return Int64(CUDA.attribute(UInt64, pool, _PO_ATTR_CURR))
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

    # Use CUDA.memory_pool + ensure pool is active (CUDA 6.x returns 0 from
    # raw default_memory_pool until a pool allocation has happened)
    _po_tmp = CUDA.zeros(Float32, 16)
    CUDA.unsafe_free!(_po_tmp)
    CUDA.synchronize()

    # Measure :always vs :never (also measure owned operator tensor bytes directly,
    # and keep op alive until after peak/curr snapshot)
    function _po_op_bytes(op)::Int64
        seen = IdDict{Any, Nothing}()
        total = Ref{Int64}(0)
        function walk(x)
            (x === nothing || x === missing || x isa Number || x isa Symbol || x isa Type) && return
            haskey(seen, x) && return
            seen[x] = nothing
            if x isa AbstractArray{<:Number}
                total[] += Int64(length(x)) * sizeof(eltype(x))
            elseif x isa TensorMap
                walk(x.data)
            elseif x isa AbstractBlockTensorMap
                for b in BlockTensorKit.nonzero_values(x); walk(b); end
            elseif isstructtype(typeof(x)) && !isimmutable(x) || x isa MPSKit.PrecomputedDerivative || x isa MPSKit.JordanMPO_AC2_Hamiltonian
                for fn in fieldnames(typeof(x)); walk(getfield(x, fn)); end
            end
        end
        walk(op)
        return total[]
    end
    GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
    base_a = _po_get_pool_curr()
    _po_reset_pool_high!()
    H_always = MPSKit.AC2_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = :always, allocator = alloc)
    CUDA.synchronize()
    peak_always = _po_get_pool_high() - base_a
    live_always = _po_get_pool_curr() - base_a
    bytes_always = _po_op_bytes(H_always)
    @test H_always.AA isa MPSKit.PrecomputedDerivative
    H_always = nothing

    GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
    base_n = _po_get_pool_curr()
    _po_reset_pool_high!()
    H_never = MPSKit.AC2_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = :never, allocator = alloc)
    CUDA.synchronize()
    peak_never = _po_get_pool_high() - base_n
    live_never = _po_get_pool_curr() - base_n
    bytes_never = _po_op_bytes(H_never)
    @test !(H_never.AA isa MPSKit.PrecomputedDerivative)
    @test ismissing(H_never._CA_perm) && ismissing(H_never._AB_perm)
    H_never = nothing

    @info "GPU AC2 prepare peak" base_a peak_always live_always bytes_always base_n peak_never live_never bytes_never
    @test peak_never < peak_always
    @test live_never < live_always
    @test bytes_never < bytes_always
end
