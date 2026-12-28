using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using TensorKit
using TensorOperations
using BlockTensorKit
using BlockTensorKit: nonzero_values
using VectorInterface
using MPSKit
using MPSKit: HostEnvStorage, MemoryStorage, DiskStorage, compact_environments!, inbuffer

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const CuVecF32 = CuVector{Float32, CUDA.DeviceMemory}
const CuVecCF32 = CuVector{ComplexF32, CUDA.DeviceMemory}

_blocks(t::TensorMap) = (t,)
_blocks(t::AbstractBlockTensorMap) = collect(nonzero_values(t))

function _make_nnn_ham_cpu(rng, L, P, ::Type{T}) where {T}
    pairs_nnn = [(i, i + 1) for i in 1:(L - 1)] ∪ [(i, i + 2) for i in 1:(L - 2)]
    h2 = randn(rng, T, P ⊗ P ← P ⊗ P)
    h2 = (h2 + h2') / T(2)
    return FiniteMPOHamiltonian(fill(P, L), p => h2 for p in pairs_nnn)
end

function _make_random_mpo_cpu(rng, L, P, D_mpo, ::Type{T}) where {T}
    V1 = P isa ComplexSpace ? ℂ^1 : U1Space(0 => 1)
    Vs = [i == 1 || i == L + 1 ? V1 : D_mpo for i in 1:(L + 1)]
    Ws = [randn(rng, T, Vs[i] ⊗ P ← P ⊗ Vs[i + 1]) * T(0.25) for i in 1:L]
    return FiniteMPO(Ws)
end

@testset "CUDA HostEnvStorage" begin
    CUDA.allowscalar(false)
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)


    @testset "External caller GPU tensor intact across setslot! evictions (Fix 4)" begin
        L = 8
        rng = MersenneTwister(404)
        O_gpu = adapt(CuVecF32, _make_random_mpo_cpu(rng, L, ℂ^2, ℂ^3, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, ℂ^2, ℂ^6))
        envs = environments(ψ_gpu, O_gpu, ψ_gpu; storage = HostEnvStorage())
        for i in 1:L
            MPSKit.leftenv(envs, i, ψ_gpu)
        end

        # Caller-owned external GPU tensor at interior site 3 (same space as sites 4, 5, 6)
        x_ext = scale!(copy(MPSKit.leftenv(envs, 3, ψ_gpu)), 3.5f0)
        x_ref = Array(x_ext.data)
        ret = MPSKit.setslot!(envs.storage, envs.GLs, 3, x_ext)
        @test ret !== x_ext

        # Trigger same-space evictions (sites 4, 5, 6) -> must NOT overwrite `x_ext` in place
        for s in (4, 5, 6)
            MPSKit.leftenv(envs, s, ψ_gpu)
        end
        CUDA.synchronize()
        @test Array(x_ext.data) == x_ref

        # Trigger different-space eviction (site 1 boundary space) + compact! + reclaim -> must NOT free `x_ext`
        MPSKit.leftenv(envs, 1, ψ_gpu)
        compact_environments!(envs; force = true)
        MPSKit.reclaim_gpu_caches!()
        CUDA.synchronize()
        @test Array(x_ext.data) == x_ref

        # Re-reading site 3 from host matches `x_ref`
        @test Array(MPSKit.leftenv(envs, 3, ψ_gpu).data) == x_ref
        MPSKit.reclaim_gpu_caches!()
    end

    _fast_tests || @testset "Multi-threaded concurrent leftenv stress test (Fix 3)" begin
        L = 12
        rng = MersenneTwister(3030)
        H_gpu = adapt(CuVecF32, _make_nnn_ham_cpu(rng, L, ℂ^2, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, ℂ^2, ℂ^6))
        envs_mem = environments(ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage())
        envs_host = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
        # Pre-populate all sites so concurrent threads stress `_DevSlotCache` hits & evictions
        ref_norms = [norm(MPSKit.leftenv(envs_mem, i, ψ_gpu)) for i in 1:L]
        for i in 1:L
            MPSKit.leftenv(envs_host, i, ψ_gpu)
        end
        CUDA.synchronize()

        nworkers = max(4, Threads.nthreads())
        ok = fill(false, nworkers)
        Threads.@threads for tid in 1:nworkers
            good = true
            for round in 1:4
                for idx in 1:L
                    site = mod1(idx + tid + round, L)
                    gl = MPSKit.leftenv(envs_host, site, ψ_gpu)
                    nval = norm(gl)
                    if !isapprox(nval, ref_norms[site]; rtol = 1.0f-3, atol = 1.0f-4)
                        good = false
                    end
                end
            end
            ok[tid] = good
        end
        @test all(ok)
        compact_environments!(envs_host; force = true)
        MPSKit.reclaim_gpu_caches!()
    end

    @testset "Unconditional dead-WeakRef cache pruning (< 16 entries, Fix 6)" begin
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        rng = MersenneTwister(606)
        O_gpu = adapt(CuVecF32, _make_random_mpo_cpu(rng, 4, ℂ^2, ℂ^2, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, 4, ℂ^2, ℂ^4))

        @noinline function _populate_and_drop!(ψg, Og)
            e = environments(ψg, Og, ψg; storage = HostEnvStorage())
            MPSKit.leftenv(e, 2, ψg)
            return nothing
        end

        _populate_and_drop!(ψ_gpu, O_gpu)
        @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 1
        GC.gc(true); GC.gc(true)

        # Creating 1 new HostEnvStorage env (< 16 total) immediately prunes the dead WeakRef entry
        e_live = environments(ψ_gpu, O_gpu, ψ_gpu; storage = HostEnvStorage())
        MPSKit.leftenv(e_live, 2, ψ_gpu)
        @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 1
        compact_environments!(e_live; force = true)
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
    end

end
