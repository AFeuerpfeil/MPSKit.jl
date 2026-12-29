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

    @testset "Two-task live-user reclaim protection & post-completion reclaim" begin
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        L = 6
        rng = MersenneTwister(707)
        O_gpu = adapt(CuVecF32, _make_random_mpo_cpu(rng, L, ℂ^2, ℂ^3, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, ℂ^2, ℂ^4))
        envs = environments(ψ_gpu, O_gpu, ψ_gpu; storage = HostEnvStorage(; disk = false))
        gl1 = MPSKit.leftenv(envs, 1, ψ_gpu)
        DT = typeof(gl1)
        ref2 = Array(MPSKit.leftenv(envs, 2, ψ_gpu).data)
        cache = ext_cuda._get_dev_cache(envs.GLs, DT)

        # 1. Active `users` count + TLS stack: while Task A holds `_acquire_dev_cache`,
        #    Task A sees `!in_use_by_other_task`, whereas Task B sees `in_use_by_other_task == true`.
        c_acq = ext_cuda._acquire_dev_cache(envs.GLs, DT)
        @test c_acq === cache
        try
            @test cache.users[] == 1
            @test ext_cuda._current_task_cache_user_count(cache) == 1
            @test !(@lock cache.lock ext_cuda._cache_in_use_by_other_task_locked(cache))
            other_saw_busy = fetch(Threads.@spawn (@lock cache.lock ext_cuda._cache_in_use_by_other_task_locked(cache)))
            @test other_saw_busy
        finally
            ext_cuda._release_dev_cache!(c_acq)
        end
        @test cache.users[] == 0
        @test ext_cuda._current_task_cache_user_count(cache) == 0

        # 2. While Task B holds a slot tensor (even if Task A touches the cache afterwards so
        #    `last_task === Task A`), OOM reclaim MUST NOT free the cache.
        ready = Channel{Nothing}(1)
        proceed = Channel{Nothing}(1)
        b_ok = Ref(false)
        task_b = Threads.@spawn begin
            gl_b = MPSKit.leftenv(envs, 2, ψ_gpu)
            put!(ready, nothing)
            take!(proceed)
            ok = !MPSKit._is_freed(gl_b.data) && (Array(gl_b.data) == ref2)
            b_ok[] = ok
            return gl_b
        end

        take!(ready)
        try
            # Task A touches slot 3 so `last_task` advances to Task A while Task B is still alive
            MPSKit.leftenv(envs, 3, ψ_gpu)
            @test (@lock cache.lock cache.multi_task)
            @test (@lock cache.lock ext_cuda._cache_in_use_by_other_task_locked(cache))
            MPSKit.reclaim_device_memory!(; gc = false)
            MPSKit.reclaim_gpu_caches!()
            @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 1
        finally
            put!(proceed, nothing)
        end
        gl_b_ret = fetch(task_b)
        @test istaskdone(task_b)
        @test b_ok[]
        @test !MPSKit._is_freed(gl_b_ret.data)

        # 3. Once the concurrent two-task use completes, OOM reclaim CAN free the cache.
        MPSKit.reclaim_device_memory!(; gc = false)
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test cache.cleared
        @test !cache.multi_task

        # 4. Concurrent 2-task sweep completes -> reclaim frees without prior compact_environments!
        t1 = Threads.@spawn for s in 1:L
            MPSKit.leftenv(envs, s, ψ_gpu)
        end
        t2 = Threads.@spawn for s in L:-1:1
            MPSKit.leftenv(envs, s, ψ_gpu)
        end
        wait(t1); wait(t2)
        @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 1
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
    end

end
