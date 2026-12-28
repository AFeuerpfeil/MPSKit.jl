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


    disk_modes = MPSKit.REFCOUNTED_MMAP ? (false, true) : (false,)

    @testset "Idle-only reclaim preserves active HostEnvStorage slots & OOM helper" begin
        MPSKit.reclaim_gpu_caches!()
        L = 6
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 1, 1 => 3, 2 => 3, 3 => 1)
        R = U1Space(3 => 1)
        rng = MersenneTwister(909)
        H_gpu = adapt(CuVecF32, _make_nnn_ham_cpu(rng, L, P, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, P, D; right = R))
        envs_mem = environments(ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage())
        envs_host = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())

        gl_ref = MPSKit.leftenv(envs_mem, 3, ψ_gpu)
        gl_live = @inferred MPSKit.leftenv(envs_host, 3, ψ_gpu)
        ctx = CUDA.context()
        cid = ext_cuda._gemm_ctx_id(ctx)
        a1, a2 = ext_cuda._checkout_alloc_pair!(ext_cuda._EXCI_ALLOC_POOL, ext_cuda._EXCI_ALLOC_LOCK, cid, CUDA.DeviceMemory)
        ext_cuda._checkin_alloc_pair!(ext_cuda._EXCI_ALLOC_POOL, ext_cuda._EXCI_ALLOC_LOCK, ctx, cid, CUDA.DeviceMemory, a1, a2)
        @test !isempty(ext_cuda._EXCI_ALLOC_POOL)
        @test !isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        ext_cuda._reclaim_for_gpu_oom!(; include_shared_caches = false)
        @test isempty(ext_cuda._EXCI_ALLOC_POOL)
        @test !isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test norm(gl_live - gl_ref) ≤ 1.0f-3 * max(1.0f0, norm(gl_ref))

        # Test full OOM reclaim (including shared caches) also preserves active HostEnvStorage slots
        a1, a2 = ext_cuda._checkout_alloc_pair!(ext_cuda._EXCI_ALLOC_POOL, ext_cuda._EXCI_ALLOC_LOCK, cid, CUDA.DeviceMemory)
        ext_cuda._checkin_alloc_pair!(ext_cuda._EXCI_ALLOC_POOL, ext_cuda._EXCI_ALLOC_LOCK, ctx, cid, CUDA.DeviceMemory, a1, a2)
        ext_cuda._reclaim_for_gpu_oom!(; include_shared_caches = true)
        @test isempty(ext_cuda._EXCI_ALLOC_POOL)
        @test !isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test norm(gl_live - gl_ref) ≤ 1.0f-3 * max(1.0f0, norm(gl_ref))

        # Force eviction across varying bond spaces (sites 1..L) and verify unlocked commit matches MemoryStorage
        for i in 1:L
            gi = @inferred MPSKit.leftenv(envs_host, i, ψ_gpu)
            gr = MPSKit.leftenv(envs_mem, i, ψ_gpu)
            @test norm(gi - gr) ≤ 1.0f-3 * max(1.0f0, norm(gr))
        end

        # Verify `_to_device_like_tensor` matches raw copy and `_alloc_dev_tensor_oom` allocates matching space
        DT = typeof(gl_live)
        ht = envs_host.GLs[3]
        t_raw = ext_cuda._to_device_like_tensor_raw(DT, ht)
        t_wrap = ext_cuda._to_device_like_tensor(DT, ht)
        @test norm(t_wrap - t_raw) == 0.0f0
        t_alloc = ext_cuda._alloc_dev_tensor_oom(DT, space(ht))
        @test space(t_alloc) == space(ht)
        MPSKit._free_temp_gpu_tensor!(t_alloc)
        MPSKit._free_temp_gpu_tensor!(t_raw)
        MPSKit._free_temp_gpu_tensor!(t_wrap)

        # Verify `_set_dev_slot!` and `_zero_dev_slot!` via unlocked `_acquire_dev_dst!`
        gl_set = MPSKit._set_dev_slot!(envs_host.storage, envs_host.GLs, 3, gl_ref)
        @test norm(gl_set - gl_ref) ≤ 1.0f-3 * max(1.0f0, norm(gl_ref))
        z_slot = MPSKit._zero_dev_slot!(envs_host.storage, envs_host.GLs, 4, DT)
        @test norm(z_slot) == 0.0f0

        # Verify `_is_oom_recoverable` respects OutOfGPUMemoryError and rejects unrelated errors
        @test !ext_cuda._is_oom_recoverable(ErrorException("boom"))
        @test ext_cuda._is_oom_recoverable(CUDA.OutOfGPUMemoryError(1))

        # Verify cache epoch bumps on invalidation / clear
        cache_gl = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        ep0 = cache_gl.epoch
        ext_cuda._invalidate_host_env_dev_slot_slow!(envs_host.GLs, 3)
        @test cache_gl.epoch > ep0
        ep1 = cache_gl.epoch
        compact_environments!(envs_host; force = true)
        @test cache_gl.cleared && cache_gl.epoch > ep1
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
    end

    _fast_tests || @testset "Async 1-step-ahead prefetch & pinned staging buffers (disk = $disk)" for disk in disk_modes
        L = 8
        P = ℂ^2
        D = ℂ^8
        rng = MersenneTwister(2027)
        O_cpu = _make_random_mpo_cpu(rng, L, P, ℂ^3, Float32)
        ψ_cpu = FiniteMPS(randn, Float32, L, P, D)
        O_gpu = adapt(CuVecF32, O_cpu)
        ψ_gpu = adapt(CuVecF32, ψ_cpu)

        MPSKit.reclaim_gpu_caches!()
        envs_mem = environments(ψ_gpu, O_gpu, ψ_gpu; storage = MemoryStorage())
        envs_host = environments(ψ_gpu, O_gpu, ψ_gpu; storage = HostEnvStorage(; disk))
        # Force host environments to materialize cleanly before sequential sweep tests
        gl_refs = Vector{Vector{Float32}}(undef, L)
        gr_refs = Vector{Vector{Float32}}(undef, L)
        for i in 1:L
            gl_m = MPSKit.leftenv(envs_mem, i, ψ_gpu)
            gr_m = MPSKit.rightenv(envs_mem, i, ψ_gpu)
            gl_h = MPSKit.leftenv(envs_host, i, ψ_gpu)
            gr_h = MPSKit.rightenv(envs_host, i, ψ_gpu)
            @test norm(gl_h - gl_m) ≤ 1.0f-3 * max(1.0f0, norm(gl_m))
            @test norm(gr_h - gr_m) ≤ 1.0f-3 * max(1.0f0, norm(gr_m))
            gl_refs[i] = Array(gl_h.data)
            gr_refs[i] = Array(gr_h.data)
        end
        compact_environments!(envs_host; force = true)
        MPSKit.reclaim_gpu_caches!()

        DT = typeof(MPSKit.leftenv(envs_mem, 1, ψ_gpu))

        # 1. Forward sequential sweep triggers prefetch launches & hits with exact parity
        for i in 1:L
            gl = @inferred MPSKit.leftenv(envs_host, i, ψ_gpu)
            @test Array(gl.data) == gl_refs[i]
        end
        cache_gl = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        @test cache_gl.pf_launches > 0
        @test cache_gl.pf_hits > 0
        @test !isnothing(cache_gl.pf_pinned)

        # 2. Backward sequential sweep triggers prefetch launches & hits with exact parity
        for i in L:-1:1
            gr = @inferred MPSKit.rightenv(envs_host, i, ψ_gpu)
            @test Array(gr.data) == gr_refs[i]
        end
        cache_gr = ext_cuda._get_dev_cache(envs_host.GRs, DT)
        @test cache_gr.pf_launches > 0
        @test cache_gr.pf_hits > 0
        @test !isnothing(cache_gr.pf_pinned)

        # 3. _active_host_env_dev_ptrs() includes pf_val device pointer
        compact_environments!(envs_host; force = true)
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        cache_gl2 = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        @test cache_gl2.pf_key == 3
        @test !isnothing(cache_gl2.pf_val)
        active_ptrs = ext_cuda._active_host_env_dev_ptrs()
        pf_ptr = reinterpret(UInt, pointer(cache_gl2.pf_val.data))
        @test pf_ptr in active_ptrs

        # 4a. Hazard invalidation: setslot! cancels pending prefetch for k+1
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        @test cache_gl2.pf_key == 3
        x_new = scale!(copy(MPSKit.leftenv(envs_mem, 3, ψ_gpu)), 2.75f0)
        x_new_ref = Array(x_new.data)
        MPSKit.setslot!(envs_host.storage, envs_host.GLs, 3, x_new)
        @test cache_gl2.pf_key == 0
        @test Array(MPSKit.leftenv(envs_host, 3, ψ_gpu).data) == x_new_ref

        # 4b. Hazard invalidation: _zero_slot! cancels pending prefetch for k+1
        MPSKit.leftenv(envs_host, 4, ψ_gpu)
        MPSKit.leftenv(envs_host, 5, ψ_gpu)
        @test cache_gl2.pf_key == 6
        MPSKit._zero_slot!(envs_host.storage, envs_host.GLs, 6, x_new)
        @test cache_gl2.pf_key == 0
        @test norm(MPSKit.leftenv(envs_host, 6, ψ_gpu)) == 0.0f0

        # 4c. Hazard invalidation: update_slot! cancels pending prefetch for k+1 and writes through via sync_pinned
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        @test cache_gl2.pf_key == 3
        gl2_cur = MPSKit.leftenv(envs_host, 2, ψ_gpu)
        T_upd = MPSKit.TransferMatrix(ψ_gpu.AL[2], O_gpu[2], ψ_gpu.AL[2])
        gl3_upd = MPSKit.update_slot!(envs_host.storage, envs_host.GLs, 3, flip(T_upd), gl2_cur)
        gl3_upd_ref = Array(gl3_upd.data)
        @test cache_gl2.pf_key == 0
        @test !isnothing(cache_gl2.sync_pinned)
        @test Array(MPSKit.leftenv(envs_host, 3, ψ_gpu).data) == gl3_upd_ref
        # Restore slot 3 to x_new so subsequent reads stay consistent
        MPSKit.setslot!(envs_host.storage, envs_host.GLs, 3, x_new)
        @test Array(MPSKit.leftenv(envs_host, 3, ψ_gpu).data) == x_new_ref

        # 4d. Hazard invalidation: _invalidate_host_env_dev_slot_slow! cancels pending prefetch
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        @test cache_gl2.pf_key == 3
        ext_cuda._invalidate_host_env_dev_slot_slow!(envs_host.GLs, 3)
        @test cache_gl2.pf_key == 0
        @test Array(MPSKit.leftenv(envs_host, 3, ψ_gpu).data) == x_new_ref

        # 5. Pinned byte-cap fallback: max pinned bytes = 1 byte falls back to unpinned copy
        old_override = ext_cuda._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[]
        try
            compact_environments!(envs_host; force = true)
            ext_cuda._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = 1
            for i in 1:L
                gr = @inferred MPSKit.rightenv(envs_host, i, ψ_gpu)
                @test Array(gr.data) == gr_refs[i]
            end
            cache_cap = ext_cuda._get_dev_cache(envs_host.GRs, DT)
            @test cache_cap.pf_launches == 0
            @test cache_cap.pf_hits == 0
            @test isnothing(cache_cap.pf_pinned)
            @test isnothing(cache_cap.sync_pinned)
        finally
            ext_cuda._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = old_override
        end

        # 6. multi_task disables prefetch
        compact_environments!(envs_host; force = true)
        cache_mt = ext_cuda._get_dev_cache(envs_host.GRs, DT)
        @lock cache_mt.lock (cache_mt.multi_task = true)
        for i in 1:L
            gr = MPSKit.rightenv(envs_host, i, ψ_gpu)
            @test Array(gr.data) == gr_refs[i]
        end
        @test cache_mt.pf_launches == 0
        @test cache_mt.pf_hits == 0

        # 7a. Repopulate active in-flight prefetch + sync_pinned, then verify compact! drains & frees both
        compact_environments!(envs_host; force = true)
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        cache_cmp = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        @test cache_cmp.pf_key == 3
        @test !isnothing(cache_cmp.pf_val)
        @test !isnothing(cache_cmp.pf_pinned)
        @test !isnothing(cache_cmp.sync_pinned)
        compact_environments!(envs_host; force = true)
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test isnothing(cache_cmp.pf_val)
        @test isnothing(cache_cmp.pf_pinned)
        @test isnothing(cache_cmp.sync_pinned)
        @test !cache_cmp.pf_busy
        @test !cache_cmp.pf_pinned_busy
        @test !cache_cmp.pf_need_use_wait

        # 7b. Repopulate active in-flight prefetch + sync_pinned, then verify reclaim_gpu_caches! drains & frees both
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        cache_rec = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        @test cache_rec.pf_key == 3
        @test !isnothing(cache_rec.pf_val)
        @test !isnothing(cache_rec.pf_pinned)
        @test !isnothing(cache_rec.sync_pinned)
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test isnothing(cache_rec.pf_val)
        @test isnothing(cache_rec.pf_pinned)
        @test isnothing(cache_rec.sync_pinned)
        @test !cache_rec.pf_busy
        @test !cache_rec.pf_pinned_busy
        @test !cache_rec.pf_need_use_wait
    end
end
