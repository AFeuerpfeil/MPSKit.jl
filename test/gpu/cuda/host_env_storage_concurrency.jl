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

        # 1. Active `users` count + TLS stack:
        #    (a) Re-entrant same-task acquire + out-of-order release (`findlast`/`deleteat!`)
        #    (b) Isolate `users[] > _current_task_cache_user_count` protection by clearing `last_task`
        #    (c) Warm `@allocated == 0` for `_enter_dev_cache_user!` / `_exit_dev_cache_user!`
        h_extra = [copy(envs.GLs[1])]
        cache2 = ext_cuda._get_dev_cache(h_extra, DT)
        function _warm_user_pair!(c)
            ext_cuda._enter_dev_cache_user!(c)
            ext_cuda._exit_dev_cache_user!(c)
            return nothing
        end
        _warm_user_pair!(cache)
        _warm_user_pair!(cache)
        @test @allocated(_warm_user_pair!(cache)) == 0

        c_acq1 = ext_cuda._acquire_dev_cache(envs.GLs, DT)
        c_acq2 = ext_cuda._acquire_dev_cache(envs.GLs, DT)
        c_other = ext_cuda._acquire_dev_cache(h_extra, DT)
        @test c_acq1 === cache && c_acq2 === cache && c_other === cache2
        try
            @test cache.users[] == 2
            @test ext_cuda._current_task_cache_user_count(cache) == 2
            @test !(@lock cache.lock ext_cuda._cache_in_use_by_other_task_locked(cache))

            # Release cache `cache` out-of-order before `c_other` to exercise `findlast`/`deleteat!`
            ext_cuda._release_dev_cache!(c_acq2)
            @test cache.users[] == 1
            @test ext_cuda._current_task_cache_user_count(cache) == 1

            # Clear `last_task` / `other_tasks` so ONLY `cache.users[]` can protect `cache`
            saved_lt = @lock cache.lock begin
                lt = cache.last_task
                cache.last_task = nothing
                cache.other_tasks = nothing
                lt
            end
            other_saw_busy = fetch(Threads.@spawn (@lock cache.lock ext_cuda._cache_in_use_by_other_task_locked(cache)))
            @test other_saw_busy
            # Verify another task's reclaim respects `users[]` alone when `last_task === nothing`
            fetch(Threads.@spawn MPSKit.reclaim_gpu_caches!())
            @test haskey(ext_cuda._HOST_ENV_DEV_CACHES, (cache.ctx_id, objectid(envs.GLs), DT))
            @lock cache.lock (cache.last_task = saved_lt)
        finally
            ext_cuda._release_dev_cache!(c_acq1)
            ext_cuda._release_dev_cache!(c_other)
        end
        @test cache.users[] == 0 && cache2.users[] == 0
        @test ext_cuda._current_task_cache_user_count(cache) == 0
        @test ext_cuda._current_task_cache_user_count(cache2) == 0
        @test fetch(Threads.@spawn begin
            @lock cache.lock begin
                cache.last_task = nothing
                ext_cuda._cache_in_use_by_other_task_locked(cache)
            end
        end) == false
        @lock cache.lock (cache.last_task = current_task())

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
            @test haskey(ext_cuda._HOST_ENV_DEV_CACHES, (cache.ctx_id, objectid(envs.GLs), DT))
        finally
            put!(proceed, nothing)
        end
        gl_b_ret = fetch(task_b)
        @test istaskdone(task_b)
        @test b_ok[]
        @test !MPSKit._is_freed(gl_b_ret.data)

        # 3. Normal slot ops after Task B exits MUST keep `multi_task == true` until synced reclaim!
        MPSKit.leftenv(envs, 1, ψ_gpu)
        @test (@lock cache.lock cache.multi_task)
        @test (@lock cache.lock cache.has_done_other && isnothing(cache.other_tasks))
        MPSKit.reclaim_device_memory!(; gc = false)
        MPSKit.reclaim_gpu_caches!()
        @test !haskey(ext_cuda._HOST_ENV_DEV_CACHES, (cache.ctx_id, objectid(envs.GLs), DT))
        @test cache.cleared
        @test !cache.multi_task

        # 3b. 3-task partial drain + synced `:partial_check` reclaim resets `multi_task` & `has_done_other`
        gl_a = MPSKit.leftenv(envs, 1, ψ_gpu)
        cache_3t = ext_cuda._get_dev_cache(envs.GLs, DT)
        c_ready = Channel{Nothing}(1)
        c_proceed = Channel{Nothing}(1)
        t_b = Threads.@spawn MPSKit.leftenv(envs, 2, ψ_gpu)
        wait(t_b)
        t_c = Threads.@spawn begin
            gl_c = MPSKit.leftenv(envs, 3, ψ_gpu)
            put!(c_ready, nothing)
            take!(c_proceed)
            return gl_c
        end
        take!(c_ready)
        try
            MPSKit.leftenv(envs, 4, ψ_gpu)
            # B exited, C is still alive: reclaim must skip and keep C + `multi_task`
            MPSKit.reclaim_gpu_caches!()
            @test !cache_3t.cleared
            @test (@lock cache_3t.lock cache_3t.multi_task)
        finally
            put!(c_proceed, nothing)
        end
        wait(t_c)
        # Pin `gl_a` (now at slot 1 after reloading slot 1) so `:partial_check` runs after sync!
        gl_pin = MPSKit.leftenv(envs, 1, ψ_gpu)
        MPSKit._with_reclaim_pins(gl_pin) do
            st = MPSKit._current_reclaim_pin_stacks()
            MPSKit._push_pin_stack!(st, 1)
            try
                MPSKit.reclaim_gpu_caches!()
                @test !cache_3t.cleared
                @test !(@lock cache_3t.lock cache_3t.multi_task)
                @test !(@lock cache_3t.lock cache_3t.has_done_other)
                @test isnothing(@lock cache_3t.lock cache_3t.other_tasks)
            finally
                MPSKit._push_pin_stack!(st, -1)
            end
        end
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        # 3c. `_clear_dev_slot_cache!(c; protect_other_tasks=true)`: rejects live task, syncs+clears done task
        MPSKit.leftenv(envs, 1, ψ_gpu)
        c_clr = ext_cuda._get_dev_cache(envs.GLs, DT)
        clr_ready = Channel{Nothing}(1)
        clr_done = Channel{Nothing}(1)
        t_clr = Threads.@spawn begin
            gl_live = MPSKit.leftenv(envs, 2, ψ_gpu)
            put!(clr_ready, nothing)
            take!(clr_done)
            return gl_live
        end
        take!(clr_ready)
        try
            @test !ext_cuda._clear_dev_slot_cache!(c_clr; protect_other_tasks = true)
            @test !c_clr.cleared
        finally
            put!(clr_done, nothing)
        end
        wait(t_clr)
        @test ext_cuda._clear_dev_slot_cache!(c_clr; protect_other_tasks = true)
        @test c_clr.cleared && !c_clr.multi_task && !c_clr.has_done_other
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        # 3d. Bounded `other_tasks`: N sequential short-lived tasks keep only live tasks (`!istaskdone`)
        MPSKit.leftenv(envs, 1, ψ_gpu)
        c_seq = ext_cuda._get_dev_cache(envs.GLs, DT)
        for _ in 1:20
            wait(Threads.@spawn MPSKit.leftenv(envs, 2, ψ_gpu))
        end
        @lock c_seq.lock begin
            @test c_seq.has_done_other
            @test c_seq.multi_task
            @test isnothing(c_seq.other_tasks) || all(!istaskdone, c_seq.other_tasks)
            @test isnothing(c_seq.other_tasks) || length(c_seq.other_tasks) <= 1
        end
        MPSKit.leftenv(envs, 1, ψ_gpu)
        @lock c_seq.lock begin
            @test isnothing(c_seq.other_tasks) || isempty(c_seq.other_tasks)
        end
        seq_ready = Channel{Nothing}(1)
        seq_done = Channel{Nothing}(1)
        t_seq_live = Threads.@spawn begin
            gl_sl = MPSKit.leftenv(envs, 3, ψ_gpu)
            put!(seq_ready, nothing)
            take!(seq_done)
            return gl_sl
        end
        take!(seq_ready)
        try
            for _ in 1:10
                wait(Threads.@spawn MPSKit.leftenv(envs, 4, ψ_gpu))
            end
            @lock c_seq.lock begin
                @test !isnothing(c_seq.other_tasks)
                @test all(!istaskdone, c_seq.other_tasks)
                @test length(c_seq.other_tasks) <= 2
                @test t_seq_live in c_seq.other_tasks
            end
        finally
            put!(seq_done, nothing)
        end
        wait(t_seq_live)
        MPSKit.leftenv(envs, 1, ψ_gpu)
        @lock c_seq.lock begin
            @test isnothing(c_seq.other_tasks) || isempty(c_seq.other_tasks)
        end
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        # 3e. Stale-sync race guard (`task_gen`): task exiting between sync and lock re-take triggers
        #     re-sync on attempt 1, and skips freeing on attempt 2 if a second late exit races.
        gl_g1 = MPSKit.leftenv(envs, 1, ψ_gpu)
        gl_g2 = MPSKit.leftenv(envs, 2, ψ_gpu)
        c_gen = ext_cuda._get_dev_cache(envs.GLs, DT)
        wait(Threads.@spawn MPSKit.leftenv(envs, 2, ψ_gpu))
        MPSKit._with_reclaim_pins(gl_g1) do
            st = MPSKit._current_reclaim_pin_stacks()
            MPSKit._push_pin_stack!(st, 1)
            phases1 = Symbol[]
            ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = (c_h, phase) -> begin
                push!(phases1, phase)
                if phase === :reclaim_done
                    wait(Threads.@spawn MPSKit.leftenv(envs, 1, ψ_gpu))
                end
                return nothing
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    MPSKit.reclaim_gpu_caches!()
                end
            finally
                ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = nothing
                MPSKit._push_pin_stack!(st, -1)
            end
            @test :reclaim_done in phases1
            @test :partial_resync in phases1
            @test !MPSKit._is_freed(gl_g1.data)
            @test MPSKit._is_freed(gl_g2.data)
            @test !(@lock c_gen.lock c_gen.has_done_other)
            @test !(@lock c_gen.lock c_gen.multi_task)
        end
        # Attempt 2 still mismatched: must NOT prune or free without another sync
        gl_g1b = MPSKit.leftenv(envs, 1, ψ_gpu)
        gl_g2b = MPSKit.leftenv(envs, 2, ψ_gpu)
        c_gen2 = ext_cuda._get_dev_cache(envs.GLs, DT)
        wait(Threads.@spawn MPSKit.leftenv(envs, 2, ψ_gpu))
        MPSKit._with_reclaim_pins(gl_g1b) do
            st = MPSKit._current_reclaim_pin_stacks()
            MPSKit._push_pin_stack!(st, 1)
            phases2 = Symbol[]
            ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = (c_h, phase) -> begin
                push!(phases2, phase)
                if phase === :reclaim_done || (phase === :partial_resync && c_h === c_gen2)
                    wait(Threads.@spawn MPSKit.leftenv(envs, 1, ψ_gpu))
                end
                return nothing
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    MPSKit.reclaim_gpu_caches!()
                end
            finally
                ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = nothing
                MPSKit._push_pin_stack!(st, -1)
            end
            @test :partial_resync in phases2
            @test !MPSKit._is_freed(gl_g2b.data)
            @test (@lock c_gen2.lock c_gen2.has_done_other)
            @test (@lock c_gen2.lock c_gen2.multi_task)
        end
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        # 4. Concurrent 2-task sweep with explicit overlap barrier -> reclaim frees cleanly
        b_go = Channel{Nothing}(2)
        b_done1 = Channel{Nothing}(1)
        b_done2 = Channel{Nothing}(1)
        t1 = Threads.@spawn begin
            MPSKit.leftenv(envs, 1, ψ_gpu)
            put!(b_done1, nothing)
            take!(b_go)
            for s in 2:L
                MPSKit.leftenv(envs, s, ψ_gpu)
            end
        end
        t2 = Threads.@spawn begin
            MPSKit.leftenv(envs, L, ψ_gpu)
            put!(b_done2, nothing)
            take!(b_go)
            for s in (L - 1):-1:1
                MPSKit.leftenv(envs, s, ψ_gpu)
            end
        end
        take!(b_done1); take!(b_done2)
        cache_sw = ext_cuda._get_dev_cache(envs.GLs, DT)
        @test (@lock cache_sw.lock cache_sw.multi_task)
        put!(b_go, nothing); put!(b_go, nothing)
        wait(t1); wait(t2)
        @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 1
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
    end

    @testset "Lock-free snapshot, trylock fallback (ak1/ak2/apk), staging_pinned_bytes & concurrent reclaim" begin
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test ext_cuda._host_env_pinned_staging_bytes() == 0
        @test isempty(@atomic :acquire ext_cuda._HOST_ENV_DEV_CACHES_SNAPSHOT.caches)

        L = 6
        rng = MersenneTwister(808)
        O_gpu = adapt(CuVecF32, _make_random_mpo_cpu(rng, L, ℂ^2, ℂ^3, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, ℂ^2, ℂ^6))
        envs1 = environments(ψ_gpu, O_gpu, ψ_gpu; storage = HostEnvStorage(; disk = false))
        envs2 = environments(ψ_gpu, O_gpu, ψ_gpu; storage = HostEnvStorage(; disk = false))

        # Sequential reads populate slots + prefetch + staging_pinned_bytes
        gl1 = MPSKit.leftenv(envs1, 1, ψ_gpu)
        MPSKit.leftenv(envs1, 2, ψ_gpu)
        DT = typeof(gl1)
        c1 = ext_cuda._get_dev_cache(envs1.GLs, DT)
        MPSKit.leftenv(envs2, 1, ψ_gpu)
        c2 = ext_cuda._get_dev_cache(envs2.GLs, DT)

        snap = @atomic :acquire ext_cuda._HOST_ENV_DEV_CACHES_SNAPSHOT.caches
        @test length(snap) == length(ext_cuda._HOST_ENV_DEV_CACHES) == 2
        @test c1 in snap && c2 in snap
        @test (c1.ak1[], c1.ak2[], c1.apk[]) == (c1.key1, c1.key2, c1.pf_key)
        @test c1.staging_pinned_bytes[] > 0
        @test ext_cuda._host_env_pinned_staging_bytes() >= c1.staging_pinned_bytes[]

        # Contended `trylock` fallback: hold `c1.lock` on Task A while spawned Task B invokes
        # `_collect_host_env_active_keys!`; verify `ak1/ak2/apk` return exact keys without blocking!
        hold_ready = Channel{Nothing}(1)
        hold_release = Channel{Nothing}(1)
        t_hold = Threads.@spawn begin
            @lock c1.lock begin
                put!(hold_ready, nothing)
                take!(hold_release)
            end
        end
        take!(hold_ready)
        try
            prot = ext_cuda._collect_host_env_active_keys!(Set{Tuple{UInt, Int}}())
            oid1 = objectid(envs1.GLs)
            c1.key1 != 0 && @test (oid1, c1.key1) in prot
            c1.key2 != 0 && @test (oid1, c1.key2) in prot
            c1.pf_key != 0 && @test (oid1, c1.pf_key) in prot
        finally
            put!(hold_release, nothing)
        end
        wait(t_hold)

        # Verify `_trim_host_env_dev_cache!` & `_invalidate_host_env_dev_slot_slow!` keep ak1/ak2/apk in sync
        MPSKit._trim_host_env_dev_cache!(envs1.GLs; keep = 2)
        @test (c1.ak1[], c1.ak2[], c1.apk[]) == (c1.key1, c1.key2, c1.pf_key)
        ext_cuda._invalidate_host_env_dev_slot_slow!(envs1.GLs, 2)
        @test (c1.ak1[], c1.ak2[], c1.apk[]) == (0, 0, 0)

        # Concurrent deadlock regression test: Task A holds `c1.lock` and calls
        # `_collect_host_env_active_keys!` + `_host_env_pinned_staging_bytes()`, while Task B
        # runs `_reclaim_host_env_dev_caches!()` and drops `c2` (synchronized via Channel so
        # `t_reclaim` definitely starts and blocks on `c1.lock` while Task A holds `c1.lock`).
        @lock c2.lock (c2.last_task = nothing)
        b_entered = Channel{Nothing}(1)
        t_reclaim = nothing
        @lock c1.lock begin
            t_reclaim = Threads.@spawn begin
                put!(b_entered, nothing)
                ext_cuda._reclaim_host_env_dev_caches!()
            end
            take!(b_entered)
            t0 = time()
            while time() - t0 < 0.05
                ext_cuda._collect_host_env_active_keys!(Set{Tuple{UInt, Int}}())
                @test ext_cuda._host_env_pinned_staging_bytes() >= 0
                yield()
            end
            @test !istaskdone(t_reclaim)
        end
        wait(t_reclaim)
        @test c2.cleared && !haskey(ext_cuda._HOST_ENV_DEV_CACHES, (c2.ctx_id, objectid(envs2.GLs), DT))

        compact_environments!(envs1; force = true)
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test isempty(@atomic :acquire ext_cuda._HOST_ENV_DEV_CACHES_SNAPSHOT.caches)
        @test ext_cuda._host_env_pinned_staging_bytes() == 0
    end

end
