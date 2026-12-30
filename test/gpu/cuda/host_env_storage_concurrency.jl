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

        # 3c. `_clear_dev_slot_cache!(c; protect_other_tasks=true)`: rejects live task, syncs+clears
        #     done task, handles `:clear` -> `:clear_resync`, and aborts on attempt-2 mismatch.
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

        # Attempt 1 `:clear` -> `:clear_resync` succeeds once second sync matches `task_gen`.
        MPSKit.leftenv(envs, 1, ψ_gpu)
        c_clr2 = ext_cuda._get_dev_cache(envs.GLs, DT)
        wait(Threads.@spawn MPSKit.leftenv(envs, 2, ψ_gpu))
        clr_phases1 = Symbol[]
        ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = (c_h, phase) -> begin
            if c_h === c_clr2
                push!(clr_phases1, phase)
                if phase === :clear
                    wait(Threads.@spawn MPSKit.leftenv(envs, 1, ψ_gpu))
                end
            end
            return nothing
        end
        clr2_ok = try
            MPSKit.Defaults._with_test_hooks() do
                ext_cuda._clear_dev_slot_cache!(c_clr2; protect_other_tasks = true)
            end
        finally
            ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = nothing
        end
        @test :clear in clr_phases1
        @test :clear_resync in clr_phases1
        @test clr2_ok
        @test c_clr2.cleared && !c_clr2.multi_task && !c_clr2.has_done_other
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        # Attempt 2 mismatch after `:clear_resync` aborts cleanly without clearing.
        MPSKit.leftenv(envs, 1, ψ_gpu)
        c_clr3 = ext_cuda._get_dev_cache(envs.GLs, DT)
        wait(Threads.@spawn MPSKit.leftenv(envs, 2, ψ_gpu))
        clr_phases2 = Symbol[]
        ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = (c_h, phase) -> begin
            if c_h === c_clr3
                push!(clr_phases2, phase)
                if phase === :clear || phase === :clear_resync
                    wait(Threads.@spawn MPSKit.leftenv(envs, 1, ψ_gpu))
                end
            end
            return nothing
        end
        clr3_ok = try
            MPSKit.Defaults._with_test_hooks() do
                ext_cuda._clear_dev_slot_cache!(c_clr3; protect_other_tasks = true)
            end
        finally
            ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = nothing
        end
        @test :clear in clr_phases2
        @test :clear_resync in clr_phases2
        @test !clr3_ok
        @test !c_clr3.cleared
        @test (@lock c_clr3.lock c_clr3.has_done_other)
        @test (@lock c_clr3.lock c_clr3.multi_task)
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

    @testset "Lock-free snapshot (ak1/ak2/apk), staging_pinned_bytes & concurrent reclaim" begin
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

        # Lock-free read under contention: hold `c1.lock` on Task A while spawned Task B invokes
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

        # Concurrent deadlock / non-blocking reclaim check:
        # (a) Task A holds `c1.lock` while actively owning a cache user count (`_acquire_dev_cache`);
        #     `_reclaim_host_env_dev_caches!()` must skip `c1` lock-free without stalling
        #     `_HOST_ENV_CACHE_LOCK` and still drop `c2`.
        @lock c2.lock (c2.last_task = nothing)
        c1_held_ready = Channel{Nothing}(1)
        c1_held_release = Channel{Nothing}(1)
        t_c1_active = Threads.@spawn begin
            c_act = ext_cuda._acquire_dev_cache(envs1.GLs, DT)
            try
                @lock c_act.lock begin
                    put!(c1_held_ready, nothing)
                    take!(c1_held_release)
                end
            finally
                ext_cuda._release_dev_cache!(c_act)
            end
        end
        take!(c1_held_ready)
        try
            # Must complete immediately without waiting for `c1.lock`, skipping `c1` and dropping `c2`.
            ext_cuda._reclaim_host_env_dev_caches!()
            @test !c1.cleared && haskey(ext_cuda._HOST_ENV_DEV_CACHES, (c1.ctx_id, objectid(envs1.GLs), DT))
            @test c2.cleared && !haskey(ext_cuda._HOST_ENV_DEV_CACHES, (c2.ctx_id, objectid(envs2.GLs), DT))
        finally
            put!(c1_held_release, nothing)
        end
        wait(t_c1_active)
        # Re-populate `c2` for the raw-lock concurrency check below.
        MPSKit.leftenv(envs2, 1, ψ_gpu)
        c2 = ext_cuda._get_dev_cache(envs2.GLs, DT)
        @lock c2.lock (c2.last_task = nothing)

        # (b) Task A holds raw `c1.lock` (no active user count) and calls
        # `_collect_host_env_active_keys!` + `_host_env_pinned_staging_bytes()`, while Task B
        # runs `_reclaim_host_env_dev_caches!()` and drops `c2`. Wait up to 5 s until
        # `_HOST_ENV_CACHE_LOCK` is actually observed held so the test cannot pass vacuously.
        b_entered = Channel{Nothing}(1)
        t_reclaim = nothing
        saw_cache_lock_held = false
        all_nonneg = true
        reclaim_still_running = false
        @lock c1.lock begin
            t_reclaim = Threads.@spawn begin
                put!(b_entered, nothing)
                ext_cuda._reclaim_host_env_dev_caches!()
            end
            take!(b_entered)
            t0 = time()
            saw_at = 0.0
            while time() - t0 < 5.0
                if islocked(ext_cuda._HOST_ENV_CACHE_LOCK)
                    if !saw_cache_lock_held
                        saw_cache_lock_held = true
                        saw_at = time()
                    end
                    ext_cuda._collect_host_env_active_keys!(Set{Tuple{UInt, Int}}())
                    all_nonneg &= (ext_cuda._host_env_pinned_staging_bytes() >= 0)
                    time() - saw_at >= 0.02 && break
                end
                yield()
            end
            reclaim_still_running = !istaskdone(t_reclaim)
        end
        @test saw_cache_lock_held
        @test all_nonneg
        @test reclaim_still_running
        wait(t_reclaim)
        @test c2.cleared && !haskey(ext_cuda._HOST_ENV_DEV_CACHES, (c2.ctx_id, objectid(envs2.GLs), DT))

        compact_environments!(envs1; force = true)
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test isempty(@atomic :acquire ext_cuda._HOST_ENV_DEV_CACHES_SNAPSHOT.caches)
        @test ext_cuda._host_env_pinned_staging_bytes() == 0
    end

    @testset "Per-registration pin count (users), safe leak, LRU skip & capture" begin
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        rng = MersenneTwister(919)
        old_reg_ov = ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[]
        old_max_reg_ov = ext_cuda._HOST_ENV_MAX_REGISTERED_BYTES_OVERRIDE[]
        ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[] = true
        ext_cuda._unregister_all_host_ranges!()
        storage = HostEnvStorage(; disk = false)
        try
            # 1. `_clear_dev_slot_cache!(c; free = false, unregister_host = true)` preserves
            #    device buffers (`!_is_freed(s1.data)`) for both `protect_other_tasks` modes,
            #    and safely unregisters host ranges when `reg.users == 0`.
            for protect in (false, true)
                h_r = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
                DT_r = MPSKit._like_tensortype(typeof(h_r[1]), CuVecCF32)
                s1 = MPSKit._get_dev_slot(storage, h_r, 1, DT_r)
                c_r = ext_cuda._get_dev_cache(h_r, DT_r)
                reg0 = ext_cuda._host_env_registered_count()
                @test reg0 > 0
                @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                    delete!(ext_cuda._HOST_ENV_DEV_CACHES, (c_r.ctx_id, objectid(h_r), DT_r))
                    ext_cuda._sync_dev_caches_snapshot_locked!()
                end
                @test ext_cuda._clear_dev_slot_cache!(
                    c_r; free = false, unregister_host = true, protect_other_tasks = protect,
                )
                @test c_r.cleared
                @test !MPSKit._is_freed(s1.data)
                @test ext_cuda._host_env_registered_count() == 0
                @test ext_cuda._host_env_registered_bytes() == 0
            end

            # 2. Failed sync in `_clear_host_env_dev_caches_ext!` & `_reclaim_host_env_dev_caches!()`
            #    leaves device buffers unfreed (GC'd) while unpinned host ranges unregister safely.
            h_ce = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_ce = MPSKit._like_tensortype(typeof(h_ce[1]), CuVecCF32)
            s_ce = MPSKit._get_dev_slot(storage, h_ce, 1, DT_ce)
            @test ext_cuda._host_env_registered_count() > 0
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> true
            try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_ce, :left)]; unregister_host = true)
                end
            finally
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
            @test !MPSKit._is_freed(s_ce.data)
            @test ext_cuda._host_env_registered_count() == 0

            # 3. `partial_candidates` failed `partial_resync` updates `synced_ctxs[ctx] = false`
            #    so unpinned device buffers are NOT freed after a failed resync.
            h_pr1 = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_pr = MPSKit._like_tensortype(typeof(h_pr1[1]), CuVecCF32)
            s_pr1 = MPSKit._get_dev_slot(storage, h_pr1, 1, DT_pr)
            s_pr2 = MPSKit._get_dev_slot(storage, h_pr1, 2, DT_pr)
            c_pr = ext_cuda._get_dev_cache(h_pr1, DT_pr)
            wait(Threads.@spawn MPSKit._get_dev_slot(storage, h_pr1, 2, DT_pr))
            MPSKit._with_reclaim_pins(s_pr1) do
                st = MPSKit._current_reclaim_pin_stacks()
                MPSKit._push_pin_stack!(st, 1)
                resync_hit = Ref(false)
                ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = (c_h, phase) -> begin
                    if phase === :reclaim_done
                        wait(Threads.@spawn MPSKit._get_dev_slot(storage, h_pr1, 1, DT_pr))
                        ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = ctx_arg -> (ctx_arg == c_pr.ctx)
                    elseif phase === :partial_resync && c_h === c_pr
                        resync_hit[] = true
                    end
                    return nothing
                end
                try
                    MPSKit.Defaults._with_test_hooks() do
                        MPSKit.reclaim_gpu_caches!()
                    end
                finally
                    ext_cuda._RECLAIM_AFTER_SYNC_HOOK[] = nothing
                    ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
                    MPSKit._push_pin_stack!(st, -1)
                end
                @test resync_hit[]
                @test !MPSKit._is_freed(s_pr1.data)
                @test !MPSKit._is_freed(s_pr2.data)
            end
            MPSKit.reclaim_gpu_caches!()
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
            @test ext_cuda._host_env_registered_count() == 0

            # 4. In-flight pin blocks ALL unregister paths (drain, owner, all, vector) AND
            #    the last unpin immediately unregisters a retired entry (A1/A2/A3).
            ctx_p = CUDA.context()
            ctx_p_id = ext_cuda._gemm_ctx_id(ctx_p)
            d_pin = randn(rng, ComplexF32, 16384)
            reg_p = ext_cuda._try_register_host_vector!(d_pin, UInt(701), ctx_p, ctx_p_id)
            @test reg_p !== nothing
            @test reg_p.users == 1
            @test reg_p.pinned_data === d_pin
            @test ext_cuda._host_env_registered_count() == 1

            # Mark retired via every unregister path; none may remove it while `users == 1`.
            @test ext_cuda._unregister_host_ranges_for_owner!(UInt(701)) == 0
            @test (@atomic reg_p.retired)
            @atomic reg_p.retired = false
            @test ext_cuda._unregister_all_host_ranges!() == 0
            @test (@atomic reg_p.retired)
            @atomic reg_p.retired = false
            ext_cuda._unregister_host_vector!(d_pin)
            @test (@atomic reg_p.retired)
            # A3: retired-flag storm check — actually trigger `_drain_retired_host_registrations!`
            # slow-path scan with the flag armed and confirm it clears to `false` without dropping `reg_p`.
            ext_cuda._HOST_ENV_REG_RETIRED_FLAG[] = true
            @test ext_cuda._drain_retired_host_registrations!() == 0
            @test ext_cuda._host_env_registered_count() == 1
            @test !reg_p.unregistered
            @test (@atomic reg_p.retired)
            @test !ext_cuda._HOST_ENV_REG_RETIRED_FLAG[]
            # A6: attempting to re-register a retired-and-pinned entry returns `nothing` immediately
            # without dropping or duplicating the existing entry.
            @test ext_cuda._try_register_host_vector!(d_pin, UInt(701), ctx_p, ctx_p_id) === nothing
            @test ext_cuda._host_env_registered_count() == 1
            @test reg_p.users == 1

            # Last unpin clears strong ref and unregisters the retired entry in place.
            ext_cuda._unpin_host_reg!(reg_p)
            @test reg_p.users == 0
            @test reg_p.pinned_data === nothing
            @test reg_p.unregistered
            @test ext_cuda._host_env_registered_count() == 0
            @test ext_cuda._host_env_registered_bytes() == 0

            # 5. Cross-cache LRU eviction during active async DMA skips pinned entry (A1/A2/A7).
            d_lru_a = randn(rng, ComplexF32, 16384)
            d_lru_b = randn(rng, ComplexF32, 16384)
            nb_lru = sizeof(d_lru_a)
            ext_cuda._HOST_ENV_MAX_REGISTERED_BYTES_OVERRIDE[] = Int64(nb_lru)
            try
                h_lru_a = [TensorMap(d_lru_a, ℂ^128 ← ℂ^128)]
                DT_lru = MPSKit._like_tensortype(typeof(h_lru_a[1]), CuVecCF32)
                b_evicted_reg = Ref{Any}(nothing)
                hook_ran = Ref(false)
                ext_cuda._HOST_ENV_DMA_BEFORE_SYNC_HOOK[] = (_, _, target) -> begin
                    if !hook_ran[] && target isa ext_cuda._RegisteredHostRange
                        hook_ran[] = true
                        # Concurrent task hits `max_reg` trying to register `d_lru_b` on same ctx.
                        b_evicted_reg[] = fetch(Threads.@spawn begin
                            CUDA.context!(ctx_p)
                            ext_cuda._try_register_host_vector!(d_lru_b, UInt(802), ctx_p, ctx_p_id)
                        end)
                        @test target.users == 1
                        @test !target.unregistered
                        @test ext_cuda._host_env_registered_count() == 1
                    end
                    return nothing
                end
                try
                    MPSKit.Defaults._with_test_hooks() do
                        MPSKit._get_dev_slot(storage, h_lru_a, 1, DT_lru)
                    end
                finally
                    ext_cuda._HOST_ENV_DMA_BEFORE_SYNC_HOOK[] = nothing
                end
                @test hook_ran[]
                @test b_evicted_reg[] === nothing
                @test ext_cuda._host_env_registered_count() == 1
                # After DMA completes and unpins, `d_lru_b` can now evict `d_lru_a` cleanly.
                reg_b = ext_cuda._try_register_host_vector!(d_lru_b, UInt(802), ctx_p, ctx_p_id)
                @test reg_b !== nothing
                ext_cuda._unpin_host_reg!(reg_b)
                @test ext_cuda._host_env_registered_count() == 1
                @test ext_cuda._host_env_registered_bytes() == nb_lru
                ext_cuda._unregister_all_host_ranges!()
                @test ext_cuda._host_env_registered_count() == 0
            finally
                ext_cuda._HOST_ENV_MAX_REGISTERED_BYTES_OVERRIDE[] = old_max_reg_ov
            end

            # 6. Throw mid-BlockTensorMap staging (A5): recovery sync succeeds and unpins earlier blocks!
            V_sum_bt = SumSpace(ℂ^128, ℂ^128)
            bt_src = BlockTensorMap(randn(rng, ComplexF32, V_sum_bt ← V_sum_bt))
            DT_bt = MPSKit._like_tensortype(typeof(bt_src), CuVecCF32)
            bt_dst = DT_bt(undef, space(bt_src))
            h_bt_owner = [bt_src]
            c_bt = ext_cuda._acquire_dev_cache(h_bt_owner, DT_bt)
            mid_thrown = Ref(false)
            ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = (_, _, d_arg) -> begin
                if !mid_thrown[] && d_arg === parent(bt_src)[2].data
                    mid_thrown[] = true
                    error("synthetic mid-BlockTensorMap throw")
                end
                return nothing
            end
            bt_err = try
                MPSKit.Defaults._with_test_hooks() do
                    @lock c_bt.lock begin
                        ext_cuda._copy_host_to_dev_sync_locked_impl!(c_bt, bt_dst, bt_src)
                    end
                end
                nothing
            catch e
                e
            finally
                ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = nothing
                ext_cuda._release_dev_cache!(c_bt)
            end
            @test mid_thrown[]
            @test bt_err isa ErrorException
            # Block 1 was pinned before block 2 threw; A5 recovery sync succeeded so block 1 is unpinned.
            # Throwing insert hook also unregistered block 2's raw `CUDA.HostMemory` handle cleanly.
            @test ext_cuda._host_env_registered_count() >= 1
            @test all(r -> r.users == 0 && r.pinned_data === nothing, values(ext_cuda._HOST_ENV_REG_MAP))
            ext_cuda._unregister_all_host_ranges!()
            @test ext_cuda._host_env_registered_count() == 0
            @test ext_cuda._HOST_ENV_REG_COUNT[] == 0
            @test ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0
            # Verify block 2's backing vector did NOT leak a driver registration.
            reg_bt2_check = ext_cuda._try_register_host_vector!(parent(bt_src)[2].data, UInt(803), ctx_p, ctx_p_id)
            @test reg_bt2_check !== nothing
            ext_cuda._unpin_host_reg!(reg_bt2_check)
            ext_cuda._unregister_all_host_ranges!()
            @test ext_cuda._HOST_ENV_REG_COUNT[] == 0
            @test ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0

            # 7. Failed DMA sync leaks pin safely and retains strong ref `pinned_data` (A1/A5).
            d_leak = randn(rng, ComplexF32, 16384)
            h_leak = [TensorMap(d_leak, ℂ^128 ← ℂ^128)]
            DT_leak = MPSKit._like_tensortype(typeof(h_leak[1]), CuVecCF32)
            ext_cuda._HOST_ENV_DMA_BEFORE_SYNC_HOOK[] = (_, _, _) -> begin
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> true
                return nothing
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    MPSKit._get_dev_slot(storage, h_leak, 1, DT_leak)
                end
            finally
                ext_cuda._HOST_ENV_DMA_BEFORE_SYNC_HOOK[] = nothing
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test ext_cuda._host_env_registered_count() == 1
            reg_leak = only(values(ext_cuda._HOST_ENV_REG_MAP))
            @test reg_leak.users == 1
            @test reg_leak.pinned_data === d_leak
            @test !reg_leak.unregistered
            # Cannot unregister while leaked pin is live; retired flag does not storm.
            @test ext_cuda._unregister_all_host_ranges!() == 0
            @test ext_cuda._host_env_registered_count() == 1
            @test !ext_cuda._HOST_ENV_REG_RETIRED_FLAG[]
            # Clean up test leak via explicit sync + unpin so subsequent tests start empty.
            CUDA.synchronize()
            ext_cuda._unpin_host_reg!(reg_leak)
            @test ext_cuda._host_env_registered_count() == 0
            @test ext_cuda._host_env_registered_bytes() == 0

            # 8. Dead-ctx drain drops even a leaked entry and releases its strong ref.
            ctx_dead = CUDA.CuContext(CUDA.device())
            dead_destroyed = false
            try
                ctx_dead_id = ext_cuda._gemm_ctx_id(ctx_dead)
                d_dead = randn(rng, ComplexF32, 16384)
                reg_dead = CUDA.context!(ctx_dead) do
                    ext_cuda._try_register_host_vector!(d_dead, UInt(901), ctx_dead, ctx_dead_id)
                end
                @test reg_dead !== nothing && reg_dead.users == 1 && reg_dead.pinned_data === d_dead
                CUDA.context!(ctx_p)
                CUDA.unsafe_destroy!(ctx_dead)
                dead_destroyed = true
                @test ext_cuda._unregister_all_host_ranges!() == 1
                @test reg_dead.unregistered
                @test reg_dead.pinned_data === nothing
                @test ext_cuda._host_env_registered_count() == 0
            finally
                CUDA.context!(ctx_p)
                dead_destroyed || CUDA.unsafe_destroy!(ctx_dead)
            end

            # 9. Stream capture skips `CUDA.unregister` and keeps `unregistered == false` + retired (A4).
            d_cap = randn(rng, ComplexF32, 16384)
            reg_cap = ext_cuda._try_register_host_vector!(d_cap, UInt(902), ctx_p, ctx_p_id)
            @test reg_cap !== nothing
            ext_cuda._unpin_host_reg!(reg_cap)
            @test reg_cap.users == 0
            cap_st = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
            cap_res_ref = Ref(-1)
            ext_cuda._cuda_capture(cap_st, CUDA.STREAM_CAPTURE_MODE_RELAXED) do
                cap_res_ref[] = ext_cuda._unregister_all_host_ranges!()
            end
            @test cap_res_ref[] == 0
            @test !reg_cap.unregistered
            @test (@atomic reg_cap.retired)
            @test ext_cuda._HOST_ENV_REG_RETIRED_FLAG[]
            @test ext_cuda._host_env_registered_count() == 1
            # Once capture ends, drain unregisters it cleanly.
            @test ext_cuda._drain_retired_host_registrations!() == 1
            @test reg_cap.unregistered
            @test ext_cuda._host_env_registered_count() == 0

            # 10. Post-insert `dup` and `existing` pinned overwrite in `_try_register_host_vector!` (A2/A7).
            d_al1 = randn(rng, ComplexF32, 16384)
            d_al2 = randn(rng, ComplexF32, 16384)
            ctx_b = CUDA.CuContext(CUDA.device())
            CUDA.context!(ctx_p)
            try
                ctx_b_id = ext_cuda._gemm_ctx_id(ctx_b)
                r1 = ext_cuda._try_register_host_vector!(d_al1, UInt(301), ctx_b, ctx_b_id)
                @test r1 !== nothing && r1.users == 1
                al1_ptr = GC.@preserve d_al1 UInt(pointer(d_al1))
                al2_ptr = GC.@preserve d_al2 UInt(pointer(d_al2))
                ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = (key_arg, _, _) -> begin
                    @lock ext_cuda._HOST_ENV_REG_LOCK begin
                        delete!(ext_cuda._HOST_ENV_REG_MAP, (ctx_b_id, al1_ptr))
                        ext_cuda._HOST_ENV_REG_MAP[key_arg] = r1
                    end
                    return nothing
                end
                # `r1` is pinned (`users == 1`): overwrite must be blocked.
                r_blocked = try
                    MPSKit.Defaults._with_test_hooks() do
                        ext_cuda._try_register_host_vector!(d_al2, UInt(302), ctx_p, ctx_p_id)
                    end
                finally
                    ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = nothing
                end
                @test r_blocked === nothing
                @test r1.users == 1 && !r1.unregistered
                # Restore `r1` to its original `(ctx_b_id, al1_ptr)` key before unpinning so the
                # next call misses in the pre-insert lookup and hits the live post-insert overwrite.
                @lock ext_cuda._HOST_ENV_REG_LOCK begin
                    delete!(ext_cuda._HOST_ENV_REG_MAP, (ctx_p_id, al2_ptr))
                    ext_cuda._HOST_ENV_REG_MAP[(ctx_b_id, al1_ptr)] = r1
                end
                # Unpin `r1` so it is now unpinned; aliased overwrite succeeds and unregisters `r1`.
                ext_cuda._unpin_host_reg!(r1)
                @test r1.users == 0
                r1_live_in_hook = Ref(false)
                ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = (key_arg, _, _) -> begin
                    @lock ext_cuda._HOST_ENV_REG_LOCK begin
                        r1_live_in_hook[] = !r1.unregistered &&
                            get(ext_cuda._HOST_ENV_REG_MAP, (ctx_b_id, al1_ptr), nothing) === r1
                        delete!(ext_cuda._HOST_ENV_REG_MAP, (ctx_b_id, al1_ptr))
                        ext_cuda._HOST_ENV_REG_MAP[key_arg] = r1
                    end
                    return nothing
                end
                r2 = try
                    MPSKit.Defaults._with_test_hooks() do
                        ext_cuda._try_register_host_vector!(d_al2, UInt(302), ctx_p, ctx_p_id)
                    end
                finally
                    ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = nothing
                end
                @test r1_live_in_hook[]
                @test r2 !== nothing && r2.users == 1 && r2.pinned_data === d_al2
                @test r1.unregistered
                ext_cuda._unpin_host_reg!(r2)
                ext_cuda._unregister_all_host_ranges!()
                @test ext_cuda._host_env_registered_count() == 0
                @test ext_cuda._host_env_registered_bytes() == 0
                @test ext_cuda._HOST_ENV_REG_COUNT[] == 0
                @test ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0
            finally
                CUDA.context!(ctx_p)
                ext_cuda._unregister_all_host_ranges!()
                CUDA.unsafe_destroy!(ctx_b)
            end

            # 11. `_maybe_prefetch_next!` non-alloc & alloc error recovery (uses `pf_pinned`).
            h_pf = [
                randn(rng, ComplexF32, ℂ^32 ← ℂ^32),
                randn(rng, ComplexF32, ℂ^32 ← ℂ^32),
                randn(rng, ComplexF32, ℂ^32 ← ℂ^32),
            ]
            DT_pf = MPSKit._like_tensortype(typeof(h_pf[1]), CuVecCF32)
            MPSKit._get_dev_slot(storage, h_pf, 1, DT_pf)
            c_pf = ext_cuda._get_dev_cache(h_pf, DT_pf)
            probe_ev = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
            pf_hook_called = Ref(false)
            ext_cuda._HOST_ENV_PREFETCH_HOOK[] = (c_arg, nk_arg, cs_arg) -> begin
                if c_arg === c_pf && nk_arg == 3
                    pf_hook_called[] = true
                    CUDA.record(probe_ev, cs_arg)
                    error("synthetic prefetch exception")
                end
                return nothing
            end
            pf_err = try
                MPSKit.Defaults._with_test_hooks() do
                    MPSKit._get_dev_slot(storage, h_pf, 2, DT_pf)
                end
                nothing
            catch e
                e
            finally
                ext_cuda._HOST_ENV_PREFETCH_HOOK[] = nothing
            end
            @test pf_hook_called[]
            @test pf_err isa ErrorException
            @test c_pf.pf_key == 0 && c_pf.apk[] == 0
            @test !c_pf.pf_busy && !c_pf.pf_pinned_busy
            @test CUDA.isdone(probe_ev)
            @test Array(MPSKit._get_dev_slot(storage, h_pf, 3, DT_pf).data) == Array(h_pf[3].data)

            # Non-alloc exception with copy-stream sync failure unlinks `pf_val`/`pf_pinned`.
            h_pf_ns = [
                randn(rng, ComplexF32, ℂ^32 ← ℂ^32),
                randn(rng, ComplexF32, ℂ^32 ← ℂ^32),
                randn(rng, ComplexF32, ℂ^32 ← ℂ^32),
            ]
            MPSKit._get_dev_slot(storage, h_pf_ns, 1, DT_pf)
            c_pf_ns = ext_cuda._get_dev_cache(h_pf_ns, DT_pf)
            ext_cuda._HOST_ENV_PREFETCH_HOOK[] = (c_arg, nk_arg, _) -> begin
                if c_arg === c_pf_ns && nk_arg == 3
                    ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> true
                    error("synthetic prefetch non-alloc fail with unsynced stream")
                end
                return nothing
            end
            pf_ns_err = try
                MPSKit.Defaults._with_test_hooks() do
                    MPSKit._get_dev_slot(storage, h_pf_ns, 2, DT_pf)
                end
                nothing
            catch e
                e
            finally
                ext_cuda._HOST_ENV_PREFETCH_HOOK[] = nothing
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test pf_ns_err isa ErrorException
            @test c_pf_ns.pf_key == 0 && c_pf_ns.apk[] == 0
            @test c_pf_ns.pf_val === nothing && c_pf_ns.pf_pinned === nothing
            sync_bytes_ns = c_pf_ns.sync_pinned === nothing ? Int64(0) : Int64(length(c_pf_ns.sync_pinned.data))
            @test c_pf_ns.staging_pinned_bytes[] == sync_bytes_ns
            @test !c_pf_ns.pf_busy && !c_pf_ns.pf_pinned_busy && !c_pf_ns.pf_need_use_wait

            # Alloc-error recovery in `_maybe_prefetch_next!`.
            h_pf_al = [
                randn(rng, ComplexF32, ℂ^32 ← ℂ^32),
                randn(rng, ComplexF32, ℂ^32 ← ℂ^32),
                randn(rng, ComplexF32, ℂ^32 ← ℂ^32),
            ]
            MPSKit._get_dev_slot(storage, h_pf_al, 1, DT_pf)
            c_pf_al = ext_cuda._get_dev_cache(h_pf_al, DT_pf)
            ext_cuda._HOST_ENV_PREFETCH_HOOK[] = (c_arg, nk_arg, _) -> begin
                c_arg === c_pf_al && nk_arg == 3 && throw(CUDA.OutOfGPUMemoryError(1))
                return nothing
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    @test Array(MPSKit._get_dev_slot(storage, h_pf_al, 2, DT_pf).data) == Array(h_pf_al[2].data)
                end
            finally
                ext_cuda._HOST_ENV_PREFETCH_HOOK[] = nothing
            end
            @test c_pf_al.pf_key == 0 && c_pf_al.apk[] == 0
            @test !c_pf_al.pf_busy && !c_pf_al.pf_pinned_busy
            @test c_pf_al.pf_val !== nothing

            # 12. A5 transient first sync failure -> recovery sync success (`_sync_and_unpin_reg!` & `_sync_and_unpin_regs!`).
            d_rec = randn(rng, ComplexF32, 16384)
            h_rec = [TensorMap(d_rec, ℂ^128 ← ℂ^128)]
            DT_rec = MPSKit._like_tensortype(typeof(h_rec[1]), CuVecCF32)
            rec_sync_calls = Ref(0)
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> begin
                rec_sync_calls[] += 1
                return rec_sync_calls[] == 1
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    @test Array(MPSKit._get_dev_slot(storage, h_rec, 1, DT_rec).data) == Array(d_rec)
                end
            finally
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test rec_sync_calls[] == 2
            @test ext_cuda._host_env_registered_count() == 1
            reg_rec = only(values(ext_cuda._HOST_ENV_REG_MAP))
            @test reg_rec.users == 0 && reg_rec.pinned_data === nothing
            ext_cuda._unregister_all_host_ranges!()
            @test ext_cuda._HOST_ENV_REG_COUNT[] == 0 && ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0

            bt_rec = BlockTensorMap(randn(rng, ComplexF32, V_sum_bt ← V_sum_bt))
            h_bt_rec = [bt_rec]
            rec_bt_sync_calls = Ref(0)
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> begin
                rec_bt_sync_calls[] += 1
                return rec_bt_sync_calls[] == 1
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    s_bt_rec = MPSKit._get_dev_slot(storage, h_bt_rec, 1, DT_bt)
                    @test Array(parent(s_bt_rec)[1].data) == Array(parent(bt_rec)[1].data)
                end
            finally
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test rec_bt_sync_calls[] == 2
            n_bt_rec = length(parent(bt_rec))
            @test ext_cuda._host_env_registered_count() == n_bt_rec
            @test all(r -> r.users == 0 && r.pinned_data === nothing, values(ext_cuda._HOST_ENV_REG_MAP))
            ext_cuda._unregister_all_host_ranges!()
            @test ext_cuda._HOST_ENV_REG_COUNT[] == 0 && ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0

            # 13. Post-insert `dup` branch (`registration.jl` concurrent same-vector insert).
            d_dup_other = randn(rng, ComplexF32, 16384)
            d_dup = randn(rng, ComplexF32, 16384)
            r_dup_other = ext_cuda._try_register_host_vector!(d_dup_other, UInt(401), ctx_p, ctx_p_id)
            @test r_dup_other !== nothing
            ext_cuda._unpin_host_reg!(r_dup_other)
            @lock ext_cuda._HOST_ENV_REG_LOCK begin
                ext_cuda._remove_reg_entry_locked!((ctx_p_id, r_dup_other.ptr), r_dup_other)
            end
            dup_ptr = GC.@preserve d_dup UInt(pointer(d_dup))
            nb_dup = sizeof(d_dup)
            r_sim_dup = ext_cuda._RegisteredHostRange(
                ctx_p, ctx_p_id, dup_ptr + UInt(1), nb_dup, r_dup_other.mem, WeakRef(d_dup),
                UInt(401), false, true, false, 0, nothing, UInt64(1),
            )
            sim_unregistered = false
            GC.@preserve d_dup_other begin
                try
                    dup_hook_ran = Ref(false)
                    ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = (key_arg, _, _) -> begin
                        dup_hook_ran[] = true
                        @lock ext_cuda._HOST_ENV_REG_LOCK begin
                            ext_cuda._HOST_ENV_REG_MAP[key_arg] = r_sim_dup
                            Threads.atomic_add!(ext_cuda._HOST_ENV_REG_TOTAL_BYTES, Int64(nb_dup))
                            Threads.atomic_add!(ext_cuda._HOST_ENV_REG_COUNT, 1)
                        end
                        return nothing
                    end
                    r_dup = try
                        MPSKit.Defaults._with_test_hooks() do
                            ext_cuda._try_register_host_vector!(d_dup, UInt(402), ctx_p, ctx_p_id)
                        end
                    finally
                        ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = nothing
                    end
                    @test dup_hook_ran[]
                    @test r_dup === r_sim_dup
                    @test r_dup.users == 1 && r_dup.pinned_data === d_dup
                    @test ext_cuda._HOST_ENV_REG_COUNT[] == 1
                    ext_cuda._unpin_host_reg!(r_dup)
                    @test r_dup.users == 0 && r_dup.pinned_data === nothing
                    @test ext_cuda._unregister_all_host_ranges!() == 1
                    sim_unregistered = true
                    @test r_sim_dup.unregistered
                    @test ext_cuda._HOST_ENV_REG_COUNT[] == 0 && ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0
                finally
                    if !sim_unregistered
                        @lock ext_cuda._HOST_ENV_REG_LOCK begin
                            if get(ext_cuda._HOST_ENV_REG_MAP, (ctx_p_id, dup_ptr), nothing) === r_sim_dup
                                ext_cuda._remove_reg_entry_locked!((ctx_p_id, dup_ptr), r_sim_dup)
                            end
                            r_sim_dup.unregistered || ext_cuda._unregister_raw_mem_locked!(r_dup_other.mem, ctx_p)
                        end
                    end
                end
            end
            # Confirm `d_dup`'s freshly registered `mem` was cleaned up in the `dup` branch.
            r_dup_fresh = ext_cuda._try_register_host_vector!(d_dup, UInt(403), ctx_p, ctx_p_id)
            @test r_dup_fresh !== nothing
            ext_cuda._unpin_host_reg!(r_dup_fresh)
            ext_cuda._unregister_all_host_ranges!()
            @test ext_cuda._HOST_ENV_REG_COUNT[] == 0 && ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0

            # 14. Multi-pin refcounting (`users`: 2 -> 1 -> 0).
            d_mp = randn(rng, ComplexF32, 16384)
            reg_mp1 = ext_cuda._try_register_host_vector!(d_mp, UInt(501), ctx_p, ctx_p_id)
            reg_mp2 = ext_cuda._try_register_host_vector!(d_mp, UInt(501), ctx_p, ctx_p_id)
            @test reg_mp1 !== nothing && reg_mp2 === reg_mp1
            @test reg_mp1.users == 2 && reg_mp1.pinned_data === d_mp
            ext_cuda._unregister_host_vector!(d_mp)
            @test (@atomic reg_mp1.retired) && !reg_mp1.unregistered
            @test ext_cuda._host_env_registered_count() == 1
            ext_cuda._unpin_host_reg!(reg_mp1)
            @test reg_mp1.users == 1 && reg_mp1.pinned_data === d_mp && !reg_mp1.unregistered
            @test ext_cuda._host_env_registered_count() == 1
            ext_cuda._unpin_host_reg!(reg_mp1)
            @test reg_mp1.users == 0 && reg_mp1.pinned_data === nothing && reg_mp1.unregistered
            @test ext_cuda._HOST_ENV_REG_COUNT[] == 0 && ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0

            # 15. A4 `CuError` unregister failure keeps entry retired without flag storm.
            d_cu = randn(rng, ComplexF32, 16384)
            d_cu_ok = randn(rng, ComplexF32, 16384)
            reg_cu = ext_cuda._try_register_host_vector!(d_cu, UInt(601), ctx_p, ctx_p_id)
            reg_cu_ok = ext_cuda._try_register_host_vector!(d_cu_ok, UInt(601), ctx_p, ctx_p_id)
            @test reg_cu !== nothing && reg_cu_ok !== nothing
            ext_cuda._unpin_host_reg!(reg_cu)
            ext_cuda._unpin_host_reg!(reg_cu_ok)
            ext_cuda._HOST_ENV_UNREGISTER_FAIL_HOOK[] = r -> (r === reg_cu)
            try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._unregister_host_vector!(d_cu)
                    @test !reg_cu.unregistered
                    @test (@atomic reg_cu.retired)
                    @test !ext_cuda._HOST_ENV_REG_RETIRED_FLAG[]
                    @test ext_cuda._host_env_registered_count() == 2
                    reg_ok_hit = ext_cuda._try_register_host_vector!(d_cu_ok, UInt(601), ctx_p, ctx_p_id)
                    @test reg_ok_hit === reg_cu_ok
                    @test !ext_cuda._HOST_ENV_REG_RETIRED_FLAG[]
                    ext_cuda._unpin_host_reg!(reg_ok_hit)
                end
            finally
                ext_cuda._HOST_ENV_UNREGISTER_FAIL_HOOK[] = nothing
            end
            @test ext_cuda._unregister_all_host_ranges!() == 2
            @test reg_cu.unregistered && reg_cu_ok.unregistered
            @test ext_cuda._HOST_ENV_REG_COUNT[] == 0 && ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0

            # 16. D2H direct-DMA pin/unpin path (`TensorMap` & `BlockTensorMap`).
            d_d2h = randn(rng, ComplexF32, 16384)
            h_d2h = [TensorMap(d_d2h, ℂ^128 ← ℂ^128)]
            DT_d2h = MPSKit._like_tensortype(typeof(h_d2h[1]), CuVecCF32)
            dev_d2h = adapt(CuVecCF32, TensorMap(randn(rng, ComplexF32, 16384), ℂ^128 ← ℂ^128))
            d2h_target = Ref{Any}(nothing)
            d2h_users_during = Ref(0)
            d2h_pinned_same = Ref(false)
            ext_cuda._HOST_ENV_DMA_BEFORE_SYNC_HOOK[] = (_, _, target) -> begin
                if target isa ext_cuda._RegisteredHostRange
                    d2h_target[] = target
                    d2h_users_during[] = target.users
                    d2h_pinned_same[] = (target.pinned_data === d_d2h)
                end
                return nothing
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    MPSKit._set_dev_slot!(storage, h_d2h, 1, dev_d2h)
                end
            finally
                ext_cuda._HOST_ENV_DMA_BEFORE_SYNC_HOOK[] = nothing
            end
            @test d2h_target[] isa ext_cuda._RegisteredHostRange
            @test d2h_users_during[] == 1 && d2h_pinned_same[]
            @test d2h_target[].users == 0 && d2h_target[].pinned_data === nothing
            @test Array(h_d2h[1].data) == Array(dev_d2h.data)
            MPSKit._free_temp_gpu_tensor!(dev_d2h)

            bt_d2h_h = BlockTensorMap(randn(rng, ComplexF32, V_sum_bt ← V_sum_bt))
            h_bt_d2h = [bt_d2h_h]
            bt_d2h_dev = adapt(CuVecCF32, BlockTensorMap(randn(rng, ComplexF32, V_sum_bt ← V_sum_bt)))
            bt_d2h_targets = Ref{Any}(nothing)
            bt_d2h_users_during = Int[]
            ext_cuda._HOST_ENV_DMA_BEFORE_SYNC_HOOK[] = (_, _, target) -> begin
                if target isa Vector{ext_cuda._RegisteredHostRange}
                    bt_d2h_targets[] = copy(target)
                    append!(bt_d2h_users_during, [r.users for r in target])
                end
                return nothing
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    MPSKit._set_dev_slot!(storage, h_bt_d2h, 1, bt_d2h_dev)
                end
            finally
                ext_cuda._HOST_ENV_DMA_BEFORE_SYNC_HOOK[] = nothing
            end
            n_bt_d2h = length(parent(bt_d2h_h))
            @test bt_d2h_targets[] !== nothing && length(bt_d2h_targets[]) == n_bt_d2h
            @test bt_d2h_users_during == fill(1, n_bt_d2h)
            @test all(r -> r.users == 0 && r.pinned_data === nothing, bt_d2h_targets[])
            @test all(i -> Array(parent(h_bt_d2h[1])[i].data) == Array(parent(bt_d2h_dev)[i].data), eachindex(parent(bt_d2h_h)))
            c_bt_d2h = ext_cuda._get_dev_cache(h_bt_d2h, DT_bt)
            @test c_bt_d2h.stage_regs !== nothing && isempty(c_bt_d2h.stage_regs)
            MPSKit._free_temp_gpu_tensor!(bt_d2h_dev)
            MPSKit.reclaim_gpu_caches!()
            ext_cuda._unregister_all_host_ranges!()
            @test ext_cuda._HOST_ENV_REG_COUNT[] == 0 && ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0

            # 17. 2-entry LRU eviction ordering (snapshot `last_touch` under lock).
            d_ord1 = randn(rng, ComplexF32, 16384)
            d_ord2 = randn(rng, ComplexF32, 16384)
            d_ord3 = randn(rng, ComplexF32, 16384)
            nb_ord = sizeof(d_ord1)
            ext_cuda._HOST_ENV_MAX_REGISTERED_BYTES_OVERRIDE[] = Int64(2 * nb_ord)
            try
                r_ord1 = ext_cuda._try_register_host_vector!(d_ord1, UInt(710), ctx_p, ctx_p_id)
                r_ord2 = ext_cuda._try_register_host_vector!(d_ord2, UInt(710), ctx_p, ctx_p_id)
                @test r_ord1 !== nothing && r_ord2 !== nothing
                ext_cuda._unpin_host_reg!(r_ord1)
                ext_cuda._unpin_host_reg!(r_ord2)
                # Touch `d_ord1` so `d_ord2` becomes the least recently used entry.
                r_ord1_hit = ext_cuda._try_register_host_vector!(d_ord1, UInt(710), ctx_p, ctx_p_id)
                @test r_ord1_hit === r_ord1
                ext_cuda._unpin_host_reg!(r_ord1_hit)
                @test r_ord2.last_touch < r_ord1.last_touch
                r_ord3 = ext_cuda._try_register_host_vector!(d_ord3, UInt(710), ctx_p, ctx_p_id)
                @test r_ord3 !== nothing
                ext_cuda._unpin_host_reg!(r_ord3)
                @test r_ord2.unregistered
                @test !r_ord1.unregistered
                @test !r_ord3.unregistered
                @test ext_cuda._host_env_registered_count() == 2
                @test ext_cuda._unregister_all_host_ranges!() == 2
                @test ext_cuda._HOST_ENV_REG_COUNT[] == 0 && ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0
            finally
                ext_cuda._HOST_ENV_MAX_REGISTERED_BYTES_OVERRIDE[] = old_max_reg_ov
                ext_cuda._unregister_all_host_ranges!()
            end

            # 18. Non-`CuError` throw from `_HOST_ENV_UNREGISTER_FAIL_HOOK` re-arms `_HOST_ENV_REG_RETIRED_FLAG`.
            d_nc1 = randn(rng, ComplexF32, 16384)
            d_nc2 = randn(rng, ComplexF32, 16384)
            r_nc1 = ext_cuda._try_register_host_vector!(d_nc1, UInt(720), ctx_p, ctx_p_id)
            r_nc2 = ext_cuda._try_register_host_vector!(d_nc2, UInt(720), ctx_p, ctx_p_id)
            @test r_nc1 !== nothing && r_nc2 !== nothing
            ext_cuda._unpin_host_reg!(r_nc1)
            ext_cuda._unpin_host_reg!(r_nc2)
            ext_cuda._HOST_ENV_UNREGISTER_FAIL_HOOK[] = r -> (r === r_nc1 && error("synthetic non-CuError"))
            nc_err = try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._unregister_all_host_ranges!()
                end
                nothing
            catch e
                e
            finally
                ext_cuda._HOST_ENV_UNREGISTER_FAIL_HOOK[] = nothing
            end
            @test nc_err isa ErrorException
            @test ext_cuda._HOST_ENV_REG_RETIRED_FLAG[]
            @test !r_nc1.unregistered
            @test ext_cuda._drain_retired_host_registrations!() <= 2
            @test ext_cuda._unregister_all_host_ranges!() >= 0
            @test r_nc1.unregistered && r_nc2.unregistered
            @test ext_cuda._HOST_ENV_REG_COUNT[] == 0 && ext_cuda._HOST_ENV_REG_TOTAL_BYTES[] == 0
        finally
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            ext_cuda._HOST_ENV_DMA_BEFORE_SYNC_HOOK[] = nothing
            ext_cuda._HOST_ENV_PREFETCH_HOOK[] = nothing
            ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = nothing
            ext_cuda._HOST_ENV_UNREGISTER_FAIL_HOOK[] = nothing
            ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[] = old_reg_ov
            ext_cuda._HOST_ENV_MAX_REGISTERED_BYTES_OVERRIDE[] = old_max_reg_ov
            MPSKit.reclaim_gpu_caches!()
            ext_cuda._unregister_all_host_ranges!()
        end
    end

end
