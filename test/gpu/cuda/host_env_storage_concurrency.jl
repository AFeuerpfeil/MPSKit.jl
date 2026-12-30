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

    @testset "Host-range preservation across failed syncs" begin
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        rng = MersenneTwister(919)
        old_reg_ov = ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[]
        ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[] = true
        ext_cuda._unregister_all_host_ranges!()
        storage = HostEnvStorage(; disk = false)
        try
            # 1. `_clear_dev_slot_cache!(c; free = false, unregister_host = true)` preserves
            #    registered host ranges and leaves `val1.data` unfreed for both `protect_other_tasks`.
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
                    c_r; free = false, unregister_host = true, protect_other_tasks = protect
                )
                @test c_r.cleared
                @test !MPSKit._is_freed(s1.data)
                @test ext_cuda._host_env_registered_count() == reg0
                @test haskey(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS, c_r.ctx)
                MPSKit.reclaim_gpu_caches!()
                @test ext_cuda._host_env_registered_count() == 0
                @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
                @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)
            end

            # 2. `_clear_host_env_dev_caches_ext!` skips unregistering when context sync fails.
            h_ce = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_ce = MPSKit._like_tensortype(typeof(h_ce[1]), CuVecCF32)
            s_ce = MPSKit._get_dev_slot(storage, h_ce, 1, DT_ce)
            reg_ce = ext_cuda._host_env_registered_count()
            @test reg_ce > 0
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
            @test ext_cuda._host_env_registered_count() == reg_ce
            # Subsequent reclaim with sync succeeding clears the persistent unsynced marker and unregisters.
            MPSKit.reclaim_gpu_caches!()
            @test ext_cuda._host_env_registered_count() == 0
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)

            # 2b. Exception inside `_HOST_ENV_SYNC_FAIL_HOOK` during `_clear_host_env_dev_caches_ext!`
            #     must not leak inflight counters and must record unsynced markers.
            h_ex = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_ex = MPSKit._like_tensortype(typeof(h_ex[1]), CuVecCF32)
            MPSKit._get_dev_slot(storage, h_ex, 1, DT_ex)
            reg_ex = ext_cuda._host_env_registered_count()
            @test reg_ex > 0
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> error("synthetic sync failure")
            ex_caught = try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_ex, :left)]; unregister_host = true)
                end
                nothing
            catch e
                e
            finally
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test ex_caught isa ErrorException
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test !isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test haskey(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS, objectid(h_ex))
            @test ext_cuda._host_env_registered_count() == reg_ex
            MPSKit.reclaim_gpu_caches!()
            @test ext_cuda._host_env_registered_count() == 0
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)

            # 2c. Exception inside `_HOST_ENV_SYNC_FAIL_HOOK` during `_reclaim_host_env_dev_caches!()`
            #     must roll back inflight counters in `finally` and record unsynced markers.
            h_rex = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_rex = MPSKit._like_tensortype(typeof(h_rex[1]), CuVecCF32)
            MPSKit._get_dev_slot(storage, h_rex, 1, DT_rex)
            reg_rex = ext_cuda._host_env_registered_count()
            @test reg_rex > 0
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> error("synthetic reclaim sync failure")
            rex_caught = try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._reclaim_host_env_dev_caches!()
                end
                nothing
            catch e
                e
            finally
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test rex_caught isa ErrorException
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test !isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test haskey(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS, objectid(h_rex))
            @test ext_cuda._host_env_registered_count() == reg_rex
            MPSKit.reclaim_gpu_caches!()
            @test ext_cuda._host_env_registered_count() == 0
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)

            # 2d. `_HOST_ENV_UNSYNCED_GEN` ABA guard: a newer unsynced failure recorded on the
            #     same `CuContext` after `pending_ctxs` (`cap_gen`) is captured must NOT be pruned.
            #     Both `h_aba1` and `h_aba2` are registered; while `ctx_aba` remains unsynced at
            #     `gen2`, both reclaim and `_clear_host_env_dev_caches_ext!(h_aba1)` must keep
            #     `reg_aba` intact.
            h_aba1 = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            h_aba2 = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_aba = MPSKit._like_tensortype(typeof(h_aba1[1]), CuVecCF32)
            oid_aba1 = objectid(h_aba1)
            oid_aba2 = objectid(h_aba2)
            MPSKit._get_dev_slot(storage, h_aba1, 1, DT_aba)
            MPSKit._get_dev_slot(storage, h_aba2, 1, DT_aba)
            reg_aba = ext_cuda._host_env_registered_count()
            @test reg_aba >= 2
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> true
            try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._reclaim_host_env_dev_caches!()
                end
            finally
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            ctx_aba = first(keys(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS))
            gen1 = ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS[ctx_aba]
            gen2_ref = Ref(UInt64(0))
            bumped_once = Ref(false)
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = ctx_arg -> begin
                if !bumped_once[] && ctx_arg == ctx_aba
                    bumped_once[] = true
                    @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                        ext_cuda._record_unsynced_ctx_locked!(oid_aba2, ctx_arg)
                        gen2_ref[] = ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS[ctx_arg]
                    end
                end
                return false
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._reclaim_host_env_dev_caches!()
                end
            finally
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test bumped_once[]
            @test gen2_ref[] > gen1
            @test get(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS, ctx_aba, UInt64(0)) == gen2_ref[]
            @test haskey(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS, oid_aba2)
            @test !haskey(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS, oid_aba1)
            @test ext_cuda._host_env_registered_count() == reg_aba
            # Explicit clear of `h_aba1` while `ctx_aba` is still globally unsynced preserves `reg_aba`.
            ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_aba1, :left)]; unregister_host = true)
            @test ext_cuda._host_env_registered_count() == reg_aba
            # Clean subsequent reclaim clears gen2 and unregisters cleanly.
            ext_cuda._reclaim_host_env_dev_caches!()
            @test ext_cuda._host_env_registered_count() == 0
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)
            @test isempty(ext_cuda._HOST_ENV_DEFERRED_UNREG_OWNERS)

            # 3. `_reclaim_host_env_dev_caches!()` persists unsynced drop state across subsequent
            #    reclaims when `_HOST_ENV_DEV_CACHES` is empty.
            h_rc = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_rc = MPSKit._like_tensortype(typeof(h_rc[1]), CuVecCF32)
            s_rc = MPSKit._get_dev_slot(storage, h_rc, 1, DT_rc)
            reg_rc = ext_cuda._host_env_registered_count()
            @test reg_rc > 0
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> true
            try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._reclaim_host_env_dev_caches!()
                    @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
                    @test !MPSKit._is_freed(s_rc.data)
                    @test ext_cuda._host_env_registered_count() == reg_rc
                    @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
                    @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
                    # Second reclaim sees empty `_HOST_ENV_DEV_CACHES` but sync still fails.
                    ext_cuda._reclaim_host_env_dev_caches!()
                    @test ext_cuda._host_env_registered_count() == reg_rc
                    @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
                end
            finally
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            # Third reclaim succeeds and unregisters cleanly.
            ext_cuda._reclaim_host_env_dev_caches!()
            @test ext_cuda._host_env_registered_count() == 0
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)

            # 3b. Blocked-sync concurrency test: Task A's sync hook blocks on a Channel while
            #     Task B invokes `_reclaim_host_env_dev_caches!()` and `_clear_host_env_dev_caches_ext!`
            #     for the same owner; registration must stay intact until Task A completes.
            #     Populate the cache on a short-lived setup task so `t_sync` sees `last_task` done.
            h_blk_s = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_blk_s = MPSKit._like_tensortype(typeof(h_blk_s[1]), CuVecCF32)
            t_init_s = Threads.@spawn MPSKit._get_dev_slot(storage, h_blk_s, 1, DT_blk_s)
            wait(t_init_s)
            reg_blk_s = ext_cuda._host_env_registered_count()
            @test reg_blk_s > 0
            sync_entered = Channel{Nothing}(1)
            sync_gate = Channel{Nothing}(1)
            blocked_once = Threads.Atomic{Bool}(false)
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> begin
                if !Threads.atomic_cas!(blocked_once, false, true)
                    put!(sync_entered, nothing)
                    take!(sync_gate)
                end
                return false
            end
            reg_during_reclaim = -1
            reg_during_clear = -1
            inflight_during_block = -1
            sync_entered_ok = false
            sync_done_ok = false
            try
                MPSKit.Defaults._with_test_hooks() do
                    t_sync = Threads.@spawn ext_cuda._reclaim_host_env_dev_caches!()
                    st_e = timedwait(() -> isready(sync_entered) || istaskdone(t_sync), 15.0)
                    sync_entered_ok = (st_e === :ok && isready(sync_entered))
                    if sync_entered_ok
                        take!(sync_entered)
                        inflight_during_block = ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[]
                        ext_cuda._reclaim_host_env_dev_caches!()
                        reg_during_reclaim = ext_cuda._host_env_registered_count()
                        ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_blk_s, :left)]; unregister_host = true)
                        reg_during_clear = ext_cuda._host_env_registered_count()
                    end
                    isready(sync_gate) || put!(sync_gate, nothing)
                    st_d = timedwait(() -> istaskdone(t_sync), 15.0)
                    sync_done_ok = (st_d === :ok)
                    sync_done_ok && wait(t_sync)
                end
            finally
                isready(sync_gate) || put!(sync_gate, nothing)
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test sync_entered_ok
            @test sync_done_ok
            @test inflight_during_block == 1
            @test reg_during_reclaim == reg_blk_s
            @test reg_during_clear == reg_blk_s
            @test ext_cuda._host_env_registered_count() == 0
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)

            # 4. Same-task reclaim during active owner cache + `_HOST_ENV_TEARDOWN_COND` wakeup:
            #    reclaiming while the same task holds a cache completes teardown and allows
            #    immediate `_acquire_dev_cache` without deadlock; a concurrent waiter parked on
            #    `_HOST_ENV_UNREGISTERING_OWNERS[oid]` wakes cleanly when teardown releases.
            h_td = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_td = MPSKit._like_tensortype(typeof(h_td[1]), CuVecCF32)
            oid_td = objectid(h_td)
            c_td = ext_cuda._acquire_dev_cache(h_td, DT_td)
            try
                MPSKit._get_dev_slot(storage, h_td, 1, DT_td)
                ext_cuda._reclaim_host_env_dev_caches!()
                @test c_td.cleared
                c_td_new = ext_cuda._acquire_dev_cache(h_td, DT_td)
                try
                    @test c_td_new !== c_td && !c_td_new.cleared
                finally
                    ext_cuda._release_dev_cache!(c_td_new)
                end
            finally
                ext_cuda._release_dev_cache!(c_td)
            end
            ext_cuda._reclaim_host_env_dev_caches!()
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

            td_parked = Channel{Nothing}(1)
            old_td_to = ext_cuda._HOST_ENV_TEARDOWN_TIMEOUT_SEC[]
            ext_cuda._HOST_ENV_TEARDOWN_WAIT_HOOK[] = _ -> (isready(td_parked) || put!(td_parked, nothing))
            td_owner_released = Ref(false)
            @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                ext_cuda._HOST_ENV_UNREGISTERING_OWNERS[oid_td] = 1
            end
            try
                t_wait = Threads.@spawn MPSKit.Defaults._with_test_hooks() do
                    c_w = ext_cuda._acquire_dev_cache(h_td, DT_td)
                    ext_cuda._release_dev_cache!(c_w)
                    return c_w
                end
                st_p = timedwait(() -> isready(td_parked) || istaskdone(t_wait), 15.0)
                @test st_p === :ok && isready(td_parked)
                isready(td_parked) && take!(td_parked)
                @test !istaskdone(t_wait)
                ext_cuda._release_teardown_reservations!(UInt[oid_td], false)
                td_owner_released[] = true
                st_w = timedwait(() -> istaskdone(t_wait), 15.0)
                @test st_w === :ok
                c_w = fetch(t_wait)
                @test !c_w.cleared

                # 4b. Bounded timeout path (0.1s via test hook) throws and leaves acquire usable.
                ext_cuda._HOST_ENV_TEARDOWN_TIMEOUT_SEC[] = 0.1
                @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                    ext_cuda._HOST_ENV_UNREGISTERING_OWNERS[oid_td] = 1
                end
                td_err = try
                    MPSKit.Defaults._with_test_hooks() do
                        ext_cuda._acquire_dev_cache(h_td, DT_td)
                    end
                    nothing
                catch e
                    e
                finally
                    ext_cuda._release_teardown_reservations!(UInt[oid_td], false)
                end
                @test td_err isa ErrorException && occursin("Timed out waiting for HostEnvStorage teardown reservation", td_err.msg)
                c_after_to = ext_cuda._acquire_dev_cache(h_td, DT_td)
                ext_cuda._release_dev_cache!(c_after_to)
                @test !c_after_to.cleared

                # 4c. Global `_HOST_ENV_UNREGISTERING_ALL` wait/wakeup path.
                ext_cuda._HOST_ENV_TEARDOWN_TIMEOUT_SEC[] = old_td_to
                @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                    ext_cuda._HOST_ENV_UNREGISTERING_ALL[] += 1
                end
                td_all_released = Ref(false)
                try
                    # Same-task `_clear_host_env_dev_caches_ext!` must skip unregister without blocking.
                    ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_td, :left)]; unregister_host = true)
                    t_wait_all = Threads.@spawn MPSKit.Defaults._with_test_hooks() do
                        c_wa = ext_cuda._acquire_dev_cache(h_td, DT_td)
                        ext_cuda._release_dev_cache!(c_wa)
                        return c_wa
                    end
                    st_pa = timedwait(() -> isready(td_parked) || istaskdone(t_wait_all), 15.0)
                    @test st_pa === :ok && isready(td_parked)
                    isready(td_parked) && take!(td_parked)
                    @test !istaskdone(t_wait_all)
                    ext_cuda._release_teardown_reservations!(nothing, true)
                    td_all_released[] = true
                    st_wa = timedwait(() -> istaskdone(t_wait_all), 15.0)
                    @test st_wa === :ok
                    c_wa = fetch(t_wait_all)
                    @test !c_wa.cleared
                finally
                    td_all_released[] || ext_cuda._release_teardown_reservations!(nothing, true)
                end

                # 4d. Same-task `_clear_host_env_dev_caches_ext!(...; unregister_host = true)` with an
                #     existing per-owner unregister reservation skips without blocking or leaking.
                h_st = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
                DT_st = MPSKit._like_tensortype(typeof(h_st[1]), CuVecCF32)
                oid_st = objectid(h_st)
                MPSKit._get_dev_slot(storage, h_st, 1, DT_st)
                reg_st = ext_cuda._host_env_registered_count()
                @test reg_st > 0
                @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                    ext_cuda._HOST_ENV_UNREGISTERING_OWNERS[oid_st] = 1
                end
                try
                    ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_st, :left)]; unregister_host = true)
                    @test ext_cuda._host_env_registered_count() == reg_st
                    @test get(ext_cuda._HOST_ENV_UNREGISTERING_OWNERS, oid_st, 0) == 1
                finally
                    ext_cuda._release_teardown_reservations!(UInt[oid_st], false)
                end
                @test isempty(ext_cuda._HOST_ENV_UNREGISTERING_OWNERS)
                ext_cuda._reclaim_host_env_dev_caches!()
                @test ext_cuda._host_env_registered_count() == 0
            finally
                td_owner_released[] || ext_cuda._release_teardown_reservations!(UInt[oid_td], false)
                ext_cuda._HOST_ENV_TEARDOWN_WAIT_HOOK[] = nothing
                ext_cuda._HOST_ENV_TEARDOWN_TIMEOUT_SEC[] = old_td_to
            end
            ext_cuda._reclaim_host_env_dev_caches!()
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
            @test isempty(ext_cuda._HOST_ENV_UNREGISTERING_OWNERS)
            @test ext_cuda._HOST_ENV_UNREGISTERING_ALL[] == 0
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)
            @test isempty(ext_cuda._HOST_ENV_DEFERRED_UNREG_OWNERS)

            # 5. Cross-context ctx-aware unregistration:
            #    Owner A on failing `ctx_a` (with both live and retired/dead registrations),
            #    Owner B on healthy `ctx_b`: both `reclaim` AND `clear(B)` unregister B's ranges
            #    while keeping A's (including A's retired/dead registrations) until `ctx_a` syncs.
            @noinline function _reg_dead_host_owner!(st_arg, DT_arg, rng_arg)
                h_d = [randn(rng_arg, ComplexF32, ℂ^128 ← ℂ^128), randn(rng_arg, ComplexF32, ℂ^128 ← ℂ^128)]
                MPSKit._get_dev_slot(st_arg, h_d, 1, DT_arg)
                return objectid(h_d)
            end
            ctx_a = CUDA.context()
            ctx_b = CUDA.CuContext(CUDA.device())
            CUDA.context!(ctx_a)
            try
                h_a_live = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
                # Pre-allocate `h_b_rec` and `h_b_clr` before `h_a_dead` is collected so the
                # allocator cannot place them on an address range overlapping `h_a_dead`'s freed
                # buffer (which stays `cuMemHostRegister`'d until `ctx_a` syncs).
                h_b_rec = [randn(rng, ComplexF32, ℂ^136 ← ℂ^136), randn(rng, ComplexF32, ℂ^136 ← ℂ^136)]
                h_b_clr = [randn(rng, ComplexF32, ℂ^144 ← ℂ^144), randn(rng, ComplexF32, ℂ^144 ← ℂ^144)]
                oid_b_rec = objectid(h_b_rec)
                oid_b_clr = objectid(h_b_clr)
                DT_xctx = MPSKit._like_tensortype(typeof(h_a_live[1]), CuVecCF32)
                oid_a_live = objectid(h_a_live)
                MPSKit._get_dev_slot(storage, h_a_live, 1, DT_xctx)
                oid_a_dead = _reg_dead_host_owner!(storage, DT_xctx, rng)
                @test count(r -> r.owner_id == oid_a_live, values(ext_cuda._HOST_ENV_REG_MAP)) == 1
                @test count(r -> r.owner_id == oid_a_dead, values(ext_cuda._HOST_ENV_REG_MAP)) == 1

                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = ctx_arg -> (ctx_arg == ctx_a)
                try
                    MPSKit.Defaults._with_test_hooks() do
                        ext_cuda._reclaim_host_env_dev_caches!()
                        GC.gc(true); GC.gc(true)
                        @test haskey(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS, ctx_a)

                        # Healthy owner B on `ctx_b` reclaimed via `_reclaim_host_env_dev_caches!()`
                        CUDA.context!(ctx_b) do
                            MPSKit._get_dev_slot(storage, h_b_rec, 1, DT_xctx)
                        end
                        @test count(r -> r.owner_id == oid_b_rec, values(ext_cuda._HOST_ENV_REG_MAP)) == 1

                        ext_cuda._reclaim_host_env_dev_caches!()
                        @test count(r -> r.owner_id == oid_b_rec, values(ext_cuda._HOST_ENV_REG_MAP)) == 0
                        @test count(r -> r.owner_id == oid_a_live, values(ext_cuda._HOST_ENV_REG_MAP)) == 1
                        @test count(r -> r.owner_id == oid_a_dead, values(ext_cuda._HOST_ENV_REG_MAP)) == 1
                        @test haskey(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS, ctx_a)

                        # Healthy owner B2 on `ctx_b` cleared via `_clear_host_env_dev_caches_ext!`
                        CUDA.context!(ctx_b) do
                            MPSKit._get_dev_slot(storage, h_b_clr, 1, DT_xctx)
                        end
                        @test count(r -> r.owner_id == oid_b_clr, values(ext_cuda._HOST_ENV_REG_MAP)) == 1

                        ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_b_clr, :left)]; unregister_host = true)
                        @test count(r -> r.owner_id == oid_b_clr, values(ext_cuda._HOST_ENV_REG_MAP)) == 0
                        @test count(r -> r.owner_id == oid_a_live, values(ext_cuda._HOST_ENV_REG_MAP)) == 1
                        @test count(r -> r.owner_id == oid_a_dead, values(ext_cuda._HOST_ENV_REG_MAP)) == 1
                    end
                finally
                    ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
                end
                # Once `ctx_a` syncs cleanly, all of A's live & retired/dead ranges unregister.
                ext_cuda._reclaim_host_env_dev_caches!()
                @test ext_cuda._host_env_registered_count() == 0
                @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
                @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)
                @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_CTXS)
                @test isempty(ext_cuda._HOST_ENV_DEFERRED_UNREG_OWNERS)

                # 6. Owner B clear while Owner A's sync is in flight (cross-ctx AND same-ctx):
                # 6a. Cross-ctx: B on `ctx_b` unregisters while A on `ctx_a` is blocked in sync;
                #     A's live & dead registrations on `ctx_a` stay intact until A's sync finishes.
                h_a_inf = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
                # Pre-allocate `h_b_inf` before `h_a_inf_dead` is collected so its host buffer
                # cannot alias `h_a_inf_dead`'s still-registered freed address range.
                h_b_inf = [randn(rng, ComplexF32, ℂ^136 ← ℂ^136), randn(rng, ComplexF32, ℂ^136 ← ℂ^136)]
                oid_b_inf = objectid(h_b_inf)
                oid_a_inf = objectid(h_a_inf)
                wait(Threads.@spawn (CUDA.context!(ctx_a); MPSKit._get_dev_slot(storage, h_a_inf, 1, DT_xctx)))
                oid_a_inf_dead = fetch(Threads.@spawn (CUDA.context!(ctx_a); _reg_dead_host_owner!(storage, DT_xctx, rng)))
                GC.gc(true); GC.gc(true)
                @test count(r -> r.owner_id == oid_a_inf, values(ext_cuda._HOST_ENV_REG_MAP)) == 1
                @test count(r -> r.owner_id == oid_a_inf_dead, values(ext_cuda._HOST_ENV_REG_MAP)) == 1

                inf_entered = Channel{Nothing}(1)
                inf_gate = Channel{Nothing}(1)
                inf_once = Threads.Atomic{Bool}(false)
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = ctx_arg -> begin
                    if ctx_arg == ctx_a && !Threads.atomic_cas!(inf_once, false, true)
                        put!(inf_entered, nothing)
                        take!(inf_gate)
                    end
                    return false
                end
                inf_entered_ok = false
                inf_done_ok = false
                b_cnt_during = -1
                a_live_during = -1
                a_dead_during = -1
                try
                    MPSKit.Defaults._with_test_hooks() do
                        t_inf_a = Threads.@spawn ext_cuda._reclaim_host_env_dev_caches!()
                        st_ie = timedwait(() -> isready(inf_entered) || istaskdone(t_inf_a), 15.0)
                        inf_entered_ok = (st_ie === :ok && isready(inf_entered))
                        if inf_entered_ok
                            take!(inf_entered)
                            CUDA.context!(ctx_b) do
                                MPSKit._get_dev_slot(storage, h_b_inf, 1, DT_xctx)
                            end
                            ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_b_inf, :left)]; unregister_host = true)
                            b_cnt_during = count(r -> r.owner_id == oid_b_inf, values(ext_cuda._HOST_ENV_REG_MAP))
                            a_live_during = count(r -> r.owner_id == oid_a_inf, values(ext_cuda._HOST_ENV_REG_MAP))
                            a_dead_during = count(r -> r.owner_id == oid_a_inf_dead, values(ext_cuda._HOST_ENV_REG_MAP))
                        end
                        isready(inf_gate) || put!(inf_gate, nothing)
                        st_id = timedwait(() -> istaskdone(t_inf_a), 15.0)
                        inf_done_ok = (st_id === :ok)
                        inf_done_ok && wait(t_inf_a)
                    end
                finally
                    isready(inf_gate) || put!(inf_gate, nothing)
                    ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
                end
                @test inf_entered_ok
                @test inf_done_ok
                @test b_cnt_during == 0
                @test a_live_during == 1
                @test a_dead_during == 1
                @test ext_cuda._host_env_registered_count() == 0
                @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
                @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_CTXS)

                # 6b. Same-ctx: B on `ctx_a` cleared while A's sync on `ctx_a` is in flight;
                #     both A's and B's ranges stay protected until A finishes syncing `ctx_a`.
                h_a_sc = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
                oid_a_sc = objectid(h_a_sc)
                wait(Threads.@spawn (CUDA.context!(ctx_a); MPSKit._get_dev_slot(storage, h_a_sc, 1, DT_xctx)))
                sc_entered = Channel{Nothing}(1)
                sc_gate = Channel{Nothing}(1)
                sc_once = Threads.Atomic{Bool}(false)
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = ctx_arg -> begin
                    if ctx_arg == ctx_a && !Threads.atomic_cas!(sc_once, false, true)
                        put!(sc_entered, nothing)
                        take!(sc_gate)
                    end
                    return false
                end
                sc_entered_ok = false
                sc_done_ok = false
                sc_a_during = -1
                sc_b_during = -1
                try
                    MPSKit.Defaults._with_test_hooks() do
                        t_sc_a = Threads.@spawn ext_cuda._reclaim_host_env_dev_caches!()
                        st_se = timedwait(() -> isready(sc_entered) || istaskdone(t_sc_a), 15.0)
                        sc_entered_ok = (st_se === :ok && isready(sc_entered))
                        if sc_entered_ok
                            take!(sc_entered)
                            h_b_sc = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
                            oid_b_sc = objectid(h_b_sc)
                            MPSKit._get_dev_slot(storage, h_b_sc, 1, DT_xctx)
                            ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_b_sc, :left)]; unregister_host = true)
                            sc_a_during = count(r -> r.owner_id == oid_a_sc, values(ext_cuda._HOST_ENV_REG_MAP))
                            sc_b_during = count(r -> r.owner_id == oid_b_sc, values(ext_cuda._HOST_ENV_REG_MAP))
                        end
                        isready(sc_gate) || put!(sc_gate, nothing)
                        st_sd = timedwait(() -> istaskdone(t_sc_a), 15.0)
                        sc_done_ok = (st_sd === :ok)
                        sc_done_ok && wait(t_sc_a)
                    end
                finally
                    isready(sc_gate) || put!(sc_gate, nothing)
                    ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
                end
                @test sc_entered_ok
                @test sc_done_ok
                @test sc_a_during == 1
                @test sc_b_during == 1
                ext_cuda._reclaim_host_env_dev_caches!()
                @test ext_cuda._host_env_registered_count() == 0
                @test isempty(ext_cuda._HOST_ENV_DEFERRED_UNREG_OWNERS)
                @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_CTXS)
            finally
                CUDA.context!(ctx_a)
                CUDA.unsafe_destroy!(ctx_b)
            end

            # 7. Partial-eviction exception rollback in both `_reclaim_host_env_dev_caches!()`
            #    and `_clear_host_env_dev_caches_ext!`: counters return to 0 and caches remain intact.
            h_pe1 = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            h_pe2 = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            h_pe3 = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_pe = MPSKit._like_tensortype(typeof(h_pe1[1]), CuVecCF32)
            MPSKit._get_dev_slot(storage, h_pe1, 1, DT_pe)
            MPSKit._get_dev_slot(storage, h_pe2, 1, DT_pe)
            MPSKit._get_dev_slot(storage, h_pe3, 1, DT_pe)
            @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 3

            pe_calls = Ref(0)
            ext_cuda._HOST_ENV_INC_INFLIGHT_HOOK[] = _ -> begin
                pe_calls[] += 1
                pe_calls[] == 2 && error("synthetic inflight increment failure")
                return nothing
            end
            pe_reclaim_err = try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._reclaim_host_env_dev_caches!()
                end
                nothing
            catch e
                e
            finally
                ext_cuda._HOST_ENV_INC_INFLIGHT_HOOK[] = nothing
            end
            @test pe_reclaim_err isa ErrorException
            @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 3
            @test length(@atomic :acquire ext_cuda._HOST_ENV_DEV_CACHES_SNAPSHOT.caches) == 3
            @test ext_cuda._HOST_ENV_DEV_CACHES_COUNT[] == 3
            @test all(c -> !c.cleared, values(ext_cuda._HOST_ENV_DEV_CACHES))
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)

            pe_calls[] = 0
            ext_cuda._HOST_ENV_INC_INFLIGHT_HOOK[] = _ -> begin
                pe_calls[] += 1
                pe_calls[] == 2 && error("synthetic clear inflight increment failure")
                return nothing
            end
            pe_clear_err = try
                MPSKit.Defaults._with_test_hooks() do
                    ext_cuda._clear_host_env_dev_caches_ext!(
                        Any[(h_pe1, :left), (h_pe2, :left), (h_pe3, :left)];
                        unregister_host = true,
                    )
                end
                nothing
            catch e
                e
            finally
                ext_cuda._HOST_ENV_INC_INFLIGHT_HOOK[] = nothing
            end
            @test pe_clear_err isa ErrorException
            @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 3
            @test length(@atomic :acquire ext_cuda._HOST_ENV_DEV_CACHES_SNAPSHOT.caches) == 3
            @test ext_cuda._HOST_ENV_DEV_CACHES_COUNT[] == 3
            @test all(c -> !c.cleared, values(ext_cuda._HOST_ENV_DEV_CACHES))
            @test ext_cuda._HOST_ENV_INFLIGHT_SYNC_GLOBAL[] == 0
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_OWNERS)
            @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
            @test isempty(ext_cuda._HOST_ENV_UNSYNCED_OWNER_CTXS)
            ext_cuda._reclaim_host_env_dev_caches!()
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
            @test ext_cuda._host_env_registered_count() == 0

            # 8. `_maybe_prefetch_next!` error and recovery branches:
            # 8a. Non-alloc exception after `_dma_h2d_bytes!` resets `pf_key`, `apk[]`,
            #     busy flags, and syncs `copy_stream`.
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
            @test c_pf.pf_key == 0
            @test c_pf.apk[] == 0
            @test !c_pf.pf_busy
            @test !c_pf.pf_pinned_busy
            @test CUDA.isdone(probe_ev)
            @test Array(MPSKit._get_dev_slot(storage, h_pf, 3, DT_pf).data) == Array(h_pf[3].data)

            # 8b. Non-alloc exception with copy-stream sync failure unlinks `pf_val`/`pf_pinned`
            #     and resets `staging_pinned_bytes`.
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
            @test c_pf_ns.pf_key == 0
            @test c_pf_ns.apk[] == 0
            @test c_pf_ns.pf_val === nothing
            @test c_pf_ns.pf_pinned === nothing
            sync_bytes_ns = c_pf_ns.sync_pinned === nothing ? Int64(0) : Int64(length(c_pf_ns.sync_pinned.data))
            @test c_pf_ns.staging_pinned_bytes[] == sync_bytes_ns
            @test !c_pf_ns.pf_busy
            @test !c_pf_ns.pf_pinned_busy
            @test !c_pf_ns.pf_need_use_wait

            # 8c. Alloc-error recovery in `_maybe_prefetch_next!` (both synced & `!synced_cs`).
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
            @test c_pf_al.pf_key == 0
            @test c_pf_al.apk[] == 0
            @test !c_pf_al.pf_busy
            @test !c_pf_al.pf_pinned_busy
            @test c_pf_al.pf_val !== nothing

            # Now inject an alloc error on `prev=1 -> k=2` (`next_k = 3`) while copy-stream sync fails.
            ext_cuda._reclaim_host_env_dev_caches!()
            MPSKit._get_dev_slot(storage, h_pf_al, 1, DT_pf)
            c_pf_al2 = ext_cuda._get_dev_cache(h_pf_al, DT_pf)
            ext_cuda._HOST_ENV_PREFETCH_HOOK[] = (c_arg, nk_arg, _) -> begin
                if c_arg === c_pf_al2 && nk_arg == 3
                    ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> true
                    throw(CUDA.OutOfGPUMemoryError(1))
                end
                return nothing
            end
            try
                MPSKit.Defaults._with_test_hooks() do
                    @test Array(MPSKit._get_dev_slot(storage, h_pf_al, 2, DT_pf).data) == Array(h_pf_al[2].data)
                end
            finally
                ext_cuda._HOST_ENV_PREFETCH_HOOK[] = nothing
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test c_pf_al2.pf_key == 0
            @test c_pf_al2.apk[] == 0
            @test c_pf_al2.pf_val === nothing
            @test c_pf_al2.pf_pinned === nothing
            sync_bytes_al2 = c_pf_al2.sync_pinned === nothing ? Int64(0) : Int64(length(c_pf_al2.sync_pinned.data))
            @test c_pf_al2.staging_pinned_bytes[] == sync_bytes_al2
            @test !c_pf_al2.pf_busy
            @test !c_pf_al2.pf_pinned_busy
            @test !c_pf_al2.pf_need_use_wait
            ext_cuda._reclaim_host_env_dev_caches!()
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
            @test ext_cuda._host_env_registered_count() == 0

            # 9. Stale-snapshot interleaving: a context marked unsafe AFTER `_HOST_ENV_CACHE_LOCK`
            #    is released (triggered via `_HOST_ENV_BEFORE_UNREG_HOOK` right before per-owner
            #    unregistration) MUST still protect its host ranges on both `_reclaim_host_env_dev_caches!()`
            #    and `_clear_host_env_dev_caches_ext!`. Keep an unrelated live Owner C during `:reclaim`
            #    so reclaim takes the per-owner `unreg_oids` path instead of `do_unreg_all`.
            ctx_9a = CUDA.context()
            ctx_9b = CUDA.CuContext(CUDA.device())
            CUDA.context!(ctx_9a)
            try
                DT_9 = MPSKit._like_tensortype(typeof(h_pf[1]), CuVecCF32)
                for mode in (:reclaim, :clear)
                    h_9a = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
                    h_9b = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
                    oid_9a = objectid(h_9a)
                    oid_9b = objectid(h_9b)
                    MPSKit._get_dev_slot(storage, h_9a, 1, DT_9)
                    CUDA.context!(ctx_9b) do
                        MPSKit._get_dev_slot(storage, h_9b, 1, DT_9)
                    end
                    @test count(r -> r.owner_id == oid_9a, values(ext_cuda._HOST_ENV_REG_MAP)) == 1
                    @test count(r -> r.owner_id == oid_9b, values(ext_cuda._HOST_ENV_REG_MAP)) == 1

                    # Keep an unrelated live Owner C active during `:reclaim` so `do_unreg_all == false`.
                    h_9c = nothing
                    c_9c_entered = Channel{Nothing}(1)
                    c_9c_release = Channel{Nothing}(1)
                    t_9c = nothing
                    if mode === :reclaim
                        h_9c = [randn(rng, ComplexF32, ℂ^136 ← ℂ^136), randn(rng, ComplexF32, ℂ^136 ← ℂ^136)]
                        t_9c = Threads.@spawn begin
                            CUDA.context!(ctx_9a)
                            c_9c = ext_cuda._acquire_dev_cache(h_9c, DT_9)
                            try
                                MPSKit._get_dev_slot(storage, h_9c, 1, DT_9)
                                put!(c_9c_entered, nothing)
                                take!(c_9c_release)
                            finally
                                ext_cuda._release_dev_cache!(c_9c)
                            end
                        end
                        @test timedwait(() -> isready(c_9c_entered) || istaskdone(t_9c), 15.0) === :ok && isready(c_9c_entered)
                        take!(c_9c_entered)
                    end

                    interleaved = Ref(false)
                    marked_ctx = Ref{Union{Nothing, CUDA.CuContext}}(nothing)
                    victim_oid = Ref(UInt(0))
                    survivor_oid = Ref(UInt(0))
                    ext_cuda._HOST_ENV_BEFORE_UNREG_HOOK[] = oid_arg -> begin
                        if !interleaved[] && (oid_arg == oid_9a || oid_arg == oid_9b)
                            interleaved[] = true
                            other_ctx = (oid_arg == oid_9a) ? ctx_9b : ctx_9a
                            victim_oid[] = oid_arg
                            survivor_oid[] = (oid_arg == oid_9a) ? oid_9b : oid_9a
                            marked_ctx[] = other_ctx
                            @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                                ext_cuda._inc_inflight_ctx_locked!(other_ctx)
                            end
                        end
                        return nothing
                    end
                    try
                        MPSKit.Defaults._with_test_hooks() do
                            if mode === :reclaim
                                ext_cuda._reclaim_host_env_dev_caches!()
                            else
                                ext_cuda._clear_host_env_dev_caches_ext!(
                                    Any[(h_9a, :left), (h_9b, :left)]; unregister_host = true,
                                )
                            end
                        end
                    finally
                        ext_cuda._HOST_ENV_BEFORE_UNREG_HOOK[] = nothing
                        if marked_ctx[] !== nothing
                            @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                                ext_cuda._dec_inflight_ctx_locked!(marked_ctx[])
                            end
                        end
                        if t_9c !== nothing
                            isready(c_9c_release) || put!(c_9c_release, nothing)
                            wait(t_9c)
                        end
                    end
                    @test interleaved[]
                    @test count(r -> r.owner_id == survivor_oid[], values(ext_cuda._HOST_ENV_REG_MAP)) == 1
                    @test count(r -> r.owner_id == victim_oid[], values(ext_cuda._HOST_ENV_REG_MAP)) == 0
                    ext_cuda._reclaim_host_env_dev_caches!()
                    @test ext_cuda._host_env_registered_count() == 0
                end
            finally
                CUDA.context!(ctx_9a)
                CUDA.unsafe_destroy!(ctx_9b)
            end

            # 10. Deferred owner level-trigger drain while another owner C stays live (`do_unreg_all == false`),
            #     including the lost-wakeup case where `ctx` is already safe (so `any_ctx_became_safe`
            #     would have been false).
            h_c_live = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            h_d_def = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_10 = MPSKit._like_tensortype(typeof(h_c_live[1]), CuVecCF32)
            oid_d_def = objectid(h_d_def)
            MPSKit._get_dev_slot(storage, h_d_def, 1, DT_10)
            @test count(r -> r.owner_id == oid_d_def, values(ext_cuda._HOST_ENV_REG_MAP)) == 1
            c_entered = Channel{Nothing}(1)
            c_release = Channel{Nothing}(1)
            t_c_live = Threads.@spawn begin
                c_l = ext_cuda._acquire_dev_cache(h_c_live, DT_10)
                try
                    MPSKit._get_dev_slot(storage, h_c_live, 1, DT_10)
                    put!(c_entered, nothing)
                    take!(c_release)
                finally
                    ext_cuda._release_dev_cache!(c_l)
                end
            end
            try
                @test timedwait(() -> isready(c_entered) || istaskdone(t_c_live), 15.0) === :ok && isready(c_entered)
                take!(c_entered)
                # Drop D's cache without unregistering host ranges, then simulate D sitting in
                # `_HOST_ENV_DEFERRED_UNREG_OWNERS` when all contexts are already safe.
                ext_cuda._clear_host_env_dev_caches_ext!(Any[(h_d_def, :left)]; unregister_host = false)
                @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                    push!(ext_cuda._HOST_ENV_DEFERRED_UNREG_OWNERS, oid_d_def)
                end
                @test isempty(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS)
                @test isempty(ext_cuda._HOST_ENV_INFLIGHT_SYNC_CTXS)
                ext_cuda._reclaim_host_env_dev_caches!()
                @test count(r -> r.owner_id == oid_d_def, values(ext_cuda._HOST_ENV_REG_MAP)) == 0
                @test !(oid_d_def in ext_cuda._HOST_ENV_DEFERRED_UNREG_OWNERS)
                @test count(r -> r.owner_id == objectid(h_c_live), values(ext_cuda._HOST_ENV_REG_MAP)) == 1
            finally
                isready(c_release) || put!(c_release, nothing)
                wait(t_c_live)
            end
            ext_cuda._reclaim_host_env_dev_caches!()
            @test ext_cuda._host_env_registered_count() == 0

            # 11. Additional ctx-aware coverage:
            # 11a. Dead-owner `_clear_dev_slot_cache!(s; free = true, sync_pf = true)` with failing
            #      sync records `s.ctx` unsynced BEFORE draining `_HOST_ENV_REG_RETIRED_FLAG[]`.
            h_11a = [randn(rng, ComplexF32, ℂ^128 ← ℂ^128), randn(rng, ComplexF32, ℂ^128 ← ℂ^128)]
            DT_11 = MPSKit._like_tensortype(typeof(h_11a[1]), CuVecCF32)
            MPSKit._get_dev_slot(storage, h_11a, 1, DT_11)
            @lock ext_cuda._HOST_ENV_REG_LOCK begin
                for r in values(ext_cuda._HOST_ENV_REG_MAP)
                    @atomic r.retired = true
                end
                ext_cuda._HOST_ENV_REG_RETIRED_FLAG[] = true
            end
            @noinline function _make_dead_prefetch_cache!(st_arg, DT_arg, rng_arg)
                h_dead = [
                    randn(rng_arg, ComplexF32, ℂ^32 ← ℂ^32),
                    randn(rng_arg, ComplexF32, ℂ^32 ← ℂ^32),
                    randn(rng_arg, ComplexF32, ℂ^32 ← ℂ^32),
                ]
                MPSKit._get_dev_slot(st_arg, h_dead, 1, DT_arg)
                MPSKit._get_dev_slot(st_arg, h_dead, 2, DT_arg)
                return ext_cuda._get_dev_cache(h_dead, DT_arg)
            end
            c_dead_11 = _make_dead_prefetch_cache!(storage, DT_11, rng)
            GC.gc(true); GC.gc(true)
            @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                for (k, c) in collect(ext_cuda._HOST_ENV_DEV_CACHES)
                    c === c_dead_11 && delete!(ext_cuda._HOST_ENV_DEV_CACHES, k)
                end
                ext_cuda._sync_dev_caches_snapshot_locked!()
            end
            @lock c_dead_11.lock begin
                c_dead_11.pf_busy = true
                c_dead_11.pf_event === nothing && (c_dead_11.pf_event = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING))
            end
            reg_11a = ext_cuda._host_env_registered_count()
            @test reg_11a > 0
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = _ -> true
            try
                MPSKit.Defaults._with_test_hooks() do
                    @test ext_cuda._clear_dev_slot_cache!(c_dead_11; free = true, sync_pf = true)
                end
            finally
                ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            end
            @test haskey(ext_cuda._HOST_ENV_UNSYNCED_GLOBAL_CTXS, c_dead_11.ctx)
            @test ext_cuda._host_env_registered_count() == reg_11a
            MPSKit.reclaim_gpu_caches!()
            @test ext_cuda._host_env_registered_count() == 0

            # 11b. `_unregister_host_vector!` marks entries on unsafe ctx retired instead of unregistering.
            d_11b = randn(rng, ComplexF32, 16384)
            ctx_11 = CUDA.context()
            @test ext_cuda._try_register_host_vector!(d_11b, UInt(101), ctx_11, ext_cuda._gemm_ctx_id(ctx_11))
            @test ext_cuda._host_env_registered_count() == 1
            @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                ext_cuda._record_unsynced_ctx_locked!(UInt(101), ctx_11)
            end
            ext_cuda._unregister_host_vector!(d_11b)
            @test ext_cuda._host_env_registered_count() == 1
            @test ext_cuda._HOST_ENV_REG_RETIRED_FLAG[]
            @test all(r -> (@atomic r.retired), values(ext_cuda._HOST_ENV_REG_MAP))
            MPSKit.reclaim_gpu_caches!()
            @test ext_cuda._host_env_registered_count() == 0

            # 11c & 11d. `_unregister_all_host_ranges!` with unsafe ctx AND aliased overwrite in
            #            `_try_register_host_vector!` (both safe and unsafe `existing.ctx`).
            ctx_11b = CUDA.CuContext(CUDA.device())
            CUDA.context!(ctx_11)
            try
                d_ua = randn(rng, ComplexF32, 16384)
                d_ub = randn(rng, ComplexF32, 16384)
                @test ext_cuda._try_register_host_vector!(d_ua, UInt(201), ctx_11, ext_cuda._gemm_ctx_id(ctx_11))
                @test ext_cuda._try_register_host_vector!(d_ub, UInt(202), ctx_11b, ext_cuda._gemm_ctx_id(ctx_11b))
                @test ext_cuda._host_env_registered_count() == 2
                @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                    ext_cuda._record_unsynced_ctx_locked!(UInt(201), ctx_11)
                end
                @test ext_cuda._unregister_all_host_ranges!() == 1
                @test ext_cuda._host_env_registered_count() == 1
                @test ext_cuda._host_env_registered_bytes() == sizeof(d_ua)
                MPSKit.reclaim_gpu_caches!()
                @test ext_cuda._host_env_registered_count() == 0

                # 11d: Aliased overwrite in `_try_register_host_vector!`
                d_al1 = randn(rng, ComplexF32, 8192)
                d_al2 = randn(rng, ComplexF32, 16384)
                ctx_11_id = ext_cuda._gemm_ctx_id(ctx_11)
                ctx_11b_id = ext_cuda._gemm_ctx_id(ctx_11b)
                @test ext_cuda._try_register_host_vector!(d_al1, UInt(301), ctx_11b, ctx_11b_id)
                al1_ptr = GC.@preserve d_al1 UInt(pointer(d_al1))
                reg_al1 = ext_cuda._HOST_ENV_REG_MAP[(ctx_11b_id, al1_ptr)]
                ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = (key_arg, _, _) -> begin
                    @lock ext_cuda._HOST_ENV_REG_LOCK begin
                        delete!(ext_cuda._HOST_ENV_REG_MAP, (ctx_11b_id, al1_ptr))
                        ext_cuda._HOST_ENV_REG_MAP[key_arg] = reg_al1
                    end
                    @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
                        ext_cuda._record_unsynced_ctx_locked!(UInt(301), ctx_11b)
                    end
                    return nothing
                end
                ok_al_unsafe = try
                    MPSKit.Defaults._with_test_hooks() do
                        ext_cuda._try_register_host_vector!(d_al2, UInt(302), ctx_11, ctx_11_id)
                    end
                finally
                    ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = nothing
                end
                @test !ok_al_unsafe
                @test ext_cuda._host_env_registered_count() == 1
                @test ext_cuda._host_env_registered_bytes() == sizeof(d_al1)
                MPSKit.reclaim_gpu_caches!()
                # `reg_al1` is still in `_HOST_ENV_REG_MAP` (live `d_al1`), now with `ctx_11b` safe!
                # Try registering `d_al2` on that same key: Block 1 evicts `reg_al1`; to hit Block 3
                # safe overwrite directly, reset and insert via hook with `ctx_11b` safe.
                ext_cuda._unregister_all_host_ranges!()
                @test ext_cuda._try_register_host_vector!(d_al1, UInt(301), ctx_11b, ctx_11b_id)
                reg_al1_s = ext_cuda._HOST_ENV_REG_MAP[(ctx_11b_id, al1_ptr)]
                ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = (key_arg, _, _) -> begin
                    @lock ext_cuda._HOST_ENV_REG_LOCK begin
                        delete!(ext_cuda._HOST_ENV_REG_MAP, (ctx_11b_id, al1_ptr))
                        ext_cuda._HOST_ENV_REG_MAP[key_arg] = reg_al1_s
                    end
                    return nothing
                end
                ok_al_safe = try
                    MPSKit.Defaults._with_test_hooks() do
                        ext_cuda._try_register_host_vector!(d_al2, UInt(302), ctx_11, ctx_11_id)
                    end
                finally
                    ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = nothing
                end
                @test ok_al_safe
                @test ext_cuda._host_env_registered_count() == 1
                @test ext_cuda._host_env_registered_bytes() == sizeof(d_al2)
                ext_cuda._unregister_all_host_ranges!()
                @test ext_cuda._host_env_registered_count() == 0
                @test ext_cuda._host_env_registered_bytes() == 0
            finally
                CUDA.context!(ctx_11)
                CUDA.unsafe_destroy!(ctx_11b)
            end
        finally
            ext_cuda._HOST_ENV_SYNC_FAIL_HOOK[] = nothing
            ext_cuda._HOST_ENV_INC_INFLIGHT_HOOK[] = nothing
            ext_cuda._HOST_ENV_PREFETCH_HOOK[] = nothing
            ext_cuda._HOST_ENV_BEFORE_UNREG_HOOK[] = nothing
            ext_cuda._HOST_ENV_REGISTER_INSERT_HOOK[] = nothing
            ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[] = old_reg_ov
            MPSKit.reclaim_gpu_caches!()
            ext_cuda._unregister_all_host_ranges!()
        end
    end

end
