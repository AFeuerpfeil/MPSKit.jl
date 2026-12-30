using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, SumSpace, eachspace, undef_blocks
using KrylovKit
using TensorKit
using TensorOperations
using MPSKit
using MPSKit: Defaults, default_allocator, SerialScheduler, DefaultAllocator

if !isdefined(@__MODULE__, :heisenberg_XXX)
    if isdefined(@__MODULE__, :TestSetup)
        using .TestSetup: heisenberg_XXX
    elseif isdefined(parentmodule(@__MODULE__), :TestSetup)
        using ..TestSetup: heisenberg_XXX
    else
        include(joinpath(@__DIR__, "..", "..", "setup", "testsetup.jl"))
        using .TestSetup: heisenberg_XXX
    end
end

const _CuVecCF32_E17 = CuVector{ComplexF32, CUDA.DeviceMemory}

# Hook throwing `OutOfGPUMemoryError` on the first `n` guarded allocations at `site`.
function _e17_oom_hook(site::Symbol, n::Int)
    left = Ref(n)
    return (s, bytes) -> begin
        if s === site && left[] > 0
            left[] -= 1
            throw(CUDA.OutOfGPUMemoryError(max(Int(bytes), 1)))
        end
        return nothing
    end
end

function _e17_with_hook(f, hook)
    MPSKit._TRANSFER_ALLOC_OOM_HOOK[] = hook
    try
        return Defaults._with_test_hooks(f)
    finally
        MPSKit._TRANSFER_ALLOC_OOM_HOOK[] = nothing
    end
end

@testset "E17: _apply_buffered OOM reclaim+retry" begin
    Random.seed!(17)
    ψ_inf = adapt(_CuVecCF32_E17, InfiniteMPS(randn, ComplexF32, [ℂ^2, ℂ^2], [ℂ^6, ℂ^6]))
    alloc = default_allocator(ψ_inf, SerialScheduler())
    @test !(alloc isa DefaultAllocator)
    tm = MPSKit.TransferMatrix(ψ_inf.AL, ψ_inf.AL; allocator = alloc)
    @test tm isa MPSKit.ProductTransferMatrix && length(tm.tms) == 2
    x = copy(ψ_inf.C[1])
    y_ref = foldr((a, b) -> a(b), tm.tms; init = x)
    y_ref_h = Array(y_ref.data)

    tmp = tempname() * ".jsonl"
    old_memlog = Defaults.memlog[]
    had_env = haskey(ENV, "MPSKIT_MEMLOG")
    old_env = had_env ? ENV["MPSKIT_MEMLOG"] : ""
    try
        had_env && delete!(ENV, "MPSKIT_MEMLOG")
        MPSKit.reload_config!()
        Defaults.set_memlog!(tmp)
        MPSKit._reset_decision_log!()

        @testset "retry succeeds at $site" for site in (:apply_buffered_out, :apply_buffered_tmp)
            n0 = MPSKit._TRANSFER_ALLOC_RETRY_COUNT[]
            y = _e17_with_hook(() -> tm(x), _e17_oom_hook(site, 1))
            @test MPSKit._TRANSFER_ALLOC_RETRY_COUNT[] == n0 + 1
            @test MPSKit._TRANSFER_ALLOC_RETRY_LAST[] === :ok
            @test maximum(abs, Array(y.data) .- y_ref_h) == 0
        end

        @testset "retry succeeds in KrylovKit._apply_inplace!" begin
            n0 = MPSKit._TRANSFER_ALLOC_RETRY_COUNT[]
            dst = similar(y_ref)
            w = _e17_with_hook(
                () -> KrylovKit._apply_inplace!(dst, tm, x), _e17_oom_hook(:apply_inplace_tmp, 1)
            )
            @test w === dst
            @test MPSKit._TRANSFER_ALLOC_RETRY_COUNT[] == n0 + 1
            @test MPSKit._TRANSFER_ALLOC_RETRY_LAST[] === :ok
            @test maximum(abs, Array(dst.data) .- y_ref_h) == 0
        end

        @testset "persistent OOM is rethrown after one retry" begin
            n0 = MPSKit._TRANSFER_ALLOC_RETRY_COUNT[]
            err = try
                _e17_with_hook(() -> tm(x), _e17_oom_hook(:apply_buffered_out, 2))
                nothing
            catch e
                e
            end
            @test err isa CUDA.OutOfGPUMemoryError
            @test MPSKit._TRANSFER_ALLOC_RETRY_COUNT[] == n0 + 1
            @test MPSKit._TRANSFER_ALLOC_RETRY_LAST[] === :failed
            # no leaked live state: a fresh apply still matches
            @test maximum(abs, Array(tm(x).data) .- y_ref_h) == 0
        end

        @testset "hook is inert outside _with_test_hooks" begin
            n0 = MPSKit._TRANSFER_ALLOC_RETRY_COUNT[]
            MPSKit._TRANSFER_ALLOC_OOM_HOOK[] = _e17_oom_hook(:apply_buffered_out, 1)
            try
                tm(x)
            finally
                MPSKit._TRANSFER_ALLOC_OOM_HOOK[] = nothing
            end
            @test MPSKit._TRANSFER_ALLOC_RETRY_COUNT[] == n0
        end

        blob = read(tmp, String)
        for tok in (
                "\"category\":\"transfer_alloc_oom_retry\"",
                "\"retry\":\"ok\"", "\"retry\":\"failed\"",
                "\"site\":\"apply_buffered_out\"", "\"site\":\"apply_buffered_tmp\"",
                "\"site\":\"apply_inplace_tmp\"",
                "\"req_bytes\"", "\"pre_free_bytes\"", "\"post_free_bytes\"",
                "\"pre_pool_reserved_bytes\"", "\"post_pool_reserved_bytes\"",
                "\"inalloc_free_bytes\"", "\"total_bytes\"",
            )
            @test occursin(tok, blob)
        end
    finally
        Defaults.memlog[] = old_memlog
        if had_env
            ENV["MPSKIT_MEMLOG"] = old_env
        else
            delete!(ENV, "MPSKIT_MEMLOG")
        end
        MPSKit.reload_config!()
        isfile(tmp) && rm(tmp)
    end

    @testset "_release_vumps_device_caches!" begin
        ψ1 = adapt(_CuVecCF32_E17, InfiniteMPS(randn, ComplexF32, [ℂ^2], [ℂ^4]))
        H = adapt(_CuVecCF32_E17, heisenberg_XXX(ComplexF32, Trivial; spin = 1 // 2))
        envs = environments(ψ1, H, ψ1)
        e0 = expectation_value(ψ1, H, envs)
        scratch = MPSKit.vumps_scratch(VUMPS(; verbosity = 0), ψ1, SerialScheduler())
        @test MPSKit._release_vumps_device_caches!(envs, scratch) === nothing
        @test Base.n_avail(scratch.pairs) == 1
        @test isapprox(expectation_value(ψ1, H, envs), e0; rtol = 1.0f-5)
    end

    @testset "E20: _with_transfer_alloc_retry pins HostEnvStorage-cached operands" begin
        storage = MPSKit.HostEnvStorage(; disk = false)
        h_x = [Array(x.data) |> d -> TensorMap(d, space(x)), Array(x.data) |> d -> TensorMap(d, space(x))]
        h_al = [TensorMap(Array(ψ_inf.AL[k].data), space(ψ_inf.AL[k])) for k in 1:2]
        DT_x = typeof(x)
        DT_al = typeof(ψ_inf.AL[1])

        for site in (:apply_buffered_out, :apply_buffered_tmp, :apply_inplace_tmp)
            x_cached = MPSKit._get_dev_slot(storage, h_x, 1, DT_x)
            al1_cached = MPSKit._get_dev_slot(storage, h_al, 1, DT_al)
            cold_slots = [similar(h_x[1])]
            cold_cached = MPSKit._get_dev_slot(storage, cold_slots, 1, DT_x)
            tm_cached = MPSKit.ProductTransferMatrix([
                MPSKit.SingleTransferMatrix(al1_cached, nothing, al1_cached, tm.tms[1].isflipped, tm.tms[1].backend, alloc),
                tm.tms[2],
            ])
            @test !MPSKit._is_freed(x_cached.data)
            @test !MPSKit._is_freed(al1_cached.data)
            @test !MPSKit._is_freed(cold_cached.data)
            n0 = MPSKit._TRANSFER_ALLOC_RETRY_COUNT[]
            if site === :apply_inplace_tmp
                dst = similar(y_ref)
                w = _e17_with_hook(
                    () -> KrylovKit._apply_inplace!(dst, tm_cached, x_cached),
                    _e17_oom_hook(site, 1),
                )
                @test w === dst
                @test maximum(abs, Array(dst.data) .- y_ref_h) == 0
            else
                y = _e17_with_hook(() -> tm_cached(x_cached), _e17_oom_hook(site, 1))
                @test maximum(abs, Array(y.data) .- y_ref_h) == 0
            end
            @test MPSKit._TRANSFER_ALLOC_RETRY_COUNT[] == n0 + 1
            @test MPSKit._TRANSFER_ALLOC_RETRY_LAST[] === :ok
            @test !MPSKit._is_freed(x_cached.data)
            @test !MPSKit._is_freed(al1_cached.data)
            @test MPSKit._is_freed(cold_cached.data)
            @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)
        end

        MPSKit.reclaim_gpu_caches!()
        @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)
    end

    @testset "Nested OOM at step 2 of 2-site ProductTransferMatrix / RegTransferMatrix preserves HostEnvStorage vec & lvec/rvec" begin
        rng = MersenneTwister(2028)
        P = ℂ^2
        V = ℂ^4
        W = ℂ^2
        ψ_mpo = adapt(_CuVecCF32_E17, InfiniteMPS(randn, ComplexF32, [P, P], [V, V]))
        O1_h = randn(rng, ComplexF32, W ⊗ P ← P ⊗ W)
        O2_h = randn(rng, ComplexF32, W ⊗ P ← P ⊗ W)
        O1_g = adapt(_CuVecCF32_E17, O1_h)
        O2_g = adapt(_CuVecCF32_E17, O2_h)
        alloc_mpo = default_allocator(ψ_mpo, SerialScheduler())
        bk_mpo = MPSKit.cached_cutensor_backend()
        tm1 = MPSKit.SingleTransferMatrix(ψ_mpo.AL[1], O1_g, ψ_mpo.AL[1], true, bk_mpo, alloc_mpo)
        tm2 = MPSKit.SingleTransferMatrix(ψ_mpo.AL[2], O2_g, ψ_mpo.AL[2], true, bk_mpo, alloc_mpo)
        tm_2site = MPSKit.ProductTransferMatrix([tm1, tm2])

        storage = MPSKit.HostEnvStorage(; disk = false)
        # `O::(W ⊗ P ← P ⊗ W)` has `space(O, 2) = P`, `space(O, 4) = W'`, so `right_virtualspace(O) = space(O, 4)' = W`.
        # `transfer_left` contracts `x[1 2; 4] * O[2 3; 5 -2]` where leg 2 is dual to `O[2]` and leg -2 matches `right_virtualspace(O)' = W'`.
        h_v = [randn(rng, ComplexF32, V ⊗ W' ← V) for _ in 1:2]
        DT_v = typeof(adapt(_CuVecCF32_E17, h_v[1]))
        v_slot = MPSKit._get_dev_slot(storage, h_v, 1, DT_v)
        v_ref_g = adapt(_CuVecCF32_E17, copy(h_v[1]))

        y_ref_2 = foldr((a, b) -> a(b), tm_2site.tms; init = v_ref_g)
        y_ref_2_h = Array(y_ref_2.data)

        # (a1) Inject OOM at the SECOND step (:transfer_left_dense call #2) of tm_2site(v_slot)
        old_bw_mode = Defaults.transfer_blockwise[]
        Defaults.set_transfer_blockwise!(:auto)
        try
            # Keep `cold_cached` in a separate slot owner so it stays resident alongside `v_slot`
            # until the OOM reclaim fires (same owner would evict/reuse its own 2-slot cache).
            cold_slots = [similar(h_v[1])]
            cold_cached = MPSKit._get_dev_slot(storage, cold_slots, 1, DT_v)
            v_slot = MPSKit._get_dev_slot(storage, h_v, 1, DT_v)
            dense_calls = Ref(0)
            hook_step2 = (site, bytes) -> begin
                if site === :transfer_left_dense
                    dense_calls[] += 1
                    if dense_calls[] == 2
                        throw(CUDA.OutOfGPUMemoryError(max(Int(bytes), 1)))
                    end
                end
                return nothing
            end
            y_res = _e17_with_hook(() -> tm_2site(v_slot), hook_step2)
            @test dense_calls[] == 2
            @test !MPSKit._is_freed(v_slot.data)
            @test MPSKit._is_freed(cold_cached.data)
            @test isapprox(Array(y_res.data), y_ref_2_h; rtol = 1.0f-4, atol = 1.0f-5)
            @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)
        finally
            Defaults.set_transfer_blockwise!(old_bw_mode)
        end

        # (a2) RegTransferMatrix wrapping 2-site ProductTransferMatrix with HostEnvStorage lvec/rvec
        V_lr = space(x)
        h_lr = [randn(rng, ComplexF32, V_lr) for _ in 1:2]
        DT_lr = typeof(adapt(_CuVecCF32_E17, h_lr[1]))
        lvec_ref = adapt(_CuVecCF32_E17, copy(h_lr[1]))
        rvec_ref = adapt(_CuVecCF32_E17, copy(h_lr[2]))
        reg_ref = MPSKit.RegTransferMatrix(tm, lvec_ref, rvec_ref)
        y_reg_ref_h = Array(reg_ref(x).data)

        h_x_lr = [TensorMap(Array(x.data), V_lr)]
        x_slot = MPSKit._get_dev_slot(storage, h_x_lr, 1, DT_lr)
        # Use a separate HostEnvStorage slot vector for rvec/lvec so both stay resident simultaneously
        h_l = [copy(h_lr[1])]
        h_r = [copy(h_lr[2])]
        lvec_slot = MPSKit._get_dev_slot(storage, h_l, 1, DT_lr)
        rvec_slot = MPSKit._get_dev_slot(storage, h_r, 1, DT_lr)
        reg_cached = MPSKit.RegTransferMatrix(tm, lvec_slot, rvec_slot)
        y_reg = _e17_with_hook(() -> reg_cached(x_slot), _e17_oom_hook(:apply_buffered_out, 1))
        @test !MPSKit._is_freed(x_slot.data)
        @test !MPSKit._is_freed(lvec_slot.data)
        @test !MPSKit._is_freed(rvec_slot.data)
        @test isapprox(Array(y_reg.data), y_reg_ref_h; rtol = 1.0f-4, atol = 1.0f-5)
        @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)
        MPSKit.reclaim_gpu_caches!()
    end

    @testset "Two-task reclaim protects concurrent worker B's cache-slot tensor" begin
        storage = MPSKit.HostEnvStorage(; disk = false)
        h_slots = [TensorMap(Array(x.data), space(x)), TensorMap(Array(x.data), space(x))]
        x_ref_h = Array(x.data)
        DT_x = typeof(x)

        ready = Channel{Nothing}(1)
        proceed = Channel{Nothing}(1)
        b_ok = Ref(false)

        task_b = Threads.@spawn begin
            t_b = MPSKit._get_dev_slot(storage, h_slots, 1, DT_x)
            put!(ready, nothing)
            take!(proceed)
            ok_freed = !MPSKit._is_freed(t_b.data)
            ok_data = ok_freed && (Array(t_b.data) == x_ref_h)
            ok_op = ok_freed && isapprox(norm(t_b), norm(x); rtol = 1.0f-5)
            b_ok[] = ok_freed && ok_data && ok_op
            return t_b
        end

        take!(ready)
        try
            MPSKit.reclaim_device_memory!(; gc = false)
            MPSKit.reclaim_gpu_caches!()
        finally
            put!(proceed, nothing)
        end
        t_b_ret = fetch(task_b)
        @test b_ok[]
        @test !MPSKit._is_freed(t_b_ret.data)
        @test Array(t_b_ret.data) == x_ref_h
        @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)

        # Once task B is finished (istaskdone), a subsequent reclaim can free the cache cleanly
        @test istaskdone(task_b)
        MPSKit.reclaim_gpu_caches!()
        ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
    end

    @testset "LazySum _record_reclaim_pins! preserves operator tensors" begin
        ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        MPSKit.reclaim_gpu_caches!()
        storage = MPSKit.HostEnvStorage(; disk = false)
        h_al = [TensorMap(Array(ψ_inf.AL[k].data), space(ψ_inf.AL[k])) for k in 1:2]
        h_cold = [TensorMap(Array(x.data), space(x))]
        DT_al = typeof(ψ_inf.AL[1])
        DT_x = typeof(x)
        al1_cached = MPSKit._get_dev_slot(storage, h_al, 1, DT_al)
        al2_cached = MPSKit._get_dev_slot(storage, h_al, 2, DT_al)
        cold_cached = MPSKit._get_dev_slot(storage, h_cold, 1, DT_x)
        tm_a = MPSKit.SingleTransferMatrix(al1_cached, nothing, al1_cached, tm.tms[1].isflipped, tm.tms[1].backend, alloc)
        tm_b = MPSKit.SingleTransferMatrix(al2_cached, nothing, al2_cached, tm.tms[2].isflipped, tm.tms[2].backend, alloc)
        lsum = MPSKit.LazySum([tm_a, tm_b])

        MPSKit._with_reclaim_pins(lsum) do
            st = MPSKit._current_reclaim_pin_stacks()
            @test st !== nothing
            MPSKit._push_pin_stack!(st, 1)
            try
                @test MPSKit._is_tensor_reclaim_pinned(al1_cached)
                @test MPSKit._is_tensor_reclaim_pinned(al2_cached)
                @test !MPSKit._is_tensor_reclaim_pinned(cold_cached)
                MPSKit.reclaim_gpu_caches!()
                @test !MPSKit._is_freed(al1_cached.data)
                @test !MPSKit._is_freed(al2_cached.data)
                @test MPSKit._is_freed(cold_cached.data)
            finally
                MPSKit._push_pin_stack!(st, -1)
            end
        end
        @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
    end

    @testset "Partial-slot reclaim, cleared guards, and OOM retry on slot writers" begin
        rng = MersenneTwister(351)
        ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        storage = MPSKit.HostEnvStorage(; disk = false)
        h_al = [TensorMap(Array(ψ_inf.AL[k].data), space(ψ_inf.AL[k])) for k in 1:2]
        DT_al = typeof(ψ_inf.AL[1])

        # 1. Partial single-slot reclaim (`p1 && !p2`): pin slot 1 only, leave slot 2 unpinned.
        al1_cached = MPSKit._get_dev_slot(storage, h_al, 1, DT_al)
        al2_cached = MPSKit._get_dev_slot(storage, h_al, 2, DT_al)
        cache_al = ext_cuda._get_dev_cache(h_al, DT_al)
        @test cache_al.ak1[] == cache_al.key1 && cache_al.ak2[] == cache_al.key2

        MPSKit._with_reclaim_pins(al1_cached) do
            st = MPSKit._current_reclaim_pin_stacks()
            MPSKit._push_pin_stack!(st, 1)
            try
                MPSKit.reclaim_gpu_caches!()
                @test !MPSKit._is_freed(al1_cached.data)
                @test MPSKit._is_freed(al2_cached.data)
                @test haskey(ext_cuda._HOST_ENV_DEV_CACHES, (cache_al.ctx_id, objectid(h_al), DT_al))
                @test !cache_al.cleared
                @test (cache_al.ak1[], cache_al.ak2[], cache_al.apk[]) ==
                    (cache_al.key1, cache_al.key2, cache_al.pf_key)
                @test (cache_al.key1 == 1 && cache_al.key2 == 0) ||
                    (cache_al.key2 == 1 && cache_al.key1 == 0)
            finally
                MPSKit._push_pin_stack!(st, -1)
            end
        end
        MPSKit.reclaim_gpu_caches!()
        @test cache_al.cleared
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        # 2. `cache.cleared` guards: _trim / _invalidate are no-ops, _get_dev_cache_impl replaces
        #    a cleared entry in the map, and `_ensure_sync_pinned_locked!` returns nothing.
        @test ext_cuda._trim_host_env_dev_cache_ext!(h_al; keep = nothing) === nothing
        @test ext_cuda._invalidate_host_env_dev_slot_slow!(h_al, 1) === nothing
        @test (@lock cache_al.lock ext_cuda._ensure_sync_pinned_locked!(cache_al, 4096)) === nothing
        @test isnothing(cache_al.sync_pinned)

        @lock ext_cuda._HOST_ENV_CACHE_LOCK begin
            ext_cuda._HOST_ENV_DEV_CACHES[(cache_al.ctx_id, objectid(h_al), DT_al)] = cache_al
            ext_cuda._sync_dev_caches_snapshot_locked!()
        end
        # _trim / _invalidate find `cache_al` in dict, hit `if c.cleared` early-exit cleanly
        # without mutating `epoch`, `task_gen`, `last_task`, or `last_key`.
        ep0, gen0 = cache_al.epoch, cache_al.task_gen
        @test ext_cuda._trim_host_env_dev_cache_ext!(h_al; keep = 1) === nothing
        @test cache_al.epoch == ep0 && cache_al.task_gen == gen0 &&
            isnothing(cache_al.last_task) && cache_al.last_key == 0
        @test ext_cuda._invalidate_host_env_dev_slot_slow!(h_al, 1) === nothing
        @test cache_al.epoch == ep0 && cache_al.task_gen == gen0 &&
            isnothing(cache_al.last_task) && cache_al.last_key == 0
        cache_al_rep = ext_cuda._get_dev_cache(h_al, DT_al)
        @test cache_al_rep !== cache_al
        @test !cache_al_rep.cleared

        # 3. Same-task OOM reclaim inside `_update_dev_slot!` on `SingleTransferMatrix` (`tm_s1` with
        #    dense MPO `O1_g`): triggers `:transfer_left_dense` OOM inside `_apply_inplace!`, which
        #    reclaims idle `cache_u` mid-operation via blockwise retry; verify `cache_u.cleared`,
        #    `cache_u.users[] == 0`, no detached `sync_pinned`, and write-through matches ref.
        MPSKit.reclaim_gpu_caches!()
        P_u = ℂ^2; V_u = ℂ^4; W_u = ℂ^2
        ψ_u = adapt(_CuVecCF32_E17, InfiniteMPS(randn, ComplexF32, [P_u, P_u], [V_u, V_u]))
        O_u_g = adapt(_CuVecCF32_E17, randn(rng, ComplexF32, W_u ⊗ P_u ← P_u ⊗ W_u))
        alloc_u = default_allocator(ψ_u, SerialScheduler())
        bk_u = MPSKit.cached_cutensor_backend()
        tm_s1 = MPSKit.SingleTransferMatrix(ψ_u.AL[1], O_u_g, ψ_u.AL[1], true, bk_u, alloc_u)
        @test tm_s1 isa MPSKit.SingleTransferMatrix
        x_mpo = adapt(_CuVecCF32_E17, randn(rng, ComplexF32, V_u ⊗ W_u' ← V_u))
        y_u_ref = Array(tm_s1(x_mpo).data)

        old_bw_u = Defaults.transfer_blockwise[]
        Defaults.set_transfer_blockwise!(:auto)
        try
            h_u = [randn(rng, ComplexF32, V_u ⊗ W_u' ← V_u) for _ in 1:2]
            DT_mpo = typeof(x_mpo)
            MPSKit._get_dev_slot(storage, h_u, 1, DT_mpo)
            cache_u = ext_cuda._get_dev_cache(h_u, DT_mpo)
            y_u = _e17_with_hook(
                () -> MPSKit._update_dev_slot!(storage, h_u, 2, tm_s1, x_mpo),
                _e17_oom_hook(:transfer_left_dense, 1),
            )
            @test cache_u.users[] == 0
            @test cache_u.cleared
            @test isnothing(cache_u.sync_pinned)
            @test cache_u.staging_pinned_bytes[] == 0
            @test isapprox(Array(y_u.data), y_u_ref; rtol = 1.0f-4, atol = 1.0f-5)
            @test isapprox(Array(h_u[2].data), y_u_ref; rtol = 1.0f-4, atol = 1.0f-5)
            MPSKit._free_temp_gpu_tensor!(y_u)
            MPSKit.reclaim_gpu_caches!()

            # Also test persistent OOM rethrow on `SingleTransferMatrix` leaves `cache.users[] == 0`
            # (`SU2Space` is `Bosonic` so `:transfer_left_dense` fires, but non-`UniqueFusion` so
            # blockwise fallback is ineligible and `CUDA.OutOfGPUMemoryError` is rethrown directly).
            P_su2 = SU2Space(1 // 2 => 1)
            V_su2 = SU2Space(0 => 2, 1 // 2 => 2)
            W_su2 = SU2Space(0 => 2)
            ψ_su2 = adapt(_CuVecCF32_E17, InfiniteMPS(randn, ComplexF32, [P_su2, P_su2], [V_su2, V_su2]))
            O_su2 = adapt(_CuVecCF32_E17, randn(rng, ComplexF32, W_su2 ⊗ P_su2 ← P_su2 ⊗ W_su2))
            tm_su2 = MPSKit.SingleTransferMatrix(ψ_su2.AL[1], O_su2, ψ_su2.AL[1], true, bk_u, alloc_u)
            x_su2 = adapt(_CuVecCF32_E17, randn(rng, ComplexF32, V_su2 ⊗ W_su2' ← V_su2))
            DT_su2 = typeof(x_su2)
            h_f = [randn(rng, ComplexF32, V_su2 ⊗ W_su2' ← V_su2)]
            MPSKit._get_dev_slot(storage, h_f, 1, DT_su2)
            cache_f = ext_cuda._get_dev_cache(h_f, DT_su2)
            err_u = try
                _e17_with_hook(
                    () -> MPSKit._update_dev_slot!(storage, h_f, 1, tm_su2, x_su2),
                    _e17_oom_hook(:transfer_left_dense, 1),
                )
                nothing
            catch e
                e
            end
            @test err_u isa CUDA.OutOfGPUMemoryError
            @test cache_f.users[] == 0
            MPSKit._free_temp_gpu_tensor!(x_su2)
            MPSKit._free_temp_gpu_tensor!(O_su2)
        finally
            Defaults.set_transfer_blockwise!(old_bw_u)
        end
        MPSKit.reclaim_gpu_caches!()

        # 4. Exercise `_alloc_dev_tensor_oom`'s internal reclaim path inside `_acquire_dev_dst!`
        #    via `_DEV_ALLOC_OOM_HOOK` without manual `reclaim_gpu_caches!()`. Because
        #    `_reclaim_for_gpu_oom!` does not call `_reclaim_host_env_dev_caches!()`, the
        #    active `cache_sz` remains live (`!cache_sz.cleared`) while OOM retry succeeds.
        DT_x = typeof(x)
        h_sz = [TensorMap(Array(x.data), space(x)), TensorMap(Array(x.data), space(x))]
        MPSKit._get_dev_slot(storage, h_sz, 1, DT_x)
        cache_sz = ext_cuda._get_dev_cache(h_sz, DT_x)
        x_new_h = randn(MersenneTwister(909), ComplexF32, space(x))
        x_new_g = adapt(_CuVecCF32_E17, x_new_h)
        sz_fired = Ref(false)
        ext_cuda._DEV_ALLOC_OOM_HOOK[] = (attempt, DT, V) -> begin
            if attempt == 1 && !sz_fired[]
                sz_fired[] = true
                throw(CUDA.OutOfGPUMemoryError(1024))
            end
            return nothing
        end
        ret_s = try
            Defaults._with_test_hooks() do
                MPSKit._set_dev_slot!(storage, h_sz, 2, x_new_g)
            end
        finally
            ext_cuda._DEV_ALLOC_OOM_HOOK[] = nothing
        end
        @test sz_fired[]
        @test !cache_sz.cleared
        @test cache_sz.users[] == 0
        @test Array(h_sz[2].data) == Array(x_new_h.data)
        @test Array(MPSKit._get_dev_slot(storage, h_sz, 2, DT_x).data) == Array(x_new_h.data)
        MPSKit._free_temp_gpu_tensor!(x_new_g)
        MPSKit.reclaim_gpu_caches!()

        # Also test `attempt <= 2` OOM (exercising `include_shared_caches = true` -> `attempt == 3`
        # fallback in `_alloc_dev_tensor_oom` with no manual `reclaim_gpu_caches!()`).
        h_z = [TensorMap(Array(x.data), space(x)), TensorMap(Array(x.data), space(x))]
        MPSKit._get_dev_slot(storage, h_z, 1, DT_x)
        cache_z = ext_cuda._get_dev_cache(h_z, DT_x)
        z_attempts = Ref(0)
        ext_cuda._DEV_ALLOC_OOM_HOOK[] = (attempt, DT, V) -> begin
            z_attempts[] = max(z_attempts[], attempt)
            if attempt <= 2
                throw(CUDA.OutOfGPUMemoryError(1024))
            end
            return nothing
        end
        ret_z = try
            Defaults._with_test_hooks() do
                MPSKit._zero_dev_slot!(storage, h_z, 2, DT_x)
            end
        finally
            ext_cuda._DEV_ALLOC_OOM_HOOK[] = nothing
        end
        @test z_attempts[] == 3
        @test !cache_z.cleared
        @test cache_z.users[] == 0
        @test maximum(abs, Array(ret_z.data)) == 0
        MPSKit.reclaim_gpu_caches!()

        # `_get_dev_slot` Lock-2 `cache.cleared` retry path via `_alloc_dev_tensor_oom` reclaim.
        h_g = [TensorMap(Array(x.data), space(x)), TensorMap(Array(x_new_h.data), space(x))]
        MPSKit._get_dev_slot(storage, h_g, 1, DT_x)
        cache_g = ext_cuda._get_dev_cache(h_g, DT_x)
        g_fired = Ref(false)
        ext_cuda._DEV_ALLOC_OOM_HOOK[] = (attempt, DT, V) -> begin
            if attempt == 1 && !g_fired[]
                g_fired[] = true
                MPSKit.reclaim_gpu_caches!()
                throw(CUDA.OutOfGPUMemoryError(1024))
            end
            return nothing
        end
        ret_g = try
            Defaults._with_test_hooks() do
                MPSKit._get_dev_slot(storage, h_g, 2, DT_x)
            end
        finally
            ext_cuda._DEV_ALLOC_OOM_HOOK[] = nothing
        end
        @test g_fired[]
        @test cache_g.cleared
        @test cache_g.users[] == 0
        @test isnothing(cache_g.sync_pinned)
        @test Array(ret_g.data) == Array(h_g[2].data)
        cache_g_new = ext_cuda._get_dev_cache(h_g, DT_x)
        @test cache_g_new !== cache_g && !cache_g_new.cleared
        MPSKit.reclaim_gpu_caches!()

        # 4b. `_update_qp_right_dev_slot!` normal + mid-op `cache.cleared` OOM safety
        MPSKit._free_temp_gpu_tensor!(x_mpo)
        h_qp = [randn(rng, ComplexF32, V_u ⊗ W_u ← V_u) for _ in 1:2]
        DT_qp = typeof(adapt(_CuVecCF32_E17, h_qp[1]))
        gbr_mpo = adapt(_CuVecCF32_E17, randn(rng, ComplexF32, V_u ⊗ W_u ← V_u))
        gr_mpo = adapt(_CuVecCF32_E17, randn(rng, ComplexF32, V_u ⊗ W_u ← V_u))
        α_qp = ComplexF32(0.5)
        ref_qp = MPSKit._qp_transfer_right(
            gbr_mpo, gr_mpo, O_u_g, ψ_u.AL[1], ψ_u.AL[1], ψ_u.AL[1], α_qp;
            backend = bk_u, allocator = alloc_u,
        )
        ref_qp_h = Array(ref_qp.data)
        MPSKit._free_temp_gpu_tensor!(ref_qp)
        MPSKit._update_qp_right_dev_slot!(
            storage, h_qp, 1, gbr_mpo, gr_mpo, O_u_g, ψ_u.AL[1], ψ_u.AL[1], ψ_u.AL[1], α_qp;
            backend = bk_u, allocator = alloc_u,
        )
        cache_qp = ext_cuda._get_dev_cache(h_qp, DT_qp)
        @test cache_qp.users[] == 0
        @test isapprox(Array(h_qp[1].data), ref_qp_h; rtol = 1.0f-4, atol = 1.0f-5)
        ext_cuda._DEV_ALLOC_OOM_HOOK[] = (attempt, DT, V) -> begin
            if attempt == 1
                MPSKit.reclaim_gpu_caches!()
                throw(CUDA.OutOfGPUMemoryError(1024))
            end
            return nothing
        end
        ret_qp = try
            Defaults._with_test_hooks() do
                MPSKit._update_qp_right_dev_slot!(
                    storage, h_qp, 2, gbr_mpo, gr_mpo, O_u_g, ψ_u.AL[1], ψ_u.AL[1], ψ_u.AL[1], α_qp;
                    backend = bk_u, allocator = alloc_u,
                )
            end
        finally
            ext_cuda._DEV_ALLOC_OOM_HOOK[] = nothing
        end
        @test cache_qp.cleared && cache_qp.users[] == 0
        @test isapprox(Array(h_qp[2].data), ref_qp_h; rtol = 1.0f-4, atol = 1.0f-5)
        cache_qp_new = ext_cuda._get_dev_cache(h_qp, DT_qp)
        @test cache_qp_new !== cache_qp && !cache_qp_new.cleared
        MPSKit._free_temp_gpu_tensor!(gr_mpo)
        MPSKit._free_temp_gpu_tensor!(gbr_mpo)
        MPSKit.reclaim_gpu_caches!()

        # 4c. `_set_dev_slot_block_ext!` & `_zero_dev_slot_block_ext!`: `users[] == 0` + cleared safety
        V_blk = SumSpace(ℂ^2, ℂ^2)
        h_b1 = BlockTensorMap{typeof(randn(rng, ComplexF32, ℂ^2 ← ℂ^2))}(undef, V_blk ← V_blk)
        for I in eachindex(h_b1)
            h_b1[I] = randn(rng, ComplexF32, eachspace(h_b1)[I])
        end
        h_blk = [h_b1, copy(h_b1)]
        DT_blk = MPSKit._like_tensortype(typeof(h_b1), _CuVecCF32_E17)
        dev_b1 = MPSKit._get_dev_slot(storage, h_blk, 1, DT_blk)
        cache_blk = ext_cuda._get_dev_cache(h_blk, DT_blk)
        x_blk_h = randn(rng, ComplexF32, eachspace(h_b1)[1])
        x_blk_g = adapt(_CuVecCF32_E17, x_blk_h)
        ext_cuda._set_dev_slot_block_ext!(storage, h_blk, 1, 1, x_blk_g)
        @test cache_blk.users[] == 0
        @test Array(h_blk[1][1].data) == Array(x_blk_h.data)
        ext_cuda._zero_dev_slot_block_ext!(storage, h_blk, 1, 1, dev_b1)
        @test cache_blk.users[] == 0
        @test maximum(abs, Array(h_blk[1][1].data)) == 0
        # `_get_dev_cache_impl` replacement when `cleared = true` is already set before acquire.
        @lock cache_blk.lock (@atomic cache_blk.cleared = true)
        ext_cuda._set_dev_slot_block_ext!(storage, h_blk, 2, 1, x_blk_g)
        cache_blk_rep = ext_cuda._get_dev_cache(h_blk, DT_blk)
        @test cache_blk_rep !== cache_blk && !cache_blk_rep.cleared && cache_blk_rep.users[] == 0
        @test Array(h_blk[2][1].data) == Array(x_blk_h.data)
        dev_b2 = adapt(_CuVecCF32_E17, h_blk[2])
        @lock cache_blk_rep.lock (@atomic cache_blk_rep.cleared = true)
        ext_cuda._zero_dev_slot_block_ext!(storage, h_blk, 2, 1, dev_b2)
        cache_blk_rep2 = ext_cuda._get_dev_cache(h_blk, DT_blk)
        @test cache_blk_rep2 !== cache_blk_rep && cache_blk_rep2.users[] == 0
        @test maximum(abs, Array(h_blk[2][1].data)) == 0

        # In-lock `cache.cleared` retry branch for `_set_dev_slot_block_ext!` and `_zero_dev_slot_block_ext!`
        # (Task B passes `_acquire_dev_cache` without blocking on `cache.lock`, increments
        # `users[]` to 1, blocks on `cache.lock`, and Task A marks `cleared = true`).
        t_sb = nothing
        saw_sb_user = false
        @lock cache_blk_rep2.lock begin
            t_sb = Threads.@spawn ext_cuda._set_dev_slot_block_ext!(storage, h_blk, 2, 1, x_blk_g)
            t0_sb = time()
            while time() - t0_sb < 5.0
                if cache_blk_rep2.users[] >= 1
                    saw_sb_user = true
                    break
                end
                yield()
            end
            @atomic cache_blk_rep2.cleared = true
        end
        wait(t_sb)
        @test saw_sb_user
        cache_blk_rep3 = ext_cuda._get_dev_cache(h_blk, DT_blk)
        @test cache_blk_rep3 !== cache_blk_rep2 && !cache_blk_rep3.cleared && cache_blk_rep3.users[] == 0
        @test Array(h_blk[2][1].data) == Array(x_blk_h.data)

        t_zb = nothing
        saw_zb_user = false
        @lock cache_blk_rep3.lock begin
            t_zb = Threads.@spawn ext_cuda._zero_dev_slot_block_ext!(storage, h_blk, 2, 1, dev_b2)
            t0_zb = time()
            while time() - t0_zb < 5.0
                if cache_blk_rep3.users[] >= 1
                    saw_zb_user = true
                    break
                end
                yield()
            end
            @atomic cache_blk_rep3.cleared = true
        end
        wait(t_zb)
        @test saw_zb_user
        cache_blk_rep4 = ext_cuda._get_dev_cache(h_blk, DT_blk)
        @test cache_blk_rep4 !== cache_blk_rep3 && !cache_blk_rep4.cleared && cache_blk_rep4.users[] == 0
        @test maximum(abs, Array(h_blk[2][1].data)) == 0

        MPSKit._free_temp_gpu_tensor!(dev_b2)
        MPSKit._free_temp_gpu_tensor!(x_blk_g)
        MPSKit.reclaim_gpu_caches!()

        # Mid-op `cache.cleared` recovery for `_set_dev_slot!`, `_zero_dev_slot!`, and
        # `_get_dev_slot_sparse` (calls `reclaim_gpu_caches!()` inside `_DEV_ALLOC_OOM_HOOK`).
        h_sc = [TensorMap(Array(x.data), space(x)), TensorMap(Array(x.data), space(x))]
        MPSKit._get_dev_slot(storage, h_sc, 1, DT_x)
        cache_sc = ext_cuda._get_dev_cache(h_sc, DT_x)
        x_sc_h = randn(MersenneTwister(910), ComplexF32, space(x))
        x_sc_g = adapt(_CuVecCF32_E17, x_sc_h)
        sc_fired = Ref(false)
        ext_cuda._DEV_ALLOC_OOM_HOOK[] = (attempt, DT, V) -> begin
            if attempt == 1 && !sc_fired[]
                sc_fired[] = true
                MPSKit.reclaim_gpu_caches!()
                throw(CUDA.OutOfGPUMemoryError(1024))
            end
            return nothing
        end
        try
            Defaults._with_test_hooks() do
                MPSKit._set_dev_slot!(storage, h_sc, 2, x_sc_g)
            end
        finally
            ext_cuda._DEV_ALLOC_OOM_HOOK[] = nothing
        end
        @test sc_fired[] && cache_sc.cleared && cache_sc.users[] == 0
        @test Array(h_sc[2].data) == Array(x_sc_h.data)
        MPSKit._free_temp_gpu_tensor!(x_sc_g)
        MPSKit.reclaim_gpu_caches!()

        h_zc = [TensorMap(Array(x.data), space(x)), TensorMap(Array(x.data), space(x))]
        MPSKit._get_dev_slot(storage, h_zc, 1, DT_x)
        cache_zc = ext_cuda._get_dev_cache(h_zc, DT_x)
        zc_fired = Ref(false)
        ext_cuda._DEV_ALLOC_OOM_HOOK[] = (attempt, DT, V) -> begin
            if attempt == 1 && !zc_fired[]
                zc_fired[] = true
                MPSKit.reclaim_gpu_caches!()
                throw(CUDA.OutOfGPUMemoryError(1024))
            end
            return nothing
        end
        ret_zc = try
            Defaults._with_test_hooks() do
                MPSKit._zero_dev_slot!(storage, h_zc, 2, DT_x)
            end
        finally
            ext_cuda._DEV_ALLOC_OOM_HOOK[] = nothing
        end
        @test zc_fired[] && cache_zc.cleared && cache_zc.users[] == 0
        @test maximum(abs, Array(ret_zc.data)) == 0
        MPSKit.reclaim_gpu_caches!()

        # Bounded 8-attempt cleared retry exhaustion fallback in `_commit_dev_slot_with_retry!`.
        # Force `cur.cleared = true` deterministically via `_HOST_ENV_COMMIT_RETRY_HOOK`
        # across all 8 loop attempts plus the fallback attempt (9 clears total).
        h_ex8 = [TensorMap(Array(x.data), space(x)), TensorMap(Array(x.data), space(x))]
        x_ex8_h = randn(MersenneTwister(911), ComplexF32, space(x))
        x_ex8_g = adapt(_CuVecCF32_E17, x_ex8_h)
        c_ex8_0 = ext_cuda._acquire_dev_cache(h_ex8, DT_x)
        ext_cuda._release_dev_cache!(c_ex8_0)
        clear_count = Threads.Atomic{Int}(0)
        seen_caches = Any[]
        ext_cuda._HOST_ENV_COMMIT_RETRY_HOOK[] = (c_cur, attempt) -> begin
            push!(seen_caches, c_cur)
            if attempt <= 9 && !c_cur.cleared
                @lock c_cur.lock (@atomic c_cur.cleared = true)
                Threads.atomic_add!(clear_count, 1)
            end
            return nothing
        end
        committed_ex8 = nothing
        try
            MPSKit.Defaults._with_test_hooks() do
                committed_ex8, tf_ex8, pf_ex8 = ext_cuda._commit_dev_slot_with_retry!(
                    storage.backing, h_ex8, 2, 2, x_ex8_g, x_ex8_g, c_ex8_0, DT_x
                )
                isnothing(tf_ex8) || MPSKit._free_temp_gpu_tensor!(tf_ex8)
                isnothing(pf_ex8) || MPSKit._free_temp_gpu_tensor!(pf_ex8)
            end
        finally
            ext_cuda._HOST_ENV_COMMIT_RETRY_HOOK[] = nothing
        end
        @test Array(h_ex8[2].data) == Array(x_ex8_h.data)
        @test Array(committed_ex8.data) == Array(x_ex8_h.data)
        @test clear_count[] == 9
        @test all(c -> c.users[] == 0, seen_caches)
        c_ex8_after = ext_cuda._get_dev_cache(h_ex8, DT_x)
        @test c_ex8_after.users[] == 0

        # Throwing from `_HOST_ENV_COMMIT_RETRY_HOOK` at attempt 2 releases `users` cleanly.
        h_th2 = [TensorMap(Array(x.data), space(x)), TensorMap(Array(x.data), space(x))]
        x_th2_g = adapt(_CuVecCF32_E17, x_ex8_h)
        c_th2_0 = ext_cuda._acquire_dev_cache(h_th2, DT_x)
        ext_cuda._release_dev_cache!(c_th2_0)
        th2_seen = Any[]
        ext_cuda._HOST_ENV_COMMIT_RETRY_HOOK[] = (c_cur, attempt) -> begin
            push!(th2_seen, c_cur)
            if attempt == 1
                @lock c_cur.lock (@atomic c_cur.cleared = true)
            elseif attempt == 2
                error("synthetic commit retry hook throw at attempt 2")
            end
            return nothing
        end
        th2_err = try
            MPSKit.Defaults._with_test_hooks() do
                ext_cuda._commit_dev_slot_with_retry!(
                    storage.backing, h_th2, 2, 2, x_th2_g, x_th2_g, c_th2_0, DT_x
                )
            end
            nothing
        catch e
            e
        finally
            ext_cuda._HOST_ENV_COMMIT_RETRY_HOOK[] = nothing
        end
        @test th2_err isa ErrorException
        @test length(th2_seen) == 2
        @test all(c -> c.users[] == 0, th2_seen)
        @test isempty(something(ext_cuda._current_task_dev_cache_stack(), Any[]))
        MPSKit._free_temp_gpu_tensor!(x_th2_g)
        MPSKit._free_temp_gpu_tensor!(x_ex8_g)
        MPSKit.reclaim_gpu_caches!()

        # 5. Sparse `_get_dev_slot_sparse`: test hit/eviction + OOM retry + rethrow (`users[] == 0`).
        V_sum = SumSpace(ℂ^4, ℂ^4)
        h_sp1 = SparseBlockTensorMap{typeof(randn(rng, ComplexF32, ℂ^4 ← ℂ^4))}(undef_blocks, V_sum ← V_sum)
        h_sp1[1, 1] = randn(rng, ComplexF32, eachspace(h_sp1)[1, 1])
        h_sp2 = SparseBlockTensorMap{typeof(h_sp1[1, 1])}(undef_blocks, V_sum ← V_sum)
        h_sp2[2, 2] = randn(rng, ComplexF32, eachspace(h_sp2)[2, 2])
        h_sp3 = SparseBlockTensorMap{typeof(h_sp1[1, 1])}(undef_blocks, V_sum ← V_sum)
        h_sp3[1, 2] = randn(rng, ComplexF32, eachspace(h_sp3)[1, 2])
        h_sp_slots = [h_sp1, h_sp2, h_sp3]
        DT_sp = MPSKit._like_tensortype(typeof(h_sp1), _CuVecCF32_E17)
        @test DT_sp <: ext_cuda._CuEnvSparseBlockTensorMap
        sp1 = MPSKit._get_dev_slot(storage, h_sp_slots, 1, DT_sp)
        @test Array(sp1[1, 1].data) == Array(h_sp1[1, 1].data)
        cache_sp = ext_cuda._get_dev_cache(h_sp_slots, DT_sp)
        @test cache_sp.users[] == 0
        # Hit slot 1 + evict via slots 2, 3
        sp1_hit = MPSKit._get_dev_slot(storage, h_sp_slots, 1, DT_sp)
        @test sp1_hit === sp1
        sp2 = MPSKit._get_dev_slot(storage, h_sp_slots, 2, DT_sp)
        sp3 = MPSKit._get_dev_slot(storage, h_sp_slots, 3, DT_sp)
        @test Array(sp2[2, 2].data) == Array(h_sp2[2, 2].data)
        @test Array(sp3[1, 2].data) == Array(h_sp3[1, 2].data)
        @test cache_sp.users[] == 0
        # OOM retry on sparse miss (`attempt == 1` throws, `attempt == 2` succeeds)
        sp_attempts = Ref(0)
        ext_cuda._DEV_ALLOC_OOM_HOOK[] = (attempt, DT, V) -> begin
            sp_attempts[] = max(sp_attempts[], attempt)
            attempt == 1 && throw(CUDA.OutOfGPUMemoryError(1024))
            return nothing
        end
        sp1_retry = try
            Defaults._with_test_hooks() do
                MPSKit._get_dev_slot(storage, h_sp_slots, 1, DT_sp)
            end
        finally
            ext_cuda._DEV_ALLOC_OOM_HOOK[] = nothing
        end
        @test sp_attempts[] == 2
        @test Array(sp1_retry[1, 1].data) == Array(h_sp1[1, 1].data)
        @test !cache_sp.cleared && cache_sp.users[] == 0
        cache_sp_r = ext_cuda._get_dev_cache(h_sp_slots, DT_sp)
        @test cache_sp_r.users[] == 0
        # Persistent OOM rethrow on sparse miss leaves `users[] == 0`
        ext_cuda._DEV_ALLOC_OOM_HOOK[] = (attempt, DT, V) -> throw(CUDA.OutOfGPUMemoryError(1024))
        err_sp = try
            Defaults._with_test_hooks() do
                MPSKit._get_dev_slot(storage, h_sp_slots, 2, DT_sp)
            end
            nothing
        catch e
            e
        finally
            ext_cuda._DEV_ALLOC_OOM_HOOK[] = nothing
        end
        @test err_sp isa CUDA.OutOfGPUMemoryError
        @test cache_sp_r.users[] == 0
        # Mid-op `cache.cleared` recovery on `_get_dev_slot_sparse`
        sp_clr_fired = Ref(false)
        ext_cuda._DEV_ALLOC_OOM_HOOK[] = (attempt, DT, V) -> begin
            if attempt == 1 && !sp_clr_fired[]
                sp_clr_fired[] = true
                MPSKit.reclaim_gpu_caches!()
                throw(CUDA.OutOfGPUMemoryError(1024))
            end
            return nothing
        end
        sp2_clr = try
            Defaults._with_test_hooks() do
                MPSKit._get_dev_slot(storage, h_sp_slots, 2, DT_sp)
            end
        finally
            ext_cuda._DEV_ALLOC_OOM_HOOK[] = nothing
        end
        @test sp_clr_fired[] && cache_sp_r.cleared && cache_sp_r.users[] == 0
        @test Array(sp2_clr[2, 2].data) == Array(h_sp2[2, 2].data)
        cache_sp_after = ext_cuda._get_dev_cache(h_sp_slots, DT_sp)
        @test cache_sp_after !== cache_sp_r && !cache_sp_after.cleared && cache_sp_after.users[] == 0
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        # 6. Per-owner teardown safety: dropping cache A for `owner` does NOT drop LRU or host
        #    registrations of a live sibling cache B (`DT2`) held by another task for the same `owner`.
        sib_dir = mktempdir()
        old_reg_ov = ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[]
        ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[] = true
        ext_cuda._unregister_all_host_ranges!()
        MPSKit._host_env_lru_reset!()
        try
            Defaults.with_config(; host_env_drop_pages = :auto) do
                h_sib_heap = randn(rng, ComplexF32, ℂ^128 ← ℂ^128)
                h_sib_mmap = MPSKit._to_host_tensor(
                    MPSKit.DiskStorage(; dir = sib_dir),
                    randn(rng, ComplexF32, ℂ^128 ← ℂ^128),
                )
                h_sib = [h_sib_heap, h_sib_mmap]
                oid_sib = objectid(h_sib)
                DT_sib1 = MPSKit._like_tensortype(typeof(h_sib[1]), _CuVecCF32_E17)
                DT_sib2 = MPSKit._like_tensortype(
                    typeof(TensorMap(zeros(Float32, 1, 1), ℂ^1 ← ℂ^1)),
                    CuVector{Float32, CUDA.DeviceMemory},
                )
                s1 = MPSKit._get_dev_slot(storage, h_sib, 1, DT_sib1)
                MPSKit._get_dev_slot(storage, h_sib, 2, DT_sib1)
                c_sib1 = ext_cuda._get_dev_cache(h_sib, DT_sib1)
                c_sib1_pinned = ext_cuda._host_env_registered_count()
                @test c_sib1_pinned > 0
                @test (@lock MPSKit._HOST_ENV_LRU.lock haskey(MPSKit._HOST_ENV_LRU.entries, (oid_sib, 2)))

                # Hold sibling DT2 cache open on another task so reclaim skips DT2 and drops DT1
                sib_ready = Channel{Any}(1)
                sib_done = Channel{Nothing}(1)
                t_sib = Threads.@spawn begin
                    c_sib2 = ext_cuda._acquire_dev_cache(h_sib, DT_sib2)
                    put!(sib_ready, c_sib2)
                    try
                        take!(sib_done)
                    finally
                        ext_cuda._release_dev_cache!(c_sib2)
                    end
                end
                c_sib2 = take!(sib_ready)
                try
                    MPSKit.reclaim_gpu_caches!()
                    @test c_sib1.cleared
                    @test !haskey(ext_cuda._HOST_ENV_DEV_CACHES, (c_sib1.ctx_id, oid_sib, DT_sib1))
                    @test MPSKit._is_freed(s1.data)
                    @test !c_sib2.cleared
                    @test haskey(ext_cuda._HOST_ENV_DEV_CACHES, (c_sib2.ctx_id, oid_sib, DT_sib2))
                    @test ext_cuda._host_env_registered_count() == c_sib1_pinned
                    @test (@lock MPSKit._HOST_ENV_LRU.lock haskey(MPSKit._HOST_ENV_LRU.entries, (oid_sib, 2)))
                finally
                    put!(sib_done, nothing)
                    wait(t_sib)
                end
                MPSKit.reclaim_gpu_caches!()
                @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
                @test ext_cuda._host_env_registered_count() == 0
                @test !(@lock MPSKit._HOST_ENV_LRU.lock haskey(MPSKit._HOST_ENV_LRU.entries, (oid_sib, 2)))
            end
        finally
            ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[] = old_reg_ov
            ext_cuda._unregister_all_host_ranges!()
            MPSKit._host_env_lru_reset!()
            rm(sib_dir; recursive = true, force = true)
        end
    end
end
