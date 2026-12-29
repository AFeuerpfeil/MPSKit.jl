using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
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
end
