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
end
