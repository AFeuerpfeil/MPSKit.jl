println("
-------------------------------------------
|   fixedpoint & reclaim_device_memory!   |
-------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: BufferAllocator, DynamicTol, AdaptiveKrylov, Defaults, adapt_solver,
    AC_hamiltonian, fixedpoint, reclaim_device_memory!
using TensorKit
using KrylovKit
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

@testset "reclaim_device_memory! (CPU)" begin
    @test isdefined(MPSKit, :reclaim_device_memory!)
    @test reclaim_device_memory!() === nothing
    @test reclaim_device_memory!(; include_pinned = true, gc = false, clear_host_caches = true) === nothing
    @test reclaim_device_memory!(; include_pinned = false, gc = true, clear_host_caches = false) === nothing
end

@testset "fixedpoint DynamicTol / AdaptiveKrylov lowering & catch-all" begin
    Random.seed!(42)
    H = repeat(transverse_field_ising(; g = 1.5), 2)
    ψ = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^6, 2))
    envs = environments(ψ, H, ψ; storage = MPSKit.MemoryStorage())
    Hac = AC_hamiltonian(1, ψ, H, ψ, envs)
    ac0 = ψ.AC[1]

    # Reference solve with concrete Lanczos
    alg_ref = Lanczos(; tol = 1.0e-10, krylovdim = 20, maxiter = 100)
    λ_ref, v_ref, _ = fixedpoint(Hac, copy(ac0), :SR, alg_ref)

    # Defaults.alg_eigsolve() returns DynamicTol by default
    alg_def = Defaults.alg_eigsolve()
    @test alg_def isa DynamicTol
    λ_def, v_def, _ = fixedpoint(Hac, copy(ac0), :SR, alg_def)
    @test λ_def ≈ λ_ref rtol = 1.0e-5
    @test abs(dot(v_def, v_ref)) ≈ 1.0 atol = 1.0e-4

    # Explicit DynamicTol matches lowered adapt_solver(alg)
    alg_dyn = DynamicTol(Lanczos(; krylovdim = 20, maxiter = 100); tol_min = 1.0e-10, tol_max = 1.0e-2)
    λ_dyn, v_dyn, _ = fixedpoint(Hac, copy(ac0), :SR, alg_dyn)
    @test λ_dyn ≈ λ_ref rtol = 1.0e-8
    @test abs(dot(v_dyn, v_ref)) ≈ 1.0 atol = 1.0e-6

    # Explicit AdaptiveKrylov (cold start -> krylovdim_min/iter_min, tol_min)
    alg_ak = AdaptiveKrylov(
        Float64; ishermitian = true,
        krylovdim_min = 16, krylovdim_max = 32,
        iter_min = 50, iter_max = 100,
        tol_min = 1.0e-10, tol_max = 1.0e-2,
    )
    λ_ak, v_ak, _ = fixedpoint(Hac, copy(ac0), :SR, alg_ak)
    @test λ_ak ≈ λ_ref rtol = 1.0e-8
    @test abs(dot(v_ak, v_ref)) ≈ 1.0 atol = 1.0e-6

    # 5-arg scratch::BufferAllocator variant for DynamicTol and AdaptiveKrylov
    buf = BufferAllocator()
    λ_dyn_s, v_dyn_s, _ = fixedpoint(Hac, copy(ac0), :SR, alg_dyn, buf)
    @test λ_dyn_s ≈ λ_ref rtol = 1.0e-8
    @test !MPSKit.in_scratch(v_dyn_s, buf)

    λ_ak_s, v_ak_s, _ = fixedpoint(Hac, copy(ac0), :SR, alg_ak, buf)
    @test λ_ak_s ≈ λ_ref rtol = 1.0e-8
    @test !MPSKit.in_scratch(v_ak_s, buf)

    # Non-BufferAllocator scratch forwards cleanly
    λ_dyn_n, _, _ = fixedpoint(Hac, copy(ac0), :SR, alg_dyn, MPSKit.DefaultAllocator())
    @test λ_dyn_n ≈ λ_ref rtol = 1.0e-8

    # Catch-all throws informative ArgumentError with adapt_solver hint
    err = try
        fixedpoint(Hac, copy(ac0), :SR, GMRES())
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("adapt_solver", sprint(showerror, err))

    # DynamicTol wrapping an unsupported inner solver also throws ArgumentError (no recursion)
    err_wrap = try
        fixedpoint(Hac, copy(ac0), :SR, DynamicTol(MPSKit.DefaultAlgorithm()))
        nothing
    catch e
        e
    end
    @test err_wrap isa ArgumentError
    @test occursin("adapt_solver", sprint(showerror, err_wrap))
end

@testset "TensorKit _WEIGHTS_CACHE bounded trim" begin
    old_mode = Defaults.tk_cache_trim[]
    old_bytes = Defaults.tk_cache_trim_bytes[]
    try
        @test Defaults.tk_cache_trim_mode() === :auto
        @test Defaults.tk_cache_trim_threshold_bytes() == 256 * 1024 * 1024

        @test Defaults.set_tk_cache_trim!(:off) === :off
        @test Defaults.tk_cache_trim_mode() === :off
        @test Defaults.set_tk_cache_trim!("AUTO") === :auto
        @test Defaults.tk_cache_trim_mode() === :auto
        @test_throws ArgumentError Defaults.set_tk_cache_trim!(:invalid)

        withenv_config("MPSKIT_TK_CACHE_TRIM" => "off") do
            @test Defaults.tk_cache_trim_mode() === :off
        end
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "bogus") do
            @test_throws ArgumentError Defaults.tk_cache_trim_mode()
        end

        @test Defaults.set_tk_cache_trim_bytes!(1024) == 1024
        @test Defaults.tk_cache_trim_threshold_bytes() == 1024
        @test_throws ArgumentError Defaults.set_tk_cache_trim_bytes!(-1)
        Defaults.set_tk_cache_trim_bytes!(256 * 1024 * 1024)

        withenv_config("MPSKIT_TK_CACHE_TRIM_BYTES" => "0") do
            @test Defaults.tk_cache_trim_threshold_bytes() == 0
        end
        withenv_config("MPSKIT_TK_CACHE_TRIM_BYTES" => "-5") do
            @test_throws ArgumentError Defaults.tk_cache_trim_threshold_bytes()
        end
        withenv_config("MPSKIT_TK_CACHE_TRIM_BYTES" => "notanint") do
            @test_throws ArgumentError Defaults.tk_cache_trim_threshold_bytes()
        end

        @test isdefined(TensorKit, :cache_bytes)
        @test isdefined(TensorKit, :empty_caches!)
        TensorKit.empty_caches!(; weights_only = true)
        @test TensorKit.cache_bytes(; weights_only = true) == 0

        rng = MersenneTwister(12345)
        V = SU2Space(0 => 2, 1 // 2 => 2, 1 => 1)
        W = V ⊗ V ← V ⊗ V
        x = randn(rng, Float64, W)
        w_ref = KrylovKit.innerweights(x)
        @test w_ref isa Vector{Float64}
        wb = TensorKit.cache_bytes(; weights_only = true)
        @test wb == sizeof(w_ref)
        ss_cache = only(TensorKit.MemoizationKit.cache_info(TensorKit.sectorstructure)).second
        @test !isempty(ss_cache)

        # At or below threshold: reclaim keeps _WEIGHTS_CACHE
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_CACHE_TRIM_BYTES" => string(wb)) do
            reclaim_device_memory!(; gc = false)
            @test TensorKit.cache_bytes(; weights_only = true) == wb
        end

        # Above threshold with opt-out: reclaim keeps _WEIGHTS_CACHE
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "off", "MPSKIT_TK_CACHE_TRIM_BYTES" => string(wb - 1)) do
            reclaim_device_memory!(; gc = false)
            @test TensorKit.cache_bytes(; weights_only = true) == wb
        end

        # Above threshold with :auto: reclaim clears _WEIGHTS_CACHE, preserves MemoizationKit caches
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_CACHE_TRIM_BYTES" => string(wb - 1)) do
            reclaim_device_memory!(; gc = false)
            @test TensorKit.cache_bytes(; weights_only = true) == 0
            @test !isempty(ss_cache)
        end

        # Recompute yields bit-identical weights
        w_re = KrylovKit.innerweights(x)
        @test all(a === b for (a, b) in zip(w_re, w_ref))
        @test TensorKit.cache_bytes(; weights_only = true) == wb

        # CPU _release_allocator! respects threshold, opt-out, and active-buffer guard
        buf = BufferAllocator()
        buf.offset = 64
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_CACHE_TRIM_BYTES" => "0") do
            MPSKit._release_allocator!(buf)
            @test TensorKit.cache_bytes(; weights_only = true) == wb
        end
        buf.offset = 0
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_CACHE_TRIM_BYTES" => string(wb)) do
            MPSKit._release_allocator!(buf)
            @test TensorKit.cache_bytes(; weights_only = true) == wb
        end
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "off", "MPSKIT_TK_CACHE_TRIM_BYTES" => "0") do
            MPSKit._release_allocator!(buf)
            @test TensorKit.cache_bytes(; weights_only = true) == wb
        end
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_CACHE_TRIM_BYTES" => string(wb - 1)) do
            MPSKit._release_allocator!(buf)
            @test TensorKit.cache_bytes(; weights_only = true) == 0
        end

        # Explicit clear_host_caches = true clears even when opted out
        @test all(a === b for (a, b) in zip(KrylovKit.innerweights(x), w_ref))
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "off", "MPSKIT_TK_CACHE_TRIM_BYTES" => string(wb + 1024)) do
            reclaim_device_memory!(; gc = false, clear_host_caches = true)
            @test TensorKit.cache_bytes(; weights_only = true) == 0
        end

        # CPU SU(2) Krylov eigsolve is bit-identical before and after reclaim
        op(v) = v + v'
        x0 = randn(MersenneTwister(99), Float64, W)
        x0 = x0 + x0'
        alg = Lanczos(; tol = 1.0e-12, krylovdim = 12, maxiter = 30)
        vals1, vecs1, _ = eigsolve(op, copy(x0), 1, :LR, alg)
        withenv_config("MPSKIT_TK_CACHE_TRIM" => "auto", "MPSKIT_TK_CACHE_TRIM_BYTES" => "0") do
            reclaim_device_memory!(; gc = false)
        end
        vals2, vecs2, _ = eigsolve(op, copy(x0), 1, :LR, alg)
        @test vals1[1] === vals2[1]
        @test all(a === b for (a, b) in zip(vecs1[1].data, vecs2[1].data))
    finally
        Defaults.tk_cache_trim[] = old_mode
        Defaults.tk_cache_trim_bytes[] = old_bytes
    end
end

@testset "TensorKit device tree-cache trim defaults" begin
    old_dev_bytes = Defaults.tk_device_cache_trim_bytes[]
    try
        @test Defaults.tk_device_cache_trim_threshold_bytes() == 256 * 1024 * 1024
        @test Defaults.set_tk_device_cache_trim_bytes!(2048) == 2048
        @test Defaults.tk_device_cache_trim_threshold_bytes() == 2048
        @test_throws ArgumentError Defaults.set_tk_device_cache_trim_bytes!(-1)
        Defaults.set_tk_device_cache_trim_bytes!(256 * 1024 * 1024)

        withenv_config("MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => "0") do
            @test Defaults.tk_device_cache_trim_threshold_bytes() == 0
        end
        withenv_config("MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => "-5") do
            @test_throws ArgumentError Defaults.tk_device_cache_trim_threshold_bytes()
        end
        withenv_config("MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES" => "notanint") do
            @test_throws ArgumentError Defaults.tk_device_cache_trim_threshold_bytes()
        end
        @test TensorKit.cache_bytes(; device_only = true) == 0
        @test reclaim_device_memory!(; gc = false) === nothing
    finally
        Defaults.tk_device_cache_trim_bytes[] = old_dev_bytes
    end
end

struct _NoGetindexVec <: AbstractVector{Int}
    n::Int
end
Base.size(v::_NoGetindexVec) = (v.n,)
Base.getindex(::_NoGetindexVec, ::Int) = error("getindex must not be called during pin traversal")

@testset "Reclaim pin stack (_with_reclaim_pins) & concrete dispatch" begin
    @test MPSKit._current_reclaim_pin_stacks() === nothing
    @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)
    @test MPSKit._RECLAIM_PINNED_COUNT[] == 0

    t1 = randn(Float64, ℂ^2 ← ℂ^2)
    t2 = randn(Float64, ℂ^3 ← ℂ^3)
    t3 = randn(Float64, ℂ^4 ← ℂ^4)
    A_mps = randn(Float64, ℂ^2 ⊗ ℂ^2 ← ℂ^2)
    tm1 = MPSKit.SingleTransferMatrix(A_mps, nothing, A_mps, false, MPSKit.DefaultBackend(), MPSKit.DefaultAllocator())
    tm_prod = MPSKit.ProductTransferMatrix([tm1, tm1])
    tm_reg = MPSKit.RegTransferMatrix(tm_prod, t1, t2)

    # Empty tuple fast path does not allocate or populate the pin stack
    MPSKit._with_reclaim_pins(()) do
        @test MPSKit._current_reclaim_pin_stacks() === nothing
    end

    # Nesting, unioning via _push_pin_stack!, and exception cleanup
    MPSKit._with_reclaim_pins(t1) do
        s1 = MPSKit._current_reclaim_pin_stacks()
        @test s1 !== nothing
        n1 = length(s1.ids)
        @test n1 > 0 && isempty(s1.objs)

        MPSKit._with_reclaim_pins(t2, tm_reg) do
            s2 = MPSKit._current_reclaim_pin_stacks()
            @test s2 === s1
            @test length(s2.ids) > n1 && isempty(s2.objs)
            @test MPSKit._is_tensor_reclaim_pinned(t1) == false
            MPSKit._push_pin_stack!(s2, 1)
            try
                @test MPSKit._RECLAIM_PINNED_COUNT[] > 0
                @test MPSKit._is_tensor_reclaim_pinned(t1)
                @test MPSKit._is_tensor_reclaim_pinned(t2)
                @test MPSKit._is_tensor_reclaim_pinned(A_mps)
                @test !MPSKit._is_tensor_reclaim_pinned(t3)
            finally
                MPSKit._push_pin_stack!(s2, -1)
            end
            @test MPSKit._RECLAIM_PINNED_COUNT[] == 0
            @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)

            # Separate spawned task has its own isolated pin stack (concurrent dev-cache
            # protection handles cross-task safety for shared HostEnvStorage caches).
            child_empty = fetch(Threads.@spawn MPSKit._current_reclaim_pin_stacks() === nothing)
            @test child_empty
        end

        s_after = MPSKit._current_reclaim_pin_stacks()
        @test s_after === s1 && length(s_after.ids) == n1 && isempty(s_after.objs)
        @test_throws ErrorException MPSKit._with_reclaim_pins(t3) do
            error("boom")
        end
        s_after_err = MPSKit._current_reclaim_pin_stacks()
        @test s_after_err === s1 && length(s_after_err.ids) == n1 && isempty(s_after_err.objs)
    end
    @test MPSKit._current_reclaim_pin_stacks() === nothing
    @test MPSKit._RECLAIM_PINNED_COUNT[] == 0
    @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)

    # Arbitrary AbstractVector does NOT trigger getindex during _record_reclaim_pins!
    bad_vec = _NoGetindexVec(4)
    MPSKit._record_reclaim_pins!(bad_vec, 1)
    @test MPSKit._RECLAIM_PINNED_COUNT[] == 0
    MPSKit._record_reclaim_pins!(bad_vec, -1)

    # Steady-state `_with_reclaim_pins` on a warmed task stack allocates EXACTLY 0 B
    # (stores UInt dataids in `Vector{UInt}`, zero boxing of immutable TensorMap/TransferMatrix).
    function _warm_pin_noop(a, b, c)
        return MPSKit._with_reclaim_pins(a, b, c) do
            return 1
        end
    end
    _warm_pin_noop(tm_prod, t1, t2)
    _warm_pin_noop(tm_prod, t1, t2)
    @test @allocated(_warm_pin_noop(tm_prod, t1, t2)) == 0
    @test MPSKit._current_reclaim_pin_stacks() === nothing

    # Verify warm CPU `_apply_inplace!` routes to `_apply_inplace_product_cpu!` (skipping
    # `_with_reclaim_pins` and device retry indirection, matching raw CPU baseline), and
    # wrapping in `_with_reclaim_pins` (simulating the device branch) adds EXACTLY 0 B steady state.
    Random.seed!(101)
    ψ_cpu = InfiniteMPS(randn, Float64, [ℂ^2, ℂ^2], [ℂ^4, ℂ^4])
    buf_cpu = BufferAllocator()
    tm_cpu = MPSKit.TransferMatrix(ψ_cpu.AL, ψ_cpu.AL; allocator = buf_cpu)
    x_cpu = copy(ψ_cpu.C[1])
    dst_cpu = similar(x_cpu)
    function _warm_apply_inplace!(dst, tm, x)
        return KrylovKit._apply_inplace!(dst, tm, x)
    end
    function _warm_apply_inplace_with_pins!(dst, tm, x)
        return MPSKit._with_reclaim_pins(tm.tms, x, dst) do
            KrylovKit._apply_inplace!(dst, tm, x)
        end
    end
    function _warm_check_and_raw!(d, t, v)
        tms = t.tms
        T = scalartype(v)
        V = space(v)
        for k in reverse(eachindex(tms))
            tm_k = tms[k]
            V = MPSKit._transfer_space(tm_k, V)
            isnothing(V) && return nothing
            T = promote_type(
                T, scalartype(tm_k.above), scalartype(tm_k.below), MPSKit._scalartype(tm_k.middle)
            )
        end
        T = TensorKit.promote_permute(T, sectortype(v))
        (space(d) == V && scalartype(d) === T) || return nothing
        return MPSKit._apply_inplace_product_cpu!(d, tms, v, last(tms).allocator, T, TensorKit.similarstoragetype(storagetype(v), T))
    end
    _warm_apply_inplace!(dst_cpu, tm_cpu, x_cpu)
    _warm_apply_inplace_with_pins!(dst_cpu, tm_cpu, x_cpu)
    _warm_check_and_raw!(dst_cpu, tm_cpu, x_cpu)
    a_full = @allocated(_warm_apply_inplace!(dst_cpu, tm_cpu, x_cpu))
    a_base = @allocated(_warm_check_and_raw!(dst_cpu, tm_cpu, x_cpu))
    a_pinned = @allocated(_warm_apply_inplace_with_pins!(dst_cpu, tm_cpu, x_cpu))
    @test a_full == a_base
    @test a_pinned == a_full
    @test MPSKit._current_reclaim_pin_stacks() === nothing

    # If MPSKitCUDAExt is loaded, verify LazySum._record_reclaim_pins! pins every op in x.ops
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    if !isnothing(ext_cuda)
        lsum_cpu = MPSKit.LazySum([t1, t2])
        MPSKit._with_reclaim_pins(lsum_cpu) do
            st = MPSKit._current_reclaim_pin_stacks()
            @test st !== nothing
            MPSKit._push_pin_stack!(st, 1)
            try
                @test MPSKit._is_tensor_reclaim_pinned(t1)
                @test MPSKit._is_tensor_reclaim_pinned(t2)
                @test !MPSKit._is_tensor_reclaim_pinned(t3)
            finally
                MPSKit._push_pin_stack!(st, -1)
            end
        end
        @test MPSKit._RECLAIM_PINNED_COUNT[] == 0
        @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)
    end
end

mutable struct _CountingThrowingAllocator
    fail_at::Int
    alloc_count::Int
    alloc_ids::Vector{UInt}
    free_ids::Vector{UInt}
    cp_count::Int
    reset_count::Int
    reset_cps::Vector{Int}
    keepalive::Vector{Any}
end
_CountingThrowingAllocator(fail_at::Int = 0) =
    _CountingThrowingAllocator(fail_at, 0, UInt[], UInt[], 0, 0, Int[], Any[])

function MPSKit.TensorOperations.allocator_checkpoint!(a::_CountingThrowingAllocator)
    a.cp_count += 1
    return a.cp_count
end
function MPSKit.TensorOperations.allocator_reset!(a::_CountingThrowingAllocator, cp)
    a.reset_count += 1
    push!(a.reset_cps, cp)
    return nothing
end
function MPSKit.TensorOperations.tensoralloc(
        ::Type{A}, structure, ::Val{istemp}, a::_CountingThrowingAllocator
    ) where {A <: AbstractArray, istemp}
    a.alloc_count += 1
    a.alloc_count == a.fail_at && error("injected alloc failure at $(a.alloc_count)")
    obj = MPSKit.TensorOperations.tensoralloc(A, structure, Val(istemp), MPSKit.DefaultAllocator())
    push!(a.keepalive, obj)
    push!(a.alloc_ids, objectid(obj))
    return obj
end
function MPSKit.TensorOperations.tensorfree!(obj::AbstractArray, a::_CountingThrowingAllocator)
    push!(a.free_ids, objectid(obj))
    return nothing
end

struct _ThrowCheckpointAllocator end
MPSKit.allocator_checkpoint!(::_ThrowCheckpointAllocator) = error("injected checkpoint failure")

@testset "Transfer hot-path methods: zero Core.Box, concrete return_types, CPU loop correctness" begin
    # Verify lowered ASTs of transfer hot-path methods (and ProductTransferMatrix _apply_inplace!)
    # contain zero `Core.Box` cells (no boxed captures in closures).
    function _ast_box_count(m::Method)
        ci = Base.uncompressed_ast(m)
        return count(s -> occursin("Core.Box", string(s)), ci.code)
    end
    for fn in (
            MPSKit._apply_buffered,
            MPSKit._apply_buffered_cpu,
            MPSKit._apply_buffered_device,
            MPSKit._apply_buffered_impl,
            MPSKit._alloc_transfer_buffered_out,
            MPSKit._alloc_transfer_tmp,
            MPSKit._apply_chain,
            MPSKit._apply_chain_device,
            MPSKit._apply_inplace_product_cpu!,
            MPSKit._apply_inplace_product_device!,
            MPSKit._apply_inplace_product_impl!,
        )
        for m in methods(fn)
            @test _ast_box_count(m) == 0
        end
    end
    for m in methods(KrylovKit._apply_inplace!, Tuple{Any, MPSKit.ProductTransferMatrix, Any})
        @test _ast_box_count(m) == 0
    end

    # Concrete return_types for CPU _apply_buffered, _apply_buffered_cpu, and KrylovKit._apply_inplace!
    P_u1 = Rep[U₁](1 // 2 => 1, -1 // 2 => 1)
    V1_u1 = Rep[U₁](0 => 4, 1 => 4, -1 => 4)
    V2_u1 = Rep[U₁](1 // 2 => 4, -1 // 2 => 4)
    A1_u1 = randn(ComplexF64, V1_u1 ⊗ P_u1 ← V2_u1)
    A2_u1 = randn(ComplexF64, V2_u1 ⊗ P_u1 ← V1_u1)
    ptm_u1 = MPSKit.ProductTransferMatrix([
        MPSKit.TransferMatrix(A1_u1, A1_u1),
        MPSKit.TransferMatrix(A2_u1, A2_u1),
    ])
    v_u1 = randn(ComplexF64, V1_u1 ← V1_u1)
    buf_u1 = BufferAllocator()
    ptm_u1_buf = MPSKit.ProductTransferMatrix([
        MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = buf_u1),
        MPSKit.TransferMatrix(A2_u1, A2_u1; allocator = buf_u1),
    ])

    for (ptm_case, alloc_obj, out_obj) in (
            (ptm_u1, MPSKit.DefaultAllocator(), nothing),
            (ptm_u1_buf, buf_u1, buf_u1),
        )
        tms_t = typeof(ptm_case.tms)
        alloc_t = typeof(alloc_obj)
        out_t = typeof(out_obj)
        rt_cpu = Base.return_types(
            MPSKit._apply_buffered_cpu,
            (tms_t, typeof(v_u1), alloc_t, out_t, typeof(space(v_u1)), Type{ComplexF64}, Type{Vector{ComplexF64}}),
        )
        @test length(rt_cpu) == 1
        @test rt_cpu[1] === typeof(v_u1)

        rt_buf = Base.return_types(
            MPSKit._apply_buffered,
            (tms_t, typeof(v_u1), alloc_t),
        )
        @test length(rt_buf) == 1
        @test rt_buf[1] === typeof(v_u1)

        rt_buf_out = Base.return_types(
            MPSKit._apply_buffered,
            (tms_t, typeof(v_u1), alloc_t, out_t),
        )
        @test length(rt_buf_out) == 1
        @test rt_buf_out[1] === typeof(v_u1)

        rt_inp = Base.return_types(
            KrylovKit._apply_inplace!,
            (typeof(v_u1), typeof(ptm_case), typeof(v_u1)),
        )
        @test length(rt_inp) == 1
        @test rt_inp[1] === Union{Nothing, typeof(v_u1)}

        # Device-path shared helpers (`_with_transfer_alloc_retry` forwards CPU storage directly)
        rt_impl = Base.return_types(
            MPSKit._apply_buffered_impl,
            (tms_t, typeof(v_u1), alloc_t, out_t, typeof(space(v_u1)), Type{ComplexF64}, Type{Vector{ComplexF64}}),
        )
        @test length(rt_impl) == 1
        @test rt_impl[1] === typeof(v_u1)

        rt_inp_cpu = Base.return_types(
            MPSKit._apply_inplace_product_cpu!,
            (typeof(v_u1), tms_t, typeof(v_u1), alloc_t, Type{ComplexF64}, Type{Vector{ComplexF64}}),
        )
        @test length(rt_inp_cpu) == 1
        @test rt_inp_cpu[1] === typeof(v_u1)

        rt_inp_impl = Base.return_types(
            MPSKit._apply_inplace_product_impl!,
            (typeof(v_u1), tms_t, typeof(v_u1), alloc_t, Type{ComplexF64}, Type{Vector{ComplexF64}}),
        )
        @test length(rt_inp_impl) == 1
        @test rt_inp_impl[1] === typeof(v_u1)

        rt_alloc_out = Base.return_types(
            MPSKit._alloc_transfer_buffered_out,
            (Type{Vector{ComplexF64}}, Type{typeof(v_u1)}, typeof(space(v_u1)), Type{ComplexF64}, out_t, Tuple{tms_t, typeof(v_u1)}),
        )
        @test length(rt_alloc_out) == 1
        @test rt_alloc_out[1] === typeof(v_u1)

        rt_alloc_tmp = Base.return_types(
            MPSKit._alloc_transfer_tmp,
            (Type{Vector{ComplexF64}}, Symbol, typeof(space(v_u1)), Type{typeof(v_u1)}, Type{ComplexF64}, alloc_t, Tuple{tms_t, typeof(v_u1), typeof(v_u1), Nothing, Nothing}),
        )
        @test length(rt_alloc_tmp) == 1
        @test rt_alloc_tmp[1] === typeof(v_u1)
    end

    # Exact `Base.return_types` for 1-site & `BlockTensorMap` CPU `_apply_buffered_cpu`
    rt_1site = Base.return_types(
        MPSKit._apply_buffered_cpu,
        (Vector{typeof(ptm_u1.tms[1])}, typeof(v_u1), typeof(buf_u1), Nothing, typeof(space(v_u1)), Type{ComplexF64}, Type{Vector{ComplexF64}}),
    )
    @test length(rt_1site) == 1
    @test rt_1site[1] === typeof(v_u1)

    ψ_btm = FiniteMPS(randn, ComplexF64, 4, ℂ^2, ℂ^5)
    H_btm = transverse_field_ising(ComplexF64; g = 1.5, L = 4)
    vR_btm_run = MPSKit.finite_rightstart(ψ_btm, H_btm, ψ_btm)
    T_btm_run = MPSKit.TransferMatrix(ψ_btm.AL, H_btm[1:4], ψ_btm.AL; allocator = buf_u1)
    rt_btm_cpu = Base.return_types(
        MPSKit._apply_buffered_cpu,
        (typeof(T_btm_run.tms), typeof(vR_btm_run), typeof(buf_u1), Nothing, typeof(space(vR_btm_run)), Type{ComplexF64}, Type{Vector{ComplexF64}}),
    )
    @test length(rt_btm_cpu) == 1
    @test rt_btm_cpu[1] === typeof(vR_btm_run)

    # CPU runtime correctness: 1-site, >= 4-site chains with matching and alternating bond spaces,
    # BlockTensorMap + JordanMPOTensor, lazy = true/false, outalloc = nothing / BufferAllocator(),
    # heterogeneous Tuple / mixed eltype, plus parity through `_apply_buffered_impl`,
    # `_apply_inplace_product_impl!`, `_alloc_transfer_buffered_out`, and `_alloc_transfer_tmp`.
    V_match = Rep[U₁](0 => 3, 1 => 2, -1 => 2)
    A_m = randn(ComplexF64, V_match ⊗ P_u1 ← V_match)
    tm_m = MPSKit.TransferMatrix(A_m, A_m; allocator = buf_u1)
    tm_m_def = MPSKit.TransferMatrix(A_m, A_m)
    v_m = randn(ComplexF64, V_match ← V_match)
    tm_a1 = MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = buf_u1)
    tm_a2 = MPSKit.TransferMatrix(A2_u1, A2_u1; allocator = buf_u1)
    tm_a1_def = MPSKit.TransferMatrix(A1_u1, A1_u1)
    tm_a2_def = MPSKit.TransferMatrix(A2_u1, A2_u1)

    A_m_f64 = randn(Float64, V_match ⊗ P_u1 ← V_match)
    v_m_f64 = randn(Float64, V_match ← V_match)
    tm_m_f64 = MPSKit.TransferMatrix(A_m_f64, A_m_f64; allocator = buf_u1)

    # Distinct-space 4-site chain (`V1_u1 -> V2_u1 -> V1_alt -> V2_alt -> V1_u1`) so `spare`
    # is never reused at `k = 2` and `fail_at = 1:3` hits 3 distinct outer allocations.
    V1_alt = Rep[U₁](0 => 5, 1 => 3, -1 => 3)
    V2_alt = Rep[U₁](1 // 2 => 5, -1 // 2 => 3)
    A_d4 = randn(ComplexF64, V2_u1 ⊗ P_u1 ← V1_u1)
    A_d3 = randn(ComplexF64, V1_alt ⊗ P_u1 ← V2_u1)
    A_d2 = randn(ComplexF64, V2_alt ⊗ P_u1 ← V1_alt)
    A_d1 = randn(ComplexF64, V1_u1 ⊗ P_u1 ← V2_alt)
    tm_d1_def = MPSKit.TransferMatrix(A_d1, A_d1)
    tm_d2_def = MPSKit.TransferMatrix(A_d2, A_d2)
    tm_d3_def = MPSKit.TransferMatrix(A_d3, A_d3)
    tm_d4_def = MPSKit.TransferMatrix(A_d4, A_d4)
    tms_distinct_def = [tm_d1_def, tm_d2_def, tm_d3_def, tm_d4_def]

    old_lazy = MPSKit._E1_LAZY_TRANSFER_OUT[]
    try
        for lazy_flag in (true, false)
            MPSKit._E1_LAZY_TRANSFER_OUT[] = lazy_flag
            for (tms_case, vec_case) in (
                    ([tm_m], v_m),
                    ((tm_m,), v_m),
                    ([tm_m, tm_m, tm_m, tm_m], v_m),
                    ([tm_a1, tm_a2, tm_a1, tm_a2], v_u1),
                    ((tm_m_f64, tm_m, tm_m_f64, tm_m), v_m_f64),
                )
                ref = foldr((a, b) -> a(b), tms_case; init = vec_case)
                T_case = scalartype(ref)
                M_case = Vector{T_case}

                y_nil = MPSKit._apply_buffered(tms_case, vec_case, buf_u1, nothing)
                @test y_nil ≈ ref rtol = 1.0e-12 atol = 1.0e-12

                y_impl_nil = MPSKit._apply_buffered_impl(
                    tms_case, vec_case, buf_u1, nothing, space(ref), T_case, M_case
                )
                @test y_impl_nil ≈ ref rtol = 1.0e-12 atol = 1.0e-12

                cp_out = MPSKit.allocator_checkpoint!(buf_u1)
                y_buf = MPSKit._apply_buffered(tms_case, vec_case, buf_u1, buf_u1)
                probe_buf = MPSKit.TensorOperations.tensoralloc(
                    typeof(y_buf), space(y_buf), Val(true), buf_u1
                )
                fill!(probe_buf.data, convert(T_case, -999.0))
                @test y_buf ≈ ref rtol = 1.0e-12 atol = 1.0e-12
                MPSKit.TensorOperations.tensorfree!(probe_buf, buf_u1)
                MPSKit.TensorOperations.tensorfree!(y_buf, buf_u1)
                y_impl_buf = MPSKit._apply_buffered_impl(
                    tms_case, vec_case, buf_u1, buf_u1, space(ref), T_case, M_case
                )
                probe_impl = MPSKit.TensorOperations.tensoralloc(
                    typeof(y_impl_buf), space(y_impl_buf), Val(true), buf_u1
                )
                fill!(probe_impl.data, convert(T_case, -999.0))
                @test y_impl_buf ≈ ref rtol = 1.0e-12 atol = 1.0e-12
                MPSKit.TensorOperations.tensorfree!(probe_impl, buf_u1)
                MPSKit.TensorOperations.tensorfree!(y_impl_buf, buf_u1)
                MPSKit.allocator_reset!(buf_u1, cp_out)

                if !(tms_case isa Tuple)
                    dst = similar(ref)
                    w = KrylovKit._apply_inplace!(dst, MPSKit.ProductTransferMatrix(tms_case), vec_case)
                    @test w === dst
                    @test dst ≈ ref rtol = 1.0e-12 atol = 1.0e-12

                    dst_impl = similar(ref)
                    w_impl = MPSKit._apply_inplace_product_impl!(
                        dst_impl, tms_case, vec_case, buf_u1, T_case, M_case
                    )
                    @test w_impl === dst_impl
                    @test dst_impl ≈ ref rtol = 1.0e-12 atol = 1.0e-12
                end
            end

            # BlockTensorMap + JordanMPOTensor CPU parity check through `_apply_buffered` & `_apply_buffered_impl`
            ref_btm = foldr((a, b) -> a(b), T_btm_run.tms; init = vR_btm_run)
            y_btm = MPSKit._apply_buffered(T_btm_run.tms, vR_btm_run, buf_u1, nothing)
            @test y_btm ≈ ref_btm rtol = 1.0e-12 atol = 1.0e-12
            y_btm_impl = MPSKit._apply_buffered_impl(
                T_btm_run.tms, vR_btm_run, buf_u1, nothing, space(ref_btm), ComplexF64, Vector{ComplexF64}
            )
            @test y_btm_impl ≈ ref_btm rtol = 1.0e-12 atol = 1.0e-12
        end

        # Direct CPU parity checks for `_alloc_transfer_buffered_out` and `_alloc_transfer_tmp`
        cp_dir = MPSKit.allocator_checkpoint!(buf_u1)
        t_out_nil = MPSKit._alloc_transfer_buffered_out(
            Vector{ComplexF64}, typeof(v_u1), space(v_u1), ComplexF64, nothing, (ptm_u1.tms, v_u1)
        )
        @test t_out_nil isa typeof(v_u1) && space(t_out_nil) == space(v_u1)
        t_out_buf = MPSKit._alloc_transfer_buffered_out(
            Vector{ComplexF64}, typeof(v_u1), space(v_u1), ComplexF64, buf_u1, (ptm_u1.tms, v_u1)
        )
        @test t_out_buf isa typeof(v_u1) && space(t_out_buf) == space(v_u1)
        t_tmp_buf = MPSKit._alloc_transfer_tmp(
            Vector{ComplexF64}, :apply_buffered_tmp, space(v_u1), typeof(v_u1),
            ComplexF64, buf_u1, (ptm_u1.tms, v_u1, v_u1, nothing, nothing)
        )
        @test t_tmp_buf isa typeof(v_u1) && space(t_tmp_buf) == space(v_u1)
        MPSKit.TensorOperations.tensorfree!(t_tmp_buf, buf_u1)
        MPSKit.TensorOperations.tensorfree!(t_out_buf, buf_u1)
        MPSKit.allocator_reset!(buf_u1, cp_dir)

        # Normal-return counting (`_CountingThrowingAllocator(0)`):
        # 1) matching, alternating, and distinct-space 4-site chains with `outalloc = nothing`
        #    verify all intermediates are freed once on normal return, `spare` reuse in lazy
        #    mode (2 allocs vs 3 when lazy=false on matching/alt), and spare-mismatch eviction
        #    (3 allocs even when lazy=true on distinct spaces);
        # 2) `lazy_flag = true` with non-BufferAllocator `outalloc = cnt` allocates `out` last,
        #    frees every intermediate, and leaves `out` alive for the caller.
        tms_match_def = [tm_m_def, tm_m_def, tm_m_def, tm_m_def]
        tms_alt_def = [tm_a1_def, tm_a2_def, tm_a1_def, tm_a2_def]
        for (tms_case, vec_case, lazy_expected) in (
                (tms_match_def, v_m, 2),
                (tms_alt_def, v_u1, 2),
                (tms_distinct_def, v_u1, 3),
            )
            ref = foldr((a, b) -> a(b), tms_case; init = vec_case)
            for lazy_flag in (true, false)
                MPSKit._E1_LAZY_TRANSFER_OUT[] = lazy_flag
                expected_n = lazy_flag ? lazy_expected : 3
                cnt0 = _CountingThrowingAllocator(0)
                y0 = MPSKit._apply_buffered(tms_case, vec_case, cnt0, nothing)
                @test y0 ≈ ref rtol = 1.0e-12 atol = 1.0e-12
                @test cnt0.cp_count == 1 && cnt0.reset_count == 1
                @test length(cnt0.alloc_ids) == expected_n
                @test length(cnt0.free_ids) == length(unique(cnt0.free_ids))
                @test sort(cnt0.free_ids) == sort(cnt0.alloc_ids)

                cnt_out = _CountingThrowingAllocator(0)
                y_out = MPSKit._apply_buffered(tms_case, vec_case, cnt_out, cnt_out)
                @test y_out ≈ ref rtol = 1.0e-12 atol = 1.0e-12
                @test cnt_out.cp_count == 1 && cnt_out.reset_count == 1
                @test length(cnt_out.alloc_ids) == expected_n + 1
                expected_out_id = lazy_flag ? cnt_out.alloc_ids[end] : cnt_out.alloc_ids[1]
                @test objectid(y_out.data) == expected_out_id
                @test setdiff(cnt_out.alloc_ids, cnt_out.free_ids) == [expected_out_id]
                @test length(cnt_out.free_ids) == length(cnt_out.alloc_ids) - 1
            end

            # Normal-return `_CountingThrowingAllocator(0)` loop for `_apply_inplace_product_cpu!`
            cnt_inp0 = _CountingThrowingAllocator(0)
            dst_ok = similar(ref)
            w_ok = MPSKit._apply_inplace_product_cpu!(
                dst_ok, tms_case, vec_case, cnt_inp0, scalartype(ref), Vector{scalartype(ref)}
            )
            @test w_ok === dst_ok
            @test dst_ok ≈ ref rtol = 1.0e-12 atol = 1.0e-12
            @test cnt_inp0.cp_count == 1 && cnt_inp0.reset_count == 1
            @test length(cnt_inp0.alloc_ids) == lazy_expected
            @test length(cnt_inp0.free_ids) == length(unique(cnt_inp0.free_ids))
            @test sort(cnt_inp0.free_ids) == sort(cnt_inp0.alloc_ids)
        end

        # Out-on-error cleanup (`lazy_flag = false`, `tms_distinct_def`, distinct `cnt_out` as
        # `outalloc` while `cnt_alloc` fails at 1:3): `cnt_out` frees exactly its single `out`.
        MPSKit._E1_LAZY_TRANSFER_OUT[] = false
        for fail_at in 1:3
            cnt_alloc = _CountingThrowingAllocator(fail_at)
            cnt_out_err = _CountingThrowingAllocator(0)
            v_orig_o = copy(v_u1)
            @test_throws "injected alloc failure" MPSKit._apply_buffered(
                tms_distinct_def, v_u1, cnt_alloc, cnt_out_err
            )
            @test v_u1 == v_orig_o
            @test cnt_out_err.cp_count == 0 && cnt_out_err.reset_count == 0
            @test length(cnt_out_err.alloc_ids) == 1
            @test cnt_out_err.free_ids == cnt_out_err.alloc_ids
            @test cnt_alloc.cp_count == 1 && cnt_alloc.reset_count == 1
            @test length(cnt_alloc.alloc_ids) == fail_at - 1
            @test length(cnt_alloc.free_ids) == length(unique(cnt_alloc.free_ids))
            @test sort(cnt_alloc.free_ids) == sort(cnt_alloc.alloc_ids)
        end

        # Inner failure inside `_apply_inplace!(y, tm, x)` with distinct `outalloc = cnt_out`:
        # 1) non-final step (`y !== out`, `out !== nothing`) frees both `y` (via `allocator`) and `out` (via `outalloc`);
        # 2) final step (`y === out`, `firstindex(tms)`) frees `out` once via `outalloc` without freeing `y` under `allocator`.
        MPSKit._E1_LAZY_TRANSFER_OUT[] = false
        cnt_nonfinal = _CountingThrowingAllocator(2)
        cnt_out_nf = _CountingThrowingAllocator(0)
        tms_nonfinal = [
            MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = cnt_nonfinal),
            MPSKit.TransferMatrix(A2_u1, A2_u1; allocator = cnt_nonfinal),
            MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = cnt_nonfinal),
            MPSKit.TransferMatrix(A2_u1, A2_u1; allocator = cnt_nonfinal),
        ]
        @test_throws "injected alloc failure" MPSKit._apply_buffered(
            tms_nonfinal, v_u1, cnt_nonfinal, cnt_out_nf
        )
        @test length(cnt_out_nf.alloc_ids) == 1
        @test cnt_out_nf.free_ids == cnt_out_nf.alloc_ids
        @test length(cnt_nonfinal.alloc_ids) == 1
        @test sort(cnt_nonfinal.free_ids) == sort(cnt_nonfinal.alloc_ids)
        @test cnt_nonfinal.reset_count == 1 && cnt_nonfinal.reset_cps == [1]

        cnt_final_x = _CountingThrowingAllocator(0)
        cnt_final_tm = _CountingThrowingAllocator(1)
        cnt_out_fin = _CountingThrowingAllocator(0)
        tms_final_in = [
            MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = cnt_final_tm),
            tm_a2_def,
            tm_a1_def,
            tm_a2_def,
        ]
        @test_throws "injected alloc failure" MPSKit._apply_buffered(
            tms_final_in, v_u1, cnt_final_x, cnt_out_fin
        )
        @test length(cnt_out_fin.alloc_ids) == 1
        @test cnt_out_fin.free_ids == cnt_out_fin.alloc_ids
        @test isempty(cnt_final_tm.alloc_ids) && isempty(cnt_final_tm.free_ids)
        @test cnt_final_x.cp_count == 1 && cnt_final_x.reset_count == 1
        @test length(cnt_final_x.alloc_ids) == 3
        @test sort(cnt_final_x.free_ids) == sort(cnt_final_x.alloc_ids)

        # Final-step (`y === dst`) inner-failure check for `_apply_inplace_product_cpu!`:
        # caller-owned `dst_final` must NOT be freed via `allocator` while `x` IS freed once.
        cnt_inp_fin_x = _CountingThrowingAllocator(0)
        cnt_inp_fin_tm = _CountingThrowingAllocator(1)
        tms_inp_final = [
            MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = cnt_inp_fin_tm),
            tm_a2_def,
            tm_a1_def,
            tm_a2_def,
        ]
        dst_final = randn(ComplexF64, space(v_u1))
        dst_final_orig = copy(dst_final)
        v_orig_fin = copy(v_u1)
        @test_throws "injected alloc failure" MPSKit._apply_inplace_product_cpu!(
            dst_final, tms_inp_final, v_u1, cnt_inp_fin_x, ComplexF64, Vector{ComplexF64}
        )
        @test v_u1 == v_orig_fin
        @test dst_final == dst_final_orig
        @test !(objectid(dst_final.data) in cnt_inp_fin_x.free_ids)
        @test isempty(cnt_inp_fin_tm.alloc_ids) && isempty(cnt_inp_fin_tm.free_ids)
        @test cnt_inp_fin_x.cp_count == 1 && cnt_inp_fin_x.reset_count == 1
        # Ping-pong `spare` reuses the first buffer at k = 2, so 2 distinct intermediates are
        # allocated across k = 4, 3, 2; `old_spare` is freed pre-final step and `x` in `finally`.
        @test length(cnt_inp_fin_x.alloc_ids) == 2
        @test length(cnt_inp_fin_x.free_ids) == length(unique(cnt_inp_fin_x.free_ids))
        @test sort(cnt_inp_fin_x.free_ids) == sort(cnt_inp_fin_x.alloc_ids)

        # Mid-loop exception sweep (`fail_at = 1:3`) across all 3 sites:
        # 1) `_apply_buffered`: lazy=true with non-BufferAllocator `outalloc = cnt` (fail_at=3 hits
        #    final-step `out` alloc) AND lazy=false with `outalloc = nothing` (distinct-space chain).
        for (lazy_flag, use_outalloc, tms_throw) in (
                (true, true, tms_alt_def),
                (false, false, tms_distinct_def),
            )
            MPSKit._E1_LAZY_TRANSFER_OUT[] = lazy_flag
            for fail_at in 1:3
                cnt_alloc = _CountingThrowingAllocator(fail_at)
                v_orig = copy(v_u1)
                out_a = use_outalloc ? cnt_alloc : nothing
                @test_throws "injected alloc failure" MPSKit._apply_buffered(
                    tms_throw, v_u1, cnt_alloc, out_a
                )
                @test v_u1 == v_orig
                @test cnt_alloc.cp_count >= 1
                @test cnt_alloc.reset_count == cnt_alloc.cp_count
                @test length(cnt_alloc.alloc_ids) == fail_at - 1
                @test length(cnt_alloc.free_ids) == length(unique(cnt_alloc.free_ids))
                @test sort(cnt_alloc.free_ids) == sort(cnt_alloc.alloc_ids)
            end
        end

        # 2) `_apply_inplace_product_cpu!` (`fail_at = 1:3` on distinct-space 4-site chain)
        for fail_at in 1:3
            cnt_inp_cpu = _CountingThrowingAllocator(fail_at)
            v_orig2 = copy(v_u1)
            dst_inp = randn(ComplexF64, space(v_u1))
            dst_orig = copy(dst_inp)
            @test_throws "injected alloc failure" MPSKit._apply_inplace_product_cpu!(
                dst_inp, tms_distinct_def, v_u1, cnt_inp_cpu, ComplexF64, Vector{ComplexF64}
            )
            @test v_u1 == v_orig2
            @test dst_inp == dst_orig
            @test cnt_inp_cpu.cp_count >= 1
            @test cnt_inp_cpu.reset_count == cnt_inp_cpu.cp_count
            @test length(cnt_inp_cpu.alloc_ids) == fail_at - 1
            @test length(cnt_inp_cpu.free_ids) == length(unique(cnt_inp_cpu.free_ids))
            @test sort(cnt_inp_cpu.free_ids) == sort(cnt_inp_cpu.alloc_ids)
        end

        # 3) `KrylovKit._apply_inplace!(::ProductTransferMatrix)` with `fail_at = 1:3` AND
        #    counting allocator attached to the TransferMatrix factors so throws at `fail_at >= 2`
        #    fire inside `_apply_inplace!(y, tm, x)` while `y !== nothing` (covering the `y` cleanup
        #    branch in both `_apply_inplace_product_cpu!` and `_apply_buffered_cpu`).
        for fail_at in 1:3
            cnt_inp = _CountingThrowingAllocator(fail_at)
            v_orig3 = copy(v_u1)
            dst_inp3 = randn(ComplexF64, space(v_u1))
            dst_orig3 = copy(dst_inp3)
            tms_alt_inp = [
                MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = cnt_inp),
                MPSKit.TransferMatrix(A2_u1, A2_u1; allocator = cnt_inp),
                MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = cnt_inp),
                MPSKit.TransferMatrix(A2_u1, A2_u1; allocator = cnt_inp),
            ]
            @test_throws "injected alloc failure" KrylovKit._apply_inplace!(
                dst_inp3, MPSKit.ProductTransferMatrix(tms_alt_inp), v_u1
            )
            @test v_u1 == v_orig3
            @test dst_inp3 == dst_orig3
            @test cnt_inp.cp_count >= 1
            @test cnt_inp.reset_count >= 1
            @test last(cnt_inp.reset_cps) == 1
            @test length(cnt_inp.alloc_ids) == fail_at - 1
            @test length(cnt_inp.free_ids) == length(unique(cnt_inp.free_ids))
            if fail_at <= 2
                # `fail_at = 2` fails on the very first contraction alloc inside `_apply_inplace!`,
                # exercising `y !== nothing` cleanup in `_apply_inplace_product_cpu!`.
                @test sort(cnt_inp.free_ids) == sort(cnt_inp.alloc_ids)
            else
                # At `fail_at = 3`, the outer `y` (`alloc_ids[1]`) is freed in `finally`; any
                # internal `TensorKit` contraction scratch (`alloc_ids[2]`) is reclaimed by
                # restoring the outermost `allocator_checkpoint!` (`last(reset_cps) == 1`).
                @test cnt_inp.alloc_ids[1] in cnt_inp.free_ids
            end
        end

        # Also cover `y !== nothing` cleanup in `_apply_buffered_cpu` when `_apply_inplace!(y, tm, x)` throws.
        MPSKit._E1_LAZY_TRANSFER_OUT[] = true
        cnt_buf_in = _CountingThrowingAllocator(2)
        v_orig4 = copy(v_u1)
        tms_buf_in = [
            MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = cnt_buf_in),
            MPSKit.TransferMatrix(A2_u1, A2_u1; allocator = cnt_buf_in),
            MPSKit.TransferMatrix(A1_u1, A1_u1; allocator = cnt_buf_in),
            MPSKit.TransferMatrix(A2_u1, A2_u1; allocator = cnt_buf_in),
        ]
        @test_throws "injected alloc failure" MPSKit._apply_buffered(tms_buf_in, v_u1, cnt_buf_in, nothing)
        @test v_u1 == v_orig4
        @test cnt_buf_in.cp_count >= 1
        @test cnt_buf_in.reset_count == 1
        @test cnt_buf_in.reset_cps == [1]
        @test length(cnt_buf_in.alloc_ids) == 1
        @test sort(cnt_buf_in.free_ids) == sort(cnt_buf_in.alloc_ids)

        # If `allocator_checkpoint!(allocator)` throws after eager `out` allocation from `outalloc`,
        # `out` must be freed via `outalloc` before rethrowing (both `_apply_buffered_cpu` and `_apply_buffered_impl`).
        MPSKit._E1_LAZY_TRANSFER_OUT[] = false
        cnt_cp_out_cpu = _CountingThrowingAllocator(0)
        @test_throws "injected checkpoint failure" MPSKit._apply_buffered(
            tms_alt_def, v_u1, _ThrowCheckpointAllocator(), cnt_cp_out_cpu
        )
        @test length(cnt_cp_out_cpu.alloc_ids) == 1
        @test cnt_cp_out_cpu.free_ids == cnt_cp_out_cpu.alloc_ids

        cnt_cp_out_impl = _CountingThrowingAllocator(0)
        @test_throws "injected checkpoint failure" MPSKit._apply_buffered_impl(
            tms_alt_def, v_u1, _ThrowCheckpointAllocator(), cnt_cp_out_impl,
            space(v_u1), ComplexF64, Vector{ComplexF64},
        )
        @test length(cnt_cp_out_impl.alloc_ids) == 1
        @test cnt_cp_out_impl.free_ids == cnt_cp_out_impl.alloc_ids
    finally
        MPSKit._E1_LAZY_TRANSFER_OUT[] = old_lazy
    end
end

@testset "_wait_all_rethrow_first waits for all tasks before rethrowing" begin
    # 1. One task throws while another is still sleeping (gated on istaskdone(t_fail) to avoid races)
    sib_done = Threads.Atomic{Bool}(false)
    t_fail = Threads.@spawn error("waitall-boom")
    t_slow = Threads.@spawn begin
        while !istaskdone(t_fail)
            sleep(0.005)
        end
        sleep(0.05)
        sib_done[] = true
    end
    caught = try
        MPSKit._wait_all_rethrow_first((t_fail, t_slow))
        nothing
    catch err
        err
    end
    @test caught isa TaskFailedException
    @test caught.task === t_fail
    @test caught.task.exception isa ErrorException
    @test occursin("waitall-boom", caught.task.exception.msg)
    @test istaskdone(t_fail)
    @test istaskdone(t_slow)
    @test sib_done[] === true

    # 2. Two failures where the SECOND task finishes first: throws FIRST error in task iteration order
    t_fail2 = Threads.@spawn error("second-finishes-first")
    t_fail1 = Threads.@spawn begin
        while !istaskdone(t_fail2)
            sleep(0.005)
        end
        sleep(0.02)
        error("first-in-order")
    end
    caught_ord = try
        MPSKit._wait_all_rethrow_first((t_fail1, t_fail2))
        nothing
    catch err
        err
    end
    @test caught_ord isa TaskFailedException
    @test caught_ord.task === t_fail1
    @test occursin("first-in-order", caught_ord.task.exception.msg)
    @test istaskdone(t_fail1)
    @test istaskdone(t_fail2)

    # 3. `first_err` together with a failing task and slow sibling: waits for all, throws `first_err`
    sib3_done = Threads.Atomic{Bool}(false)
    t_fail3 = Threads.@spawn error("task-boom-3")
    t_slow3 = Threads.@spawn begin
        while !istaskdone(t_fail3)
            sleep(0.005)
        end
        sleep(0.03)
        sib3_done[] = true
    end
    spawn_err = ErrorException("spawn-boom")
    caught3 = try
        MPSKit._wait_all_rethrow_first((t_fail3, t_slow3); first_err = spawn_err)
        nothing
    catch err
        err
    end
    @test caught3 === spawn_err
    @test istaskdone(t_fail3)
    @test istaskdone(t_slow3)
    @test sib3_done[] === true

    # 4. Empty view with and without `first_err`, plus partial view (`Vector{Task}(undef, 3)` with
    #    only `tasks[1]` populated via `view(tasks, 1:1)`).
    empty_view = view(Task[], 1:0)
    @test MPSKit._wait_all_rethrow_first(empty_view) === nothing
    caught_empty = try
        MPSKit._wait_all_rethrow_first(empty_view; first_err = spawn_err)
        nothing
    catch err
        err
    end
    @test caught_empty === spawn_err

    partial_tasks = Vector{Task}(undef, 3)
    partial_tasks[1] = Threads.@spawn error("partial-boom")
    caught_partial = try
        MPSKit._wait_all_rethrow_first(view(partial_tasks, 1:1); first_err = spawn_err)
        nothing
    catch err
        err
    end
    @test caught_partial === spawn_err
    @test istaskdone(partial_tasks[1])

    partial_tasks_ok = Vector{Task}(undef, 3)
    partial_tasks_ok[1] = Threads.@spawn 42
    @test MPSKit._wait_all_rethrow_first(view(partial_tasks_ok, 1:1)) === nothing
    @test istaskdone(partial_tasks_ok[1])

    # 5. Waiting task interrupted mid-wait: pre-warm Tuple{Task}, poll `target.donenotify`
    #    until `waiter` is actually parked before interrupting, verify multi-task drain
    #    `(t_slow5, t_slow6)`, and test error-precedence invariants.
    function _wait_until_parked(waiter::Task, target::Task; timeout_s::Real = 5.0)::Bool
        deadline = time() + timeout_s
        while time() < deadline
            dn = target.donenotify
            if dn !== nothing
                parked = lock(dn) do
                    waiter in dn.waitq
                end
                parked && return true
            end
            istaskdone(waiter) && return false
            yield()
        end
        return false
    end

    MPSKit._wait_all_rethrow_first((Threads.@spawn(nothing),))
    t5_started = Base.Event()
    t6_started = Base.Event()
    release_slow5 = Base.Event()
    release_slow6 = Base.Event()
    sib5_done = Threads.Atomic{Bool}(false)
    sib6_done = Threads.Atomic{Bool}(false)
    t_slow5 = Threads.@spawn begin
        notify(t5_started)
        wait(release_slow5)
        sib5_done[] = true
    end
    t_slow6 = Threads.@spawn begin
        notify(t6_started)
        wait(release_slow6)
        sib6_done[] = true
    end
    caught_int = try
        waiter = Threads.@spawn MPSKit._wait_all_rethrow_first((t_slow5, t_slow6))
        wait(t5_started)
        wait(t6_started)
        @test _wait_until_parked(waiter, t_slow5)
        schedule(waiter, InterruptException(); error = true)
        yield()
        @test !istaskdone(waiter)
        @test !sib5_done[]
        @test !sib6_done[]
        notify(release_slow5)
        wait(t_slow5)
        @test sib5_done[] === true
        @test _wait_until_parked(waiter, t_slow6)
        @test !istaskdone(waiter)
        @test !sib6_done[]
        notify(release_slow6)
        try
            wait(waiter)
            nothing
        catch err
            err
        end
    finally
        notify(release_slow5)
        notify(release_slow6)
    end
    @test caught_int isa TaskFailedException
    @test caught_int.task.exception isa InterruptException
    @test istaskdone(t_slow5) && istaskdone(t_slow6)
    @test sib5_done[] === true && sib6_done[] === true

    # Precedence A: `first_err` wins over an async interrupt while still draining tasks
    p1_started = Base.Event()
    release_p1 = Base.Event()
    p1_done = Threads.Atomic{Bool}(false)
    spawn_err_p1 = ErrorException("first-err-wins-over-interrupt")
    t_slow_p1 = Threads.@spawn begin
        notify(p1_started)
        wait(release_p1)
        p1_done[] = true
    end
    caught_p1 = try
        waiter_p1 = Threads.@spawn MPSKit._wait_all_rethrow_first((t_slow_p1,); first_err = spawn_err_p1)
        wait(p1_started)
        @test _wait_until_parked(waiter_p1, t_slow_p1)
        schedule(waiter_p1, InterruptException(); error = true)
        yield()
        @test !istaskdone(waiter_p1)
        notify(release_p1)
        try
            wait(waiter_p1)
            nothing
        catch err
            err
        end
    finally
        notify(release_p1)
    end
    @test caught_p1 isa TaskFailedException
    @test caught_p1.task.exception === spawn_err_p1
    @test istaskdone(t_slow_p1) && p1_done[] === true

    # Precedence B: async interrupt on first task wins over a later `TaskFailedException`
    p2_started = Base.Event()
    release_p2 = Base.Event()
    p2_done = Threads.Atomic{Bool}(false)
    t_slow_p2 = Threads.@spawn begin
        notify(p2_started)
        wait(release_p2)
        p2_done[] = true
    end
    t_fail_p2 = Threads.@spawn begin
        wait(release_p2)
        error("later-task-boom")
    end
    caught_p2 = try
        waiter_p2 = Threads.@spawn MPSKit._wait_all_rethrow_first((t_slow_p2, t_fail_p2))
        wait(p2_started)
        @test _wait_until_parked(waiter_p2, t_slow_p2)
        schedule(waiter_p2, InterruptException(); error = true)
        yield()
        @test !istaskdone(waiter_p2)
        notify(release_p2)
        try
            wait(waiter_p2)
            nothing
        catch err
            err
        end
    finally
        notify(release_p2)
    end
    @test caught_p2 isa TaskFailedException
    @test caught_p2.task.exception isa InterruptException
    @test istaskdone(t_slow_p2) && istaskdone(t_fail_p2) && p2_done[] === true

    # 6. Passing `current_task()` rethrows deadlock error immediately instead of spinning
    @test_throws "deadlock" MPSKit._wait_all_rethrow_first((current_task(),))

    # 7. All tasks succeeding returns `nothing`
    t_ok1 = Threads.@spawn 1 + 1
    t_ok2 = Threads.@spawn begin
        sleep(0.02)
        2 + 2
    end
    @test MPSKit._wait_all_rethrow_first((t_ok1, t_ok2)) === nothing
    @test istaskdone(t_ok1) && istaskdone(t_ok2)

    # Note: `_foreach_sector_mt!` and `_hs_foreach_rows` live inside `MPSKitCUDAExt`,
    # which is only loaded when CUDA is loaded; guard on extension presence and `nthreads() >= 2`.
    cuda_ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    if cuda_ext !== nothing && Threads.nthreads() >= 2
        nsectors_mt = max(6, 2 * Threads.nthreads() + 2)
        descs = [cuda_ext._BlockDesc(i, 1, 1, 1, 0, 1) for i in 1:nsectors_mt]
        started_mt = Threads.Atomic{Int}(0)
        completed_mt = Threads.Atomic{Int}(0)
        failed_mt = Threads.Atomic{Bool}(false)
        sib_mt_ev = Base.Event()
        fail_mt_ev = Base.Event()
        ext_caught = try
            cuda_ext._foreach_sector_mt!(descs) do _idx
                if !Threads.atomic_cas!(failed_mt, false, true)
                    wait(sib_mt_ev)
                    try
                        error("sector-boom")
                    finally
                        notify(fail_mt_ev)
                    end
                end
                Threads.atomic_add!(started_mt, 1)
                notify(sib_mt_ev)
                wait(fail_mt_ev)
                sleep(0.02)
                Threads.atomic_add!(completed_mt, 1)
            end
            nothing
        catch err
            err
        finally
            notify(sib_mt_ev)
            notify(fail_mt_ev)
        end
        @test ext_caught isa TaskFailedException
        @test occursin("sector-boom", sprint(showerror, ext_caught.task.exception))
        @test started_mt[] >= 1
        @test completed_mt[] == started_mt[]
        @test started_mt[] + 1 < length(descs)

        if cuda_ext._hs_scheduler_max_tasks() >= 2
            prior_sweeps = cuda_ext._HS_ACTIVE_ROW_SWEEPS[]
            started_hs = Threads.Atomic{Int}(0)
            completed_hs = Threads.Atomic{Int}(0)
            sib_hs_ev = Base.Event()
            fail_hs_ev = Base.Event()
            ext_hs_caught = try
                cuda_ext._hs_foreach_rows(64, 2) do t, _lo, _hi
                    if t == 1
                        wait(sib_hs_ev)
                        try
                            error("rows-boom")
                        finally
                            notify(fail_hs_ev)
                        end
                    end
                    Threads.atomic_add!(started_hs, 1)
                    notify(sib_hs_ev)
                    wait(fail_hs_ev)
                    sleep(0.02)
                    Threads.atomic_add!(completed_hs, 1)
                end
                nothing
            catch err
                err
            finally
                notify(sib_hs_ev)
                notify(fail_hs_ev)
            end
            @test ext_hs_caught isa TaskFailedException
            @test occursin("rows-boom", sprint(showerror, ext_hs_caught.task.exception))
            @test started_hs[] == 1
            @test completed_hs[] == started_hs[]
            @test cuda_ext._HS_ACTIVE_ROW_SWEEPS[] == prior_sweeps
        else
            @test_skip "_hs_foreach_rows requires scheduler_max_tasks >= 2"
        end
    else
        @test_skip "MPSKitCUDAExt _foreach_sector_mt! / _hs_foreach_rows require CUDA extension and Threads.nthreads() >= 2"
    end
end
