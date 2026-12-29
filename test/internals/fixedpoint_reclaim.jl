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

    # Verify warm CPU `_apply_inplace!` skips `_with_reclaim_pins` (exact 0 B over raw
    # check+impl baseline: 0dc0733f baseline = 976 B), and wrapping in `_with_reclaim_pins`
    # (simulating the device branch) adds EXACTLY 0 B steady state.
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
        return MPSKit._apply_inplace_product_impl!(d, tms, v, last(tms).allocator, T, TensorKit.similarstoragetype(storagetype(v), T))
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
end

@testset "Transfer hot-path methods have zero Core.Box & concrete return_types" begin
    # Verify lowered ASTs of transfer hot-path methods (and ProductTransferMatrix _apply_inplace!)
    # contain zero `Core.Box` cells (no boxed captures in closures).
    function _ast_box_count(m::Method)
        ci = Base.uncompressed_ast(m)
        return count(s -> occursin("Core.Box", string(s)), ci.code)
    end
    for fn in (
            MPSKit._apply_buffered,
            MPSKit._apply_buffered_device,
            MPSKit._apply_buffered_impl,
            MPSKit._alloc_transfer_buffered_out,
            MPSKit._alloc_transfer_tmp,
            MPSKit._apply_chain,
            MPSKit._apply_chain_device,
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

    # Concrete return_types for CPU _apply_buffered and KrylovKit._apply_inplace!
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
    rt_buf = Base.return_types(
        MPSKit._apply_buffered,
        (typeof(ptm_u1.tms), typeof(v_u1), typeof(MPSKit.DefaultAllocator())),
    )
    @test length(rt_buf) == 1
    @test rt_buf[1] !== Any
    @test Union{Nothing, typeof(v_u1)} <: rt_buf[1] || rt_buf[1] <: Union{Nothing, typeof(v_u1)}
    @test !(Any === rt_buf[1])
    @test Base.isconcretetype(typeof(v_u1))
    @test rt_buf[1] <: Union{Nothing, typeof(v_u1)}

    rt_inp = Base.return_types(
        KrylovKit._apply_inplace!,
        (typeof(v_u1), typeof(ptm_u1), typeof(v_u1)),
    )
    @test length(rt_inp) == 1
    @test rt_inp[1] <: Union{Nothing, typeof(v_u1)}
end

@testset "_wait_all_rethrow_first waits for all tasks before rethrowing" begin
    sib_done = Threads.Atomic{Bool}(false)
    t_fail = Threads.@spawn error("waitall-boom")
    t_slow = Threads.@spawn begin
        sleep(0.08)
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

    # Empty collection and spawn-time `first_err` with remaining tasks
    @test MPSKit._wait_all_rethrow_first(Task[]) === nothing
    sib2_done = Threads.Atomic{Bool}(false)
    t_slow2 = Threads.@spawn begin
        sleep(0.05)
        sib2_done[] = true
    end
    spawn_err = ErrorException("spawn-boom")
    caught2 = try
        MPSKit._wait_all_rethrow_first((t_slow2,); first_err = spawn_err)
        nothing
    catch err
        err
    end
    @test caught2 === spawn_err
    @test istaskdone(t_slow2)
    @test sib2_done[] === true
end
