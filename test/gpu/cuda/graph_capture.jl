using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using KrylovKit
using TensorKit
using TensorOperations
using VectorInterface
using MPSKit

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const CuVecF32 = CuVector{Float32, CUDA.DeviceMemory}

const _FAKE_FREE_CALLS = Ref(0)
mutable struct _FakeLivePlan
    handle::Ptr{Cvoid}
    workspace::CuVector{UInt8, CUDA.DeviceMemory}
end
function CUDA.unsafe_free!(p::_FakeLivePlan)
    _FAKE_FREE_CALLS[] += 1
    p.handle = C_NULL
    CUDA.unsafe_free!(p.workspace)
    return nothing
end

struct _CustomTestGPUBackend <: TensorOperations.AbstractBackend end
function MPSKit._mat_mul!(C, A, B, α, β, ::_CustomTestGPUBackend)
    return MPSKit._mat_mul!(C, A, B, α, β, MPSKit.cached_cutensor_backend())
end
function MPSKit._block_mul!(C, A, B, ::_CustomTestGPUBackend)
    return MPSKit._block_mul!(C, A, B, MPSKit.cached_cutensor_backend())
end
function TensorOperations.tensorcontract!(
        C, A, pA::TensorOperations.Index2Tuple, conjA::Bool,
        B, pB::TensorOperations.Index2Tuple, conjB::Bool,
        pAB::TensorOperations.Index2Tuple, α::Number, β::Number,
        ::_CustomTestGPUBackend, allocator,
    )
    return TensorOperations.tensorcontract!(
        C, A, pA, conjA, B, pB, conjB, pAB, α, β, MPSKit.cached_cutensor_backend(), allocator
    )
end
function TensorOperations.tensorcontract!(
        C::TensorKit.AbstractTensorMap, A::TensorKit.AbstractTensorMap,
        pA::TensorOperations.Index2Tuple, conjA::Bool,
        B::TensorKit.AbstractTensorMap, pB::TensorOperations.Index2Tuple, conjB::Bool,
        pAB::TensorOperations.Index2Tuple, α::Number, β::Number,
        ::_CustomTestGPUBackend, allocator,
    )
    return TensorOperations.tensorcontract!(
        C, A, pA, conjA, B, pB, conjB, pAB, α, β, MPSKit.cached_cutensor_backend(), allocator
    )
end
function TensorOperations.tensoradd!(
        C, A, pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, ::_CustomTestGPUBackend, allocator,
    )
    return TensorOperations.tensoradd!(
        C, A, pA, conjA, α, β, MPSKit.cached_cutensor_backend(), allocator
    )
end
function TensorOperations.tensoradd!(
        C::TensorKit.AbstractTensorMap, A::TensorKit.AbstractTensorMap,
        pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, ::_CustomTestGPUBackend, allocator,
    )
    return TensorOperations.tensoradd!(
        C, A, pA, conjA, α, β, MPSKit.cached_cutensor_backend(), allocator
    )
end

struct _AllocatingCaptureOp{O} <: MPSKit.DerivativeOperator
    op::O
end
function (w::_AllocatingCaptureOp)(x)
    tmp = CUDA.ones(Float32, 1)
    y = w.op(x)
    y.data .+= tmp
    CUDA.unsafe_free!(tmp)
    return y
end
function MPSKit.apply_into_scratch(w::_AllocatingCaptureOp, x, out)
    tmp = CUDA.ones(Float32, 1)
    y = MPSKit.apply_into_scratch(w.op, x, out)
    y.data .+= tmp
    CUDA.unsafe_free!(tmp)
    return y
end
TensorKit.domain(w::_AllocatingCaptureOp) = TensorKit.domain(w.op)
TensorKit.codomain(w::_AllocatingCaptureOp) = TensorKit.codomain(w.op)
VectorInterface.scalartype(w::_AllocatingCaptureOp) = VectorInterface.scalartype(w.op)

struct _UnifiedAllocCaptureOp{O} <: MPSKit.DerivativeOperator
    op::O
end
function (w::_UnifiedAllocCaptureOp)(x)
    tmp = CuVector{Float32, CUDA.UnifiedMemory}(undef, 1)
    y = w.op(x)
    CUDA.unsafe_free!(tmp)
    return y
end
function MPSKit.apply_into_scratch(w::_UnifiedAllocCaptureOp, x, out)
    tmp = CuVector{Float32, CUDA.UnifiedMemory}(undef, 1)
    y = MPSKit.apply_into_scratch(w.op, x, out)
    CUDA.unsafe_free!(tmp)
    return y
end
TensorKit.domain(w::_UnifiedAllocCaptureOp) = TensorKit.domain(w.op)
TensorKit.codomain(w::_UnifiedAllocCaptureOp) = TensorKit.codomain(w.op)
VectorInterface.scalartype(w::_UnifiedAllocCaptureOp) = VectorInterface.scalartype(w.op)

struct _RawDriverAllocCaptureOp{O} <: MPSKit.DerivativeOperator
    op::O
end
function _raw_driver_alloc_free_on_stream()
    cc = CUDA.CUDACore
    ptr_ref = Ref{cc.CUdeviceptr}(cc.CU_NULL)
    s = CUDA.stream()
    cc.cuMemAllocAsync(ptr_ref, Csize_t(16), s)
    cc.cuMemFreeAsync(ptr_ref[], s)
    return nothing
end
function (w::_RawDriverAllocCaptureOp)(x)
    _raw_driver_alloc_free_on_stream()
    return w.op(x)
end
function MPSKit.apply_into_scratch(w::_RawDriverAllocCaptureOp, x, out)
    _raw_driver_alloc_free_on_stream()
    return MPSKit.apply_into_scratch(w.op, x, out)
end
TensorKit.domain(w::_RawDriverAllocCaptureOp) = TensorKit.domain(w.op)
TensorKit.codomain(w::_RawDriverAllocCaptureOp) = TensorKit.codomain(w.op)
VectorInterface.scalartype(w::_RawDriverAllocCaptureOp) = VectorInterface.scalartype(w.op)

function _make_random_mpo_cpu(rng, L, P, D_mpo, ::Type{T}) where {T}
    V1 = P isa ComplexSpace ? ℂ^1 : U1Space(0 => 1)
    Vs = [i == 1 || i == L + 1 ? V1 : D_mpo for i in 1:(L + 1)]
    Ws = [randn(rng, T, Vs[i] ⊗ P ← P ⊗ Vs[i + 1]) * T(0.25) for i in 1:L]
    return FiniteMPO(Ws)
end

@testset "CUDA GraphCapturedOperator & CachedCuTENSORBackend" begin
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)

    @testset "$label (Float32)" for (label, P, D_mps, D_mpo, L, pos) in (
            ("Trivial", ℂ^2, ℂ^16, ℂ^3, 8, 4),
            (
                "U1Irrep",
                U1Space(-1 => 1, 0 => 1, 1 => 1),
                U1Space(-1 => 4, 0 => 8, 1 => 4),
                U1Space(-1 => 1, 0 => 2, 1 => 1),
                8, 4,
            ),
        )
        rng = MersenneTwister(1234)
        ψ = adapt(CuVecF32, FiniteMPS(randn, Float32, L, P, D_mps))
        O = adapt(CuVecF32, _make_random_mpo_cpu(rng, L, P, D_mpo, Float32))
        envs = environments(ψ, O, ψ)
        alloc = MPSKit.default_allocator(ψ, MPSKit.SerialScheduler())
        op = MPSKit.AC2_hamiltonian(pos, ψ, O, ψ, envs; allocator = alloc)
        @test op isa MPSKit.PrecomputedAC2Derivative
        @test op.leftenv_fused.data === op.leftenv.data
        @test op.rightenv_fused.data === op.rightenv.data

        ac2 = MPSKit.AC2(ψ, pos; kind = :ACAR)
        ac2_alt = adapt(CuVecF32, randn(rng, Float32, space(ac2)))
        y_ref = Array(op(ac2).data)
        y_ref_alt = Array(op(ac2_alt).data)

        g = MPSKit.graph_captured_operator(op, ac2)
        try
            @test g.active[]
            @test occursin("GraphCapturedOperator(active", sprint(show, g))
            @test maximum(abs, Array(g(ac2).data) .- y_ref) < 1f-5
            @test maximum(abs, Array(g(ac2_alt).data) .- y_ref_alt) < 1f-5

            y_mul = similar(ac2)
            mul!(y_mul, g, ac2_alt)
            @test maximum(abs, Array(y_mul.data) .- y_ref_alt) < 1f-5

            scratch = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
            try
                MPSKit.apply_into_scratch(g, ac2_alt, scratch)
                empty!(scratch)
                y_scr = MPSKit.apply_into_scratch(g, ac2_alt, scratch)
                @test maximum(abs, Array(y_scr.data) .- y_ref_alt) < 1f-5
            finally
                MPSKit._release_allocator!(scratch)
            end
        finally
            MPSKit.release!(g)
            MPSKit.release!(g)
        end
        @test !g.active[]
        @test maximum(abs, Array(g(ac2).data) .- y_ref) < 1f-5

        # TimedOperator + integrate preserves time dependence under opt-in graph capture
        if label == "Trivial"
            timed_op = MPSKit.MultipliedOperator(op, t -> Float32(1 + 2 * sin(t)))
            @test MPSKit.graph_captured_operator(timed_op, ac2) === timed_op
            f_t1 = Base.Fix2(timed_op, 0.4f0)
            gt = MPSKit.graph_captured_operator(f_t1, ac2)
            @test gt === f_t1
            @test maximum(abs, Array(gt(ac2).data) .- Array(timed_op(ac2, 0.4f0).data)) < 1f-5

            alg_int = MPSKit.Defaults.alg_expsolve(Float32; ishermitian = false, krylovdim = 8, maxiter = 1)
            try
                MPSKit.Defaults.set_graph_capture!(false)
                y_off = MPSKit.integrate(timed_op, ac2, 0.25f0, 0.05f0, alg_int; imaginary_evolution = true)
                MPSKit.Defaults.set_graph_capture!(true)
                y_on = MPSKit.integrate(timed_op, ac2, 0.25f0, 0.05f0, alg_int; imaginary_evolution = true)
                @test maximum(abs, Array(y_on.data) .- Array(y_off.data)) < 1f-5

                # Time-independent DerivativeOperator captures inside integrate
                MPSKit.Defaults.set_graph_capture!(false)
                z_off = MPSKit.integrate(op, ac2, 0.25f0, 0.05f0, alg_int; imaginary_evolution = true)
                MPSKit.Defaults.set_graph_capture!(true)
                z_on = MPSKit.integrate(op, ac2, 0.25f0, 0.05f0, alg_int; imaginary_evolution = true)
                @test maximum(abs, Array(z_on.data) .- Array(z_off.data)) < 1f-5
            finally
                MPSKit.Defaults.set_graph_capture!(false)
            end
        end
    end

    @testset "CachedCuTENSORBackend plans, LRU, alignment & AdjOrTrans" begin
        cb = MPSKit.cached_cutensor_backend(; max_entries = 2, shared = false)
        @test cb isa ext_cuda.CachedCuTENSORBackend

        A = CuArray(randn(MersenneTwister(1), Float32, 8, 8, 4))
        B = CuArray(randn(MersenneTwister(2), Float32, 4, 8, 8))
        C_ref = CUDA.zeros(Float32, 8, 8, 8, 8)
        C_cb = CUDA.zeros(Float32, 8, 8, 8, 8)
        TensorOperations.tensorcontract!(
            C_ref, A, ((1, 2), (3,)), false, B, ((1,), (2, 3)), false, ((1, 2, 3, 4), ()),
            1f0, 0f0, TensorOperations.cuTENSORBackend(), TensorOperations.DefaultAllocator()
        )
        for _ in 1:4
            TensorOperations.tensorcontract!(
                C_cb, A, ((1, 2), (3,)), false, B, ((1,), (2, 3)), false, ((1, 2, 3, 4), ()),
                1f0, 0f0, cb, TensorOperations.DefaultAllocator()
            )
        end
        @test maximum(abs, Array(C_cb) .- Array(C_ref)) < 1f-5
        @test ext_cuda.cache_stats(cb).hits == 3
        @test ext_cuda.cache_stats(cb).misses == 1

        X = CuArray(randn(MersenneTwister(3), Float32, 16, 16))
        Y_ref = CuArray(randn(MersenneTwister(4), Float32, 16, 16))
        Y_cb = copy(Y_ref)
        TensorOperations.tensoradd!(Y_ref, X, ((2, 1), ()), false, 1.5f0, 0.5f0, TensorOperations.cuTENSORBackend())
        TensorOperations.tensoradd!(Y_ref, X, ((2, 1), ()), false, 1.5f0, 0.5f0, TensorOperations.cuTENSORBackend())
        TensorOperations.tensoradd!(Y_cb, X, ((2, 1), ()), false, 1.5f0, 0.5f0, cb)
        TensorOperations.tensoradd!(Y_cb, X, ((2, 1), ()), false, 1.5f0, 0.5f0, cb)
        @test maximum(abs, Array(Y_cb) .- Array(Y_ref)) < 1f-5

        T4 = CuArray(randn(MersenneTwister(5), Float32, 6, 4, 6, 4))
        Tr_ref = CUDA.zeros(Float32, 4, 4)
        Tr_cb = CUDA.zeros(Float32, 4, 4)
        TensorOperations.tensortrace!(Tr_ref, T4, ((2, 4), ()), ((1,), (3,)), false, 1f0, 0f0, TensorOperations.cuTENSORBackend())
        TensorOperations.tensortrace!(Tr_cb, T4, ((2, 4), ()), ((1,), (3,)), false, 1f0, 0f0, cb)
        @test maximum(abs, Array(Tr_cb) .- Array(Tr_ref)) < 1f-5
        st = ext_cuda.cache_stats(cb)
        @test st.evictions >= 1 && st.size <= 2

        # Alignment key soundness (256-B aligned vs 16-B shifted view)
        cb_al = MPSKit.cached_cutensor_backend(; max_entries = 16, shared = false)
        buf = CuArray(randn(MersenneTwister(6), Float32, 68))
        out1 = CUDA.zeros(Float32, 8, 8)
        out2 = CUDA.zeros(Float32, 8, 8)
        TensorOperations.tensoradd!(out1, reshape(view(buf, 1:64), 8, 8), ((2, 1), ()), false, 1f0, 0f0, cb_al)
        TensorOperations.tensoradd!(out2, reshape(view(buf, 5:68), 8, 8), ((2, 1), ()), false, 1f0, 0f0, cb_al)
        @test maximum(abs, Array(out1) .- permutedims(reshape(Array(buf)[1:64], 8, 8))) < 1f-6
        @test maximum(abs, Array(out2) .- permutedims(reshape(Array(buf)[5:68], 8, 8))) < 1f-6
        @test ext_cuda.cache_stats(cb_al).misses == 2

        # AdjOrTrans fallback in _mat_mul!
        M1 = CuArray(randn(MersenneTwister(7), Float32, 4, 6))
        M2 = CuArray(randn(MersenneTwister(8), Float32, 4, 5))
        M_out = CUDA.zeros(Float32, 6, 5)
        MPSKit._mat_mul!(M_out, transpose(M1), M2, 1f0, 0f0, cb_al)
        @test maximum(abs, Array(M_out) .- (transpose(Array(M1)) * Array(M2))) < 1f-5

        # _custrided with CUDABufferAllocator (e.g. Trivial blas_contract! -> tensoradd!)
        cu_buf_alloc = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        S3_in = TensorKit.StridedView(CuArray(randn(MersenneTwister(9), Float32, 3, 4, 2)))
        S3_out = TensorKit.StridedView(CUDA.zeros(Float32, 4, 2, 3))
        S3_ref = TensorKit.StridedView(CUDA.zeros(Float32, 4, 2, 3))
        TensorOperations.tensoradd!(S3_ref, S3_in, ((2, 3, 1), ()), false, 1f0, 0f0, TensorOperations.cuTENSORBackend(), TensorOperations.DefaultAllocator())
        TensorOperations.tensoradd!(S3_out, S3_in, ((2, 3, 1), ()), false, 1f0, 0f0, cb_al, cu_buf_alloc)
        @test maximum(abs, Array(S3_out) .- Array(S3_ref)) < 1f-5

        MPSKit.release!(cb)
        MPSKit.release!(cb_al)
    end

    _fast_tests || @testset "CachedCuTENSORBackend workspace byte budget, LRU & pinned guard" begin
        # Distinct contraction shapes produce plans with private `workspace::CuArray{UInt8}`.
        function _run_distinct_contract!(backend, k::Int)
            # Varying inner/outer dimensions produces distinct plan keys and workspaces.
            m = 16 + 4 * k
            n = 16 + 4 * k
            p = 32
            A = CUDA.randn(Float32, m, p, 4)
            B = CUDA.randn(Float32, 4, p, n)
            C = CUDA.zeros(Float32, m, n)
            C_ref = CUDA.zeros(Float32, m, n)
            TensorOperations.tensorcontract!(
                C_ref, A, ((1,), (2, 3)), false, B, ((2, 1), (3,)), false, ((1, 2), ()),
                1.0f0, 0.0f0, TensorOperations.cuTENSORBackend(), TensorOperations.DefaultAllocator()
            )
            TensorOperations.tensorcontract!(
                C, A, ((1,), (2, 3)), false, B, ((2, 1), (3,)), false, ((1, 2), ()),
                1.0f0, 0.0f0, backend, TensorOperations.DefaultAllocator()
            )
            @test maximum(abs, Array(C) .- Array(C_ref)) < 1.0f-3
            return nothing
        end

        # Probe actual workspace size of one contraction on an unbounded cache first
        cb_probe = MPSKit.cached_cutensor_backend(; max_entries = 64, max_workspace_bytes = 256 << 20, shared = false)
        _run_distinct_contract!(cb_probe, 1)
        _run_distinct_contract!(cb_probe, 2)
        probe_ws = ext_cuda.cache_stats(cb_probe).workspace_bytes
        MPSKit.release!(cb_probe)
        @test ext_cuda.cache_stats(cb_probe).workspace_bytes == 0

        # Choose a tight budget: smaller than two plans when nonzero, else a tiny cap (1024 B)
        budget = probe_ws > 0 ? max(1, (probe_ws ÷ 2) + 1) : 1024
        cb_b = MPSKit.cached_cutensor_backend(; max_entries = 64, max_workspace_bytes = budget, shared = false)
        try
            for k in 1:6
                _run_distinct_contract!(cb_b, k)
                st = ext_cuda.cache_stats(cb_b)
                tracked = @lock cb_b.cache.lock sum(e.workspace_bytes for e in values(cb_b.cache.plans); init = 0)
                @test st.workspace_bytes == tracked
                @test st.workspace_bytes <= budget
            end
            if probe_ws > 0
                @test ext_cuda.cache_stats(cb_b).evictions >= 1
            end

            # Verify env var MPSKIT_CUTENSOR_CACHE_BYTES override is respected for new caches
            withenv("MPSKIT_CUTENSOR_CACHE_BYTES" => string(budget)) do
                cb_env = MPSKit.cached_cutensor_backend(; shared = false)
                @test ext_cuda.cache_stats(cb_env).max_workspace_bytes == budget
                MPSKit.release!(cb_env)
            end

            # Verify setter updates default override & restores cleanly
            prev = ext_cuda._CUTENSOR_MAX_WORKSPACE_BYTES_OVERRIDE[]
            try
                @test ext_cuda._set_cutensor_max_workspace_bytes!(budget) == budget
                cb_set = MPSKit.cached_cutensor_backend(; shared = false)
                @test ext_cuda.cache_stats(cb_set).max_workspace_bytes == budget
                MPSKit.release!(cb_set)
                ext_cuda._set_cutensor_max_workspace_bytes!(nothing)
            finally
                ext_cuda._CUTENSOR_MAX_WORKSPACE_BYTES_OVERRIDE[] = prev
            end

            # Pinned entries must never be evicted by byte-budget trimming or non-pinned reclaim
            c_pin = cb_b.cache
            fake_ctx = CUDA.context()
            fake_st = CUDA.stream()
            fake_plan = (handle = C_NULL, workspace = CUDA.zeros(UInt8, 4096))
            @lock c_pin.lock begin
                c_pin.plans[:__pinned_test__] = ext_cuda._CuTensorPlanEntry(
                    fake_ctx, ext_cuda._gemm_stream_id(fake_st), fake_plan, 4096,
                    UInt64(0), 0, false, false, true, WeakRef(fake_st),
                )
                c_pin.workspace_bytes += 4096
            end
            ext_cuda._set_cutensor_cache_bytes!(c_pin, 0)
            @test haskey(c_pin.plans, :__pinned_test__)
            ext_cuda._reclaim_cutensor_cache!(c_pin, false)
            @test haskey(c_pin.plans, :__pinned_test__)
            # Clean up synthetic pinned entry without calling cuTENSOR destructor on C_NULL handle
            @lock c_pin.lock begin
                e = pop!(c_pin.plans, :__pinned_test__)
                c_pin.workspace_bytes = max(0, c_pin.workspace_bytes - e.workspace_bytes)
            end
            CUDA.unsafe_free!(fake_plan.workspace)

            # B1/B3: In-use entries must never be evicted by LRU byte-budget trimming OR non-pinned reclaim
            fake_plan_use = (handle = C_NULL, workspace = CUDA.zeros(UInt8, 4096))
            in_use_entry = ext_cuda._CuTensorPlanEntry(
                fake_ctx, ext_cuda._gemm_stream_id(fake_st), fake_plan_use, 4096,
                UInt64(0), 1, false, false, false, nothing,
            )
            @lock c_pin.lock begin
                c_pin.plans[:__in_use_test__] = in_use_entry
                c_pin.workspace_bytes += 4096
            end
            ext_cuda._set_cutensor_cache_bytes!(c_pin, 0)
            @test haskey(c_pin.plans, :__in_use_test__)
            ext_cuda._reclaim_cutensor_cache!(c_pin, false)
            @test haskey(c_pin.plans, :__in_use_test__)
            @test !in_use_entry.evicted
            # Release drops `in_use` to 0; non-pinned reclaim now evicts & frees it
            ext_cuda._release_cutensor_plan_entry!(c_pin, in_use_entry)
            ext_cuda._reclaim_cutensor_cache!(c_pin, false)
            @test !haskey(c_pin.plans, :__in_use_test__)
            @test ext_cuda.cache_stats(cb_b).workspace_bytes == 0

            # N4: Deferred forced reclaim (`include_pinned = true`) on an `in_use` entry:
            # removed from `c.plans`, NOT freed until `_release_cutensor_plan_entry!`, freed after.
            ws_def = CUDA.zeros(UInt8, 4096)
            fake_plan_def = (handle = C_NULL, workspace = ws_def)
            def_entry = ext_cuda._CuTensorPlanEntry(
                fake_ctx, ext_cuda._gemm_stream_id(fake_st), fake_plan_def, 4096,
                UInt64(0), 1, false, false, true, WeakRef(fake_st),
            )
            @lock c_pin.lock begin
                c_pin.plans[:__deferred_test__] = def_entry
                c_pin.workspace_bytes += 4096
            end
            ext_cuda._reclaim_cutensor_cache!(c_pin, true)
            @test !haskey(c_pin.plans, :__deferred_test__)
            @test def_entry.evicted
            @test def_entry.allow_free_pinned
            @test def_entry.in_use == 1
            # Workspace must still be alive before release
            @test length(Array(ws_def)) == 4096
            ext_cuda._release_cutensor_plan_entry!(c_pin, def_entry)
            @test ext_cuda.cache_stats(cb_b).workspace_bytes == 0

            # B1: Release during active capture defers freeing onto `c.retired` and drains later.
            ws_cap = CUDA.zeros(UInt8, 4096)
            fake_plan_cap = (handle = C_NULL, workspace = ws_cap)
            cap_entry = ext_cuda._CuTensorPlanEntry(
                fake_ctx, ext_cuda._gemm_stream_id(fake_st), fake_plan_cap, 4096,
                UInt64(0), 1, true, false, false, nothing,
            )
            cap_stream = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
            try
                CUDA.stream!(cap_stream) do
                    g_tmp = ext_cuda._cuda_capture(cap_stream, CUDA.STREAM_CAPTURE_MODE_RELAXED) do
                        ext_cuda._release_cutensor_plan_entry!(c_pin, cap_entry)
                    end
                    g_tmp !== nothing && finalize(g_tmp)
                end
            finally
                CUDA.synchronize(cap_stream)
            end
            @test (@lock c_pin.lock length(c_pin.retired)) == 1
            @test cap_entry in (@lock c_pin.lock copy(c_pin.retired))
            ext_cuda._drain_retired_cutensor_entries!(c_pin)
            @test @lock c_pin.lock isempty(c_pin.retired)

            # B2: Verify `_free_cutensor_plan_handle!` does NOT double-free `plan.workspace`
            # when `handle != C_NULL` (it delegates to `CUDA.unsafe_free!(plan)` once).
            fake_live_plan = _FakeLivePlan(Ptr{Cvoid}(1), CUDA.zeros(UInt8, 128))
            _FAKE_FREE_CALLS[] = 0
            ext_cuda._free_cutensor_plan_handle!(fake_live_plan)
            @test _FAKE_FREE_CALLS[] == 1

            # B2: Uncached overflow plan (max_workspace_bytes = 0) is freed deterministically via
            # temporary entry in `_with_cutensor_plan` without double-freeing workspace.
            cb_zero = MPSKit.cached_cutensor_backend(; max_entries = 64, max_workspace_bytes = 0, shared = false)
            try
                _run_distinct_contract!(cb_zero, 1)
                st_z = ext_cuda.cache_stats(cb_zero)
                @test st_z.size == 0
                @test st_z.workspace_bytes == 0
                @test isempty(cb_zero.cache.retired)
            finally
                MPSKit.release!(cb_zero)
            end

            # Also verify a realistic rank-3 transfer-style contraction sequence respects a tight cap
            # and actually triggers LRU evictions (not just uncached bypass).
            cb_tm_probe = MPSKit.cached_cutensor_backend(; max_entries = 64, max_workspace_bytes = 256 << 20, shared = false)
            tm_ws_sizes = Int[]
            try
                for d_b in (32, 40, 48, 56, 64, 72)
                    A_tm = CUDA.randn(ComplexF32, d_b, 2, d_b)
                    B_tm = CUDA.randn(ComplexF32, d_b, 2, d_b)
                    C_tm = CUDA.zeros(ComplexF32, d_b, d_b)
                    before_ws = ext_cuda.cache_stats(cb_tm_probe).workspace_bytes
                    TensorOperations.tensorcontract!(
                        C_tm, A_tm, ((1,), (2, 3)), false, B_tm, ((2, 3), (1,)), true, ((1, 2), ()),
                        1.0f0 + 0.0f0im, 0.0f0 + 0.0f0im, cb_tm_probe, TensorOperations.DefaultAllocator()
                    )
                    push!(tm_ws_sizes, ext_cuda.cache_stats(cb_tm_probe).workspace_bytes - before_ws)
                end
            finally
                MPSKit.release!(cb_tm_probe)
            end
            tm_max_ws = maximum(tm_ws_sizes)
            tm_total_ws = sum(tm_ws_sizes)
            tm_budget = tm_max_ws > 0 ? max(tm_max_ws, min(1 << 20, tm_total_ws - 1)) : (1 << 20)
            cb_tm = MPSKit.cached_cutensor_backend(; max_entries = 64, max_workspace_bytes = tm_budget, shared = false)
            try
                for d_b in (32, 40, 48, 56, 64, 72)
                    A_tm = CUDA.randn(ComplexF32, d_b, 2, d_b)
                    B_tm = CUDA.randn(ComplexF32, d_b, 2, d_b)
                    C_tm = CUDA.zeros(ComplexF32, d_b, d_b)
                    TensorOperations.tensorcontract!(
                        C_tm, A_tm, ((1,), (2, 3)), false, B_tm, ((2, 3), (1,)), true, ((1, 2), ()),
                        1.0f0 + 0.0f0im, 0.0f0 + 0.0f0im, cb_tm, TensorOperations.DefaultAllocator()
                    )
                    st_tm = ext_cuda.cache_stats(cb_tm)
                    @test st_tm.workspace_bytes <= tm_budget
                end
                if tm_total_ws > tm_budget
                    @test ext_cuda.cache_stats(cb_tm).evictions >= 1
                end
            finally
                MPSKit.release!(cb_tm)
            end
            @test ext_cuda.cache_stats(cb_tm).workspace_bytes == 0
        finally
            MPSKit.release!(cb_b)
        end
        @test ext_cuda.cache_stats(cb_b).workspace_bytes == 0
    end

    _fast_tests || @testset "GraphCapturedOperator preserves custom AbstractBackend" begin
        rng = MersenneTwister(4321)
        P, D_mps, D_mpo, L, pos = ℂ^2, ℂ^8, ℂ^3, 6, 3
        ψ = adapt(CuVecF32, FiniteMPS(randn, Float32, L, P, D_mps))
        O = adapt(CuVecF32, _make_random_mpo_cpu(rng, L, P, D_mpo, Float32))
        envs = environments(ψ, O, ψ)
        alloc = MPSKit.default_allocator(ψ, MPSKit.SerialScheduler())
        cb_op = MPSKit.AC2_hamiltonian(pos, ψ, O, ψ, envs; allocator = alloc)
        custom_backend = _CustomTestGPUBackend()
        op_custom = MPSKit.PrecomputedDerivative(cb_op.leftenv, cb_op.rightenv, custom_backend, alloc)
        ac2 = MPSKit.AC2(ψ, pos; kind = :ACAR)
        y_ref = Array(op_custom(ac2).data)

        @test MPSKit._with_cached_cutensor(op_custom, ac2) === op_custom
        g_custom = MPSKit.graph_captured_operator(op_custom, ac2)
        try
            @test g_custom.active[]
            @test isnothing(g_custom.plan_backend)
            @test g_custom.op.backend === custom_backend
            rebound = ext_cuda._with_backend_and_allocator(op_custom, ext_cuda.CachedCuTENSORBackend(), alloc)
            @test rebound.backend === custom_backend
            @test rebound.allocator === alloc
            @test rebound.plan === op_custom.plan
            @test maximum(abs, Array(g_custom(ac2).data) .- y_ref) < 1f-5
        finally
            MPSKit.release!(g_custom)
        end

        # Mixed composite JordanMPO operator: custom outer backend + upgradeable inner leaf
        ψ_j = adapt(CuVecF32, FiniteMPS(randn, Float32, 4, P, D_mps))
        h2_rand = TensorMap(randn(rng, Float32, 4, 4), ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2)
        H_jordan = adapt(CuVecF32, FiniteMPOHamiltonian(
            fill(ℂ^2, 4),
            [(i, i + 1) => h2_rand for i in 1:3]...,
            (1, 3) => h2_rand, (2, 4) => h2_rand, (1, 4) => h2_rand,
        ))
        envs_j = environments(ψ_j, H_jordan, ψ_j)
        Hac2_def = MPSKit.AC2_hamiltonian(2, ψ_j, H_jordan, ψ_j, envs_j; allocator = alloc)
        @test !ismissing(Hac2_def.AA)
        Hac2_mix = MPSKit._rebind(Hac2_def, custom_backend, alloc, Hac2_def.AA)
        ac2_j = MPSKit.AC2(ψ_j, 2; kind = :ACAR)
        y_j_ref = Array(Hac2_mix(ac2_j).data)
        rebound_mix = ext_cuda._with_backend_and_allocator(Hac2_mix, ext_cuda.CachedCuTENSORBackend(), alloc)
        @test rebound_mix.backend === custom_backend
        @test rebound_mix.AA.backend isa ext_cuda.CachedCuTENSORBackend
        g_mix = MPSKit.graph_captured_operator(Hac2_mix, ac2_j)
        try
            @test g_mix.active[]
            @test !isnothing(g_mix.plan_backend)
            @test g_mix.op.backend === custom_backend
            @test maximum(abs, Array(g_mix(ac2_j).data) .- y_j_ref) < 1f-5
        finally
            MPSKit.release!(g_mix)
        end
    end

    @testset "GraphCapturedOperator rejects MEM_ALLOC/MEM_FREE nodes & preserves clean capture" begin
        rng = MersenneTwister(5678)
        alloc_fn(x) = _AllocatingCaptureOp(x)
        P_t, D_t = ℂ^2, ℂ^8
        ψ_t = adapt(CuVecF32, FiniteMPS(randn, Float32, 4, P_t, D_t))
        h2_t = TensorMap(randn(rng, Float32, 4, 4), P_t ⊗ P_t ← P_t ⊗ P_t)
        H_t = adapt(CuVecF32, FiniteMPOHamiltonian(
            fill(P_t, 4), [(i, i + 1) => h2_t for i in 1:3]..., (1, 3) => h2_t, (2, 4) => h2_t, (1, 4) => h2_t
        ))
        envs_t = environments(ψ_t, H_t, ψ_t)
        alloc_t = MPSKit.default_allocator(ψ_t, MPSKit.SerialScheduler())
        op_clean = MPSKit.AC2_hamiltonian(2, ψ_t, H_t, ψ_t, envs_t; allocator = alloc_t)
        ac2_t = MPSKit.AC2(ψ_t, 2; kind = :ACAR)
        y_clean_ref = Array(op_clean(ac2_t).data)

        # Clean Trivial JordanMPO_AC2_Hamiltonian still captures cleanly
        g_clean = MPSKit.graph_captured_operator(op_clean, ac2_t)
        try
            @test g_clean.active[]
            @test maximum(abs, Array(g_clean(ac2_t).data) .- y_clean_ref) < 1f-5
        finally
            MPSKit.release!(g_clean)
        end

        # Raw driver cuMemAllocAsync/cuMemFreeAsync on capture stream ALWAYS records MEM_ALLOC/MEM_FREE
        # nodes regardless of CUDA.jl version -> rejected cleanly by `_graph_has_alloc_nodes`.
        op_raw_alloc = _RawDriverAllocCaptureOp(MPSKit._with_cached_cutensor(op_clean, ac2_t))
        g_raw_alloc = MPSKit.graph_captured_operator(op_raw_alloc, ac2_t)
        try
            GC.gc()
            CUDA.synchronize()
            @test !g_raw_alloc.active[]
            @test isnothing(g_raw_alloc.graph_exec)
            @test maximum(abs, Array(g_raw_alloc(ac2_t).data) .- y_clean_ref) < 1f-5
        finally
            MPSKit.release!(g_raw_alloc)
        end

        # Operator calling CUDA.ones and adding tmp into y inside capture:
        # - On CUDA.jl < 6.5 (`!_CAPTURE_USES_MODE`), pool allocs during capture are unsafe -> rejected cleanly.
        # - On CUDA.jl >= 6.5 (`_CAPTURE_USES_MODE`), CUDA.capture redirects pool allocs to allocation_stream -> active + exact parity.
        op_alloc = alloc_fn(MPSKit._with_cached_cutensor(op_clean, ac2_t))
        y_alloc_ref = y_clean_ref .+ 1.0f0
        @test maximum(abs, Array(op_alloc(ac2_t).data) .- y_alloc_ref) < 1f-5
        g_alloc = MPSKit.graph_captured_operator(op_alloc, ac2_t)
        try
            GC.gc()
            CUDA.synchronize()
            if !ext_cuda._CAPTURE_USES_MODE
                @test !g_alloc.active[]
                @test isnothing(g_alloc.graph_exec)
            else
                @test g_alloc.active[]
            end
            @test maximum(abs, Array(g_alloc(ac2_t).data) .- y_alloc_ref) < 1f-5
        finally
            MPSKit.release!(g_alloc)
        end

        # Decisive `alloc_stats` arm test on CUDA.jl < 6.5 (`!_CAPTURE_USES_MODE`):
        # CuVector{Float32, CUDA.UnifiedMemory} increments `alloc_stats.alloc_count` WITHOUT
        # recording a MEM_ALLOC/MEM_FREE driver node, so rejection must come strictly from `dalloc > 0`.
        if !ext_cuda._CAPTURE_USES_MODE
            op_unified = _UnifiedAllocCaptureOp(MPSKit._with_cached_cutensor(op_clean, ac2_t))
            cap_s = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
            ws_probe = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
            out_probe = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
            plan_probe = ext_cuda.CachedCuTENSORBackend()
            op_unified_ws = _UnifiedAllocCaptureOp(
                ext_cuda._with_backend_and_allocator(op_clean, plan_probe, ws_probe)
            )
            CUDA.stream!(cap_s) do
                for _ in 1:3
                    empty!(ws_probe)
                    empty!(out_probe)
                    MPSKit.apply_into_scratch(op_unified_ws, ac2_t, out_probe)
                    CUDA.synchronize(cap_s)
                    need_resize = false
                    if ws_probe.max_offset > length(ws_probe)
                        empty!(ws_probe)
                        resize!(ws_probe, ws_probe.max_offset)
                        need_resize = true
                    end
                    if out_probe.max_offset > length(out_probe)
                        empty!(out_probe)
                        resize!(out_probe, out_probe.max_offset)
                        need_resize = true
                    end
                    need_resize || break
                end
            end
            a0 = ext_cuda._cuda_alloc_count()
            raw_g = ext_cuda._cuda_capture(cap_s, CUDA.STREAM_CAPTURE_MODE_RELAXED) do
                empty!(ws_probe)
                empty!(out_probe)
                MPSKit.apply_into_scratch(op_unified_ws, ac2_t, out_probe)
            end
            a1 = ext_cuda._cuda_alloc_count()
            @test !isnothing(raw_g)
            @test !ext_cuda._graph_has_alloc_nodes(raw_g)
            @test (a1 - a0) > 0
            finalize(raw_g)
            CUDA.synchronize(cap_s)
            MPSKit.release!(plan_probe)
            for alloc_p in (ws_probe, out_probe)
                empty!(alloc_p)
                !isempty(alloc_p.buffer) && CUDA.unsafe_free!(alloc_p.buffer)
            end

            g_unified = MPSKit.graph_captured_operator(op_unified, ac2_t)
            try
                GC.gc()
                CUDA.synchronize()
                @test !g_unified.active[]
                @test isnothing(g_unified.graph_exec)
                @test maximum(abs, Array(g_unified(ac2_t).data) .- y_clean_ref) < 1f-5
            finally
                MPSKit.release!(g_unified)
            end
        end

        # U1Irrep PrecomputedAC2Derivative still captures cleanly
        P_u1 = U1Space(-1 => 1, 0 => 1, 1 => 1)
        D_u1 = U1Space(-1 => 4, 0 => 8, 1 => 4)
        Dmpo_u1 = U1Space(-1 => 1, 0 => 2, 1 => 1)
        ψ_u1 = adapt(CuVecF32, FiniteMPS(randn, Float32, 6, P_u1, D_u1))
        O_u1 = adapt(CuVecF32, _make_random_mpo_cpu(rng, 6, P_u1, Dmpo_u1, Float32))
        envs_u1 = environments(ψ_u1, O_u1, ψ_u1)
        alloc_u1 = MPSKit.default_allocator(ψ_u1, MPSKit.SerialScheduler())
        op_u1_pre = MPSKit.AC2_hamiltonian(3, ψ_u1, O_u1, ψ_u1, envs_u1; allocator = alloc_u1)
        ac2_u1 = MPSKit.AC2(ψ_u1, 3; kind = :ACAR)
        y_u1_pre_ref = Array(op_u1_pre(ac2_u1).data)
        g_u1_pre = MPSKit.graph_captured_operator(op_u1_pre, ac2_u1)
        try
            @test g_u1_pre.active[]
            @test maximum(abs, Array(g_u1_pre(ac2_u1).data) .- y_u1_pre_ref) < 1f-5
        finally
            MPSKit.release!(g_u1_pre)
        end

        # U1Irrep JordanMPO_AC2_Hamiltonian with CachedCuTENSORBackend:
        # Grouped GEMM + pre-seeded scalar refs eliminate CuRefValue allocations during capture,
        # so capture succeeds (`active[] == true`) on BOTH CUDA.jl 6.4.x and 6.5.x!
        h2_u1 = randn(rng, Float32, P_u1 ⊗ P_u1 ← P_u1 ⊗ P_u1)
        H_u1 = adapt(CuVecF32, FiniteMPOHamiltonian(
            fill(P_u1, 4), [(i, i + 1) => h2_u1 for i in 1:3]..., (1, 3) => h2_u1, (2, 4) => h2_u1, (1, 4) => h2_u1
        ))
        ψ_u1_j = adapt(CuVecF32, FiniteMPS(randn, Float32, 4, P_u1, D_u1))
        envs_u1_j = environments(ψ_u1_j, H_u1, ψ_u1_j)
        op_u1_j = MPSKit.AC2_hamiltonian(2, ψ_u1_j, H_u1, ψ_u1_j, envs_u1_j; allocator = alloc_u1)
        ac2_u1_j = MPSKit.AC2(ψ_u1_j, 2; kind = :ACAR)
        op_u1_j_cached = MPSKit._with_cached_cutensor(op_u1_j, ac2_u1_j)
        y_u1_j_ref = Array(op_u1_j_cached(ac2_u1_j).data)
        g_u1_j = MPSKit.graph_captured_operator(op_u1_j_cached, ac2_u1_j)
        try
            @test g_u1_j.active[]
            @test !isnothing(g_u1_j.graph_exec)
            @test maximum(abs, Array(g_u1_j(ac2_u1_j).data) .- y_u1_j_ref) < 1f-5
        finally
            MPSKit.release!(g_u1_j)
        end
    end

    @testset "DMRG2 residual & FiniteEnvironments cached cuTENSOR plumbing" begin
        rng = MersenneTwister(9999)
        L, P, D = 4, ℂ^2, ℂ^6
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, P, D))
        O_gpu = adapt(CuVecF32, _make_random_mpo_cpu(rng, L, P, ℂ^3, Float32))
        ψ_dmrg2, envs_dmrg2, _ = find_groundstate(
            ψ_gpu, O_gpu, DMRG2(; trunc = truncrank(4), maxiter = 1, tol = 1.0f-3, verbosity = 0)
        )
        @test isfinite(real(expectation_value(ψ_dmrg2, O_gpu, envs_dmrg2)))
    end

    @testset "PR A7: LazyGraphCapturedOperator, KrylovKit Routing, Promotion & TransferMatrix" begin
        rng = MersenneTwister(7777)
        P, D_mps, D_mpo, L, pos = ℂ^2, ℂ^8, ℂ^3, 4, 2
        ψ_r = adapt(CuVecF32, FiniteMPS(randn, Float32, L, P, D_mps))
        O_r = adapt(CuVecF32, _make_random_mpo_cpu(rng, L, P, D_mpo, Float32))
        envs_r = environments(ψ_r, O_r, ψ_r)
        alloc = MPSKit.default_allocator(ψ_r, MPSKit.SerialScheduler())
        op_ac2 = MPSKit.AC2_hamiltonian(pos, ψ_r, O_r, ψ_r, envs_r; allocator = alloc)
        ac2_r = MPSKit.AC2(ψ_r, pos; kind = :ACAR)

        # 1. LazyGraphCapturedOperator lifecycle (capture_after = 1 & 2) + deterministic release!
        for cap_after in (1, 2)
            scratch_r = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
            g = ext_cuda.LazyGraphCapturedOperator(
                MPSKit._with_cached_cutensor(op_ac2, ac2_r), ac2_r; capture_after = cap_after
            )
            try
                y_ref = Array(op_ac2(ac2_r).data)
                for _ in 1:4
                    empty!(scratch_r)
                    y = MPSKit.apply_into_scratch(g, ac2_r, scratch_r)
                    @test maximum(abs, Array(y.data) .- y_ref) < 1.0f-5
                end
                @test g.captures == 1
                @test g.replays == 4 - cap_after
                @test g.fallbacks == cap_after - 1
                @test !isnothing(g.plan_backend)
                pb_ref = g.plan_backend
                @test pb_ref === MPSKit.cached_cutensor_backend()
                MPSKit.release!(g)
                @test all(e -> !ext_cuda._is_entry_pinned(e), values(pb_ref.cache.plans))
                MPSKit.reclaim_gpu_caches!()
                @test isempty(pb_ref.cache.plans)
            finally
                MPSKit.release!(g)
                MPSKit._release_allocator!(scratch_r)
            end
        end

        # 2. Trait gating: excludes RegTransferMatrix, unprepared MPO_C_Hamiltonian, MultipliedOperator, LinearCombination, LazySum
        H_heis = adapt(CuVecF32, FiniteMPOHamiltonian(
            fill(ℂ^2, L), [(i, i + 1) => TensorMap(randn(rng, Float32, 4, 4), ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2) for i in 1:(L - 1)]
        ))
        envs_h = environments(ψ_r, H_heis, ψ_r)
        H_c_unprep = MPSKit.C_hamiltonian(2, ψ_r, H_heis, ψ_r, envs_h; prepare = false)
        H_ac_j = MPSKit.AC_hamiltonian(2, ψ_r, H_heis, ψ_r, envs_h; allocator = alloc)
        unt = MPSKit.MultipliedOperator(H_ac_j, 2.0f0)
        lc = MPSKit.LinearCombination((H_ac_j, H_ac_j), (1.0f0, 0.5f0))
        ls = MPSKit.LazySum{MPSKit.DerivativeOrMultiplied}([unt, H_ac_j])
        ψ_inf = adapt(CuVecF32, InfiniteMPS(randn, Float32, [ℂ^2], [ℂ^6]))
        tm_inf = MPSKit.TransferMatrix(ψ_inf.AL, ψ_inf.AL; allocator = alloc)
        reg_tm = MPSKit.regularize(tm_inf, l_LL(ψ_inf), r_LL(ψ_inf))

        @test MPSKit._can_graph_capture(typeof(op_ac2), typeof(ac2_r))
        @test !MPSKit._can_graph_capture(typeof(H_c_unprep), typeof(ψ_r.C[2]))
        @test !MPSKit._can_graph_capture(typeof(unt), typeof(ψ_r.AC[2]))
        @test !MPSKit._can_graph_capture(typeof(lc), typeof(ψ_r.AC[2]))
        @test !MPSKit._can_graph_capture(typeof(ls), typeof(ψ_r.AC[2]))
        @test !MPSKit._can_graph_capture(typeof(reg_tm), typeof(ψ_inf.C[1]))
        @test MPSKit._can_graph_capture(typeof(tm_inf), typeof(ψ_inf.C[1]))
        @test MPSKit._can_graph_capture_instance(tm_inf, ψ_inf.C[1])

        # 3. ProductTransferMatrix capture + RegTransferMatrix exclusion in KrylovKit solves
        c_inf = copy(ψ_inf.C[1])
        scratch_tm = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        g_tm = ext_cuda.LazyGraphCapturedOperator(
            MPSKit._with_cached_cutensor(tm_inf, c_inf), c_inf; capture_after = 2
        )
        try
            y_tm_ref = Array(tm_inf(c_inf).data)
            for _ in 1:3
                empty!(scratch_tm)
                y_tm = MPSKit.apply_into_scratch(g_tm, c_inf, scratch_tm)
                @test maximum(abs, Array(y_tm.data) .- y_tm_ref) < 1.0f-5
            end
            @test g_tm.captures == 1
            @test g_tm.replays == 1
        finally
            MPSKit.release!(g_tm)
            MPSKit._release_allocator!(scratch_tm)
        end

        try
            MPSKit.Defaults.set_graph_capture!(true)
            vals_tm, _, _ = KrylovKit.eigsolve(
                tm_inf, c_inf, 1, :LM, KrylovKit.Arnoldi(; tol = 1.0f-4, krylovdim = 10)
            )
            @test abs(vals_tm[1]) ≈ 1.0f0 rtol = 1.0f-3

            x_reg, info_reg = MPSKit.linsolve_scratch(
                reg_tm, c_inf, c_inf, KrylovKit.GMRES(; tol = 1.0f-4, krylovdim = 10), 1.0f0, -0.5f0, alloc
            )
            @test info_reg.converged == 1
            @test x_reg isa TensorMap
        finally
            MPSKit.Defaults.set_graph_capture!(false)
        end

        # 4. Scalar-type promotion under LazyGraphCapturedOperator & KrylovKit routing
        # (real op + complex dt; real op + complex shift; complex op + real x0)
        ψ_c = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, complex(adapt(Vector{Float32}, ψ_r)))
        H_c_mpo = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, complex(adapt(Vector{Float32}, O_r)))
        envs_c = environments(ψ_c, H_c_mpo, ψ_c)
        op_ac_c = MPSKit.AC_hamiltonian(pos, ψ_c, H_c_mpo, ψ_c, envs_c; allocator = alloc)
        ac_r = copy(ψ_r.AC[pos])
        op_ac_r = MPSKit.AC_hamiltonian(pos, ψ_r, O_r, ψ_r, envs_r; allocator = alloc)

        try
            MPSKit.Defaults.set_graph_capture!(true)
            alg_exp = KrylovKit.Lanczos(; tol = 1.0f-4, krylovdim = 10, maxiter = 3)
            y_c_exp, info_exp = KrylovKit.exponentiate(op_ac_r, -0.05f0im, ac_r, alg_exp)
            @test info_exp.converged == 1
            @test scalartype(y_c_exp) === ComplexF32

            alg_gm = KrylovKit.GMRES(; tol = 1.0f-4, krylovdim = 10, maxiter = 5)
            x_c_lin, info_lin = KrylovKit.linsolve(op_ac_r, ac_r, ac_r, alg_gm, 10.0f0, -cis(-0.5f0))
            @test info_lin.converged == 1
            @test scalartype(x_c_lin) === ComplexF32

            vals_c_eig, vecs_c_eig, _ = KrylovKit.eigsolve(op_ac_c, ac_r, 1, :SR, alg_exp)
            @test scalartype(vecs_c_eig[1]) === ComplexF32
            @test isfinite(real(vals_c_eig[1]))
        finally
            MPSKit.Defaults.set_graph_capture!(false)
        end

        # 5. LazySum with TimedOperator + PrecomputedACDerivative inside integrate under graph capture
        t_op = MPSKit.MultipliedOperator(op_ac_c, t -> Float32(1.0 + 0.25 * cos(t)))
        op_ac_c_unprep = MPSKit.AC_hamiltonian(pos, ψ_c, H_c_mpo, ψ_c, envs_c; prepare = false, allocator = alloc)
        ls_mixed = MPSKit.LazySum{MPSKit.DerivativeOrMultiplied}([t_op, op_ac_c_unprep])
        alg_int = KrylovKit.Arnoldi(; tol = 1.0f-4, krylovdim = 10, maxiter = 2)
        try
            MPSKit.Defaults.set_graph_capture!(false)
            y_ls_off = MPSKit.integrate(ls_mixed, ψ_c.AC[pos], 0.2f0, 0.05f0, alg_int, alloc)
            MPSKit.Defaults.set_graph_capture!(true)
            y_ls_on = MPSKit.integrate(ls_mixed, ψ_c.AC[pos], 0.2f0, 0.05f0, alg_int, alloc)
            @test maximum(abs, Array(y_ls_on.data) .- Array(y_ls_off.data)) < 1.0f-4
        finally
            MPSKit.Defaults.set_graph_capture!(false)
        end

        # 6. Graph-capture defaults, short-budget gating & capture_after = 1 vs 2 parity on GPU TDVP and DMRG2
        @test ext_cuda._graph_capture_after() == 4
        @test !ext_cuda._worth_graph_capture(KrylovKit.Lanczos(; krylovdim = 8, maxiter = 1))
        @test !ext_cuda._worth_graph_capture(KrylovKit.Arnoldi(; krylovdim = 3, maxiter = 1))
        @test ext_cuda._worth_graph_capture(KrylovKit.Lanczos(; krylovdim = 9, maxiter = 1))
        @test ext_cuda._worth_graph_capture(KrylovKit.Lanczos(; krylovdim = 4, maxiter = 2))
        @test ext_cuda._worth_graph_capture(KrylovKit.GMRES(; tol = 1.0f-4, krylovdim = 10, maxiter = 5))
        @test !MPSKit._worth_integrate_graph_capture(ψ_r.AC[pos], KrylovKit.Lanczos(; krylovdim = 30, maxiter = 200))
        @test !MPSKit._worth_integrate_graph_capture(ψ_r.C[pos], KrylovKit.Lanczos(; krylovdim = 30, maxiter = 200))
        @test !MPSKit._worth_integrate_graph_capture(MPSKit.AC2(ψ_r, pos), KrylovKit.Lanczos(; krylovdim = 20, maxiter = 1))
        @test MPSKit._worth_integrate_graph_capture(MPSKit.AC2(ψ_r, pos), KrylovKit.Lanczos(; krylovdim = 30, maxiter = 200))

        h2_tdvp = TensorMap(randn(rng, Float32, 4, 4), ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2)
        h2_tdvp = 0.5f0 * (h2_tdvp + h2_tdvp')
        ψ_tdvp0 = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, complex(FiniteMPS(randn, Float32, L, ℂ^2, ℂ^6)))
        H_tdvp = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, complex(FiniteMPOHamiltonian(
            fill(ℂ^2, L), [(i, i + 1) => h2_tdvp for i in 1:(L - 1)]
        )))
        old_after = ext_cuda._graph_capture_after()
        try
            MPSKit.Defaults.set_graph_capture!(false)
            ψ_tdvp_off, _ = timestep(copy(ψ_tdvp0), H_tdvp, 0.0f0, 0.05f0, TDVP())
            ψ_dmrg_off, _, _ = find_groundstate(
                copy(ψ_tdvp0), H_tdvp, DMRG2(; trunc = truncrank(4), maxiter = 1, tol = 1.0f-3, verbosity = 0)
            )
            for cap_after in (1, 2)
                ext_cuda._set_graph_capture_after!(cap_after)
                MPSKit.Defaults.set_graph_capture!(true)
                ψ_tdvp_on, _ = timestep(copy(ψ_tdvp0), H_tdvp, 0.0f0, 0.05f0, TDVP())
                ψ_dmrg_on, _, _ = find_groundstate(
                    copy(ψ_tdvp0), H_tdvp, DMRG2(; trunc = truncrank(4), maxiter = 1, tol = 1.0f-3, verbosity = 0)
                )
                @test abs(dot(ψ_tdvp_off, ψ_tdvp_on)) ≈ norm(ψ_tdvp_off) * norm(ψ_tdvp_on) rtol = 1.0f-4
                @test real(expectation_value(ψ_dmrg_on, H_tdvp)) ≈ real(expectation_value(ψ_dmrg_off, H_tdvp)) rtol = 1.0f-4
            end
        finally
            MPSKit.Defaults.set_graph_capture!(false)
            ext_cuda._set_graph_capture_after!(old_after)
        end
    end
end
