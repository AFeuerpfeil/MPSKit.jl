using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using TensorKit
using TensorOperations
using MPSKit

const CuVecF32 = CuVector{Float32, CUDA.DeviceMemory}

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

            scratch = MPSKit.default_allocator(ψ, MPSKit.SerialScheduler())
            MPSKit.apply_into_scratch(g, ac2_alt, scratch)
            empty!(scratch)
            y_scr = MPSKit.apply_into_scratch(g, ac2_alt, scratch)
            @test maximum(abs, Array(y_scr.data) .- y_ref_alt) < 1f-5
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

        MPSKit.release!(cb)
        MPSKit.release!(cb_al)
    end
end
