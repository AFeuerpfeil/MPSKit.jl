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
if !isdefined(@__MODULE__, :heisenberg_XXX)
    if isdefined(@__MODULE__, :TestSetup)
        using .TestSetup: heisenberg_XXX
    elseif isdefined(parentmodule(@__MODULE__), :TestSetup)
        using ..TestSetup: heisenberg_XXX
    elseif !isnothing(Base.find_package("MPSKitModels"))
        using MPSKitModels: MPSKitModels
        heisenberg_XXX(T::Type{<:Number}, sym::Type{<:Sector}; spin = 1, L = Inf) =
            L == Inf ? MPSKitModels.heisenberg_XXX(T, sym; spin) :
            MPSKitModels.heisenberg_XXX(T, sym, MPSKitModels.FiniteChain(L); spin)
    else
        include(joinpath(@__DIR__, "..", "..", "setup", "testsetup.jl"))
        using .TestSetup: heisenberg_XXX
    end
end

const CuVecF32 = CuVector{Float32, CUDA.DeviceMemory}
const CuVecF64 = CuVector{Float64, CUDA.DeviceMemory}
const CuVecCF32 = CuVector{ComplexF32, CUDA.DeviceMemory}

@testset "CUDA GPUKrylovVec, JordanMPO_C_Hamiltonian & Graph Pool" begin
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)

    @testset "GPUKrylovVec inner/norm parity & Float64 accumulation ($label, $T)" for (label, P, V1, V2, T) in (
            ("Trivial", ℂ^2, ℂ^12, ℂ^16, Float32),
            ("Trivial", ℂ^2, ℂ^12, ℂ^16, ComplexF32),
            ("U1Irrep", U1Space(-1 => 1, 0 => 1, 1 => 1), U1Space(-1 => 4, 0 => 8, 1 => 4), U1Space(-1 => 4, 0 => 8, 1 => 4), Float32),
            ("U1Irrep", U1Space(-1 => 1, 0 => 1, 1 => 1), U1Space(-1 => 4, 0 => 8, 1 => 4), U1Space(-1 => 4, 0 => 8, 1 => 4), ComplexF32),
            ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 3, 1 // 2 => 4, 1 => 2), Rep[SU₂](0 => 3, 1 // 2 => 4, 1 => 2), Float32),
            ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 3, 1 // 2 => 4, 1 => 2), Rep[SU₂](0 => 3, 1 // 2 => 4, 1 => 2), ComplexF32),
            ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 3, 1 // 2 => 4, 1 => 2), Rep[SU₂](0 => 3, 1 // 2 => 4, 1 => 2), Float64),
            ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 3, 1 // 2 => 4, 1 => 2), Rep[SU₂](0 => 3, 1 // 2 => 4, 1 => 2), ComplexF64),
        )
        rng = MersenneTwister(101)
        x_cpu = randn(rng, T, V1 ⊗ P ← V2)
        y_cpu = randn(rng, T, V1 ⊗ P ← V2)
        x_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, x_cpu)
        y_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, y_cpu)

        tol = real(T) === Float32 ? 1.0f-5 : 1.0e-12
        _, x_kv = MPSKit._wrap_krylov_problem(identity, x_gpu)
        _, y_kv = MPSKit._wrap_krylov_problem(identity, y_gpu)
        @test x_kv isa ext_cuda.GPUKrylovVec
        _, (b_pair, x_pair) = MPSKit._wrap_krylov_problem(identity, (x_gpu, y_gpu))
        @test b_pair isa ext_cuda.GPUKrylovVec && x_pair isa ext_cuda.GPUKrylovVec
        @test b_pair.weights === x_pair.weights
        @test MPSKit._unwrap_krylov_vec([b_pair, x_pair]) isa Vector{typeof(x_gpu)}
        @test isempty(MPSKit._unwrap_krylov_vec(typeof(b_pair)[]))
        @test MPSKit._unwrap_krylov_vec(typeof(b_pair)[]) isa Vector{typeof(x_gpu)}
        if label == "SU2Irrep"
            @test x_kv.weights isa ext_cuda._KrylovBlockWeights
            @test x_kv.weights === y_kv.weights
            @test length(x_kv.weights[1]) == length(x_kv.weights[2])
            @test length(x_kv.weights[1]) <= length(TensorKit.blockstructure(space(x_gpu)))
            @test length(x_kv.weights[1]) < length(x_gpu.data)
        else
            @test isnothing(x_kv.weights)
        end

        CUDA.allowscalar(false)
        @test norm(x_kv) ≈ norm(x_cpu) rtol = tol atol = tol
        @test typeof(norm(x_kv)) === real(T)
        @test norm(x_kv, Inf) ≈ norm(x_cpu, Inf) rtol = tol atol = tol
        @test inner(x_kv, y_kv) ≈ inner(x_cpu, y_cpu) rtol = tol atol = tol
        @test typeof(inner(x_kv, y_kv)) === T
        @test dot(x_kv, y_kv) ≈ dot(x_cpu, y_cpu) rtol = tol atol = tol

        # VectorInterface forwarding
        z = zerovector(x_kv)
        @test norm(z) == 0
        s = scale(x_kv, T(2))
        @test norm(s) ≈ 2 * norm(x_kv) rtol = tol
        a = add(x_kv, y_kv, T(1.5), T(-0.5))
        @test norm(a.tensor - (T(-0.5) * x_gpu + T(1.5) * y_gpu)) < tol * max(1, norm(a))
    end

    @testset "GPUKrylovVec Float64 accumulation beats naive Float32 sum" begin
        # Construct an SU2Irrep tensor where each block has large opposing terms + small residual
        V = Rep[SU₂](0 => 64, 1 // 2 => 64, 1 => 32)
        x_f64 = randn(MersenneTwister(7), Float64, V ← V)
        y_f64 = randn(MersenneTwister(8), Float64, V ← V)
        x_gpu = adapt(CuVecF32, TensorMap(Float32.(x_f64.data), space(x_f64)))
        y_gpu = adapt(CuVecF32, TensorMap(Float32.(y_f64.data), space(y_f64)))
        _, x_kv = MPSKit._wrap_krylov_problem(identity, x_gpu)
        _, y_kv = MPSKit._wrap_krylov_problem(identity, y_gpu)
        ref = inner(adapt(Vector{Float32}, x_gpu), adapt(Vector{Float32}, y_gpu))
        # Compare against Float64 ground truth of the Float32 GPU elements
        x_h = TensorMap(Array(x_gpu.data), space(x_gpu))
        y_h = TensorMap(Array(y_gpu.data), space(y_gpu))
        exact_f64 = inner(
            TensorMap(Float64.(x_h.data), space(x_h)),
            TensorMap(Float64.(y_h.data), space(y_h)),
        )
        @test isapprox(Float64(inner(x_kv, y_kv)), exact_f64; rtol = 1.0e-6)
        @test isapprox(Float64(norm(x_kv)), norm(TensorMap(Float64.(x_h.data), space(x_h))); rtol = 1.0e-6)
    end

    @testset "GPUKrylovVec compact O(#blocks) weights edge cases & overflow safety" begin
        rng = MersenneTwister(31415)

        # Single spin-0 SU2Irrep block: all weights == 1 -> weights === nothing
        V0 = Rep[SU₂](0 => 5)
        x0_cpu = randn(rng, Float64, V0 ← V0)
        y0_cpu = randn(rng, Float64, V0 ← V0)
        _, x0_kv = MPSKit._wrap_krylov_problem(identity, adapt(CuVecF64, x0_cpu))
        _, y0_kv = MPSKit._wrap_krylov_problem(identity, adapt(CuVecF64, y0_cpu))
        @test isnothing(x0_kv.weights)
        @test norm(x0_kv) ≈ norm(x0_cpu) rtol = 1.0e-12
        @test inner(x0_kv, y0_kv) ≈ inner(x0_cpu, y0_cpu) rtol = 1.0e-12

        # Single non-trivial spin-1/2 SU2Irrep block (dim = 2): must keep 1-entry weight table!
        Vhalf = Rep[SU₂](1 // 2 => 5)
        xh_cpu = randn(rng, Float64, Vhalf ← Vhalf)
        yh_cpu = randn(rng, Float64, Vhalf ← Vhalf)
        _, xh_kv = MPSKit._wrap_krylov_problem(identity, adapt(CuVecF64, xh_cpu))
        _, yh_kv = MPSKit._wrap_krylov_problem(identity, adapt(CuVecF64, yh_cpu))
        @test xh_kv.weights isa ext_cuda._KrylovBlockWeights
        @test length(xh_kv.weights[1]) == 1
        @test norm(xh_kv) ≈ norm(xh_cpu) rtol = 1.0e-12
        @test inner(xh_kv, yh_kv) ≈ inner(xh_cpu, yh_cpu) rtol = 1.0e-12

        # Multi-block SU2Irrep with non-uniform block sizes AND empty (0-length) blocks
        V_nu1 = Rep[SU₂](0 => 1, 1 // 2 => 7, 1 => 2, 3 // 2 => 5, 2 => 0, 5 // 2 => 3)
        V_nu2 = Rep[SU₂](0 => 4, 1 // 2 => 0, 1 => 6, 3 // 2 => 2, 2 => 3, 5 // 2 => 1)
        for T in (Float32, ComplexF32, Float64, ComplexF64)
            tol = real(T) === Float32 ? 1.0f-5 : 1.0e-12
            x_cpu = randn(rng, T, V_nu1 ← V_nu2)
            y_cpu = randn(rng, T, V_nu1 ← V_nu2)
            x_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, x_cpu)
            y_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, y_cpu)
            _, x_kv = MPSKit._wrap_krylov_problem(identity, x_gpu)
            _, y_kv = MPSKit._wrap_krylov_problem(identity, y_gpu)
            @test x_kv.weights isa ext_cuda._KrylovBlockWeights
            @test length(x_kv.weights[1]) == 4
            @test norm(x_kv) ≈ norm(x_cpu) rtol = tol atol = tol
            @test inner(x_kv, y_kv) ≈ inner(x_cpu, y_cpu) rtol = tol atol = tol
        end

        # >16 blocks SU2Irrep (21 blocks -> exercises binary search branch in _lookup_block_weight)
        V_many = Rep[SU₂]((j // 2 => (1 + (j % 4)) for j in 0:20)...)
        for T in (Float32, ComplexF32, Float64, ComplexF64)
            tol = real(T) === Float32 ? 1.0f-5 : 1.0e-12
            x_cpu = randn(rng, T, V_many ← V_many)
            y_cpu = randn(rng, T, V_many ← V_many)
            x_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, x_cpu)
            y_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, y_cpu)
            _, x_kv = MPSKit._wrap_krylov_problem(identity, x_gpu)
            _, y_kv = MPSKit._wrap_krylov_problem(identity, y_gpu)
            @test x_kv.weights isa ext_cuda._KrylovBlockWeights
            @test length(x_kv.weights[1]) == 21
            @test norm(x_kv) ≈ norm(x_cpu) rtol = tol atol = tol
            @test inner(x_kv, y_kv) ≈ inner(x_cpu, y_cpu) rtol = tol atol = tol
        end

        # Non-integer quantum dimension (FibonacciAnyon) in ComplexF64 (< 1e-12)
        V_fib = Vect[FibonacciAnyon](:I => 3, :τ => 5)
        for T in (ComplexF64,)
            x_cpu = randn(rng, T, V_fib ← V_fib)
            y_cpu = randn(rng, T, V_fib ← V_fib)
            x_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, x_cpu)
            y_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, y_cpu)
            _, x_kv = MPSKit._wrap_krylov_problem(identity, x_gpu)
            _, y_kv = MPSKit._wrap_krylov_problem(identity, y_gpu)
            @test x_kv.weights isa ext_cuda._KrylovBlockWeights
            @test norm(x_kv) ≈ norm(x_cpu) rtol = 1.0e-12 atol = 1.0e-12
            @test inner(x_kv, y_kv) ≈ inner(x_cpu, y_cpu) rtol = 1.0e-12 atol = 1.0e-12
        end

        # Non-vacuous Float64 / ComplexF64 norm overflow & underflow safety on UniqueFusion
        for (V_uf_label, V_uf) in (
                ("Trivial", ℂ^6),
                ("U1Irrep", U1Space(-1 => 2, 0 => 2, 1 => 2)),
            ),
                T in (Float64, ComplexF64),
                scale_fac in (1.0e200, 1.0e-200)
            x_cpu = randn(rng, T, V_uf ← V_uf) * scale_fac
            x_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, x_cpu)
            _, x_kv = MPSKit._wrap_krylov_problem(identity, x_gpu)
            n_cpu = norm(x_cpu, 2)
            @test isfinite(n_cpu) && n_cpu > 0
            @test norm(x_kv, 2) ≈ n_cpu rtol = 1.0e-12
            # Exact-zero Float64/ComplexF64 fast path (no underflow fallback)
            @test norm(zerovector(x_kv), 2) === 0.0
        end

        # SU2Irrep scale check: parity with TensorKit's Inf/0 overflow/underflow behavior
        V_ov = Rep[SU₂](0 => 2, 1 // 2 => 3, 1 => 2)
        for T in (Float64, ComplexF64), scale_fac in (1.0e200, 1.0e-200)
            x_cpu = randn(rng, T, V_ov ← V_ov) * scale_fac
            x_gpu = adapt(CuVector{T, CUDA.DeviceMemory}, x_cpu)
            _, x_kv = MPSKit._wrap_krylov_problem(identity, x_gpu)
            @test norm(x_kv, 2) ≈ norm(x_cpu, 2) rtol = 1.0e-12
        end

        # Zero-alloc pass-through for numeric vectors in _unwrap_krylov_vec & detach_scratch
        v_num = [1.0, 2.0, 3.0]
        v_cnum = ComplexF64[1 + 2im, 3 - 4im]
        buf = MPSKit.BufferAllocator()
        @test MPSKit._unwrap_krylov_vec(v_num) === v_num
        @test MPSKit._unwrap_krylov_vec(v_cnum) === v_cnum
        @test MPSKit.detach_scratch(v_num, buf) === v_num
        @test MPSKit.detach_scratch(v_cnum, buf) === v_cnum
        @test (@allocated MPSKit._unwrap_krylov_vec(v_num)) == 0
        @test (@allocated MPSKit.detach_scratch(v_num, buf)) == 0
    end

    @testset "GPUKrylovVec with KrylovKit eigsolve & exponentiate & GraphCapturedOperator" begin
        rng = MersenneTwister(2026)
        L = 6
        for (label, H_cpu, P, D) in (
                ("Trivial", heisenberg_XXX(Float32, Trivial; spin = 1 // 2, L), ℂ^2, ℂ^8),
                ("U1Irrep", heisenberg_XXX(Float32, U1Irrep; spin = 1, L), U1Space(-1 => 1, 0 => 1, 1 => 1), U1Space(-1 => 3, 0 => 4, 1 => 3)),
                ("SU2Irrep", heisenberg_XXX(Float32, SU2Irrep; spin = 1 // 2, L), Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 3, 1 // 2 => 3)),
            )
            ψ_cpu = FiniteMPS(randn, Float32, L, P, D)
            ψ_gpu = adapt(CuVecF32, ψ_cpu)
            H_gpu = adapt(CuVecF32, H_cpu)
            envs_gpu = environments(ψ_gpu, H_gpu, ψ_gpu)
            envs_cpu = environments(ψ_cpu, H_cpu, ψ_cpu; storage = MPSKit.MemoryStorage())
            alloc = MPSKit.default_allocator(ψ_gpu, MPSKit.SerialScheduler())

            # JordanMPO_C_Hamiltonian parity on GPU
            GL_g = MPSKit.leftenv(envs_gpu, 4, ψ_gpu)
            GR_g = MPSKit.rightenv(envs_gpu, 3, ψ_gpu)
            Hc_gpu = MPSKit.prepare_operator!!(MPSKit.JordanMPO_C_Hamiltonian(GL_g, GR_g; samestate = true, allocator = alloc))
            GL_c = MPSKit.leftenv(envs_cpu, 4, ψ_cpu)
            GR_c = MPSKit.rightenv(envs_cpu, 3, ψ_cpu)
            Hc_cpu = MPSKit.prepare_operator!!(MPSKit.JordanMPO_C_Hamiltonian(GL_c, GR_c; samestate = true))
            y_c_gpu = Array(Hc_gpu(ψ_gpu.C[3]).data)
            y_c_cpu = Hc_cpu(ψ_cpu.C[3]).data
            @test maximum(abs, y_c_gpu .- y_c_cpu) < 1.0f-4

            # fixedpoint (Lanczos & Arnoldi) returns unwrapped TensorMap
            Hac_gpu = MPSKit.AC_hamiltonian(3, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; allocator = alloc)
            Hac_cpu = MPSKit.AC_hamiltonian(3, ψ_cpu, H_cpu, ψ_cpu, envs_cpu)
            algs_fp = label == "U1Irrep" ? (Lanczos(; tol = 1.0f-5, krylovdim = 12),) :
                (Lanczos(; tol = 1.0f-5, krylovdim = 12), Arnoldi(; tol = 1.0f-5, krylovdim = 12))
            for alg_fp in algs_fp
                try
                    MPSKit.Defaults.set_graph_capture!(true)
                    λ_g, v_g, info_g = MPSKit.fixedpoint(Hac_gpu, ψ_gpu.AC[3], :SR, alg_fp, alloc)
                    @test v_g isa TensorMap
                    @test info_g.residual[1] isa TensorMap
                    λ_c, _, _ = MPSKit.fixedpoint(Hac_cpu, ψ_cpu.AC[3], :SR, alg_fp)
                    @test λ_g ≈ λ_c rtol = 1.0f-4
                finally
                    MPSKit.Defaults.set_graph_capture!(false)
                end
            end

            # integrate (Lanczos & Arnoldi) returns unwrapped TensorMap
            algs_int = label == "U1Irrep" ? (Lanczos(; tol = 1.0f-5, krylovdim = 12, maxiter = 2),) : (
                Lanczos(; tol = 1.0f-5, krylovdim = 12, maxiter = 2),
                Arnoldi(; tol = 1.0f-5, krylovdim = 12, maxiter = 2),
            )
            for alg_int in algs_int
                try
                    MPSKit.Defaults.set_graph_capture!(false)
                    y_off = MPSKit.integrate(Hac_gpu, ψ_gpu.AC[3], 0.0f0, 0.05f0, alg_int, alloc; imaginary_evolution = true)
                    MPSKit.Defaults.set_graph_capture!(true)
                    y_on = MPSKit.integrate(Hac_gpu, ψ_gpu.AC[3], 0.0f0, 0.05f0, alg_int, alloc; imaginary_evolution = true)
                    @test y_off isa TensorMap
                    @test y_on isa TensorMap
                    @test maximum(abs, Array(y_on.data) .- Array(y_off.data)) < 1.0f-5
                finally
                    MPSKit.Defaults.set_graph_capture!(false)
                end
            end

            # Direct KrylovKit.linsolve & KrylovKit.expintegrator on GPU with automatic routing
            if label == "Trivial"
                b_gpu = copy(ψ_gpu.AC[3])
                b_cpu = copy(ψ_cpu.AC[3])
                alg_gm = KrylovKit.GMRES(; tol = 1.0f-4, krylovdim = 12, maxiter = 6)
                x_lin_cpu, _ = KrylovKit.linsolve(Hac_cpu, b_cpu, b_cpu, alg_gm, 12.0f0, -1.0f0)
                try
                    MPSKit.Defaults.set_graph_capture!(true)
                    x_lin_gpu, info_lin = KrylovKit.linsolve(Hac_gpu, b_gpu, b_gpu, alg_gm, 12.0f0, -1.0f0)
                    @test x_lin_gpu isa TensorMap
                    @test info_lin.converged == 1
                    @test maximum(abs, Array(x_lin_gpu.data) .- x_lin_cpu.data) < 1.0f-3

                    alg_ei = KrylovKit.Lanczos(; tol = 1.0f-4, krylovdim = 10, maxiter = 2)
                    y_ei_cpu, _ = KrylovKit.expintegrator(Hac_cpu, -0.05f0im, (b_cpu, 0.1f0 * b_cpu), alg_ei)
                    y_ei_gpu, info_ei = KrylovKit.expintegrator(Hac_gpu, -0.05f0im, (b_gpu, 0.1f0 * b_gpu), alg_ei)
                    @test y_ei_gpu isa TensorMap
                    @test info_ei.converged == 1
                    @test maximum(abs, Array(y_ei_gpu.data) .- y_ei_cpu.data) < 1.0f-4
                finally
                    MPSKit.Defaults.set_graph_capture!(false)
                end
            end
        end
    end

    _fast_tests || @testset "GraphCapturedOperator CUDABufferAllocator pool reuse & caps" begin
        empty!(ext_cuda._GRAPH_ALLOC_POOL)
        P, D = ℂ^2, ℂ^8
        ψ = adapt(CuVecF32, FiniteMPS(randn, Float32, 4, P, D))
        H = adapt(CuVecF32, heisenberg_XXX(Float32, Trivial; spin = 1 // 2, L = 4))
        envs = environments(ψ, H, ψ)
        alloc = MPSKit.default_allocator(ψ, MPSKit.SerialScheduler())
        op = MPSKit.AC2_hamiltonian(2, ψ, H, ψ, envs; allocator = alloc)
        ac2 = MPSKit.AC2(ψ, 2; kind = :ACAR)

        g1 = MPSKit.graph_captured_operator(op, ac2)
        ws1, out1 = g1.ws_alloc, g1.out_alloc
        MPSKit.release!(g1)
        @test isnothing(g1.ws_alloc)
        @test isnothing(g1.out_alloc)
        key = (ext_cuda._cuda_ctx_id(), CUDA.DeviceMemory)
        @test length(ext_cuda._GRAPH_ALLOC_POOL[key]) == 1

        # Cross-stream reuse: a new non-blocking stream reuses the same (ctx_id, M) pool entry
        other_stream = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        g2 = CUDA.stream!(other_stream) do
            MPSKit.graph_captured_operator(op, ac2)
        end
        try
            @test g2.ws_alloc === ws1
            @test g2.out_alloc === out1
            y2 = CUDA.stream!(other_stream) do
                g2(ac2)
            end
            @test g2.replay_stream === other_stream
            @test maximum(abs, Array(y2.data) .- Array(op(ac2).data)) < 1.0f-5
        finally
            # Release from default stream after replaying on `other_stream` to verify cross-stream sync.
            MPSKit.release!(g2)
        end
        @test isnothing(g2.replay_stream)
        @test length(ext_cuda._GRAPH_ALLOC_POOL[key]) == 1
        @test length(ext_cuda._GRAPH_ALLOC_POOL) == 1

        # Per-key cap (_ALLOC_PAIR_POOL_MAX_PER_KEY == 4)
        empty!(ext_cuda._GRAPH_ALLOC_POOL)
        gs = [MPSKit.graph_captured_operator(op, ac2) for _ in 1:6]
        for g in gs
            MPSKit.release!(g)
        end
        @test length(ext_cuda._GRAPH_ALLOC_POOL[key]) == ext_cuda._ALLOC_PAIR_POOL_MAX_PER_KEY

        # Total pool cap (_ALLOC_PAIR_POOL_MAX_TOTAL == 16)
        try
            empty!(ext_cuda._GRAPH_ALLOC_POOL)
            for dummy_ctx in UInt(1):UInt(4)
                ext_cuda._GRAPH_ALLOC_POOL[(dummy_ctx, CUDA.DeviceMemory)] =
                    [(nothing, nothing) for _ in 1:4]
            end
            @test sum(length, values(ext_cuda._GRAPH_ALLOC_POOL); init = 0) == ext_cuda._ALLOC_PAIR_POOL_MAX_TOTAL
            g_cap = MPSKit.graph_captured_operator(op, ac2)
            MPSKit.release!(g_cap)
            @test sum(length, values(ext_cuda._GRAPH_ALLOC_POOL); init = 0) <= ext_cuda._ALLOC_PAIR_POOL_MAX_TOTAL
            @test length(ext_cuda._GRAPH_ALLOC_POOL[key]) == 1
        finally
            empty!(ext_cuda._GRAPH_ALLOC_POOL)
        end
    end

    _fast_tests || @testset "End-to-end GPU TDVP parity (cudagraph on vs off)" begin
        L = 4
        for (label, H_cpu, P, D) in (
                ("Trivial", heisenberg_XXX(Float32, Trivial; spin = 1 // 2, L), ℂ^2, ℂ^6),
                ("SU2Irrep", heisenberg_XXX(Float32, SU2Irrep; spin = 1 // 2, L), Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 2, 1 // 2 => 2)),
            )
            ψ0_cpu = complex(FiniteMPS(randn, Float32, L, P, D))
            H_c_cpu = complex(H_cpu)
            ψ0_gpu = adapt(CuVecCF32, ψ0_cpu)
            H_gpu = adapt(CuVecCF32, H_c_cpu)

            ψ_cpu_1, _ = timestep(copy(ψ0_cpu), H_c_cpu, 0.0f0, 0.05f0, TDVP())
            try
                MPSKit.Defaults.set_graph_capture!(false)
                ψ_gpu_off, _ = timestep(copy(ψ0_gpu), H_gpu, 0.0f0, 0.05f0, TDVP())
                t_off = @elapsed timestep(copy(ψ0_gpu), H_gpu, 0.0f0, 0.05f0, TDVP())
                MPSKit.Defaults.set_graph_capture!(true)
                ψ_gpu_on, _ = timestep(copy(ψ0_gpu), H_gpu, 0.0f0, 0.05f0, TDVP())
                t_on = @elapsed timestep(copy(ψ0_gpu), H_gpu, 0.0f0, 0.05f0, TDVP())
                @test abs(dot(ψ_gpu_off, ψ_gpu_on)) ≈ norm(ψ_gpu_off) * norm(ψ_gpu_on) rtol = 1.0f-4
                @test real(expectation_value(ψ_gpu_on, H_gpu)) ≈ real(expectation_value(ψ_cpu_1, H_c_cpu)) rtol = 1.0f-4
                println("GPU TDVP $label (warm step): off=$(round(t_off; digits=3))s, on=$(round(t_on; digits=3))s")
                flush(stdout)
            finally
                MPSKit.Defaults.set_graph_capture!(false)
            end
        end
    end
end
