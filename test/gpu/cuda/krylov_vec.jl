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
        if label == "SU2Irrep"
            @test x_kv.weights isa CuVecF32
            @test x_kv.weights === y_kv.weights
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
        end
    end

    @testset "GraphCapturedOperator CUDABufferAllocator pool reuse" begin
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
        key = (ext_cuda._cuda_ctx_id(), ext_cuda._cuda_stream_id(), CUDA.DeviceMemory)
        @test length(ext_cuda._GRAPH_ALLOC_POOL[key]) == 1

        g2 = MPSKit.graph_captured_operator(op, ac2)
        try
            @test g2.ws_alloc === ws1
            @test g2.out_alloc === out1
            @test maximum(abs, Array(g2(ac2).data) .- Array(op(ac2).data)) < 1.0f-5
        finally
            MPSKit.release!(g2)
        end
        @test length(ext_cuda._GRAPH_ALLOC_POOL[key]) == 1
    end

    @testset "End-to-end GPU TDVP parity (cudagraph on vs off)" begin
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
