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

@testset "CUDA GPU QP Excitations, KrylovQPVec & Allocator Pool" begin
    CUDA.allowscalar(false)
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)

    @testset "Zero Ambiguities (VectorInterface, TensorOperations, BlockTensorKit, MPSKitCUDAExt)" begin
        ambs = Test.detect_ambiguities(
            VectorInterface, TensorOperations, TensorKit, MPSKit.BlockTensorKit, MPSKit, ext_cuda
        )
        ext_ambs = [p for p in ambs if any(m -> m.module === ext_cuda, p)]
        @test isempty(ext_ambs)
    end

    @testset "GPUKrylovQPVec & CuQP inner/norm/scale!/add! ($label, $T)" for (label, P, D, R, sec, T) in (
            ("Trivial", ℂ^2, ℂ^8, nothing, Trivial(), Float32),
            ("Trivial", ℂ^2, ℂ^8, nothing, Trivial(), ComplexF32),
            ("U1Irrep", U1Space(0 => 1, 1 => 1), U1Space(0 => 2, 1 => 4, 2 => 4, 3 => 2), U1Space(3 => 1), U1Irrep(0), Float32),
            ("U1Irrep", U1Space(0 => 1, 1 => 1), U1Space(0 => 2, 1 => 4, 2 => 4, 3 => 2), U1Space(3 => 1), U1Irrep(0), ComplexF32),
            ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 2, 1 // 2 => 3, 1 => 2), Rep[SU₂](0 => 1), SU2Irrep(0), Float32),
            ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 2, 1 // 2 => 3, 1 => 2), Rep[SU₂](0 => 1), SU2Irrep(0), Float64),
        )
        L = 6
        ψ_cpu = isnothing(R) ? FiniteMPS(randn, T, L, P, D) : FiniteMPS(randn, T, L, P, D; right = R)
        ϕ1_cpu = LeftGaugedQP(randn, ψ_cpu, ψ_cpu; sector = sec)
        ϕ2_cpu = LeftGaugedQP(randn, ψ_cpu, ψ_cpu; sector = sec)

        CuV = CuVector{T, CUDA.DeviceMemory}
        ψ_gpu = adapt(CuV, ψ_cpu)
        ϕ1_gpu = LeftGaugedQP(ψ_gpu, ψ_gpu, adapt.(CuV, ϕ1_cpu.VLs), adapt.(CuV, ϕ1_cpu.Xs), ϕ1_cpu.momentum)
        ϕ2_gpu = LeftGaugedQP(ψ_gpu, ψ_gpu, adapt.(CuV, ϕ2_cpu.VLs), adapt.(CuV, ϕ2_cpu.Xs), ϕ2_cpu.momentum)

        tol = real(T) === Float32 ? 1.0f-4 : 1.0e-11
        TR = real(float(T))

        # Concrete inference on norm (no Union{Float32, Float64})
        n_direct = @inferred norm(ϕ1_gpu)
        @test n_direct isa TR
        @test n_direct ≈ norm(ϕ1_cpu) rtol = tol atol = tol
        @test inner(ϕ1_gpu, ϕ2_gpu) ≈ inner(ϕ1_cpu, ϕ2_cpu) rtol = tol atol = tol
        @test dot(ϕ1_gpu, ϕ2_gpu) ≈ dot(ϕ1_cpu, ϕ2_cpu) rtol = tol atol = tol

        op_k, x_k = MPSKit._wrap_krylov_problem(identity, ϕ1_gpu)
        _, y_k = MPSKit._wrap_krylov_problem(identity, ϕ2_gpu)
        @test x_k isa ext_cuda.GPUKrylovQPVec
        @test op_k isa ext_cuda.GPUKrylovOperator
        n_wrapped = @inferred norm(x_k)
        @test n_wrapped isa TR
        @test n_wrapped ≈ norm(ϕ1_cpu) rtol = tol atol = tol
        @test inner(x_k, y_k) ≈ inner(ϕ1_cpu, ϕ2_cpu) rtol = tol atol = tol
        @test dot(x_k, y_k) ≈ dot(ϕ1_cpu, ϕ2_cpu) rtol = tol atol = tol
        @test MPSKit._unwrap_krylov_vec([x_k, y_k]) isa Vector{typeof(ϕ1_gpu)}

        # Tuple & Block wrapping
        _, tup_k = MPSKit._wrap_krylov_problem(identity, (ϕ1_gpu, ϕ2_gpu))
        @test tup_k isa Tuple{ext_cuda.GPUKrylovQPVec, ext_cuda.GPUKrylovQPVec}
        _, blk_k = MPSKit._wrap_krylov_problem(identity, KrylovKit.Block([ϕ1_gpu, ϕ2_gpu]))
        @test blk_k isa KrylovKit.Block{<:ext_cuda.GPUKrylovQPVec}

        # Zero DeviceMemory allocs on warm inner, norm, scale!, add!
        scale!(ϕ1_gpu, T(0.5))
        scale!(ϕ1_gpu, T(2.0))
        add!(ϕ1_gpu, ϕ2_gpu, T(0.5), T(1.0))
        add!(ϕ1_gpu, ϕ2_gpu, T(-0.5), T(1.0))
        CUDA.synchronize()
        a0 = CUDA.CUDACore.alloc_stats.alloc_count
        _ = inner(ϕ1_gpu, ϕ2_gpu)
        _ = norm(ϕ1_gpu)
        _ = inner(x_k, y_k)
        _ = norm(x_k)
        scale!(ϕ1_gpu, T(0.5))
        scale!(ϕ1_gpu, T(2.0))
        add!(ϕ1_gpu, ϕ2_gpu, T(0.5), T(1.0))
        add!(ϕ1_gpu, ϕ2_gpu, T(-0.5), T(1.0))
        a1 = CUDA.CUDACore.alloc_stats.alloc_count
        @test a1 - a0 == 0

        # Parity of scale!/add!
        s_gpu = scale(ϕ1_gpu, T(2))
        add!(s_gpu, ϕ2_gpu, T(1.5), T(-0.5))
        ref_add = add(scale(ϕ1_cpu, T(2)), ϕ2_cpu, T(1.5), T(-0.5))
        @test norm(s_gpu) ≈ norm(ref_add) rtol = tol atol = tol
    end

    @testset "Bosonic JordanMPOTensor EffectiveExcitationHamiltonian GPU vs CPU ($label)" for (label, T_gs, T_qp) in (
            ("U1 Float32", Float32, Float32),
            ("U1 ComplexF32", ComplexF32, ComplexF32),
            ("U1 Mixed F32gs+CF32qp", Float32, ComplexF32),
        )
        L = 6
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 2, 1 => 4, 2 => 4, 3 => 2)
        R = U1Space(3 => 1)
        pairs_nnn = [(i, i + 1) for i in 1:(L - 1)] ∪ [(i, i + 2) for i in 1:(L - 2)]
        h2_c = randn(MersenneTwister(123), T_gs, P ⊗ P ← P ⊗ P)
        h2_c = (h2_c + h2_c') / 2
        H_cpu = FiniteMPOHamiltonian(fill(P, L), p => h2_c for p in pairs_nnn)
        ψ_cpu = FiniteMPS(randn, T_gs, L, P, D; right = R)
        envs_cpu = environments(ψ_cpu, H_cpu, ψ_cpu; storage = MPSKit.MemoryStorage())
        ϕ_cpu = LeftGaugedQP(randn, ψ_cpu, ψ_cpu; sector = U1Irrep(0))
        if T_qp !== T_gs
            ϕ_cpu = LeftGaugedQP(
                ϕ_cpu.left_gs, ϕ_cpu.right_gs, ϕ_cpu.VLs,
                [TensorMap(T_qp.(x.data), space(x)) for x in ϕ_cpu.Xs], ϕ_cpu.momentum
            )
        end
        E_cpu = MPSKit.effective_excitation_renormalization_energy(H_cpu, ϕ_cpu, envs_cpu, envs_cpu)
        Heff_cpu = MPSKit.EffectiveExcitationHamiltonian(H_cpu, envs_cpu, envs_cpu, E_cpu; storage = MPSKit.MemoryStorage())
        y_cpu = Heff_cpu(ϕ_cpu)

        CuV_gs = CuVector{T_gs, CUDA.DeviceMemory}
        CuV_qp = CuVector{T_qp, CUDA.DeviceMemory}
        H_gpu = adapt(CuV_gs, H_cpu)
        ψ_gpu = adapt(CuV_gs, ψ_cpu)
        envs_gpu = environments(ψ_gpu, H_gpu, ψ_gpu; storage = MPSKit.MemoryStorage())
        ϕ_gpu = LeftGaugedQP(ψ_gpu, ψ_gpu, adapt.(CuV_gs, ϕ_cpu.VLs), adapt.(CuV_qp, ϕ_cpu.Xs), ϕ_cpu.momentum)
        E_gpu = MPSKit.effective_excitation_renormalization_energy(H_gpu, ϕ_gpu, envs_gpu, envs_gpu)
        Heff_gpu = MPSKit.EffectiveExcitationHamiltonian(H_gpu, envs_gpu, envs_gpu, E_gpu; storage = MPSKit.MemoryStorage())

        y_gpu1 = Heff_gpu(ϕ_gpu; scheduler = MPSKit.DynamicScheduler())
        y_gpu2 = Heff_gpu(ϕ_gpu; scheduler = MPSKit.DynamicScheduler())
        CUDA.synchronize()

        max_err = maximum(1:L) do i
            maximum(abs, Array(y_gpu2.Xs[i].data) .- y_cpu.Xs[i].data)
        end
        rel_err = max_err / max(1.0f-6, maximum(norm, y_cpu.Xs))
        @test rel_err < 1.0f-3
        @test isnothing(Heff_gpu.scratch.halves)
        @test isnothing(Heff_gpu.scratch.sites)

        CUDA.synchronize()
        st0 = CUDA.CUDACore.alloc_stats
        a0, f0 = st0.alloc_count, st0.free_count
        _ = Heff_gpu(ϕ_gpu; scheduler = MPSKit.DynamicScheduler())
        CUDA.synchronize()
        st1 = CUDA.CUDACore.alloc_stats
        @test (st1.alloc_count - a0) - (st1.free_count - f0) <= L
        MPSKit.release!(Heff_gpu)
    end

    @testset "Exception-safe pool release & standalone reclaim_gpu_caches!" begin
        ext_cuda.reclaim_gpu_caches!()
        @test isempty(ext_cuda._EXCI_ALLOC_POOL)
        @test isempty(ext_cuda._GRAPH_ALLOC_POOL)

        # Standalone minimal FiniteQP on GPU to populate `_EXCI_ALLOC_POOL` and test exception safety
        P = ℂ^2
        D = ℂ^4
        h2 = randn(MersenneTwister(7), Float32, P ⊗ P ← P ⊗ P)
        h2 = (h2 + h2') / 2
        CuV = CuVector{Float32, CUDA.DeviceMemory}
        H_gpu = adapt(CuV, FiniteMPOHamiltonian(fill(P, 4), (i, i + 1) => h2 for i in 1:3))
        ψ_gpu = adapt(CuV, FiniteMPS(randn, Float32, 4, P, D))
        envs_gpu = environments(ψ_gpu, H_gpu, ψ_gpu; storage = MPSKit.MemoryStorage())
        ϕ_cpu = LeftGaugedQP(randn, adapt(Array, ψ_gpu), adapt(Array, ψ_gpu))
        ϕ_gpu = LeftGaugedQP(ψ_gpu, ψ_gpu, adapt.(CuV, ϕ_cpu.VLs), adapt.(CuV, ϕ_cpu.Xs), ϕ_cpu.momentum)
        E_gpu = MPSKit.effective_excitation_renormalization_energy(H_gpu, ϕ_gpu, envs_gpu, envs_gpu)
        Heff_ok = MPSKit.EffectiveExcitationHamiltonian(H_gpu, envs_gpu, envs_gpu, E_gpu; storage = MPSKit.MemoryStorage())
        _ = Heff_ok(ϕ_gpu; scheduler = MPSKit.DynamicScheduler())
        MPSKit.release!(Heff_ok)

        ctx = ext_cuda._cuda_ctx()
        ctx_id = ext_cuda._gemm_ctx_id(ctx)
        pool_key = (ctx_id, CUDA.DeviceMemory)
        @test haskey(ext_cuda._EXCI_ALLOC_POOL, pool_key)
        n_before = length(ext_cuda._EXCI_ALLOC_POOL[pool_key])

        # Exception inside `leftenv` after `_acquire_excitation_allocators!` must still return the pooled pair
        Heff_bad = MPSKit.EffectiveExcitationHamiltonian(H_gpu, nothing, nothing, E_gpu; storage = MPSKit.MemoryStorage())
        @test_throws Exception Heff_bad(ϕ_gpu; scheduler = MPSKit.DynamicScheduler())
        @test length(ext_cuda._EXCI_ALLOC_POOL[pool_key]) == n_before

        ga1, ga2 = ext_cuda._checkout_graph_allocators(ctx_id, CUDA.DeviceMemory)
        ext_cuda._checkin_graph_allocators!(ctx, ctx_id, CUDA.DeviceMemory, ga1, ga2)
        @test !isempty(ext_cuda._GRAPH_ALLOC_POOL)
        @test !isempty(ext_cuda._EXCI_ALLOC_POOL)
        ext_cuda.reclaim_gpu_caches!()
        @test isempty(ext_cuda._EXCI_ALLOC_POOL)
        @test isempty(ext_cuda._GRAPH_ALLOC_POOL)
    end
end
