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

    _fast_tests || @testset "Repeated excitation matvec VRAM pool growth without forced GC (FiniteQP + InfiniteQP)" begin
        # 1. FiniteQP + FiniteMPOHamiltonian (MemoryStorage & HostEnvStorage)
        L = 8
        P = ℂ^2
        D = ℂ^8
        h2 = randn(MersenneTwister(17), Float32, P ⊗ P ← P ⊗ P)
        h2 = (h2 + h2') / 2.0f0
        CuV = CuVector{Float32, CUDA.DeviceMemory}
        H_fin = adapt(CuV, FiniteMPOHamiltonian(fill(P, L), (i, i + 1) => h2 for i in 1:(L - 1)))
        ψ_fin = adapt(CuV, FiniteMPS(randn, Float32, L, P, D))
        ϕ_fin_cpu = LeftGaugedQP(randn, adapt(Array, ψ_fin), adapt(Array, ψ_fin))
        ϕ_fin = LeftGaugedQP(ψ_fin, ψ_fin, adapt.(CuV, ϕ_fin_cpu.VLs), adapt.(CuV, ϕ_fin_cpu.Xs), ϕ_fin_cpu.momentum)

        function _check_matvec_parity(y_gpu, y_ref_cpu; rtol = 1.0f-3, atol = 1.0f-5)
            max_err = maximum(eachindex(y_ref_cpu)) do i
                maximum(abs, Array(y_gpu.Xs[i].data) .- y_ref_cpu[i])
            end
            scale_ref = max(1.0f-6, maximum(norm, y_ref_cpu))
            @test max_err / scale_ref < rtol || max_err < atol
            return nothing
        end

        for (sname, storage) in (("MemoryStorage", MPSKit.MemoryStorage()), ("HostEnvStorage", MPSKit.HostEnvStorage(; disk = false)))
            envs_fin = environments(ψ_fin, H_fin, ψ_fin; storage)
            E_fin = MPSKit.effective_excitation_renormalization_energy(H_fin, ϕ_fin, envs_fin, envs_fin)
            Heff_fin = MPSKit.EffectiveExcitationHamiltonian(H_fin, envs_fin, envs_fin, E_fin; storage)
            # Warmup 2 matvecs and capture reference before freeing.
            # Use `_free_temp_qp_xs!` (not per-site `_free_temp_gpu_tensor!`) because `similar(ϕ)`
            # packs all `Xs` into one contiguous `CuVector` whose per-site tensors are derived views.
            y_w = Heff_fin(ϕ_fin; scheduler = MPSKit.SerialScheduler())
            MPSKit._free_temp_qp_xs!(y_w)
            y_w = Heff_fin(ϕ_fin; scheduler = MPSKit.SerialScheduler())
            y_ref_fin = [Array(x.data) for x in y_w.Xs]
            MPSKit._free_temp_qp_xs!(y_w)
            CUDA.synchronize()
            u0 = Int(CUDA.used_memory())
            st0 = CUDA.CUDACore.alloc_stats
            a0, f0 = st0.alloc_count, st0.free_count
            n_iters = 10
            for _ in 1:n_iters
                y_it = Heff_fin(ϕ_fin; scheduler = MPSKit.SerialScheduler())
                _check_matvec_parity(y_it, y_ref_fin)
                MPSKit._free_temp_qp_xs!(y_it)
            end
            CUDA.synchronize()
            u1 = Int(CUDA.used_memory())
            st1 = CUDA.CUDACore.alloc_stats
            net_allocs = (st1.alloc_count - a0) - (st1.free_count - f0)
            mem_growth = u1 - u0
            @info "FiniteQP $sname repeated matvec ($n_iters iters)" mem_growth net_allocs
            # Allow small bounded variance, must NOT grow linearly with n_iters * L
            @test net_allocs <= 4
            @test mem_growth <= 64 * 1024
            MPSKit.release!(Heff_fin)
        end

        # 2. InfiniteQP + InfiniteMPOHamiltonian (exercises _left_sweep, compute_rightenvs!, exci_transfer_system)
        # Use ComplexF32 for H and ψ so cuTENSOR never sees mixed (Float32, ComplexF32, ComplexF32) contractions.
        CuVc = CuVector{ComplexF32, CUDA.DeviceMemory}
        h2c = randn(MersenneTwister(19), ComplexF32, P ⊗ P ← P ⊗ P)
        h2c = (h2c + h2c') / 2.0f0
        H_inf_cpu = InfiniteMPOHamiltonian([P, P], (1, 2) => h2c, (2, 3) => h2c)
        ψ_inf_cpu = InfiniteMPS(randn, ComplexF32, [P, P], [ℂ^4, ℂ^4]; tol = 1.0f-4)
        H_inf = adapt(CuVc, H_inf_cpu)
        ψ_inf = adapt(CuVc, ψ_inf_cpu)
        ϕ_inf_cpu = LeftGaugedQP(randn, ψ_inf_cpu, ψ_inf_cpu; momentum = Float32(pi / 2))
        ϕ_inf = LeftGaugedQP(ψ_inf, ψ_inf, adapt.(CuVc, ϕ_inf_cpu.VLs), adapt.(CuVc, ϕ_inf_cpu.Xs), ϕ_inf_cpu.momentum)
        env_kw = (; tol = 1.0f-3, maxiter = 15)
        alg_env = MPSKit.Defaults.alg_environments(; env_kw...)

        for (sname, storage) in (("MemoryStorage", MPSKit.MemoryStorage()), ("HostEnvStorage", MPSKit.HostEnvStorage(; disk = false)))
            envs_inf = environments(ψ_inf, H_inf, ψ_inf; storage, env_kw...)
            E_inf = MPSKit.effective_excitation_renormalization_energy(H_inf, ϕ_inf, envs_inf, envs_inf)
            Heff_inf = MPSKit.EffectiveExcitationHamiltonian(H_inf, envs_inf, envs_inf, E_inf; storage)
            # Warmup 2 matvecs and capture reference before freeing
            y_w = Heff_inf(ϕ_inf, alg_env; scheduler = MPSKit.SerialScheduler())
            MPSKit._free_temp_qp_xs!(y_w)
            y_w = Heff_inf(ϕ_inf, alg_env; scheduler = MPSKit.SerialScheduler())
            y_ref_inf = [Array(x.data) for x in y_w.Xs]
            MPSKit._free_temp_qp_xs!(y_w)
            CUDA.synchronize()
            u0 = Int(CUDA.used_memory())
            st0 = CUDA.CUDACore.alloc_stats
            a0, f0 = st0.alloc_count, st0.free_count
            n_iters = 6
            for _ in 1:n_iters
                y_it = Heff_inf(ϕ_inf, alg_env; scheduler = MPSKit.SerialScheduler())
                _check_matvec_parity(y_it, y_ref_inf)
                MPSKit._free_temp_qp_xs!(y_it)
            end
            CUDA.synchronize()
            u1 = Int(CUDA.used_memory())
            st1 = CUDA.CUDACore.alloc_stats
            net_allocs = (st1.alloc_count - a0) - (st1.free_count - f0)
            mem_growth = u1 - u0
            @info "InfiniteQP Ham $sname repeated matvec ($n_iters iters)" mem_growth net_allocs
            @test net_allocs <= 8
            @test mem_growth <= 128 * 1024
            MPSKit.release!(Heff_inf)
        end

        # 2b. InfiniteQP + InfiniteMPOHamiltonian with L = 3 on HostEnvStorage (2-slot cache eviction path)
        H_inf3_cpu = InfiniteMPOHamiltonian([P, P, P], (1, 2) => h2c, (2, 3) => h2c, (3, 4) => h2c)
        ψ_inf3_cpu = InfiniteMPS(randn, ComplexF32, [P, P, P], [ℂ^4, ℂ^4, ℂ^4]; tol = 1.0f-4)
        H_inf3 = adapt(CuVc, H_inf3_cpu)
        ψ_inf3 = adapt(CuVc, ψ_inf3_cpu)
        ϕ_inf3_cpu = LeftGaugedQP(randn, ψ_inf3_cpu, ψ_inf3_cpu; momentum = Float32(pi / 3))
        ϕ_inf3 = LeftGaugedQP(ψ_inf3, ψ_inf3, adapt.(CuVc, ϕ_inf3_cpu.VLs), adapt.(CuVc, ϕ_inf3_cpu.Xs), ϕ_inf3_cpu.momentum)
        storage_h3 = MPSKit.HostEnvStorage(; disk = false)
        envs_inf3_mem = environments(ψ_inf3, H_inf3, ψ_inf3; storage = MPSKit.MemoryStorage(), env_kw...)
        E_inf3 = MPSKit.effective_excitation_renormalization_energy(H_inf3, ϕ_inf3, envs_inf3_mem, envs_inf3_mem)
        Heff_inf3_mem = MPSKit.EffectiveExcitationHamiltonian(H_inf3, envs_inf3_mem, envs_inf3_mem, E_inf3; storage = MPSKit.MemoryStorage())
        y_ref3_t = Heff_inf3_mem(ϕ_inf3, alg_env; scheduler = MPSKit.SerialScheduler())
        y_ref3 = [Array(x.data) for x in y_ref3_t.Xs]
        MPSKit._free_temp_qp_xs!(y_ref3_t)
        MPSKit.release!(Heff_inf3_mem)
        envs_inf3 = environments(ψ_inf3, H_inf3, ψ_inf3; storage = storage_h3, env_kw...)
        Heff_inf3 = MPSKit.EffectiveExcitationHamiltonian(H_inf3, envs_inf3, envs_inf3, E_inf3; storage = storage_h3)
        for _ in 1:4
            y_it = Heff_inf3(ϕ_inf3, alg_env; scheduler = MPSKit.SerialScheduler())
            _check_matvec_parity(y_it, y_ref3; rtol = 1.0f-2, atol = 1.0f-4)
            MPSKit._free_temp_qp_xs!(y_it)
        end
        MPSKit.release!(Heff_inf3)

        # 2c. len == 1 InfiniteMPOHamiltonian (cur aliases found[j] and must not be freed)
        H_inf1_cpu = InfiniteMPOHamiltonian([P], (1, 2) => h2c)
        ψ_inf1_cpu = InfiniteMPS(randn, ComplexF32, [P], [ℂ^4]; tol = 1.0f-4)
        H_inf1 = adapt(CuVc, H_inf1_cpu)
        ψ_inf1 = adapt(CuVc, ψ_inf1_cpu)
        ϕ_inf1_cpu = LeftGaugedQP(randn, ψ_inf1_cpu, ψ_inf1_cpu; momentum = Float32(pi / 2))
        ϕ_inf1 = LeftGaugedQP(ψ_inf1, ψ_inf1, adapt.(CuVc, ϕ_inf1_cpu.VLs), adapt.(CuVc, ϕ_inf1_cpu.Xs), ϕ_inf1_cpu.momentum)
        envs_inf1 = environments(ψ_inf1, H_inf1, ψ_inf1; storage = MPSKit.MemoryStorage(), env_kw...)
        E_inf1 = MPSKit.effective_excitation_renormalization_energy(H_inf1, ϕ_inf1, envs_inf1, envs_inf1)
        Heff_inf1 = MPSKit.EffectiveExcitationHamiltonian(H_inf1, envs_inf1, envs_inf1, E_inf1; storage = MPSKit.MemoryStorage())
        y1_w = Heff_inf1(ϕ_inf1, alg_env; scheduler = MPSKit.SerialScheduler())
        y1_ref = [Array(x.data) for x in y1_w.Xs]
        MPSKit._free_temp_qp_xs!(y1_w)
        @test all(x -> all(isfinite, x), y1_ref)
        y1_it = Heff_inf1(ϕ_inf1, alg_env; scheduler = MPSKit.SerialScheduler())
        _check_matvec_parity(y1_it, y1_ref)
        MPSKit._free_temp_qp_xs!(y1_it)
        MPSKit.release!(Heff_inf1)

        # 2d. 0-iteration linsolve case (tol = 1.0f0 / zero RHS) must not free returned sol
        alg_zero_iter = MPSKit.Defaults.alg_environments(; tol = 1.0f0, maxiter = 15)
        Heff_inf1_zero = MPSKit.EffectiveExcitationHamiltonian(H_inf1, envs_inf1, envs_inf1, E_inf1; storage = MPSKit.MemoryStorage())
        y_z_out = Heff_inf1_zero(ϕ_inf1, alg_zero_iter; scheduler = MPSKit.SerialScheduler())
        @test all(x -> all(isfinite, Array(x.data)), y_z_out.Xs)
        MPSKit._free_temp_qp_xs!(y_z_out)
        MPSKit.release!(Heff_inf1_zero)

        # 3. InfiniteQP + InfiniteMPO (exercises MPO _left_sweep & compute_rightenvs! on MemoryStorage & HostEnvStorage)
        O_sv = sixvertex()
        O_inf_cpu = repeat(InfiniteMPO([TensorMap(ComplexF32.(O_sv[1].data), space(O_sv[1]))]), 2)
        ψ_mpo_cpu = InfiniteMPS(randn, ComplexF32, [ℂ^2, ℂ^2], [ℂ^4, ℂ^4]; tol = 1.0f-4)
        O_inf = adapt(CuVc, O_inf_cpu)
        ψ_mpo = adapt(CuVc, ψ_mpo_cpu)
        ϕ_mpo_cpu = LeftGaugedQP(randn, ψ_mpo_cpu, ψ_mpo_cpu; momentum = Float32(pi / 2))
        ϕ_mpo = LeftGaugedQP(ψ_mpo, ψ_mpo, adapt.(CuVc, ϕ_mpo_cpu.VLs), adapt.(CuVc, ϕ_mpo_cpu.Xs), ϕ_mpo_cpu.momentum)
        for (sname, storage) in (("MemoryStorage", MPSKit.MemoryStorage()), ("HostEnvStorage", MPSKit.HostEnvStorage(; disk = false)))
            envs_mpo = environments(ψ_mpo, O_inf, ψ_mpo; storage, env_kw...)
            E_mpo = MPSKit.effective_excitation_renormalization_energy(O_inf, ϕ_mpo, envs_mpo, envs_mpo)
            Heff_mpo = MPSKit.EffectiveExcitationHamiltonian(O_inf, envs_mpo, envs_mpo, E_mpo; storage)
            # Warmup & reference
            y_w = Heff_mpo(ϕ_mpo, alg_env; scheduler = MPSKit.SerialScheduler())
            MPSKit._free_temp_qp_xs!(y_w)
            y_w = Heff_mpo(ϕ_mpo, alg_env; scheduler = MPSKit.SerialScheduler())
            y_ref_mpo = [Array(x.data) for x in y_w.Xs]
            MPSKit._free_temp_qp_xs!(y_w)
            # Also exercise 0-iteration MPO linsolve path
            y_mz = Heff_mpo(ϕ_mpo, alg_zero_iter; scheduler = MPSKit.SerialScheduler())
            @test all(x -> all(isfinite, Array(x.data)), y_mz.Xs)
            MPSKit._free_temp_qp_xs!(y_mz)
            CUDA.synchronize()
            u0_m = Int(CUDA.used_memory())
            st0_m = CUDA.CUDACore.alloc_stats
            a0_m, f0_m = st0_m.alloc_count, st0_m.free_count
            n_mpo = 6
            for _ in 1:n_mpo
                y_it = Heff_mpo(ϕ_mpo, alg_env; scheduler = MPSKit.SerialScheduler())
                _check_matvec_parity(y_it, y_ref_mpo)
                MPSKit._free_temp_qp_xs!(y_it)
            end
            CUDA.synchronize()
            u1_m = Int(CUDA.used_memory())
            st1_m = CUDA.CUDACore.alloc_stats
            net_m = (st1_m.alloc_count - a0_m) - (st1_m.free_count - f0_m)
            mem_m = u1_m - u0_m
            @info "InfiniteQP MPO $sname repeated matvec ($n_mpo iters)" mem_m net_m
            @test net_m <= 8
            @test mem_m <= 128 * 1024
            MPSKit.release!(Heff_mpo)
        end
        ext_cuda.reclaim_gpu_caches!()
    end
end
