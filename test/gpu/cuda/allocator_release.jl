using Test, TestExtras
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using TensorKit
using TensorOperations
using KrylovKit
using MPSKit
using MPSKit: default_allocator, SerialScheduler, DynamicScheduler,
    BufferAllocator, DefaultAllocator, HostEnvStorage, MemoryStorage

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const _CuVecF32_AR = CuVector{Float32, CUDA.DeviceMemory}
const _CuVecCF32_AR = CuVector{ComplexF32, CUDA.DeviceMemory}

struct _SpyScratchOp{M} <: MPSKit.DerivativeOperator
    mat::M
    scratch_calls::Base.RefValue{Int}
end
(_SpyScratchOp(mat)) = _SpyScratchOp(mat, Ref(0))
(op::_SpyScratchOp)(x) = op.mat * x
MPSKit.VectorInterface.scalartype(::Type{_SpyScratchOp{M}}) where {M} =
    MPSKit.VectorInterface.scalartype(M)
MPSKit._supports_scratch_output(::Type{<:_SpyScratchOp}) = true
function MPSKit.apply_into_scratch(op::_SpyScratchOp, x, alloc)
    op.scratch_calls[] += 1
    return op.mat * x
end

@testset "CUDA allocator & VRAM fixes (M1–M5)" begin
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)

    @testset "M2: unconditional CUDAAllocator for CuArray across all schedulers" begin
        expected = TensorOperations.CUDAAllocator{
            CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory,
        }
        @test default_allocator(_CuVecF32_AR, SerialScheduler()) isa expected
        @test default_allocator(_CuVecF32_AR, DynamicScheduler()) isa expected
        @test default_allocator(_CuVecCF32_AR, SerialScheduler()) isa expected
        @test default_allocator(_CuVecCF32_AR, DynamicScheduler()) isa expected
        @test default_allocator(CuMatrix{Float32, CUDA.DeviceMemory}, SerialScheduler()) isa expected
        @test default_allocator(CuMatrix{Float32, CUDA.DeviceMemory}, DynamicScheduler()) isa expected

        ψ_cpu = FiniteMPS(randn, ComplexF32, 4, ℂ^2, ℂ^4)
        ψ_gpu = adapt(_CuVecCF32_AR, ψ_cpu)
        @test @testinferred(default_allocator(ψ_gpu, SerialScheduler())) isa expected
        @test @testinferred(default_allocator(ψ_gpu, DynamicScheduler())) isa expected

        # ProductTransferMatrix routes through _apply_buffered with CUDAAllocator
        ψ_inf = adapt(_CuVecCF32_AR, InfiniteMPS(randn, ComplexF32, [ℂ^2, ℂ^2], [ℂ^4, ℂ^4]))
        alloc = default_allocator(ψ_inf, SerialScheduler())
        @test !(alloc isa DefaultAllocator)
        tm = MPSKit.TransferMatrix(ψ_inf.AL, ψ_inf.AL; allocator = alloc)
        @test tm isa MPSKit.ProductTransferMatrix
        @test length(tm.tms) == 2
        @test all(t -> t.allocator === alloc, tm.tms)
        x = copy(ψ_inf.C[1])
        y_buf = tm(x)
        y_ref = foldr((a, b) -> a(b), tm.tms; init = x)
        @test maximum(abs, Array(y_buf.data) .- Array(y_ref.data)) < 1.0f-5

        # GraphCapturedOperator still uses dedicated CUDABufferAllocator (never CUDAAllocator)
        H_f = adapt(_CuVecCF32_AR, heisenberg_XXX(ComplexF32, Trivial; spin = 1 // 2, L = 4))
        envs_f = environments(ψ_gpu, H_f, ψ_gpu)
        op_ac = MPSKit.AC_hamiltonian(2, ψ_gpu, H_f, ψ_gpu, envs_f; allocator = alloc)
        g = MPSKit.graph_captured_operator(op_ac, ψ_gpu.AC[2])
        try
            @test g.ws_alloc isa BufferAllocator
            @test g.out_alloc isa BufferAllocator
            @test g.active[]
            y_g = g(ψ_gpu.AC[2])
            y_op = op_ac(ψ_gpu.AC[2])
            @test maximum(abs, Array(y_g.data) .- Array(y_op.data)) < 1.0f-4
        finally
            MPSKit.release!(g)
        end
    end

    @testset "M1: release device buffer allocators on InfiniteEnvironments & FiniteEnvironments" begin
        _is_empty_shell(a) = !(a isa BufferAllocator) || (isempty(a.buffer) && a.max_offset == 0)

        # InfiniteEnvironments: recalculate! releases explicit CUDABufferAllocators and retains empty shells (B4)
        ψ_inf = adapt(_CuVecCF32_AR, InfiniteMPS(randn, ComplexF32, [ℂ^2], [ℂ^4]))
        H_inf = adapt(_CuVecCF32_AR, heisenberg_XXX(ComplexF32, Trivial; spin = 1 // 2))
        envs_inf = environments(ψ_inf, H_inf, ψ_inf; storage = MemoryStorage())
        @test !isnothing(envs_inf.scratch.halves)
        @test all(_is_empty_shell, envs_inf.scratch.halves)

        bufL = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        bufR = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        envs_inf.scratch.halves = (bufL, bufR)
        alg_env = MPSKit.Defaults.alg_environments(ComplexF32; tol = 1.0f-5, krylovdim = 8)
        MPSKit.recalculate!(envs_inf, ψ_inf, H_inf, ψ_inf, alg_env)
        @test !isnothing(envs_inf.scratch.halves)
        @test all(_is_empty_shell, envs_inf.scratch.halves)
        @test isempty(bufL.buffer) && bufL.max_offset == 0
        @test isempty(bufR.buffer) && bufR.max_offset == 0

        # FiniteEnvironments: internal halves retain empty shells (B4), backing buffers released; user-supplied allocator never released
        ψ_fin = adapt(_CuVecCF32_AR, FiniteMPS(randn, ComplexF32, 4, ℂ^2, ℂ^4))
        H_fin = adapt(_CuVecCF32_AR, heisenberg_XXX(ComplexF32, Trivial; spin = 1 // 2, L = 4))
        envs_fin = environments(ψ_fin, H_fin, ψ_fin; storage = MemoryStorage())
        fbufL = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        fbufR = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        envs_fin.scratch.halves = (fbufL, fbufR)
        MPSKit.leftenv(envs_fin, 3, ψ_fin)
        @test !isnothing(envs_fin.scratch.halves)
        @test all(_is_empty_shell, envs_fin.scratch.halves)
        @test isempty(fbufL.buffer) && fbufL.max_offset == 0
        envs_fin.scratch.halves = (fbufL, fbufR)
        MPSKit.rightenv(envs_fin, 2, ψ_fin)
        @test !isnothing(envs_fin.scratch.halves)
        @test all(_is_empty_shell, envs_fin.scratch.halves)
        @test isempty(fbufR.buffer) && fbufR.max_offset == 0

        # User-supplied allocator is NOT released
        user_buf = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        try
            resize!(user_buf, 1024)
            MPSKit.poison!(envs_fin, 2)
            MPSKit.leftenv(envs_fin, 4, ψ_fin; allocator = user_buf)
            @test !isempty(user_buf.buffer)
            MPSKit.poison!(envs_fin, 3)
            MPSKit.rightenv(envs_fin, 1, ψ_fin; allocator = user_buf)
            @test !isempty(user_buf.buffer)
        finally
            MPSKit._release_allocator!(user_buf)
        end
    end

    @testset "M3: ScratchOutputOperator only for Lanczos + OrthonormalBasisSpec" begin
        rng = MersenneTwister(42)
        m_cpu = randn(rng, ComplexF32, ℂ^4 ← ℂ^4)
        m_cpu = (m_cpu + m_cpu') / 2.0f0 + 3.0f0 * id(ℂ^4)
        op = _SpyScratchOp(adapt(_CuVecCF32_AR, m_cpu))
        x0 = adapt(_CuVecCF32_AR, randn(rng, ComplexF32, ℂ^4 ← ℂ^4))
        buf = BufferAllocator()

        # Lanczos + OrthonormalBasisSpec -> uses ScratchOutputOperator
        op.scratch_calls[] = 0
        alg_lan = KrylovKit.Lanczos(; tol = 1.0f-5, krylovdim = 8, maxiter = 3)
        @test alg_lan.basis isa KrylovKit.OrthonormalBasisSpec
        MPSKit._run_krylov_direct(op, x0, alg_lan, buf) do o, x
            KrylovKit.eigsolve(o, x, 1, :SR, alg_lan)
        end
        @test op.scratch_calls[] > 0

        # Arnoldi -> skips ScratchOutputOperator
        op.scratch_calls[] = 0
        alg_arn = KrylovKit.Arnoldi(; tol = 1.0f-5, krylovdim = 8, maxiter = 3)
        MPSKit._run_krylov_direct(op, x0, alg_arn, buf) do o, x
            KrylovKit.eigsolve(o, x, 1, :SR, alg_arn)
        end
        @test op.scratch_calls[] == 0

        # GMRES -> skips ScratchOutputOperator
        op.scratch_calls[] = 0
        alg_gm = KrylovKit.GMRES(; tol = 1.0f-5, krylovdim = 8, maxiter = 3)
        MPSKit._run_krylov_direct(op, (x0, x0), alg_gm, buf) do o, (b, x)
            KrylovKit.linsolve(o, b, x, alg_gm, 1.0f0, -0.1f0)
        end
        @test op.scratch_calls[] == 0

        # Lanczos + HostStagedBasisSpec -> skips ScratchOutputOperator
        op.scratch_calls[] = 0
        alg_lan_hs = KrylovKit.Lanczos(;
            tol = 1.0f-5, krylovdim = 8, maxiter = 3,
            basis = MPSKit.HostStagedBasisSpec(; threshold = 0),
        )
        MPSKit._run_krylov_direct(op, x0, alg_lan_hs, buf) do o, x
            KrylovKit.eigsolve(o, x, 1, :SR, alg_lan_hs)
        end
        @test op.scratch_calls[] == 0
    end

    _fast_tests || @testset "M4 & M5: identity-level buffer defense & HostEnvStorage half cache clear" begin
        ψ_inf = adapt(_CuVecCF32_AR, InfiniteMPS(randn, ComplexF32, [ℂ^2], [ℂ^4]))
        H_inf = adapt(_CuVecCF32_AR, heisenberg_XXX(ComplexF32, Trivial; spin = 1 // 2))
        alg_env = MPSKit.Defaults.alg_environments(ComplexF32; tol = 1.0f-5, krylovdim = 8)

        envs_mem = environments(ψ_inf, H_inf, ψ_inf, alg_env; storage = MemoryStorage())
        e_mem = expectation_value(ψ_inf, H_inf, envs_mem)

        # M5: HostEnvStorage clears dev caches on GLs/GRs and matches MemoryStorage energy
        envs_host = environments(ψ_inf, H_inf, ψ_inf, alg_env; storage = HostEnvStorage())
        host_ids = Set(
            objectid(MPSKit._slot_container_key(c)) for
                (c, _) in MPSKit.tensor_slots(envs_host.GLs, envs_host.GRs)
        )
        @test !any(k -> k[2] in host_ids, keys(ext_cuda._HOST_ENV_DEV_CACHES))
        e_host = expectation_value(ψ_inf, H_inf, envs_host)
        @test isapprox(e_host, e_mem; rtol = 1.0f-4)

        # M5 (direct callers): compute_leftenvs! and compute_rightenvs! clear dev caches themselves
        alg_direct = MPSKit.resolve_environment_solver(alg_env, ψ_inf, H_inf, ψ_inf; storage = HostEnvStorage())
        MPSKit.compute_leftenvs!(envs_host, ψ_inf, H_inf, ψ_inf, alg_direct)
        left_ids = Set(objectid(MPSKit._slot_container_key(c)) for (c, _) in MPSKit.tensor_slots(envs_host.GLs))
        @test !any(k -> k[2] in left_ids, keys(ext_cuda._HOST_ENV_DEV_CACHES))
        MPSKit.compute_rightenvs!(envs_host, ψ_inf, H_inf, ψ_inf, alg_direct)
        right_ids = Set(objectid(MPSKit._slot_container_key(c)) for (c, _) in MPSKit.tensor_slots(envs_host.GRs))
        @test !any(k -> k[2] in right_ids, keys(ext_cuda._HOST_ENV_DEV_CACHES))

        # M4: passing CUDABufferAllocator directly still produces identical energies
        buf_id = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        try
            envs_buf = MPSKit.InfiniteEnvironments(
                MPSKit.initialize_environments(ψ_inf, H_inf, ψ_inf; storage = MemoryStorage())...,
                MemoryStorage(),
            )
            alg_mem = MPSKit.resolve_environment_solver(alg_env, ψ_inf, H_inf, ψ_inf; storage = MemoryStorage())
            MPSKit.compute_leftenvs!(envs_buf, ψ_inf, H_inf, ψ_inf, alg_mem; allocator = buf_id)
            MPSKit.compute_rightenvs!(envs_buf, ψ_inf, H_inf, ψ_inf, alg_mem; allocator = buf_id)
            e_buf = expectation_value(ψ_inf, H_inf, envs_buf)
            @test isapprox(e_buf, e_mem; rtol = 1.0f-4)
        finally
            MPSKit._release_allocator!(buf_id)
        end
    end
end
