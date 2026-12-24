println("
-------------------------------------
|   CUDA HostStagedBasis tests      |
-------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: HostStagedBasisSpec, HostEnvStorage, MemoryStorage, resolve_environment_solver
using TensorKit
using KrylovKit
using CUDA
using LinearAlgebra
using Random

@testset "CUDA HostStagedBasis & GPUKrylovVec traits" begin
    ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext)

    @testset "HostStagedBasis primitives & kernels (Float32 / ComplexF32 / ComplexF64)" begin
        for T in (Float32, ComplexF32, ComplexF64)
            V = ℂ^8 ← ℂ^8
            t0 = TensorMap(CuArray(randn(T, 8, 8)), V)
            spec = HostStagedBasisSpec(; threshold = 0, pool_slots = 4)
            b = KrylovKit.allocate_basis(spec, t0, 6)
            @test b isa ext.HostStagedBasis
            @test length(b) == 0

            # push! & getindex
            t1 = TensorMap(CuArray(randn(T, 8, 8)), V)
            push!(b, t0)
            push!(b, t1)
            @test length(b) == 2
            @test Array(b[1].data) ≈ Array(t0.data)
            @test Array(b[2].data) ≈ Array(t1.data)

            # project!! & unproject!!
            q = TensorMap(CuArray(randn(T, 8, 8)), V)
            y = Vector{T}(undef, 2)
            KrylovKit.project!!(y, b, q)
            @test y[1] ≈ inner(t0, q) rtol = 1e-5
            @test y[2] ≈ inner(t1, q) rtol = 1e-5

            z = zerovector(q)
            KrylovKit.unproject!!(z, b, y)
            z_ref = y[1] * t0 + y[2] * t1
            @test Array(z.data) ≈ Array(z_ref.data) rtol = 1e-5

            # pop! returns an owned device copy
            popped = pop!(b)
            @test length(b) == 1
            @test Array(popped.data) ≈ Array(t1.data)

            # copy_basis produces independent copy
            bcopy = KrylovKit.copy_basis(b)
            @test bcopy isa ext.HostStagedBasis
            @test length(bcopy) == 1
            @test Array(bcopy[1].data) ≈ Array(t0.data)
        end
    end

    @testset "HostStagedBasis solver parity (eigsolve / linsolve) vs OrthonormalBasis" begin
        for T in (ComplexF32, ComplexF64)
            rtol = T === ComplexF32 ? 1e-4 : 1e-9
            V = ℂ^8 ← ℂ^8
            A_mat = randn(T, 64, 64)
            A_mat = (A_mat + A_mat') / 2
            A_cu = CuArray(A_mat)
            op(x) = TensorMap(A_cu * x.data, V)
            x0 = TensorMap(CuArray(randn(T, 64)), V)

            alg_ref = Lanczos(; tol = T === ComplexF32 ? 1e-5 : 1e-10, krylovdim = 12, maxiter = 10)
            alg_hs = Lanczos(;
                tol = T === ComplexF32 ? 1e-5 : 1e-10, krylovdim = 12, maxiter = 10,
                basis = HostStagedBasisSpec(; threshold = 0),
            )
            vals_ref, _, info_ref = eigsolve(op, x0, 2, :SR, alg_ref)
            vals_hs, _, info_hs = eigsolve(op, x0, 2, :SR, alg_hs)
            @test info_ref.converged >= 2 && info_hs.converged >= 2
            @test vals_hs[1] ≈ vals_ref[1] rtol = rtol
            @test vals_hs[2] ≈ vals_ref[2] rtol = rtol

            # GMRES linsolve (exercises basistransform! / Givens / restarts)
            shift = real(T)(25.0)
            alg_gm_ref = GMRES(; tol = T === ComplexF32 ? 1e-5 : 1e-10, krylovdim = 8, maxiter = 10)
            alg_gm_hs = GMRES(;
                tol = T === ComplexF32 ? 1e-5 : 1e-10, krylovdim = 8, maxiter = 10,
                basis = HostStagedBasisSpec(; threshold = 0),
            )
            sol_ref, info_gref = linsolve(op, x0, x0, alg_gm_ref, shift, -one(real(T)))
            sol_hs, info_ghs = linsolve(op, x0, x0, alg_gm_hs, shift, -one(real(T)))
            @test info_gref.converged == 1 && info_ghs.converged == 1
            @test Array(sol_hs.data) ≈ Array(sol_ref.data) rtol = rtol
        end
    end

    @testset "_free_temp_gpu_tensor! guard on derived CuVector views" begin
        V = ℂ^4 ← ℂ^4
        big = CUDA.zeros(ComplexF64, 64)
        # Offset view into `big` (simulating a StridedBasis column)
        v_off = view(big, 17:32)
        # Build a derived CuVector with nonzero offset via reshape/derive
        mat = CUDA.zeros(ComplexF64, 16, 4)
        col2 = view(mat, :, 2)
        t_col = TensorMap(col2, V)
        @test ext._is_derived_cu_vec(t_col.data)
        # Must NOT free `mat`'s shared Managed buffer!
        MPSKit._free_temp_gpu_tensor!(t_col)
        # Accessing `mat` after `_free_temp_gpu_tensor!` must remain valid
        @test sum(Array(mat)) == 0.0
    end

    @testset "HostEnvStorage → HostStagedBasisSpec on GPU InfiniteMPS" begin
        H_cpu = transverse_field_ising(; g = 1.5)
        ψ_cpu = InfiniteMPS(ℂ^2, ℂ^4)
        ψ_gpu = MPSKit.Adapt.adapt(CuArray, ψ_cpu)
        H_gpu = MPSKit.Adapt.adapt(CuArray, H_cpu)
        alg_def = MPSKit.Defaults.alg_environments()
        s_gpu = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
        @test s_gpu.basis isa HostStagedBasisSpec
    end
end
