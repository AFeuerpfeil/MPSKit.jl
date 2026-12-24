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
using Adapt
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

    @testset "HostStagedBasis deterministic staging ring (pool_slots = k)" begin
        V = ℂ^4 ← ℂ^4
        k_slots = 4
        ts = [TensorMap(CuArray(randn(ComplexF64, 4, 4)), V) for _ in 1:6]
        spec = HostStagedBasisSpec(; threshold = 0, pool_slots = k_slots)
        b = KrylovKit.allocate_basis(spec, ts[1], 8)
        for t in ts
            push!(b, t)
        end
        # First k_slots - 1 returned vectors remain intact across subsequent getindex calls
        refs = [b[i] for i in 1:k_slots]
        for i in 1:k_slots
            @test Array(refs[i].data) ≈ Array(ts[i].data)
        end
        # The (k_slots + 1)-th getindex call deterministically reuses slot 1 (refs[1]),
        # while the previous k_slots - 1 vectors (refs[2:k_slots]) remain intact.
        v5 = b[5]
        @test v5 === refs[1]
        @test Array(v5.data) ≈ Array(ts[5].data)
        for i in 2:k_slots
            @test Array(refs[i].data) ≈ Array(ts[i].data)
        end
    end

    @testset "HostStagedBasis SU(2)-weighted project!! vs OrthonormalBasis" begin
        V = SU2Space(0 => 2, 1 // 2 => 3, 1 => 2) ← SU2Space(0 => 2, 1 // 2 => 2, 1 => 1)
        t0 = Adapt.adapt(CuArray, randn(ComplexF64, V))
        t1 = Adapt.adapt(CuArray, randn(ComplexF64, V))
        q = Adapt.adapt(CuArray, randn(ComplexF64, V))
        b_hs = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0), t0, 4)
        b_ref = KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), t0, 4)
        push!(b_hs, t0); push!(b_hs, t1)
        push!(b_ref, t0); push!(b_ref, t1)
        y_hs = Vector{ComplexF64}(undef, 2)
        y_ref = Vector{ComplexF64}(undef, 2)
        KrylovKit.project!!(y_hs, b_hs, q)
        KrylovKit.project!!(y_ref, b_ref, q)
        @test y_hs ≈ y_ref rtol = 1e-12
    end

    @testset "HostStagedBasis solver parity (eigsolve / linsolve) vs OrthonormalBasis" begin
        for T in (Float32, ComplexF32, ComplexF64)
            rtol = (T === Float32 || T === ComplexF32) ? 1e-4 : 1e-9
            V = ℂ^8 ← ℂ^8
            rng_s = MersenneTwister(2026)
            A_mat = randn(rng_s, T, 64, 64)
            A_mat = (A_mat + A_mat') / 2
            A_cu = CuArray(A_mat)
            op(x) = TensorMap(A_cu * x.data, V)
            x0 = TensorMap(CuArray(randn(rng_s, T, 64)), V)

            alg_ref = Lanczos(; tol = (T === Float32 || T === ComplexF32) ? 1e-5 : 1e-10, krylovdim = 12, maxiter = 50)
            alg_hs = Lanczos(;
                tol = (T === Float32 || T === ComplexF32) ? 1e-5 : 1e-10, krylovdim = 12, maxiter = 50,
                basis = HostStagedBasisSpec(; threshold = 0),
            )
            vals_ref, _, info_ref = eigsolve(op, x0, 2, :SR, alg_ref)
            vals_hs, _, info_hs = eigsolve(op, x0, 2, :SR, alg_hs)
            @test info_ref.converged >= 2 && info_hs.converged >= 2
            @test vals_hs[1] ≈ vals_ref[1] rtol = rtol
            @test vals_hs[2] ≈ vals_ref[2] rtol = rtol

            # GMRES linsolve (exercises basistransform! / Givens / restarts)
            shift = real(T)(25.0)
            alg_gm_ref = GMRES(; tol = (T === Float32 || T === ComplexF32) ? 1e-5 : 1e-10, krylovdim = 8, maxiter = 30)
            alg_gm_hs = GMRES(;
                tol = (T === Float32 || T === ComplexF32) ? 1e-5 : 1e-10, krylovdim = 8, maxiter = 30,
                basis = HostStagedBasisSpec(; threshold = 0),
            )
            sol_ref, info_gref = linsolve(op, x0, x0, alg_gm_ref, shift, -one(real(T)))
            sol_hs, info_ghs = linsolve(op, x0, x0, alg_gm_hs, shift, -one(real(T)))
            @test info_gref.converged == 1 && info_ghs.converged == 1
            @test Array(sol_hs.data) ≈ Array(sol_ref.data) rtol = rtol
        end
    end

    @testset "HostStagedBasis BlockLanczos (bs = 5, default pool) parity & V orthonormality" begin
        V = ℂ^8 ← ℂ^8
        rng_b = MersenneTwister(9001)
        A_mat = randn(rng_b, ComplexF64, 64, 64)
        A_mat = (A_mat + A_mat') / 2
        A_cu = CuArray(A_mat)
        op(x) = TensorMap(A_cu * x.data, V)
        bs = 5
        bx0 = KrylovKit.Block([TensorMap(CuArray(randn(rng_b, ComplexF64, 64)), V) for _ in 1:bs])

        alg_bref = BlockLanczos(; tol = 1e-9, krylovdim = 20, maxiter = 40, verbosity = 0)
        alg_bhs = BlockLanczos(;
            tol = 1e-9, krylovdim = 20, maxiter = 40, verbosity = 0,
            basis = HostStagedBasisSpec(; threshold = 0),
        )
        vals_bref, vecs_bref, info_bref = eigsolve(op, bx0, 3, :SR, alg_bref)
        vals_bhs, vecs_bhs, info_bhs = eigsolve(op, bx0, 3, :SR, alg_bhs)
        @test info_bref.converged >= 3 && info_bhs.converged >= 3
        for j in 1:3
            @test vals_bhs[j] ≈ vals_bref[j] rtol = 1e-8
        end
        # Check orthonormality of returned eigenvectors and BlockLanczos basis V
        for i in 1:3, j in 1:3
            @test inner(vecs_bhs[i], vecs_bhs[j]) ≈ (i == j ? 1.0 : 0.0) atol = 1e-7
        end
        iter_hs = KrylovKit.BlockLanczosIterator(op, bx0, 20, KrylovKit.ModifiedGramSchmidt2(), 1e-12, HostStagedBasisSpec(; threshold = 0))
        fact_hs = KrylovKit.initialize(iter_hs)
        KrylovKit.expand!(iter_hs, fact_hs)
        Vb = KrylovKit.basis(fact_hs)
        @test Vb isa ext.HostStagedBasis
        @test length(Vb.stage_ring) >= 2 * bs + 2
        m = length(Vb)
        G = [inner(ext._hs_copy_owned_col(Vb, i), ext._hs_copy_owned_col(Vb, j)) for i in 1:m, j in 1:m]
        @test G ≈ Matrix{ComplexF64}(I, m, m) atol = 1e-10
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

    @testset "HostEnvStorage → HostStagedBasisSpec on GPU InfiniteMPS (opt-in)" begin
        H_cpu = transverse_field_ising(; g = 1.5)
        ψ_cpu = InfiniteMPS(ℂ^2, ℂ^4)
        ψ_gpu = Adapt.adapt(CuArray, ψ_cpu)
        H_gpu = Adapt.adapt(CuArray, H_cpu)
        alg_def = MPSKit.Defaults.alg_environments()
        withenv("MPSKIT_KRYLOV_BASIS_STORAGE" => "0") do
            s_off = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
            @test s_off.basis isa KrylovKit.OrthonormalBasisSpec
        end
        withenv("MPSKIT_KRYLOV_BASIS_STORAGE" => "1") do
            s_gpu = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
            @test s_gpu.basis isa HostStagedBasisSpec
            @test s_gpu.basis.threshold == MPSKit.Defaults.environment_threshold
        end
    end
end
