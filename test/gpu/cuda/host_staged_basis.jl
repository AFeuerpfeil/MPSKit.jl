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

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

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

    @testset "HostEnvStorage → HostStagedBasisSpec & device defaults on GPU InfiniteMPS" begin
        H_cpu = transverse_field_ising(; g = 1.5)
        ψ_cpu = InfiniteMPS(ℂ^2, ℂ^4)
        ψ_gpu = Adapt.adapt(CuArray, ψ_cpu)
        H_gpu = Adapt.adapt(CuArray, H_cpu)
        alg_def = MPSKit.Defaults.alg_environments()

        # K2-default & M6: device-backed env solves default to OrthonormalBasisSpec() and krylovdim = 10
        # (StridedBasisSpec is explicit opt-in via basis= or MPSKIT_DEVICE_KRYLOV_BASIS=strided).
        withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "0", "MPSKIT_DEVICE_KRYLOV_BASIS" => nothing) do
            prev_dev_pref = MPSKit.Defaults.DEVICE_KRYLOV_BASIS_PREFERENCE[]
            MPSKit.Defaults.DEVICE_KRYLOV_BASIS_PREFERENCE[] = nothing
            try
                s_def_mem = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage())
                @test s_def_mem.basis isa KrylovKit.OrthonormalBasisSpec
                @test s_def_mem.krylovdim <= MPSKit.Defaults.device_krylovdim

                s_def_hs = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
                @test s_def_hs.basis isa KrylovKit.OrthonormalBasisSpec
                @test s_def_hs.krylovdim <= MPSKit.Defaults.device_krylovdim

                # Explicit basis = StridedBasisSpec() overrides device default
                s_exp_strided = resolve_environment_solver(
                    MPSKit.Defaults.alg_environments(; basis = KrylovKit.StridedBasisSpec(), krylovdim = 7),
                    ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage(),
                )
                @test s_exp_strided.basis isa KrylovKit.StridedBasisSpec
                @test s_exp_strided.krylovdim == 7

                # Opt-in via MPSKIT_DEVICE_KRYLOV_BASIS=strided (defaults to chunk_cols = 1; 0 = contiguous)
                prev_cc = MPSKit.Defaults.STRIDED_BASIS_CHUNK_COLS_PREFERENCE[]
                MPSKit.Defaults.STRIDED_BASIS_CHUNK_COLS_PREFERENCE[] = nothing
                try
                    withenv_config("MPSKIT_DEVICE_KRYLOV_BASIS" => "strided", "MPSKIT_STRIDED_BASIS_CHUNK_COLS" => nothing) do
                        s_optin = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage())
                        @test s_optin.basis isa KrylovKit.StridedBasisSpec
                        @test s_optin.basis.chunk_cols == 1
                    end
                    withenv_config("MPSKIT_DEVICE_KRYLOV_BASIS" => "strided", "MPSKIT_STRIDED_BASIS_CHUNK_COLS" => "0") do
                        s_contig = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage())
                        @test s_contig.basis isa KrylovKit.StridedBasisSpec
                        @test s_contig.basis.chunk_cols == 0
                    end
                    withenv_config("MPSKIT_DEVICE_KRYLOV_BASIS" => "strided", "MPSKIT_STRIDED_BASIS_CHUNK_COLS" => "2") do
                        s_c2 = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage())
                        @test s_c2.basis isa KrylovKit.StridedBasisSpec
                        @test s_c2.basis.chunk_cols == 2
                    end
                finally
                    MPSKit.Defaults.STRIDED_BASIS_CHUNK_COLS_PREFERENCE[] = prev_cc
                end

                # Energy parity: explicit StridedBasisSpec vs default OrthonormalBasisSpec (tol < 1e-10),
                # and chunked MPSKIT_DEVICE_KRYLOV_BASIS=strided (default chunk_cols=1, plus 2 and 0)
                H_f64 = Adapt.adapt(CuArray, transverse_field_ising(ComplexF64; g = 1.5))
                ψ_f64 = Adapt.adapt(CuArray, InfiniteMPS(randn, ComplexF64, [ℂ^2], [ℂ^6]))
                envs_strided = environments(
                    ψ_f64, H_f64, ψ_f64;
                    storage = MemoryStorage(), tol = 1.0e-12,
                    basis = KrylovKit.StridedBasisSpec(),
                )
                envs_ortho = environments(
                    ψ_f64, H_f64, ψ_f64;
                    storage = MemoryStorage(), tol = 1.0e-12,
                )
                E_strided = real(sum(expectation_value(ψ_f64, H_f64, envs_strided)))
                E_ortho = real(sum(expectation_value(ψ_f64, H_f64, envs_ortho)))
                @test isapprox(E_strided, E_ortho; atol = 1.0e-10, rtol = 1.0e-10)

                prev_cc2 = MPSKit.Defaults.STRIDED_BASIS_CHUNK_COLS_PREFERENCE[]
                MPSKit.Defaults.STRIDED_BASIS_CHUNK_COLS_PREFERENCE[] = nothing
                try
                    for (env_cc, expected_cc) in ((nothing, 1), ("2", 2), ("0", 0))
                        withenv_config(
                            "MPSKIT_DEVICE_KRYLOV_BASIS" => "strided",
                            "MPSKIT_STRIDED_BASIS_CHUNK_COLS" => env_cc,
                        ) do
                            s_cc = resolve_environment_solver(alg_def, ψ_f64, H_f64, ψ_f64; storage = MemoryStorage())
                            @test s_cc.basis isa KrylovKit.StridedBasisSpec
                            @test s_cc.basis.chunk_cols == expected_cc
                            envs_cc = environments(
                                ψ_f64, H_f64, ψ_f64;
                                storage = MemoryStorage(), tol = 1.0e-12,
                            )
                            E_cc = real(sum(expectation_value(ψ_f64, H_f64, envs_cc)))
                            @test isapprox(E_cc, E_ortho; atol = 1.0e-10, rtol = 1.0e-10)
                        end
                    end
                finally
                    MPSKit.Defaults.STRIDED_BASIS_CHUNK_COLS_PREFERENCE[] = prev_cc2
                end

                # Bounded largest single allocation on a GPU CuTensorMap environment vector (E4)
                v_env = TensorMap(CUDA.randn(ComplexF64, 256, 256), ℂ^256 ← ℂ^256)
                v_bytes = length(v_env.data) * sizeof(eltype(v_env.data))
                K_test = 10
                b_contig = KrylovKit.allocate_basis(KrylovKit.StridedBasisSpec(; chunk_cols = 0), v_env, K_test + 1)
                @test sizeof(b_contig.data) == (K_test + 1) * v_bytes
                KrylovKit.release_basis!(b_contig)
                for cc in (1, 2)
                    bc = KrylovKit.allocate_basis(KrylovKit.StridedBasisSpec(; chunk_cols = cc), v_env, K_test + 1)
                    @test isempty(bc.chunks) && sizeof(bc.data) == 0
                    for _ in 1:(K_test + 1)
                        push!(bc, v_env)
                    end
                    @test maximum(sizeof, bc.chunks) <= cc * v_bytes
                    U_small = Matrix(qr(randn(ComplexF64, K_test + 1, 4)).Q)
                    KrylovKit.basistransform!(bc, U_small)
                    @test sizeof(bc.buf) <= cc * v_bytes
                    KrylovKit.release_basis!(bc)
                end
            finally
                MPSKit.Defaults.DEVICE_KRYLOV_BASIS_PREFERENCE[] = prev_dev_pref
            end
        end

        # MPSKIT_KRYLOV_BASIS_STORAGE=1 with HostEnvStorage upgrades implicit device default to HostStagedBasisSpec,
        # while explicit basis=StridedBasisSpec() or OrthonormalBasisSpec() is preserved.
        withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "1", "MPSKIT_DEVICE_KRYLOV_BASIS" => nothing, "MPSKIT_KRYLOV_BASIS_POOL_SLOTS" => nothing) do
            s_gpu = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
            @test s_gpu.basis isa HostStagedBasisSpec
            @test s_gpu.basis.threshold == MPSKit.Defaults.environment_threshold
            @test s_gpu.basis.pool_slots == 2

            # Forward pool_slots, threshold, and fallback from env & DiskStorage backing
            withenv_config("MPSKIT_KRYLOV_BASIS_POOL_SLOTS" => "4") do
                s_gpu_ps = resolve_environment_solver(
                    alg_def, ψ_gpu, H_gpu, ψ_gpu;
                    storage = HostEnvStorage(; disk = true, threshold = 4096, fallback = false),
                )
                @test s_gpu_ps.basis isa HostStagedBasisSpec
                @test s_gpu_ps.basis.pool_slots == 4
                @test s_gpu_ps.basis.threshold == 4096
                @test s_gpu_ps.basis.fallback == false
            end

            s_exp_strided = resolve_environment_solver(
                MPSKit.Defaults.alg_environments(; basis = KrylovKit.StridedBasisSpec()),
                ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(),
            )
            @test s_exp_strided.basis isa KrylovKit.StridedBasisSpec

            s_exp_ortho = resolve_environment_solver(
                MPSKit.Defaults.alg_environments(; basis = KrylovKit.OrthonormalBasisSpec()),
                ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(),
            )
            @test s_exp_ortho.basis isa KrylovKit.OrthonormalBasisSpec
        end

        # Adaptive default (:auto): small GPU solve stays on OrthonormalBasisSpec; forcing
        # MPSKIT_KRYLOV_BASIS_HOST_FRACTION=0 automatically selects HostStagedBasisSpec, while
        # explicit basis= still wins and MPSKIT_KRYLOV_BASIS_HOST_FRACTION=Inf stays on device.
        withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "auto", "MPSKIT_DEVICE_KRYLOV_BASIS" => nothing, "MPSKIT_KRYLOV_BASIS_HOST_FRACTION" => nothing) do
            s_auto_small = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
            @test s_auto_small.basis isa KrylovKit.OrthonormalBasisSpec

            withenv_config("MPSKIT_KRYLOV_BASIS_HOST_FRACTION" => "0.0") do
                s_auto_forced = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
                @test s_auto_forced.basis isa HostStagedBasisSpec

                # Explicit basis=OrthonormalBasisSpec() overrides adaptive default
                s_auto_exp = resolve_environment_solver(
                    MPSKit.Defaults.alg_environments(; basis = KrylovKit.OrthonormalBasisSpec()),
                    ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(),
                )
                @test s_auto_exp.basis isa KrylovKit.OrthonormalBasisSpec
            end

            withenv_config("MPSKIT_KRYLOV_BASIS_HOST_FRACTION" => "Inf") do
                s_auto_inf = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
                @test s_auto_inf.basis isa KrylovKit.OrthonormalBasisSpec
            end
        end
    end

    @testset "CuArray-backed QP & GPUKrylovQPVec flatstorage, StridedBasis & HostStagedBasis" begin
        for (label, P, D, R, sec, T) in (
                ("U1Irrep", U1Space(0 => 1, 1 => 1), U1Space(0 => 2, 1 => 3, 2 => 3, 3 => 2), U1Space(3 => 1), U1Irrep(0), ComplexF32),
                ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 2, 1 // 2 => 3, 1 => 2), Rep[SU₂](0 => 1), SU2Irrep(0), ComplexF64),
            )
            L = 6
            ψ_cpu = FiniteMPS(randn, T, L, P, D; right = R)
            normalize!(ψ_cpu)
            ϕ1_cpu = LeftGaugedQP(randn, ψ_cpu, ψ_cpu; sector = sec)
            ϕ2_cpu = LeftGaugedQP(randn, ψ_cpu, ψ_cpu; sector = sec)
            q_cpu = LeftGaugedQP(randn, ψ_cpu, ψ_cpu; sector = sec)

            CuV = CuVector{T, CUDA.DeviceMemory}
            ϕ1_gpu = Adapt.adapt(CuV, ϕ1_cpu)
            ϕ2_gpu = Adapt.adapt(CuV, ϕ2_cpu)
            q_gpu = Adapt.adapt(CuV, q_cpu)

            tol = real(T) === Float32 ? 1.0f-4 : 1.0e-11

            # Adapt.adapt produces a contiguous GPU QP; flatstorage returns a CuVector without mutating
            # (compare against concatenated CPU Xs.data so this test works on Julia 1.10 too).
            f1 = KrylovKit.flatstorage(ϕ1_gpu)
            @test f1 isa CuVector{T}
            @test length(f1) == sum(x -> length(x.data), ϕ1_cpu.Xs)
            f1_cpu_ref = reduce(vcat, (x.data for x in ϕ1_cpu.Xs); init = T[])
            @test Array(f1) ≈ f1_cpu_ref rtol = tol

            # Separately adapted Xs (non-contiguous) safely return `nothing` without mutating
            ϕ_sep_gpu = LeftGaugedQP(
                ϕ1_gpu.left_gs, ϕ1_gpu.right_gs, ϕ1_gpu.VLs,
                [copy(x) for x in ϕ1_gpu.Xs], ϕ1_gpu.momentum
            )
            @test KrylovKit.flatstorage(ϕ_sep_gpu) === nothing
            @test KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0), ϕ_sep_gpu, 4) isa KrylovKit.OrthonormalBasis

            # Disambiguation on GPU types (zero ambiguities)
            _, x1_k_chk = MPSKit._wrap_krylov_problem(identity, ϕ1_gpu)
            @test !KrylovKit.flatcompatible(ϕ1_gpu, ϕ1_gpu.Xs[1])
            @test !KrylovKit.flatcompatible(x1_k_chk, ϕ1_gpu.Xs[1])
            @test !KrylovKit.flatcompatible(x1_k_chk, ϕ1_gpu)

            # StridedBasis on GPU QP
            b_str = KrylovKit.allocate_basis(StridedBasisSpec(), ϕ1_gpu, 4)
            @test b_str isa KrylovKit.StridedBasis
            push!(b_str, ϕ1_gpu)
            push!(b_str, ϕ2_gpu)
            y_str = Vector{T}(undef, 2)
            KrylovKit.project!!(y_str, b_str, q_gpu)
            @test y_str[1] ≈ inner(ϕ1_cpu, q_cpu) rtol = tol
            @test y_str[2] ≈ inner(ϕ2_cpu, q_cpu) rtol = tol

            # HostStagedBasis on raw CuArray-backed QP
            b_hs = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 4), ϕ1_gpu, 4)
            @test b_hs isa ext.HostStagedBasis
            push!(b_hs, ϕ1_gpu)
            push!(b_hs, ϕ2_gpu)
            @test length(b_hs) == 2
            y_hs = Vector{T}(undef, 2)
            KrylovKit.project!!(y_hs, b_hs, q_gpu)
            @test y_hs[1] ≈ inner(ϕ1_cpu, q_cpu) rtol = tol
            @test y_hs[2] ≈ inner(ϕ2_cpu, q_cpu) rtol = tol

            z_hs = zerovector(q_gpu)
            KrylovKit.unproject!!(z_hs, b_hs, y_hs)
            z_ref = y_hs[1] * ϕ1_cpu + y_hs[2] * ϕ2_cpu
            z_ref_flat = reduce(vcat, (x.data for x in z_ref.Xs); init = T[])
            @test Array(KrylovKit.flatstorage(z_hs)) ≈ z_ref_flat rtol = tol

            # HostStagedBasis on GPUKrylovQPVec (what `excitations` wraps GPU QP into)
            _, x1_k = MPSKit._wrap_krylov_problem(identity, ϕ1_gpu)
            _, x2_k = MPSKit._wrap_krylov_problem(identity, ϕ2_gpu)
            _, q_k = MPSKit._wrap_krylov_problem(identity, q_gpu)
            @test x1_k isa ext.GPUKrylovQPVec
            b_hs_k = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 4), x1_k, 4)
            @test b_hs_k isa ext.HostStagedBasis
            push!(b_hs_k, x1_k)
            push!(b_hs_k, x2_k)
            y_hs_k = Vector{T}(undef, 2)
            KrylovKit.project!!(y_hs_k, b_hs_k, q_k)
            @test y_hs_k[1] ≈ inner(ϕ1_cpu, q_cpu) rtol = tol
            @test y_hs_k[2] ≈ inner(ϕ2_cpu, q_cpu) rtol = tol

            # eigsolve parity on a simple Hermitian linear map over GPU QP with HostStagedBasis
            n_flat = length(f1)
            rng_qp = MersenneTwister(777)
            diag_w = CuArray(real(T).(range(1.0, 5.0; length = n_flat)))
            function diag_op(v)
                out = similar(v)
                fout = KrylovKit.flatstorage(out)
                fv = KrylovKit.flatstorage(v)
                fout .= diag_w .* fv
                return out
            end
            alg_ref = Lanczos(; tol = real(T) === Float32 ? 1.0f-5 : 1.0e-10, krylovdim = 12, maxiter = 30, verbosity = 0)
            alg_hs = Lanczos(;
                tol = real(T) === Float32 ? 1.0f-5 : 1.0e-10, krylovdim = 12, maxiter = 30, verbosity = 0,
                basis = HostStagedBasisSpec(; threshold = 0),
            )
            vals_ref, _, info_ref = eigsolve(diag_op, ϕ1_gpu, 1, :SR, alg_ref)
            vals_hs, _, info_hs = eigsolve(diag_op, ϕ1_gpu, 1, :SR, alg_hs)
            @test info_ref.converged >= 1 && info_hs.converged >= 1
            @test vals_hs[1] ≈ vals_ref[1] rtol = tol
        end
    end

    @testset "HostStagedBasis E3: GMRES F32/F64/C32/C64 parity, <=2v/step PCIe, MGS2 BLAS-2" begin
        rng_e3 = MersenneTwister(31415)
        for T in (Float32, Float64, ComplexF32, ComplexF64)
            rtol = (T === Float32 || T === ComplexF32) ? 1e-4 : 1e-10
            tol = (T === Float32 || T === ComplexF32) ? 1e-5 : 1e-11
            d = 16
            V = ℂ^d ← ℂ^d
            A_mat = randn(rng_e3, T, d * d, d * d)
            A_mat = (A_mat + A_mat') / 2 + real(T)(40.0) * I
            A_cu = CuArray(A_mat)
            op_e3(x) = TensorMap(A_cu * x.data, V)
            b_rhs = TensorMap(CuArray(randn(rng_e3, T, d * d)), V)
            x0 = TensorMap(CuArray(zeros(T, d * d)), V)

            alg_ref = GMRES(; tol = tol, krylovdim = 8, maxiter = 30, orth = ModifiedGramSchmidt2())
            alg_hs = GMRES(;
                tol = tol, krylovdim = 8, maxiter = 30, orth = ModifiedGramSchmidt2(),
                basis = HostStagedBasisSpec(; threshold = 0, pool_slots = 2),
            )
            sol_ref, info_ref = linsolve(op_e3, b_rhs, x0, alg_ref)
            sol_hs, info_hs = linsolve(op_e3, b_rhs, x0, alg_hs)
            @test info_ref.converged == 1 && info_hs.converged == 1
            @test Array(sol_hs.data) ≈ Array(sol_ref.data) rtol = rtol
        end

        # Verify MGS2 uses BLAS-2 CGS2 even when coefficient vector `x` is a CuArray (zero fallback)
        V_m = ℂ^16 ← ℂ^16
        for T in (Float64, ComplexF64)
            vecs = [TensorMap(CuArray(randn(rng_e3, T, 256)), V_m) for _ in 1:4]
            b_m = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2), vecs[1], 6)
            v1 = copy(vecs[1]); normalize!(v1); push!(b_m, v1)
            for j in 2:3
                vj = copy(vecs[j])
                c = zeros(T, length(b_m))
                vj, c = KrylovKit.orthogonalize!!(vj, b_m, c, ModifiedGramSchmidt2())
                normalize!(vj); push!(b_m, vj)
            end
            ext._reset_hs_counters!()
            vj_cu = copy(vecs[4])
            c_cu = CUDA.zeros(T, length(b_m))
            vj_cu, c_cu = KrylovKit.orthogonalize!!(vj_cu, b_m, c_cu, ModifiedGramSchmidt2())
            @test ext._HS_MGS2_FALLBACK_COUNT[] == 0
            for i in 1:length(b_m)
                @test abs(inner(ext._hs_copy_owned_col(b_m, i), vj_cu)) < 1e-13
            end
            ext._release_hoststaged!(b_m)
        end

        # Verify <= 2v PCIe bytes per Arnoldi/GMRES step (D2H 1v + H2D 1v, no redundant D2H/H2D)
        n_v = 1024
        V_p = ℂ^32 ← ℂ^32
        diag_p = CuArray(ComplexF64.(range(2.0, 10.0; length = n_v)))
        op_p(x) = TensorMap(diag_p .* x.data, V_p)
        x0_p = TensorMap(CuArray(randn(rng_e3, ComplexF64, n_v)), V_p)
        v_bytes = n_v * sizeof(ComplexF64)
        steps = 6
        iter_p = KrylovKit.ArnoldiIterator(
            op_p, x0_p, ModifiedGramSchmidt2();
            basis = HostStagedBasisSpec(; threshold = 0, pool_slots = 2), maxdim = steps + 2,
        )
        fact_p = KrylovKit.initialize(iter_p)
        # First expand! pushes initial r via the uncached fallback path (1v D2H + 1v H2D on its
        # own pushscaled!!), so warm up 1 step and measure steady-state expand! steps where `r`
        # came directly from the previous step's `orthogonalize!!`.
        KrylovKit.expand!(iter_p, fact_p)
        CUDA.synchronize()
        ext._HS_TRACE_BYTES[] = true
        ext._reset_hs_counters!()
        try
            for _ in 1:steps
                KrylovKit.expand!(iter_p, fact_p)
            end
            CUDA.synchronize()
            total_pcie = ext._HS_H2D_BYTES[] + ext._HS_D2H_BYTES[]
            per_step_v = total_pcie / (steps * v_bytes)
            println("[E3 PCIe trace] $steps steady-state Arnoldi steps: D2H=$(ext._HS_D2H_BYTES[] ÷ v_bytes)v, H2D=$(ext._HS_H2D_BYTES[] ÷ v_bytes)v, total=$(per_step_v)v/step")
            @test total_pcie <= 2 * steps * v_bytes
            @test ext._HS_MGS2_FALLBACK_COUNT[] == 0
        finally
            ext._HS_TRACE_BYTES[] = false
            KrylovKit.release_basis!(KrylovKit.basis(fact_p))
        end
    end

    _fast_tests || @testset "HostStagedBasis Phase 2: disk=true mmap backing, orth=:host/:device, cleanup & 3-tier auto" begin
        rng_d = MersenneTwister(271828)
        base_mappings = MPSKit.live_mappings()
        mktempdir() do ddir
            for T in (Float32, Float64, ComplexF64)
                rtol = T === Float32 ? 1e-4 : 1e-10
                tol = T === Float32 ? 1e-5 : 1e-11
                d = 16
                V = ℂ^d ← ℂ^d
                A_mat = randn(rng_d, T, d * d, d * d)
                A_mat = (A_mat + A_mat') / 2 + real(T)(40.0) * I
                A_cu = CuArray(A_mat)
                op_d(x) = TensorMap(A_cu * x.data, V)
                b_rhs = TensorMap(CuArray(randn(rng_d, T, d * d)), V)
                x0 = TensorMap(CuArray(zeros(T, d * d)), V)

                sol_dev, info_dev = linsolve(op_d, b_rhs, x0, GMRES(; tol, krylovdim = 8, maxiter = 30, orth = ClassicalGramSchmidt2()))
                sol_ram, info_ram = linsolve(op_d, b_rhs, x0, GMRES(; tol, krylovdim = 8, maxiter = 30, orth = ClassicalGramSchmidt2(), basis = HostStagedBasisSpec(; threshold = 0, pool_slots = 2, disk = false)))
                sol_disk_h, info_dh = linsolve(op_d, b_rhs, x0, GMRES(; tol, krylovdim = 8, maxiter = 30, orth = ClassicalGramSchmidt2(), basis = HostStagedBasisSpec(; threshold = 0, pool_slots = 2, disk = true, dir = ddir, orth = :host)))
                @test info_dev.converged == 1 && info_ram.converged == 1 && info_dh.converged == 1
                @test Array(sol_disk_h.data) ≈ Array(sol_dev.data) rtol = rtol
                @test Array(sol_disk_h.data) ≈ Array(sol_ram.data) rtol = rtol

                if T === Float64 || T === ComplexF64
                    sol_disk_g, info_dg = linsolve(op_d, b_rhs, x0, GMRES(; tol, krylovdim = 8, maxiter = 30, orth = ClassicalGramSchmidt2(), basis = HostStagedBasisSpec(; threshold = 0, pool_slots = 2, disk = true, dir = ddir, orth = :device, chunk_bytes = 2 * d * d * sizeof(T))))
                    @test info_dg.converged == 1
                    @test Array(sol_disk_g.data) ≈ Array(sol_dev.data) rtol = rtol
                end
            end

            # Verify mmap lifecycle & cleanup on release_basis!
            V_c = ℂ^8 ← ℂ^8
            v0_c = TensorMap(CuArray(randn(rng_d, ComplexF64, 64)), V_c)
            b_dc = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2, disk = true, dir = ddir), v0_c, 6)
            @test b_dc isa ext.HostStagedBasis
            @test b_dc.disk === true
            @test b_dc.host_buf === nothing
            @test b_dc.mmap_storage !== nothing
            push!(b_dc, v0_c)
            @test Array(b_dc[1].data) ≈ Array(v0_c.data)
            ext._release_hoststaged!(b_dc)
            @test b_dc.mmap_storage === nothing
            @test b_dc.released === true
        end
        GC.gc(true)
        GC.gc(true)
        @test MPSKit.live_mappings() == base_mappings

        # Forced GPU 3-tier env override checks: MPSKIT_KRYLOV_BASIS_STORAGE=disk and auto->disk
        H_gpu = Adapt.adapt(CuArray, transverse_field_ising(; g = 1.5))
        ψ_gpu = Adapt.adapt(CuArray, InfiniteMPS(ℂ^2, ℂ^4))
        alg_def = MPSKit.Defaults.alg_environments()
        mktempdir() do edir
            withenv_config(
                "MPSKIT_KRYLOV_BASIS_STORAGE" => "disk",
                "MPSKIT_ENV_DIR" => edir,
                "MPSKIT_DEVICE_KRYLOV_BASIS" => nothing,
            ) do
                s_disk = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(; disk = true, dir = edir))
                @test s_disk.basis isa HostStagedBasisSpec
                @test s_disk.basis.disk === true
                @test s_disk.basis.dir == edir
            end
            withenv_config(
                "MPSKIT_KRYLOV_BASIS_STORAGE" => "auto",
                "MPSKIT_KRYLOV_BASIS_HOST_FRACTION" => "0.0",
                "MPSKIT_KRYLOV_BASIS_RAM_FRACTION" => "0.0",
                "MPSKIT_ENV_DIR" => edir,
            ) do
                s_auto_disk = resolve_environment_solver(alg_def, ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(; disk = true, dir = edir))
                @test s_auto_disk.basis isa HostStagedBasisSpec
                @test s_auto_disk.basis.disk === true
            end
        end
    end
end
