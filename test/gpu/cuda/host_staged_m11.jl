println("
-------------------------------------------
|   CUDA HostStagedBasis M11 tests        |
-------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: HostStagedBasisSpec, HostEnvStorage, MemoryStorage
using TensorKit
using BlockTensorKit: BlockTensorMap
using KrylovKit
using CUDA
using Adapt
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

@testset "CUDA HostStagedBasis M11 fixes" begin
    ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext)

    @testset "Task 1: In-place row-blocked basistransform! (no second pinned buffer)" begin
        @test !hasfield(ext.HostStagedBasis, :buf_host)
        @test !hasfield(ext.HostStagedBasis, :buf_mat)
        @test hasfield(ext.HostStagedBasis, :transform_buf)

        for T in (Float32, Float64, ComplexF32, ComplexF64)
            rtol = (T === Float32 || T === ComplexF32) ? 1e-5 : 1e-12
            rng = MersenneTwister(101)
            d = 32
            V = ℂ^d ← ℂ^d
            m = 6
            n = 4
            vecs = [TensorMap(CuArray(randn(rng, T, d * d)), V) for _ in 1:m]
            b = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2), vecs[1], 8)
            for v in vecs
                push!(b, v)
            end
            V_ref = hcat([Array(v.data) for v in vecs]...)
            U = randn(rng, T, m, n)
            KrylovKit.basistransform!(b, U)
            @test length(b) == m # KrylovKit B-2 contract
            @test b.transform_buf isa Vector{T}
            V_expected = V_ref * U
            for j in 1:n
                @test Array(b[j].data) ≈ V_expected[:, j] rtol = rtol
            end

            # Verify non-Matrix U (Adjoint) and full m×m transform
            U2 = adjoint(randn(rng, T, n, n))
            b2 = KrylovKit.copy_basis(b)
            resize!(b2, n)
            KrylovKit.basistransform!(b2, U2)
            V2_expected = V_expected * U2
            for j in 1:n
                @test Array(b2[j].data) ≈ V2_expected[:, j] rtol = rtol
            end
            ext._release_hoststaged!(b)
            ext._release_hoststaged!(b2)
        end

        # Explicit multi-chunk path check (size > 0, forced chunking via local scratch)
        rng = MersenneTwister(202)
        d = 64
        V = ℂ^d ← ℂ^d
        m = 5
        n = 3
        vecs = [TensorMap(CuArray(randn(rng, ComplexF64, d * d)), V) for _ in 1:m]
        b = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2), vecs[1], m)
        for v in vecs
            push!(b, v)
        end
        # Pre-seed a tiny transform_buf (length == maxdim) so basistransform! loops over many row chunks
        b.transform_buf = Vector{ComplexF64}(undef, m)
        V_ref = hcat([Array(v.data) for v in vecs]...)
        U = randn(rng, ComplexF64, m, n)
        KrylovKit.basistransform!(b, U)
        V_expected = V_ref * U
        for j in 1:n
            @test Array(b[j].data) ≈ V_expected[:, j] rtol = 1e-13
        end
        @test length(b.transform_buf) == m
        ext._release_hoststaged!(b)
    end

    @testset "Task 2: Eager _release_hoststaged! (idempotence, dead-basis errors, caller safety)" begin
        rng = MersenneTwister(303)
        V = ℂ^8 ← ℂ^8
        t0 = TensorMap(CuArray(randn(rng, ComplexF64, 64)), V)
        t1 = TensorMap(CuArray(randn(rng, ComplexF64, 64)), V)
        t0_ref = Array(t0.data)
        t1_ref = Array(t1.data)

        b = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2), t0, 4)
        push!(b, t0)
        push!(b, t1)
        popped = pop!(b)
        push!(b, t1)
        y = zeros(ComplexF64, 2)
        G = LinearAlgebra.Givens(1, 2, 0.6, ComplexF64(0.8, 0.0))

        ext._release_hoststaged!(b)
        @test b.released
        @test length(b) == 0
        @test b.host_buf.freed
        @test b.scratch_vec.freed
        @test isempty(b.stage_ring)
        @test isempty(b.stage_events)
        @test isnothing(b.transform_buf)
        @test isempty(b.pending_d2h_refs)
        # Idempotent second call
        @test ext._release_hoststaged!(b) === nothing

        # All subsequent operations throw clear ArgumentError
        @test_throws ArgumentError b[1]
        @test_throws ArgumentError (b[1] = t0)
        @test_throws ArgumentError push!(b, t0)
        @test_throws ArgumentError pop!(b)
        @test_throws ArgumentError popfirst!(b)
        @test_throws ArgumentError KrylovKit._dropfirst!(b)
        @test_throws ArgumentError empty!(b)
        @test_throws ArgumentError resize!(b, 0)
        @test_throws ArgumentError KrylovKit.truncate!(b, 0)
        @test_throws ArgumentError KrylovKit.copy_basis(b)
        @test_throws ArgumentError KrylovKit.project!!(y, b, t0)
        @test_throws ArgumentError KrylovKit.unproject!!(t0, b, y)
        @test_throws ArgumentError KrylovKit.rank1update!(b, t0, y)
        @test_throws ArgumentError KrylovKit.basistransform!(b, Matrix{ComplexF64}(I, 0, 0))
        @test_throws ArgumentError rmul!(b, G)
        @test_throws ArgumentError KrylovKit.orthogonalize!!(t0, b, y, KrylovKit.ModifiedGramSchmidt())

        # Caller-owned proto and popped vector remain intact
        @test Array(t0.data) == t0_ref
        @test Array(popped.data) == t1_ref

        # Check KrylovKit.release_basis! hook wiring when available
        if isdefined(KrylovKit, :release_basis!)
            @test hasmethod(KrylovKit.release_basis!, Tuple{typeof(b)})
            b_hook = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2), t0, 4)
            push!(b_hook, t0)
            KrylovKit.release_basis!(b_hook)
            @test b_hook.released
            @test b_hook.host_buf.freed
            @test isempty(b_hook.stage_ring)
        end

        # Verify release on QP-backed HostStagedBasis
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 2, 1 => 3, 2 => 3, 3 => 2)
        R = U1Space(3 => 1)
        ψ = Adapt.adapt(CuVector{ComplexF64, CUDA.DeviceMemory}, FiniteMPS(randn, ComplexF64, 4, P, D; right = R))
        normalize!(ψ)
        ϕ = Adapt.adapt(CuVector{ComplexF64, CUDA.DeviceMemory}, LeftGaugedQP(randn, Adapt.adapt(Array, ψ), Adapt.adapt(Array, ψ); sector = U1Irrep(0)))
        ϕ_ref = Array(KrylovKit.flatstorage(ϕ))
        b_qp = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2), ϕ, 4)
        @test b_qp isa ext.HostStagedBasis
        push!(b_qp, ϕ)
        ext._release_hoststaged!(b_qp)
        @test b_qp.released && b_qp.host_buf.freed && isempty(b_qp.stage_ring)
        @test Array(KrylovKit.flatstorage(ϕ)) == ϕ_ref
    end

    @testset "Task 3: BLAS rmul!(Givens), MGS/MGS2, CGS/CGS2/CGSIR/MGSIR parity" begin
        rng = MersenneTwister(404)
        for T in (Float32, Float64, ComplexF32, ComplexF64)
            rtol = (T === Float32 || T === ComplexF32) ? 1e-5 : 1e-13
            d = 16
            V = ℂ^d ← ℂ^d
            vecs = [TensorMap(CuArray(randn(rng, T, d * d)), V) for _ in 1:5]
            b = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2), vecs[1], 6)
            for v in vecs
                push!(b, v)
            end
            # Givens rotation with complex s (when T <: Complex)
            c = real(T)(0.6)
            s = T <: Complex ? T(0.6, 0.5291502622129182) : T(0.8)
            for (i1, i2) in ((1, 3), (4, 2), (2, 2))
                b_g = KrylovKit.copy_basis(b)
                q1_0 = Array(b_g[i1].data)
                q2_0 = Array(b_g[i2].data)
                G = LinearAlgebra.Givens(i1, i2, c, s)
                rmul!(b_g, G)
                if i1 != i2
                    @test Array(b_g[i1].data) ≈ c .* q1_0 .- conj(s) .* q2_0 rtol = rtol
                    @test Array(b_g[i2].data) ≈ s .* q1_0 .+ c .* q2_0 rtol = rtol
                else
                    # Match scalar reference loop for degenerate i1 == i2 (reads a = q1[i] = q2[i],
                    # writes q1[i] then overwrites same slot with q2[i] = s*a + c*a)
                    q2_exp = s .* q1_0 .+ c .* q1_0
                    @test Array(b_g[i1].data) ≈ q2_exp rtol = rtol
                end
                ext._release_hoststaged!(b_g)
            end
            ext._release_hoststaged!(b)
        end

        # All orthogonalizers match OrthonormalBasis on ComplexF64 (<= 1e-12)
        d = 24
        V = ℂ^d ← ℂ^d
        rng_o = MersenneTwister(505)
        A_mat = randn(rng_o, ComplexF64, d * d, d * d)
        A_mat = 0.5 * (A_mat + A_mat') + 60.0 * I
        A_cu = CuArray(A_mat)
        op(x) = TensorMap(A_cu * x.data, V)
        x0 = TensorMap(CuArray(randn(rng_o, ComplexF64, d * d)), V)

        for orth in (
                ClassicalGramSchmidt(),
                ClassicalGramSchmidt2(),
                ClassicalGramSchmidtIR(),
                ModifiedGramSchmidt(),
                ModifiedGramSchmidt2(),
                ModifiedGramSchmidtIR(),
            )
            alg_ref = GMRES(; tol = 1e-13, krylovdim = 10, maxiter = 30, orth = orth)
            alg_hs = GMRES(;
                tol = 1e-13, krylovdim = 10, maxiter = 30, orth = orth,
                basis = HostStagedBasisSpec(; threshold = 0, pool_slots = 2),
            )
            sol_ref, info_ref = linsolve(op, x0, x0, alg_ref)
            sol_hs, info_hs = linsolve(op, x0, x0, alg_hs)
            @test info_ref.converged == 1 && info_hs.converged == 1
            rel = norm(Array(sol_hs.data) - Array(sol_ref.data)) / norm(Array(sol_ref.data))
            @test rel <= 1e-12
        end

        # Arnoldi & Lanczos parity <= 1e-12 rel
        for (make_alg, name) in (
                (b -> Arnoldi(; tol = 1e-13, krylovdim = 16, maxiter = 40, basis = b), "Arnoldi"),
                (b -> Lanczos(; tol = 1e-13, krylovdim = 16, maxiter = 40, basis = b), "Lanczos"),
            )
            vals_ref, _, info_ref = eigsolve(op, x0, 2, :SR, make_alg(OrthonormalBasisSpec()))
            vals_hs, _, info_hs = eigsolve(op, x0, 2, :SR, make_alg(HostStagedBasisSpec(; threshold = 0, pool_slots = 2)))
            @test info_ref.converged >= 2 && info_hs.converged >= 2
            @test abs(vals_hs[1] - vals_ref[1]) / abs(vals_ref[1]) <= 1e-12
            @test abs(vals_hs[2] - vals_ref[2]) / abs(vals_ref[2]) <= 1e-12
        end

        # Direct SU(2)-weighted CGS2 & MGSIR orthonormality
        Vs = SU2Space(0 => 2, 1 // 2 => 3, 1 => 2) ← SU2Space(0 => 2, 1 // 2 => 2, 1 => 1)
        svecs = [Adapt.adapt(CuArray, randn(ComplexF64, Vs)) for _ in 1:4]
        for orth in (ClassicalGramSchmidt2(), ModifiedGramSchmidtIR())
            b_s = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2), svecs[1], 5)
            v1 = copy(svecs[1]); normalize!(v1); push!(b_s, v1)
            for j in 2:4
                vj = copy(svecs[j])
                c = zeros(ComplexF64, length(b_s))
                vj, c = KrylovKit.orthogonalize!!(vj, b_s, c, orth)
                normalize!(vj)
                push!(b_s, vj)
            end
            cols = [ext._hs_copy_owned_col(b_s, i) for i in 1:4]
            G = [inner(cols[i], cols[j]) for i in 1:4, j in 1:4]
            @test G ≈ Matrix{ComplexF64}(I, 4, 4) atol = 1e-12
            ext._release_hoststaged!(b_s)
        end
    end

    @testset "Task 4: Cross-stream async D2H ordering & source lifetime safety" begin
        rng = MersenneTwister(606)
        n = 512 * 512 # 4 MiB ComplexF64 so D2H takes non-trivial time
        V = ℂ^512 ← ℂ^512
        b = KrylovKit.allocate_basis(HostStagedBasisSpec(; threshold = 0, pool_slots = 2), TensorMap(CUDA.zeros(ComplexF64, n), V), 6)

        # 1. Overwrite source immediately after push! on compute stream
        v = TensorMap(CuArray(randn(rng, ComplexF64, n)), V)
        v_ref = Array(v.data)
        push!(b, v)
        fill!(v.data, ComplexF64(999.0, -999.0))
        @test Array(b[1].data) == v_ref

        # 2. Free source immediately after push! and reuse GPU memory with sentinel data
        v_tmp = TensorMap(CuArray(randn(rng, ComplexF64, n)), V)
        v_tmp_ref = Array(v_tmp.data)
        push!(b, v_tmp)
        CUDA.unsafe_free!(v_tmp.data)
        junk = CUDA.fill(ComplexF64(-123.0, 456.0), n)
        @test Array(b[2].data) == v_tmp_ref
        CUDA.unsafe_free!(junk)

        # 3. setindex!, setscaled! (0, 1, α), pushscaled!, truncate!, pop!, popfirst!
        v2 = TensorMap(CuArray(randn(rng, ComplexF64, n)), V)
        v2_ref = Array(v2.data)
        b[1] = v2
        fill!(v2.data, zero(ComplexF64))
        @test Array(b[1].data) == v2_ref

        v3 = TensorMap(CuArray(randn(rng, ComplexF64, n)), V)
        v3_ref = Array(v3.data)
        KrylovKit.setscaled!(b, 2, v3, ComplexF64(2.5, -0.5))
        @test Array(b[2].data) ≈ ComplexF64(2.5, -0.5) .* v3_ref rtol = 1e-13
        KrylovKit.setscaled!(b, 2, v3, 0.0)
        @test all(iszero, Array(b[2].data))

        KrylovKit.pushscaled!(b, v3, 1.0)
        fill!(v3.data, ComplexF64(7.0, 7.0))
        @test Array(b[3].data) == v3_ref

        p_last = pop!(b)
        @test Array(p_last.data) == v3_ref
        p_first = popfirst!(b)
        @test Array(p_first.data) == v2_ref
        @test length(b) == 1

        # 4. E3 scratch fast-path: orthogonalize!! -> pushscaled!(α != 1) -> last(b)
        #    commits directly on host (0 extra D2H) and scales on device (0 extra H2D).
        v4 = TensorMap(CuArray(randn(rng, ComplexF64, n)), V)
        c4 = zeros(ComplexF64, length(b))
        v4, c4 = KrylovKit.orthogonalize!!(v4, b, c4, ModifiedGramSchmidt2())
        v4_orth_ref = Array(v4.data)
        α4 = ComplexF64(0.5, -0.25)
        ext._HS_TRACE_BYTES[] = true
        ext._reset_hs_counters!()
        try
            KrylovKit.pushscaled!(b, v4, α4)
            v4_cached = b[length(b)]
            @test ext._HS_D2H_BYTES[] == 0
            @test ext._HS_H2D_BYTES[] == 0
            @test Array(v4_cached.data) ≈ α4 .* v4_orth_ref rtol = 1e-13
        finally
            ext._HS_TRACE_BYTES[] = false
        end
        @test Array(ext._hs_copy_owned_col(b, length(b)).data) ≈ α4 .* v4_orth_ref rtol = 1e-13

        # Verify shared copy stream was created
        @test !isnothing(ext._peek_host_env_copy_stream(b.ctx_id))
        ext._release_hoststaged!(b)
    end

    @testset "Task 5: HostEnvStorage bounded chunked pinned staging (> max_bytes)" begin
        rng = MersenneTwister(707)
        # 512 KiB tensor with 64 KiB cap => 8 chunks per H2D / D2H
        V = ℂ^256 ← ℂ^128
        h_src = TensorMap(randn(rng, ComplexF64, 256, 128), V)
        h_ref = copy(h_src.data)
        d_buf = TensorMap(CuArray(zeros(ComplexF64, 256, 128)), V)
        h_dst = TensorMap(zeros(ComplexF64, 256, 128), V)

        old_override = ext._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[]
        slots = [h_src]
        is_host_registered = (v, ctx_id) -> begin
            ptr = GC.@preserve v UInt(pointer(v))
            nb = sizeof(v)
            @lock ext._HOST_ENV_REG_LOCK begin
                r = get(ext._HOST_ENV_REG_MAP, (ctx_id, ptr), nothing)
                r !== nothing && r.data_ref.value === v && r.nbytes == nb && !r.unregistered
            end
        end
        try
            ext._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = 64 * 1024
            cache = ext._get_dev_cache(slots, typeof(d_buf))
            @lock cache.lock begin
                ext._copy_host_to_dev_sync_locked!(cache, d_buf, h_src)
            end
            @test Array(d_buf.data) == h_ref
            # Accept either Path A (`cuMemHostRegister` direct DMA) or chunked `sync_pinned`.
            @test is_host_registered(h_src.data, cache.ctx_id) || !isnothing(cache.sync_pinned)
            if !isnothing(cache.sync_pinned)
                @test length(cache.sync_pinned.data) == 64 * 1024
            end

            @lock cache.lock begin
                ext._copy_dev_to_host_sync_locked!(cache, h_dst, d_buf)
            end
            @test h_dst.data == h_ref
            @test is_host_registered(h_dst.data, cache.ctx_id) || !isnothing(cache.sync_pinned)
            if !isnothing(cache.sync_pinned)
                @test length(cache.sync_pinned.data) == 64 * 1024
            end

            ext._clear_dev_slot_cache!(cache; free = true, sync_pf = true)
            @test isnothing(cache.sync_pinned)
        finally
            ext._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = old_override
            MPSKit.reclaim_gpu_caches!()
        end
    end

    _fast_tests || @testset "Mid-size GMRES benchmark & chunked-pinned vs pageable bandwidth" begin
        rng = MersenneTwister(808)
        d = 1024 # vector size = 1M ComplexF64 = 16 MiB
        n = d * d
        V = ℂ^d ← ℂ^d
        diag_a = CuArray(ComplexF64.(range(1.0, 5.0; length = n)))
        # Simple non-trivial linear op (diagonal + scaled shift)
        op(x) = TensorMap(diag_a .* x.data, V)
        x0 = TensorMap(CuArray(randn(rng, ComplexF64, n)), V)
        alg_hs = GMRES(; tol = 1e-10, krylovdim = 12, maxiter = 30, basis = HostStagedBasisSpec(; threshold = 0, pool_slots = 2))
        alg_or = GMRES(; tol = 1e-10, krylovdim = 12, maxiter = 30, basis = OrthonormalBasisSpec())
        # Warmup
        linsolve(op, x0, x0, alg_hs)
        linsolve(op, x0, x0, alg_or)
        CUDA.synchronize()
        t_hs = @elapsed (sol_hs, info_hs) = linsolve(op, x0, x0, alg_hs)
        CUDA.synchronize()
        t_or = @elapsed (sol_or, info_or) = linsolve(op, x0, x0, alg_or)
        CUDA.synchronize()
        rel = norm(Array(sol_hs.data) - Array(sol_or.data)) / norm(Array(sol_or.data))
        @test rel <= 1e-10
        println("[M11 bench] GMRES 16 MiB x K=12: HostStaged=$(round(t_hs * 1e3; digits = 1)) ms (numops=$(info_hs.numops), numiter=$(info_hs.numiter)), Orthonormal=$(round(t_or * 1e3; digits = 1)) ms (numops=$(info_or.numops), numiter=$(info_or.numiter)), rel=$rel")

        # 128 MiB H2D / D2H: double-buffered chunked pinned (64 MiB cap) vs single-shot pinned (128 MiB) vs pageable (cap=1)
        nb_vec = 128 * 1024 * 1024 ÷ sizeof(ComplexF64)
        V_big = ℂ^(nb_vec ÷ 1024) ← ℂ^1024
        h_big = TensorMap(randn(rng, ComplexF64, nb_vec), V_big)
        d_big = TensorMap(CuArray(zeros(ComplexF64, nb_vec)), V_big)
        slots_big = [h_big]
        old_ov = ext._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[]
        try
            # Chunked pinned (64 MiB cap, 2x4 MiB pipeline)
            ext._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = 64 * 1024 * 1024
            c_pin = ext._get_dev_cache(slots_big, typeof(d_big))
            @lock c_pin.lock ext._copy_host_to_dev_sync_locked!(c_pin, d_big, h_big)
            t_h2d_pin = @elapsed (@lock c_pin.lock ext._copy_host_to_dev_sync_locked!(c_pin, d_big, h_big))
            t_d2h_pin = @elapsed (@lock c_pin.lock ext._copy_dev_to_host_sync_locked!(c_pin, h_big, d_big))
            ext._clear_dev_slot_cache!(c_pin; free = true, sync_pf = true)

            # Single-shot pinned (256 MiB cap => un-chunked)
            ext._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = 256 * 1024 * 1024
            c_1shot = ext._get_dev_cache(slots_big, typeof(d_big))
            @lock c_1shot.lock ext._copy_host_to_dev_sync_locked!(c_1shot, d_big, h_big)
            t_h2d_1s = @elapsed (@lock c_1shot.lock ext._copy_host_to_dev_sync_locked!(c_1shot, d_big, h_big))
            t_d2h_1s = @elapsed (@lock c_1shot.lock ext._copy_dev_to_host_sync_locked!(c_1shot, h_big, d_big))
            ext._clear_dev_slot_cache!(c_1shot; free = true, sync_pf = true)

            # Pageable (cap = 1)
            ext._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = 1
            c_pg = ext._get_dev_cache(slots_big, typeof(d_big))
            @lock c_pg.lock ext._copy_host_to_dev_sync_locked!(c_pg, d_big, h_big)
            t_h2d_pg = @elapsed (@lock c_pg.lock ext._copy_host_to_dev_sync_locked!(c_pg, d_big, h_big))
            t_d2h_pg = @elapsed (@lock c_pg.lock ext._copy_dev_to_host_sync_locked!(c_pg, h_big, d_big))
            ext._clear_dev_slot_cache!(c_pg; free = true, sync_pf = true)

            println("[M11 bench] 128 MiB H2D: piped-chunked=$(round(t_h2d_pin * 1e3; digits = 1)) ms ($(round(0.125 / t_h2d_pin; digits = 2)) GB/s), 1shot-pinned=$(round(t_h2d_1s * 1e3; digits = 1)) ms ($(round(0.125 / t_h2d_1s; digits = 2)) GB/s), pageable=$(round(t_h2d_pg * 1e3; digits = 1)) ms ($(round(0.125 / t_h2d_pg; digits = 2)) GB/s)")
            println("[M11 bench] 128 MiB D2H: piped-chunked=$(round(t_d2h_pin * 1e3; digits = 1)) ms ($(round(0.125 / t_d2h_pin; digits = 2)) GB/s), 1shot-pinned=$(round(t_d2h_1s * 1e3; digits = 1)) ms ($(round(0.125 / t_d2h_1s; digits = 2)) GB/s), pageable=$(round(t_d2h_pg * 1e3; digits = 1)) ms ($(round(0.125 / t_d2h_pg; digits = 2)) GB/s)")
        finally
            ext._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = old_ov
            MPSKit.reclaim_gpu_caches!()
        end
    end
end
