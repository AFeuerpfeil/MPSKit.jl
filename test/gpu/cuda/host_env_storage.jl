using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using TensorKit
using TensorOperations
using BlockTensorKit
using BlockTensorKit: nonzero_values
using VectorInterface
using MPSKit
using MPSKit: HostEnvStorage, MemoryStorage, DiskStorage, compact_environments!, inbuffer

const CuVecF32 = CuVector{Float32, CUDA.DeviceMemory}
const CuVecCF32 = CuVector{ComplexF32, CUDA.DeviceMemory}

_blocks(t::TensorMap) = (t,)
_blocks(t::AbstractBlockTensorMap) = collect(nonzero_values(t))

function _make_nnn_ham_cpu(rng, L, P, ::Type{T}) where {T}
    pairs_nnn = [(i, i + 1) for i in 1:(L - 1)] ∪ [(i, i + 2) for i in 1:(L - 2)]
    h2 = randn(rng, T, P ⊗ P ← P ⊗ P)
    h2 = (h2 + h2') / T(2)
    return FiniteMPOHamiltonian(fill(P, L), p => h2 for p in pairs_nnn)
end

function _make_random_mpo_cpu(rng, L, P, D_mpo, ::Type{T}) where {T}
    V1 = P isa ComplexSpace ? ℂ^1 : U1Space(0 => 1)
    Vs = [i == 1 || i == L + 1 ? V1 : D_mpo for i in 1:(L + 1)]
    Ws = [randn(rng, T, Vs[i] ⊗ P ← P ⊗ Vs[i + 1]) * T(0.25) for i in 1:L]
    return FiniteMPO(Ws)
end

@testset "CUDA HostEnvStorage" begin
    CUDA.allowscalar(false)
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)

    @testset "Zero Ambiguities" begin
        ambs = Test.detect_ambiguities(
            VectorInterface, TensorOperations, TensorKit, MPSKit.BlockTensorKit, MPSKit, ext_cuda
        )
        ext_ambs = [p for p in ambs if any(m -> m.module === ext_cuda, p)]
        @test isempty(ext_ambs)
    end

    disk_modes = MPSKit.REFCOUNTED_MMAP ? (false, true) : (false,)

    @testset "Slot storage, @inferred CuArray returns, 2-slot cache cap & graph bypass (disk = $disk)" for disk in disk_modes
        L = 8
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 2, 1 => 4, 2 => 4, 3 => 2)
        R = U1Space(4 => 1)
        rng = MersenneTwister(101)
        H_cpu = _make_nnn_ham_cpu(rng, L, P, Float32)
        ψ_cpu = FiniteMPS(randn, Float32, L, P, D; right = R)
        O_cpu = _make_random_mpo_cpu(rng, L, ℂ^2, ℂ^3, Float32)
        ψ_triv_cpu = FiniteMPS(randn, Float32, L, ℂ^2, ℂ^6)

        H_gpu = adapt(CuVecF32, H_cpu)
        ψ_gpu = adapt(CuVecF32, ψ_cpu)
        O_gpu = adapt(CuVecF32, O_cpu)
        ψ_triv_gpu = adapt(CuVecF32, ψ_triv_cpu)

        for (label, ψg, Og) in (("FiniteMPOHamiltonian", ψ_gpu, H_gpu), ("FiniteMPO", ψ_triv_gpu, O_gpu))
            MPSKit.reclaim_gpu_caches!()
            envs_mem = environments(ψg, Og, ψg; storage = MemoryStorage())
            envs_host = environments(ψg, Og, ψg; storage = HostEnvStorage(; disk))

            @test envs_host.storage isa HostEnvStorage
            @test isnothing(envs_host.halves)
            @test fieldtype(typeof(envs_host), :halves) === Nothing
            # All stored slots live on host (Vector-backed), never CuArray
            @test all(t -> TensorKit.storagetype(t) <: Vector, envs_host.GLs)
            @test all(t -> TensorKit.storagetype(t) <: Vector, envs_host.GRs)

            # Query all sites: @inferred concrete CuArray return types, parity vs MemoryStorage
            for i in 1:L
                gl = @inferred MPSKit.leftenv(envs_host, i, ψg)
                gr = @inferred MPSKit.rightenv(envs_host, i, ψg)
                @test TensorKit.storagetype(gl) <: CuVector{Float32, CUDA.DeviceMemory}
                @test TensorKit.storagetype(gr) <: CuVector{Float32, CUDA.DeviceMemory}
                gl_ref = MPSKit.leftenv(envs_mem, i, ψg)
                gr_ref = MPSKit.rightenv(envs_mem, i, ψg)
                @test norm(gl - gl_ref) ≤ 1.0f-3 * max(1.0f0, norm(gl_ref))
                @test norm(gr - gr_ref) ≤ 1.0f-3 * max(1.0f0, norm(gr_ref))
            end

            # Fixed 2-slot cap per container (`GLs` and `GRs`)
            @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 2

            # CUDA Graph capture bypasses operators aliasing staged HostEnvStorage pointers
            op_raw = MPSKit.AC_hamiltonian(1, ψg, Og, ψg, envs_host; prepare = false)
            @test !MPSKit._can_graph_capture_instance(op_raw, ψg.AC[1])
            @test MPSKit.graph_captured_operator(op_raw, ψg.AC[1]) === op_raw
            op_c = MPSKit.C_hamiltonian(2, ψg, Og, ψg, envs_host; prepare = false)
            @test !MPSKit._can_graph_capture_instance(op_c, ψg.C[2])
            @test MPSKit.graph_captured_operator(op_c, ψg.C[2]) === op_c

            # ProjectionDerivativeOperator bypasses CUDA Graph capture (Fix 5; run on ComplexSpace
            # to avoid redundant 4-leg U1Space TransferMatrix compilation while still covering disk=false/true)
            if label == "FiniteMPO"
                P_op = MPSKit.ProjectionOperator(ψg)
                envs_proj = environments(ψg, P_op; storage = HostEnvStorage(; disk))
                op_proj = MPSKit.AC_hamiltonian(2, ψg, P_op, ψg, envs_proj; prepare = false)
                @test op_proj isa MPSKit.ProjectionDerivativeOperator
                @test !MPSKit._can_graph_capture_instance(op_proj, ψg.AC[2])
                @test MPSKit.graph_captured_operator(op_proj, ψg.AC[2]) === op_proj
                compact_environments!(envs_proj; force = true)
            end

            # compact! clears staged GPU caches (and moves host slots to mmap for disk=true)
            compacted = compact_environments!(envs_host; force = true)
            @test compacted == disk
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
            if disk
                @test all(t -> all(b -> inbuffer(b, envs_host.storage.backing.buffer), _blocks(t)), envs_host.GLs)
                @test all(t -> all(b -> inbuffer(b, envs_host.storage.backing.buffer), _blocks(t)), envs_host.GRs)
            end

            # `show` inspects host slot spaces without triggering any H2D staging
            @test occursin("GL[1]:", sprint(show, MIME"text/plain"(), envs_host))
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

            # Re-querying after compaction restores exact GPU values
            @test norm(MPSKit.leftenv(envs_host, L, ψg) - MPSKit.leftenv(envs_mem, L, ψg)) ≤
                1.0f-3 * max(1.0f0, norm(MPSKit.leftenv(envs_mem, L, ψg)))
            MPSKit.reclaim_gpu_caches!()
            @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        end
    end

    @testset "GPU DMRG2, TDVP, TDVP2 parity vs MemoryStorage (disk = $disk)" for disk in disk_modes
        L = 6
        rng = MersenneTwister(2026)
        P = U1Space(0 => 1, 1 => 1)
        D_init = U1Space(0 => 1, 1 => 2, 2 => 2, 3 => 1)
        R = U1Space(3 => 1)
        H_gpu = adapt(CuVecF32, _make_nnn_ham_cpu(rng, L, P, Float32))
        ψ₀_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, P, D_init; right = R))

        # DMRG2 (with bond growth)
        alg_dmrg2 = DMRG2(; maxiter = 3, verbosity = 0, tol = 1.0f-5, trunc = truncrank(12))
        ψ_m, e_m, = find_groundstate(copy(ψ₀_gpu), H_gpu, alg_dmrg2, environments(ψ₀_gpu, H_gpu, ψ₀_gpu; storage = MemoryStorage()))
        ψ_h, e_h, = find_groundstate(copy(ψ₀_gpu), H_gpu, alg_dmrg2, environments(ψ₀_gpu, H_gpu, ψ₀_gpu; storage = HostEnvStorage(; disk)))
        @test e_h.storage isa HostEnvStorage
        @test isnothing(e_h.halves)
        @test all(t -> TensorKit.storagetype(t) <: Vector, e_h.GLs)
        @test all(t -> TensorKit.storagetype(t) <: Vector, e_h.GRs)
        E_m = real(expectation_value(ψ_m, H_gpu, e_m))
        E_h = real(expectation_value(ψ_h, H_gpu, e_h))
        @test isapprox(E_h, E_m; rtol = 1.0f-3, atol = 1.0f-3)
        @test abs(dot(ψ_m, ψ_h)) ≈ norm(ψ_m) * norm(ψ_h) rtol = 1.0f-2

        # TDVP & TDVP2 (complex state for real-time evolution)
        H_cf32 = adapt(CuVecCF32, _make_nnn_ham_cpu(MersenneTwister(303), L, P, ComplexF32))
        ψ_cf32 = adapt(CuVecCF32, FiniteMPS(randn, ComplexF32, L, P, D_init; right = R))
        for (name, alg_t) in (
                "TDVP" => TDVP(),
                "TDVP2" => TDVP2(; trunc = truncrank(12)),
            )
            ψ_tm, e_tm = copy(ψ_cf32), environments(ψ_cf32, H_cf32, ψ_cf32; storage = MemoryStorage())
            ψ_th, e_th = copy(ψ_cf32), environments(ψ_cf32, H_cf32, ψ_cf32; storage = HostEnvStorage(; disk))
            for n in 0:1
                ψ_tm, e_tm = timestep(ψ_tm, H_cf32, 0.05f0 * n, 0.05f0, alg_t, e_tm)
                ψ_th, e_th = timestep(ψ_th, H_cf32, 0.05f0 * n, 0.05f0, alg_t, e_th)
            end
            @test e_th.storage isa HostEnvStorage
            @test all(t -> TensorKit.storagetype(t) <: Vector, e_th.GLs)
            @test isapprox(
                real(expectation_value(ψ_th, H_cf32, e_th)),
                real(expectation_value(ψ_tm, H_cf32, e_tm));
                rtol = 1.0f-3, atol = 1.0f-3,
            )
            @test abs(dot(ψ_tm, ψ_th)) ≈ norm(ψ_tm) * norm(ψ_th) rtol = 1.0f-2
        end
    end

    @testset "GPU EffectiveExcitationHamiltonian parity (disk = $disk, $label)" for disk in disk_modes, (label, T_gs, T_qp) in (
            ("U1 Float32", Float32, Float32),
            ("U1 Mixed F32gs+CF32qp", Float32, ComplexF32),
        )
        L = 6
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 2, 1 => 4, 2 => 4, 3 => 2)
        R = U1Space(3 => 1)
        H_cpu = _make_nnn_ham_cpu(MersenneTwister(123), L, P, T_gs)
        ψ_cpu = FiniteMPS(randn, T_gs, L, P, D; right = R)
        ϕ_cpu = LeftGaugedQP(randn, ψ_cpu, ψ_cpu; sector = U1Irrep(0))
        if T_qp !== T_gs
            ϕ_cpu = LeftGaugedQP(
                ϕ_cpu.left_gs, ϕ_cpu.right_gs, ϕ_cpu.VLs,
                [TensorMap(T_qp.(x.data), space(x)) for x in ϕ_cpu.Xs], ϕ_cpu.momentum,
            )
        end
        CuV_gs = CuVector{T_gs, CUDA.DeviceMemory}
        CuV_qp = CuVector{T_qp, CUDA.DeviceMemory}
        H_gpu = adapt(CuV_gs, H_cpu)
        ψ_gpu = adapt(CuV_gs, ψ_cpu)
        ϕ_gpu = LeftGaugedQP(ψ_gpu, ψ_gpu, adapt.(CuV_gs, ϕ_cpu.VLs), adapt.(CuV_qp, ϕ_cpu.Xs), ϕ_cpu.momentum)

        envs_mem = environments(ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage())
        envs_host = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(; disk))
        E_mem = MPSKit.effective_excitation_renormalization_energy(H_gpu, ϕ_gpu, envs_mem, envs_mem)
        E_host = MPSKit.effective_excitation_renormalization_energy(H_gpu, ϕ_gpu, envs_host, envs_host)
        @test maximum(abs, E_host .- E_mem) ≤ 1.0f-3 * max(1.0f0, maximum(abs, E_mem))

        Heff_mem = MPSKit.EffectiveExcitationHamiltonian(H_gpu, envs_mem, envs_mem, E_mem; storage = MemoryStorage())
        Heff_host = MPSKit.EffectiveExcitationHamiltonian(H_gpu, envs_host, envs_host, E_host)
        @test Heff_host.storage isa HostEnvStorage

        y_mem = Heff_mem(ϕ_gpu; scheduler = MPSKit.DynamicScheduler())
        y_host1 = Heff_host(ϕ_gpu; scheduler = MPSKit.DynamicScheduler())
        y_host2 = Heff_host(ϕ_gpu; scheduler = MPSKit.DynamicScheduler())
        CUDA.synchronize()

        # HostEnvStorage streams GBL in O(1) (`left === nothing`, `free_gbl = true`) while keeping
        # `rightBenvs` in host `Vector` storage.
        @test isnothing(Heff_host.scratch.left)
        @test Heff_host.scratch.envs.storage isa HostEnvStorage
        @test all(t -> TensorKit.storagetype(t) <: Vector, Heff_host.scratch.envs.rightBenvs)

        max_err = maximum(1:L) do i
            maximum(abs, Array(y_host2.Xs[i].data) .- Array(y_mem.Xs[i].data))
        end
        rel_err = max_err / max(1.0f-6, maximum(x -> norm(Array(x.data)), y_mem.Xs))
        @test rel_err < 1.0f-3

        MPSKit.release!(Heff_mem)
        MPSKit.release!(Heff_host)
    end

    @testset "GPU VRAM footprint: HostEnvStorage vs MemoryStorage" begin
        L = 24
        P = ℂ^2
        D = ℂ^32
        rng = MersenneTwister(999)
        H_gpu = adapt(CuVecF32, _make_nnn_ham_cpu(rng, L, P, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, P, D))
        alg = DMRG2(; maxiter = 1, verbosity = 0, tol = 1.0f-4, trunc = truncrank(32))

        # Warm up transfer kernels / cuTENSOR plans once before measuring VRAM deltas
        let ψ_w = copy(ψ_gpu), e_w = environments(ψ_w, H_gpu, ψ_w; storage = HostEnvStorage())
            MPSKit.leftenv(e_w, 2, ψ_w)
            MPSKit.rightenv(e_w, L - 1, ψ_w)
            compact_environments!(e_w; force = true)
        end

        function _measure_env_vram(storage)
            MPSKit.reclaim_gpu_caches!()
            GC.gc(true)
            CUDA.reclaim()
            CUDA.synchronize()
            base_bytes = Int(CUDA.used_memory())
            ψ_loc = copy(ψ_gpu)
            envs = environments(ψ_loc, H_gpu, ψ_loc; storage)
            peak_bytes = 0
            # Fill all left and right environments across the L-site chain
            for i in 1:L
                MPSKit.leftenv(envs, i, ψ_loc)
                peak_bytes = max(peak_bytes, Int(CUDA.used_memory()) - base_bytes)
            end
            for i in L:-1:1
                MPSKit.rightenv(envs, i, ψ_loc)
                peak_bytes = max(peak_bytes, Int(CUDA.used_memory()) - base_bytes)
            end
            CUDA.synchronize()
            GC.gc(true)
            steady_bytes = GC.@preserve envs Int(CUDA.used_memory()) - base_bytes
            compact_environments!(envs; force = true)
            CUDA.synchronize()
            GC.gc(true)
            post_compact_bytes = GC.@preserve envs Int(CUDA.used_memory()) - base_bytes
            return steady_bytes, peak_bytes, post_compact_bytes, envs
        end

        steady_mem, peak_mem, post_mem, envs_mem = _measure_env_vram(MemoryStorage())
        steady_host, peak_host, post_host, envs_host = _measure_env_vram(HostEnvStorage(; disk = false))
        # HostEnvStorage holds at most 2 GL + 2 GR slots on GPU instead of 2L + 2
        @test steady_host < steady_mem
        @test peak_host < peak_mem
        @test post_host < post_mem
        @test all(t -> TensorKit.storagetype(t) <: Vector, envs_host.GLs)
        @test all(t -> TensorKit.storagetype(t) <: Vector, envs_host.GRs)

        if MPSKit.REFCOUNTED_MMAP
            steady_disk, peak_disk, post_disk, envs_disk = _measure_env_vram(HostEnvStorage(; disk = true))
            @test steady_disk < steady_mem
            @test peak_disk < peak_mem
            @test post_disk < post_mem
            @test all(t -> all(b -> inbuffer(b, envs_disk.storage.backing.buffer), _blocks(t)), envs_disk.GLs)
            @test all(t -> all(b -> inbuffer(b, envs_disk.storage.backing.buffer), _blocks(t)), envs_disk.GRs)
        end

        # Verify DMRG2 sweep completes cleanly on the longer chain with HostEnvStorage
        ψ_res, e_res, = find_groundstate(copy(ψ_gpu), H_gpu, alg, environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage()))
        @test isfinite(real(expectation_value(ψ_res, H_gpu, e_res)))
        MPSKit.reclaim_gpu_caches!()
    end

    @testset "InfiniteMPS + InfiniteMPOHamiltonian HostEnvStorage & serialized sweeps (Fix 2 & Fix 3)" begin
        rng = MersenneTwister(555)
        P = ℂ^2
        D = ℂ^4
        h2 = randn(rng, Float32, P ⊗ P ← P ⊗ P)
        h2 = (h2 + h2') / 2.0f0
        H_inf_cpu = InfiniteMPOHamiltonian([P, P], (1, 2) => h2, (2, 3) => h2)
        ψ_inf_cpu = InfiniteMPS(randn, Float32, [P, P], [D, D]; tol = 1.0f-5)
        H_inf_gpu = adapt(CuVecF32, H_inf_cpu)
        ψ_inf_gpu = adapt(CuVecF32, ψ_inf_cpu)

        # Verify UnionAll BlockTensorMap{TT} maps to host Vector storage
        BT_gpu = BlockTensorKit.blocktensormaptype(ComplexSpace, 2, 1, CuVecF32)
        @test MPSKit._host_tensortype(BT_gpu) === BlockTensorKit.blocktensormaptype(ComplexSpace, 2, 1, Vector{Float32})
        @test MPSKit._like_tensortype(MPSKit._host_tensortype(BT_gpu), CuVecF32) === BT_gpu

        env_kw = (; tol = 1.0f-4, maxiter = 15)
        em = environments(ψ_inf_gpu, H_inf_gpu, ψ_inf_gpu; storage = MemoryStorage(), env_kw...)
        E_ref = real(sum(expectation_value(ψ_inf_gpu, H_inf_gpu, em)))

        for disk in disk_modes
            eh = environments(ψ_inf_gpu, H_inf_gpu, ψ_inf_gpu; storage = HostEnvStorage(; disk), env_kw...)
            @test eh.storage isa HostEnvStorage
            @test all(t -> TensorKit.storagetype(t) <: Vector, eh.GLs)
            @test all(t -> TensorKit.storagetype(t) <: Vector, eh.GRs)
            gl1 = @inferred MPSKit.leftenv(eh, 1, ψ_inf_gpu)
            gr1 = @inferred MPSKit.rightenv(eh, 1, ψ_inf_gpu)
            @test TensorKit.storagetype(gl1) <: CuVecF32
            @test TensorKit.storagetype(gr1) <: CuVecF32
            E_h = real(sum(expectation_value(ψ_inf_gpu, H_inf_gpu, eh)))
            @test isapprox(E_h, E_ref; rtol = 1.0f-3, atol = 1.0f-3)

            # _env_scheduler serializes multi-site GPU sweeps under HostEnvStorage
            @test MPSKit._env_scheduler(eh, ψ_inf_gpu, MPSKit.DynamicScheduler()) isa MPSKit.SerialScheduler
            f_m, g_m = MPSKit.GrassmannMPS.fg(ψ_inf_gpu, H_inf_gpu, em; scheduler = MPSKit.DynamicScheduler())
            f_h, g_h = MPSKit.GrassmannMPS.fg(ψ_inf_gpu, H_inf_gpu, eh; scheduler = MPSKit.DynamicScheduler())
            @test isapprox(f_h, f_m; rtol = 1.0f-2, atol = 1.0f-2)
            @test maximum(i -> norm(g_h[i] - g_m[i]), 1:2) ≤ 5.0f-2 * max(1.0f0, maximum(norm, g_m))

            alg_v = VUMPS(;
                maxiter = 1, verbosity = 0, tol = 1.0f-3,
                alg_environments = MPSKit.Defaults.alg_environments(; env_kw...),
                alg_gauge = MPSKit.Defaults.alg_gauge(; tol = 1.0f-4, maxiter = 20),
            )
            ψ_v, e_v, = find_groundstate(
                copy(ψ_inf_gpu), H_inf_gpu, alg_v,
                environments(ψ_inf_gpu, H_inf_gpu, ψ_inf_gpu; storage = HostEnvStorage(; disk), env_kw...),
            )
            @test e_v.storage isa HostEnvStorage
            @test all(t -> TensorKit.storagetype(t) <: Vector, e_v.GLs)

            # Infinite TDVP with HostEnvStorage on ComplexF32
            h2c = TensorMap(ComplexF32.(h2.data), space(h2))
            H_ic = adapt(CuVecCF32, InfiniteMPOHamiltonian([P, P], (1, 2) => h2c, (2, 3) => h2c))
            ψ_ic = adapt(CuVecCF32, InfiniteMPS(randn, ComplexF32, [P, P], [D, D]; tol = 1.0f-5))
            e_ic = environments(ψ_ic, H_ic, ψ_ic; storage = HostEnvStorage(; disk), env_kw...)
            ψ_ic2, e_ic2 = timestep(copy(ψ_ic), H_ic, 0.0f0, 0.02f0, TDVP(; tolgauge = 1.0e-4, gaugemaxiter = 20), e_ic)
            @test e_ic2.storage isa HostEnvStorage
            @test all(t -> TensorKit.storagetype(t) <: Vector, e_ic2.GLs)
            @test isfinite(real(sum(expectation_value(ψ_ic2, H_ic, e_ic2))))
            compact_environments!(eh; force = true)
            compact_environments!(e_v; force = true)
            compact_environments!(e_ic2; force = true)
        end
        MPSKit.reclaim_gpu_caches!()
    end

    @testset "External caller GPU tensor intact across setslot! evictions (Fix 4)" begin
        L = 8
        rng = MersenneTwister(404)
        O_gpu = adapt(CuVecF32, _make_random_mpo_cpu(rng, L, ℂ^2, ℂ^3, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, ℂ^2, ℂ^6))
        envs = environments(ψ_gpu, O_gpu, ψ_gpu; storage = HostEnvStorage())
        for i in 1:L
            MPSKit.leftenv(envs, i, ψ_gpu)
        end

        # Caller-owned external GPU tensor at interior site 3 (same space as sites 4, 5, 6)
        x_ext = scale!(copy(MPSKit.leftenv(envs, 3, ψ_gpu)), 3.5f0)
        x_ref = Array(x_ext.data)
        ret = MPSKit.setslot!(envs.storage, envs.GLs, 3, x_ext)
        @test ret !== x_ext

        # Trigger same-space evictions (sites 4, 5, 6) -> must NOT overwrite `x_ext` in place
        for s in (4, 5, 6)
            MPSKit.leftenv(envs, s, ψ_gpu)
        end
        CUDA.synchronize()
        @test Array(x_ext.data) == x_ref

        # Trigger different-space eviction (site 1 boundary space) + compact! + reclaim -> must NOT free `x_ext`
        MPSKit.leftenv(envs, 1, ψ_gpu)
        compact_environments!(envs; force = true)
        MPSKit.reclaim_gpu_caches!()
        CUDA.synchronize()
        @test Array(x_ext.data) == x_ref

        # Re-reading site 3 from host matches `x_ref`
        @test Array(MPSKit.leftenv(envs, 3, ψ_gpu).data) == x_ref
        MPSKit.reclaim_gpu_caches!()
    end

    @testset "Multi-threaded concurrent leftenv stress test (Fix 3)" begin
        L = 12
        rng = MersenneTwister(3030)
        H_gpu = adapt(CuVecF32, _make_nnn_ham_cpu(rng, L, ℂ^2, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, ℂ^2, ℂ^6))
        envs_mem = environments(ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage())
        envs_host = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())
        # Pre-populate all sites so concurrent threads stress `_DevSlotCache` hits & evictions
        ref_norms = [norm(MPSKit.leftenv(envs_mem, i, ψ_gpu)) for i in 1:L]
        for i in 1:L
            MPSKit.leftenv(envs_host, i, ψ_gpu)
        end
        CUDA.synchronize()

        nworkers = max(4, Threads.nthreads())
        ok = fill(false, nworkers)
        Threads.@threads for tid in 1:nworkers
            good = true
            for round in 1:4
                for idx in 1:L
                    site = mod1(idx + tid + round, L)
                    gl = MPSKit.leftenv(envs_host, site, ψ_gpu)
                    nval = norm(gl)
                    if !isapprox(nval, ref_norms[site]; rtol = 1.0f-3, atol = 1.0f-4)
                        good = false
                    end
                end
            end
            ok[tid] = good
        end
        @test all(ok)
        compact_environments!(envs_host; force = true)
        MPSKit.reclaim_gpu_caches!()
    end

    @testset "Unconditional dead-WeakRef cache pruning (< 16 entries, Fix 6)" begin
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        rng = MersenneTwister(606)
        O_gpu = adapt(CuVecF32, _make_random_mpo_cpu(rng, 4, ℂ^2, ℂ^2, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, 4, ℂ^2, ℂ^4))

        @noinline function _populate_and_drop!(ψg, Og)
            e = environments(ψg, Og, ψg; storage = HostEnvStorage())
            MPSKit.leftenv(e, 2, ψg)
            return nothing
        end

        _populate_and_drop!(ψ_gpu, O_gpu)
        @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 1
        GC.gc(true); GC.gc(true)

        # Creating 1 new HostEnvStorage env (< 16 total) immediately prunes the dead WeakRef entry
        e_live = environments(ψ_gpu, O_gpu, ψ_gpu; storage = HostEnvStorage())
        MPSKit.leftenv(e_live, 2, ψ_gpu)
        @test length(ext_cuda._HOST_ENV_DEV_CACHES) == 1
        compact_environments!(e_live; force = true)
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
    end

    @testset "Idle-only reclaim preserves active HostEnvStorage slots & OOM helper" begin
        MPSKit.reclaim_gpu_caches!()
        L = 6
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 1, 1 => 3, 2 => 3, 3 => 1)
        R = U1Space(3 => 1)
        rng = MersenneTwister(909)
        H_gpu = adapt(CuVecF32, _make_nnn_ham_cpu(rng, L, P, Float32))
        ψ_gpu = adapt(CuVecF32, FiniteMPS(randn, Float32, L, P, D; right = R))
        envs_mem = environments(ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage())
        envs_host = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())

        gl_ref = MPSKit.leftenv(envs_mem, 3, ψ_gpu)
        gl_live = @inferred MPSKit.leftenv(envs_host, 3, ψ_gpu)
        ctx = CUDA.context()
        cid = ext_cuda._gemm_ctx_id(ctx)
        a1, a2 = ext_cuda._checkout_alloc_pair!(ext_cuda._EXCI_ALLOC_POOL, ext_cuda._EXCI_ALLOC_LOCK, cid, CUDA.DeviceMemory)
        ext_cuda._checkin_alloc_pair!(ext_cuda._EXCI_ALLOC_POOL, ext_cuda._EXCI_ALLOC_LOCK, ctx, cid, CUDA.DeviceMemory, a1, a2)
        @test !isempty(ext_cuda._EXCI_ALLOC_POOL)
        @test !isempty(ext_cuda._HOST_ENV_DEV_CACHES)

        ext_cuda._reclaim_for_gpu_oom!(; include_shared_caches = false)
        @test isempty(ext_cuda._EXCI_ALLOC_POOL)
        @test !isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test norm(gl_live - gl_ref) ≤ 1.0f-3 * max(1.0f0, norm(gl_ref))

        # Test full OOM reclaim (including shared caches) also preserves active HostEnvStorage slots
        a1, a2 = ext_cuda._checkout_alloc_pair!(ext_cuda._EXCI_ALLOC_POOL, ext_cuda._EXCI_ALLOC_LOCK, cid, CUDA.DeviceMemory)
        ext_cuda._checkin_alloc_pair!(ext_cuda._EXCI_ALLOC_POOL, ext_cuda._EXCI_ALLOC_LOCK, ctx, cid, CUDA.DeviceMemory, a1, a2)
        ext_cuda._reclaim_for_gpu_oom!(; include_shared_caches = true)
        @test isempty(ext_cuda._EXCI_ALLOC_POOL)
        @test !isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test norm(gl_live - gl_ref) ≤ 1.0f-3 * max(1.0f0, norm(gl_ref))

        # Force eviction across varying bond spaces (sites 1..L) and verify unlocked commit matches MemoryStorage
        for i in 1:L
            gi = @inferred MPSKit.leftenv(envs_host, i, ψ_gpu)
            gr = MPSKit.leftenv(envs_mem, i, ψ_gpu)
            @test norm(gi - gr) ≤ 1.0f-3 * max(1.0f0, norm(gr))
        end

        # Verify `_to_device_like_tensor` matches raw copy and `_alloc_dev_tensor_oom` allocates matching space
        DT = typeof(gl_live)
        ht = envs_host.GLs[3]
        t_raw = ext_cuda._to_device_like_tensor_raw(DT, ht)
        t_wrap = ext_cuda._to_device_like_tensor(DT, ht)
        @test norm(t_wrap - t_raw) == 0.0f0
        t_alloc = ext_cuda._alloc_dev_tensor_oom(DT, space(ht))
        @test space(t_alloc) == space(ht)
        MPSKit._free_temp_gpu_tensor!(t_alloc)
        MPSKit._free_temp_gpu_tensor!(t_raw)
        MPSKit._free_temp_gpu_tensor!(t_wrap)

        # Verify `_set_dev_slot!` and `_zero_dev_slot!` via unlocked `_acquire_dev_dst!`
        gl_set = MPSKit._set_dev_slot!(envs_host.storage, envs_host.GLs, 3, gl_ref)
        @test norm(gl_set - gl_ref) ≤ 1.0f-3 * max(1.0f0, norm(gl_ref))
        z_slot = MPSKit._zero_dev_slot!(envs_host.storage, envs_host.GLs, 4, DT)
        @test norm(z_slot) == 0.0f0

        # Verify `_is_oom_recoverable` respects OutOfGPUMemoryError and rejects unrelated errors
        @test !ext_cuda._is_oom_recoverable(ErrorException("boom"))
        @test ext_cuda._is_oom_recoverable(CUDA.OutOfGPUMemoryError(1))

        # Verify cache epoch bumps on invalidation / clear
        cache_gl = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        ep0 = cache_gl.epoch
        ext_cuda._invalidate_host_env_dev_slot_slow!(envs_host.GLs, 3)
        @test cache_gl.epoch > ep0
        ep1 = cache_gl.epoch
        compact_environments!(envs_host; force = true)
        @test cache_gl.cleared && cache_gl.epoch > ep1
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
    end

    @testset "Async 1-step-ahead prefetch & pinned staging buffers (disk = $disk)" for disk in disk_modes
        L = 8
        P = ℂ^2
        D = ℂ^8
        rng = MersenneTwister(2027)
        O_cpu = _make_random_mpo_cpu(rng, L, P, ℂ^3, Float32)
        ψ_cpu = FiniteMPS(randn, Float32, L, P, D)
        O_gpu = adapt(CuVecF32, O_cpu)
        ψ_gpu = adapt(CuVecF32, ψ_cpu)

        MPSKit.reclaim_gpu_caches!()
        envs_mem = environments(ψ_gpu, O_gpu, ψ_gpu; storage = MemoryStorage())
        envs_host = environments(ψ_gpu, O_gpu, ψ_gpu; storage = HostEnvStorage(; disk))
        # Force host environments to materialize cleanly before sequential sweep tests
        gl_refs = Vector{Vector{Float32}}(undef, L)
        gr_refs = Vector{Vector{Float32}}(undef, L)
        for i in 1:L
            gl_m = MPSKit.leftenv(envs_mem, i, ψ_gpu)
            gr_m = MPSKit.rightenv(envs_mem, i, ψ_gpu)
            gl_h = MPSKit.leftenv(envs_host, i, ψ_gpu)
            gr_h = MPSKit.rightenv(envs_host, i, ψ_gpu)
            @test norm(gl_h - gl_m) ≤ 1.0f-3 * max(1.0f0, norm(gl_m))
            @test norm(gr_h - gr_m) ≤ 1.0f-3 * max(1.0f0, norm(gr_m))
            gl_refs[i] = Array(gl_h.data)
            gr_refs[i] = Array(gr_h.data)
        end
        compact_environments!(envs_host; force = true)
        MPSKit.reclaim_gpu_caches!()

        DT = typeof(MPSKit.leftenv(envs_mem, 1, ψ_gpu))

        # 1. Forward sequential sweep triggers prefetch launches & hits with exact parity
        for i in 1:L
            gl = @inferred MPSKit.leftenv(envs_host, i, ψ_gpu)
            @test Array(gl.data) == gl_refs[i]
        end
        cache_gl = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        @test cache_gl.pf_launches > 0
        @test cache_gl.pf_hits > 0
        @test !isnothing(cache_gl.pf_pinned)

        # 2. Backward sequential sweep triggers prefetch launches & hits with exact parity
        for i in L:-1:1
            gr = @inferred MPSKit.rightenv(envs_host, i, ψ_gpu)
            @test Array(gr.data) == gr_refs[i]
        end
        cache_gr = ext_cuda._get_dev_cache(envs_host.GRs, DT)
        @test cache_gr.pf_launches > 0
        @test cache_gr.pf_hits > 0
        @test !isnothing(cache_gr.pf_pinned)

        # 3. _active_host_env_dev_ptrs() includes pf_val device pointer
        compact_environments!(envs_host; force = true)
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        cache_gl2 = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        @test cache_gl2.pf_key == 3
        @test !isnothing(cache_gl2.pf_val)
        active_ptrs = ext_cuda._active_host_env_dev_ptrs()
        pf_ptr = reinterpret(UInt, pointer(cache_gl2.pf_val.data))
        @test pf_ptr in active_ptrs

        # 4a. Hazard invalidation: setslot! cancels pending prefetch for k+1
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        @test cache_gl2.pf_key == 3
        x_new = scale!(copy(MPSKit.leftenv(envs_mem, 3, ψ_gpu)), 2.75f0)
        x_new_ref = Array(x_new.data)
        MPSKit.setslot!(envs_host.storage, envs_host.GLs, 3, x_new)
        @test cache_gl2.pf_key == 0
        @test Array(MPSKit.leftenv(envs_host, 3, ψ_gpu).data) == x_new_ref

        # 4b. Hazard invalidation: _zero_slot! cancels pending prefetch for k+1
        MPSKit.leftenv(envs_host, 4, ψ_gpu)
        MPSKit.leftenv(envs_host, 5, ψ_gpu)
        @test cache_gl2.pf_key == 6
        MPSKit._zero_slot!(envs_host.storage, envs_host.GLs, 6, x_new)
        @test cache_gl2.pf_key == 0
        @test norm(MPSKit.leftenv(envs_host, 6, ψ_gpu)) == 0.0f0

        # 4c. Hazard invalidation: update_slot! cancels pending prefetch for k+1 and writes through via sync_pinned
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        @test cache_gl2.pf_key == 3
        gl2_cur = MPSKit.leftenv(envs_host, 2, ψ_gpu)
        T_upd = MPSKit.TransferMatrix(ψ_gpu.AL[2], O_gpu[2], ψ_gpu.AL[2])
        gl3_upd = MPSKit.update_slot!(envs_host.storage, envs_host.GLs, 3, flip(T_upd), gl2_cur)
        gl3_upd_ref = Array(gl3_upd.data)
        @test cache_gl2.pf_key == 0
        @test !isnothing(cache_gl2.sync_pinned)
        @test Array(MPSKit.leftenv(envs_host, 3, ψ_gpu).data) == gl3_upd_ref
        # Restore slot 3 to x_new so subsequent reads stay consistent
        MPSKit.setslot!(envs_host.storage, envs_host.GLs, 3, x_new)
        @test Array(MPSKit.leftenv(envs_host, 3, ψ_gpu).data) == x_new_ref

        # 4d. Hazard invalidation: _invalidate_host_env_dev_slot_slow! cancels pending prefetch
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        @test cache_gl2.pf_key == 3
        ext_cuda._invalidate_host_env_dev_slot_slow!(envs_host.GLs, 3)
        @test cache_gl2.pf_key == 0
        @test Array(MPSKit.leftenv(envs_host, 3, ψ_gpu).data) == x_new_ref

        # 5. Pinned byte-cap fallback: max pinned bytes = 1 byte falls back to unpinned copy
        old_override = ext_cuda._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[]
        try
            compact_environments!(envs_host; force = true)
            ext_cuda._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = 1
            for i in 1:L
                gr = @inferred MPSKit.rightenv(envs_host, i, ψ_gpu)
                @test Array(gr.data) == gr_refs[i]
            end
            cache_cap = ext_cuda._get_dev_cache(envs_host.GRs, DT)
            @test cache_cap.pf_launches == 0
            @test cache_cap.pf_hits == 0
            @test isnothing(cache_cap.pf_pinned)
            @test isnothing(cache_cap.sync_pinned)
        finally
            ext_cuda._HOST_ENV_MAX_PINNED_BYTES_OVERRIDE[] = old_override
        end

        # 6. multi_task disables prefetch
        compact_environments!(envs_host; force = true)
        cache_mt = ext_cuda._get_dev_cache(envs_host.GRs, DT)
        @lock cache_mt.lock (cache_mt.multi_task = true)
        for i in 1:L
            gr = MPSKit.rightenv(envs_host, i, ψ_gpu)
            @test Array(gr.data) == gr_refs[i]
        end
        @test cache_mt.pf_launches == 0
        @test cache_mt.pf_hits == 0

        # 7a. Repopulate active in-flight prefetch + sync_pinned, then verify compact! drains & frees both
        compact_environments!(envs_host; force = true)
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        cache_cmp = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        @test cache_cmp.pf_key == 3
        @test !isnothing(cache_cmp.pf_val)
        @test !isnothing(cache_cmp.pf_pinned)
        @test !isnothing(cache_cmp.sync_pinned)
        compact_environments!(envs_host; force = true)
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test isnothing(cache_cmp.pf_val)
        @test isnothing(cache_cmp.pf_pinned)
        @test isnothing(cache_cmp.sync_pinned)
        @test !cache_cmp.pf_busy
        @test !cache_cmp.pf_pinned_busy
        @test !cache_cmp.pf_need_use_wait

        # 7b. Repopulate active in-flight prefetch + sync_pinned, then verify reclaim_gpu_caches! drains & frees both
        MPSKit.leftenv(envs_host, 1, ψ_gpu)
        MPSKit.leftenv(envs_host, 2, ψ_gpu)
        cache_rec = ext_cuda._get_dev_cache(envs_host.GLs, DT)
        @test cache_rec.pf_key == 3
        @test !isnothing(cache_rec.pf_val)
        @test !isnothing(cache_rec.pf_pinned)
        @test !isnothing(cache_rec.sync_pinned)
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test isnothing(cache_rec.pf_val)
        @test isnothing(cache_rec.pf_pinned)
        @test isnothing(cache_rec.sync_pinned)
        @test !cache_rec.pf_busy
        @test !cache_rec.pf_pinned_busy
        @test !cache_rec.pf_need_use_wait
    end
end
