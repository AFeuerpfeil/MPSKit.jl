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

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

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


    disk_modes = MPSKit.REFCOUNTED_MMAP ? (false, true) : (false,)

    _fast_tests || @testset "GPU VRAM footprint: HostEnvStorage vs MemoryStorage" begin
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

end
