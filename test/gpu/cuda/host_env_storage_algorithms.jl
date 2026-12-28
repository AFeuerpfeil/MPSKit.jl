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

    _fast_tests || @testset "GPU EffectiveExcitationHamiltonian parity (disk = $disk, $label)" for disk in disk_modes, (label, T_gs, T_qp) in (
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

end
