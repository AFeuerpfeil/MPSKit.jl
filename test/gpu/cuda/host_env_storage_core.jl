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

    @testset "Zero Ambiguities" begin
        ambs = Test.detect_ambiguities(
            VectorInterface, TensorOperations, TensorKit, MPSKit.BlockTensorKit, MPSKit, ext_cuda
        )
        ext_ambs = [p for p in ambs if any(m -> m.module === ext_cuda, p)]
        @test isempty(ext_ambs)
    end

    disk_modes = MPSKit.REFCOUNTED_MMAP ? (false, true) : (false,)

    _fast_tests || @testset "Slot storage, @inferred CuArray returns, 2-slot cache cap & graph bypass (disk = $disk)" for disk in disk_modes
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

end
